"""Short-stage paired readout memory policy."""

from common.wan.attention import attention
from common.wan.model import (
    WanRMSNorm,
    rope_apply,
    WanLayerNorm,
    WAN_CROSSATTENTION_CLASSES,
    rope_params,
    MLPProj,
    sinusoidal_embedding_1d
)
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch.nn.attention.flex_attention import BlockMask
from diffusers.models.modeling_utils import ModelMixin
import torch.nn as nn
import torch
import math
import torch.distributed as dist

from common.wan.memory import BranchLoRA, MemoryConfig, WanMemoryInterface

from common.wan.causal_model import (
    CausalWanSelfAttention as SharedCausalWanSelfAttention,
    CausalWanAttentionBlock as SharedCausalWanAttentionBlock,
    CausalWanModel as SharedCausalWanModel,
    CausalHead, causal_rope_apply, causal_rope_apply_frames,
)

class CausalWanSelfAttention(SharedCausalWanSelfAttention):
    def _cache_append(self, cache, k, v, frame_indices, frame_seqlen, height, width):
        """Functionally append/replace a clean video block.

        No destination tensor is mutated.  Consequently a Pass2 cache retains
        its autograd graph back to the context re-encoding that produced K/V.
        """
        frame_indices = frame_indices.to(device=k.device, dtype=torch.long)
        if cache is None:
            all_k, all_v, all_frames = k, v, frame_indices
        else:
            if (int(cache["frame_seqlen"]) != int(frame_seqlen)
                    or int(cache["height"]) != int(height)
                    or int(cache["width"]) != int(width)):
                raise ValueError("functional Wan memory cache cannot change spatial geometry")
            old_frames = cache["frame_indices"].to(k.device)
            replace = (old_frames[:, None] == frame_indices[None, :]).any(dim=1)
            keep_frames = (~replace).nonzero(as_tuple=False).flatten()
            keep_tokens = self._frame_token_indices(
                keep_frames.tolist(), int(frame_seqlen), cache["k"].device)
            all_k = torch.cat([cache["k"].index_select(1, keep_tokens), k], dim=1)
            all_v = torch.cat([cache["v"].index_select(1, keep_tokens), v], dim=1)
            all_frames = torch.cat([
                old_frames.index_select(0, keep_frames.to(old_frames.device)), frame_indices
            ])

        # Bound retained state while preserving the fixed sink and enough recent
        # context for the next block.  This is still functional indexing, not an
        # in-place rolling buffer.
        if self.local_attn_size != -1:
            total = int(all_frames.numel())
            sink_count = min(self.sink_size, total)
            sink_pos = list(range(sink_count))
            recent_pos = list(range(max(sink_count, total - self.local_attn_size), total))
            kept = self._unique_positions(sink_pos + recent_pos)
            kept_tokens = self._frame_token_indices(kept, int(frame_seqlen), all_k.device)
            kept_frames = torch.as_tensor(kept, dtype=torch.long, device=all_frames.device)
            all_k = all_k.index_select(1, kept_tokens)
            all_v = all_v.index_select(1, kept_tokens)
            all_frames = all_frames.index_select(0, kept_frames)
        return {
            "k": all_k,
            "v": all_v,
            "frame_indices": all_frames,
            "frame_seqlen": int(frame_seqlen),
            "height": int(height),
            "width": int(width),
        }

    def forward_memory_mixed(
        self,
        video_x,
        memory_hist_x,
        memory_live_x,
        grid_sizes,
        freqs,
        read_cache=None,
        write_cache=None,
        current_start=0,
        cache_start=None,
        update_cache=False,
    ):
        """Joint READ-video / WRITE-memory attention for one Wan layer.

        Visibility is structural rather than a dense mask:

        * video/readout Q -> clean memory history + sink/recent/current video;
        * clean history Q -> clean history only;
        * live writer Q -> history + live + sink/recent/current video.

        In particular, noisy ``memory_live_x`` is never placed in video K/V.
        """
        if video_x.ndim != 3 or memory_hist_x.ndim != 3:
            raise ValueError("video and memory tensors must be [B,L,D]")
        b, video_tokens, _ = video_x.shape
        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        current_num_frames = video_tokens // frame_seqlen
        if video_tokens != current_num_frames * frame_seqlen:
            raise ValueError("video token length is not divisible by the spatial grid")
        current_start_frame = int(current_start // frame_seqlen)
        current_frames = torch.arange(
            current_start_frame, current_start_frame + current_num_frames,
            device=video_x.device, dtype=torch.long)
        # ``cache_start`` is retained for call compatibility with Wan's legacy
        # in-place cache API.  Its implementation never used it for RoPE; the
        # functional cache likewise records the true global ``current_start``.
        cache_frames = current_frames

        read_q, read_k, read_v = self._branch_qkv(video_x, "read")
        hist_read_q, hist_read_k, hist_read_v = self._branch_qkv(memory_hist_x, "read")
        visible_read = self._cache_visible(read_cache, current_num_frames)
        read_cached_k = None if visible_read is None else visible_read["k"]
        read_cached_v = None if visible_read is None else visible_read["v"]
        read_cached_frames = None if visible_read is None else visible_read["frame_indices"]

        video_read_k = torch.cat(
            ([read_cached_k] if read_cached_k is not None else []) + [read_k], dim=1)
        video_read_v = torch.cat(
            ([read_cached_v] if read_cached_v is not None else []) + [read_v], dim=1)
        read_key_pos, read_query_pos = self._video_rope_positions(
            read_cached_frames, current_frames)
        key_grid = grid_sizes.clone()
        key_grid[:, 0] = int(read_key_pos.numel())
        roped_read_k = causal_rope_apply_frames(
            video_read_k, key_grid, freqs, read_key_pos).type_as(video_read_v)
        roped_read_q = causal_rope_apply_frames(
            read_q, grid_sizes, freqs, read_query_pos).type_as(video_read_v)

        # Identity RoPE for abstract memory is exactly leaving its Q/K unchanged.
        video_out = attention(
            roped_read_q,
            torch.cat([hist_read_k, roped_read_k], dim=1),
            torch.cat([hist_read_v, video_read_v], dim=1),
        )
        hist_out = attention(hist_read_q, hist_read_k, hist_read_v)
        video_out = self._branch_output(video_out, "read")
        hist_out = self._branch_output(hist_out, "read")

        live_out = None
        write_k = write_v = None
        if memory_live_x is not None:
            live_q, live_k, live_v = self._branch_qkv(memory_live_x, "write")
            _, hist_write_k, hist_write_v = self._branch_qkv(memory_hist_x, "write")
            _, video_write_k, video_write_v = self._branch_qkv(video_x, "write")
            visible_write = self._cache_visible(write_cache, current_num_frames)
            write_cached_k = None if visible_write is None else visible_write["k"]
            write_cached_v = None if visible_write is None else visible_write["v"]
            write_cached_frames = None if visible_write is None else visible_write["frame_indices"]
            write_video_k = torch.cat(
                ([write_cached_k] if write_cached_k is not None else []) + [video_write_k], dim=1)
            write_video_v = torch.cat(
                ([write_cached_v] if write_cached_v is not None else []) + [video_write_v], dim=1)
            write_key_pos, _ = self._video_rope_positions(
                write_cached_frames, current_frames)
            write_grid = grid_sizes.clone()
            write_grid[:, 0] = int(write_key_pos.numel())
            roped_write_k = causal_rope_apply_frames(
                write_video_k, write_grid, freqs, write_key_pos).type_as(write_video_v)
            live_out = attention(
                live_q,
                torch.cat([hist_write_k, live_k, roped_write_k], dim=1),
                torch.cat([hist_write_v, live_v, write_video_v], dim=1),
            )
            live_out = self._branch_output(live_out, "write")
            write_k, write_v = video_write_k, video_write_v

        next_read_cache = read_cache
        next_write_cache = write_cache
        if update_cache:
            next_read_cache = self._cache_append(
                read_cache, read_k, read_v, cache_frames,
                frame_seqlen, int(grid_sizes[0, 1]), int(grid_sizes[0, 2]))
            if write_k is None:
                # A read-only clean-context pass still maintains WRITE video K/V
                # for a writer in the following block.
                _, write_k, write_v = self._branch_qkv(video_x, "write")
            next_write_cache = self._cache_append(
                write_cache, write_k, write_v, cache_frames,
                frame_seqlen, int(grid_sizes[0, 1]), int(grid_sizes[0, 2]))
        return video_out, hist_out, live_out, next_read_cache, next_write_cache


class CausalWanAttentionBlock(SharedCausalWanAttentionBlock):
    self_attention_cls = CausalWanSelfAttention


class CausalWanModel(SharedCausalWanModel):
    attention_block_cls = CausalWanAttentionBlock

    def enable_recurrent_memory(
        self,
        num_tokens=16,
        memory_dim=512,
        lora_rank=32,
        lora_alpha=32.0,
        lora_dropout=0.0,
    ):
        """Add the v011 recurrent-memory extension after base checkpoint load.

        The extension is intentionally opt-in.  Constructing a normal
        ``CausalWanModel`` therefore has exactly the released Wan topology and
        state-dict keys; callers load ``ode_init.pt``/``causal_ode.pt`` first,
        invoke this method, and only then optionally load a memory checkpoint.
        """
        if self.model_type != "t2v":
            raise NotImplementedError(
                "readout_v011_critic_readout currently targets Wan chunk-wise T2V only; "
                "Wan I2V has a different conditioning/cross-attention contract"
            )
        cfg = MemoryConfig(
            num_tokens=int(num_tokens),
            dim=int(memory_dim),
            lora_rank=int(lora_rank),
            lora_alpha=float(lora_alpha),
            lora_dropout=float(lora_dropout),
        )
        cfg.validate()
        if hasattr(self, "memory_interface"):
            old = self.memory_interface.config
            if old != cfg:
                raise ValueError(
                    f"recurrent memory already enabled as {old}, requested {cfg}"
                )
            return self
        factory = {
            "device": self.patch_embedding.weight.device,
            "dtype": self.patch_embedding.weight.dtype,
        }
        self.memory_interface = WanMemoryInterface(self.dim, cfg, **factory)
        for block in self.blocks:
            block.self_attn.enable_memory_adapters(cfg)
            # Relative-cache defaults should agree with the model's sink.
            block.self_attn.kv_cache_sink = self.sink_size
        return self

    def forward_memory_chunk(
        self,
        x,
        t,
        context,
        seq_len,
        *,
        memory_hist,
        memory_live=None,
        read_cache=None,
        write_cache=None,
        current_start=0,
        cache_start=None,
        update_cache=False,
        clip_fea=None,
        y=None,
        crossattn_cache=None,
        memory_context=None,
    ):
        """Forward one causal video chunk together with recurrent memory.

        ``x`` remains Wan's list of ``[C,F,H,W]`` tensors.  ``current_start``
        is expressed in latent frames (the wrapper/pipeline convention), while
        ``memory_hist`` and ``memory_live`` are ``[B,N,Dm]``.  Returned caches
        are new functional values.  Use
        ``update_cache=False`` for noisy denoising evaluations and perform one
        clean-context call with ``update_cache=True`` after a block is final.

        Returns:
            ``(video_flow, memory_flow_or_None, next_read_cache,
            next_write_cache)``.
        """
        if not hasattr(self, "memory_interface"):
            raise RuntimeError(
                "recurrent memory is not enabled; call enable_recurrent_memory()"
            )
        if self.model_type == "i2v" and (clip_fea is None or y is None):
            raise ValueError("i2v memory forward requires clip_fea and y")
        if not isinstance(x, (list, tuple)) or not x:
            raise ValueError("x must be a non-empty list of [C,F,H,W] tensors")
        batch_size = len(x)
        expected_memory = (
            batch_size,
            self.memory_interface.num_tokens,
            self.memory_interface.memory_dim,
        )
        if tuple(memory_hist.shape) != expected_memory:
            raise ValueError(
                f"memory_hist must have shape {expected_memory}, got {tuple(memory_hist.shape)}"
            )
        if memory_live is not None and tuple(memory_live.shape) != expected_memory:
            raise ValueError(
                f"memory_live must have shape {expected_memory}, got {tuple(memory_live.shape)}"
            )

        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)
        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        patched = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack([
            torch.tensor(u.shape[2:], dtype=torch.long, device=device) for u in patched
        ])
        video_x = torch.cat([u.flatten(2).transpose(1, 2) for u in patched])
        seq_lens = torch.tensor(
            [u.shape[1] for u in [p.flatten(2).transpose(1, 2) for p in patched]],
            dtype=torch.long, device=device)
        if int(seq_lens.max()) > int(seq_len):
            raise ValueError(
                f"patch sequence {int(seq_lens.max())} exceeds seq_len={seq_len}"
            )
        if not bool((seq_lens == seq_lens[0]).all()):
            raise ValueError("memory chunk forward currently requires uniform spatial geometry")

        num_frames = int(grid_sizes[0, 0])
        frame_seqlen = int(grid_sizes[0, 1] * grid_sizes[0, 2])
        current_start_tokens = int(current_start) * frame_seqlen
        cache_start_tokens = (
            None if cache_start is None else int(cache_start) * frame_seqlen
        )
        if t.ndim == 1:
            if t.shape[0] != batch_size:
                raise ValueError("1-D timestep must have one value per sample")
            video_t = t[:, None].expand(-1, num_frames)
        elif t.ndim == 2 and tuple(t.shape) == (batch_size, num_frames):
            video_t = t
        else:
            raise ValueError(
                f"t must be [B] or [B,F], got {tuple(t.shape)} for B={batch_size}, F={num_frames}"
            )

        video_emb = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, video_t.flatten()).type_as(video_x)
        ).unflatten(0, (batch_size, num_frames))
        video_e = self.time_projection(video_emb.flatten(0, 1)).unflatten(
            1, (6, self.dim)).unflatten(0, (batch_size, num_frames))

        hist_t = torch.zeros(batch_size, device=device, dtype=video_t.dtype)
        hist_emb = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, hist_t).type_as(video_x))
        hist_e = self.time_projection(hist_emb).unflatten(1, (6, self.dim)).unsqueeze(1)
        live_emb = live_e = None
        if memory_live is not None:
            # v011 samples one memory sigma/timestep per block.  Preserve that
            # invariant explicitly if a caller supplies per-frame timesteps.
            if not bool((video_t == video_t[:, :1]).all()):
                raise ValueError("memory writer requires one shared timestep per video block")
            live_t = video_t[:, 0]
            live_emb = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, live_t).type_as(video_x))
            live_e = self.time_projection(live_emb).unflatten(1, (6, self.dim)).unsqueeze(1)

        raw_context = context
        context_lens = None
        if any(u.shape[0] > self.text_len for u in raw_context):
            raise ValueError(f"text context exceeds configured text_len={self.text_len}")
        context = self.text_embedding(torch.stack([
            torch.cat([u, u.new_zeros(self.text_len - u.shape[0], u.shape[1])])
            for u in raw_context
        ]))
        if clip_fea is not None:
            context = torch.cat([self.img_emb(clip_fea), context], dim=1)
        embedded_memory_context = None
        if memory_context is not None:
            if any(u.shape[0] > self.text_len for u in memory_context):
                raise ValueError(
                    f"memory text context exceeds configured text_len={self.text_len}"
                )
            embedded_memory_context = self.text_embedding(torch.stack([
                torch.cat([u, u.new_zeros(self.text_len - u.shape[0], u.shape[1])])
                for u in memory_context
            ]))

        hist_x = self.memory_interface.embed(memory_hist).to(video_x.dtype)
        live_x = None
        if memory_live is not None:
            live_x = self.memory_interface.embed(memory_live).to(video_x.dtype)

        read_cache = self._normalize_memory_cache(
            read_cache, len(self.blocks), "read_cache")
        write_cache = self._normalize_memory_cache(
            write_cache, len(self.blocks), "write_cache")
        if crossattn_cache is not None and len(crossattn_cache) != len(self.blocks):
            raise ValueError(f"crossattn_cache must contain {len(self.blocks)} entries")
        next_read_cache = []
        next_write_cache = []

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block_index, block in enumerate(self.blocks):
            layer_kwargs = dict(
                e=video_e,
                seq_lens=seq_lens,
                block_mask=None,
                memory_mixed=True,
                memory_hist_x=hist_x,
                memory_live_x=live_x,
                memory_hist_e=hist_e,
                memory_live_e=live_e,
                memory_context=embedded_memory_context,
                memory_context_lens=None,
                grid_sizes=grid_sizes,
                freqs=self.freqs,
                context=context,
                context_lens=context_lens,
                read_cache=read_cache[block_index],
                write_cache=write_cache[block_index],
                crossattn_cache=(
                    None if torch.is_grad_enabled() or crossattn_cache is None
                    else crossattn_cache[block_index]
                ),
                current_start=current_start_tokens,
                cache_start=cache_start_tokens,
                update_cache=bool(update_cache),
            )
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                video_x, hist_x, live_x, layer_read, layer_write = \
                    torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        video_x,
                        use_reentrant=False,
                        **layer_kwargs,
                    )
            else:
                video_x, hist_x, live_x, layer_read, layer_write = \
                    block(video_x, **layer_kwargs)
            next_read_cache.append(layer_read)
            next_write_cache.append(layer_write)

        video_flow = self.head(video_x, video_emb.unsqueeze(2))
        video_flow = torch.stack(self.unpatchify(video_flow, grid_sizes))
        memory_flow = None
        if live_x is not None:
            memory_flow = self.memory_interface.velocity(live_x, live_emb)
        return video_flow, memory_flow, next_read_cache, next_write_cache
