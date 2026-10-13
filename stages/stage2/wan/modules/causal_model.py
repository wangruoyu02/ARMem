"""Long-stage clean-block bootstrap and serialized-cache memory policy."""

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
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from torch.utils._pytree import tree_flatten, tree_unflatten

from common.wan.memory import BranchLoRA, MemoryConfig, WanMemoryInterface

from common.wan.causal_model import (
    CausalWanSelfAttention as SharedCausalWanSelfAttention,
    CausalWanAttentionBlock as SharedCausalWanAttentionBlock,
    CausalWanModel as SharedCausalWanModel,
    CausalHead, causal_rope_apply, causal_rope_apply_frames,
)

def _checkpoint_with_flattened_inputs(function, x, kwargs):
    """Expose tensor kwargs to checkpoint and saved-tensor hooks.

    PyTorch 2.5's non-reentrant checkpoint saves its top-level ``kwargs`` dict
    as an ordinary Python object. CUDA tensors nested inside that dict therefore
    bypass a surrounding ``save_on_cpu`` hook. Memory READ/WRITE K/V lives in
    those kwargs, so flatten the complete input pytree before checkpointing and
    rebuild it inside the function. Numerics and autograd topology are unchanged.
    """

    flat_inputs, tree_spec = tree_flatten((x, kwargs))

    def flattened_forward(*values):
        rebuilt_x, rebuilt_kwargs = tree_unflatten(list(values), tree_spec)
        return function(rebuilt_x, **rebuilt_kwargs)

    return activation_checkpoint(
        flattened_forward,
        *flat_inputs,
        use_reentrant=False,
    )


class CausalWanSelfAttention(SharedCausalWanSelfAttention):
    def _validate_functional_cache_geometry(
        self,
        cache,
        *,
        name,
        batch_size,
        frame_seqlen,
        height,
        width,
    ):
        """Validate a restored functional cache before it enters attention.

        Serialized episodes retain pre-RoPE K/V across global steps.  A cache
        restored for a different batch or spatial grid must fail here, rather
        than later in ``index_select``, ``cat`` or RoPE with an opaque tensor
        shape error.
        """
        if cache is None:
            return
        if not isinstance(cache, dict):
            raise ValueError(
                f"{name} must be None or a functional cache dict, got "
                f"{type(cache).__name__}"
            )

        required = {"k", "v", "frame_indices", "frame_seqlen", "height", "width"}
        missing = sorted(required.difference(cache))
        if missing:
            raise ValueError(f"{name} is missing required fields: {', '.join(missing)}")

        k, v, frame_indices = cache["k"], cache["v"], cache["frame_indices"]
        if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
            raise ValueError(f"{name} k/v must be tensors")
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                f"{name} k/v must be [B,tokens,heads,head_dim], got "
                f"k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        if tuple(k.shape) != tuple(v.shape):
            raise ValueError(
                f"{name} k/v shape mismatch: k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        expected_tail = (self.num_heads, self.head_dim)
        if tuple(k.shape[2:]) != expected_tail:
            raise ValueError(
                f"{name} attention geometry mismatch: expected heads/head_dim "
                f"{expected_tail}, got {tuple(k.shape[2:])}"
            )
        if int(k.shape[0]) != int(batch_size):
            raise ValueError(
                f"{name} batch mismatch: restored cache has B={int(k.shape[0])}, "
                f"current chunk has B={int(batch_size)}"
            )

        if not isinstance(frame_indices, torch.Tensor) or frame_indices.ndim != 1:
            shape = tuple(frame_indices.shape) if isinstance(frame_indices, torch.Tensor) else None
            raise ValueError(
                f"{name} frame_indices must be a 1-D tensor, got {shape}"
            )
        if frame_indices.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError(
                f"{name} frame_indices must have integer dtype, got {frame_indices.dtype}"
            )

        try:
            cached_frame_seqlen = int(cache["frame_seqlen"])
            cached_height = int(cache["height"])
            cached_width = int(cache["width"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{name} frame_seqlen/height/width must be scalar integers"
            ) from error
        if cached_frame_seqlen <= 0 or cached_height <= 0 or cached_width <= 0:
            raise ValueError(
                f"{name} has non-positive geometry: frame_seqlen={cached_frame_seqlen}, "
                f"H={cached_height}, W={cached_width}"
            )
        if cached_frame_seqlen != cached_height * cached_width:
            raise ValueError(
                f"{name} metadata is inconsistent: frame_seqlen={cached_frame_seqlen} "
                f"but H*W={cached_height * cached_width} "
                f"({cached_height}x{cached_width})"
            )
        if cached_frame_seqlen != int(frame_seqlen):
            raise ValueError(
                f"{name} frame_seqlen mismatch: restored cache has "
                f"{cached_frame_seqlen}, current chunk has {int(frame_seqlen)}"
            )
        if (cached_height, cached_width) != (int(height), int(width)):
            raise ValueError(
                f"{name} spatial geometry mismatch: restored cache is "
                f"{cached_height}x{cached_width}, current chunk is "
                f"{int(height)}x{int(width)}"
            )

        expected_tokens = int(frame_indices.numel()) * cached_frame_seqlen
        if int(k.shape[1]) != expected_tokens:
            raise ValueError(
                f"{name} token geometry mismatch: {int(frame_indices.numel())} cached "
                f"frames x frame_seqlen {cached_frame_seqlen} requires "
                f"{expected_tokens} tokens, got {int(k.shape[1])}"
            )

    def _cache_append(self, cache, k, v, frame_indices, frame_seqlen, height, width):
        """Functionally append/replace a clean video block.

        No destination tensor is mutated.  Consequently a Pass2 cache retains
        its autograd graph back to the context re-encoding that produced K/V.
        """
        # Frame IDs are bookkeeping, not model activations. The inference-only
        # host metadata path avoids synchronizing CUDA for nonzero()/tolist().
        # Training keeps its original device and fully functional cache graph.
        metadata_device = (
            torch.device("cpu")
            if not torch.is_grad_enabled()
            and getattr(self, "inference_metadata_on_cpu", False)
            else k.device
        )
        frame_indices = frame_indices.to(device=metadata_device, dtype=torch.long)
        if cache is None:
            all_k, all_v, all_frames = k, v, frame_indices
        else:
            if (int(cache["frame_seqlen"]) != int(frame_seqlen)
                    or int(cache["height"]) != int(height)
                    or int(cache["width"]) != int(width)):
                raise ValueError("functional Wan memory cache cannot change spatial geometry")
            old_frames = cache["frame_indices"].to(metadata_device)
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
            # ``local_attn_size`` includes the next/current block itself.  Once
            # a clean block has been committed, retaining more than
            # local-current frames is dead storage: _cache_visible() would drop
            # those extra frames before the following query.  Keeping only the
            # truly visible sink+recent state materially reduces the dual
            # READ/WRITE cache footprint during SGF replay.
            current_frames = int(frame_indices.numel())
            recent_budget = max(0, self.local_attn_size - current_frames)
            recent_pos = list(range(max(sink_count, total - recent_budget), total))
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
        if grid_sizes.ndim != 2 or tuple(grid_sizes.shape) != (b, 3):
            raise ValueError(
                f"grid_sizes must be [B,3] for B={b}, got {tuple(grid_sizes.shape)}"
            )
        if not bool((grid_sizes > 0).all()):
            raise ValueError(f"grid_sizes must be positive, got {grid_sizes.tolist()}")
        if not bool((grid_sizes == grid_sizes[:1]).all()):
            raise ValueError(
                "memory mixed attention requires identical F/H/W geometry across the batch"
            )
        current_num_frames = int(grid_sizes[0, 0])
        frame_seqlen = int(grid_sizes[0, 1] * grid_sizes[0, 2])
        if video_tokens != current_num_frames * frame_seqlen:
            raise ValueError(
                f"video token geometry mismatch: grid requires "
                f"{current_num_frames}x{frame_seqlen}={current_num_frames * frame_seqlen} "
                f"tokens, got {video_tokens}"
            )
        current_height = int(grid_sizes[0, 1])
        current_width = int(grid_sizes[0, 2])
        # Validate both branches together before either restored cache can
        # participate in projection, indexing, concatenation, RoPE or attention.
        self._validate_functional_cache_geometry(
            read_cache,
            name="read_cache",
            batch_size=b,
            frame_seqlen=frame_seqlen,
            height=current_height,
            width=current_width,
        )
        self._validate_functional_cache_geometry(
            write_cache,
            name="write_cache",
            batch_size=b,
            frame_seqlen=frame_seqlen,
            height=current_height,
            width=current_width,
        )
        current_start_frame = int(current_start // frame_seqlen)
        metadata_device = (
            torch.device("cpu")
            if not torch.is_grad_enabled()
            and getattr(self, "inference_metadata_on_cpu", False)
            else video_x.device
        )
        current_frames = torch.arange(
            current_start_frame, current_start_frame + current_num_frames,
            device=metadata_device, dtype=torch.long)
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
                "readout_long_v008_v916 currently targets Wan chunk-wise T2V only; "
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
        memory_timestep=None,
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
        # Geometry comes from Python tensor shapes. Keep this metadata on the
        # host during inference: every attention layer and RoPE helper reads it.
        metadata_device = (
            torch.device("cpu")
            if not torch.is_grad_enabled()
            and getattr(self, "inference_metadata_on_cpu", False)
            else device
        )
        grid_sizes = torch.stack([
            torch.tensor(u.shape[2:], dtype=torch.long, device=metadata_device)
            for u in patched
        ])
        video_x = torch.cat([u.flatten(2).transpose(1, 2) for u in patched])
        seq_lens = torch.tensor(
            [u.shape[1] for u in [p.flatten(2).transpose(1, 2) for p in patched]],
            dtype=torch.long, device=metadata_device)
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
            # Joint video/memory denoising uses the same timestep.  The v2
            # clean-first-block bootstrap instead keeps video at t=0 while the
            # noisy memory query follows the solver schedule.
            if memory_timestep is None:
                if not bool((video_t == video_t[:, :1]).all()):
                    raise ValueError(
                        "memory writer requires one shared timestep per video block"
                    )
                live_t = video_t[:, 0]
            else:
                if memory_timestep.ndim == 1:
                    if memory_timestep.shape[0] != batch_size:
                        raise ValueError(
                            "1-D memory_timestep must have one value per sample"
                        )
                    live_t = memory_timestep
                elif memory_timestep.ndim == 2:
                    if memory_timestep.shape[0] != batch_size:
                        raise ValueError(
                            "2-D memory_timestep must have one row per sample"
                        )
                    if memory_timestep.shape[1] < 1 or not bool(
                        (memory_timestep == memory_timestep[:, :1]).all()
                    ):
                        raise ValueError(
                            "memory_timestep must contain one shared value per sample"
                        )
                    live_t = memory_timestep[:, 0]
                else:
                    raise ValueError(
                        "memory_timestep must be [B] or [B,F], got "
                        f"{tuple(memory_timestep.shape)}"
                    )
                live_t = live_t.to(device=device, dtype=video_t.dtype)
            live_emb = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, live_t).type_as(video_x))
            live_e = self.time_projection(live_emb).unflatten(1, (6, self.dim)).unsqueeze(1)

        raw_context = context
        context_lens = None
        if crossattn_cache is not None and len(crossattn_cache) != len(self.blocks):
            raise ValueError(f"crossattn_cache must contain {len(self.blocks)} entries")
        if any(u.shape[0] > self.text_len for u in raw_context):
            raise ValueError(f"text context exceeds configured text_len={self.text_len}")
        # This cache is allocated afresh for each inference prompt. Besides
        # per-layer cross-attention K/V, reuse the unchanged text projection.
        context_cache = (
            crossattn_cache[0]
            if not torch.is_grad_enabled()
            and getattr(self, "inference_metadata_on_cpu", False)
            and crossattn_cache and clip_fea is None
            else None
        )
        context = None if context_cache is None else context_cache.get("embedded_context")
        if context is None:
            context = self.text_embedding(torch.stack([
                torch.cat([u, u.new_zeros(self.text_len - u.shape[0], u.shape[1])])
                for u in raw_context
            ]))
            if context_cache is not None:
                context_cache["embedded_context"] = context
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
        next_read_cache = []
        next_write_cache = []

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
                    _checkpoint_with_flattened_inputs(
                        block,
                        video_x,
                        layer_kwargs,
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
