from wan.modules.attention import attention
from wan.modules.model import (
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

from wan.modules.memory import BranchLoRA, MemoryConfig, WanMemoryInterface

# wan 1.3B model has a weird channel / head configurations and require max-autotune to work with flexattention
# see https://github.com/pytorch/pytorch/issues/133254
# change to default for other models
flex_attention = torch.compile(
    flex_attention,
    dynamic=False,
    mode="default"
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



def causal_rope_apply(x, grid_sizes, freqs, start_frame=0):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []

    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)


def causal_rope_apply_frames(x, grid_sizes, freqs, frame_indices):
    """RoPE variant where every latent frame is given an *explicit* temporal
    index (instead of a contiguous ``start_frame:start_frame+f`` range).

    This is used by the streaming long-video KV cache: keys/values are stored
    *before* RoPE is applied, and on every step we re-apply RoPE with relative
    indices ``frame_indices`` so the temporal position never leaves the model's
    trained range (e.g. 0-20).

    Args:
        x (Tensor): Shape [B, L, n, d], with ``L = f*h*w`` for each sample.
        grid_sizes (Tensor): Shape [B, 3] with (f, h, w) per sample.
        frame_indices (LongTensor): Shape [f], the temporal RoPE index for each
            of the ``f`` latent frames.
    """
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    frame_indices = frame_indices.to(freqs[0].device)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][frame_indices].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).type_as(x)


class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.max_attention_size = 32760 if local_attn_size == -1 else local_attn_size * 1560

        # ── Streaming long-video KV cache (relative RoPE) ──────────────────
        # When `kv_rope_relative` is True the self-attention stores *un-roped*
        # K/V in the cache and re-applies RoPE every step with contiguous
        # relative frame indices, so the temporal position stays in
        # [0, kv_cache_max_frames-1] (never exceeding the trained range).
        # `kv_cache_max_frames` is the size of the attention window *including*
        # the frame currently being generated: with the defaults below the
        # window is the sink frame (idx 0) + 19 FIFO context frames (idx 1-19)
        # + the current frame (idx 20). The first `kv_cache_sink` frame(s) are
        # never evicted; the rest roll FIFO.
        # Default off → ordinary (short-video) inference is unchanged.
        self.kv_rope_relative = False
        self.kv_cache_max_frames = 21
        self.kv_cache_sink = 1
        # Trained temporal range (position-encoding ceiling). RoPE positions are
        # placed to match training: sink at {0..sink-1}, recent window pinned to
        # the top of this range, gap preserved; beyond it the geometry freezes.
        self.kv_cache_train_frames = 21
        self.kv_cache_position_mode = "top_aligned"

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def enable_memory_adapters(self, cfg: MemoryConfig) -> None:
        """Attach query-routed READ/WRITE LoRA without replacing Wan weights.

        Keeping ``q/k/v/o`` untouched is important: all released Self-Forcing
        and Causal-Forcing checkpoints continue to load with their original
        parameter names.  The branch is selected by the *query* modality.  A
        WRITE query therefore uses WRITE Q/K/V/O even when its keys came from
        a video token, while a video/readout query consistently uses READ.
        """
        if hasattr(self, "memory_read_lora"):
            existing = self.memory_read_lora.q.a.out_features
            if existing != cfg.lora_rank:
                raise ValueError(
                    "recurrent memory is already enabled with LoRA rank "
                    f"{existing}, requested {cfg.lora_rank}"
                )
            return
        factory = {"device": self.q.weight.device, "dtype": self.q.weight.dtype}
        self.memory_read_lora = BranchLoRA(self.dim, cfg, **factory)
        self.memory_write_lora = BranchLoRA(self.dim, cfg, **factory)

    def _branch_qkv(self, x, branch):
        if not hasattr(self, "memory_read_lora"):
            raise RuntimeError(
                "recurrent memory adapters are not initialized; call "
                "CausalWanModel.enable_recurrent_memory() after loading the base checkpoint"
            )
        adapter = self.memory_read_lora if branch == "read" else self.memory_write_lora
        b, s = x.shape[:2]
        q = self.norm_q(self.q(x) + adapter.q(x)).view(
            b, s, self.num_heads, self.head_dim)
        k = self.norm_k(self.k(x) + adapter.k(x)).view(
            b, s, self.num_heads, self.head_dim)
        v = (self.v(x) + adapter.v(x)).view(
            b, s, self.num_heads, self.head_dim)
        return q, k, v

    def _branch_output(self, x, branch):
        adapter = self.memory_read_lora if branch == "read" else self.memory_write_lora
        x = x.flatten(2)
        return self.o(x) + adapter.o(x)

    @staticmethod
    def _frame_token_indices(frame_positions, frame_seqlen, device):
        """Expand frame positions within a cache into flattened token indices."""
        if not frame_positions:
            return torch.empty(0, dtype=torch.long, device=device)
        frame_positions = torch.as_tensor(frame_positions, dtype=torch.long, device=device)
        offsets = torch.arange(frame_seqlen, dtype=torch.long, device=device)
        return (frame_positions[:, None] * frame_seqlen + offsets[None]).reshape(-1)

    @staticmethod
    def _unique_positions(positions):
        # Stable de-duplication matters when the sink overlaps the recent tail.
        result = []
        seen = set()
        for pos in positions:
            pos = int(pos)
            if pos not in seen:
                result.append(pos)
                seen.add(pos)
        return result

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

    def _cache_visible(self, cache, current_num_frames):
        """Return the immutable cache subset visible to the current block."""
        if cache is None or cache["frame_indices"].numel() == 0:
            return None
        frame_ids = cache["frame_indices"].tolist()
        sink_count = min(self.sink_size, len(frame_ids))
        sink_positions = list(range(sink_count))
        if self.local_attn_size == -1:
            recent_positions = list(range(sink_count, len(frame_ids)))
        else:
            # local_attn_size includes the current noisy block.  With Wan SGF's
            # (sink=3, local=9, chunk=3), this selects sink3 + recent6.
            recent_budget = max(0, self.local_attn_size - current_num_frames)
            recent_positions = list(range(max(sink_count, len(frame_ids) - recent_budget),
                                          len(frame_ids)))
        positions = self._unique_positions(sink_positions + recent_positions)
        token_idx = self._frame_token_indices(
            positions, int(cache["frame_seqlen"]), cache["k"].device)
        return {
            "k": cache["k"].index_select(1, token_idx),
            "v": cache["v"].index_select(1, token_idx),
            "frame_indices": cache["frame_indices"].index_select(
                0, torch.as_tensor(positions, device=cache["frame_indices"].device)),
            "frame_seqlen": int(cache["frame_seqlen"]),
            "height": int(cache["height"]),
            "width": int(cache["width"]),
        }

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

    def _video_rope_positions(self, cached_frame_indices, current_frame_indices):
        """Build key/query temporal positions, optionally in relative mode."""
        current_frame_indices = current_frame_indices.to(dtype=torch.long)
        if cached_frame_indices is None:
            cached_frame_indices = current_frame_indices.new_empty(0)
        else:
            cached_frame_indices = cached_frame_indices.to(
                device=current_frame_indices.device, dtype=torch.long)
        all_indices = torch.cat([cached_frame_indices, current_frame_indices])
        if not self.kv_rope_relative or all_indices.numel() == 0:
            return all_indices, current_frame_indices

        sink = min(self.kv_cache_sink, int(cached_frame_indices.numel()))
        recent_count = int(all_indices.numel()) - sink
        q_abs = int(current_frame_indices[-1].item())
        q_top = min(q_abs, self.kv_cache_train_frames - 1)
        recent = torch.arange(
            q_top - recent_count + 1, q_top + 1,
            device=all_indices.device, dtype=torch.long)
        key_positions = torch.cat([
            torch.arange(sink, device=all_indices.device, dtype=torch.long), recent
        ])
        return key_positions, key_positions[-current_frame_indices.numel():]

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

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            block_mask (BlockMask)
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        if cache_start is None:
            cache_start = current_start

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        if kv_cache is None:
            # if it is teacher forcing training?
            is_tf = (s == seq_lens[0].item() * 2)
            if is_tf:
                q_chunk = torch.chunk(q, 2, dim=1)
                k_chunk = torch.chunk(k, 2, dim=1)
                roped_query = []
                roped_key = []
                # rope should be same for clean and noisy parts
                for ii in range(2):
                    rq = rope_apply(q_chunk[ii], grid_sizes, freqs).type_as(v)
                    rk = rope_apply(k_chunk[ii], grid_sizes, freqs).type_as(v)
                    roped_query.append(rq)
                    roped_key.append(rk)

                roped_query = torch.cat(roped_query, dim=1)
                roped_key = torch.cat(roped_key, dim=1)

                padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
                padded_roped_query = torch.cat(
                    [roped_query,
                     torch.zeros([q.shape[0], padded_length, q.shape[2], q.shape[3]],
                                 device=q.device, dtype=v.dtype)],
                    dim=1
                )

                padded_roped_key = torch.cat(
                    [roped_key, torch.zeros([k.shape[0], padded_length, k.shape[2], k.shape[3]],
                                            device=k.device, dtype=v.dtype)],
                    dim=1
                )

                padded_v = torch.cat(
                    [v, torch.zeros([v.shape[0], padded_length, v.shape[2], v.shape[3]],
                                    device=v.device, dtype=v.dtype)],
                    dim=1
                )

                x = flex_attention(
                    query=padded_roped_query.transpose(2, 1),
                    key=padded_roped_key.transpose(2, 1),
                    value=padded_v.transpose(2, 1),
                    block_mask=block_mask
                )[:, :, :-padded_length].transpose(2, 1)

            else:
                roped_query = rope_apply(q, grid_sizes, freqs).type_as(v)
                roped_key = rope_apply(k, grid_sizes, freqs).type_as(v)

                padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
                padded_roped_query = torch.cat(
                    [roped_query,
                     torch.zeros([q.shape[0], padded_length, q.shape[2], q.shape[3]],
                                 device=q.device, dtype=v.dtype)],
                    dim=1
                )

                padded_roped_key = torch.cat(
                    [roped_key, torch.zeros([k.shape[0], padded_length, k.shape[2], k.shape[3]],
                                            device=k.device, dtype=v.dtype)],
                    dim=1
                )

                padded_v = torch.cat(
                    [v, torch.zeros([v.shape[0], padded_length, v.shape[2], v.shape[3]],
                                    device=v.device, dtype=v.dtype)],
                    dim=1
                )

                x = flex_attention(
                    query=padded_roped_query.transpose(2, 1),
                    key=padded_roped_key.transpose(2, 1),
                    value=padded_v.transpose(2, 1),
                    block_mask=block_mask
                )[:, :, :-padded_length].transpose(2, 1)
        elif self.kv_rope_relative:
            # ── Streaming long-video path ──────────────────────────────────
            # Store raw (pre-RoPE) K/V; re-apply RoPE with relative indices so
            # the temporal position always lives in [0, kv_cache_max_frames-1].
            fs = math.prod(grid_sizes[0][1:]).item()
            cur_frames = q.shape[1] // fs
            cur_abs = current_start // fs
            max_frames = self.kv_cache_max_frames
            sink = self.kv_cache_sink

            # Per-cache bookkeeping: chronological list of the absolute frame
            # index occupying each slot (sink frames first, then recent window).
            abs_list = kv_cache.get("stream_abs", None)
            if abs_list is None:
                abs_list = []
                kv_cache["stream_abs"] = abs_list

            new_block_abs = [cur_abs + i for i in range(cur_frames)]
            # Re-running the same frame (extra denoising / context-update step)
            # overwrites the tail slot instead of appending a new frame.
            is_rewrite = (len(abs_list) >= cur_frames
                          and abs_list[-cur_frames:] == new_block_abs)

            if is_rewrite:
                tail_slot = len(abs_list) - cur_frames
            else:
                n_after = len(abs_list) + cur_frames
                if n_after > max_frames:
                    # Evict the oldest non-sink frame(s); shift the kept window
                    # left, leaving the first `sink` frame(s) pinned in place.
                    num_evict = n_after - max_frames
                    src_lo = (sink + num_evict) * fs
                    src_hi = len(abs_list) * fs
                    dst_lo = sink * fs
                    dst_hi = dst_lo + (src_hi - src_lo)
                    if src_hi > src_lo:
                        kv_cache["k"][:, dst_lo:dst_hi] = kv_cache["k"][:, src_lo:src_hi].clone()
                        kv_cache["v"][:, dst_lo:dst_hi] = kv_cache["v"][:, src_lo:src_hi].clone()
                    del abs_list[sink:sink + num_evict]
                abs_list.extend(new_block_abs)
                tail_slot = len(abs_list) - cur_frames

            # Write the current block's *un-roped* K/V into its tail slot.
            tail_lo = tail_slot * fs
            tail_hi = tail_lo + cur_frames * fs
            kv_cache["k"][:, tail_lo:tail_hi] = k
            kv_cache["v"][:, tail_lo:tail_hi] = v

            num_occ = len(abs_list)
            if self.kv_cache_position_mode == "contiguous":
                # Compress the retained cache into the training prefix. With
                # sink=0, max_frames=12 this yields {0..11} once full and then
                # keeps that exact RoPE geometry forever.
                pos = torch.arange(num_occ, device=q.device, dtype=torch.long)
            else:
                # RoPE positions that MATCH the teacher-forcing training geometry:
                #   sink frames pinned at {0 .. sink-1};
                #   recent window pinned to the TOP of the trained range so the
                #     query/window relative distances equal those seen in training;
                #   the gap (dropped middle frames) is preserved.
                # Query is clamped to train_frames-1, so beyond the trained range
                # the whole geometry freezes (e.g. sink={0,1,2}, window={9..20}
                # forever) instead of being compressed into {0..num_occ-1}.
                n_win = num_occ - sink
                if n_win <= 0:
                    pos = torch.arange(num_occ, device=q.device, dtype=torch.long)
                else:
                    q_abs = cur_abs + cur_frames - 1
                    Q = min(int(q_abs), self.kv_cache_train_frames - 1)
                    pos = torch.cat([
                        torch.arange(sink, device=q.device, dtype=torch.long),
                        torch.arange(Q - (n_win - 1), Q + 1, device=q.device, dtype=torch.long),
                    ])

            window_grid = grid_sizes.clone()
            window_grid[:, 0] = num_occ
            roped_key = causal_rope_apply_frames(
                kv_cache["k"][:, :num_occ * fs], window_grid, freqs, pos).type_as(v)

            q_pos = pos[tail_slot:tail_slot + cur_frames]
            roped_query = causal_rope_apply_frames(
                q, grid_sizes, freqs, q_pos).type_as(v)

            x = attention(
                roped_query,
                roped_key,
                kv_cache["v"][:, :num_occ * fs]
            )
            # Keep the legacy counters roughly in sync (unused by this path).
            kv_cache["global_end_index"].fill_(current_start + q.shape[1])
            kv_cache["local_end_index"].fill_(num_occ * fs)
        else:
            frame_seqlen = math.prod(grid_sizes[0][1:]).item()
            current_start_frame = current_start // frame_seqlen
            roped_query = causal_rope_apply(
                q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
            roped_key = causal_rope_apply(
                k, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)

            current_end = current_start + roped_query.shape[1]
            sink_tokens = self.sink_size * frame_seqlen
            # If we are using local attention and the current KV cache size is larger than the local attention size, we need to truncate the KV cache
            kv_cache_size = kv_cache["k"].shape[1]
            num_new_tokens = roped_query.shape[1]
            if self.local_attn_size != -1 and (current_end > kv_cache["global_end_index"].item()) and (
                    num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):
                # Calculate the number of new tokens added in this step
                # Shift existing cache content left to discard oldest tokens
                # Clone the source slice to avoid overlapping memory error
                num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
                num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens
                kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                # Insert the new keys/values at the end
                local_end_index = kv_cache["local_end_index"].item() + current_end - \
                    kv_cache["global_end_index"].item() - num_evicted_tokens
                local_start_index = local_end_index - num_new_tokens
                kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                kv_cache["v"][:, local_start_index:local_end_index] = v
            else:
                # Assign new keys/values directly up to current_end
                local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
                local_start_index = local_end_index - num_new_tokens
                kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                kv_cache["v"][:, local_start_index:local_end_index] = v
            win_lo = max(0, local_end_index - self.max_attention_size)
            if self.local_attn_size != -1 and sink_tokens > 0 and win_lo > sink_tokens:
                # Disjoint sink + recent window (a real gap separates them).
                # Eviction above keeps [0, sink_tokens) un-rolled, so this slice is
                # always the original first `sink_size` frames.
                k_read = torch.cat(
                    [kv_cache["k"][:, :sink_tokens], kv_cache["k"][:, win_lo:local_end_index]], dim=1)
                v_read = torch.cat(
                    [kv_cache["v"][:, :sink_tokens], kv_cache["v"][:, win_lo:local_end_index]], dim=1)
            else:
                # Contiguous: when a sink exists and the window already reaches back
                # into/before it, read from 0 so the sink is not skipped (e.g. frame
                # 12 must see frame 0). Otherwise the plain recent slice (pure window,
                # or full attention when local_attn_size == -1).
                lo = 0 if (self.local_attn_size != -1 and sink_tokens > 0) else win_lo
                k_read = kv_cache["k"][:, lo:local_end_index]
                v_read = kv_cache["v"][:, lo:local_end_index]
            x = attention(roped_query, k_read, v_read)
            kv_cache["global_end_index"].fill_(current_end)
            kv_cache["local_end_index"].fill_(local_end_index)

        # output
        x = x.flatten(2)
        # x.shape is [1, 65520, 1536]
        x = self.o(x)
        return x


class CausalWanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(dim, num_heads, local_attn_size, sink_size, qk_norm, eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        memory_mixed=False,
        memory_hist_x=None,
        memory_live_x=None,
        memory_hist_e=None,
        memory_live_e=None,
        memory_context=None,
        memory_context_lens=None,
        read_cache=None,
        write_cache=None,
        update_cache=False,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        # The mixed route intentionally goes through this standard ``forward``
        # entry point.  Transformer auto-wrap replaces each block by FSDP; a
        # direct call to ``block.forward_memory_mixed`` would bypass FSDP's
        # parameter all-gather on multi-GPU jobs.
        if memory_mixed:
            return self.forward_memory_mixed(
                video_x=x,
                memory_hist_x=memory_hist_x,
                memory_live_x=memory_live_x,
                video_e=e,
                memory_hist_e=memory_hist_e,
                memory_live_e=memory_live_e,
                memory_context=memory_context,
                memory_context_lens=memory_context_lens,
                grid_sizes=grid_sizes,
                freqs=freqs,
                context=context,
                context_lens=context_lens,
                read_cache=read_cache,
                write_cache=write_cache,
                crossattn_cache=crossattn_cache,
                current_start=current_start,
                cache_start=cache_start,
                update_cache=update_cache,
            )

        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)
        # assert e[0].dtype == torch.float32

        # self-attention
        y = self.self_attn(
            (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2),
            seq_lens, grid_sizes,
            freqs, block_mask, kv_cache, current_start, cache_start)

        # with amp.autocast(dtype=torch.float32):
        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e, crossattn_cache=None):
            x = x + self.cross_attn(self.norm3(x), context,
                                    context_lens, crossattn_cache=crossattn_cache)
            y = self.ffn(
                (self.norm2(x).unflatten(dim=1, sizes=(num_frames,
                 frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2)
            )
            # with amp.autocast(dtype=torch.float32):
            x = x + (y.unflatten(dim=1, sizes=(num_frames,
                     frame_seqlen)) * e[5]).flatten(1, 2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e, crossattn_cache)
        return x

    @staticmethod
    def _modulated(x, e, norm, shift_index, scale_index):
        """Apply Wan's frame-wise AdaLN to either video frames or memory slots."""
        # ``e`` is the six-way tuple returned by ``Tensor.chunk`` above; every
        # component has shape [B, groups, 1, D].
        num_groups = e[0].shape[1]
        if x.shape[1] % num_groups != 0:
            raise ValueError(
                f"token count {x.shape[1]} is not divisible by AdaLN groups {num_groups}"
            )
        tokens_per_group = x.shape[1] // num_groups
        return (
            norm(x).unflatten(1, (num_groups, tokens_per_group))
            * (1 + e[scale_index]) + e[shift_index]
        ).flatten(1, 2)

    @staticmethod
    def _gated_residual(x, y, e, gate_index):
        num_groups = e[0].shape[1]
        tokens_per_group = x.shape[1] // num_groups
        return x + (
            y.unflatten(1, (num_groups, tokens_per_group)) * e[gate_index]
        ).flatten(1, 2)

    def _memory_cross_attn_ffn(
        self, x, e, context, context_lens, crossattn_cache=None
    ):
        x = x + self.cross_attn(
            self.norm3(x), context, context_lens,
            crossattn_cache=crossattn_cache)
        y = self.ffn(self._modulated(x, e, self.norm2, 3, 4))
        return self._gated_residual(x, y, e, 5)

    def forward_memory_mixed(
        self,
        video_x,
        memory_hist_x,
        memory_live_x,
        video_e,
        memory_hist_e,
        memory_live_e,
        grid_sizes,
        freqs,
        context,
        context_lens=None,
        memory_context=None,
        memory_context_lens=None,
        read_cache=None,
        write_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        update_cache=False,
    ):
        """One transformer block over video READ and recurrent memory streams."""
        video_e = (self.modulation.unsqueeze(1) + video_e).chunk(6, dim=2)
        hist_e = (self.modulation.unsqueeze(1) + memory_hist_e).chunk(6, dim=2)
        live_e = None
        if memory_live_x is not None:
            if memory_live_e is None:
                raise ValueError("memory_live_e is required when memory_live_x is present")
            live_e = (self.modulation.unsqueeze(1) + memory_live_e).chunk(6, dim=2)

        video_in = self._modulated(video_x, video_e, self.norm1, 0, 1)
        hist_in = self._modulated(memory_hist_x, hist_e, self.norm1, 0, 1)
        live_in = None if memory_live_x is None else self._modulated(
            memory_live_x, live_e, self.norm1, 0, 1)
        video_y, hist_y, live_y, next_read, next_write = \
            self.self_attn.forward_memory_mixed(
                video_in,
                hist_in,
                live_in,
                grid_sizes,
                freqs,
                read_cache=read_cache,
                write_cache=write_cache,
                current_start=current_start,
                cache_start=cache_start,
                update_cache=update_cache,
            )
        video_x = self._gated_residual(video_x, video_y, video_e, 2)
        memory_hist_x = self._gated_residual(memory_hist_x, hist_y, hist_e, 2)
        if memory_live_x is not None:
            memory_live_x = self._gated_residual(memory_live_x, live_y, live_e, 2)

        video_x = self._memory_cross_attn_ffn(
            video_x, video_e, context, context_lens, crossattn_cache)
        memory_context = context if memory_context is None else memory_context
        memory_context_lens = (
            context_lens if memory_context_lens is None else memory_context_lens
        )
        memory_hist_x = self._memory_cross_attn_ffn(
            memory_hist_x, hist_e, memory_context, memory_context_lens,
            # A cache populated from the probe's empty text must not be reused
            # for the memory stream's original prompt.
            crossattn_cache if memory_context is context else None)
        if memory_live_x is not None:
            memory_live_x = self._memory_cross_attn_ffn(
                memory_live_x, live_e, memory_context, memory_context_lens,
                crossattn_cache if memory_context is context else None)
        return video_x, memory_hist_x, memory_live_x, next_read, next_write


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, F, 1, C]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        x = (self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]))
        return x


class CausalWanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            local_attn_size (`int`, *optional*, defaults to -1):
                Window size for temporal local attention (-1 indicates global attention)
            sink_size (`int`, *optional*, defaults to 0):
                Size of the attention sink, we keep the first `sink_size` frames unchanged when rolling the KV cache
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            CausalWanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                                    local_attn_size, sink_size, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ])

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)

        # initialize weights
        self.init_weights()

        self.gradient_checkpointing = False

        self.block_mask = None

        self.num_frame_per_block = 1
        self.independent_first_frame = False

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

    def initial_memory(self, batch_size, *, device=None, dtype=None):
        if not hasattr(self, "memory_interface"):
            raise RuntimeError("recurrent memory is not enabled")
        if device is None:
            device = self.patch_embedding.weight.device
        if dtype is None:
            dtype = self.patch_embedding.weight.dtype
        return self.memory_interface.initial(batch_size, device=device, dtype=dtype)

    def new_memory_cache(self):
        """Return empty per-layer functional READ and WRITE caches."""
        if not hasattr(self, "memory_interface"):
            raise RuntimeError("recurrent memory is not enabled")
        return [None for _ in self.blocks], [None for _ in self.blocks]

    @staticmethod
    def _normalize_memory_cache(cache, num_layers, name):
        if cache is None:
            return [None for _ in range(num_layers)]
        if len(cache) != num_layers:
            raise ValueError(f"{name} must contain {num_layers} layer entries")
        # Copy the outer container.  Individual cache dictionaries/tensors are
        # immutable inputs and will never be modified by the mixed path.
        return list(cache)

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

    def forward_memory_readout(
        self,
        x,
        t,
        context,
        seq_len,
        *,
        memory_hist,
        memory_context=None,
        clip_fea=None,
        y=None,
    ):
        """Decode a probe that can see only clean memory and its own tokens.

        The caller supplies the precomputed *empty-text* context.  Starting from
        empty functional caches and omitting ``memory_live`` structurally rules
        out sink/recent/current-history and WRITE-query leakage.
        """
        video_flow, _, _, _ = self.forward_memory_chunk(
            x=x,
            t=t,
            context=context,
            seq_len=seq_len,
            memory_hist=memory_hist,
            memory_live=None,
            read_cache=None,
            write_cache=None,
            current_start=0,
            cache_start=0,
            update_cache=False,
            memory_context=memory_context,
            clip_fea=clip_fea,
            y=y,
        )
        return video_flow

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=0,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for tmp in frame_indices:
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | (q_idx == kv_idx)
            # return ((kv_idx < total_length) & (q_idx < total_length))  | (q_idx == kv_idx) # bidirectional mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f" cache a block wise causal mask with block size of {num_frame_per_block} frames")
            print(block_mask)

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_teacher_forcing_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1,
        local_attn_size: int = -1, sink_size: int = 0
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        # debug
        DEBUG = False
        if DEBUG:
            num_frames = 9
            frame_seqlen = 256

        total_length = num_frames * frame_seqlen * 2

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        clean_ends = num_frames * frame_seqlen
        # Block-wise causal mask attends to elements before the end of the current chunk.
        attention_block_size = frame_seqlen * num_frame_per_block

        # Streaming attention = sink + sliding window (StreamingLLM-style), token units.
        #   local_attn_size = -1  -> unbounded recent window (original full behaviour)
        #   local_attn_size  = W  -> attend to the last W frames INCLUDING the current one
        #   sink_size        = S  -> the first S frames are ALWAYS attended (pinned)
        # When local_attn_size == -1 and sink_size == 0 this reduces exactly to the
        # original blockwise-causal teacher-forcing mask.
        # sink/window are measured in LATENTS (frame_seqlen), independent of the
        # chunk size, so chunk=1 and chunk=3 share the same temporal extent. The
        # intra-chunk bidirectional + cross-chunk causal structure still comes from
        # attention_block_size below. sink/window must be multiples of the chunk so
        # the window stays chunk-aligned (matches the chunk-granular cache eviction).
        assert sink_size % num_frame_per_block == 0, \
            f"sink_size ({sink_size}) must be a multiple of num_frame_per_block ({num_frame_per_block})"
        if local_attn_size != -1:
            assert local_attn_size % num_frame_per_block == 0, \
                f"local_attn_size ({local_attn_size}) must be a multiple of num_frame_per_block ({num_frame_per_block})"
        win_tokens = local_attn_size * frame_seqlen if local_attn_size != -1 else None
        sink_tokens = sink_size * frame_seqlen

        # clean context frames: blockwise-causal self-attention in [context_starts, context_ends)
        context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        context_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        # noisy frames: recent clean-context window [noise_context_starts, noise_context_ends) + own block
        noise_context_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)

        frame_indices = torch.arange(
            start=0,
            end=num_frames * frame_seqlen,
            step=attention_block_size,
            device=device, dtype=torch.long
        )

        # attention for clean context frames (self-attention building their K/V representation)
        for start in frame_indices:
            end = int(start) + attention_block_size
            context_ends[start:start + attention_block_size] = end
            # a clean frame looks back at most `local_attn_size` frames (incl. its own block)
            context_starts[start:start + attention_block_size] = \
                max(0, end - win_tokens) if win_tokens is not None else 0

        noisy_image_start_list = torch.arange(
            num_frames * frame_seqlen, total_length,
            step=attention_block_size,
            device=device, dtype=torch.long
        )
        noisy_image_end_list = noisy_image_start_list + attention_block_size

        # attention for noisy frames
        for block_index, (start, end) in enumerate(zip(noisy_image_start_list, noisy_image_end_list)):
            # attend to noisy tokens within the same block
            noise_noise_starts[start:end] = start
            noise_noise_ends[start:end] = end
            # clean context = all frames strictly before this block ...
            ctx_end = block_index * attention_block_size
            noise_context_ends[start:end] = ctx_end
            # ... limited to the most recent (local_attn_size - 1) clean frames
            if win_tokens is not None:
                noise_context_starts[start:end] = max(0, ctx_end - (win_tokens - attention_block_size))
            else:
                noise_context_starts[start:end] = 0

        def attention_mask(b, h, q_idx, kv_idx):
            # clean self-attention: CAUSAL (kv block <= q block) AND in the recent
            # window OR the sink. The causal bound is applied to BOTH terms, so the
            # sink frames themselves stay causal (clean frame 0 -> {0}, 1 -> {0,1}).
            clean_causal = kv_idx < context_ends[q_idx]
            clean_keep = (kv_idx >= context_starts[q_idx]) | (kv_idx < sink_tokens)
            clean_mask = (q_idx < clean_ends) & clean_causal & clean_keep
            # noisy frames: own block (C1) + clean context STRICTLY BEFORE this block
            # (causal), restricted to the recent window OR the sink.
            C1 = (kv_idx < noise_noise_ends[q_idx]) & (kv_idx >= noise_noise_starts[q_idx])
            ctx_causal = kv_idx < noise_context_ends[q_idx]
            ctx_keep = (kv_idx >= noise_context_starts[q_idx]) | (kv_idx < sink_tokens)
            noise_mask = (q_idx >= clean_ends) & (C1 | (ctx_causal & ctx_keep))

            eye_mask = q_idx == kv_idx
            return eye_mask | clean_mask | noise_mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        if DEBUG:
            print(block_mask)
            import imageio
            import numpy as np
            from torch.nn.attention.flex_attention import create_mask

            mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
                                padded_length, KV_LEN=total_length + padded_length, device=device)
            import cv2
            mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
            imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_blockwise_causal_attn_mask_i2v(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=4, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [N latent frame] ... [N latent frame]
        The first frame is separated out to support I2V generation
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # special handling for the first frame
        ends[:frame_seqlen] = frame_seqlen

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=frame_seqlen,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for idx, tmp in enumerate(frame_indices):
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | \
                    (q_idx == kv_idx)

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f" cache a block wise causal mask with block size of {num_frame_per_block} frames")
            print(block_mask)

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    def _forward_inference(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        kv_cache: dict = None,
        crossattn_cache: dict = None,
        current_start: int = 0,
        cache_start: int = 0
    ):
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """

        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(x)
        """
        torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])
        """

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask
        )

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block_index, block in enumerate(self.blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start
                    }
                )
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "crossattn_cache": crossattn_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start
                    }
                )
                x = block(x, **kwargs)

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def _forward_train(
        self,
        x,
        t,
        context,
        seq_len,
        clean_x=None,
        aug_t=None,
        clip_fea=None,
        y=None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # Construct blockwise causal attn mask
        if self.block_mask is None:
            if clean_x is not None: # TF
                if self.independent_first_frame:
                    raise NotImplementedError()
                else:
                    self.block_mask = self._prepare_teacher_forcing_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size,
                        sink_size=self.sink_size,
                    )
            else: # DF?
                if self.independent_first_frame:
                    self.block_mask = self._prepare_blockwise_causal_attn_mask_i2v(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size
                    )
                else:
                    self.block_mask = self._prepare_blockwise_causal_attn_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size
                    )

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]

        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]

        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_lens[0] - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        if clean_x is not None:
            # clean_x.detach()
            clean_x = [self.patch_embedding(u.unsqueeze(0)) for u in clean_x]
            clean_x = [u.flatten(2).transpose(1, 2) for u in clean_x]

            seq_lens_clean = torch.tensor([u.size(1) for u in clean_x], dtype=torch.long)
            assert seq_lens_clean.max() <= seq_len
            clean_x = torch.cat([
                torch.cat([u, u.new_zeros(1, seq_lens_clean[0] - u.size(1), u.size(2))], dim=1) for u in clean_x
            ])

            x = torch.cat([clean_x, x], dim=1)
            if aug_t is None:
                aug_t = torch.zeros_like(t)
            e_clean = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, aug_t.flatten()).type_as(x))
            e0_clean = self.time_projection(e_clean).unflatten(
                1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
            e0 = torch.cat([e0_clean, e0], dim=1)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask)

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)

        if clean_x is not None:
            x = x[:, x.shape[1] // 2:]
            # [1,32760,1536]
        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def forward(
        self,
        *args,
        **kwargs
    ):
        if kwargs.get('kv_cache', None) is not None:
            return self._forward_inference(*args, **kwargs)
        else:
            # TF or DF
            return self._forward_train(*args, **kwargs)

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
