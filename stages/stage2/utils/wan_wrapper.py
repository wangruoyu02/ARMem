import os
import types
from collections.abc import Iterator
from typing import Dict, List, Optional
import torch
from torch import nn

from utils.scheduler import SchedulerInterface, FlowMatchScheduler
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.model import WanModel, RegisterTokens, GanAttentionBlock
from wan.modules.vae import _video_vae
from wan.modules.t5 import umt5_xxl
from wan.modules.causal_model import CausalWanModel


class WanTextEncoder(torch.nn.Module):
    def __init__(self, model_root: str = "wan_models/Wan2.1-T2V-1.3B") -> None:
        super().__init__()

        self.text_encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=torch.float32,
            device=torch.device('cpu')
        ).eval().requires_grad_(False)
        self.text_encoder.load_state_dict(
            torch.load(os.path.join(model_root, "models_t5_umt5-xxl-enc-bf16.pth"),
                       map_location='cpu', weights_only=True)
        )

        self.tokenizer = HuggingfaceTokenizer(
            name=os.path.join(model_root, "google", "umt5-xxl"), seq_len=512, clean='whitespace')

    @property
    def device(self):
        # Assume we are always on GPU
        return torch.cuda.current_device()

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(
            text_prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)

        for u, v in zip(context, seq_lens):
            u[v:] = 0.0  # set padding to 0.0

        return {
            "prompt_embeds": context
        }


class WanVAEWrapper(torch.nn.Module):
    def __init__(self, model_root: str = "wan_models/Wan2.1-T2V-1.3B"):
        super().__init__()
        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
        ]
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)

        # init model
        self.model = _video_vae(
            pretrained_path=os.path.join(model_root, "Wan2.1_VAE.pth"),
            z_dim=16,
        ).eval().requires_grad_(False)

    def encode_to_latent(self, pixel: torch.Tensor) -> torch.Tensor:
        # pixel: [batch_size, num_channels, num_frames, height, width]
        device, dtype = pixel.device, pixel.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        output = [
            self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
            for u in pixel
        ]
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        # from [batch_size, num_frames, num_channels, height, width]
        # to [batch_size, num_channels, num_frames, height, width]
        zs = latent.permute(0, 2, 1, 3, 4)
        if use_cache:
            assert latent.shape[0] == 1, "Batch size must be 1 when using cache"

        device, dtype = latent.device, latent.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        if use_cache:
            decode_function = self.model.cached_decode
        else:
            decode_function = self.model.decode

        output = []
        for u in zs:
            output.append(decode_function(u.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0))
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    @staticmethod
    def decoded_frame_count(num_latent_frames: int) -> int:
        """Return Wan's exact temporal decode length for a latent sequence."""
        num_latent_frames = int(num_latent_frames)
        if num_latent_frames <= 0:
            raise ValueError("num_latent_frames must be positive")
        return 4 * num_latent_frames - 3

    def iter_decode_to_pixel_chunks(
        self,
        latent: torch.Tensor,
        *,
        latent_chunk_size: int = 6,
    ) -> Iterator[torch.Tensor]:
        """Decode one video with a persistent causal-VAE cache.

        Each yielded tensor is ``[1, pixel_frames, 3, H, W]`` in ``[-1, 1]``.
        The cache is cleared once before the sequence and once after it; clearing
        between chunks would incorrectly lose three temporal frames at every
        boundary.  Keeping only one decoded chunk live avoids materializing a
        full 30/60-second float pixel tensor on the GPU.
        """
        if latent.ndim != 5:
            raise ValueError(
                "latent must have shape [batch, latent_frames, channels, height, width]"
            )
        if latent.shape[0] != 1:
            raise ValueError("cached chunked decode currently requires batch size 1")
        latent_frames = int(latent.shape[1])
        if latent_frames <= 0:
            raise ValueError("latent sequence must contain at least one frame")
        latent_chunk_size = int(latent_chunk_size)
        if latent_chunk_size <= 0:
            raise ValueError("latent_chunk_size must be positive")

        # [B,T,C,H,W] -> [B,C,T,H,W]
        zs = latent.permute(0, 2, 1, 3, 4)
        device, dtype = latent.device, latent.dtype
        scale = [
            self.mean.to(device=device, dtype=dtype),
            1.0 / self.std.to(device=device, dtype=dtype),
        ]
        expected_total = self.decoded_frame_count(latent_frames)
        decoded_total = 0
        self.model.clear_cache()
        try:
            for start in range(0, latent_frames, latent_chunk_size):
                end = min(start + latent_chunk_size, latent_frames)
                decoded = self.model.cached_decode(zs[:, :, start:end], scale)
                decoded = decoded.float().clamp_(-1, 1)
                # [B,C,T,H,W] -> [B,T,C,H,W]
                decoded = decoded.permute(0, 2, 1, 3, 4)

                # The first latent produces one pixel frame and every later
                # latent produces four.  With a persistent cache this means
                # 4*N-3 frames for the first chunk and 4*N thereafter.
                expected_chunk = 4 * (end - start) - (3 if start == 0 else 0)
                actual_chunk = int(decoded.shape[1])
                if actual_chunk != expected_chunk:
                    raise RuntimeError(
                        "cached Wan VAE returned an unexpected temporal length: "
                        f"latent[{start}:{end}] produced {actual_chunk}, "
                        f"expected {expected_chunk}"
                    )
                decoded_total += actual_chunk
                yield decoded
                # Release the previous float pixel chunk before decoding the
                # next one; otherwise a suspended generator can briefly keep
                # both chunks resident during ``cached_decode``.
                del decoded
        finally:
            self.model.clear_cache()

        if decoded_total != expected_total:
            raise RuntimeError(
                f"cached Wan VAE produced {decoded_total} total frames; "
                f"expected {expected_total} from {latent_frames} latents"
            )


class WanDiffusionWrapper(torch.nn.Module):
    def __init__(
            self,
            model_name="Wan2.1-T2V-1.3B",
            model_path: Optional[str] = None,
            timestep_shift=8.0,
            is_causal=False,
            local_attn_size=-1,
            sink_size=0,
            memory_config: Optional[Dict] = None,
    ):
        super().__init__()

        pretrained_path = model_path or f"wan_models/{model_name}/"
        if is_causal:
            self.model = CausalWanModel.from_pretrained(
                pretrained_path, local_attn_size=local_attn_size, sink_size=sink_size)
            if memory_config is not None:
                self.model.enable_recurrent_memory(**dict(memory_config))
        else:
            self.model = WanModel.from_pretrained(pretrained_path)
        self.model.eval()

        # For non-causal diffusion, all frames share the same timestep
        self.uniform_timestep = not is_causal

        self.scheduler = FlowMatchScheduler(
            shift=timestep_shift, sigma_min=0.0, extra_one_step=True
        )
        self.scheduler.set_timesteps(1000, training=True)

        self.seq_len = 32760  # [1, 21, 16, 60, 104]
        self.post_init()

    @property
    def has_recurrent_memory(self) -> bool:
        return hasattr(self.model, "memory_interface") and self.model.memory_interface is not None

    def initial_memory(self, batch_size: int, device=None, dtype=None) -> torch.Tensor:
        if not self.has_recurrent_memory:
            raise RuntimeError("generator was created without memory_config")
        return self.model.initial_memory(batch_size, device=device, dtype=dtype)

    def new_memory_cache(self):
        if not self.has_recurrent_memory:
            raise RuntimeError("generator was created without memory_config")
        return self.model.new_memory_cache()

    def _memory_flow_to_x0(
        self,
        flow_pred: torch.Tensor,
        xt: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        if timestep.ndim == 1:
            timestep = timestep[:, None]
        scheduler_steps = self.scheduler.timesteps.to(flow_pred.device)
        scheduler_sigmas = self.scheduler.sigmas.to(flow_pred.device)
        ids = torch.argmin(
            (scheduler_steps.unsqueeze(0) - timestep[:, :1]).abs(), dim=1
        )
        sigma = scheduler_sigmas[ids].view(-1, 1, 1).to(torch.float32)
        return (xt.float() - sigma * flow_pred.float()).to(flow_pred.dtype)

    def memory_chunk(
        self,
        noisy_image_or_video: torch.Tensor,
        conditional_dict: dict,
        timestep: torch.Tensor,
        *,
        memory_hist: torch.Tensor,
        memory_live: Optional[torch.Tensor],
        memory_timestep: Optional[torch.Tensor] = None,
        read_cache=None,
        write_cache=None,
        current_start: int = 0,
        update_cache: bool = False,
    ) -> Dict[str, object]:
        """Run one Wan chunk using clean history memory and optional noisy writer.

        ``current_start`` is measured in latent frames; the causal model converts
        it to a patch-token offset from the actual spatial grid.  The returned
        caches are functional values, never in-place mutations, which is required
        for pass-2 SGF autograd. ``memory_timestep`` normally defaults to the
        video's timestep.  The clean-first-block bootstrap supplies it
        separately so clean video stays at t=0 while noisy memory is denoised.
        """
        if not self.has_recurrent_memory:
            raise RuntimeError("memory_chunk requires a memory-enabled causal generator")
        prompt_embeds = conditional_dict["prompt_embeds"]
        input_timestep = timestep
        video_flow, memory_flow, next_read, next_write = self.model.forward_memory_chunk(
            [u for u in noisy_image_or_video.permute(0, 2, 1, 3, 4)],
            input_timestep,
            prompt_embeds,
            self.seq_len,
            memory_hist=memory_hist,
            memory_live=memory_live,
            memory_timestep=memory_timestep,
            read_cache=read_cache,
            write_cache=write_cache,
            current_start=current_start,
            update_cache=update_cache,
        )
        video_flow = video_flow.permute(0, 2, 1, 3, 4)
        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=video_flow.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1),
        ).unflatten(0, video_flow.shape[:2])
        memory_x0 = None
        if memory_flow is not None:
            effective_memory_timestep = (
                timestep if memory_timestep is None else memory_timestep
            )
            memory_x0 = self._memory_flow_to_x0(
                memory_flow, memory_live, effective_memory_timestep
            )
        return {
            "flow_pred": video_flow,
            "pred_x0": pred_x0,
            "memory_flow": memory_flow,
            "memory_x0": memory_x0,
            "read_cache": next_read,
            "write_cache": next_write,
        }

    def memory_readout(
        self,
        noisy_image_or_video: torch.Tensor,
        conditional_dict: dict,
        timestep: torch.Tensor,
        *,
        memory_hist: torch.Tensor,
        memory_conditional_dict: Optional[dict] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode a crop probe from clean memory with no video-history cache."""
        prompt_embeds = conditional_dict["prompt_embeds"]
        memory_prompt_embeds = (
            prompt_embeds
            if memory_conditional_dict is None
            else memory_conditional_dict["prompt_embeds"]
        )
        video_flow = self.model.forward_memory_readout(
            [u for u in noisy_image_or_video.permute(0, 2, 1, 3, 4)],
            timestep,
            prompt_embeds,
            self.seq_len,
            memory_hist=memory_hist,
            memory_context=memory_prompt_embeds,
        ).permute(0, 2, 1, 3, 4)
        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=video_flow.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1),
        ).unflatten(0, video_flow.shape[:2])
        return {"flow_pred": video_flow, "pred_x0": pred_x0}

    def enable_gradient_checkpointing(self) -> None:
        self.model.enable_gradient_checkpointing()

    def adding_cls_branch(self, atten_dim=1536, num_class=4, time_embed_dim=0) -> None:
        # NOTE: This is hard coded for WAN2.1-T2V-1.3B for now!!!!!!!!!!!!!!!!!!!!
        self._cls_pred_branch = nn.Sequential(
            # Input: [B, 384, 21, 60, 104]
            nn.LayerNorm(atten_dim * 3 + time_embed_dim),
            nn.Linear(atten_dim * 3 + time_embed_dim, 1536),
            nn.SiLU(),
            nn.Linear(atten_dim, num_class)
        )
        self._cls_pred_branch.requires_grad_(True)
        num_registers = 3
        self._register_tokens = RegisterTokens(num_registers=num_registers, dim=atten_dim)
        self._register_tokens.requires_grad_(True)

        gan_ca_blocks = []
        for _ in range(num_registers):
            block = GanAttentionBlock()
            gan_ca_blocks.append(block)
        self._gan_ca_blocks = nn.ModuleList(gan_ca_blocks)
        self._gan_ca_blocks.requires_grad_(True)
        # self.has_cls_branch = True

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """
        Convert flow matching's prediction to x0 prediction.
        flow_pred: the prediction with shape [B, C, H, W]
        xt: the input noisy data with shape [B, C, H, W]
        timestep: the timestep with shape [B]

        pred = noise - x0
        x_t = (1-sigma_t) * x0 + sigma_t * noise
        we have x0 = x_t - sigma_t * pred
        see derivations https://chatgpt.com/share/67bf8589-3d04-8008-bc6e-4cf1a24e2d0e
        """
        # use higher precision for calculations
        original_dtype = flow_pred.dtype
        flow_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(flow_pred.device), [flow_pred, xt,
                                                        self.scheduler.sigmas,
                                                        self.scheduler.timesteps]
        )

        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        x0_pred = xt - sigma_t * flow_pred
        return x0_pred.to(original_dtype)

    @staticmethod
    def _convert_x0_to_flow_pred(scheduler, x0_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """
        Convert x0 prediction to flow matching's prediction.
        x0_pred: the x0 prediction with shape [B, C, H, W]
        xt: the input noisy data with shape [B, C, H, W]
        timestep: the timestep with shape [B]

        pred = (x_t - x_0) / sigma_t
        """
        # use higher precision for calculations
        original_dtype = x0_pred.dtype
        x0_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(x0_pred.device), [x0_pred, xt,
                                                      scheduler.sigmas,
                                                      scheduler.timesteps]
        )
        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        flow_pred = (xt - x0_pred) / sigma_t
        return flow_pred.to(original_dtype)

    def forward(
        self,
        noisy_image_or_video: Optional[torch.Tensor] = None,
        conditional_dict: Optional[dict] = None,
        timestep: Optional[torch.Tensor] = None,
        kv_cache: Optional[List[dict]] = None,
        crossattn_cache: Optional[List[dict]] = None,
        current_start: Optional[int] = None,
        
        classify_mode: Optional[bool] = False, # DF
        concat_time_embeddings: Optional[bool] = False, #DF
        clean_x: Optional[torch.Tensor] = None, # TF
        aug_t: Optional[torch.Tensor] = None, # for TF clean GT, if it's also noisy and needs denoising by the model, aug_t is its timestep
        
        cache_start: Optional[int] = None,
        memory_chunk_forward: bool = False,
        memory_readout_forward: bool = False,
        initialize_memory: bool = False,
        batch_size: Optional[int] = None,
        memory_hist: Optional[torch.Tensor] = None,
        memory_conditional_dict: Optional[dict] = None,
        memory_live: Optional[torch.Tensor] = None,
        memory_timestep: Optional[torch.Tensor] = None,
        read_cache=None,
        write_cache=None,
        update_cache: bool = False,
    ) -> torch.Tensor:
        # Keep every parameter-using path inside __call__/FSDP.forward.  Calling
        # a custom method directly on an FSDP-wrapped module would bypass its
        # parameter all-gather and works only accidentally on one rank.
        if initialize_memory:
            if batch_size is None:
                raise ValueError("batch_size is required with initialize_memory")
            return self.initial_memory(batch_size)
        if memory_chunk_forward:
            return self.memory_chunk(
                noisy_image_or_video,
                conditional_dict,
                timestep,
                memory_hist=memory_hist,
                memory_live=memory_live,
                memory_timestep=memory_timestep,
                read_cache=read_cache,
                write_cache=write_cache,
                current_start=int(current_start or 0),
                update_cache=update_cache,
            )
        if memory_readout_forward:
            return self.memory_readout(
                noisy_image_or_video,
                conditional_dict,
                timestep,
                memory_hist=memory_hist,
                memory_conditional_dict=memory_conditional_dict,
            )
        if noisy_image_or_video is None or conditional_dict is None or timestep is None:
            raise ValueError("video, conditional_dict and timestep are required")
        prompt_embeds = conditional_dict["prompt_embeds"]

        # [B, F] -> [B]
        if self.uniform_timestep:
            input_timestep = timestep[:, 0]
        else:
            input_timestep = timestep

        logits = None
        # X0 prediction
        if kv_cache is not None:
            flow_pred = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep, context=prompt_embeds,
                seq_len=self.seq_len,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start=current_start,
                cache_start=cache_start
            ).permute(0, 2, 1, 3, 4)
        else:
            if clean_x is not None:
                # teacher forcing
                flow_pred = self.model(
                    noisy_image_or_video.permute(0, 2, 1, 3, 4), # => [B, C, F, H, W]
                    t=input_timestep, context=prompt_embeds,
                    seq_len=self.seq_len,
                    clean_x=clean_x.permute(0, 2, 1, 3, 4), # => [B, C, F, H, W]
                    aug_t=aug_t,
                ).permute(0, 2, 1, 3, 4)
            else:
                # diffusion forcing or bidirectional
                if classify_mode:
                    flow_pred, logits = self.model(
                        noisy_image_or_video.permute(0, 2, 1, 3, 4),
                        t=input_timestep, context=prompt_embeds,
                        seq_len=self.seq_len,
                        classify_mode=True,
                        register_tokens=self._register_tokens,
                        cls_pred_branch=self._cls_pred_branch,
                        gan_ca_blocks=self._gan_ca_blocks,
                        concat_time_embeddings=concat_time_embeddings
                    )
                    flow_pred = flow_pred.permute(0, 2, 1, 3, 4)
                else:
                    flow_pred = self.model(
                        noisy_image_or_video.permute(0, 2, 1, 3, 4),
                        t=input_timestep, context=prompt_embeds,
                        seq_len=self.seq_len
                    ).permute(0, 2, 1, 3, 4)

        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1)
        ).unflatten(0, flow_pred.shape[:2])

        if logits is not None:
            return flow_pred, pred_x0, logits

        return flow_pred, pred_x0

    def get_scheduler(self) -> SchedulerInterface:
        """
        Update the current scheduler with the interface's static method
        """
        scheduler = self.scheduler
        scheduler.convert_x0_to_noise = types.MethodType(
            SchedulerInterface.convert_x0_to_noise, scheduler)
        scheduler.convert_noise_to_x0 = types.MethodType(
            SchedulerInterface.convert_noise_to_x0, scheduler)
        scheduler.convert_velocity_to_x0 = types.MethodType(
            SchedulerInterface.convert_velocity_to_x0, scheduler)
        self.scheduler = scheduler
        return scheduler

    def post_init(self):
        """
        A few custom initialization steps that should be called after the object is created.
        Currently, the only one we have is to bind a few methods to scheduler.
        We can gradually add more methods here if needed.
        """
        self.get_scheduler()
