from pipeline import SelfGradientForcingTrainingPipeline
from pipeline.memory_self_gradient_forcing import SerializedRolloutResult
import torch.nn.functional as F
from typing import Optional, Tuple
import torch

from model.base import SelfGradientForcingModel


class DMD(SelfGradientForcingModel):
    def __init__(self, args, device):
        """
        Initialize the DMD (Distribution Matching Distillation) module.
        This class is self-contained and compute generator and fake score losses
        in the forward pass.
        """
        super().__init__(args, device)
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.same_step_across_blocks = getattr(args, "same_step_across_blocks", True)
        self.num_training_frames = getattr(args, "num_training_frames", 21)

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
            self.fake_score.enable_gradient_checkpointing()

        # this will be init later with fsdp-wrapped modules
        self.inference_pipeline: SelfGradientForcingTrainingPipeline = None

        # Step 2: Initialize all dmd hyperparameters
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        if hasattr(args, "real_guidance_scale"):
            self.real_guidance_scale = args.real_guidance_scale
            self.fake_guidance_scale = args.fake_guidance_scale
        else:
            self.real_guidance_scale = args.guidance_scale
            self.fake_guidance_scale = 0.0
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.ts_schedule = getattr(args, "ts_schedule", True)
        self.ts_schedule_max = getattr(args, "ts_schedule_max", False)
        self.min_score_timestep = getattr(args, "min_score_timestep", 0)

        if getattr(self.scheduler, "alphas_cumprod", None) is not None:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        else:
            self.scheduler.alphas_cumprod = None

    def readout_loss(
        self,
        *,
        image_or_video_shape,
        conditional_dict: dict,
        empty_conditional_dict: dict,
        targets,
        sigma: torch.Tensor,
    ):
        """Independent auxiliary readout update.

        The trainer deliberately calls this outside the ordinary DMD update and
        keeps gradients only for WRITE LoRA plus the memory interface.  ConsisID
        samples therefore never train the fake-score critic or shared backbone.
        """
        if not bool(getattr(self.args, "memory_enabled", False)):
            raise RuntimeError("readout requires memory_enabled=true")
        if self.inference_pipeline is None:
            self._initialize_inference_pipeline()
        shape = list(image_or_video_shape)
        shape[0] = targets[0].shape[0]
        noise = torch.randn(shape, device=self.device, dtype=self.dtype)
        return self.inference_pipeline.readout_loss(
            noise=noise,
            conditional_dict=conditional_dict,
            empty_conditional_dict=empty_conditional_dict,
            targets=targets,
            sigma=sigma,
            loss_target=str(getattr(self.args, "readout_loss_target", "velocity")),
        )
        


    def _compute_kl_grad(
        self, noisy_image_or_video: torch.Tensor,
        estimated_clean_image_or_video: torch.Tensor,
        timestep: torch.Tensor,
        conditional_dict: dict, unconditional_dict: dict,
        normalization: bool = True,
        normalization_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the KL grad (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - noisy_image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - estimated_clean_image_or_video: a tensor with shape [B, F, C, H, W] representing the estimated clean image or video.
            - timestep: a tensor with shape [B, F] containing the randomly generated timestep.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - normalization: a boolean indicating whether to normalize the gradient.
        Output:
            - kl_grad: a tensor representing the KL grad.
            - kl_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        # Step 1: Compute the fake score
        _, pred_fake_image_cond = self.fake_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=conditional_dict,
            timestep=timestep
        )

        if self.fake_guidance_scale != 0.0:
            _, pred_fake_image_uncond = self.fake_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=unconditional_dict,
                timestep=timestep
            )
            pred_fake_image = pred_fake_image_cond + (
                pred_fake_image_cond - pred_fake_image_uncond
            ) * self.fake_guidance_scale
        else:
            pred_fake_image = pred_fake_image_cond

        # Step 2: Compute the real score
        # We compute the conditional and unconditional prediction
        # and add them together to achieve cfg (https://arxiv.org/abs/2207.12598)
        _, pred_real_image_cond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=conditional_dict,
            timestep=timestep
        )

        _, pred_real_image_uncond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=unconditional_dict,
            timestep=timestep
        )

        pred_real_image = pred_real_image_cond + (
            pred_real_image_cond - pred_real_image_uncond
        ) * self.real_guidance_scale

        # Step 3: Compute the DMD gradient (DMD paper eq. 7).
        grad = (pred_fake_image - pred_real_image)

        # TODO: Change the normalizer for causal teacher
        if normalization:
            # Step 4: Gradient normalization (DMD paper eq. 8).
            p_real = (estimated_clean_image_or_video - pred_real_image)
            if normalization_mask is None:
                normalizer = torch.abs(p_real).mean(dim=[1, 2, 3, 4], keepdim=True)
            else:
                mask = normalization_mask.to(
                    device=p_real.device, dtype=p_real.dtype
                )
                if mask.ndim == 2:
                    mask = mask[:, :, None, None, None]
                mask = mask.expand_as(p_real)
                normalizer = (torch.abs(p_real) * mask).sum(
                    dim=[1, 2, 3, 4], keepdim=True
                ) / mask.sum(dim=[1, 2, 3, 4], keepdim=True).clamp(min=1.0)
            grad = grad / normalizer.clamp(min=1.0e-4)
        grad = torch.nan_to_num(grad)

        if normalization_mask is None:
            grad_metric = torch.mean(torch.abs(grad))
        else:
            metric_mask = normalization_mask.to(device=grad.device, dtype=grad.dtype)
            if metric_mask.ndim == 2:
                metric_mask = metric_mask[:, :, None, None, None]
            metric_mask = metric_mask.expand_as(grad)
            grad_metric = (torch.abs(grad) * metric_mask).sum() / metric_mask.sum().clamp(min=1.0)
        return grad, {
            "dmdtrain_gradient_norm": grad_metric.detach(),
            "timestep": timestep.detach()
        }

    def compute_distribution_matching_loss(
        self,
        image_or_video: torch.Tensor,
        conditional_dict: dict,
        unconditional_dict: dict,
        gradient_mask: Optional[torch.Tensor] = None,
        denoised_timestep_from: int = 0,
        denoised_timestep_to: int = 0
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the DMD loss (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - gradient_mask: a boolean tensor with the same shape as image_or_video indicating which pixels to compute loss .
        Output:
            - dmd_loss: a scalar tensor representing the DMD loss.
            - dmd_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        original_latent = image_or_video

        batch_size, num_frame = image_or_video.shape[:2]

        with torch.no_grad():
            # Step 1: Randomly sample timestep based on the given schedule and corresponding noise
            min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
            max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
            timestep = self._get_timestep(
                min_timestep,
                max_timestep,
                batch_size,
                num_frame,
                self.num_frame_per_block,
                uniform_timestep=True
            )

            # TODO:should we change it to `timestep = self.scheduler.timesteps[timestep]`?
            if self.timestep_shift > 1:
                timestep = self.timestep_shift * \
                    (timestep / 1000) / \
                    (1 + (self.timestep_shift - 1) * (timestep / 1000)) * 1000
            timestep = timestep.clamp(self.min_step, self.max_step)

            noise = torch.randn_like(image_or_video)
            noisy_latent = self.scheduler.add_noise(
                image_or_video.flatten(0, 1),
                noise.flatten(0, 1),
                timestep.flatten(0, 1)
            ).detach().unflatten(0, (batch_size, num_frame))

            # Step 2: Compute the KL grad
            grad, dmd_log_dict = self._compute_kl_grad(
                noisy_image_or_video=noisy_latent,
                estimated_clean_image_or_video=original_latent,
                timestep=timestep,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                normalization_mask=(
                    None
                    if gradient_mask is None
                    else gradient_mask.to(dtype=torch.float32)
                ),
            )

        if gradient_mask is not None:
            # Useless if we set always 21 latent frames
            dmd_loss = 0.5 * F.mse_loss(original_latent.double(
            )[gradient_mask], (original_latent.double() - grad.double()).detach()[gradient_mask], reduction="mean")
        else:
            dmd_loss = 0.5 * F.mse_loss(original_latent.double(
            ), (original_latent.double() - grad.double()).detach(), reduction="mean")
        return dmd_loss, dmd_log_dict

    def serialized_rollout(
        self,
        *,
        batch_size: int,
        latent_height: int,
        latent_width: int,
        segment_frames: int,
        total_frames: int,
        conditional_dict: dict,
        episode_state: Optional[dict],
        score_context_frames: int,
        with_grad: bool,
    ) -> SerializedRolloutResult:
        """Generate exactly one bounded segment of a persistent episode."""

        if self.inference_pipeline is None:
            self._initialize_inference_pipeline()
        noise = torch.randn(
            batch_size,
            segment_frames,
            16,
            latent_height,
            latent_width,
            device=self.device,
            dtype=self.dtype,
        )
        return self.inference_pipeline.rollout_serialized(
            noise=noise,
            conditional_dict=conditional_dict,
            total_frames=total_frames,
            episode_state=episode_state,
            score_context_frames=score_context_frames,
            with_grad=with_grad,
        )

    @staticmethod
    def _serialized_frame_mask(
        video: torch.Tensor,
        context_frames: int,
        supervised_frames: Optional[int] = None,
    ) -> torch.Tensor:
        mask = torch.ones_like(video, dtype=torch.bool)
        if supervised_frames is None or int(supervised_frames) <= 0:
            supervised_frames = int(video.shape[1]) - int(context_frames)
        supervised_frames = int(supervised_frames)
        if not 0 < supervised_frames <= int(video.shape[1]):
            raise ValueError(
                "serialized supervised_frames must lie in [1, score_frames], "
                f"got {supervised_frames} for {video.shape[1]} frames"
            )
        masked_prefix = int(video.shape[1]) - supervised_frames
        if masked_prefix:
            mask[:, :masked_prefix] = False
        if not bool(mask.any().item()):
            raise ValueError("serialized score window contains no supervised frames")
        return mask

    def _prepare_serialized_score_video(
        self,
        rollout: SerializedRolloutResult,
        *,
        require_generator_graph: bool,
    ) -> torch.Tensor:
        """Build Wan's canonical 21-latent bidirectional score window.

        A local window that starts inside a causal-Wan latent stream cannot use
        its first interior video latent as an image latent.  Following
        LongLive/Echo-Infinity, decode the complete retained prefix through that
        boundary, take the boundary pixel frame, and encode it again as a
        standalone image latent.  The remaining 20 video latents are kept
        verbatim, preserving their generator graph for DMD.
        """

        cached = rollout.prepared_score_video
        if cached is not None:
            return cached if require_generator_graph else cached.detach()

        fallback = (
            rollout.gradient_score_video
            if require_generator_graph else rollout.score_video
        )
        raw = rollout.score_reencode_video
        if raw is None:
            raw = fallback
        if raw is None:
            raise ValueError("serialized rollout does not contain a score tensor")
        if not require_generator_graph:
            raw = raw.detach()

        expected = int(self.num_training_frames)
        if expected != 21:
            raise ValueError(
                "serialized Wan score-window re-encoding requires "
                f"num_training_frames=21, got {expected}"
            )
        if int(rollout.score_start_frame) == 0:
            video = raw[:, -expected:]
        else:
            if self.vae is None:
                raise RuntimeError(
                    "non-origin serialized score windows require load_vae=true "
                    "for Wan temporal-VAE boundary re-encoding"
                )
            if raw.shape[1] <= expected - 1:
                raise ValueError(
                    "non-origin score re-encoding requires preceding raw latent "
                    f"history; got only {raw.shape[1]} frames"
                )
            # Everything up to the final 20 latents is decoded so the selected
            # pixel frame has the correct causal temporal-VAE history.  The VAE
            # bridge is a value-only boundary; LongLive likewise does not
            # backpropagate through decode/encode.
            with torch.no_grad():
                prefix_pixels = self.vae.decode_to_pixel(
                    raw[:, :-(expected - 1)].detach()
                )
                boundary_frame = prefix_pixels[:, -1:].to(self.dtype)
                boundary_frame = boundary_frame.permute(0, 2, 1, 3, 4)
                image_latent = self.vae.encode_to_latent(boundary_frame).to(
                    device=raw.device, dtype=raw.dtype
                )
            video = torch.cat([image_latent, raw[:, -(expected - 1):]], dim=1)

        if video.shape[1] != expected:
            raise RuntimeError(
                f"prepared score video must contain {expected} latents, got "
                f"{video.shape[1]}"
            )
        # Generator and critic consume the same score clip in the trainer. Cache
        # this value so the expensive temporal-VAE boundary conversion happens
        # once; critic regression uses only its detached view.
        rollout.prepared_score_video = video
        return video if require_generator_graph else video.detach()

    def serialized_generator_loss(
        self,
        rollout: SerializedRolloutResult,
        *,
        conditional_dict: dict,
        unconditional_dict: dict,
    ) -> Tuple[torch.Tensor, dict]:
        """DMD on Pass1 values with the serial Pass2 graph; mask overlap."""

        if rollout.gradient_score_video is None:
            raise ValueError(
                "serialized generator loss requires a gradient-enabled replay "
                "exit prediction"
            )
        video = self._prepare_serialized_score_video(
            rollout, require_generator_graph=True
        )
        mask = self._serialized_frame_mask(
            video,
            rollout.context_frames,
            rollout.supervised_frames,
        )
        loss, metrics = self.compute_distribution_matching_loss(
            image_or_video=video,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            gradient_mask=mask,
            denoised_timestep_from=rollout.denoised_timestep_from,
            denoised_timestep_to=rollout.denoised_timestep_to,
        )
        metrics.update(
            {
                "dmd_loss": loss.detach(),
                "score_window_frames": int(video.shape[1]),
                "score_context_frames": int(rollout.context_frames),
                "supervised_frames": int(rollout.supervised_frames),
            }
        )
        return loss, metrics

    def serialized_critic_loss(
        self,
        rollout: SerializedRolloutResult,
        *,
        conditional_dict: dict,
    ) -> Tuple[torch.Tensor, dict]:
        """Regress the fake score on the detached Pass1 episode sample.

        Wan's bidirectional score wrappers use one timestep for the complete
        window. Therefore the detached overlap and the new frames receive the
        same noise level, while only new frames contribute to the objective.
        """

        generated = self._prepare_serialized_score_video(
            rollout, require_generator_graph=False
        )
        batch, frames = generated.shape[:2]
        timestep = self._get_timestep(
            self.min_score_timestep,
            self.num_train_timestep,
            batch,
            frames,
            self.num_frame_per_block,
            uniform_timestep=True,
        )
        if self.timestep_shift > 1:
            timestep = (
                self.timestep_shift * (timestep / 1000)
                / (1 + (self.timestep_shift - 1) * (timestep / 1000))
                * 1000
            )
        timestep = timestep.clamp(self.min_step, self.max_step)
        noise = torch.randn_like(generated)
        noisy = self.scheduler.add_noise(
            generated.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1),
        ).unflatten(0, (batch, frames))
        # Match the short-stage critic contract exactly.  The wrapper's second
        # output is x0; convert that x0 with the generator scheduler before the
        # flow-regression objective.  Loading a paired short critic and silently
        # switching to its raw flow head changes the learned target contract.
        _, pred_fake_x0 = self.fake_score(
            noisy_image_or_video=noisy,
            conditional_dict=conditional_dict,
            timestep=timestep,
        )
        if self.args.denoising_loss_type != "flow":
            raise ValueError("serialized long stage currently requires denoising_loss_type=flow")
        from utils.wan_wrapper import WanDiffusionWrapper
        flow_pred = WanDiffusionWrapper._convert_x0_to_flow_pred(
            scheduler=self.scheduler,
            x0_pred=pred_fake_x0.flatten(0, 1),
            xt=noisy.flatten(0, 1),
            timestep=timestep.flatten(0, 1),
        ).unflatten(0, (batch, frames))
        target = noise.float() - generated.float()
        frame_mask = self._serialized_frame_mask(
            generated,
            rollout.context_frames,
            rollout.supervised_frames,
        )[:, :, 0, 0, 0]
        mask = frame_mask[:, :, None, None, None].expand_as(flow_pred)
        loss = F.mse_loss(flow_pred.float()[mask], target[mask], reduction="mean")
        return loss, {
            "critic_loss": loss.detach(),
            "critic_timestep": timestep.detach(),
            "score_window_frames": frames,
            "score_context_frames": int(rollout.context_frames),
            "supervised_frames": int(rollout.supervised_frames),
        }

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and compute the DMD loss.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - generator_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        # Step 1: Unroll generator to obtain fake videos
        pred_image, gradient_mask, denoised_timestep_from, denoised_timestep_to = self._run_generator(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            initial_latent=initial_latent
        )

        # Step 2: Compute the DMD loss
        dmd_loss, dmd_log_dict = self.compute_distribution_matching_loss(
            image_or_video=pred_image,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            gradient_mask=gradient_mask,
            denoised_timestep_from=denoised_timestep_from,
            denoised_timestep_to=denoised_timestep_to
        )

        return dmd_loss, dmd_log_dict

    def critic_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and train the critic with generated samples.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - critic_log_dict: a dictionary containing the intermediate tensors for logging.
        """

        # Step 1: Run generator on backward simulated noisy input
        with torch.no_grad():
            generated_image, _, denoised_timestep_from, denoised_timestep_to = self._run_generator(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                initial_latent=initial_latent
            )

        # Step 2: Compute the fake prediction
        min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
        max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
        critic_timestep = self._get_timestep(
            min_timestep,
            max_timestep,
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=True
        )

        if self.timestep_shift > 1:
            critic_timestep = self.timestep_shift * \
                (critic_timestep / 1000) / (1 + (self.timestep_shift - 1) * (critic_timestep / 1000)) * 1000

        critic_timestep = critic_timestep.clamp(self.min_step, self.max_step)

        critic_noise = torch.randn_like(generated_image)
        noisy_generated_image = self.scheduler.add_noise(
            generated_image.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, image_or_video_shape[:2])

        _, pred_fake_image = self.fake_score(
            noisy_image_or_video=noisy_generated_image,
            conditional_dict=conditional_dict,
            timestep=critic_timestep
        )

        # Step 3: Compute the denoising loss for the fake critic
        if self.args.denoising_loss_type == "flow":
            from utils.wan_wrapper import WanDiffusionWrapper
            flow_pred = WanDiffusionWrapper._convert_x0_to_flow_pred(
                scheduler=self.scheduler,
                x0_pred=pred_fake_image.flatten(0, 1),
                xt=noisy_generated_image.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            )
            pred_fake_noise = None
        else:
            flow_pred = None
            pred_fake_noise = self.scheduler.convert_x0_to_noise(
                x0=pred_fake_image.flatten(0, 1),
                xt=noisy_generated_image.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            ).unflatten(0, image_or_video_shape[:2])

        denoising_loss = self.denoising_loss_func(
            x=generated_image.flatten(0, 1),
            x_pred=pred_fake_image.flatten(0, 1),
            noise=critic_noise.flatten(0, 1),
            noise_pred=pred_fake_noise,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=critic_timestep.flatten(0, 1),
            flow_pred=flow_pred
        )

        # Step 5: Debugging Log
        critic_log_dict = {
            "critic_timestep": critic_timestep.detach()
        }

        return denoising_loss, critic_log_dict

    @torch.no_grad()
    def _prepare_generator_input(self, ode_latent: torch.Tensor, tf=False, causal = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given a tensor containing the whole ODE sampling trajectories,
        randomly choose an intermediate timestep and return the latent as well as the corresponding timestep.
        Input:
            - ode_latent: a tensor containing the whole ODE sampling trajectories [batch_size, num_denoising_steps, num_frames, num_channels, height, width].
        Output:
            - noisy_input: a tensor containing the selected latent [batch_size, num_frames, num_channels, height, width].
            - timestep: a tensor containing the corresponding timestep [batch_size].
        """
        batch_size, num_denoising_steps, num_frames, num_channels, height, width = ode_latent.shape

        # Step 1: Randomly choose a timestep for each frame
        uniform_timestep = tf or (not causal)
        print(f'uniform_timestep is {uniform_timestep}')
        index = self._get_timestep(
            0,
            len(self.denoising_step_list),
            batch_size,
            num_frames,
            self.num_frame_per_block,
            uniform_timestep=uniform_timestep
        )
        print(f'before self._process_timestep(index), index is {index}')
        if self.args.i2v:
            index[:, 0] = len(self.denoising_step_list) - 1

        noisy_input = torch.gather(
            ode_latent, dim=1,
            index=index.reshape(batch_size, 1, num_frames, 1, 1, 1).expand(
                -1, -1, -1, num_channels, height, width).to(self.device)
        ).squeeze(1)

        timestep = self.denoising_step_list[index].to(self.device)
        print(f'index is {index}, timestep is {timestep}')
    

        return noisy_input, timestep
