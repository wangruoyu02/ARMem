"""Inference cache lifetime and clean-context updates must preserve the rollout."""

from types import SimpleNamespace

import torch

from pipeline.memory_causal_inference import MemoryCausalInferencePipeline


class Generator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(
            sink_size=3, blocks=[SimpleNamespace(self_attn=SimpleNamespace())],
        )
        self.calls = []

    def initial_memory(self, batch, device, dtype):
        return torch.zeros(batch, 2, 4, device=device, dtype=dtype)

    def memory_chunk(self, noisy_image_or_video, conditional_dict, memory_hist,
                     memory_live, read_cache, write_cache, update_cache,
                     crossattn_cache, **kwargs):
        prompt = conditional_dict["prompt_embeds"]
        entry = crossattn_cache[0]
        if entry["is_init"]:
            assert torch.equal(entry["context"], prompt), "stale prompt cache"
        else:
            entry.update(is_init=True, context=prompt.clone())
        self.calls.append({"cache": crossattn_cache, "update": update_cache, **kwargs})
        return {
            "pred_x0": noisy_image_or_video * .5 + prompt.mean(),
            "memory_x0": None if memory_live is None else memory_live * .5 + memory_hist,
            "read_cache": read_cache, "write_cache": write_cache,
        }


def pipeline():
    result = MemoryCausalInferencePipeline.__new__(MemoryCausalInferencePipeline)
    torch.nn.Module.__init__(result)
    result.generator = Generator()
    result.num_layers = 1
    result.block_size = 3
    result.context_noise = 0
    result.rope_horizon = 21
    result.steps = torch.tensor([900., 600., 300., 100.])
    result.scheduler = SimpleNamespace(
        timesteps=result.steps, sigmas=result.steps / 1000,
        add_noise=lambda x, noise, t: .5 * x + .5 * noise,
    )
    return result


def test_text_cache_is_shared_across_steps_bootstrap_and_i2v_anchor_but_not_prompts():
    model = pipeline()
    noise = torch.zeros(1, 6, 1, 1, 1)
    first_cache = None
    for prompt in (1., 2.):
        model.generator.calls.clear()
        result = model.inference(
            noise, conditional_dict={"prompt_embeds": torch.tensor([prompt])},
            initial_latent=torch.zeros(1, 1, 1, 1, 1),
            return_latents=True, decode_output=False,
        )
        calls = model.generator.calls
        # Anchor + 2*4 denoise + 4 bootstrap + one useful clean cache update.
        assert len(calls) == 14
        assert len({id(call["cache"]) for call in calls}) == 1
        assert sum(call["update"] for call in calls) == 2
        assert sum(call.get("memory_timestep") is not None for call in calls) == 4
        assert calls[0]["cache"] is not first_cache
        first_cache = calls[0]["cache"]
        assert result.shape == (1, 7, 1, 1, 1)
    assert model.generator.model.inference_metadata_on_cpu is True
    assert model.generator.model.blocks[0].self_attn.inference_metadata_on_cpu is True


def test_clean_final_cache_update_is_skipped_for_t2v():
    model = pipeline()
    result = model.inference(
        torch.zeros(1, 21, 1, 1, 1),
        conditional_dict={"prompt_embeds": torch.ones(1)},
        return_latents=True, decode_output=False,
    )
    assert result.shape[1] == 21
    assert len(model.generator.calls) == 38  # 7*4 + 4 bootstrap + 6 cache updates
    assert sum(call["update"] for call in model.generator.calls) == 6
