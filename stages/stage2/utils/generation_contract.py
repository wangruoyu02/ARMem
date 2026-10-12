"""Strict v916 generation contract, extracted from the original sweep entry."""

from typing import Any, Mapping

from omegaconf import OmegaConf


def validate_generation_metadata(checkpoint: Any, config) -> None:
    if not isinstance(checkpoint, Mapping):
        raise TypeError("readout checkpoint must be a mapping with generation_config")
    metadata = checkpoint.get("generation_config")
    if not isinstance(metadata, Mapping):
        raise ValueError("checkpoint has no generation_config; refusing unverified memory inference")
    expected = {
        "num_frame_per_block": int(config.num_frame_per_block),
        "sink_size": int(config.model_kwargs.sink_size),
        "local_attn_size": int(config.model_kwargs.local_attn_size),
        "num_memory_tokens": int(config.num_memory_tokens),
        "memory_dim": int(config.memory_dim),
        "first_write_block": 0,
        "clean_first_block_memory_bootstrap": True,
        "memory_write_policy": "bootstrap_after_clean_first_block",
        "current_reads_noisy_memory": False,
        "relative_rope_horizon_frames": int(config.relative_rope_horizon_frames),
        "stream_total_latent_frames": int(config.stream_total_latent_frames),
        "stream_first_segment_latent_frames": int(config.stream_first_segment_latent_frames),
        "stream_new_latent_choices": [int(value) for value in config.stream_new_latent_choices],
        "stream_new_latent_weights": [float(value) for value in config.stream_new_latent_weights],
        "stream_min_new_latent_frames": int(config.stream_min_new_latent_frames),
        "stream_score_overlap_frames": int(config.stream_score_overlap_frames),
        "stream_supervised_new_latent_frames": int(config.stream_supervised_new_latent_frames),
        "stream_teacher_max_latent_frames": int(config.stream_teacher_max_latent_frames),
        "stream_state_ownership": "shared_same_segment",
        "stream_cache_state": "detached_boundary_sgf_replay_kv",
        "sgf_replay_mode": str(config.sgf_replay_mode),
        "score_boundary_encoding": "wan_temporal_vae_image_latent",
        "student_timestep_shift": float(config.timestep_shift),
        "score_wrapper_timestep_shift": float(config.score_timestep_shift),
        "critic_flow_contract": "wrapper_x0_to_student_scheduler_flow",
        "parent_sink_size": int(config.parent_sink_size),
        "parent_local_attn_size": int(config.parent_local_attn_size),
        "cache_topology_migration": "none",
        "long_lora": {
            "enabled": bool(config.long_lora.enabled),
            "rank": int(config.long_lora.rank),
            "alpha": float(config.long_lora.alpha),
            "dropout": float(config.long_lora.dropout),
            "generator_block": "CausalWanAttentionBlock/all_Linear",
            "critic_block": "WanAttentionBlock/all_Linear",
        },
    }
    mismatches = {
        key: (metadata.get(key, "<missing>"), value)
        for key, value in expected.items() if metadata.get(key, "<missing>") != value
    }
    if mismatches:
        details = ", ".join(
            f"{key}: checkpoint={actual!r}, inference={wanted!r}"
            for key, (actual, wanted) in mismatches.items())
        raise ValueError(f"checkpoint/inference generation contract mismatch: {details}")
    saved_config = checkpoint.get("config")
    if not isinstance(saved_config, Mapping):
        raise ValueError("checkpoint has no resolved training config for inference validation")
    inference_config = OmegaConf.to_container(config, resolve=True)
    if not isinstance(inference_config, Mapping):
        raise TypeError("resolved inference config is not a mapping")

    def nested_get(mapping: Mapping[str, Any], path: tuple[str, ...]):
        value: Any = mapping
        for key in path:
            if not isinstance(value, Mapping) or key not in value:
                return "<missing>"
            value = value[key]
        return value

    contract_paths = (
        ("causal",), ("image_or_video_shape",), ("num_training_frames",),
        ("num_frame_per_block",), ("independent_first_frame",),
        ("denoising_step_list",), ("warp_denoising_step",), ("context_noise",),
        ("relative_rope_horizon_frames",), ("long_training_mode",),
        ("stream_state_ownership",), ("stream_cache_state",),
        ("stream_total_latent_frames",), ("stream_first_segment_latent_frames",),
        ("stream_new_latent_choices",), ("stream_new_latent_weights",),
        ("stream_min_new_latent_frames",), ("stream_score_overlap_frames",),
        ("stream_supervised_new_latent_frames",), ("stream_teacher_max_latent_frames",),
        ("sgf_replay_mode",), ("score_timestep_shift",), ("num_memory_tokens",),
        ("memory_dim",), ("memory_lora_rank",), ("memory_lora_alpha",),
        ("long_lora", "enabled"), ("long_lora", "rank"), ("long_lora", "alpha"),
        ("long_lora", "dropout"), ("model_kwargs", "model_name"),
        ("model_kwargs", "timestep_shift"), ("model_kwargs", "local_attn_size"),
        ("model_kwargs", "sink_size"),
    )
    config_mismatches = {}
    for path in contract_paths:
        saved_value = nested_get(saved_config, path)
        inference_value = nested_get(inference_config, path)
        if saved_value != inference_value:
            config_mismatches[".".join(path)] = (saved_value, inference_value)
    if config_mismatches:
        details = ", ".join(
            f"{key}: checkpoint={actual!r}, inference={wanted!r}"
            for key, (actual, wanted) in config_mismatches.items())
        raise ValueError(f"checkpoint/config inference mismatch: {details}")
