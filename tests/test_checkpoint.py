from collections import OrderedDict

import pytest
import torch

from common.utils.checkpoint import (
    classify_checkpoint,
    extract_generator_state_dict,
    load_generator_state_dict,
    normalize_state_dict_keys,
)


def _tensor(value: float) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.float32)


@pytest.mark.parametrize("container", [None, "generator", "model", "generator_ema"])
def test_extracts_all_parent_checkpoint_shapes(container):
    raw = {"model._fsdp_wrapped_module.blocks.0.weight": _tensor(1)}
    checkpoint = raw if container is None else {container: raw, "step": 7}

    state, info = extract_generator_state_dict(checkpoint, return_info=True)

    assert list(state) == ["model.blocks.0.weight"]
    assert info.source_key == ("raw" if container is None else container)
    assert info.checkpoint_kind == "parent"


def test_auto_prefers_online_unless_checkpoint_marks_ema_source():
    checkpoint = {
        "generator": {"model.weight": _tensor(1)},
        "generator_ema": {"model.weight": _tensor(2)},
    }
    assert extract_generator_state_dict(checkpoint)["model.weight"].item() == 1

    checkpoint["generator_source"] = "ema"
    state, info = extract_generator_state_dict(checkpoint, return_info=True)
    assert state["model.weight"].item() == 2
    assert info.source_key == "generator_ema"


def test_explicit_generator_weights_and_missing_ema_are_clear():
    model_only = {"model": {"model.weight": _tensor(3)}}
    # A parent `model` wrapper is another spelling of online generator weights.
    assert extract_generator_state_dict(model_only, "online")["model.weight"].item() == 3
    with pytest.raises(ValueError, match="generator_ema"):
        extract_generator_state_dict(model_only, "ema")


def test_normalizes_all_known_wrapper_segments():
    raw = OrderedDict(
        {
            "module._orig_mod.model._checkpoint_wrapped_module.blocks.0."
            "_fsdp_wrapped_module.weight": _tensor(1)
        }
    )
    assert list(normalize_state_dict_keys(raw)) == ["model.blocks.0.weight"]


def test_normalization_rejects_colliding_wrapped_and_unwrapped_keys():
    raw = {
        "model.weight": _tensor(1),
        "model._fsdp_wrapped_module.weight": _tensor(2),
    }
    with pytest.raises(ValueError, match="collision"):
        normalize_state_dict_keys(raw)


def test_wrapper_only_metadata_normalizes_to_root_without_crashing():
    raw = OrderedDict({"module._fsdp_wrapped_module.weight": _tensor(1)})
    raw._metadata = OrderedDict(
        {
            "": {"version": 1},
            "module": {"version": 2},
            "module._fsdp_wrapped_module": {"version": 3},
        }
    )

    normalized = normalize_state_dict_keys(raw)

    assert list(normalized) == ["weight"]
    # The true canonical root wins over wrapper-only aliases.
    assert normalized._metadata[""] == {"version": 1}


def test_distinguishes_parent_from_memory_experiment_checkpoint():
    parent = {"generator": {"model.blocks.0.weight": _tensor(1)}}
    memory = {
        "generator": {
            "model.blocks.0.weight": _tensor(1),
            "model.memory_interface.memory_init": _tensor(2),
            "model.blocks.0.memory_read_lora.q.a.weight": _tensor(3),
        }
    }

    assert classify_checkpoint(parent) == "parent"
    assert classify_checkpoint(memory) == "memory"
    with pytest.raises(ValueError, match="cannot resume"):
        extract_generator_state_dict(parent, expected_kind="memory")
    with pytest.raises(ValueError, match="already contains readout memory"):
        extract_generator_state_dict(memory, expected_kind="parent")
    assert extract_generator_state_dict(memory, expected_kind="memory")


def test_outer_optimizer_tensor_does_not_turn_checkpoint_into_raw_state_dict():
    checkpoint = {
        "generator": {"model.weight": _tensor(1)},
        "rng_state": _tensor(99),
        "optimizer": {"state": {}},
    }
    state, info = extract_generator_state_dict(checkpoint, return_info=True)
    assert list(state) == ["model.weight"]
    assert info.source_key == "generator"


def test_load_accepts_checkpoint_directory(tmp_path):
    checkpoint_dir = tmp_path / "checkpoint_model_000010"
    checkpoint_dir.mkdir()
    torch.save(
        {"generator": {"model._fsdp_wrapped_module.weight": _tensor(4)}},
        checkpoint_dir / "model.pt",
    )
    state = load_generator_state_dict(checkpoint_dir)
    assert state["model.weight"].item() == 4
