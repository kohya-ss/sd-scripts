from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file


@pytest.fixture
def merge(monkeypatch):
    # The CLI imports lora_flux from the script directory.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "networks"))
    from networks.flux_merge_lora import merge, setup_parser

    def run():
        args = setup_parser().parse_args(
            [
                "--models",
                "a.safetensors",
                "b.safetensors",
                "--ratios",
                "0.25",
                "0.75",
                "--save_to",
                "out.safetensors",
            ]
        )
        merge(args)

    return run


def test_peft_lora_without_alpha(tmp_path, monkeypatch, merge):
    monkeypatch.chdir(tmp_path)
    prefix = "transformer.single_transformer_blocks.0.attn.to_k"
    weights = {
        f"{prefix}.lora_A.weight": torch.ones(2, 4),
        f"{prefix}.lora_B.weight": torch.ones(4, 2),
    }
    for path in ("a.safetensors", "b.safetensors"):
        save_file(weights, path)

    with pytest.raises(
        ValueError, match="PEFT.*merged LoRA.*--flux_model.*--diffusers.*full model"
    ):
        merge()
    assert not Path("out.safetensors").exists()


def test_native_lora_without_alpha(tmp_path, monkeypatch, merge):
    monkeypatch.chdir(tmp_path)
    weights = {
        "block.lora_down.weight": torch.ones(2, 4),
        "block.lora_up.weight": torch.ones(4, 2),
    }
    save_file(weights, "a.safetensors")
    save_file({k: 3 * v for k, v in weights.items()}, "b.safetensors")

    merge()

    merged = load_file("out.safetensors")
    assert merged["block.alpha"].item() == 2
    for key, value in weights.items():
        torch.testing.assert_close(merged[key], 2.5 * value)
