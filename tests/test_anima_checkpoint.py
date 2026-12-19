import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import load_file
from torch import nn

from library import anima_utils


class TinyDiT(nn.Module):
    def __init__(self, num_blocks=1, **kwargs):
        super().__init__()
        self.blocks = nn.Sequential(*(nn.Linear(4, 4) for _ in range(num_blocks)))

    def forward(self, x):
        return self.blocks(x)


@pytest.mark.parametrize("compiled", [False, True])
def test_anima_checkpoint_round_trip(tmp_path, monkeypatch, compiled):
    # Keep the real checkpoint writer, key conversion and loader, but avoid allocating the full DiT.
    monkeypatch.setattr(anima_utils.anima_models, "Anima", TinyDiT)
    accelerator = Accelerator(cpu=True)
    model = TinyDiT()
    dit = torch.compile(model, backend="eager") if compiled else model
    inputs = torch.randn(2, 4)
    expected = dit(inputs)

    path = str(tmp_path / "anima.safetensors")
    unwrapped = anima_utils.unwrap_anima_model_for_save(accelerator, dit)
    anima_utils.save_anima_model(path, unwrapped.state_dict(), {})
    assert set(load_file(path)) == {"net.blocks.0.weight", "net.blocks.0.bias"}

    restored = anima_utils.load_anima_model(
        "cpu", path, "torch", False, "cpu", torch.float32
    )
    torch.testing.assert_close(restored(inputs), expected)
