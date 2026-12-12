"""Small real Anima LoRA updates, without downloading model weights.

Run on a Mac with: python -m pytest tests/library/test_anima_mps.py -v
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file

from library.anima_models import Anima, LLMAdapterAttention
from library.custom_offloading_utils import BlockSwapConfig
from library.device_utils import get_device_rng_state, set_device_rng_state
from networks.lora_anima import create_network


def test_cpu_rng_does_not_access_cuda():
    with patch('torch.cuda.get_rng_state', side_effect=AssertionError('CUDA accessed')):
        assert get_device_rng_state('cpu') is None
        set_device_rng_state('cpu', None)


def test_mps_rng_dispatch():
    state = torch.tensor([1], dtype=torch.uint8)
    with patch('torch.mps.get_rng_state', return_value=state) as get_state, patch('torch.mps.set_rng_state') as set_state:
        assert get_device_rng_state('mps') is state
        set_device_rng_state('mps', state)
        get_state.assert_called_once_with()
        set_state.assert_called_once_with(state)


def test_mps_rejects_cuda_streaming():
    with pytest.raises(ValueError, match='requires CUDA'):
        BlockSwapConfig.from_args(SimpleNamespace(block_swap_h2d_only=True), torch.device('mps'), True)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='Requires Apple GPU')
def test_mps_rng_roundtrip():
    torch.manual_seed(123)
    state = get_device_rng_state('mps')
    expected = torch.randn(8, device='mps')
    set_device_rng_state('mps', state)
    assert torch.equal(expected, torch.randn(8, device='mps'))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='Requires Apple GPU')
def test_adapter_fully_masked_source_matches_cpu():
    torch.manual_seed(42)
    attention = LLMAdapterAttention(32, 32, 4, 8)
    # Mixed batch: empty negative prompt, ordinary padded prompt, full prompt.
    x = torch.randn(3, 4, 32)
    context = torch.randn(3, 8, 32)
    mask = torch.ones(3, 1, 1, 8, dtype=torch.bool)
    mask[0] = False
    mask[1, :, :, 4:] = False
    expected = attention(x, mask=mask, context=context).detach()
    attention.to('mps')
    actual = attention(x.to('mps'), mask=mask.to('mps'), context=context.to('mps'))
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-4)
    assert torch.count_nonzero(actual[0]) == 0
    actual.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in attention.parameters())


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('checkpointing', [False, True])
def test_anima_lora_training_step(device, checkpointing, tmp_path):
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('Requires Apple GPU')
    torch.manual_seed(42)
    model = Anima(
        max_img_h=8, max_img_w=8, max_frames=1, in_channels=16, out_channels=16,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=True,
        model_channels=128, num_blocks=1, num_heads=4, crossattn_emb_channels=32,
        pos_emb_cls='rope3d', rope_enable_fps_modulation=False,
        use_adaln_lora=True, adaln_lora_dim=16,
    )
    # Fresh AdaLN gates are zero, so they block gradients into the attention
    # layers. Emulate nonzero pretrained modulation weights for this fixture.
    for name, parameter in model.named_parameters():
        if 'adaln_modulation' in name:
            torch.nn.init.normal_(parameter, std=0.02)
    model.requires_grad_(False)
    network = create_network(1.0, 2, 1.0, None, [], model)
    network.apply_to([], model, apply_text_encoder=False)
    model.to(device).train()
    network.to(device).train()
    if checkpointing:
        model.enable_gradient_checkpointing()
    before = {k: v.detach().clone() for k, v in network.named_parameters()}
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3)
    latents = torch.randn(1, 16, 1, 4, 4, device=device)
    context = torch.randn(1, 4, 32, device=device)
    target = torch.randn_like(latents)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(
            latents, torch.ones(1, device=device), context,
            padding_mask=torch.zeros(1, 1, 4, 4, device=device),
        )
        loss = (prediction.float() - target).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in network.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)
        optimizer.step()
    assert all(p.grad is None for p in model.parameters())
    assert any(not torch.equal(before[k], p) for k, p in network.named_parameters())
    output = str(tmp_path / 'anima-lora.safetensors')
    network.save_weights(output, torch.float32, {})
    saved = load_file(output)
    assert saved and all(torch.isfinite(t).all() for t in saved.values())
