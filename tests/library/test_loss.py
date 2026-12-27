from types import SimpleNamespace

import pytest
import torch

from library.loss import get_huber_threshold_if_needed


@pytest.mark.parametrize("loss_type", ["huber", "smooth_l1"])
@pytest.mark.parametrize("huber_c", [0.1, 0.5, 1.0])
@pytest.mark.parametrize("huber_scale", [0.25, 1.0, 3.0])
def test_snr_huber_scale(loss_type, huber_c, huber_scale):
    args = SimpleNamespace(
        loss_type=loss_type,
        huber_schedule="snr",
        huber_c=huber_c,
        huber_scale=huber_scale,
    )
    scheduler = SimpleNamespace(alphas_cumprod=torch.tensor([1.0, 0.5, 0.0]))
    thresholds = get_huber_threshold_if_needed(args, torch.tensor([0, 1, 2]), scheduler)

    # sigma = 0, 1, infinity: scale sets the upper threshold and c its lower ratio.
    expected = huber_scale * torch.tensor([1.0, huber_c + (1 - huber_c) / 4, huber_c])
    torch.testing.assert_close(thresholds, expected)
