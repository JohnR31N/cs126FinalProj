import numpy as np
import pytest
import torch

from saliency_screen_study import weights_from_map
from svhn_gaussian_study import gaussian_signals
from svhn_three_seed_study import ARMS, rgb_weights


def test_rgb_weights_recover_old_formula_in_nchw_channel_order():
    saliency = torch.zeros(2, 1024)
    saliency[0, 4*32+8] = 1
    signals, _ = gaussian_signals(saliency)
    for arm in ARMS:
        actual = rgb_weights(signals, arm).reshape(2, 3, 1024)
        spatial = torch.ones_like(saliency) if arm == "uniform" else weights_from_map(signals[arm])
        for channel in range(3):
            torch.testing.assert_close(actual[:, channel], spatial, atol=0, rtol=0)
        np.testing.assert_allclose(actual.mean((1, 2)).numpy(), 1, atol=1e-6)
    torch.testing.assert_close(rgb_weights(signals, "adaptive_product")[1], torch.ones(3072), atol=0, rtol=0)
    with pytest.raises(ValueError):
        rgb_weights(signals, "unknown")
