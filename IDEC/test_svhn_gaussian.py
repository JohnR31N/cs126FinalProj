import numpy as np
import torch

from saliency_screen_study import weights_from_map
from svhn_gaussian_study import gaussian_signals


def test_adaptive_center_and_gaussian_against_scalar_oracle():
    s = torch.zeros(2, 32, 32)
    s[0, 4, 8] = 1
    s[0, 12, 24] = 3
    signals, center = gaussian_signals(s.flatten(1))
    torch.testing.assert_close(center, torch.tensor([[20., 10.], [15.5, 15.5]]), atol=0, rtol=0)
    for row, (cx, cy) in enumerate(center.numpy()):
        for y, x in ((0, 0), (10, 20), (31, 31)):
            expected = np.exp(-((x-cx)**2+(y-cy)**2)/128)
            np.testing.assert_allclose(signals["adaptive"][row, y*32+x], expected, atol=1e-7)
    torch.testing.assert_close(weights_from_map(signals["adaptive_product"])[1], torch.ones(1024))


def test_uniform_saliency_equates_fixed_and_adaptive_centers():
    signals, _ = gaussian_signals(torch.ones(3, 1024))
    torch.testing.assert_close(signals["adaptive_product"], signals["fixed_product"], atol=0, rtol=0)


def test_salient_distractor_can_move_center():
    s = torch.zeros(1, 32, 32)
    s[0, 16, 16] = 1
    _, original = gaussian_signals(s.flatten(1))
    s[0, 3, 29] = 4
    _, shifted = gaussian_signals(s.flatten(1))
    assert shifted[0, 0] > original[0, 0] and shifted[0, 1] < original[0, 1]
