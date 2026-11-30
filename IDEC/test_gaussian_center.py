import numpy as np
import torch

from gaussian_center_study import reconstruction_weights


def test_fixed_control_has_correct_midpoint_width_and_rgb_planes():
    images = torch.zeros(2, 3*4*4)
    weights = reconstruction_weights(images, 'fixed', (3, 4, 4))
    yy, xx = np.mgrid[:4, :4]
    signal = np.exp(-((xx-1.5)**2+(yy-1.5)**2)/2)
    expected = .25+.75*signal/signal.mean()
    np.testing.assert_allclose(weights.reshape(2, 3, 4, 4).numpy(),
                               np.broadcast_to(expected, (2, 3, 4, 4)), atol=2e-7, rtol=0)
    torch.testing.assert_close(weights.mean(1), torch.ones(2))


def test_adaptive_constant_image_falls_back_to_same_fixed_control():
    images = torch.zeros(2, 28*28)
    fixed = reconstruction_weights(images, 'fixed', (1, 28, 28))
    adaptive = reconstruction_weights(images, 'adaptive', (1, 28, 28))
    torch.testing.assert_close(fixed, adaptive, atol=1e-6, rtol=0)
    uniform = reconstruction_weights(images, 'uniform', (1, 28, 28))
    torch.testing.assert_close(uniform, torch.ones_like(images))
