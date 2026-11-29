import numpy as np
import torch

from mnist_gaussian_study import gaussian_signals
from saliency_screen_study import weights_from_map
from svhn_gaussian_study import gaussian_signals as svhn_signals


def test_width_generalization_exactly_recovers_the_2190_svhn_formula():
    signal = torch.rand(4, 1024, generator=torch.Generator().manual_seed(71))
    actual, centers = gaussian_signals(signal, 32)
    expected, previous_centers = svhn_signals(signal)
    torch.testing.assert_close(centers, previous_centers, atol=0, rtol=0)
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        torch.testing.assert_close(weights_from_map(actual[key]), weights_from_map(expected[key]), atol=0, rtol=0)


def test_mnist_center_sigma_and_weights_against_numpy_oracle():
    signal = np.zeros((2, 28, 28), dtype=np.float32)
    signal[0, 4, 8], signal[0, 12, 24] = 1, 3
    actual, centers = gaussian_signals(torch.from_numpy(signal.reshape(2, -1)), 28)
    np.testing.assert_array_equal(centers.numpy(), [[20., 10.], [13.5, 13.5]])
    yy, xx = np.indices((28, 28))
    gauss = np.exp(-((xx-20)**2+(yy-10)**2)/(2*7**2))
    product = gauss*signal[0]
    np.testing.assert_allclose(actual["adaptive_product"][0].numpy().reshape(28, 28), product, atol=1e-7)
    weights = weights_from_map(actual["adaptive_product"])
    np.testing.assert_allclose(weights[0].numpy().reshape(28, 28), .25+.75*product/product.mean(), rtol=2e-7)
    torch.testing.assert_close(weights[1], torch.ones(784), atol=0, rtol=0)


def test_mnist_uniform_saliency_equates_fixed_and_adaptive_center():
    signals, centers = gaussian_signals(torch.ones(3, 784), 28)
    torch.testing.assert_close(centers, torch.full((3, 2), 13.5), atol=0, rtol=0)
    torch.testing.assert_close(signals["adaptive_product"], signals["fixed_product"], atol=0, rtol=0)
