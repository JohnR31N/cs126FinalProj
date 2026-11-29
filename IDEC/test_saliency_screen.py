import numpy as np
import pytest
import torch
from scipy.ndimage import convolve

from geometry_study import SCALE
from saliency_screen_study import choose, visual_map, weights_from_map


def test_frequency_matches_independent_convolution():
    image = np.random.default_rng(0).random((28, 28), dtype=np.float32)
    h = np.array([1, 4, 6, 4, 1], dtype=np.float32)/16
    smooth = convolve(image, np.outer(h, h), mode="mirror")
    expected = np.abs(smooth-image.mean())
    actual = visual_map(torch.from_numpy(image).reshape(1, -1)*SCALE, "frequency")
    np.testing.assert_allclose(actual.numpy().reshape(28, 28), expected, atol=3e-7)


def test_border_is_polarity_invariant_and_highlights_off_center_object():
    images = torch.zeros(1, 1, 28, 28)
    images[:, :, 4:10, 4:10] = 1
    a = visual_map(images.flatten(1)*SCALE, "border").reshape(28, 28)
    b = visual_map((1-images).flatten(1)*SCALE, "border").reshape(28, 28)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    assert a[6, 6] == 1 and a[14, 14] == 0


def test_normalization_floor_detachment_and_loss_gradient():
    maps = torch.tensor([[0., 1., 3., 0.], [0., 0., 0., 0.]], requires_grad=True)
    weights = weights_from_map(maps)
    torch.testing.assert_close(weights[0], torch.tensor([.25, 1., 2.5, .25]))
    torch.testing.assert_close(weights[1], torch.ones(4))
    assert not weights.requires_grad
    torch.testing.assert_close(weights, weights_from_map(maps*7))
    reconstructed = torch.ones(2, 4, requires_grad=True)
    (weights*reconstructed.square()).mean().backward()
    torch.testing.assert_close(reconstructed.grad, weights/4)
    with pytest.raises(ValueError):
        weights_from_map(torch.tensor([[float("nan")]]))


@pytest.mark.parametrize("kind", ["frequency", "border", "spectral"])
def test_rgb_map_is_finite_spatial_and_channel_permutation_invariant(kind):
    torch.manual_seed(53)
    x = torch.rand(2, 3, 32, 32)*SCALE
    a = visual_map(x.flatten(1), kind, (3, 32, 32))
    b = visual_map(x.flip(1).flatten(1), kind, (3, 32, 32))
    assert a.shape == (2, 1024) and torch.isfinite(a).all() and (a >= 0).all()
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)


def test_selection_requires_improvement_on_both_views():
    rows = [dict(arm="uniform", acc_pct=70, altered_acc_pct=60),
            dict(arm="frequency_both", acc_pct=90, altered_acc_pct=59),
            dict(arm="border_pretrain", acc_pct=71, altered_acc_pct=61),
            dict(arm="gradient_both", acc_pct=71, altered_acc_pct=61)]
    assert choose(rows)["arm"] == "gradient_both"
    assert choose(rows)["improves_both"]
    assert not choose(rows[:2])["improves_both"]
