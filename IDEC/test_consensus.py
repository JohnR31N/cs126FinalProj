import copy

import numpy as np
import pytest
import torch

from consensus_saliency import (SETTINGS, augmented_views, consensus_signal, consensus_statistics,
                                maps_for_batch, normalize_saliency, reconstruction_weights, spectral_map)
from consensus_study import arm_weights
from idec_final.model import Autoencoder
from saliency_reweight_study import refine
from varied_study import finetune


def test_loss_scale_matches_direct_ratio_and_rgb_channel_order():
    signal = torch.tensor([[0., .2, 1., .5], [.4, .7, .1, 0.]])
    error = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).square()/37
    raw = .25+.75*signal
    expected = ((error*raw[:, None]).sum((1, 2))/(3*raw.sum(1))).mean()
    weights = reconstruction_weights(signal).repeat(1, 3)
    torch.testing.assert_close((error.flatten(1)*weights).mean(), expected)
    torch.testing.assert_close(weights.mean(1), torch.ones(2))


def test_uniform_scores_recover_original_idec_exactly():
    torch.manual_seed(8)
    images = torch.rand(37, 16)
    model, centers = Autoencoder([16, 8, 3]), torch.randn(3, 3)
    cfg = dict(lr=.001, batch_size=10, target_interval=2, updates=5, gamma=.1)
    reference = copy.deepcopy(model)
    expected, _ = finetune(reference, centers, images, images, cfg)
    actual = refine(model, centers, images, reconstruction_weights(torch.full_like(images, .6)), cfg)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_missing_values_are_not_zero_saliency_and_families_have_equal_mass():
    scores = torch.tensor([[[.1, .1, float("nan")]], [[.3, .3, .8]], [[.9, .9, .2]]])
    valid = torch.isfinite(scores)
    mean, variance, supported = consensus_statistics(scores, valid, ["a", "a", "b"], 2, 2)
    np.testing.assert_allclose(mean.numpy(), [[.55, .55, .5]], atol=1e-7)
    np.testing.assert_allclose(variance.numpy(), [[.1275, .1275, .09]], atol=1e-7)
    assert supported.all()
    _, _, unsupported = consensus_statistics(scores, valid, ["a", "a", "b"], 3, 2)
    assert not unsupported[0, 2]
    weight = reconstruction_weights(mean, unsupported)
    assert weight[0, 2] == 1
    torch.testing.assert_close(weight.mean(1), torch.ones(1))


def test_no_evidence_or_degenerate_scores_give_uniform_weights():
    x = torch.ones(2, 1, 28, 28)
    result = maps_for_batch(x, torch.Generator().manual_seed(2))
    assert not result["supported"].any()
    torch.testing.assert_close(arm_weights("consensus", result), torch.ones(2, 784), atol=0, rtol=0)
    score, valid = normalize_saliency(torch.ones(2, 784), torch.rand_like(x))
    assert not valid.any()
    torch.testing.assert_close(reconstruction_weights(score, valid), torch.ones_like(score))
    torch.testing.assert_close(reconstruction_weights(torch.zeros(2, 5)), torch.ones(2, 5))


def test_variance_penalty_does_not_rescale_away_and_weights_are_detached():
    mean = torch.tensor([[.8, .8]], requires_grad=True)
    score = consensus_signal(mean, torch.tensor([[0., .1]]))
    assert score[0, 0] == .8 and score[0, 1] < .2
    weights = reconstruction_weights(score)
    assert weights[0, 0] > weights[0, 1] and not weights.requires_grad


def test_spatial_shuffle_preserves_each_images_exact_weight_histogram():
    generator = torch.Generator().manual_seed(3)
    maps = dict(mean=torch.rand(7, 23, generator=generator), variance=torch.rand(7, 23, generator=generator)/20,
                supported=torch.ones(7, 23, dtype=torch.bool))
    original, shuffled = arm_weights("consensus", maps), arm_weights("shuffled", maps)
    assert not torch.equal(original, shuffled)
    torch.testing.assert_close(original.sort(1).values, shuffled.sort(1).values, atol=0, rtol=0)
    torch.testing.assert_close(shuffled, arm_weights("shuffled", maps), atol=0, rtol=0)


def test_spectral_residual_normalization_matches_independent_numpy_oracle():
    from scipy.ndimage import uniform_filter
    pixels = np.random.default_rng(7).uniform(.1, .9, (2, 3, 12, 12)).astype(np.float32)
    expected = []
    for sample in pixels:
        spectrum = np.fft.fft2(sample.astype(np.float64).mean(0))
        amplitude = np.log(np.maximum(np.abs(spectrum), 1e-8))
        residual = amplitude-uniform_filter(amplitude, size=3, mode="wrap")
        response = np.fft.ifft2(np.exp(residual+1j*np.angle(spectrum)))
        raw = uniform_filter(np.abs(response)**2, size=3, mode="mirror").reshape(-1)
        expected.append(np.clip((raw-raw.min())/(np.quantile(raw, .99)-raw.min()), 0, 1))
    actual, valid = spectral_map(torch.from_numpy(pixels))
    assert valid.all()
    np.testing.assert_allclose(actual.numpy(), expected, atol=3e-5, rtol=3e-5)


def test_views_are_reproducible_nonmixing_and_keep_coordinate_grid():
    pixels = torch.zeros(2, 3, 12, 12)
    pixels[0, :, 5, 7], pixels[1, :, 3, 4] = 1, 1
    first = augmented_views(pixels, torch.Generator().manual_seed(55))
    second = augmented_views(pixels, torch.Generator().manual_seed(55))
    assert len(first) == 6
    for (family, repeat, view), other in zip(first, second, strict=True):
        assert view.shape == pixels.shape and 0 <= view.min() <= view.max() <= 1
        torch.testing.assert_close(view, other[2], atol=0, rtol=0)
        assert torch.equal(view.mean(1).flatten(1).argmax(1), torch.tensor([5*12+7, 3*12+4]))
    assert [name for name, _, _ in first] == [name for name in SETTINGS["families"] for _ in range(2)]


@pytest.mark.parametrize("signal", [torch.tensor([[float("nan")]]), torch.tensor([[-1.]]), torch.tensor([[1.1]])])
def test_invalid_weight_scores_are_rejected(signal):
    with pytest.raises(ValueError):
        reconstruction_weights(signal)
