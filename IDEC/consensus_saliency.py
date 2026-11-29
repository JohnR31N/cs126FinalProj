"""Label-free, frozen consensus maps for a controlled reconstruction experiment."""
import torch
from torch.nn import functional as F

from geometry_study import SCALE
from saliency_screen_study import visual_map


SETTINGS = dict(map_seed=16126, shuffle_seed=42126, batch_size=512,
                families=["photometric", "blur", "noise"], views_per_family=2,
                brightness=[.9, 1.1], contrast=[.9, 1.1], blur_sigma=[.4, .8],
                noise_std=[.01, .03], percentile=.99, beta=20., rho=.25,
                min_observations=4, min_families=3)


def normalize_saliency(raw, pixels, percentile=.99):
    """Cap at a fixed percentile; reject constant maps and constant input images."""
    if raw.ndim != 2 or not torch.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Saliency must be finite, nonnegative and flattened per image.")
    raw = raw.detach().float()
    low = raw.amin(1, keepdim=True)
    width = raw.quantile(percentile, dim=1, keepdim=True)-low
    valid = (width > 1e-6*raw.amax(1, keepdim=True).clamp_min(1e-12))
    valid &= pixels.flatten(1).std(1, keepdim=True, correction=0) > 1e-6
    score = ((raw-low)/width.clamp_min(1e-12)).clamp(0, 1)
    return torch.where(valid, score, 0), valid.expand_as(score)


def spectral_map(pixels):
    """Reuse this repository's native-resolution SR adaptation on NCHW [0,1]."""
    raw = visual_map(pixels.flatten(1)*SCALE, "spectral", tuple(pixels.shape[1:]))
    return normalize_saliency(raw, pixels, SETTINGS["percentile"])


def augmented_views(pixels, generator):
    """No resampling, crop, mixing, segmentation or change of image coordinates."""
    n, channels, _, _ = pixels.shape

    def uniform(bounds, shape):
        return (torch.rand(shape, generator=generator)*(bounds[1]-bounds[0])+bounds[0]).to(pixels.device)

    views = []
    for family in SETTINGS["families"]:
        for repeat in range(SETTINGS["views_per_family"]):
            if family == "photometric":
                brightness = uniform(SETTINGS["brightness"], (n, 1, 1, 1))
                contrast = uniform(SETTINGS["contrast"], (n, 1, 1, 1))
                mean = pixels.mean((1, 2, 3), keepdim=True)
                view = ((pixels-mean)*contrast+mean)*brightness
            elif family == "blur":
                sigma = uniform(SETTINGS["blur_sigma"], (n, 1, 1))
                axis = torch.arange(-2, 3, device=pixels.device)
                radius = axis[:, None].square()+axis[None, :].square()
                kernel = torch.exp(-radius/(2*sigma.square()))
                kernel = kernel/kernel.sum((1, 2), keepdim=True)
                kernel = kernel[:, None].repeat_interleave(channels, 0)
                padded = F.pad(pixels, (2,)*4, mode="reflect")
                view = F.conv2d(padded.reshape(1, n*channels, *padded.shape[-2:]),
                                kernel, groups=n*channels).reshape_as(pixels)
            else:
                std = uniform(SETTINGS["noise_std"], (n, 1, 1, 1))
                noise = torch.randn(pixels.shape, generator=generator).to(pixels.device)
                view = pixels+std*noise
            views.append((family, repeat, view.clamp(0, 1)))
    return views


def consensus_statistics(scores, valid, families, min_observations=4, min_families=3):
    """Equal family mass, population variance, and explicit observation support.

    Inputs have shape views x images x pixels. Missing observations never act as
    zero-valued scores. The present experiment has no geometric missing regions.
    """
    if scores.shape != valid.shape or scores.ndim != 3 or len(families) != len(scores):
        raise ValueError("Scores, visibility and family identifiers must align.")
    if valid.dtype != torch.bool or not torch.isfinite(scores[valid]).all():
        raise ValueError("Visible scores must be finite and visibility boolean.")
    means, seconds, available = [], [], []
    for family in dict.fromkeys(families):
        ids = [i for i, name in enumerate(families) if name == family]
        mask = valid[ids]
        values = torch.where(mask, scores[ids], 0)
        count = mask.sum(0)
        means.append(values.sum(0)/count.clamp_min(1))
        seconds.append(values.square().sum(0)/count.clamp_min(1))
        available.append(count > 0)
    present = torch.stack(available)
    family_count = present.sum(0)
    mean = torch.stack(means).sum(0)/family_count.clamp_min(1)
    variance = (torch.stack(seconds).sum(0)/family_count.clamp_min(1)-mean.square()).clamp_min(0)
    supported = (valid.sum(0) >= min_observations) & (family_count >= min_families)
    return mean.detach(), variance.detach(), supported


def reconstruction_weights(signal, supported=None, rho=.25):
    """Normalize (rho + (1-rho)*C), not rho + (1-rho)*normalize(C).

    Unsupported locations receive neutral effective weight one. Supported pixels
    average to one, so the complete image also has mean weight one.
    """
    if not 0 < rho <= 1 or signal.ndim != 2 or not torch.isfinite(signal).all():
        raise ValueError("Expected finite 2D scores and 0 < rho <= 1.")
    if (signal < 0).any() or (signal > 1).any():
        raise ValueError("Normalized scores must lie in [0,1].")
    signal = signal.detach().float()
    supported = torch.ones_like(signal, dtype=torch.bool) if supported is None else supported
    if supported.shape != signal.shape or supported.dtype != torch.bool:
        raise ValueError("Support must be a boolean array matching the scores.")
    raw = rho+(1-rho)*signal
    count = supported.sum(1, keepdim=True)
    mean = torch.where(supported, raw, 0).sum(1, keepdim=True)/count.clamp_min(1)
    return torch.where(supported, raw/mean.clamp_min(1e-12), 1).detach()


def maps_for_batch(pixels, generator, keep_views=False):
    single, original_valid = spectral_map(pixels)
    views = augmented_views(pixels, generator)
    extracted = [spectral_map(view) for _, _, view in views]
    scores = torch.stack([x[0] for x in extracted])
    valid = torch.stack([x[1] for x in extracted]) & original_valid[None]
    families = [name for name, _, _ in views]
    mean, variance, supported = consensus_statistics(
        scores, valid, families, SETTINGS["min_observations"], SETTINGS["min_families"])
    result = dict(single=single, mean=mean, variance=variance, supported=supported,
                  single_supported=original_valid)
    if keep_views:
        result.update(views=torch.stack([v for _, _, v in views]), view_maps=scores, visibility=valid)
    return result


def consensus_signal(mean, variance):
    return mean*torch.exp(-SETTINGS["beta"]*variance)
