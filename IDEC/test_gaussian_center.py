import numpy as np
import torch
import pytest

from gaussian_center_study import reconstruction_weights
from gaussian_center_analysis import summarize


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


def test_four_arm_summary_matches_seeds_and_uses_sample_sd():
    rows = []
    for dataset in ('mnist', 'svhn'):
        for arm in ('uniform', 'fixed', 'adaptive', 'adaptive_product'):
            for seed in (0, 1, 2):
                value = [1., 3., 5.][seed] if arm == 'adaptive' else 1.
                rows.append(dict(dataset=dataset, arm=arm, seed=seed,
                                 test_hungarian_acc_pct=value, nmi=value, ari=value, train_mapped_acc_pct=value))
    summary, paired, contrasts = summarize(rows[::-1])
    row = next(r for r in summary if r['dataset']=='mnist' and r['arm']=='adaptive')
    assert row['test_hungarian_acc_pct_mean'] == 3 and row['test_hungarian_acc_pct_sd'] == 2
    contrast = next(r for r in contrasts if r['dataset']=='svhn' and r['first']=='adaptive'
                    and r['second']=='fixed' and r['metric']=='test_hungarian_acc_pct')
    assert contrast['mean_delta'] == 2 and contrast['sample_sd_delta'] == 2
    assert (contrast['wins'], contrast['ties'], contrast['losses']) == (2, 1, 0)
    with pytest.raises(ValueError):
        summarize(rows[:-1]+[rows[0]])
