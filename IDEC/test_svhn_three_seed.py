import numpy as np
import pytest
import torch

from saliency_screen_study import weights_from_map
from svhn_gaussian_study import gaussian_signals
from svhn_three_seed_study import ARMS, rgb_weights
from svhn_three_seed_analysis import summarize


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


def test_summary_pairs_seed_ids_and_uses_sample_standard_deviation():
    values = {"uniform": [10., 20., 30.], "adaptive": [11., 19., 31.], "adaptive_product": [9., 22., 33.]}
    rows = [dict(arm=a, seed=s, test_hungarian_acc_pct=v[s], nmi=v[s]/100, ari=v[s]/200,
                 train_mapped_acc_pct=v[s]-1) for a, v in values.items() for s in range(3)]
    summary, paired, contrasts = summarize(list(reversed(rows)))
    ordinary = next(r for r in summary if r["arm"] == "uniform")
    assert ordinary["test_hungarian_acc_pct_mean"] == 20
    assert ordinary["test_hungarian_acc_pct_sd"] == 10
    comparison = next(r for r in contrasts if r["first"] == "adaptive" and r["second"] == "uniform"
                      and r["metric"] == "test_hungarian_acc_pct")
    np.testing.assert_allclose(comparison["mean_delta"], 1/3, atol=1e-12)
    np.testing.assert_allclose(comparison["sample_sd_delta"], 1.1547005383792515, atol=1e-12)
    assert (comparison["wins"], comparison["ties"], comparison["losses"]) == (2, 0, 1)
    assert len(paired) == 9 and len(contrasts) == 12
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    with pytest.raises(ValueError):
        summarize(rows[:-1]+[rows[0]])
