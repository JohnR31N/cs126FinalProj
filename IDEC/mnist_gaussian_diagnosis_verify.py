"""Independently recover diagnosis summaries from the saved per-image evidence."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from idec_final.utils import save_json
from mnist_gaussian_study import ARMS, STUDY as PARENT
from mnist_gaussian_diagnosis import STUDY


def rows(path):
    return list(csv.DictReader(path.open()))


def close(actual, recorded):
    np.testing.assert_allclose(actual, float(recorded), rtol=2e-6, atol=1e-5)


def verify(output):
    with np.load(PARENT/"results/evaluation.npz") as d:
        y = d["test_class"]
    probes = rows(output/"linear_probes.csv")
    assert len(probes) == 10
    with np.load(output/"probe_predictions.npz") as saved:
        for row in probes:
            arm, task = row["arm"], row["task"]
            prefix = f"{arm}_{task}"
            ids = saved[f"{task}_test_ids"]
            with np.load(PARENT/"results"/f"{arm}_0.npz") as data:
                z = data["test_embedding"][ids]
            logits = ((z-saved[prefix+"_mean"])/saved[prefix+"_scale"])@saved[prefix+"_coef"].T+saved[prefix+"_intercept"]
            choice = (logits[:, 0] > 0).astype(int) if logits.shape[1] == 1 else logits.argmax(1)
            pred = saved[prefix+"_classes"][choice]
            np.testing.assert_array_equal(pred, saved[prefix])
            close(100*np.mean(pred == y[ids]), row["test_acc_pct"])
    concentration = rows(output/"weight_concentration.csv")
    assert len(concentration) == len(ARMS) and {r["arm"] for r in concentration} == set(ARMS)
    for row in concentration:
        with np.load(output/f"{row['arm']}_weight_statistics.npz") as d:
            assert all(v.shape == (60000,) and np.isfinite(v).all() for v in d.values())
            close(d["effective_pixels"].mean(dtype=np.float64), row["effective_pixels_mean"])
            close(d["top_79_pixel_weight_mass_pct"].mean(dtype=np.float64), row["top_10pct_weight_mass_pct"])
            close(d["max_weight"].max(), row["max_weight"])
            np.testing.assert_allclose(d["total_weight"], 784, rtol=1e-6, atol=1e-4)
            count_sum, mass_sum = np.zeros(60000), np.zeros(60000)
            for group in ("dark", "dim", "bright"):
                count, mass = d[group+"_count"], d[group+"_weight"]
                count_sum += count
                mass_sum += mass
                close(count.sum()/(60000*784), row[group+"_pixel_fraction"])
                close(mass.sum(dtype=np.float64)/d["total_weight"].sum(dtype=np.float64), row[group+"_weight_mass_fraction"])
                close(mass.sum(dtype=np.float64)/count.sum(), row[group+"_mean_weight"])
            np.testing.assert_array_equal(count_sum, 784)
            np.testing.assert_allclose(mass_sum, d["total_weight"], rtol=1e-6, atol=1e-4)
    errors = rows(output/"reconstruction_errors.csv")
    assert len(errors) == 20
    for row in errors:
        with np.load(output/f"{row['arm']}_reconstruction_errors.npz") as d:
            name = row["intensity_bin"]
            counts, sse = d[name+"_count"], d[name+"_sse"]
            assert counts.shape == sse.shape == (10000,) and np.isfinite(sse).all() and (sse >= 0).all()
            assert int(counts.sum()) == int(row["pixel_count"])
            close(sse.sum(dtype=np.float64)/counts.sum(), row["mse"])
    confusions = json.loads((output/"confusions.json").read_text())
    recalls = rows(output/"per_digit.csv")
    assert len(recalls) == 50
    for row in recalls:
        k = int(row["digit"])
        matrix = np.array(confusions[row["arm"]]["true_rows_predicted_columns"])
        assert matrix.sum() == 10000 and matrix[k, k] == int(row["correct"])
        close(100*matrix[k, k]/matrix[k].sum(), row["recall_pct"])
    return dict(probes_replayed_from_saved_coefficients=10, weight_summaries_checked=5,
                reconstruction_cells_checked=20, per_digit_rows_checked=50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = verify(args.input)
    save_json(args.output or args.input/"summary_verification.json", result)
    print(json.dumps(result, indent=2))
