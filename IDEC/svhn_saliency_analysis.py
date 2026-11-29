"""Independently rescore the full SVHN seed-0 pilot from saved cluster IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import csv_write
from external_analysis import check_manifest, metrics, vector
from gaussian_transfer_analysis import training_mapping
from idec_final.utils import ROOT, save_json, sha256
from svhn_saliency_study import ARMS, SOURCES, STUDY, config


def analyze(results, output):
    evidence = check_manifest(results, "svhn_rgb", SOURCES)
    cfg = config()
    assert evidence["config"] == cfg and evidence["arms"] == list(ARMS)
    expected = {f"{arm}_0.npz" for arm in ARMS} | {"evaluation.npz", "preview.npz"}
    assert {p.name for p in results.glob("*.npz")} == expected
    with np.load(results/"evaluation.npz") as saved:
        assert set(saved.files) == {"train_ids", "test_ids", "train_class", "test_class"}
        train_y = vector(saved["train_class"], 73257)
        test_y = vector(saved["test_class"], 26032)
        np.testing.assert_array_equal(saved["train_ids"], np.random.default_rng(126).permutation(73257))
        np.testing.assert_array_equal(saved["test_ids"], np.arange(26032))
    map_evidence = json.loads((results/"map_evidence.json").read_text())
    assert map_evidence["evaluation_sha256"] == sha256(results/"evaluation.npz")
    assert map_evidence["shape"] == [73257, 1024] and map_evidence["dtype"] == "float32"
    rows, details = [], {}
    for arm in ARMS:
        path = results/f"{arm}_0.npz"
        with np.load(path) as saved:
            assert set(saved.files) == {"train", "test"}
            train, test = vector(saved["train"], 73257), vector(saved["test"], 26032)
        mapping = training_mapping(train, train_y, 10)
        # This second mapping is a separately labelled benchmark convention.
        test_mapping = training_mapping(test, test_y, 10)
        row = dict(arm=arm, seed=0, n_fit=len(train), n_test=len(test),
                   **metrics(test_y, test, mapping),
                   train_acc_pct=100*np.mean(mapping[train] == train_y),
                   test_hungarian_acc_pct=100*np.mean(test_mapping[test] == test_y),
                   assignments_sha256=sha256(path))
        rows.append(row)
        details[arm] = dict(train_mapping=mapping.tolist(), test_mapping=test_mapping.tolist(),
                            train_cluster_sizes=np.bincount(train, minlength=10).tolist(),
                            test_cluster_sizes=np.bincount(test, minlength=10).tolist(),
                            test_confusion_cluster_by_class=np.bincount(
                                test.astype(np.int64)*10+test_y, minlength=100).reshape(10, 10).tolist())
        print(f'{arm:20} ACC={row["acc_pct"]:.4f} test-Hungarian={row["test_hungarian_acc_pct"]:.4f} NMI={row["nmi"]:.5f} ARI={row["ari"]:.5f}')
    baseline = rows[0]
    for row in rows:
        row["acc_delta_vs_uniform_pp"] = row["acc_pct"]-baseline["acc_pct"]
    details["class_counts"] = dict(train=np.bincount(train_y, minlength=10).tolist(),
                                    test=np.bincount(test_y, minlength=10).tolist())
    details["test_majority_acc_pct"] = float(100*np.bincount(test_y).max()/len(test_y))
    details["n_student_seeds"] = 1
    details["tests"] = "No significance test: one student seed."
    output.mkdir(parents=True, exist_ok=True)
    csv_write(output/"results.csv", rows)
    save_json(output/"diagnostics.json", details)
    figure(results, output)
    print(f'Majority-class diagnostic: {details["test_majority_acc_pct"]:.4f}%')


def figure(results, output):
    with np.load(results/"preview.npz") as saved:
        assert set(saved.files) == {"ids", "images", "saliency", "weights"}
        np.testing.assert_array_equal(saved["ids"], np.arange(16))
        x = saved["images"].transpose(0, 2, 3, 1)
        s = saved["saliency"].reshape(-1, 32, 32)
        w = saved["weights"].reshape(-1, 32, 32)
    assert x.shape == (16, 32, 32, 3) and np.isfinite(w).all() and np.min(w) >= .25-1e-6
    np.testing.assert_allclose(w.mean((1, 2)), 1, atol=1e-6)
    fig, axes = plt.subplots(4, 6, figsize=(10.5, 7))
    for n in range(8):
        row, start = n//2, (n % 2)*3
        for off, (values, cmap) in enumerate(((x[n], None), (s[n], "magma"), (w[n], "viridis"))):
            ax = axes[row, start+off]
            kwargs = dict(vmin=.25, vmax=3) if off == 2 else {}
            ax.imshow(values, cmap=cmap, **kwargs)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title((f"Test image {n}", "Contrast saliency", "Weight (0.25 to 3+)")[off], fontsize=9)
    fig.suptitle("SVHN: content-dependent reconstruction weights, without a location prior", fontsize=12)
    fig.tight_layout()
    fig.savefig(output/"saliency_preview.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY/"results")
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    analyze(args.results, args.output)
