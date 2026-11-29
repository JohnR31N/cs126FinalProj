"""Rescore the adaptive-Gaussian saliency extension and its frozen SVHN baselines."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import csv_write
from clean_neighborhood_study import normalized_digest
from external_analysis import check_manifest, metrics, vector
from gaussian_transfer_analysis import training_mapping
from idec_final.utils import save_json, sha256
from svhn_gaussian_study import ARMS, BASE, PARENT, SOURCES, STUDY, config


def analyze(results, output):
    parent = PARENT/"results"
    evidence = check_manifest(results, "svhn_rgb", SOURCES)
    previous = check_manifest(parent, "svhn_rgb", BASE)
    assert evidence["config"] == previous["config"] == config()
    assert evidence["arms"] == list(ARMS) and evidence["sigma"] == 8 and evidence["floor"] == .25
    assert evidence["parent_manifest_sha256_lf"] == normalized_digest(parent/"manifest.json")
    assert evidence["evaluation_sha256"] == sha256(parent/"evaluation.npz")
    for arm, digest in evidence["baseline_sha256"].items():
        assert digest == sha256(parent/f"{arm}_0.npz")
    assert {p.name for p in results.glob("*.npz")} == {f"{arm}_0.npz" for arm in ARMS} | {"preview.npz"}
    map_evidence = json.loads((results/"map_evidence.json").read_text())
    assert map_evidence["saliency_sha256"] == json.loads((parent/"map_evidence.json").read_text())["saliency_sha256"]
    with np.load(parent/"evaluation.npz") as saved:
        train_y, test_y = vector(saved["train_class"], 73257), vector(saved["test_class"], 26032)
        np.testing.assert_array_equal(saved["train_ids"], np.random.default_rng(126).permutation(73257))
        np.testing.assert_array_equal(saved["test_ids"], np.arange(26032))
    rows, details = [], {}
    for arm in ("uniform", "saliency_both", *ARMS):
        folder = results if arm in ARMS else parent
        path = folder/f"{arm}_0.npz"
        with np.load(path) as saved:
            assert set(saved.files) == {"train", "test"}
            train, test = vector(saved["train"], 73257), vector(saved["test"], 26032)
        mapping = training_mapping(train, train_y, 10)
        test_mapping = training_mapping(test, test_y, 10)
        rows.append(dict(arm=arm, seed=0, n_fit=len(train), n_test=len(test),
                         reused_baseline=arm not in ARMS, **metrics(test_y, test, mapping),
                         train_acc_pct=100*np.mean(mapping[train] == train_y),
                         test_hungarian_acc_pct=100*np.mean(test_mapping[test] == test_y),
                         assignments_sha256=sha256(path)))
        details[arm] = dict(train_mapping=mapping.tolist(), test_mapping=test_mapping.tolist(),
                            test_cluster_sizes=np.bincount(test, minlength=10).tolist())
    for row in rows:
        row["acc_delta_vs_uniform_pp"] = row["acc_pct"]-rows[0]["acc_pct"]
        print(f'{row["arm"]:20} ACC={row["acc_pct"]:.4f} test-Hungarian={row["test_hungarian_acc_pct"]:.4f} NMI={row["nmi"]:.5f} ARI={row["ari"]:.5f}')
    candidate = rows[-1]
    contrasts = [dict(first="adaptive_product", second=r["arm"], seed=0,
                       delta_acc_pp=candidate["acc_pct"]-r["acc_pct"],
                       delta_nmi=candidate["nmi"]-r["nmi"], delta_ari=candidate["ari"]-r["ari"])
                 for r in rows[:-1]]
    output.mkdir(parents=True, exist_ok=True)
    csv_write(output/"results.csv", rows)
    csv_write(output/"contrasts.csv", contrasts)
    save_json(output/"diagnostics.json", details)
    figure(results, output)


def figure(results, output):
    parent = PARENT/"results"
    with np.load(parent/"preview.npz") as saved:
        images = saved["images"].transpose(0, 2, 3, 1)
        saliency = saved["weights"].reshape(-1, 32, 32)
    with np.load(results/"preview.npz") as saved:
        assert set(saved.files) == {*ARMS, "centers"}
        centers = saved["centers"]
        weights = [saved[arm].reshape(-1, 32, 32) for arm in ARMS]
    for array in weights:
        assert np.isfinite(array).all() and array.min() >= .25-1e-6
        np.testing.assert_allclose(array.mean((1, 2)), 1, atol=1e-6)
    fig, axes = plt.subplots(4, 5, figsize=(11, 8.5))
    headings = ("Image + estimated center", "Saliency only", "Adaptive Gaussian", "Fixed Gaussian x S", "Adaptive Gaussian x S")
    for n in range(4):
        for j, array in enumerate((images, saliency, *weights)):
            ax = axes[n, j]
            ax.imshow(array[n], **({} if j == 0 else dict(cmap="viridis", vmin=.25, vmax=3)))
            if j == 0:
                ax.plot(*centers[n], marker="+", color="red", markersize=13, markeredgewidth=1.5)
                ax.set_ylabel(f"Test ID {n}", fontsize=10)
            if n == 0:
                ax.set_title(headings[j], fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("SVHN reconstruction weights: common display scale 0.25 to 3+\nRed + is the saliency centroid; Gaussian width is fixed at 8 pixels", fontsize=12)
    fig.tight_layout()
    fig.savefig(output/"weights.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY/"results")
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    analyze(args.results, args.output)
