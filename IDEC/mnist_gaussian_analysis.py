"""Audit MNIST transfer results and compare the same recipe's saved SVHN pilot."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import csv_write
from clean_neighborhood_study import normalized_digest
from consensus_verify import independent_scores
from external_analysis import check_manifest, metrics, vector
from gaussian_transfer_analysis import training_mapping
from idec_final.utils import ROOT, save_json, sha256
from mnist_gaussian_study import ARMS, SOURCES, STUDY, config
from svhn_gaussian_study import ARMS as SVHN_NEW_ARMS, SOURCES as SVHN_SOURCES
from svhn_saliency_study import SOURCES as SVHN_PARENT_SOURCES


def scored(labels, clusters, training_map):
    mapping = training_mapping(clusters, labels, 10)
    values = metrics(labels, clusters, mapping)
    oracle = independent_scores(labels, clusters)
    for key in ("acc_pct", "nmi", "ari"):
        np.testing.assert_allclose(values[key], oracle[key], atol=1e-12, rtol=0)
    return dict(test_hungarian_acc_pct=values["acc_pct"], nmi=values["nmi"], ari=values["ari"],
                occupied=values["occupied"], train_mapped_acc_pct=float(100*np.mean(training_map[clusters] == labels)))


def svhn_reference():
    parent, extension = ROOT/"svhn_saliency/results", ROOT/"svhn_gaussian/results"
    check_manifest(parent, "svhn_rgb", SVHN_PARENT_SOURCES)
    evidence = check_manifest(extension, "svhn_rgb", SVHN_SOURCES)
    assert evidence["evaluation_sha256"] == sha256(parent/"evaluation.npz")
    with np.load(parent/"evaluation.npz") as data:
        train_y, test_y = data["train_class"], data["test_class"]
    rows, hashes = [], {}
    for arm in ARMS:
        folder = extension if arm in SVHN_NEW_ARMS else parent
        path = folder/f"{arm}_0.npz"
        with np.load(path) as data:
            train = vector(data["train"], 73257)
            test = vector(data["test"], 26032)
            rows.append(dict(dataset="svhn", arm=arm, seed=0, n_fit=73257, n_test=26032,
                             **scored(test_y, test, training_mapping(train, train_y, 10))))
        hashes[arm] = sha256(path)
    return rows, hashes


def analyze(results, output):
    evidence = check_manifest(results, "mnist", SOURCES)
    assert evidence["config"] == config() and evidence["arms"] == list(ARMS)
    assert evidence["sigma"] == 7 and evidence["floor"] == .25
    assert evidence["saliency"] == "frequency_grayscale" and evidence["weighting_stage"] == "pretrain_and_clustering"
    assert evidence["svhn_recipe_manifest_sha256_lf"] == normalized_digest(ROOT/"svhn_gaussian/results/manifest.json")
    assert {p.name for p in results.glob("*.npz")} == {f"{arm}_0.npz" for arm in ARMS} | {"evaluation.npz", "preview.npz"}
    with np.load(results/"evaluation.npz") as saved:
        train_y, test_y = vector(saved["train_class"], 60000), vector(saved["test_class"], 10000)
        np.testing.assert_array_equal(saved["train_ids"], np.random.default_rng(126).permutation(60000))
        np.testing.assert_array_equal(saved["test_ids"], np.arange(10000))
    rows, diagnostics, times, details = [], [], [], {}
    for arm in ARMS:
        path = results/f"{arm}_0.npz"
        record = json.loads((results/f"{arm}_0.json").read_text())
        assert record["predictions_sha256"] == sha256(path) and record["evaluation_sha256"] == sha256(results/"evaluation.npz")
        with np.load(path) as data:
            saved = dict(data)
        splits = ("train", "test", "marked", "redraw")
        assert set(saved) == {"centers", *splits, *(s+"_embedding" for s in splits)}
        for split in splits:
            count = 60000 if split == "train" else 10000
            pred = vector(saved[split], count)
            z = saved[split+"_embedding"]
            assert z.shape == (count, 10) and np.isfinite(z).all()
            nearest = np.concatenate([np.square(part[:, None].astype(np.float64)-saved["centers"]).sum(2).argmin(1)
                                      for part in np.array_split(z, 64)])
            np.testing.assert_array_equal(pred, nearest)
        mapping = training_mapping(saved["train"], train_y, 10)
        for split in splits[1:]:
            row = dict(dataset="mnist", arm=arm, seed=0, split=split, n_fit=60000, n_test=10000,
                       **scored(test_y, saved[split], mapping))
            rows.append(row)
            if split == "test":
                print(f"{arm:18} clean ACC={row['test_hungarian_acc_pct']:.4f} NMI={row['nmi']:.5f} ARI={row['ari']:.5f}")
        changed = saved["marked_embedding"].astype(np.float64)-saved["redraw_embedding"]
        variance = float(np.var(saved["marked_embedding"], axis=0, dtype=np.float64).sum())
        diagnostics.append(dict(arm=arm, redraw_flip_pct=float(100*np.mean(saved["marked"] != saved["redraw"])),
                                normalized_embedding_change=None if variance <= 1e-12 else float(np.square(changed).sum(1).mean()/(2*variance))))
        details[arm] = dict(train_mapping=mapping.tolist(),
                            cluster_sizes={s: np.bincount(saved[s], minlength=10).tolist() for s in splits},
                            latent_total_variance={s: float(np.var(saved[s+"_embedding"], axis=0, dtype=np.float64).sum()) for s in splits})
        times.append(dict(arm=arm, pretrain_seconds=record["pretrain_seconds"], refinement_seconds=record["refinement_seconds"]))
    output.mkdir(parents=True, exist_ok=True)
    csv_write(output/"results.csv", rows)
    csv_write(output/"diagnostics.csv", diagnostics)
    csv_write(output/"timing.csv", times)
    save_json(output/"details.json", details)
    reference, reference_hashes = svhn_reference()
    primary = [{k: v for k, v in row.items() if k != "split"} for row in rows if row["split"] == "test"]
    csv_write(output/"cross_dataset.csv", [*primary, *reference])
    contrasts = []
    for split in ("test", "marked", "redraw"):
        scores = {r["arm"]: r for r in rows if r["split"] == split}
        for other in ARMS[:-1]:
            contrasts.append(dict(split=split, first="adaptive_product", second=other,
                                  delta_hungarian_acc_pp=scores["adaptive_product"]["test_hungarian_acc_pct"]-scores[other]["test_hungarian_acc_pct"],
                                  delta_train_mapped_acc_pp=scores["adaptive_product"]["train_mapped_acc_pct"]-scores[other]["train_mapped_acc_pct"],
                                  delta_nmi=scores["adaptive_product"]["nmi"]-scores[other]["nmi"],
                                  delta_ari=scores["adaptive_product"]["ari"]-scores[other]["ari"]))
    csv_write(output/"contrasts.csv", contrasts)
    save_json(output/"verification.json", dict(mnist_rows_verified=len(rows), svhn_rows_verified=len(reference),
                                                metrics_oracle="Independent contingency-table ACC/NMI/ARI",
                                                svhn_prediction_sha256=reference_hashes))
    figure(results, output)


def figure(results, output):
    with np.load(results/"preview.npz") as data:
        values = dict(data)
    fig, axes = plt.subplots(3, 5, figsize=(10, 6.4))
    names = ("Input + center", "Saliency only", "Adaptive Gaussian", "Fixed G x S", "Adaptive G x S")
    for row in range(3):
        for col, key in enumerate(("images", "saliency_both", "adaptive", "fixed_product", "adaptive_product")):
            ax = axes[row, col]
            ax.imshow(values[key][row].reshape(28, 28), cmap="gray" if col == 0 else "viridis",
                      vmin=0 if col == 0 else .25, vmax=1 if col == 0 else 4)
            if col == 0:
                ax.plot(*values["centers"][row], marker="+", color="red", markersize=12)
                ax.set_ylabel(f"Test ID {values['ids'][row]}")
            if row == 0:
                ax.set_title(names[col], fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("MNIST transfer: reconstruction weights on a common 0.25 to 4+ scale\nSaliency centroid; Gaussian sigma = 7 pixels; first three test images", fontsize=11)
    fig.tight_layout()
    fig.savefig(output/"weights.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY/"results")
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    analyze(args.results, args.output)
