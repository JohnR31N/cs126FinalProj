"""Verify and summarize the three matched SVHN seeds without retraining."""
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
from idec_final.utils import save_json, sha256
from svhn_three_seed_study import (ARMS, GAUSSIAN, GAUSSIAN_SOURCES, NEW_SEEDS, PARENT,
                                  PARENT_SOURCES, SEEDS, SOURCES, STUDY, archived_path, config)

METRICS = ("test_hungarian_acc_pct", "nmi", "ari", "train_mapped_acc_pct")
PAIRS = (("adaptive", "uniform"), ("adaptive_product", "uniform"), ("adaptive_product", "adaptive"))


def summarize(rows):
    grid = {(r["arm"], r["seed"]): r for r in rows}
    if len(rows) != 9 or len(grid) != 9 or set(grid) != {(a, s) for a in ARMS for s in SEEDS}:
        raise ValueError("Require exactly one completed row for every method and seed 0/1/2.")
    summary = []
    for arm in ARMS:
        row = dict(arm=arm, n_seeds=3)
        for metric in METRICS:
            values = np.array([grid[arm, seed][metric] for seed in SEEDS], dtype=float)
            row[metric+"_mean"] = float(values.mean())
            row[metric+"_sd"] = float(values.std(ddof=1))
        summary.append(row)
    pairs, pair_summary = [], []
    for first, second in PAIRS:
        current = []
        for seed in SEEDS:
            row = dict(first=first, second=second, seed=seed,
                       **{metric: float(grid[first, seed][metric]-grid[second, seed][metric]) for metric in METRICS})
            pairs.append(row)
            current.append(row)
        for metric in METRICS:
            values = np.array([r[metric] for r in current])
            pair_summary.append(dict(first=first, second=second, metric=metric,
                                     unit="percentage_points" if metric.endswith("pct") else "unitless",
                                     n_seeds=3, mean_delta=float(values.mean()), sample_sd_delta=float(values.std(ddof=1)),
                                     wins=int((values > 0).sum()), ties=int((values == 0).sum()), losses=int((values < 0).sum())))
    return summary, pairs, pair_summary


def score(train_y, test_y, train, test):
    training = training_mapping(train, train_y, 10)
    testing = training_mapping(test, test_y, 10)
    scored = metrics(test_y, test, testing)
    oracle = independent_scores(test_y, test)
    for key in ("acc_pct", "nmi", "ari"):
        np.testing.assert_allclose(scored[key], oracle[key], atol=1e-12, rtol=0)
    return dict(test_hungarian_acc_pct=scored["acc_pct"], nmi=scored["nmi"], ari=scored["ari"],
                train_mapped_acc_pct=float(100*np.mean(training[test] == test_y)),
                train_hungarian_acc_pct=float(100*np.mean(training[train] == train_y)),
                occupied=scored["occupied"]), training, testing


def check_embeddings(saved, include_train):
    centers = saved["centers"]
    assert centers.shape == (10, 10) and centers.dtype == np.float32 and np.isfinite(centers).all()
    variances = {}
    for split in ("train", "test") if include_train else ("test",):
        n = 73257 if split == "train" else 26032
        z = saved[split+"_embedding"]
        assert z.shape == (n, 10) and z.dtype == np.float32 and np.isfinite(z).all()
        nearest = np.concatenate([np.square(part[:, None].astype(np.float64)-centers).sum(2).argmin(1)
                                  for part in np.array_split(z, 80)])
        np.testing.assert_array_equal(nearest, saved[split])
        variances[split] = float(np.var(z, axis=0, dtype=np.float64).sum())
    return variances


def analyze(results, output):
    evidence = check_manifest(results, "svhn_rgb", SOURCES)
    parent = check_manifest(PARENT, "svhn_rgb", PARENT_SOURCES)
    check_manifest(GAUSSIAN, "svhn_rgb", GAUSSIAN_SOURCES)
    assert evidence["config"] == config() and evidence["arms"] == list(ARMS)
    assert evidence["new_seeds"] == [1, 2] and evidence["reused_seeds"] == [0]
    assert evidence["sigma"] == 8 and evidence["floor"] == .25
    assert evidence["weighting_stage"] == "pretrain_and_clustering" and evidence["files"] == parent["files"]
    assert evidence["parent_manifest_sha256_lf"] == normalized_digest(PARENT/"manifest.json")
    assert evidence["gaussian_manifest_sha256_lf"] == normalized_digest(GAUSSIAN/"manifest.json")
    assert evidence["evaluation_sha256"] == sha256(results/"evaluation.npz") == sha256(PARENT/"evaluation.npz")
    expected = {"evaluation.npz"} | {f"{arm}_{seed}.npz" for arm in ARMS for seed in SEEDS}
    expected |= {f"initial_{arm}_{seed}.npz" for arm in ARMS for seed in NEW_SEEDS}
    assert {p.name for p in results.glob("*.npz")} == expected
    map_record = json.loads((results/"map_evidence.json").read_text())
    assert map_record["saliency_sha256"] == json.loads((PARENT/"map_evidence.json").read_text())["saliency_sha256"]
    for arm in ARMS:
        assert map_record["weights"][arm]["minimum"] >= .25
        np.testing.assert_allclose(map_record["weights"][arm]["mean"], 1, atol=1e-6, rtol=0)
    with np.load(results/"evaluation.npz") as saved:
        train_y, test_y = vector(saved["train_class"], 73257), vector(saved["test_class"], 26032)
        np.testing.assert_array_equal(saved["train_ids"], np.random.default_rng(126).permutation(73257))
        np.testing.assert_array_equal(saved["test_ids"], np.arange(26032))
    rows, initial_rows, timings, details = [], [], [], {}
    for seed in SEEDS:
        for arm in ARMS:
            path = results/f"{arm}_{seed}.npz"
            record = json.loads(path.with_suffix(".json").read_text())
            assert record["arm"] == arm and record["seed"] == seed and record["reused"] == (seed == 0)
            assert record["predictions_sha256"] == sha256(path)
            assert record["evaluation_sha256"] == sha256(results/"evaluation.npz")
            with np.load(path) as data:
                saved = dict(data)
            train, test = vector(saved["train"], 73257), vector(saved["test"], 26032)
            result, train_mapping, test_mapping = score(train_y, test_y, train, test)
            rows.append(dict(arm=arm, seed=seed, reused_seed_zero=seed == 0, n_fit=73257, n_test=26032, **result))
            detail = dict(train_mapping=train_mapping.tolist(), test_mapping=test_mapping.tolist(),
                          train_cluster_sizes=np.bincount(train, minlength=10).tolist(),
                          test_cluster_sizes=np.bincount(test, minlength=10).tolist(), predictions_sha256=sha256(path))
            if seed == 0:
                assert set(saved) == {"train", "test"}
                assert sha256(path) == sha256(archived_path(arm)) == evidence["archived"][arm]["sha256"]
                assert record["source"] == evidence["archived"][arm]["source"]
            else:
                assert set(saved) == {"train", "test", "centers", "train_embedding", "test_embedding"}
                detail["latent_total_variance"] = check_embeddings(saved, True)
                initial_path = results/f"initial_{arm}_{seed}.npz"
                init_record = json.loads(initial_path.with_suffix(".json").read_text())
                assert init_record["arm"] == arm and init_record["seed"] == seed
                assert init_record["fingerprint"] == record["initial_fingerprint"]
                assert init_record["predictions_sha256"] == sha256(initial_path)
                with np.load(initial_path) as initial:
                    assert set(initial.files) == {"train", "test", "centers", "test_embedding"}
                    before, _, _ = score(train_y, test_y, vector(initial["train"], 73257), vector(initial["test"], 26032))
                    check_embeddings(initial, False)
                initial_rows.append(dict(arm=arm, seed=seed, **before))
                timings.append(dict(arm=arm, seed=seed, pretrain_seconds=record["pretrain_seconds"],
                                    refinement_seconds=record["refinement_seconds"]))
            details[f"{arm}_{seed}"] = detail
            print(f"{arm:18} seed {seed}: ACC={result['test_hungarian_acc_pct']:.4f} NMI={result['nmi']:.5f} ARI={result['ari']:.5f}")
    summary, pairs, pair_summary = summarize(rows)
    output.mkdir(parents=True, exist_ok=True)
    for name, content in (("per_seed", rows), ("summary", summary), ("paired", pairs),
                          ("paired_summary", pair_summary), ("initial_scores", initial_rows), ("timing", timings)):
        csv_write(output/f"{name}.csv", content)
    save_json(output/"diagnostics.json", dict(test_majority_class_pct=float(100*np.bincount(test_y).max()/len(test_y)),
                                              models=details))
    save_json(output/"verification.json", dict(final_rows_verified=9, initial_rows_verified=6,
                  archived_seed_zero_files_verified=3, new_final_embeddings_verified=6,
                  source_manifest_sha256_lf=normalized_digest(results/"manifest.json"),
                  metric_oracle="Independent contingency ACC/NMI/ARI checked against sklearn and Hungarian mappings",
                  uncertainty="Sample SD over seeds 0,1,2; paired differences; no significance test"))
    figure(rows, summary, output)


def figure(rows, summary, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    names = ("Ordinary IDEC", "Gaussian", "Gaussian x S")
    for ax, metric, title in zip(axes, METRICS[:3], ("Test Hungarian ACC (%)", "NMI", "ARI"), strict=True):
        for seed in SEEDS:
            values = [next(r[metric] for r in rows if r["arm"] == arm and r["seed"] == seed) for arm in ARMS]
            ax.plot(range(3), values, marker="o", label=f"Seed {seed}", alpha=.75, linewidth=1)
        means = [r[metric+"_mean"] for r in summary]
        sd = [r[metric+"_sd"] for r in summary]
        ax.errorbar(range(3), means, yerr=sd, fmt="ks", capsize=4, label="Mean +/- sample SD")
        ax.set_xticks(range(3), names, rotation=18, ha="right")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        if metric == "test_hungarian_acc_pct":
            ax.set_ylim(top=max(30, max(means)+max(sd)+2))
        ax.grid(axis="y", alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.01), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(output/"three_seed_results.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY/"results")
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    analyze(args.results, args.output)
