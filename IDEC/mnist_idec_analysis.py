"""Direct three-seed IDEC/G/G*S comparison on MNIST and SVHN."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze import csv_write
from clean_neighborhood_study import normalized_digest
from external_analysis import check_manifest, vector
from idec_final.utils import save_json, sha256
from mnist_idec_study import ARMS, PARENT, PARENT_SOURCES, SEEDS, SOURCES, STUDY, config, inherited_path
from svhn_three_seed_analysis import check_embeddings as svhn_embeddings, score, summarize
from svhn_three_seed_study import SOURCES as SVHN_SOURCES, STUDY as SVHN, config as svhn_config


def mnist_embeddings(saved):
    assert set(saved) == {"train", "test", "centers", "test_embedding"}
    z, centers = saved["test_embedding"], saved["centers"]
    assert z.shape == (10000, 10) and centers.shape == (10, 10)
    assert np.isfinite(z).all() and np.isfinite(centers).all()
    nearest = np.concatenate([np.square(part[:, None].astype(np.float64)-centers).sum(2).argmin(1)
                              for part in np.array_split(z, 40)])
    np.testing.assert_array_equal(nearest, saved["test"])
    return float(np.var(z, axis=0, dtype=np.float64).sum())


def analyze(results, output):
    evidence = check_manifest(results, "mnist", SOURCES)
    check_manifest(PARENT, "mnist", PARENT_SOURCES)
    svhn_evidence = check_manifest(SVHN/"results", "svhn_rgb", SVHN_SOURCES)
    assert evidence["config"] == config() and evidence["new_seeds"] == [1, 2] and evidence["new_arm"] == "uniform"
    assert evidence["parent_manifest_sha256_lf"] == normalized_digest(PARENT/"manifest.json")
    assert evidence["evaluation_sha256"] == sha256(results/"evaluation.npz") == sha256(PARENT/"evaluation.npz")
    assert svhn_evidence["config"] == svhn_config()
    assert svhn_evidence["evaluation_sha256"] == sha256(SVHN/"results/evaluation.npz")
    assert {p.name for p in results.glob("*.npz")} == {"evaluation.npz", "uniform_1.npz", "uniform_2.npz",
                                                          "initial_uniform_1.npz", "initial_uniform_2.npz"}
    rows, summaries, pairs, contrasts, initial_rows, timings, details = [], [], [], [], [], [], {}
    for dataset, folder, ntrain, ntest in (("mnist", results, 60000, 10000), ("svhn", SVHN/"results", 73257, 26032)):
        with np.load(folder/"evaluation.npz") as saved:
            train_y, test_y = saved["train_class"], saved["test_class"]
            assert train_y.shape == (ntrain,) and test_y.shape == (ntest,)
            np.testing.assert_array_equal(saved["train_ids"], np.random.default_rng(126).permutation(ntrain))
            np.testing.assert_array_equal(saved["test_ids"], np.arange(ntest))
        domain_rows = []
        for arm in ARMS:
            for seed in SEEDS:
                is_new = dataset == "mnist" and arm == "uniform" and seed in (1, 2)
                path = (folder/f"{arm}_{seed}.npz") if dataset == "svhn" or is_new else inherited_path(arm, seed)
                record = json.loads(path.with_suffix(".json").read_text())
                assert record["seed"] == seed and record["predictions_sha256"] == sha256(path)
                if dataset == "mnist" and not is_new:
                    assert record["pretrain"] == record["refinement"] == arm
                    old = evidence["inherited"][f"{arm}_{seed}"]
                    assert old["sha256"] == sha256(path)
                else:
                    assert record["arm"] == arm and record["evaluation_sha256"] == sha256(folder/"evaluation.npz")
                with np.load(path) as saved:
                    values = dict(saved)
                train, test = vector(values["train"], ntrain), vector(values["test"], ntest)
                metrics, train_mapping, test_mapping = score(train_y, test_y, train, test)
                row = dict(dataset=dataset, arm=arm, seed=seed, n_fit=ntrain, n_test=ntest,
                           new_baseline_fit=is_new, **metrics)
                rows.append(row)
                domain_rows.append(row)
                detail = dict(predictions_sha256=sha256(path), train_mapping=train_mapping.tolist(),
                              test_mapping=test_mapping.tolist(), test_cluster_sizes=np.bincount(test, minlength=10).tolist())
                if dataset == "mnist":
                    detail["test_embedding_variance"] = mnist_embeddings(values)
                elif seed != 0:
                    detail["embedding_variance"] = svhn_embeddings(values, True)
                details[f"{dataset}/{arm}_{seed}"] = detail
                if is_new:
                    init_path = folder/f"initial_uniform_{seed}.npz"
                    init_record = json.loads(init_path.with_suffix(".json").read_text())
                    assert init_record["fingerprint"] == record["initial_fingerprint"]
                    assert init_record["predictions_sha256"] == sha256(init_path)
                    with np.load(init_path) as initial:
                        mnist_embeddings(initial)
                        before, _, _ = score(train_y, test_y, vector(initial["train"], ntrain), vector(initial["test"], ntest))
                    initial_rows.append(dict(dataset=dataset, arm=arm, seed=seed, **before))
                    timings.append(dict(seed=seed, pretrain_seconds=record["pretrain_seconds"], refinement_seconds=record["refinement_seconds"]))
                print(f"{dataset:5} {arm:18} seed {seed}: ACC={metrics['test_hungarian_acc_pct']:.4f} NMI={metrics['nmi']:.5f} ARI={metrics['ari']:.5f}")
        summary, paired, contrast = summarize(domain_rows)
        summaries.extend(dict(dataset=dataset, **r) for r in summary)
        pairs.extend(dict(dataset=dataset, **r) for r in paired)
        contrasts.extend(dict(dataset=dataset, **r) for r in contrast)
    assert len(rows) == 18 and len(summaries) == 6 and len(initial_rows) == 2
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("per_seed", rows), ("summary", summaries), ("paired", pairs), ("paired_summary", contrasts),
                       ("initial_scores", initial_rows), ("timing", timings)):
        csv_write(output/f"{name}.csv", data)
    save_json(output/"diagnostics.json", details)
    save_json(output/"verification.json", dict(final_score_rows_verified=18, new_initial_score_rows_verified=2,
              inherited_mnist_predictions_verified=7, mnist_manifest_sha256_lf=normalized_digest(results/"manifest.json"),
              svhn_manifest_sha256_lf=normalized_digest(SVHN/"results/manifest.json"),
              metrics="Independent contingency ACC/NMI/ARI and test/train Hungarian mappings",
              aggregation="Separate dataset means/sample SD and within-seed differences; no pooled dataset score or significance test"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY/"results")
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    analyze(args.results, args.output)
