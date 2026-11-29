"""Audit stage forks, original confusion, post-hoc probes and reconstruction."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze import csv_write
from clean_neighborhood_study import normalized_digest, save_predictions
from consensus_verify import independent_scores
from external_analysis import check_manifest
from geometry_study import SCALE
from idec_final.model import Autoencoder, student_q
from idec_final.utils import predict, save_json, seed_all, sha256
from mnist_gaussian_diagnosis import ARMS, SOURCES, STUDY, data, maps
from mnist_gaussian_study import ARMS as ORIGINAL_ARMS, STUDY as PARENT, config, gaussian_signals
from saliency_screen_study import visual_map, weights_from_map


def label_map(y, cluster):
    table = np.bincount(10*y.astype(np.int64)+cluster, minlength=100).reshape(10, 10)
    rows, columns = linear_sum_assignment(-table)
    mapping = np.empty(10, dtype=np.int64)
    mapping[columns] = rows
    return mapping


def scores(y, cluster, train_y, train_cluster):
    result = independent_scores(y, cluster)
    np.testing.assert_allclose(result["nmi"], normalized_mutual_info_score(y, cluster), atol=1e-12, rtol=0)
    np.testing.assert_allclose(result["ari"], adjusted_rand_score(y, cluster), atol=1e-12, rtol=0)
    mapping = label_map(y, cluster)
    result["train_mapped_acc_pct"] = float(100*np.mean(label_map(train_y, train_cluster)[cluster] == y))
    result["recall_4_pct"] = float(100*np.mean(mapping[cluster[y == 4]] == 4))
    result["recall_9_pct"] = float(100*np.mean(mapping[cluster[y == 9]] == 9))
    result["occupied"] = int(len(np.unique(cluster)))
    return result


def original_probes(output):
    """Supervised probes are post-hoc diagnostics, not unsupervised results."""
    folder = PARENT/"results"
    with np.load(folder/"evaluation.npz") as d:
        ty, y = d["train_class"], d["test_class"]
    rows, per_class, confusions, predictions = [], [], {}, {}
    for arm in ORIGINAL_ARMS:
        path = folder/f"{arm}_0.npz"
        assert sha256(path) == json.loads(path.with_suffix(".json").read_text())["predictions_sha256"]
        with np.load(path) as d:
            values = dict(d)
        mapping = label_map(y, values["test"])
        mapped = mapping[values["test"]]
        table = np.bincount(10*y.astype(int)+mapped, minlength=100).reshape(10, 10)
        confusions[arm] = dict(true_rows_predicted_columns=table.tolist(), mapping=mapping.tolist())
        for k in range(10):
            per_class.append(dict(arm=arm, digit=k, n=int((y == k).sum()),
                                  correct=int(np.count_nonzero(mapped[y == k] == k)),
                                  recall_pct=float(100*np.mean(mapped[y == k] == k))))
        for task in ("all_digits", "4_vs_9"):
            train_mask = np.ones(len(ty), bool) if task == "all_digits" else np.isin(ty, [4, 9])
            test_mask = np.ones(len(y), bool) if task == "all_digits" else np.isin(y, [4, 9])
            probe = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000, random_state=126))
            probe.fit(values["train_embedding"][train_mask], ty[train_mask])
            pred = probe.predict(values["test_embedding"][test_mask])
            estimator = probe[-1]
            assert estimator.n_iter_.max() < 2000
            rows.append(dict(arm=arm, task=task, test_acc_pct=float(100*np.mean(pred == y[test_mask])),
                             n_train=int(train_mask.sum()), n_test=int(test_mask.sum()),
                             max_iterations=int(estimator.n_iter_.max())))
            predictions[f"{arm}_{task}"] = pred
            predictions[f"{arm}_{task}_coef"] = estimator.coef_
            predictions[f"{arm}_{task}_intercept"] = estimator.intercept_
            predictions[f"{arm}_{task}_mean"] = probe[0].mean_
            predictions[f"{arm}_{task}_scale"] = probe[0].scale_
            predictions[f"{arm}_{task}_classes"] = estimator.classes_
        print(f"Original {arm}: probes saved", flush=True)
    predictions["all_digits_test_ids"] = np.arange(len(y))
    predictions["4_vs_9_test_ids"] = np.flatnonzero(np.isin(y, [4, 9]))
    save_predictions(output/"probe_predictions.npz", **predictions)
    csv_write(output/"linear_probes.csv", rows)
    csv_write(output/"per_digit.csv", per_class)
    by_digit = {(r["arm"], r["digit"]): r for r in per_class}
    csv_write(output/"per_digit_changes.csv", [dict(digit=k,
              product_minus_gaussian_correct=by_digit["adaptive_product", k]["correct"]-by_digit["adaptive", k]["correct"],
              product_minus_uniform_correct=by_digit["adaptive_product", k]["correct"]-by_digit["uniform", k]["correct"])
              for k in range(10)])
    save_json(output/"confusions.json", confusions)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, arm in zip(axes, ARMS, strict=True):
        table = np.array(confusions[arm]["true_rows_predicted_columns"])
        ax.imshow(table/table.sum(1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=range(10), yticks=range(10), xlabel="Mapped cluster", ylabel="True digit", title=arm)
        for k in (4, 9):
            for j in (4, 9):
                v = table[k, j]/table[k].sum()
                ax.text(j, k, f"{100*v:.0f}", ha="center", va="center", color="white" if v > .6 else "black", fontsize=9)
    fig.suptitle("Original seed-0 test confusion; row fractions; selected cells are percentages")
    fig.tight_layout()
    fig.savefig(output/"confusion.png", dpi=150)
    plt.close(fig)


def stage_analysis(results, output):
    evidence = check_manifest(results, "mnist", SOURCES)
    assert evidence["config"] == config() and evidence["seeds"] == [0, 1, 2]
    assert evidence["stage_arms"] == list(ARMS) and evidence["stage_grid_seed"] == 0
    assert evidence["parent_manifest_sha256_lf"] == normalized_digest(PARENT/"results/manifest.json")
    with np.load(results/"evaluation.npz") as d:
        ty, y = d["train_class"], d["test_class"]
        with np.load(PARENT/"results/evaluation.npz") as parent:
            for key in ("train_ids", "test_ids", "train_class", "test_class"):
                np.testing.assert_array_equal(d[key], parent[key])
    rows, replay, gradients = [], [], []
    expected = {"evaluation.npz"}
    for seed in (0, 1, 2):
        for pre in ARMS if seed == 0 else ARMS[1:]:
            initial_name = f"initial_{pre}_{seed}"
            initial = json.loads((results/f"{initial_name}.json").read_text())
            variants = [(initial_name, "initial")]+[(f"{pre}_to_{fine}_{seed}", fine) for fine in (ARMS if seed == 0 else (pre,))]
            for name, fine in variants:
                path = results/f"{name}.npz"
                expected.add(path.name)
                record = json.loads(path.with_suffix(".json").read_text())
                assert record["predictions_sha256"] == sha256(path)
                if fine != "initial":
                    assert record["initial_fingerprint"] == initial["fingerprint"]
                with np.load(path) as d:
                    values = dict(d)
                assert values["train"].shape == (60000,) and values["test"].shape == (10000,)
                z, centers = values["test_embedding"], values["centers"]
                assert z.shape == (10000, 10) and centers.shape == (10, 10)
                assert np.isfinite(z).all() and np.isfinite(centers).all()
                nearest = ((z[:, None].astype(np.float64)-centers)**2).sum(2).argmin(1)
                np.testing.assert_array_equal(nearest, values["test"])
                rows.append(dict(pretrain=pre, refinement=fine, seed=seed,
                                 **scores(y, values["test"], ty, values["train"])))
                if seed == 0 and fine == pre:
                    with np.load(PARENT/"results"/f"{pre}_0.npz") as old:
                        prior = independent_scores(y, old["test"])
                        replay.append(dict(arm=pre, historical_acc_pct=prior["acc_pct"], new_acc_pct=rows[-1]["acc_pct"],
                                           partition_ari=float(adjusted_rand_score(old["test"], values["test"])),
                                           max_embedding_abs_difference=float(np.abs(old["test_embedding"]-z).max())))
            if seed == 0:
                gradients.extend(csv.DictReader((results/f"gradients_{pre}.csv").open()))
    assert {p.name for p in results.glob("*.npz")} == expected
    assert len(rows) == 20
    csv_write(output/"stage_scores.csv", rows)
    csv_write(output/"replay_comparison.csv", replay)
    comparisons = []
    for seed in (0, 1, 2):
        diagonal = {r["pretrain"]: r for r in rows if r["seed"] == seed and r["refinement"] == r["pretrain"]}
        a, b = diagonal["adaptive"]["acc_pct"], diagonal["adaptive_product"]["acc_pct"]
        comparisons.append(dict(seed=seed, gaussian_acc_pct=a, product_acc_pct=b, product_minus_gaussian_pp=b-a))
    csv_write(output/"seed_comparison.csv", comparisons)
    save_json(output/"repeat_summary.json", dict(n_seeds=3,
              gaussian_mean_acc_pct=float(np.mean([r["gaussian_acc_pct"] for r in comparisons])),
              product_mean_acc_pct=float(np.mean([r["product_acc_pct"] for r in comparisons])),
              mean_product_minus_gaussian_pp=float(np.mean([r["product_minus_gaussian_pp"] for r in comparisons])),
              sd_product_minus_gaussian_pp=float(np.std([r["product_minus_gaussian_pp"] for r in comparisons], ddof=1)),
              scope="Exploratory sensitivity check, with fresh seed 0; no significance test."))
    grad_summary = []
    for pre in ARMS:
        for rec in ARMS:
            relevant = [r for r in gradients if r["pretrain"] == pre and r["reconstruction"] == rec]
            assert len(relevant) == 8
            grad_summary.append(dict(pretrain=pre, reconstruction=rec,
                                     **{f"median_{k}": float(np.median([float(r[k]) for r in relevant])) for k in relevant[0] if k not in ("pretrain", "reconstruction", "batch")}))
    csv_write(output/"gradient_summary.csv", grad_summary)
    save_json(output/"stage_verification.json", dict(score_rows=20, initializations=7, exact_start_forks=13,
                                                     metric_oracle="Independent contingency formulas cross-checked against sklearn",
                                                     source_manifest_sha256_lf=normalized_digest(results/"manifest.json")))


def image_audit(output, device):
    seed_all(0)
    cfg = config()
    images, meta = data(device)
    weight = maps(images["train"])
    signal = torch.cat([visual_map(b, "frequency", (1, 28, 28)) for b in images["train"].split(512)])
    gs, _ = gaussian_signals(signal, 28)
    weight["saliency_both"] = weights_from_map(signal)
    weight["fixed_product"] = weights_from_map(gs["fixed_product"])
    masks = dict(dark=images["train"] <= .05*SCALE,
                 dim=(images["train"] > .05*SCALE) & (images["train"] < .5*SCALE),
                 bright=images["train"] >= .5*SCALE)
    weight_rows = []
    for arm in ORIGINAL_ARMS:
        w = weight[arm]
        effective = (w.sum(1)**2)/w.square().sum(1)
        top_mass = 100*w.topk(79, dim=1).values.sum(1)/w.sum(1)
        stats = dict(effective_pixels=effective.cpu().numpy(), top_79_pixel_weight_mass_pct=top_mass.cpu().numpy(),
                     total_weight=w.sum(1).cpu().numpy(), max_weight=w.max(1).values.cpu().numpy())
        row = dict(arm=arm, effective_pixels_mean=float(effective.mean()),
                   top_10pct_weight_mass_pct=float(top_mass.mean()),
                   max_weight=float(w.max()))
        for label, mask in masks.items():
            row[f"{label}_pixel_fraction"] = float(mask.float().mean())
            row[f"{label}_weight_mass_fraction"] = float((w*mask).sum()/w.sum())
            row[f"{label}_mean_weight"] = float(w[mask].mean())
            stats[label+"_count"] = mask.sum(1).cpu().numpy()
            stats[label+"_weight"] = (w*mask).sum(1).cpu().numpy()
        weight_rows.append(row)
        save_predictions(output/f"{arm}_weight_statistics.npz", **stats)
    csv_write(output/"weight_concentration.csv", weight_rows)
    del weight, signal, gs, masks
    test = images["test"]
    masks = dict(all=torch.ones_like(test, dtype=torch.bool), dark=test <= .05*SCALE,
                 dim=(test > .05*SCALE) & (test < .5*SCALE), bright=test >= .5*SCALE)
    errors, audits, reconstructions = [], {}, {}
    for arm in ORIGINAL_ARMS:
        path = PARENT/"results"/f"{arm}_0.pt"
        state = torch.load(path, map_location=device, weights_only=True)
        model = Autoencoder(cfg["dims"]).to(device)
        model.load_state_dict(state["model"])
        z = predict(model.encoder, test)
        rec = predict(model.decoder, z)
        cluster = student_q(z, state["centers"]).argmax(1).cpu().numpy()
        with np.load(PARENT/"results"/f"{arm}_0.npz") as old:
            np.testing.assert_array_equal(cluster, old["test"])
            max_diff = float(np.abs(z.cpu().numpy()-old["test_embedding"]).max())
        audits[arm] = dict(checkpoint_sha256=sha256(path), prediction_mismatches=0, max_embedding_abs_difference=max_diff)
        squared = ((rec-test)/SCALE).square()
        per_image = {}
        for name, mask in masks.items():
            counts = mask.sum(1)
            err = (squared*mask).sum(1)
            per_image[name+"_sse"] = err.cpu().numpy()
            per_image[name+"_count"] = counts.cpu().numpy()
            errors.append(dict(arm=arm, intensity_bin=name, mse=float(err.sum()/counts.sum()),
                               pixel_count=int(counts.sum())))
        save_predictions(output/f"{arm}_reconstruction_errors.npz", **per_image)
        reconstructions[arm] = (rec/SCALE).cpu().numpy()
    csv_write(output/"reconstruction_errors.csv", errors)
    save_json(output/"checkpoint_verification.json", audits)
    # First three examples of each affected digit where G is correct and G*S wrong.
    y = meta["test_class"]
    predictions = {}
    for arm in ARMS[1:]:
        with np.load(PARENT/"results"/f"{arm}_0.npz") as d:
            predictions[arm] = label_map(y, d["test"])[d["test"]]
    ids = np.concatenate([np.flatnonzero((y == k) & (predictions["adaptive"] == y) & (predictions["adaptive_product"] != y))[:3] for k in (4, 9)])
    selected = test[ids]
    saliency = visual_map(selected, "frequency", (1, 28, 28))
    signals, _ = gaussian_signals(saliency, 28)
    example = dict(ids=ids, labels=y[ids], images=(selected/SCALE).cpu().numpy(),
                   gaussian_weight=weights_from_map(signals["adaptive"]).cpu().numpy(),
                   product_weight=weights_from_map(signals["adaptive_product"]).cpu().numpy(),
                   **{k: v[ids] for k, v in reconstructions.items()})
    save_predictions(output/"failure_examples.npz", **example)
    fig, axes = plt.subplots(len(ids), 5, figsize=(9, 10))
    keys = ("images", "gaussian_weight", "product_weight", "adaptive", "adaptive_product")
    titles = ("Input", "G weight", "G x S weight", "G reconstruction", "G x S reconstruction")
    for row, index in enumerate(ids):
        for col, key in enumerate(keys):
            ax = axes[row, col]
            is_weight = col in (1, 2)
            ax.imshow(example[key][row].reshape(28, 28), cmap="viridis" if is_weight else "gray",
                      vmin=.25 if is_weight else 0, vmax=4 if is_weight else 1)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
            if col == 0:
                ax.set_ylabel(f"ID {index}; true {y[index]}")
    fig.suptitle("First three errors per digit (4, 9): G correct, G x S incorrect\nWeights share 0.25-4+ scale; reconstructions share 0-1 scale", fontsize=11)
    fig.tight_layout()
    fig.savefig(output/"failure_examples.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY/"results")
    parser.add_argument("--output", type=Path, default=STUDY)
    parser.add_argument("--mode", choices=("all", "probes", "stages", "images"), default="all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(4):
        if args.mode in ("all", "probes"):
            original_probes(args.output)
        if args.mode in ("all", "stages"):
            stage_analysis(args.results, args.output)
        if args.mode in ("all", "images"):
            image_audit(args.output, torch.device(args.device))
