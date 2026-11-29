"""Rescore saved consensus-saliency forks and audit the controlled diagnostics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze import csv_write
from clean_neighborhood_study import save_predictions
from consensus_saliency import SETTINGS
from consensus_study import ARMS, DOMAINS, SOURCES, STUDY, config
from external_analysis import check_manifest, metrics, vector
from gaussian_transfer_analysis import training_mapping
from idec_final.utils import save_json, sha256


def neighbor_sets(z, k=10):
    indices = NearestNeighbors(n_neighbors=k+1).fit(z).kneighbors(z, return_distance=False)
    return [set(row[row != i][:k]) for i, row in enumerate(indices)]


def sensitivity(first, second):
    variance = np.var(first, axis=0, dtype=np.float64).sum()
    delta = np.square(first.astype(np.float64)-second).sum(1).mean()
    return None if variance <= 1e-12 else float(delta/(2*variance))


def nuisance_probes(saved, meta, arm, output):
    rows, predictions = [], {}
    for name, transform in (("shape", lambda t: t//24), ("intensity", lambda t: t % 3)):
        for slot in range(2):
            training = transform(meta["train_types"][:, slot])
            classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000))
            classifier.fit(saved["train_embedding"], training)
            majority = np.bincount(training).argmax()
            for view, split in enumerate(("marked", "redraw")):
                labels = transform(meta["test_types"][view, :, slot])
                predicted = classifier.predict(saved[split+"_embedding"])
                predictions[f"{name}_{slot}_{split}"] = predicted.astype(np.uint8)
                rows.append(dict(arm=arm, attribute=name, slot=slot, split=split,
                                 acc_pct=float(100*np.mean(predicted == labels)),
                                 majority_acc_pct=float(100*np.mean(majority == labels))))
    save_predictions(output/f"{arm}_probe_predictions.npz", **predictions)
    return rows


def domain_analysis(domain, folder, output):
    evidence = check_manifest(folder, domain, SOURCES)
    assert evidence["config"] == config(domain) and evidence["map_settings"] == SETTINGS
    assert evidence["arms"] == list(ARMS) and evidence["weighting_stage"] == "clustering_only"
    assert {p.name for p in folder.glob("*.npz")} == {f"{arm}_0.npz" for arm in ARMS} | {"evaluation.npz", "preview.npz"}
    initial = json.loads((folder/"initialization.json").read_text())
    map_info = json.loads((folder/"maps.json").read_text())
    with np.load(folder/"evaluation.npz") as data:
        meta = dict(data)
    ntrain = config(domain)["train_size"]
    ntest = 26032 if domain == "svhn" else 10000
    train_y, test_y = vector(meta["train_class"], ntrain), vector(meta["test_class"], ntest)
    np.testing.assert_array_equal(meta["train_ids"], np.random.default_rng(126).permutation(
        73257 if domain == "svhn" else 60000)[:ntrain])
    np.testing.assert_array_equal(meta["test_ids"], np.arange(ntest))
    splits = ("test",) if domain == "svhn" else ("clean", "marked", "redraw")
    output.mkdir(parents=True, exist_ok=True)
    rows, diagnostics, probe_rows, times, details = [], [], [], [], {}
    ids = np.random.default_rng(126).permutation(ntest)[:1024]
    for arm in ARMS:
        path = folder/f"{arm}_0.npz"
        record = json.loads((folder/f"{arm}_0.json").read_text())
        assert record["start_sha256"] == initial["fingerprint"]
        assert record["evaluation_sha256"] == sha256(folder/"evaluation.npz")
        assert record["predictions_sha256"] == sha256(path)
        with np.load(path) as data:
            saved = dict(data)
        expected = {"centers", "train", "train_embedding"}
        expected.update(splits)
        expected.update(split+"_embedding" for split in splits)
        assert set(saved) == expected and saved["centers"].shape == (10, 10)
        for split in ("train", *splits):
            n = ntrain if split == "train" else ntest
            vector(saved[split], n)
            z = saved[split+"_embedding"]
            assert z.shape == (n, 10) and z.dtype == np.float32 and np.isfinite(z).all()
            reconstructed = np.concatenate([np.square(part[:, None].astype(np.float64)-saved["centers"])
                                            .sum(2).argmin(1) for part in np.array_split(z, 64)])
            np.testing.assert_array_equal(saved[split], reconstructed)
        train_map = training_mapping(saved["train"], train_y, 10)
        for split in splits:
            cluster = saved[split]
            test_map = training_mapping(cluster, test_y, 10)
            score = metrics(test_y, cluster, test_map)
            rows.append(dict(dataset=domain, arm=arm, seed=0, split=split,
                             primary=split == evidence["primary_split"], n_fit=ntrain, n_test=ntest,
                             **score, train_mapped_acc_pct=float(100*np.mean(train_map[cluster] == test_y)),
                             latent_total_variance=float(np.var(saved[split+"_embedding"], axis=0, dtype=np.float64).sum()),
                             largest_cluster_pct=float(100*np.bincount(cluster, minlength=10).max()/ntest)))
        primary = next(row for row in rows if row["arm"] == arm and row["primary"])
        print(f"{domain:13} {arm:10} Hungarian ACC={primary['acc_pct']:.3f} "
              f"train-mapped={primary['train_mapped_acc_pct']:.3f} NMI={primary['nmi']:.4f} ARI={primary['ari']:.4f}")
        details[arm] = dict(train_mapping=train_map.tolist(),
                            cluster_sizes={s: np.bincount(saved[s], minlength=10).tolist() for s in ("train", *splits)})
        times.append(dict(dataset=domain, arm=arm, requires_map=arm not in {"dec", "idec"},
                          shared_map_bank_seconds=map_info["compute_seconds"],
                          shared_initialization_seconds=initial["seconds"], refinement_seconds=record["fit_seconds"]))
        if domain == "svhn":
            continue
        neighbors = {s: neighbor_sets(saved[s+"_embedding"][ids]) for s in splits}
        for first, second in (("clean", "marked"), ("marked", "redraw")):
            intersections = np.array([len(a & b) for a, b in zip(neighbors[first], neighbors[second], strict=True)])
            row = dict(dataset=domain, arm=arm, first=first, second=second,
                       prediction_flip_pct=float(100*np.mean(saved[first] != saved[second])),
                       normalized_embedding_change=sensitivity(saved[first+"_embedding"], saved[second+"_embedding"]),
                       neighbor_overlap_pct=float(10*intersections.mean()),
                       neighbor_jaccard=float(np.mean(intersections/(20-intersections))))
            diagnostics.append(row)
        attribute_nmi = {}
        for attr, transform in (("shape", lambda t: t//24), ("intensity", lambda t: t % 3)):
            attribute_nmi[attr] = float(np.mean([
                normalized_mutual_info_score(saved[s], transform(meta["test_types"][view, :, slot]))
                for view, s in enumerate(("marked", "redraw")) for slot in range(2)]))
        details[arm]["nuisance_nmi"] = attribute_nmi
        if domain == "mnist_marked":
            new_probes = nuisance_probes(saved, meta, arm, output)
            probe_rows.extend(new_probes)
            details[arm]["linear_probe_acc_pct"] = {
                attr: float(np.mean([r["acc_pct"] for r in new_probes if r["attribute"] == attr]))
                for attr in ("shape", "intensity")}
    for collection, name in ((rows, "results"), (diagnostics, "diagnostics"), (probe_rows, "probes"), (times, "timing")):
        if collection:
            csv_write(output/f"{name}.csv", collection)
    save_json(output/"details.json", details)
    figure(folder, output, domain)
    return rows, diagnostics, times, details


def figure(folder, output, domain):
    with np.load(folder/"preview.npz") as data:
        preview = dict(data)
    side = preview["images"].shape[-1]
    fig, axes = plt.subplots(3, 10, figsize=(17, 5.8))
    headings = ["Input", "Single SR", "Photo 1", "Photo 2", "Blur 1", "Blur 2", "Noise 1", "Noise 2", "Mean SR", "Consensus SR"]
    for row in range(3):
        raw = preview["images"][row].transpose(1, 2, 0)
        items = [raw.squeeze(), preview["single"][row], *preview["view_maps"][:, row],
                 preview["mean"][row], preview["consensus"][row]]
        for col, values in enumerate(items):
            ax = axes[row, col]
            if col == 0:
                ax.imshow(values, cmap="gray", vmin=0, vmax=1)
                ax.set_ylabel(f"Test ID {preview['ids'][row]}")
            else:
                ax.imshow(values.reshape(side, side), cmap="viridis", vmin=0, vmax=1)
            if row == 0:
                ax.set_title(headings[col], fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{domain}: individual saliency views and consensus (all map scales 0 to 1)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output/"maps.png", dpi=160)
    plt.close(fig)
    if domain == "mnist_marked":
        fig, axes = plt.subplots(3, 4, figsize=(8, 6.4))
        for row in range(3):
            for col, key in enumerate(("images", "single", "mean", "consensus")):
                values = preview[key][row].reshape(side, side)
                axes[row, col].imshow(values, cmap="gray" if col == 0 else "viridis", vmin=0, vmax=1)
                if row == 0:
                    axes[row, col].set_title(("Input", "Single SR", "Mean SR", "Consensus SR")[col])
                if col == 0:
                    axes[row, col].set_ylabel(f"Test ID {preview['ids'][row]}")
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
        fig.suptitle("Background symbols can remain salient across all views\nFirst three test images; common saliency scale 0 to 1", fontsize=11)
        fig.tight_layout()
        fig.savefig(output/"map_summary.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 7, figsize=(12.5, 4))
    for row in range(2):
        views = [preview["images"][row], *preview["views"][:, row]]
        for col, values in enumerate(views):
            axes[row, col].imshow(values.transpose(1, 2, 0).squeeze(), cmap="gray", vmin=0, vmax=1)
            if row == 0:
                axes[row, col].set_title((["Input"]+headings[2:8])[col], fontsize=10)
            axes[row, col].axis("off")
    fig.suptitle(f"{domain}: six non-mixing augmentation views; no geometric displacement")
    fig.tight_layout()
    fig.savefig(output/"views.png", dpi=160)
    plt.close(fig)


def analyze(results, output, domains):
    rows, diagnostics, times = [], [], []
    all_details = {}
    for domain in domains:
        new_rows, new_diagnostics, new_times, details = domain_analysis(domain, results/domain, output/domain)
        rows.extend(new_rows)
        diagnostics.extend(new_diagnostics)
        times.extend(new_times)
        all_details[domain] = details
    primary = [r for r in rows if r["primary"]]
    contrasts = []
    for domain in domains:
        arms = {r["arm"]: r for r in primary if r["dataset"] == domain}
        for second in ("idec", "single", "mean", "shuffled", "dec"):
            contrasts.append(dict(dataset=domain, first="consensus", second=second,
                                  delta_acc_pp=arms["consensus"]["acc_pct"]-arms[second]["acc_pct"],
                                  delta_nmi=arms["consensus"]["nmi"]-arms[second]["nmi"],
                                  delta_ari=arms["consensus"]["ari"]-arms[second]["ari"]))
    for name, collection in (("primary", primary), ("all_scores", rows), ("diagnostics", diagnostics),
                             ("timing", times), ("contrasts", contrasts)):
        if collection:
            csv_write(output/f"{name}.csv", collection)
    save_json(output/"details.json", all_details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY/"results")
    parser.add_argument("--output", type=Path, default=STUDY/"analysis")
    parser.add_argument("--datasets", choices=DOMAINS, nargs="+", default=list(DOMAINS))
    args = parser.parse_args()
    with threadpool_limits(4):
        analyze(args.results, args.output, args.datasets)
