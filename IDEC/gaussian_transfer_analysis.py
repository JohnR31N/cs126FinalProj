"""Rescore matched Gaussian and ordinary IDEC students on five official test splits."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from analyze import csv_write
from external_analysis import check_manifest, metrics
from external_data import BASE, FILES, SIZES
from gaussian_transfer_data import CUB_MD5, CUB_NAME, CUB_RECORD
from gaussian_transfer_study import ARMS, DATASETS, SOURCES, protocol
from idec_final.utils import ROOT


LABELS = {"usps": "USPS", "kmnist": "Kuzushiji-MNIST", "fashion": "Fashion-MNIST",
          "cifar10_gray": "CIFAR-10 (gray)", "cub200_gray": "CUB-200 (gray)"}
CLEAN = ("acc_pct", "nmi", "ari", "occupied")
BACKGROUND = ("eligible_clean_acc_pct", "altered_acc_pct", "loss_pp", "flip_pct")


def class_vector(values, n, k):
    if values.dtype != np.uint8 or values.shape != (n,) or np.any(values >= k):
        raise ValueError(f"Expected {n} unsigned IDs in [0, {k})")
    return values


def training_mapping(clusters, labels, k):
    counts = np.bincount(clusters.astype(np.int64) * k + labels, minlength=k*k).reshape(k, k)
    rows, columns = linear_sum_assignment(-counts)
    mapping = np.empty(k, dtype=int)
    mapping[rows] = columns
    return mapping


def evaluation(folder, name, cfg):
    bird = name == "cub200_gray"
    _, ntest = (5994, 5794) if bird else SIZES[name]
    nfit, k = cfg["train_size"], cfg["clusters"]
    with np.load(folder / "evaluation.npz") as saved:
        data = dict(saved)
    additional = {"guarded_boxes"} if bird else {"boxes", "types"} if name != "cifar10_gray" else set()
    assert set(data) == {"train_ids", "test_ids", "train_class", "test_class", "eligible_ids", "changed"} | additional
    train_y = class_vector(data["train_class"], nfit, k)
    test_y = class_vector(data["test_class"], ntest, k)
    assert len(np.unique(train_y)) == len(np.unique(test_y)) == k
    if bird:
        train_ids, test_ids = data["train_ids"], data["test_ids"]
        assert train_ids.shape == (nfit,) and test_ids.shape == (ntest,) and np.all(np.diff(test_ids) > 0)
        np.testing.assert_array_equal(np.sort(np.r_[train_ids, test_ids]), np.arange(1, 11789))
        np.testing.assert_array_equal(train_ids, np.random.default_rng(cfg["split_seed"]).permutation(np.sort(train_ids)))
    else:
        with np.load(ROOT / f"external_benchmarks/results/{name}/evaluation.npz") as archived:
            for key in ("train_ids", "train_class", "test_class"):
                np.testing.assert_array_equal(data[key], archived[key])
        np.testing.assert_array_equal(data["test_ids"], np.arange(ntest))

    idx, changed = data["eligible_ids"], data["changed"]
    assert idx.ndim == 1 and idx.dtype.kind in "iu" and np.all(np.diff(idx) > 0)
    assert np.all((idx >= 0) & (idx < ntest)) and changed.shape == idx.shape and changed.dtype == bool
    if bird:
        np.testing.assert_array_equal(idx, np.arange(ntest))
        boxes = data["guarded_boxes"]
        assert boxes.shape == (ntest, 4) and boxes.dtype == np.uint8
        assert np.all(boxes[:, :2] < boxes[:, 2:]) and np.max(boxes) <= 28
        full_frame = np.all(boxes == [0, 0, 28, 28], axis=1)
        assert not changed[full_frame].any()
    elif name == "cifar10_gray":
        assert len(idx) == 0
    else:
        boxes, types = data["boxes"], data["types"]
        assert len(idx) > 0 and changed.all()
        assert boxes.dtype == types.dtype == np.uint8 and boxes.shape == (len(idx), 2, 2)
        assert np.all(boxes <= 23) and np.all(np.max(np.abs(np.diff(boxes.astype(int), axis=1)), axis=2) >= 5)
        assert types.shape == (len(idx), 2) and np.max(types) < 96
        assert np.ptp(np.bincount(types.ravel(), minlength=96)) <= 1
    return train_y, test_y, idx, int(changed.sum())


def score_dataset(results, name):
    folder = results / name
    cfg = protocol(name)
    manifest = check_manifest(folder, name, SOURCES)
    assert manifest["config"] == cfg and cfg["seeds"] == list(range(5))
    assert manifest["arms"] == list(ARMS) and manifest["teacher_seed"] == 126
    assert manifest["file_md5"] == ({CUB_NAME: CUB_MD5} if name == "cub200_gray" else FILES[name])
    assert manifest["source_url"] == (CUB_RECORD if name == "cub200_gray" else BASE[name])
    expected = {f"{arm}_{s}.npz" for arm in ARMS for s in cfg["seeds"]}
    assert {p.name for p in folder.glob("*.npz")} == expected | {"evaluation.npz"}
    train_y, test_y, idx, changed = evaluation(folder, name, cfg)
    k = cfg["clusters"]
    rows = []
    for arm in ARMS:
        for seed in cfg["seeds"]:
            with np.load(folder / f"{arm}_{seed}.npz") as pred:
                assert set(pred.files) == {"train", "clean", "altered"}
                tr = class_vector(pred["train"], len(train_y), k)
                clean = class_vector(pred["clean"], len(test_y), k)
                altered = class_vector(pred["altered"], len(idx), k)
            mapping = training_mapping(tr, train_y, k)
            scores = metrics(test_y, clean, mapping)
            bg = dict.fromkeys(BACKGROUND)
            if len(idx):
                correct = mapping[clean[idx]] == test_y[idx]
                correct_alt = mapping[altered] == test_y[idx]
                bg = dict(eligible_clean_acc_pct=100 * correct.mean(), altered_acc_pct=100 * correct_alt.mean(),
                          loss_pp=100 * (int(correct.sum()) - int(correct_alt.sum())) / len(idx),
                          flip_pct=100 * np.mean(clean[idx] != altered))
            rows.append(dict(dataset=name, arm=arm, seed=seed, n_fit=len(tr), n_test=len(clean),
                             n_eligible=len(idx), n_changed=changed, **scores, **bg))
    return rows


def aggregate(rows, datasets):
    averages, contrasts = [], []
    for ds in datasets:
        by_arm = {arm: sorted((r for r in rows if r["dataset"] == ds and r["arm"] == arm), key=lambda r: r["seed"])
                  for arm in ARMS}
        for arm, group in by_arm.items():
            assert [r["seed"] for r in group] == list(range(5))
            row = {key: group[0][key] for key in ("dataset", "arm", "n_fit", "n_test", "n_eligible", "n_changed")}
            for key in CLEAN + BACKGROUND:
                row[key] = None if group[0][key] is None else float(np.mean([r[key] for r in group]))
            averages.append(row)
        for key in CLEAN + BACKGROUND:
            if by_arm["uniform"][0][key] is None:
                continue
            delta = np.array([a[key] - u[key] for a, u in zip(by_arm["adaptive"], by_arm["uniform"], strict=True)])
            delta[np.abs(delta) < 1e-12] = 0
            contrasts.append(dict(dataset=ds, metric=key, mean_delta=float(delta.mean()),
                                  paired_sd=float(delta.std(ddof=1)), positive=int((delta > 0).sum()),
                                  negative=int((delta < 0).sum()), tied=int((delta == 0).sum()),
                                  **{f"seed_{seed}": v for seed, v in enumerate(delta)}))
    return averages, contrasts


def tables(output, averages, contrasts, datasets):
    arms = {(r["dataset"], r["arm"]): r for r in averages}
    paired = {(r["dataset"], r["metric"]): r for r in contrasts}
    clean = [r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
             r"Dataset & Ordinary & Adaptive & $\Delta$ (pp) & Paired SD & Wins\\\midrule"]
    edits = [r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
             r" & & \multicolumn{2}{c}{ACC loss (pp)} & \multicolumn{2}{c}{Cluster changes (\%)}\\",
             r"Dataset & Pairs & Ordinary & Adaptive & Ordinary & Adaptive\\\midrule"]
    for ds in datasets:
        u, a = arms[ds, "uniform"], arms[ds, "adaptive"]
        d = paired[ds, "acc_pct"]
        clean.append(" & ".join([LABELS[ds], f"{u['acc_pct']:.2f}", f"{a['acc_pct']:.2f}",
                                 f"{d['mean_delta']:+.2f}", f"{d['paired_sd']:.2f}", f"{d['positive']}/5"]) + r" \\")
        if u["n_eligible"]:
            edits.append(" & ".join([LABELS[ds], f"{u['n_eligible']:,}", f"{u['loss_pp']:.2f}",
                                     f"{a['loss_pp']:.2f}", f"{u['flip_pct']:.2f}", f"{a['flip_pct']:.2f}"]) + r" \\")
    if not any(row["n_eligible"] for row in averages):
        edits.append(r"\multicolumn{6}{l}{No paired background edit in this selection.}\\")
    for filename, lines in (("clean_table.tex", clean), ("background_table.tex", edits)):
        (output / filename).write_text("\n".join(lines + [r"\bottomrule\end{tabular}"]) + "\n", encoding="ascii")


def analyze(results, output, datasets=DATASETS):
    if len(set(datasets)) != len(datasets):
        raise ValueError("Choose each dataset once.")
    rows = [row for dataset in datasets for row in score_dataset(results, dataset)]
    averages, contrasts = aggregate(rows, datasets)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("per_seed.csv", rows), ("summary.csv", averages), ("paired.csv", contrasts)):
        csv_write(output / name, data)
    tables(output, averages, contrasts, datasets)
    print(f"Rescored {len(rows)} fits across {len(datasets)} dataset(s).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--results", type=Path, default=ROOT / "gaussian_transfer/results")
    parser.add_argument("--output", type=Path, default=ROOT / "gaussian_transfer")
    args = parser.parse_args()
    analyze(args.results, args.output, args.datasets)
