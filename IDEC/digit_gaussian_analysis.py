"""Rescore the two digit datasets and test the paired five-seed accuracy differences."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from analyze import csv_write
from analyze_stages import matches_training_digest
from dec_background_analysis import verify_cell
from dec_background_study import SOURCES as DEC_SOURCES
from external_analysis import check_manifest
from fit_digit_gaussian import ARMS, DATASETS, SEEDS, SOURCES, STUDY, metadata_file, protocol
from gaussian_refinement_study import SOURCES as REFINEMENT_SOURCES
from gaussian_transfer_analysis import class_vector, evaluation as transfer_evaluation, training_mapping
from gaussian_transfer_study import SOURCES as TRANSFER_SOURCES
from gaussian_without_saliency import SOURCES as ADAPTIVE_ZERO_SOURCES
from simple_gaussian_transfer import SOURCES as FIXED_ZERO_SOURCES
from idec_final.utils import ROOT, sha256


COMPARISONS = (("adaptive", "ordinary"), ("adaptive", "fixed"), ("fixed", "ordinary"))
ENDPOINTS = {"marked": "marked_acc", "clean": "clean_acc", "loss_reduction": "loss_pp"}
NAMES = {"ordinary": "Ordinary", "fixed": "Fixed", "adaptive": "Adaptive"}
HISTORICAL = {"ordinary": "idec", "fixed": "gaussian_pretrain", "adaptive": "centroid"}


def labels(name):
    if name == "usps":
        y_train, y_test, idx, nchanged = transfer_evaluation(metadata_file(name).parent, name, protocol(name))
        assert len(y_train) == 7291 and len(y_test) == 2007 and len(idx) == nchanged == 1596
        return y_train, y_test, idx
    with np.load(metadata_file(name)) as saved:
        y_train, y_test = saved["train_digit"], saved["test_digit"]
        for values, n in ((y_train, 12000), (y_test, 10000)):
            assert values.shape == (n,) and values.dtype.kind in "iu"
            np.testing.assert_array_equal(np.unique(values), np.arange(10))
        expected_ids = np.random.default_rng(protocol(name)["split_seed"]).permutation(60000)[:12000]
        np.testing.assert_array_equal(saved["train_ids"], expected_ids)
    return y_train, y_test, np.arange(len(y_test))


def validate_current(folder, name, arm, expected):
    m = check_manifest(folder, name, SOURCES)
    assert m["arm"] == arm and m["teacher"] is None and m["config"] == protocol(name)
    assert m["evaluation_sha256"] == sha256(metadata_file(name))
    assert {p.name for p in folder.glob("*.npz")} == {f"seed_{s}.npz" for s in expected}


def validate_archives():
    mnist = protocol("mnist")
    m = json.loads((ROOT / "dec_background/results/manifest.json").read_text())
    assert m["config"] == mnist and set(m["source_sha256"]) == set(DEC_SOURCES)
    assert all(matches_training_digest(ROOT / f, h) for f, h in m["source_sha256"].items())
    for s in SEEDS:
        cell = ROOT / f"dec_background/results/clean_{s}/record.json"
        verify_cell(json.loads(cell.read_text()), mnist, s, "clean")
    assert check_manifest(ROOT / "gaussian_refinement/results", "marked_mnist", REFINEMENT_SOURCES)["config"] == mnist
    folder = metadata_file("usps").parent
    cfg = protocol("usps")
    assert check_manifest(folder, "usps", TRANSFER_SOURCES)["config"] == cfg
    for arm, subdir, sources in (("fixed_gaussian", "fixed_results", FIXED_ZERO_SOURCES),
                                 ("gaussian_only", "results", ADAPTIVE_ZERO_SOURCES)):
        archive = ROOT / "gaussian_transfer/without_saliency" / subdir / "usps"
        m = check_manifest(archive, "usps", sources)
        assert m["config"] == dict(cfg, seeds=[0]) and m["arms"] == [arm] and m["teacher_seed"] is None
        assert m["evaluation_sha256"] == sha256(metadata_file("usps"))
    for arm in ("fixed", "adaptive"):
        validate_current(STUDY / "results/usps" / arm, "usps", arm, SEEDS[1:])


def source(name, arm, seed, fits):
    if fits is not None:
        return fits / name / arm / f"seed_{seed}.npz", None
    if name == "mnist":
        if arm == "adaptive":
            return ROOT / f"gaussian_refinement/results/clean_centroid_{seed}.npz", HISTORICAL[arm]
        return ROOT / f"dec_background/results/clean_{seed}/predictions.npz", HISTORICAL[arm]
    if arm == "ordinary":
        return metadata_file(name).with_name(f"uniform_{seed}.npz"), None
    if seed == 0:
        location = "fixed_results/usps/fixed_gaussian_0.npz" if arm == "fixed" else "results/usps/gaussian_only_0.npz"
        return ROOT / "gaussian_transfer/without_saliency" / location, None
    return STUDY / "results" / name / arm / f"seed_{seed}.npz", None


def score(name, arm, seed, meta, fits):
    path, prefix = source(name, arm, seed, fits)
    train_y, test_y, idx = meta
    with np.load(path) as p:
        if prefix is None:
            assert set(p.files) == {"train", "clean", "altered"}
            train, clean, marked = p["train"], p["clean"], p["altered"]
        else:
            views = p[prefix + "_backgrounds"]
            assert views.shape == (3, len(test_y))
            train, clean, marked = p[prefix + "_train"], p[prefix + "_clean"], views[0]
    for ids, size in ((train, len(train_y)), (clean, len(test_y)), (marked, len(idx))):
        class_vector(ids, size, 10)
    mapping = training_mapping(train, train_y, 10)
    hits = mapping[clean] == test_y
    clean_hits, paired_hits, marked_hits = int(hits.sum()), int(hits[idx].sum()), int((mapping[marked] == test_y[idx]).sum())
    origin = path.relative_to(ROOT if fits is None else fits).as_posix()
    return dict(dataset=name, arm=arm, seed=seed, n_fit=len(train), n_clean=len(clean), n_pairs=len(idx),
                clean_hits=clean_hits, paired_clean_hits=paired_hits, marked_hits=marked_hits,
                clean_acc=100*clean_hits/len(clean), paired_clean_acc=100*paired_hits/len(idx),
                marked_acc=100*marked_hits/len(idx), loss_pp=100*(paired_hits-marked_hits)/len(idx),
                flip_pct=100*float(np.mean(clean[idx] != marked)),
                clean_nmi=normalized_mutual_info_score(test_y, clean), marked_nmi=normalized_mutual_info_score(test_y[idx], marked),
                clean_ari=adjusted_rand_score(test_y, clean), marked_ari=adjusted_rand_score(test_y[idx], marked),
                assignments=origin, array_prefix=prefix or "")


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def paired(left, right):
    d = left - right
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    n, df = len(d), len(d)-1
    if sd == 0:
        t, p = (0.0, 1.0) if mean == 0 else (float(np.copysign(np.inf, mean)), 0.0)
    else:
        test = stats.ttest_rel(left, right, alternative="two-sided")
        t, p = float(test.statistic), float(test.pvalue)
    radius = float(stats.t.ppf(0.975, df) * sd / np.sqrt(n))
    return dict(n=n, df=df, mean_pp=mean, sd_paired_pp=sd, ci95_low=mean-radius, ci95_high=mean+radius,
                t=t, p_raw=p, positive=int((d > 0).sum()), negative=int((d < 0).sum()), tied=int((d == 0).sum()),
                **{f"seed_{s}_pp": x for s, x in zip(SEEDS, d, strict=True)})


def summarize(rows):
    summaries, tests = [], []
    for name in DATASETS:
        values = {}
        for arm in ARMS:
            group = sorted((r for r in rows if r["dataset"] == name and r["arm"] == arm), key=lambda r: r["seed"])
            assert tuple(r["seed"] for r in group) == SEEDS
            row = {k: group[0][k] for k in ("dataset", "arm", "n_fit", "n_clean", "n_pairs")}
            for metric in ("clean_acc", "paired_clean_acc", "marked_acc", "loss_pp", "flip_pct",
                           "clean_nmi", "marked_nmi", "clean_ari", "marked_ari"):
                series = np.array([r[metric] for r in group])
                values[arm, metric] = series
                row[metric+"_mean"], row[metric+"_sd"] = series.mean(), series.std(ddof=1)
            summaries.append(row)
        for endpoint, metric in ENDPOINTS.items():
            sign = -1 if metric == "loss_pp" else 1
            for first, second in COMPARISONS:
                tests.append(dict(dataset=name, endpoint=endpoint, first=first, second=second,
                                  **paired(sign*values[first,metric], sign*values[second,metric])))
    assert len(tests) == 18
    for row, p in zip(tests, holm([r["p_raw"] for r in tests]), strict=True):
        row["p_holm_18"] = p
        row["significant_holm_05"] = bool(p < .05)
    return summaries, tests


def tables(out, summaries, tests):
    by = {(r["dataset"],r["arm"]): r for r in summaries}
    def write(filename, lines):
        (out / filename).write_text("\n".join(lines+[r"\bottomrule\end{tabular}"])+"\n", encoding="ascii")
    acc = [r"\begin{tabular}{@{}llrrrr@{}}\toprule", r"Dataset & Test view & Images & Ordinary IDEC & Fixed Gaussian & Adaptive Gaussian\\\midrule"]
    loss = [r"\begin{tabular}{@{}lrrrr@{}}\toprule", r"Dataset & Pairs & Ordinary IDEC & Fixed Gaussian & Adaptive Gaussian\\\midrule"]
    for name in DATASETS:
        for key, label, lines, n in (("clean_acc", "Original", acc,"n_clean"), ("marked_acc","Marked",acc,"n_pairs"),
                                      ("loss_pp","",loss,"n_pairs")):
            cells = [name.upper()] + ([label] if label else []) + [f"{by[name,'ordinary'][n]:,}"]
            for arm in ARMS:
                r = by[name, arm]
                cells.append(f"${r[key+'_mean']:.2f} \\pm {r[key+'_sd']:.2f}$")
            lines.append(" & ".join(cells) + r"\\")
    write("main_table.tex", acc)
    write("loss_table.tex", loss)
    for endpoint in ENDPOINTS:
        test_table = [r"\begin{tabular}{@{}llrrrrr@{}}\toprule",
                      r"Dataset & Contrast & $\Delta$ (pp) & 95\% CI (pp) & $t$ & $p$ & $p_{\rm Holm}$\\\midrule"]
        for r in tests:
            if r["endpoint"] != endpoint:
                continue
            cells = [r["dataset"].upper(), f"{NAMES[r['first']]} $-$ {NAMES[r['second']]}",
                     f"{r['mean_pp']:+.2f}", f"$[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]$",
                     f"{r['t']:.2f}", f"{r['p_raw']:.4f}", f"{r['p_holm_18']:.4f}"]
            test_table.append(" & ".join(cells) + r"\\")
        write(f"{endpoint}_tests.tex", test_table)


def analyze(out, fits=None):
    if fits is None:
        validate_archives()
    else:
        for name in DATASETS:
            for arm in ARMS:
                validate_current(fits / name / arm, name, arm, SEEDS)
    rows = []
    for name in DATASETS:
        meta = labels(name)
        rows.extend(score(name, arm, seed, meta, fits) for arm in ARMS for seed in SEEDS)
    summaries, tests = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in (("per_seed.csv", rows), ("summary.csv", summaries), ("paired_tests.csv", tests)):
        csv_write(out / filename, data)
    tables(out, summaries, tests)
    print(f"Rescored {len(rows)} students and {len(tests)} matched five-seed t-tests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, help="Complete independent fit directory for both datasets, all three arms and all five seeds.")
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    analyze(args.output, args.fits)
