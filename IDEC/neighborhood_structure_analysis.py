"""Validate and rescore the prespecified neighborhood reconstruction study."""
import argparse
from pathlib import Path

import numpy as np

from analyze import csv_write
from digit_gaussian_analysis import holm, paired, source, validate_archives
from external_analysis import check_manifest
from gaussian_transfer_analysis import evaluation, score_student
from gaussian_transfer_study import protocol
from idec_final.utils import ROOT, sha256
from neighborhood_structure_study import ARMS, DATASETS, SOURCES, STUDY, TEACHER_SEEDS, TRANSFER_ARMS


ARCHIVED = ("ordinary_archive", "fixed_prior", "adaptive_prior", "gradient")
COMPARISONS = (("graph", "pixels"), ("graph", "single"), ("graph", "permuted"),
               ("graph", "saliency"), ("graph", "adaptive_prior"),
               ("saliency", "adaptive_prior"), ("saliency", "shuffled"), ("saliency", "gradient"))
METRICS = ("acc_pct", "eligible_clean_acc_pct", "altered_acc_pct", "loss_pp", "flip_pct", "nmi", "ari")


def score_results(results):
    validate_archives()
    rows = []
    for name in DATASETS:
        cfg, folder = protocol(name), results / name
        evidence = check_manifest(folder, name, SOURCES)
        assert evidence["config"] == cfg and evidence["teacher_seeds"] == list(TEACHER_SEEDS)
        metadata = ROOT / "gaussian_transfer/results" / name
        assert evidence["evaluation_sha256"] == sha256(metadata / "evaluation.npz")
        meta = evaluation(metadata, name, cfg)
        arms, seeds = (ARMS, range(5)) if name == "usps" else (TRANSFER_ARMS, (0,))
        expected = {f"{arm}_{seed}.npz" for arm in arms for seed in seeds}
        assert {f.name for f in folder.glob("*.npz")} == expected | {"fit_targets.npz", "audit_maps.npz"}
        with np.load(folder / "fit_targets.npz") as data:
            assert set(data.files) == {"graph", "single", "grid", "donor", "neighbors_a", "neighbors_b"}
            n = len(meta[0])
            for key in ("graph", "single"):
                assert data[key].shape == (n, cfg["dims"][-1]) and np.isfinite(data[key]).all()
                np.testing.assert_allclose(np.linalg.norm(data[key], axis=1), 1, atol=2e-6)
            assert data["grid"].shape == (n, 7, 7) and np.all((data["grid"] >= 0) & (data["grid"] <= 1))
            assert np.all(data["donor"] != np.arange(n))
            np.testing.assert_array_equal(np.sort(data["donor"]), np.arange(n))
            for key in ("neighbors_a", "neighbors_b"):
                ids = data[key]
                assert ids.shape == (n, 15) and np.all((ids >= 0) & (ids < n))
                assert not np.any(ids == np.arange(n)[:, None])
                assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        with np.load(folder / "audit_maps.npz") as data:
            assert data["grid"].shape == (len(meta[2]), 7, 7)
            assert np.isfinite(data["grid"]).all() and np.all((data["grid"] >= 0) & (data["grid"] <= 1))
        for arm in arms:
            for seed in seeds:
                path = folder / f"{arm}_{seed}.npz"
                row = score_student(path, name, arm, seed, cfg["clusters"], *meta)
                rows.append(dict(row, assignments=path.relative_to(ROOT).as_posix(), sha256=sha256(path)))
        if name == "usps":
            mapping = {"ordinary_archive": "ordinary", "fixed_prior": "fixed", "adaptive_prior": "adaptive"}
            for arm in ARCHIVED:
                for seed in range(5):
                    path = metadata / f"adaptive_{seed}.npz" if arm == "gradient" else source(name, mapping[arm], seed, None)[0]
                    row = score_student(path, name, arm, seed, cfg["clusters"], *meta)
                    rows.append(dict(row, assignments=path.relative_to(ROOT).as_posix(), sha256=sha256(path)))
    assert len(rows) == 53
    return rows


def summarize(rows):
    summaries, tests, values = [], [], {}
    groups = sorted({(r["dataset"], r["arm"]) for r in rows})
    for name, arm in groups:
        group = sorted((r for r in rows if r["dataset"] == name and r["arm"] == arm), key=lambda r: r["seed"])
        expected = list(range(5)) if name == "usps" else [0]
        assert [r["seed"] for r in group] == expected
        row = {key: group[0][key] for key in ("dataset", "arm", "n_fit", "n_test", "n_eligible", "n_changed")}
        row["n_seeds"] = len(group)
        for metric in METRICS:
            array = np.array([r[metric] for r in group])
            values[name, arm, metric] = array
            row[metric + "_mean"] = array.mean()
            row[metric + "_sd"] = array.std(ddof=1) if len(array) > 1 else None
        summaries.append(row)
    for first, second in COMPARISONS:
        for metric in ("acc_pct", "altered_acc_pct"):
            tests.append(dict(dataset="usps", first=first, second=second, metric=metric,
                              **paired(values["usps", first, metric], values["usps", second, metric])))
    assert len(tests) == 16
    for row, adjusted in zip(tests, holm([r["p_raw"] for r in tests]), strict=True):
        row["p_holm_16"] = adjusted
        row["significant_holm_05"] = bool(adjusted < .05)
    return summaries, tests


def analyze(results, output):
    rows = score_results(results.resolve())
    summaries, tests = summarize(rows)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("per_seed.csv", rows), ("summary.csv", summaries), ("paired_tests.csv", tests)):
        csv_write(output / name, records)
    for row in summaries:
        print(f'{row["dataset"]:7} {row["arm"]:17} clean={row["acc_pct_mean"]:.4f} marked={row["altered_acc_pct_mean"]:.4f} loss={row["loss_pp_mean"]:.4f}')
    print(f"Validated {len(rows)} fits and {len(tests)} paired tests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY / "results")
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    analyze(args.results, args.output)
