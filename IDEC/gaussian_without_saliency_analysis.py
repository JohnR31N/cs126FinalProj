"""Compare uniform, fixed Gaussian, adaptive Gaussian and Gaussian x saliency at seed zero."""
import argparse
import json
from pathlib import Path

from analyze import csv_write
from external_analysis import check_manifest
from gaussian_transfer_analysis import BACKGROUND, CLEAN, LABELS, evaluation, score_dataset, score_student
from gaussian_transfer_study import DATASETS, protocol
from gaussian_without_saliency import REFERENCE, SEED, SOURCES, STUDY
from idec_final.utils import sha256
from simple_gaussian_transfer import SOURCES as FIXED_SOURCES


def score(results, fixed_results, name):
    references = {r["arm"]: r for r in score_dataset(REFERENCE, name) if r["seed"] == SEED}
    cfg = protocol(name)
    cfg["seeds"] = [SEED]
    reference_folder = REFERENCE / name
    reference_manifest = json.loads((reference_folder / "manifest.json").read_text())
    meta = evaluation(reference_folder, name, cfg)
    checksum = sha256(reference_folder / "evaluation.npz")
    scores = dict(references)
    for path, arm, sources in ((fixed_results, "fixed_gaussian", FIXED_SOURCES), (results, "gaussian_only", SOURCES)):
        folder = path / name
        manifest = check_manifest(folder, name, sources)
        assert manifest["config"] == cfg and manifest["arms"] == [arm] and manifest["teacher_seed"] is None
        assert manifest["evaluation_sha256"] == checksum
        assert all(manifest[key] == reference_manifest[key] for key in ("file_md5", "source_url"))
        if arm == "fixed_gaussian":
            assert manifest["center"] == [13.5, 13.5] and manifest["sigma"] == 7
        filename = f"{arm}_{SEED}.npz"
        assert {p.name for p in folder.glob("*.npz")} == {filename}
        scores[arm] = score_student(folder / filename, name, arm, SEED, cfg["clusters"], *meta)
    return scores["uniform"], scores["fixed_gaussian"], scores["gaussian_only"], scores["adaptive"]


def analyze(results, fixed_results, out, datasets=DATASETS):
    if len(set(datasets)) != len(datasets):
        raise ValueError("Select each dataset once.")
    data, contrasts = [], []
    clean = [r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
             r"Dataset & Ordinary & Fixed & Adaptive & Adaptive $\times$ S & Fixed $-$ ordinary\\\midrule"]
    edited = [r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
              r"Dataset & Pairs & Ordinary & Fixed & Adaptive & Adaptive $\times$ S & Fixed $-$ ordinary\\\midrule"]
    for name in datasets:
        ordinary, fixed, gaussian, combined = score(results, fixed_results, name)
        data.extend((ordinary, fixed, gaussian, combined))
        for key in CLEAN + BACKGROUND:
            if gaussian[key] is not None:
                contrasts.append(dict(dataset=name, seed=SEED, metric=key, uniform=ordinary[key], fixed_gaussian=fixed[key],
                                      gaussian_only=gaussian[key], gaussian_times_saliency=combined[key],
                                      fixed_minus_uniform=fixed[key] - ordinary[key], adaptive_minus_fixed=gaussian[key] - fixed[key],
                                      with_minus_without=combined[key] - gaussian[key],
                                      without_minus_uniform=gaussian[key] - ordinary[key]))
        for key, lines in (("acc_pct", clean), ("altered_acc_pct", edited)):
            if gaussian[key] is None:
                continue
            entries = [LABELS[name]]
            if key == "altered_acc_pct":
                entries.append(f"{gaussian['n_eligible']:,}")
            entries.extend(f"{r[key]:.2f}" for r in (ordinary, fixed, gaussian, combined))
            entries.append(f"{fixed[key] - ordinary[key]:+.2f}")
            lines.append(" & ".join(entries) + r" \\")
    if not any(r["n_eligible"] for r in data):
        edited.append(r"\multicolumn{7}{l}{No paired background edit in this selection.}\\")
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / "per_seed.csv", data)
    csv_write(out / "contrasts.csv", contrasts)
    for filename, lines in (("original.tex", clean), ("edited.tex", edited)):
        (out / filename).write_text("\n".join(lines + [r"\bottomrule\end{tabular}"]) + "\n", encoding="ascii")
    print(f"Scored {len(data)} students on {len(datasets)} datasets at seed {SEED}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--results", type=Path, default=STUDY / "results")
    parser.add_argument("--fixed-results", type=Path, default=STUDY / "fixed_results")
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    analyze(args.results, args.fixed_results, args.output, args.datasets)
