"""Score saliency-only reconstruction with its prespecified stage and map controls."""
import argparse
from pathlib import Path

import numpy as np

from analyze import csv_write
from analyze_stages import matches_training_digest
from digit_gaussian_analysis import holm, paired
from external_analysis import check_manifest
from gaussian_transfer_analysis import evaluation, score_student
from gaussian_transfer_study import protocol
from idec_final.utils import ROOT, sha256
from neighborhood_structure_analysis import METRICS, score_results
from neighborhood_structure_study import STUDY as BASE_STUDY
from saliency_reweight_study import ARMS, SOURCES, STUDY

COMPARISONS = (("pretrain", "pixels"), ("pretrain", "adaptive_prior"), ("pretrain", "saliency"),
               ("pretrain", "shuffled_pretrain"), ("both", "pretrain"), ("both", "shuffled_both"),
               ("both", "pixels"), ("both", "adaptive_prior"))


def analyze(results, baseline_results, maps, output):
    results = results.resolve()
    cfg = protocol("usps")
    evidence = check_manifest(results, "usps", SOURCES)
    assert evidence["config"] == cfg and evidence["arms"] == list(ARMS)
    assert evidence["maps_sha256"] == sha256(maps/"fit_targets.npz")
    assert matches_training_digest(maps/"manifest.json", evidence["teacher_manifest_sha256"])
    assert evidence["evaluation_sha256"] == sha256(ROOT/"gaussian_transfer/results/usps/evaluation.npz")
    assert {p.name for p in results.glob("*.npz")} == {f"{a}_{s}.npz" for a in ARMS for s in range(5)}
    rows = [r for r in score_results(baseline_results.resolve())
            if r["dataset"] == "usps" and r["arm"] in ("pixels", "adaptive_prior", "saliency")]
    meta = evaluation(ROOT/"gaussian_transfer/results/usps", "usps", cfg)
    for arm in ARMS:
        for seed in range(5):
            path = results/f"{arm}_{seed}.npz"
            row = score_student(path, "usps", arm, seed, 10, *meta)
            rows.append(dict(row, assignments=path.relative_to(ROOT).as_posix(), sha256=sha256(path)))
    assert len(rows) == 35
    summaries, values = [], {}
    for arm in (*ARMS, "pixels", "adaptive_prior", "saliency"):
        group = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["seed"])
        assert [r["seed"] for r in group] == list(range(5))
        row = {key: group[0][key] for key in ("dataset", "arm", "n_fit", "n_test", "n_eligible", "n_changed")}
        row["n_seeds"] = 5
        for key in METRICS:
            v = np.array([r[key] for r in group])
            values[arm, key] = v
            row[key+"_mean"], row[key+"_sd"] = v.mean(), v.std(ddof=1)
        summaries.append(row)
    tests = []
    for first, second in COMPARISONS:
        for metric in ("acc_pct", "altered_acc_pct"):
            tests.append(dict(dataset="usps", first=first, second=second, metric=metric,
                              **paired(values[first, metric], values[second, metric])))
    assert len(tests) == 16
    for row, adjusted in zip(tests, holm([r["p_raw"] for r in tests]), strict=True):
        row["p_holm_16"] = adjusted
        row["significant_holm_05"] = bool(adjusted < .05)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("per_seed.csv", rows), ("summary.csv", summaries), ("paired_tests.csv", tests)):
        csv_write(output/name, records)
    for row in summaries:
        print(f'{row["arm"]:18} clean={row["acc_pct_mean"]:.4f} marked={row["altered_acc_pct_mean"]:.4f} loss={row["loss_pp_mean"]:.4f}')
    print("Validated 20 new students, 15 controls and 16 paired tests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY/"results/usps")
    parser.add_argument("--baseline-results", type=Path, default=BASE_STUDY/"results")
    parser.add_argument("--maps", type=Path, default=BASE_STUDY/"results/usps")
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    analyze(args.results, args.baseline_results, args.maps, args.output)
