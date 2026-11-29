"""Independent contingency-table audit and optional saved-initialization replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from consensus_study import ARMS, DOMAINS, STUDY
from idec_final.utils import save_json


def independent_scores(labels, clusters):
    table = np.bincount(10*labels.astype(np.int64)+clusters, minlength=100).reshape(10, 10)
    n = table.sum()
    rows, columns = linear_sum_assignment(-table)
    probability = table/n
    a, b = probability.sum(1), probability.sum(0)
    positive = probability > 0
    information = (probability[positive]*np.log(probability[positive]/(a[:, None]*b)[positive])).sum()
    entropy_a = -(a[a > 0]*np.log(a[a > 0])).sum()
    entropy_b = -(b[b > 0]*np.log(b[b > 0])).sum()
    choose = lambda x: (x*(x-1)/2).sum()
    pairs, row_pairs, col_pairs = choose(table), choose(table.sum(1)), choose(table.sum(0))
    expected = row_pairs*col_pairs/(n*(n-1)/2)
    return dict(acc_pct=float(100*table[rows, columns].sum()/n),
                nmi=float(2*information/(entropy_a+entropy_b)),
                ari=float((pairs-expected)/((row_pairs+col_pairs)/2-expected)))


def verify(results, analysis):
    rows = list(csv.DictReader((analysis/"all_scores.csv").open()))
    assert len(rows) == 42
    seen = set()
    for row in rows:
        domain, arm, split = (row[k] for k in ("dataset", "arm", "split"))
        assert domain in DOMAINS and arm in ARMS and (domain, arm, split) not in seen
        seen.add((domain, arm, split))
        with np.load(results/domain/"evaluation.npz") as meta, np.load(results/domain/f"{arm}_0.npz") as data:
            scores = independent_scores(meta["test_class"], data[split])
        for key, value in scores.items():
            np.testing.assert_allclose(value, float(row[key]), atol=1e-12, rtol=0)
    probes = list(csv.DictReader((analysis/"mnist_marked/probes.csv").open()))
    assert len(probes) == 48
    with np.load(results/"mnist_marked/evaluation.npz") as meta:
        types = meta["test_types"]
    for row in probes:
        slot, split, attr = int(row["slot"]), row["split"], row["attribute"]
        values = types[0 if split == "marked" else 1, :, slot]
        target = values//24 if attr == "shape" else values % 3
        with np.load(analysis/f"mnist_marked/{row['arm']}_probe_predictions.npz") as saved:
            actual = 100*np.mean(saved[f"{attr}_{slot}_{split}"] == target)
        np.testing.assert_allclose(actual, float(row["acc_pct"]), atol=1e-12, rtol=0)
    return dict(score_rows_checked=len(rows), probe_rows_checked=len(probes),
                numeric_oracle="Independent NumPy contingency formulas and SciPy Hungarian assignment")


def replay_svhn(results, cache):
    import torch
    from threadpoolctl import threadpool_limits
    from consensus_study import config
    from dec_background_study import fingerprint
    from idec_final.model import Autoencoder, student_q
    from idec_final.utils import predict, seed_all
    from saliency_reweight_study import refine
    from svhn_saliency_study import load_data

    folder, cfg = results/"svhn", config("svhn")
    device = torch.device("cuda")
    seed_all(0)
    raw, _, _ = load_data(cache, cfg)
    images = {k: torch.from_numpy(v).to(device, dtype=torch.float32)/50 for k, v in raw.items()}
    saved = torch.load(folder/"initialization.pt", map_location=device, weights_only=True)
    model = Autoencoder(cfg["dims"]).to(device)
    model.load_state_dict(saved["model"])
    signature = fingerprint([*model.parameters(), saved["centers"]])
    assert signature == json.loads((folder/"initialization.json").read_text())["fingerprint"]
    with threadpool_limits(4):
        centers = refine(model, saved["centers"], images["train"], None, cfg)
    result = dict(start_sha256=signature)
    with np.load(folder/"idec_0.npz") as expected:
        result["max_center_abs_difference"] = float(np.abs(centers.cpu().numpy()-expected["centers"]).max())
        for split, values in images.items():
            z = predict(model.encoder, values)
            labels = student_q(z, centers).argmax(1).cpu().numpy()
            result[split+"_prediction_disagreements"] = int(np.count_nonzero(labels != expected[split]))
            result[split+"_max_embedding_abs_difference"] = float(np.abs(z.cpu().numpy()-expected[split+"_embedding"]).max())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY/"results")
    parser.add_argument("--analysis", type=Path, default=STUDY/"analysis")
    parser.add_argument("--output", type=Path, default=STUDY/"verification.json")
    parser.add_argument("--replay-svhn", action="store_true")
    parser.add_argument("--svhn-cache", type=Path)
    args = parser.parse_args()
    report = verify(args.results, args.analysis)
    if args.replay_svhn:
        if args.svhn_cache is None:
            parser.error("--replay-svhn requires --svhn-cache and the local initialization checkpoint")
        report["svhn_replay"] = replay_svhn(args.results, args.svhn_cache)
    save_json(args.output, report)
    print(json.dumps(report, indent=2))
