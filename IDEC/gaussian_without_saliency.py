"""Fit the seed-0 adaptive Gaussian alone on the five archived transfer splits."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import save_predictions
from external_analysis import check_manifest
from external_study import manifest
from gaussian_refinement_study import fit, spatial_weights
from gaussian_transfer_study import DATASETS, SOURCES as TRANSFER_SOURCES, prepare, protocol
from geometry_study import SCALE
from idec_final.experiment import assignments
from idec_final.utils import ROOT, sha256


REFERENCE = ROOT / "gaussian_transfer/results"
STUDY = ROOT / "gaussian_transfer/without_saliency"
SOURCES = (*TRANSFER_SOURCES, "gaussian_transfer/without_saliency/design.md", "gaussian_without_saliency.py")
SEED = 0


def run(name, cache, out, device):
    cfg = protocol(name)
    ref_folder = REFERENCE / name
    ref = check_manifest(ref_folder, name, TRANSFER_SOURCES)
    assert cfg == ref["config"] and SEED in cfg["seeds"]
    cfg["seeds"] = [SEED]
    manifest(out, cfg, device, SOURCES, dataset=name, arms=["gaussian_only"], teacher_seed=None,
             file_md5=ref["file_md5"], source_url=ref["source_url"],
             evaluation_sha256=sha256(ref_folder / "evaluation.npz"))
    destination = out / f"gaussian_only_{SEED}.npz"
    if destination.exists():
        return
    images, altered, meta = prepare(name, cache, cfg)
    with np.load(ref_folder / "evaluation.npz") as saved:
        assert set(saved.files) == set(meta)
        for key in meta:
            np.testing.assert_array_equal(meta[key], saved[key])
    train = torch.from_numpy(images["train"]).to(device) * SCALE
    test = torch.from_numpy(images["test"]).to(device) * SCALE
    edited = torch.from_numpy(altered).to(device) * SCALE
    weights = spatial_weights(train, "centroid")
    torch.testing.assert_close(weights.mean(1), torch.ones_like(train[:, 0]), atol=1e-6, rtol=0)
    student, centers = fit(train, weights, cfg, SEED)
    def predict(batch):
        return assignments(student, centers, batch).astype(np.uint8)
    save_predictions(destination, train=predict(train), clean=predict(test),
                     altered=predict(edited) if len(edited) else np.empty(0, dtype=np.uint8))
    print(f"{name} Gaussian alone seed {SEED}: saved {len(train)} fit and {len(test)} test assignments.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/external")
    parser.add_argument("--output", type=Path, default=ROOT / "scratch/gaussian_without_saliency")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        for name in args.datasets:
            run(name, args.cache, args.output / name, torch.device(args.device))
