"""Fit a single shared, fixed-center Gaussian pretraining mask at student seed zero."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import save_predictions
from external_analysis import check_manifest
from external_study import manifest
from gaussian_refinement_study import fit
from gaussian_transfer_study import DATASETS, SOURCES as TRANSFER_SOURCES, prepare, protocol
from gaussian_without_saliency import REFERENCE, SEED
from geometry_study import SCALE, gaussian_weights
from idec_final.experiment import assignments
from idec_final.utils import ROOT, sha256


SOURCES = (*TRANSFER_SOURCES, "gaussian_without_saliency.py", "simple_gaussian_transfer.py",
           "gaussian_transfer/without_saliency/fixed_design.md")


def run(name, cache, out, device):
    cfg = protocol(name)
    folder = REFERENCE / name
    original = check_manifest(folder, name, TRANSFER_SOURCES)
    assert cfg == original["config"]
    cfg["seeds"] = [SEED]
    manifest(out, cfg, device, SOURCES, dataset=name, arms=["fixed_gaussian"], teacher_seed=None,
             center=[13.5, 13.5], sigma=7, evaluation_sha256=sha256(folder / "evaluation.npz"),
             file_md5=original["file_md5"], source_url=original["source_url"])
    destination = out / f"fixed_gaussian_{SEED}.npz"
    if destination.exists():
        return
    images, altered, metadata = prepare(name, cache, cfg)
    with np.load(folder / "evaluation.npz") as original_views:
        assert set(metadata) == set(original_views.files)
        for key, values in metadata.items():
            np.testing.assert_array_equal(values, original_views[key])
    train = torch.from_numpy(images["train"]).to(device) * SCALE
    shared = gaussian_weights(device)
    torch.testing.assert_close(shared.mean(), shared.new_tensor(1.0), atol=1e-6, rtol=0)
    student, centers = fit(train, shared.expand_as(train), cfg, SEED)
    predictions = {"train": assignments(student, centers, train).astype(np.uint8)}
    for split, pixels in (("clean", images["test"]), ("altered", altered)):
        batch = torch.from_numpy(pixels).to(device) * SCALE
        predictions[split] = assignments(student, centers, batch).astype(np.uint8) if len(batch) else np.empty(0, np.uint8)
    save_predictions(destination, **predictions)
    print(f"{name}: fixed Gaussian seed {SEED} saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/external")
    parser.add_argument("--output", type=Path, default=ROOT / "scratch/simple_gaussian")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        for name in args.datasets:
            run(name, args.cache, args.output / name, torch.device(args.device))
