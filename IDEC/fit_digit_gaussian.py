"""Fit ordinary IDEC, a fixed Gaussian or the final adaptive Gaussian on clean digits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import save_predictions
from external_study import manifest
from gaussian_refinement_study import fit, spatial_weights
from gaussian_transfer_study import SOURCES as TRANSFER_SOURCES, prepare, protocol as external_protocol
from geometry_study import SCALE, gaussian_weights
from idec_final.experiment import assignments
from idec_final.utils import ROOT, sha256
from varied_backgrounds import dataset as mnist_data


DATASETS = ("mnist", "usps")
ARMS = ("ordinary", "fixed", "adaptive")
SEEDS = tuple(range(5))
STUDY = ROOT / "digit_gaussian"
SOURCES = (*TRANSFER_SOURCES, "digit_gaussian/design.md", "fit_digit_gaussian.py", "idec_final/data.py")


def protocol(name):
    return external_protocol("usps") if name == "usps" else json.loads((ROOT / "protocol.json").read_text())


def metadata_file(name):
    return ROOT / ("varied/results/evaluation.npz" if name == "mnist" else "gaussian_transfer/results/usps/evaluation.npz")


def inputs(name, cache, cfg):
    if name == "mnist":
        recorded, raw, meta = mnist_data()
        assert cfg == recorded
        arrays = raw["train"]["clean"], raw["test"]["clean"], raw["test"]["varied"][0]
    else:
        raw, marked, meta = prepare("usps", cache, cfg)
        arrays = raw["train"], raw["test"], marked
    with np.load(metadata_file(name)) as original:
        assert set(meta) == set(original.files)
        for key, values in meta.items():
            np.testing.assert_array_equal(values, original[key])
    return arrays


def weights_for(images, arm):
    if arm == "fixed":
        return gaussian_weights(images.device).expand_as(images)
    if arm == "adaptive":
        return spatial_weights(images, "centroid")
    if arm == "ordinary":
        return torch.ones_like(images)
    raise ValueError(arm)


def run(name, arms, seeds, cache, output, device):
    cfg = protocol(name)
    train, clean, marked = (torch.from_numpy(x).to(device) * SCALE for x in inputs(name, cache, cfg))
    for arm in arms:
        folder = output / name / arm
        manifest(folder, cfg, device, SOURCES, dataset=name, arm=arm,
                 evaluation_sha256=sha256(metadata_file(name)), teacher=None)
        weight = weights_for(train, arm)
        for seed in seeds:
            dest = folder / f"seed_{seed}.npz"
            if dest.exists():
                continue
            student, centers = fit(train, weight, cfg, seed)
            pred = {key: assignments(student, centers, images).astype(np.uint8)
                    for key, images in (("train", train), ("clean", clean), ("altered", marked))}
            save_predictions(dest, **pred)
            print(f"{name} {arm} seed {seed} saved", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["mnist"])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["adaptive"])
    parser.add_argument("--seeds", "--seed", nargs="+", type=int, choices=SEEDS, default=[0])
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/external", help="USPS cache. MNIST uses MNIST_CACHE.")
    parser.add_argument("--output", type=Path, default=ROOT / "scratch/digit_gaussian")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        for name in args.datasets:
            run(name, args.arms, args.seeds, args.cache, args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
