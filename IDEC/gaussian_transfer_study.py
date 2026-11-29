"""Fit the frozen adaptive Gaussian recipe and its paired pixel control outside MNIST."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from adaptive_saliency_study import combined_weights
from clean_neighborhood_study import save_predictions
from external_data import BASE, FILES, SIZES, load_external
from external_study import manifest
from gaussian_refinement_study import fit, spatial_weights
from gaussian_saliency_study import cluster_saliency
from gaussian_transfer_data import CUB_MD5, CUB_NAME, CUB_RECORD, bird_test, load_cub, symbol_test
from geometry_study import SCALE
from idec_final.experiment import assignments
from idec_final.utils import ROOT
from varied_study import pretrain


DATASETS = ("usps", "kmnist", "fashion", "cifar10_gray", "cub200_gray")
ARMS = ("uniform", "adaptive")
SOURCES = ("gaussian_transfer/design.md", "gaussian_transfer_study.py", "gaussian_transfer_data.py",
           "protocol.json", "external_data.py", "external_study.py", "gaussian_refinement_study.py",
           "gaussian_saliency_study.py", "adaptive_saliency_study.py", "varied_study.py",
           "varied_backgrounds.py", "geometry_study.py", "background_probe_study.py", "dec_background_study.py",
           "idec_final/utils.py", "idec_final/model.py", "idec_final/experiment.py", "clean_neighborhood_study.py")


def protocol(name):
    cfg = json.loads((ROOT / "protocol.json").read_text())
    cfg["train_size"] = 5994 if name == "cub200_gray" else min(cfg["train_size"], SIZES[name][0])
    if name == "cub200_gray":
        cfg["clusters"] = 200
    return cfg


def prepare(name, cache, cfg):
    if name == "cub200_gray":
        images, meta = load_cub(cache, cfg)
        altered = bird_test(images["test"], meta["guarded_boxes"])
        meta["eligible_ids"] = np.arange(len(altered))
    else:
        images, meta = load_external(name, cache, cfg)
        with np.load(ROOT / f"external_benchmarks/results/{name}/evaluation.npz") as original:
            for key in ("train_ids", "train_class", "test_class"):
                np.testing.assert_array_equal(meta[key], original[key])
        meta["test_ids"] = np.arange(len(images["test"]))
        if name == "cifar10_gray":
            altered = images["test"][:0]
            meta["eligible_ids"] = np.empty(0, dtype=np.int64)
        else:
            altered, geometry = symbol_test(images["test"])
            meta.update(geometry)
    meta["changed"] = np.any(altered != images["test"][meta["eligible_ids"]], axis=1)
    return images, altered, meta


def run(name, cache, out, device):
    cfg = protocol(name)
    is_bird = name == "cub200_gray"
    manifest(out, cfg, device, SOURCES, dataset=name, arms=list(ARMS), teacher_seed=126,
             file_md5={CUB_NAME: CUB_MD5} if is_bird else FILES[name], source_url=CUB_RECORD if is_bird else BASE[name])
    images, altered, meta = prepare(name, cache, cfg)
    save_predictions(out / "evaluation.npz", **meta)
    train = torch.from_numpy(images["train"]).to(device) * SCALE
    test = torch.from_numpy(images["test"]).to(device) * SCALE
    edited = torch.from_numpy(altered).to(device) * SCALE
    print(f"{name}: {len(train)} fit, {len(test)} test, {len(edited)} paired backgrounds", flush=True)
    required = [(seed, arm) for seed in cfg["seeds"] for arm in ARMS if not (out / f"{arm}_{seed}.npz").exists()]
    if not required:
        return
    weights = {"uniform": torch.ones_like(train)}
    if any(arm == "adaptive" for _, arm in required):
        teacher, teacher_centers = pretrain(train, train, "none", cfg, 126)
        teacher.eval()
        saliency = torch.from_numpy(cluster_saliency(teacher.encoder, teacher_centers, train)).to(device)
        weights["adaptive"] = combined_weights(spatial_weights(train, "centroid"), saliency)
        torch.testing.assert_close(weights["adaptive"].mean(1), torch.ones_like(train[:, 0]), atol=1e-6, rtol=0)
        del teacher, teacher_centers, saliency
    for seed, arm in required:
        student, centers = fit(train, weights[arm], cfg, seed)
        pred = dict(train=assignments(student, centers, train).astype(np.uint8),
                    clean=assignments(student, centers, test).astype(np.uint8))
        pred["altered"] = (assignments(student, centers, edited).astype(np.uint8) if len(edited)
                           else np.empty(0, dtype=np.uint8))
        save_predictions(out / f"{arm}_{seed}.npz", **pred)
        print(f"{name}: {arm} seed {seed} saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/external")
    parser.add_argument("--output", type=Path, default=ROOT / "scratch/gaussian_transfer")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        for dataset in args.datasets:
            run(dataset, args.cache, args.output / dataset, torch.device(args.device))
