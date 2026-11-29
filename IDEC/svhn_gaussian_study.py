"""Add three prespecified Gaussian controls to the SVHN seed-0 pilot."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import normalized_digest, save_predictions
from external_analysis import check_manifest
from external_study import manifest
from idec_final.experiment import assignments
from idec_final.utils import ROOT, save_json, sha256
from saliency_reweight_study import refine
from saliency_screen_study import visual_map, weights_from_map
from svhn_saliency_study import (SOURCES as BASE, STUDY as PARENT, config,
                                 initialize_logged, load_data)

STUDY = ROOT/"svhn_gaussian"
SOURCES = (*BASE, "svhn_gaussian/design.md", "svhn_gaussian_study.py")
ARMS = ("adaptive", "fixed_product", "adaptive_product")
SIGMA = 8.


def gaussian_signals(saliency, side=32):
    if saliency.ndim != 2 or saliency.shape[1] != side*side:
        raise ValueError("Expected flattened square saliency maps.")
    axis = torch.arange(side, device=saliency.device, dtype=saliency.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    positions = torch.stack((xx.flatten(), yy.flatten()), dim=1)
    mass = saliency.sum(1, keepdim=True)
    center = torch.where(mass > 1e-12, saliency@positions/mass.clamp_min(1e-12),
                         saliency.new_full((len(saliency), 2), (side-1)/2))
    distance = (positions[None]-center[:, None]).square().sum(2)
    adaptive = (-distance/(2*SIGMA**2)).exp()
    fixed = (-(positions-(side-1)/2).square().sum(1)/(2*SIGMA**2)).exp()
    return dict(adaptive=adaptive, fixed_product=fixed[None]*saliency,
                adaptive_product=adaptive*saliency), center


def run(output, cache, device):
    cfg = config()
    parent = PARENT/"results"
    previous = check_manifest(parent, "svhn_rgb", BASE)
    assert previous["config"] == cfg
    raw, meta, files = load_data(cache, cfg)
    assert previous["files"] == files
    with np.load(parent/"evaluation.npz") as saved:
        assert set(saved.files) == set(meta)
        for key, value in meta.items():
            np.testing.assert_array_equal(saved[key], value)
    manifest(output, cfg, device, SOURCES, dataset="svhn_rgb", arms=list(ARMS), sigma=SIGMA,
             floor=.25, parent_manifest_sha256_lf=normalized_digest(parent/"manifest.json"),
             evaluation_sha256=sha256(parent/"evaluation.npz"),
             baseline_sha256={arm: sha256(parent/f"{arm}_0.npz") for arm in ("uniform", "saliency_both")})
    arrays = {key: torch.from_numpy(value).to(device, dtype=torch.float32)/50 for key, value in raw.items()}
    train = arrays["train"]
    saliency = torch.cat([visual_map(batch, "frequency", (3, 32, 32)) for batch in train.split(512)])
    digest = hashlib.sha256(saliency.cpu().numpy().tobytes()).hexdigest()
    assert digest == json.loads((parent/"map_evidence.json").read_text())["saliency_sha256"]
    signals, centers = gaussian_signals(saliency)
    values = centers.cpu().numpy()
    map_evidence = dict(saliency_sha256=digest, center_xy_mean=values.mean(0).tolist(),
                        center_xy_sd=values.std(0).tolist(),
                        center_xy_min=values.min(0).tolist(), center_xy_max=values.max(0).tolist(),
                        center_displacement_mean=float(np.linalg.norm(values-15.5, axis=1).mean()),
                        sigma=SIGMA)
    save_json(output/"map_evidence.json", map_evidence)
    with np.load(parent/"preview.npz") as saved:
        preview = torch.from_numpy(saved["saliency"]).to(device)
        preview_signals, preview_centers = gaussian_signals(preview)
        save_predictions(output/"preview.npz", centers=preview_centers.cpu().numpy(),
                         **{name: weights_from_map(signal).cpu().numpy() for name, signal in preview_signals.items()})
    del raw, saliency, centers
    print(f"Same saliency maps verified; mean center shift {map_evidence['center_displacement_mean']:.3f} pixels.", flush=True)
    for arm in ARMS:
        path = output/f"{arm}_0.npz"
        if path.exists():
            continue
        weights = weights_from_map(signals[arm]).repeat(1, 3)
        torch.testing.assert_close(weights.mean(1), torch.ones(len(train), device=device), atol=1e-6, rtol=0)
        model, initial_centers = initialize_logged(train, weights, cfg, 0, arm)
        centers = refine(model, initial_centers, train, weights, cfg)
        save_predictions(path, **{key: assignments(model, centers, values).astype(np.uint8)
                                  for key, values in arrays.items()})
        print(f"{arm}: final cluster assignments saved", flush=True)
        del weights, model, initial_centers, centers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/".cache/svhn")
    parser.add_argument("--output", type=Path, default=STUDY/"results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        run(args.output, args.cache, torch.device(args.device))
