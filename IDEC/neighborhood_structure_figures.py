"""Audit neighborhood saliency on fixed held-out USPS background edits."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from adaptive_saliency_study import combined_weights
from analyze import csv_write
from gaussian_refinement_study import spatial_weights
from geometry_study import SCALE
from idec_final.utils import ROOT
from neighborhood_structure_study import STUDY, pixel_saliency, tensors


def figures(cache, output, results):
    _, clean, marked = tensors("usps", cache, torch.device("cpu"))
    with np.load(ROOT / "gaussian_transfer/results/usps/evaluation.npz") as meta:
        idx = meta["eligible_ids"]
    clean = clean[idx]
    with np.load(results / "usps/audit_maps.npz") as saved:
        saliency = pixel_saliency(saved["grid"], 28, torch.device("cpu"))
    prior = spatial_weights(marked, "centroid")
    combined = combined_weights(prior, saliency)
    only = 0.5 + saliency.float()/255
    only /= only.mean(1, keepdim=True)
    masks = {"original": clean > 0, "symbols": marked != clean, "empty": marked == 0}
    assert not (masks["original"] & masks["symbols"]).any()
    for mask in masks.values():
        assert mask.any(dim=1).all()
    maps = {"saliency": saliency.float()/255, "saliency_only": only, "prior": prior, "combined": combined}
    per_image, summary = [], []
    for name, weights in maps.items():
        values = {region: (weights*mask).sum(1)/mask.sum(1) for region, mask in masks.items()}
        diff = values["original"] - values["symbols"]
        for i, identifier in enumerate(idx):
            per_image.append(dict(test_id=int(identifier), map=name,
                                  **{region: float(x[i]) for region, x in values.items()},
                                  original_minus_symbols=float(diff[i])))
        summary.append(dict(map=name, n_images=len(idx),
                            **{region+"_mean": float(x.mean()) for region, x in values.items()},
                            original_minus_symbols_mean=float(diff.mean()),
                            original_gt_symbols_fraction=float((diff > 0).float().mean())))
    output.mkdir(parents=True, exist_ok=True)
    csv_write(output / "map_audit.csv", per_image)
    csv_write(output / "map_summary.csv", summary)
    selected = (np.arange(4) * len(idx) // 4).astype(int)
    fig, axes = plt.subplots(4, 6, figsize=(12.6, 8.6), layout="constrained")
    columns = (("Original", clean/SCALE, "gray", 1),
               ("With symbols", marked/SCALE, "gray", 1),
               ("Neighborhood saliency", saliency.float()/255, "magma", 1),
               ("Saliency-only weights", only, "magma", 4),
               ("Adaptive Gaussian", prior, "magma", 4),
               ("Gaussian x saliency", combined, "magma", 4))
    for c, (title, values, cmap, vmax) in enumerate(columns):
        for r, i in enumerate(selected):
            image = axes[r, c].imshow(values[i].reshape(28, 28), cmap=cmap, vmin=0, vmax=vmax)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(title, fontsize=10)
            if c == 0:
                axes[r, c].set_ylabel(f"Test image {idx[i]}", fontsize=9)
        if c >= 2:
            fig.colorbar(image, ax=axes[:, c], shrink=.65, location="bottom")
    fig.suptitle("Held-out diagnostic: sensitivity need not mean task relevance", fontsize=13)
    fig.savefig(output / "saliency.png", dpi=180)
    plt.close(fig)
    for row in summary:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/external")
    parser.add_argument("--output", type=Path, default=STUDY)
    parser.add_argument("--results", type=Path, default=STUDY / "results")
    args = parser.parse_args()
    with threadpool_limits(4):
        figures(args.cache, args.output, args.results)
