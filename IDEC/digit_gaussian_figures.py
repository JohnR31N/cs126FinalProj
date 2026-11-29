"""Draw the final Gaussian masks and five matched-seed accuracy contrasts."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fit_digit_gaussian import DATASETS, SEEDS, STUDY, inputs, protocol, weights_for
from idec_final.utils import ROOT


def weight_examples(output, cache):
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 3.7), layout="constrained")
    cmap = "viridis"
    grid = np.indices((28, 28))
    samples = []
    for name in DATASETS:
        train, _, _ = inputs(name, cache, protocol(name))
        x = train[0].reshape(28, 28).copy()
        t = torch.from_numpy(x.reshape(1, -1))
        fixed = weights_for(t, "fixed")[0].numpy().reshape(28, 28)
        adaptive = weights_for(t, "adaptive")[0].numpy().reshape(28, 28)
        mass = x * fixed
        cy, cx = ((mass * grid[j]).sum() / mass.sum() for j in range(2))
        expected = np.exp(-((grid[0]-cy)**2 + (grid[1]-cx)**2)/(2*7**2))
        np.testing.assert_allclose(adaptive, expected/expected.mean(), rtol=4e-6)
        samples.append((x, fixed, adaptive, cx, cy))
    limit = max(max(row[1].max(), row[2].max()) for row in samples)
    for i, (x, fixed, adaptive, cx, cy) in enumerate(samples):
        a = axes[i]
        a[0].imshow(x, vmin=0, vmax=1, cmap="gray", interpolation="nearest")
        a[0].set_ylabel(DATASETS[i].upper(), fontsize=11)
        for ax, w, center in ((a[1], fixed, (13.5,13.5)), (a[2], adaptive, (cx,cy))):
            im = ax.imshow(w, cmap=cmap, vmin=0, vmax=limit, interpolation="nearest")
            ax.contour(x, levels=[.35], colors="white", linewidths=.65, alpha=.8)
            ax.plot(*center, marker="+", color="#ff6638", markersize=11, markeredgewidth=1.5)
        for ax in a:
            ax.set_xticks([])
            ax.set_yticks([])
        a[2].set_xlabel(f"Shift {np.hypot(cx-13.5,cy-13.5):.2f} pixels", fontsize=8)
    for ax, title in zip(axes[0], ("Training image", "Fixed Gaussian", "Adaptive Gaussian"), strict=True):
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes[:,1:].ravel().tolist(), shrink=.77, label="Pretraining weight")
    fig.savefig(output / "weights.png", dpi=180)
    plt.close(fig)


def differences(output, evidence):
    with (evidence / "paired_tests.csv").open(encoding="utf-8") as src:
        rows = [r for r in csv.DictReader(src) if r["endpoint"] == "marked" and r["first"] == "adaptive"]
    assert len(rows) == 4
    fig, ax = plt.subplots(figsize=(7.0, 2.7), layout="constrained")
    for j, row in enumerate(rows):
        d = [float(row[f"seed_{s}_pp"]) for s in SEEDS]
        ax.scatter(d, j + np.linspace(-.13,.13,len(d)), color="#527886", s=29,
                   label="One seed" if j==0 else None)
        ax.scatter(float(row["mean_pp"]), j, color="#b74920", s=53, marker="D",
                   label="Paired mean" if j==0 else None)
    ax.axvline(0, lw=1, color="#334c60")
    ax.set_yticks(range(len(rows)), [r["dataset"].upper()+"   Adaptive − "+r["second"].capitalize() for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Difference in marked-test accuracy (percentage points)")
    ax.grid(axis="x", alpha=.18)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(output / "paired.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, default=STUDY)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/external")
    parser.add_argument("--weights", action="store_true", help="Also draw the first clean training image in each dataset.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    differences(args.output, args.evidence)
    if args.weights:
        weight_examples(args.output, args.cache)
