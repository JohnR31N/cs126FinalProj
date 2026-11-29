"""Screen four saliency priors on USPS with student seed zero only."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import save_predictions
from external_study import manifest
from gaussian_saliency_study import donor_order
from gaussian_transfer_analysis import evaluation, score_student
from gaussian_transfer_study import protocol
from geometry_study import SCALE
from idec_final.experiment import assignments
from idec_final.utils import ROOT, save_json, sha256
from neighborhood_structure_study import SOURCES as BASE, tensors
from saliency_reweight_study import initialize, refine
from varied_study import pretrain

STUDY = ROOT / "saliency_screen"
MAPS = ("frequency", "border", "spectral", "gradient")
SOURCES = (*BASE, "saliency_reweight_study.py", "saliency_screen/design.md", "saliency_screen_study.py")
FLOOR = 0.25


def box(x, size=3, mode="reflect"):
    return F.avg_pool2d(F.pad(x, (size//2,)*4, mode=mode), size, stride=1)


def visual_map(images, kind, shape=(1, 28, 28)):
    channels, height, width = shape
    x = (images / SCALE).reshape(-1, *shape)
    if kind == "frequency":
        h = x.new_tensor([1, 4, 6, 4, 1]) / 16
        kernel = (h[:, None]*h[None, :])[None, None].expand(channels, 1, 5, 5)
        smooth = F.conv2d(F.pad(x, (2,)*4, mode="reflect"), kernel, groups=channels)
        score = (smooth-x.mean((2, 3), keepdim=True)).square().sum(1, keepdim=True).sqrt()
    elif kind == "border":
        edge = torch.ones((height, width), dtype=torch.bool, device=x.device)
        edge[2:-2, 2:-2] = False
        background = x[:, :, edge].quantile(0.5, dim=2)
        score = (box(x)-background[:, :, None, None]).square().sum(1, keepdim=True).sqrt()
    elif kind == "spectral":
        frequency = torch.fft.fft2(x.mean(1, keepdim=True))
        log_amplitude = frequency.abs().clamp_min(1e-8).log()
        residual = log_amplitude-box(log_amplitude, mode="circular")
        reconstructed = torch.fft.ifft2(torch.polar(residual.exp(), frequency.angle()))
        score = box(reconstructed.abs().square())
    else:
        raise ValueError(kind)
    return score.flatten(1).detach()


def gradient_map(images, teacher, centers, shape=(1, 28, 28)):
    teacher.eval()
    maps = []
    for batch in images.split(256):
        x = batch.detach().requires_grad_(True)
        codes = teacher.encoder(x)
        distances = (codes[:, None]-centers.detach()[None]).square().sum(2)
        best = distances.topk(2, largest=False, sorted=True).values
        gradient, = torch.autograd.grad((best[:, 1]-best[:, 0]).sum(), x)
        score = box((x.detach()*gradient).abs().reshape(-1, *shape).sum(1, keepdim=True)).flatten(1)
        score = torch.minimum(score, score.quantile(.99, dim=1, keepdim=True))
        maps.append(score.detach())
    return torch.cat(maps)


def weights_from_map(saliency):
    if saliency.ndim != 2 or not torch.isfinite(saliency).all() or (saliency < 0).any():
        raise ValueError("Expected finite, nonnegative image maps.")
    signal = saliency.detach().float()
    mean = signal.mean(1, keepdim=True)
    ratio = torch.where(mean > 1e-12, signal/mean.clamp_min(1e-12), torch.ones_like(signal))
    return FLOOR+(1-FLOOR)*ratio


def choose(rows):
    baseline = next(r for r in rows if r["arm"] == "uniform")
    candidates = [r for r in rows if r["arm"] != "uniform"]
    eligible = [r for r in candidates if r["acc_pct"] > baseline["acc_pct"]
                and r["altered_acc_pct"] > baseline["altered_acc_pct"]]
    ranked = sorted(eligible or candidates, key=lambda r: (
        -(r["acc_pct"]+r["altered_acc_pct"])/2, not r["arm"].endswith("_both"), r["arm"]))
    return dict(arm=ranked[0]["arm"], improves_both=bool(eligible),
                selection_score=(ranked[0]["acc_pct"]+ranked[0]["altered_acc_pct"])/2,
                rule="Both ACCs above fresh uniform; maximize mean ACC; prefer both on exact tie.")


def save_student(path, model, centers, arrays):
    save_predictions(path, **{key: assignments(model, centers, x).astype(np.uint8)
                              for key, x in zip(("train", "clean", "altered"), arrays, strict=True)})


def run(output, cache, device):
    cfg = dict(protocol("usps"), seeds=[0])
    evaluation_path = ROOT/"gaussian_transfer/results/usps/evaluation.npz"
    manifest(output, cfg, device, SOURCES, dataset="usps", maps=list(MAPS), floor=FLOOR,
             teacher_seed=126, evaluation_sha256=sha256(evaluation_path))
    arrays = tensors("usps", cache, device)
    train, _, altered = arrays
    data_path = output/"maps.npz"
    if not data_path.exists():
        all_maps = {}
        for name in MAPS[:-1]:
            all_maps[name] = visual_map(train, name).cpu().numpy()
            all_maps[name+"_audit"] = visual_map(altered, name).cpu().numpy()
        teacher, centers = pretrain(train, train, "none", cfg, 126)
        all_maps["gradient"] = gradient_map(train, teacher, centers).cpu().numpy()
        all_maps["gradient_audit"] = gradient_map(altered, teacher, centers).cpu().numpy()
        all_maps["donor"] = donor_order(len(train))
        save_predictions(data_path, **all_maps)
        del teacher, centers
        print("Four frozen maps saved; teacher fitted without labels.", flush=True)
    with np.load(data_path) as saved:
        maps = {name: torch.from_numpy(saved[name]).to(device) for name in MAPS}
        donor = saved["donor"]
    for value in maps.values():
        assert value.shape == train.shape and value.dtype == torch.float32
    np.testing.assert_array_equal(np.sort(donor), np.arange(len(train)))
    assert np.all(donor != np.arange(len(train)))
    meta = evaluation(evaluation_path.parent, "usps", cfg)
    rows = []
    for kind in ("uniform", *MAPS):
        stages = ("uniform",) if kind == "uniform" else ("pretrain", "both")
        destinations = {stage: output/f'{kind if kind == "uniform" else kind+"_"+stage}_0.npz' for stage in stages}
        weights = torch.ones_like(train) if kind == "uniform" else weights_from_map(maps[kind])
        torch.testing.assert_close(weights.mean(1), torch.ones(len(train), device=device), atol=1e-6, rtol=0)
        if not all(p.exists() for p in destinations.values()):
            initial, initial_centers = initialize(train, weights, cfg, 0)
            for stage, path in destinations.items():
                if path.exists():
                    continue
                student = copy.deepcopy(initial)
                centers = refine(student, initial_centers, train, weights if stage == "both" else None, cfg)
                save_student(path, student, centers, arrays)
        for path in destinations.values():
            arm = path.stem[:-2]
            row = score_student(path, "usps", arm, 0, 10, *meta)
            rows.append(row)
            print(f'{arm}: clean={row["acc_pct"]:.4f} marked={row["altered_acc_pct"]:.4f}', flush=True)
    selected = dict(choose(rows), maps_sha256=sha256(data_path),
                    predictions_sha256={r["arm"]: sha256(output/f'{r["arm"]}_0.npz') for r in rows})
    selection_path = output/"selection.json"
    if selection_path.exists():
        assert json.loads(selection_path.read_text()) == selected
    else:
        save_json(selection_path, selected)
    print("Selected before controls: " + selected["arm"], flush=True)
    kind, stage = selected["arm"].rsplit("_", 1)
    for control, signal in (("shuffled", maps[kind][donor]),
                            ("mean_map", maps[kind].mean(0, keepdim=True).expand_as(train))):
        path = output/f"{control}_0.npz"
        if not path.exists():
            weights = weights_from_map(signal)
            student, initial_centers = initialize(train, weights, cfg, 0)
            centers = refine(student, initial_centers, train, weights if stage == "both" else None, cfg)
            save_student(path, student, centers, arrays)
        row = score_student(path, "usps", control, 0, 10, *meta)
        print(f'{control}: clean={row["acc_pct"]:.4f} marked={row["altered_acc_pct"]:.4f}', flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/".cache/external")
    parser.add_argument("--output", type=Path, default=STUDY/"results/usps")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        run(args.output, args.cache, torch.device(args.device))
