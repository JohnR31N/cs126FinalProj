"""Transfer the frozen SVHN Gaussian-times-saliency recipe to full MNIST."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import normalized_digest, save_predictions
from external_study import manifest
from geometry_study import SCALE
from idec_final.data import FILES, load_mnist
from idec_final.model import student_q
from idec_final.utils import ROOT, predict, save_json, seed_all, sha256
from saliency_reweight_study import refine
from saliency_screen_study import visual_map, weights_from_map
from svhn_saliency_study import initialize_logged
from varied_backgrounds import dataset as background_data


STUDY = ROOT/"mnist_gaussian"
ARMS = ("uniform", "saliency_both", "adaptive", "fixed_product", "adaptive_product")
SOURCES = ("mnist_gaussian/design.md", "mnist_gaussian_study.py", "protocol.json",
           "idec_final/data.py", "idec_final/model.py", "idec_final/utils.py",
           "saliency_screen_study.py", "saliency_reweight_study.py", "svhn_saliency_study.py",
           "svhn_gaussian_study.py", "svhn_gaussian/design.md", "geometry_study.py",
           "varied_backgrounds.py", "clean_neighborhood_study.py", "external_study.py")


def config():
    cfg = json.loads((ROOT/"protocol.json").read_text())
    cfg.update(seeds=[0], train_size=60000)
    return cfg


def gaussian_signals(saliency, side):
    """Keep the frozen SVHN expression, with sigma/width fixed at one quarter."""
    if saliency.ndim != 2 or saliency.shape[1] != side*side:
        raise ValueError("Expected flattened square saliency maps.")
    if not torch.isfinite(saliency).all() or (saliency < 0).any():
        raise ValueError("Saliency must be finite and nonnegative.")
    saliency = saliency.detach()
    axis = torch.arange(side, device=saliency.device, dtype=saliency.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    positions = torch.stack((xx.flatten(), yy.flatten()), dim=1)
    mass = saliency.sum(1, keepdim=True)
    center = torch.where(mass > 1e-12, saliency@positions/mass.clamp_min(1e-12),
                         saliency.new_full((len(saliency), 2), (side-1)/2))
    distance = (positions[None]-center[:, None]).square().sum(2)
    sigma = side/4
    adaptive = (-distance/(2*sigma**2)).exp()
    fixed = (-(positions-(side-1)/2).square().sum(1)/(2*sigma**2)).exp()
    return dict(adaptive=adaptive, fixed_product=fixed[None]*saliency,
                adaptive_product=adaptive*saliency), center


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def prepare():
    train, labels, test, test_labels = load_mnist()
    cfg = config()
    ids = np.random.default_rng(cfg["split_seed"]).permutation(len(train))
    _, backgrounds, meta = background_data()
    np.testing.assert_array_equal(backgrounds["test"]["clean"], test)
    np.testing.assert_array_equal(meta["test_digit"], test_labels)
    images = dict(train=train[ids], test=test, marked=backgrounds["test"]["varied"][0],
                  redraw=backgrounds["test"]["varied"][1])
    evaluation = dict(train_ids=ids, test_ids=np.arange(len(test)),
                      train_class=labels[ids].astype(np.uint8), test_class=test_labels.astype(np.uint8),
                      test_boxes=meta["test_boxes"], test_types=meta["test_types"][:2])
    return images, evaluation


def run(output, device):
    seed_all(0)
    cfg = config()
    images, evaluation = prepare()
    manifest(output, cfg, device, SOURCES, dataset="mnist", arms=list(ARMS), sigma=7., sigma_fraction=.25,
             saliency="frequency_grayscale", floor=.25, weighting_stage="pretrain_and_clustering",
             official_md5=FILES, input_sha256={k: digest(v) for k, v in images.items()},
             svhn_recipe_manifest_sha256_lf=normalized_digest(ROOT/"svhn_gaussian/results/manifest.json"))
    evaluation_path = output/"evaluation.npz"
    if evaluation_path.exists():
        with np.load(evaluation_path) as saved:
            assert set(saved.files) == set(evaluation)
            for key, value in evaluation.items():
                np.testing.assert_array_equal(saved[key], value)
    else:
        save_predictions(evaluation_path, **evaluation)
    arrays = {key: torch.from_numpy(values).to(device)*SCALE for key, values in images.items()}
    train = arrays["train"]
    start = time.perf_counter()
    saliency = torch.cat([visual_map(batch, "frequency", (1, 28, 28)) for batch in train.split(512)])
    if device.type == "cuda":
        torch.cuda.synchronize()
    saliency_seconds = time.perf_counter()-start
    signals, centers = gaussian_signals(saliency, 28)
    signals["saliency_both"] = saliency
    values = centers.cpu().numpy()
    record = dict(saliency_sha256=digest(saliency.cpu().numpy()), saliency_seconds=saliency_seconds,
                  center_xy_mean=values.mean(0).tolist(), center_xy_sd=values.std(0).tolist(),
                  center_displacement_mean=float(np.linalg.norm(values-13.5, axis=1).mean()),
                  sigma=7., weights={})
    for arm in ARMS[1:]:
        weights = weights_from_map(signals[arm])
        torch.testing.assert_close(weights.mean(1), torch.ones(len(train), device=device), atol=1e-6, rtol=0)
        record["weights"][arm] = dict(sha256=digest(weights.cpu().numpy()),
                                     minimum=float(weights.min()), maximum=float(weights.max()),
                                     mean=float(weights.mean()))
    save_json(output/"map_evidence.json", record)
    preview_map = visual_map(arrays["test"][:16], "frequency", (1, 28, 28))
    preview_signals, preview_centers = gaussian_signals(preview_map, 28)
    preview_signals["saliency_both"] = preview_map
    save_predictions(output/"preview.npz", ids=np.arange(16), images=images["test"][:16].reshape(-1, 28, 28),
                     saliency=preview_map.cpu().numpy(), centers=preview_centers.cpu().numpy(),
                     **{k: weights_from_map(v).cpu().numpy() for k, v in preview_signals.items()})
    del images, preview_map, preview_signals, preview_centers, values, centers, weights
    print(f"MNIST: frozen contrast saliency; sigma 7/28; map time {saliency_seconds:.2f}s", flush=True)
    for arm in ARMS:
        path, record_path = output/f"{arm}_0.npz", output/f"{arm}_0.json"
        if path.exists() and record_path.exists():
            assert json.loads(record_path.read_text())["predictions_sha256"] == sha256(path)
            continue
        weights = torch.ones_like(train) if arm == "uniform" else weights_from_map(signals[arm])
        start = time.perf_counter()
        model, initial = initialize_logged(train, weights, cfg, 0, arm)
        pretrain_seconds = time.perf_counter()-start
        start = time.perf_counter()
        centers = refine(model, initial, train, None if arm == "uniform" else weights, cfg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        refinement_seconds = time.perf_counter()-start
        saved = dict(centers=centers.cpu().numpy())
        for split, data in arrays.items():
            z = predict(model.encoder, data)
            saved[split] = student_q(z, centers).argmax(1).cpu().numpy().astype(np.uint8)
            saved[split+"_embedding"] = z.cpu().numpy()
        torch.save(dict(model=model.state_dict(), centers=centers), output/f"{arm}_0.pt")
        save_predictions(path, **saved)
        save_json(record_path, dict(arm=arm, seed=0, pretrain_seconds=pretrain_seconds,
                                   refinement_seconds=refinement_seconds, predictions_sha256=sha256(path),
                                   evaluation_sha256=sha256(evaluation_path)))
        print(f"{arm}: saved; pretraining {pretrain_seconds:.1f}s, refinement {refinement_seconds:.1f}s", flush=True)
        del weights, model, initial, centers, saved, z


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY/"results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        run(args.output, torch.device(args.device))
