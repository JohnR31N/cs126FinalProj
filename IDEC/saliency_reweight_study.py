"""Remove the Gaussian while holding the saved neighborhood saliency fixed."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import save_predictions
from external_analysis import check_manifest
from external_study import manifest
from gaussian_transfer_study import protocol
from idec_final.experiment import assignments
from idec_final.model import Autoencoder, student_q, target_distribution
from idec_final.utils import ROOT, batches, predict, seed_all, sha256
from neighborhood_structure_study import SOURCES as BASE, STUDY as MAP_STUDY, pixel_saliency, tensors

STUDY = ROOT / "saliency_reweight"
ARMS = ("pretrain", "both", "shuffled_pretrain", "shuffled_both")
SOURCES = (*BASE, "saliency_reweight/design.md", "saliency_reweight_study.py")


def weights_from_map(saliency):
    weights = 0.5 + saliency.float()/255
    return weights/weights.mean(1, keepdim=True)


def initialize(images, weights, cfg, seed):
    seed_all(seed)
    model = Autoencoder(cfg["dims"]).to(images.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    for _ in range(cfg["pretrain_epochs"]):
        for ids in batches(len(images), cfg["batch_size"], images.device):
            loss = ((model(images[ids])-images[ids]).square()*weights[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    codes = predict(model.encoder, images).cpu().numpy()
    km = KMeans(n_clusters=cfg["clusters"], n_init=cfg["kmeans_restarts"], random_state=seed).fit(codes)
    return model, torch.from_numpy(km.cluster_centers_).to(images.device)


def refine(model, initial_centers, images, weights, cfg):
    centers = torch.nn.Parameter(initial_centers.clone())
    optimizer = torch.optim.Adam([*model.parameters(), centers], lr=cfg["lr"])
    size = cfg["batch_size"]
    count = (len(images)+size-1)//size
    for step in range(cfg["updates"]):
        if step % cfg["target_interval"] == 0:
            with torch.no_grad():
                target = target_distribution(student_q(predict(model.encoder, images), centers))
        start = (step % count)*size
        batch = images[start:start+size]
        model.train()
        codes = model.encoder(batch)
        q = student_q(codes, centers)
        error = (model.decoder(codes)-batch).square()
        reconstruction = error.mean() if weights is None else (error*weights[start:start+size]).mean()
        loss = cfg["gamma"]*torch.nn.functional.kl_div(
            q.clamp_min(1e-12).log(), target[start:start+size], reduction="batchmean") + reconstruction
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return centers.detach()


def run(output, cache, maps, device, seeds):
    cfg = protocol("usps")
    previous = check_manifest(maps, "usps", BASE)
    assert previous["config"] == cfg
    manifest(output, cfg, device, SOURCES, dataset="usps", arms=list(ARMS),
             maps_sha256=sha256(maps/"fit_targets.npz"), teacher_manifest_sha256=sha256(maps/"manifest.json"),
             evaluation_sha256=previous["evaluation_sha256"])
    train, clean, altered = tensors("usps", cache, device)
    with np.load(maps/"fit_targets.npz") as data:
        saliency = pixel_saliency(data["grid"], 28, device)
        donor = data["donor"]
    np.testing.assert_array_equal(np.sort(donor), np.arange(len(train)))
    assert np.all(donor != np.arange(len(train)))
    for shuffled in (False, True):
        weights = weights_from_map(saliency[donor] if shuffled else saliency)
        torch.testing.assert_close(weights.mean(1), torch.ones(len(train), device=device), atol=1e-6, rtol=0)
        prefix = "shuffled_" if shuffled else ""
        for seed in seeds:
            destinations = {stage: output/f"{prefix}{stage}_{seed}.npz" for stage in ("pretrain", "both")}
            if all(p.exists() for p in destinations.values()):
                continue
            initial, centers = initialize(train, weights, cfg, seed)
            for stage, path in destinations.items():
                if path.exists():
                    continue
                model = copy.deepcopy(initial)
                fitted_centers = refine(model, centers, train, weights if stage == "both" else None, cfg)
                saved = {key: assignments(model, fitted_centers, values).astype(np.uint8)
                         for key, values in (("train", train), ("clean", clean), ("altered", altered))}
                save_predictions(path, **saved)
                print(f"{prefix}{stage} seed {seed} saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/".cache/external")
    parser.add_argument("--maps", type=Path, default=MAP_STUDY/"results/usps")
    parser.add_argument("--output", type=Path, default=STUDY/"results/usps")
    parser.add_argument("--seeds", type=int, choices=range(5), nargs="+", default=list(range(5)))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        run(args.output, args.cache, args.maps, torch.device(args.device), args.seeds)

