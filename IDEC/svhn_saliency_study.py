"""Run the prespecified full-RGB SVHN seed-0 saliency transfer pilot."""
import argparse
import copy
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import save_predictions
from external_study import manifest
from gaussian_saliency_study import donor_order
from idec_final.experiment import assignments
from idec_final.model import Autoencoder
from idec_final.utils import ROOT, batches, predict, save_json, seed_all, sha256
from saliency_reweight_study import refine
from saliency_screen_study import SOURCES as BASE, visual_map, weights_from_map

STUDY = ROOT/"svhn_saliency"
SOURCES = (*BASE, "svhn_saliency/design.md", "svhn_saliency_study.py")
ARMS = ("uniform", "saliency_pretrain", "saliency_both", "shuffled_both")
FILES = {"train": (73257, "e26dedcc434d2e4c54c9b2d4a06d8373"),
         "test": (26032, "eb5a983be6a315427106f1b164d9cef3")}
BASE_URL = "https://ufldl.stanford.edu/housenumbers/"


def config():
    cfg = json.loads((ROOT/"protocol.json").read_text())
    cfg.update(seeds=[0], train_size=73257, dims=[3072, 500, 500, 2000, 10])
    return cfg


def download(cache, split):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/f"{split}_32x32.mat"
    if not path.exists():
        partial = path.with_suffix(".part")
        print(f"Downloading {path.name}", flush=True)
        with urllib.request.urlopen(BASE_URL+path.name, timeout=90) as remote, partial.open("wb") as local:
            while chunk := remote.read(1024*1024):
                local.write(chunk)
        if hashlib.md5(partial.read_bytes()).hexdigest() != FILES[split][1]:
            raise ValueError(f"Downloaded SVHN checksum failed: {partial}")
        partial.replace(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != FILES[split][1]:
        raise ValueError(f"SVHN checksum failed: {path}")
    return path


def load_data(cache, cfg):
    images, meta, files = {}, {}, {}
    for split, (count, md5) in FILES.items():
        path = download(cache, split)
        data = loadmat(path)
        pixels, labels = data["X"], data["y"].reshape(-1)
        assert pixels.shape == (32, 32, 3, count) and pixels.dtype == np.uint8
        assert labels.shape == (count,) and np.all((labels >= 1) & (labels <= 10))
        ids = np.random.default_rng(cfg["split_seed"]).permutation(count) if split == "train" else np.arange(count)
        images[split] = np.ascontiguousarray(pixels.transpose(3, 2, 0, 1)[ids].reshape(count, -1))
        meta[split+"_class"] = (labels[ids] % 10).astype(np.uint8)
        meta[split+"_ids"] = ids
        files[path.name] = dict(md5=md5, sha256=sha256(path), url=BASE_URL+path.name)
    return images, meta, files


def initialize_logged(images, weights, cfg, seed, label):
    seed_all(seed)
    model = Autoencoder(cfg["dims"]).to(images.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    start = time.perf_counter()
    for epoch in range(cfg["pretrain_epochs"]):
        for ids in batches(len(images), cfg["batch_size"], images.device):
            loss = ((model(images[ids])-images[ids]).square()*weights[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch+1) % 10 == 0:
            print(f"{label}: AE epoch {epoch+1}, last-batch MSE={loss.item():.5f}, elapsed={time.perf_counter()-start:.0f}s", flush=True)
    codes = predict(model.encoder, images).cpu().numpy()
    km = KMeans(n_clusters=cfg["clusters"], n_init=cfg["kmeans_restarts"], random_state=seed).fit(codes)
    print(f"{label}: K-means initialized", flush=True)
    return model, torch.from_numpy(km.cluster_centers_).to(images.device)


def run(output, cache, device):
    cfg = config()
    raw, meta, files = load_data(cache, cfg)
    manifest(output, cfg, device, SOURCES, dataset="svhn_rgb", arms=list(ARMS),
             saliency="frequency_rgb", floor=.25, input_scale="uint8 / 50", files=files)
    evaluation_path = output/"evaluation.npz"
    if evaluation_path.exists():
        with np.load(evaluation_path) as old:
            assert set(old.files) == set(meta)
            for key, value in meta.items():
                np.testing.assert_array_equal(old[key], value)
    else:
        save_predictions(evaluation_path, **meta)
    arrays = {key: torch.from_numpy(value).to(device, dtype=torch.float32)/50 for key, value in raw.items()}
    train = arrays["train"]
    saliency = torch.cat([visual_map(batch, "frequency", (3, 32, 32)) for batch in train.split(512)])
    map_values = saliency.cpu().numpy()
    evidence = dict(saliency_sha256=hashlib.sha256(map_values.tobytes()).hexdigest(),
                    shape=list(map_values.shape), dtype=str(map_values.dtype),
                    evaluation_sha256=sha256(evaluation_path), donor_seed=42126)
    evidence_path = output/"map_evidence.json"
    if evidence_path.exists():
        assert json.loads(evidence_path.read_text()) == evidence
    else:
        save_json(evidence_path, evidence)
    preview_ids = np.arange(16)
    preview = visual_map(arrays["test"][preview_ids], "frequency", (3, 32, 32))
    save_predictions(output/"preview.npz", ids=preview_ids, images=raw["test"][preview_ids].reshape(-1, 3, 32, 32),
                     saliency=preview.cpu().numpy(), weights=weights_from_map(preview).cpu().numpy())
    del map_values, raw
    print("Full official split loaded; RGB saliency frozen; student seed 0.", flush=True)
    donor = donor_order(len(train))
    for mode in ("uniform", "saliency", "shuffled"):
        arms = ("uniform",) if mode == "uniform" else (("saliency_pretrain", "saliency_both")
                                                        if mode == "saliency" else ("shuffled_both",))
        if all((output/f"{arm}_0.npz").exists() for arm in arms):
            continue
        weights = (torch.ones_like(train) if mode == "uniform" else
                   weights_from_map(saliency[donor] if mode == "shuffled" else saliency).repeat(1, 3))
        torch.testing.assert_close(weights.mean(1), torch.ones(len(train), device=device), atol=1e-6, rtol=0)
        initial, initial_centers = initialize_logged(train, weights, cfg, 0, mode)
        for arm in arms:
            path = output/f"{arm}_0.npz"
            if path.exists():
                continue
            model = copy.deepcopy(initial)
            centers = refine(model, initial_centers, train, weights if arm.endswith("_both") else None, cfg)
            save_predictions(path, **{key: assignments(model, centers, values).astype(np.uint8)
                                      for key, values in arrays.items()})
            print(f"{arm}: final cluster assignments saved", flush=True)
        del initial, initial_centers, model, centers, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/".cache/svhn")
    parser.add_argument("--output", type=Path, default=STUDY/"results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(4):
        if args.download_only:
            for split in FILES:
                print(download(args.cache, split), flush=True)
        else:
            run(args.output, args.cache, torch.device(args.device))
