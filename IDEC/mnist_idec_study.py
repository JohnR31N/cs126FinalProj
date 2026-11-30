"""Fill the two missing ordinary-IDEC baselines for full-MNIST seed comparison."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import normalized_digest
from dec_background_study import fingerprint
from external_analysis import check_manifest
from external_study import manifest
from idec_final.data import FILES
from idec_final.utils import ROOT, save_json, seed_all, sha256
from mnist_gaussian_diagnosis import SOURCES as PARENT_SOURCES, STUDY as DIAGNOSIS, data, snapshot
from mnist_gaussian_study import config as original_config
from saliency_reweight_study import refine
from svhn_saliency_study import initialize_logged

STUDY = ROOT/"mnist_idec"
PARENT = DIAGNOSIS/"results"
ARMS = ("uniform", "adaptive", "adaptive_product")
SEEDS = (0, 1, 2)
SOURCES = (*PARENT_SOURCES, "mnist_idec/design.md", "mnist_idec_study.py")


def config():
    cfg = original_config()
    cfg["seeds"] = list(SEEDS)
    return cfg


def inherited_path(arm, seed):
    if arm not in ARMS or seed not in SEEDS or (arm == "uniform" and seed != 0):
        raise ValueError((arm, seed))
    return PARENT/f"{arm}_to_{arm}_{seed}.npz"


def run(output, device):
    seed_all(0)
    previous = check_manifest(PARENT, "mnist", PARENT_SOURCES)
    assert previous["config"] == original_config() and previous["seeds"] == list(SEEDS)
    cfg = config()
    images, meta = data(device)
    with np.load(PARENT/"evaluation.npz") as saved:
        assert set(saved.files) == set(meta)
        for key in meta:
            np.testing.assert_array_equal(saved[key], meta[key])
    inherited = {}
    for arm in ARMS:
        for seed in (0,) if arm == "uniform" else SEEDS:
            path = inherited_path(arm, seed)
            expected = json.loads(path.with_suffix(".json").read_text())["predictions_sha256"]
            assert sha256(path) == expected
            inherited[f"{arm}_{seed}"] = dict(source=path.relative_to(ROOT).as_posix(), sha256=expected)
    manifest(output, cfg, device, SOURCES, dataset="mnist", new_seeds=[1, 2], new_arm="uniform",
             official_md5=FILES, inherited=inherited, parent_manifest_sha256_lf=normalized_digest(PARENT/"manifest.json"),
             evaluation_sha256=sha256(PARENT/"evaluation.npz"))
    evaluation_path = output/"evaluation.npz"
    if evaluation_path.exists():
        assert sha256(evaluation_path) == sha256(PARENT/"evaluation.npz")
    else:
        shutil.copyfile(PARENT/"evaluation.npz", evaluation_path)
    train = images["train"]
    weights = torch.ones_like(train)
    for seed in (1, 2):
        path = output/f"uniform_{seed}.npz"
        record_path = path.with_suffix(".json")
        if path.exists() and record_path.exists():
            assert json.loads(record_path.read_text())["predictions_sha256"] == sha256(path)
            continue
        start = time.perf_counter()
        model, initial = initialize_logged(train, weights, cfg, seed, f"MNIST ordinary IDEC seed {seed}")
        pretrain_seconds = time.perf_counter()-start
        signature = fingerprint([*model.parameters(), initial])
        torch.save(dict(model=model.state_dict(), centers=initial), output/f"initial_uniform_{seed}.pt")
        initial_path = output/f"initial_uniform_{seed}.npz"
        snapshot(initial_path, model, initial, images)
        save_json(initial_path.with_suffix(".json"), dict(seed=seed, fingerprint=signature,
                                                         predictions_sha256=sha256(initial_path)))
        start = time.perf_counter()
        centers = refine(model, initial, train, None, cfg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        refinement_seconds = time.perf_counter()-start
        torch.save(dict(model=model.state_dict(), centers=centers), output/f"uniform_{seed}.pt")
        snapshot(path, model, centers, images)
        save_json(record_path, dict(arm="uniform", seed=seed, pretrain_seconds=pretrain_seconds,
                                   refinement_seconds=refinement_seconds, initial_fingerprint=signature,
                                   predictions_sha256=sha256(path), evaluation_sha256=sha256(evaluation_path)))
        print(f"MNIST ordinary IDEC seed {seed}: saved ({pretrain_seconds:.1f}s pretrain, {refinement_seconds:.1f}s refine)", flush=True)
        del model, initial, centers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY/"results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        run(args.output, torch.device(args.device))
