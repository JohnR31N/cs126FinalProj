"""Complete the frozen SVHN Gaussian comparison at seeds 0, 1 and 2."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import normalized_digest, save_predictions
from dec_background_study import fingerprint
from external_analysis import check_manifest
from external_study import manifest
from idec_final.model import Autoencoder, student_q
from idec_final.utils import ROOT, predict, save_json, seed_all, sha256
from saliency_reweight_study import refine
from saliency_screen_study import visual_map, weights_from_map
from svhn_gaussian_study import SOURCES as GAUSSIAN_SOURCES, gaussian_signals
from svhn_saliency_study import SOURCES as PARENT_SOURCES, config as original_config, initialize_logged, load_data

STUDY = ROOT/"svhn_three_seed"
PARENT = ROOT/"svhn_saliency/results"
GAUSSIAN = ROOT/"svhn_gaussian/results"
ARMS = ("uniform", "adaptive", "adaptive_product")
SEEDS = (0, 1, 2)
NEW_SEEDS = (1, 2)
SOURCES = tuple(dict.fromkeys((*GAUSSIAN_SOURCES, "svhn_three_seed/design.md", "svhn_three_seed_study.py")))


def config():
    cfg = original_config()
    cfg["seeds"] = list(SEEDS)
    return cfg


def archived_path(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return (PARENT if arm == "uniform" else GAUSSIAN)/f"{arm}_0.npz"


def rgb_weights(signals, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    spatial = torch.ones_like(signals["adaptive"]) if arm == "uniform" else weights_from_map(signals[arm])
    return spatial.repeat(1, 3)


def save_state_predictions(path, model, centers, arrays, include_train_embedding):
    values = dict(centers=centers.detach().cpu().numpy())
    for split, images in arrays.items():
        z = predict(model.encoder, images)
        values[split] = student_q(z, centers).argmax(1).cpu().numpy().astype(np.uint8)
        if split == "test" or include_train_embedding:
            values[split+"_embedding"] = z.cpu().numpy()
    save_predictions(path, **values)


def run(output, cache, device):
    seed_all(0)
    cfg = config()
    previous = check_manifest(PARENT, "svhn_rgb", PARENT_SOURCES)
    extension = check_manifest(GAUSSIAN, "svhn_rgb", GAUSSIAN_SOURCES)
    assert previous["config"] == extension["config"] == original_config()
    assert extension["parent_manifest_sha256_lf"] == normalized_digest(PARENT/"manifest.json")
    assert extension["evaluation_sha256"] == sha256(PARENT/"evaluation.npz")
    for arm, expected in extension["baseline_sha256"].items():
        assert sha256(PARENT/f"{arm}_0.npz") == expected
    raw, meta, files = load_data(cache, cfg)
    assert previous["files"] == files
    with np.load(PARENT/"evaluation.npz") as saved:
        assert set(saved.files) == set(meta)
        for key, value in meta.items():
            np.testing.assert_array_equal(saved[key], value)
    archived = {arm: dict(source=str(archived_path(arm).relative_to(ROOT)).replace("\\", "/"),
                         sha256=sha256(archived_path(arm))) for arm in ARMS}
    manifest(output, cfg, device, SOURCES, dataset="svhn_rgb", arms=list(ARMS), new_seeds=list(NEW_SEEDS),
             reused_seeds=[0], archived=archived, sigma=8., floor=.25, weighting_stage="pretrain_and_clustering",
             parent_manifest_sha256_lf=normalized_digest(PARENT/"manifest.json"),
             gaussian_manifest_sha256_lf=normalized_digest(GAUSSIAN/"manifest.json"),
             evaluation_sha256=sha256(PARENT/"evaluation.npz"), files=files)
    for source, destination in [(PARENT/"evaluation.npz", output/"evaluation.npz"),
                                *((archived_path(a), output/f"{a}_0.npz") for a in ARMS)]:
        if destination.exists():
            assert sha256(destination) == sha256(source)
        else:
            shutil.copyfile(source, destination)
    for arm in ARMS:
        record = dict(arm=arm, seed=0, reused=True, source=archived[arm]["source"],
                      predictions_sha256=archived[arm]["sha256"], evaluation_sha256=sha256(output/"evaluation.npz"))
        path = output/f"{arm}_0.json"
        if path.exists():
            assert json.loads(path.read_text()) == record
        else:
            save_json(path, record)
    arrays = {key: torch.from_numpy(value).to(device, dtype=torch.float32)/50 for key, value in raw.items()}
    del raw
    train = arrays["train"]
    start = time.perf_counter()
    saliency = torch.cat([visual_map(batch, "frequency", (3, 32, 32)) for batch in train.split(512)])
    if device.type == "cuda":
        torch.cuda.synchronize()
    saliency_seconds = time.perf_counter()-start
    digest = hashlib.sha256(saliency.cpu().numpy().tobytes()).hexdigest()
    assert digest == json.loads((PARENT/"map_evidence.json").read_text())["saliency_sha256"]
    signals, _ = gaussian_signals(saliency)
    del saliency
    evidence = dict(saliency_sha256=digest, saliency_seconds=saliency_seconds, weights={})
    for arm in ARMS:
        weights = rgb_weights(signals, arm)
        torch.testing.assert_close(weights.mean(1), torch.ones(len(train), device=device), atol=1e-6, rtol=0)
        evidence["weights"][arm] = dict(sha256=hashlib.sha256(weights.cpu().numpy().tobytes()).hexdigest(),
                                        minimum=float(weights.min()), maximum=float(weights.max()), mean=float(weights.mean()))
    evidence_path = output/"map_evidence.json"
    if evidence_path.exists():
        old = json.loads(evidence_path.read_text())
        assert old["saliency_sha256"] == digest and old["weights"] == evidence["weights"]
    else:
        save_json(evidence_path, evidence)
    print("Archived seed 0 and identical saliency verified; fitting seeds 1 and 2.", flush=True)
    for seed in NEW_SEEDS:
        for arm in ARMS:
            path, record_path = output/f"{arm}_{seed}.npz", output/f"{arm}_{seed}.json"
            if path.exists() and record_path.exists():
                assert json.loads(record_path.read_text())["predictions_sha256"] == sha256(path)
                continue
            weights = rgb_weights(signals, arm)
            init_path, init_record_path = output/f"initial_{arm}_{seed}.pt", output/f"initial_{arm}_{seed}.json"
            if init_path.exists() and init_record_path.exists():
                saved = torch.load(init_path, map_location=device, weights_only=True)
                model = Autoencoder(cfg["dims"]).to(device)
                model.load_state_dict(saved["model"])
                initial = saved["centers"]
                init_record = json.loads(init_record_path.read_text())
                assert init_record["fingerprint"] == fingerprint([*model.parameters(), initial])
                assert init_record["predictions_sha256"] == sha256(output/f"initial_{arm}_{seed}.npz")
            else:
                start = time.perf_counter()
                model, initial = initialize_logged(train, weights, cfg, seed, f"{arm} seed {seed}")
                init_record = dict(arm=arm, seed=seed, pretrain_seconds=time.perf_counter()-start,
                                   fingerprint=fingerprint([*model.parameters(), initial]))
                torch.save(dict(model=model.state_dict(), centers=initial), init_path)
                save_state_predictions(output/f"initial_{arm}_{seed}.npz", model, initial, arrays, False)
                init_record["predictions_sha256"] = sha256(output/f"initial_{arm}_{seed}.npz")
                save_json(init_record_path, init_record)
            start = time.perf_counter()
            centers = refine(model, initial, train, None if arm == "uniform" else weights, cfg)
            if device.type == "cuda":
                torch.cuda.synchronize()
            refinement_seconds = time.perf_counter()-start
            torch.save(dict(model=model.state_dict(), centers=centers), output/f"{arm}_{seed}.pt")
            save_state_predictions(path, model, centers, arrays, True)
            save_json(record_path, dict(arm=arm, seed=seed, reused=False,
                                       pretrain_seconds=init_record["pretrain_seconds"], refinement_seconds=refinement_seconds,
                                       initial_fingerprint=init_record["fingerprint"], predictions_sha256=sha256(path),
                                       evaluation_sha256=sha256(output/"evaluation.npz")))
            print(f"{arm} seed {seed}: saved; pretraining {init_record['pretrain_seconds']:.1f}s, refinement {refinement_seconds:.1f}s", flush=True)
            del model, initial, centers, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/".cache/svhn")
    parser.add_argument("--output", type=Path, default=STUDY/"results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        run(args.output, args.cache, torch.device(args.device))
