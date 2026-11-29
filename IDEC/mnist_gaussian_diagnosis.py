"""Matched-stage interventions and initialization-sensitivity diagnosis."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from analyze import csv_write
from clean_neighborhood_study import normalized_digest, save_predictions
from dec_background_study import fingerprint
from external_analysis import check_manifest
from external_study import manifest
from geometry_study import SCALE
from idec_final.data import load_mnist
from idec_final.model import Autoencoder, student_q, target_distribution
from idec_final.utils import ROOT, predict, save_json, seed_all, sha256
from mnist_gaussian_study import SOURCES as PARENT_SOURCES, STUDY as PARENT, config, digest, gaussian_signals
from saliency_reweight_study import refine
from saliency_screen_study import visual_map, weights_from_map
from svhn_saliency_study import initialize_logged

STUDY = PARENT/"diagnosis"
ARMS = ("uniform", "adaptive", "adaptive_product")
SOURCES = (*PARENT_SOURCES, "mnist_gaussian/diagnosis/design.md", "mnist_gaussian_diagnosis.py", "dec_background_study.py")


def data(device):
    raw, labels, test, test_y = load_mnist()
    ids = np.random.default_rng(config()["split_seed"]).permutation(len(raw))
    images = {"train": torch.from_numpy(raw[ids]).to(device)*SCALE,
              "test": torch.from_numpy(test).to(device)*SCALE}
    meta = dict(train_class=labels[ids], test_class=test_y, train_ids=ids, test_ids=np.arange(len(test)))
    return images, meta


def maps(train):
    saliency = torch.cat([visual_map(b, "frequency", (1, 28, 28)) for b in train.split(512)])
    previous = json.loads((PARENT/"results/map_evidence.json").read_text())
    assert digest(saliency.cpu().numpy()) == previous["saliency_sha256"]
    signals, _ = gaussian_signals(saliency, 28)
    weights = dict(uniform=torch.ones_like(train), **{k: weights_from_map(signals[k]) for k in ARMS[1:]})
    for arm in ARMS[1:]:
        assert digest(weights[arm].cpu().numpy()) == previous["weights"][arm]["sha256"]
    return weights


def snapshot(path, model, centers, images):
    result = dict(centers=centers.detach().cpu().numpy())
    for split, x in images.items():
        z = predict(model.encoder, x)
        result[split] = student_q(z, centers).argmax(1).cpu().numpy().astype(np.uint8)
        if split == "test":
            result["test_embedding"] = z.cpu().numpy()
    save_predictions(path, **result)


def gradient_rows(model, centers, train, weights, cfg, pretrain_arm):
    with torch.no_grad():
        target = target_distribution(student_q(predict(model.encoder, train), centers))
    parameters = tuple(model.encoder.parameters())
    rows = []
    for b in range(8):
        start, stop = b*cfg["batch_size"], (b+1)*cfg["batch_size"]
        x = train[start:stop]
        z = model.encoder(x)
        q = student_q(z, centers)
        kl = cfg["gamma"]*torch.nn.functional.kl_div(q.clamp_min(1e-12).log(), target[start:stop], reduction="batchmean")
        kg = torch.cat([v.flatten() for v in torch.autograd.grad(kl, parameters, retain_graph=True)])
        error = (model.decoder(z)-x).square()
        vectors = {}
        for arm in ARMS:
            loss = (error*weights[arm][start:stop]).mean()
            rg = torch.cat([v.flatten() for v in torch.autograd.grad(loss, parameters, retain_graph=True)])
            vectors[arm] = rg.detach()
            rows.append(dict(pretrain=pretrain_arm, batch=b, reconstruction=arm, rec_loss=float(loss.detach()),
                             scaled_kl_loss=float(kl.detach()), rec_gradient_norm=float(rg.norm()),
                             scaled_kl_gradient_norm=float(kg.norm()),
                             rec_to_scaled_kl_norm=float(rg.norm()/kg.norm().clamp_min(1e-12)),
                             rec_kl_cosine=float(torch.nn.functional.cosine_similarity(rg, kg, dim=0))))
        for row in rows[-3:]:
            row["rec_cosine_to_gaussian"] = float(torch.nn.functional.cosine_similarity(vectors[row["reconstruction"]], vectors["adaptive"], dim=0))
    return rows


def run(output, device):
    seed_all(0)
    cfg = config()
    check_manifest(PARENT/"results", "mnist", PARENT_SOURCES)
    images, meta = data(device)
    weights = maps(images["train"])
    manifest(output, cfg, device, SOURCES, dataset="mnist", seeds=[0, 1, 2],
             parent_manifest_sha256_lf=normalized_digest(PARENT/"results/manifest.json"),
             stage_grid_seed=0, stage_arms=list(ARMS), extra_seed_arms=list(ARMS[1:]))
    eval_path = output/"evaluation.npz"
    if eval_path.exists():
        with np.load(eval_path) as old:
            for key in meta:
                np.testing.assert_array_equal(old[key], meta[key])
    else:
        save_predictions(eval_path, **meta)
    for seed in (0, 1, 2):
        for pre in ARMS if seed == 0 else ARMS[1:]:
            init_path = output/f"initial_{pre}_{seed}.pt"
            initial_record = output/f"initial_{pre}_{seed}.json"
            if init_path.exists() and initial_record.exists():
                saved = torch.load(init_path, map_location=device, weights_only=True)
                model = Autoencoder(cfg["dims"]).to(device)
                model.load_state_dict(saved["model"])
                centers = saved["centers"]
                init = json.loads(initial_record.read_text())
                assert fingerprint([*model.parameters(), centers]) == init["fingerprint"]
            else:
                start = time.perf_counter()
                model, centers = initialize_logged(images["train"], weights[pre], cfg, seed, f"diagnosis {pre} s{seed}")
                init = dict(pretrain=pre, seed=seed, seconds=time.perf_counter()-start,
                            fingerprint=fingerprint([*model.parameters(), centers]))
                torch.save(dict(model=model.state_dict(), centers=centers), init_path)
                snapshot(output/f"initial_{pre}_{seed}.npz", model, centers, images)
                init["predictions_sha256"] = sha256(output/f"initial_{pre}_{seed}.npz")
                save_json(initial_record, init)
            if seed == 0:
                grad_path = output/f"gradients_{pre}.csv"
                if not grad_path.exists():
                    csv_write(grad_path, gradient_rows(model, centers, images["train"], weights, cfg, pre))
            for fine in ARMS if seed == 0 else (pre,):
                name = f"{pre}_to_{fine}_{seed}"
                path, record_path = output/f"{name}.npz", output/f"{name}.json"
                if path.exists() and record_path.exists():
                    assert json.loads(record_path.read_text())["predictions_sha256"] == sha256(path)
                    continue
                student = copy.deepcopy(model)
                start_fingerprint = fingerprint([*student.parameters(), centers])
                assert start_fingerprint == init["fingerprint"]
                start = time.perf_counter()
                final_centers = refine(student, centers, images["train"], None if fine == "uniform" else weights[fine], cfg)
                torch.cuda.synchronize() if device.type == "cuda" else None
                seconds = time.perf_counter()-start
                snapshot(path, student, final_centers, images)
                save_json(record_path, dict(pretrain=pre, refinement=fine, seed=seed, seconds=seconds,
                                           initial_fingerprint=start_fingerprint, predictions_sha256=sha256(path)))
                print(f"{name}: saved exact-start fork ({seconds:.1f}s)", flush=True)
                del student, final_centers
            del model, centers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY/"results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        run(args.output, torch.device(args.device))
