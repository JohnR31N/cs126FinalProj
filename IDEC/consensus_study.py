"""Run matched MNIST/SVHN seed-0 forks with frozen consensus reconstruction maps."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import normalized_digest, save_predictions
from consensus_saliency import SETTINGS, consensus_signal, maps_for_batch, reconstruction_weights
from dec_background_study import fingerprint, fit_clusters
from external_study import manifest
from geometry_study import SCALE
from idec_final.data import FILES as MNIST_FILES, load_mnist
from idec_final.model import student_q
from idec_final.utils import ROOT, predict, save_json, seed_all, sha256
from saliency_reweight_study import refine
from svhn_saliency_study import initialize_logged, load_data
from varied_backgrounds import dataset as marked_data


STUDY = ROOT/"consensus"
DOMAINS = ("mnist", "svhn", "mnist_marked")
ARMS = ("dec", "idec", "single", "mean", "consensus", "shuffled")
SOURCES = ("consensus/design.md", "consensus_study.py", "consensus_saliency.py", "protocol.json",
           "idec_final/model.py", "idec_final/data.py", "idec_final/utils.py", "idec_final/experiment.py",
           "saliency_screen_study.py", "saliency_reweight_study.py", "svhn_saliency_study.py",
           "dec_background_study.py", "geometry_study.py", "varied_backgrounds.py", "varied_study.py",
           "clean_neighborhood_study.py", "external_study.py")


def array_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def config(domain):
    cfg = json.loads((ROOT/"protocol.json").read_text())
    cfg.update(seeds=[0], train_size={"mnist": 60000, "svhn": 73257, "mnist_marked": 12000}[domain])
    if domain == "svhn":
        cfg["dims"][0] = 3072
    return cfg


def prepare(domain, cache):
    cfg = config(domain)
    audit = {}
    if domain == "svhn":
        raw, meta, provenance = load_data(cache, cfg)
        return cfg, raw, meta, provenance, (3, 32, 32), "test", audit
    _, varied, metadata = marked_data()
    pixels = dict(clean=varied["test"]["clean"], marked=varied["test"]["varied"][0],
                  redraw=varied["test"]["varied"][1])
    meta = dict(test_class=metadata["test_digit"].astype(np.uint8),
                test_ids=np.arange(len(pixels["clean"])), test_types=metadata["test_types"][:2],
                test_boxes=metadata["test_boxes"], attributes=metadata["attributes"])
    if domain == "mnist":
        train, labels, _, _ = load_mnist()
        ids = np.random.default_rng(cfg["split_seed"]).permutation(len(train))
        pixels["train"] = train[ids]
        meta.update(train_class=labels[ids].astype(np.uint8), train_ids=ids)
    else:
        pixels["train"] = varied["train"]["varied"][0]
        audit["clean_train"] = varied["train"]["clean"]
        meta.update(train_class=metadata["train_digit"].astype(np.uint8), train_ids=metadata["train_ids"],
                    train_types=metadata["train_types"][0], train_boxes=metadata["train_boxes"])
    return cfg, pixels, meta, dict(mnist_md5=MNIST_FILES), (1, 28, 28), (
        "clean" if domain == "mnist" else "marked"), audit


def build_maps(images, shape, cache, input_digest, device):
    source = {name: normalized_digest(ROOT/name) for name in SOURCES}
    key = hashlib.sha256(json.dumps(dict(source=source, settings=SETTINGS,
                                        input_sha256=input_digest, device=str(device),
                                        torch=str(torch.__version__)), sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/f"{key}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        return saved["maps"], saved["seconds"], key
    generator = torch.Generator().manual_seed(SETTINGS["map_seed"])
    accumulated = {}
    begin = time.perf_counter()
    for batch in images.split(SETTINGS["batch_size"]):
        maps = maps_for_batch((batch/SCALE).reshape(-1, *shape), generator)
        for name, values in maps.items():
            accumulated.setdefault(name, []).append(values.cpu())
    result = {name: torch.cat(values) for name, values in accumulated.items()}
    seconds = time.perf_counter()-begin
    torch.save(dict(maps=result, seconds=seconds), path)
    return result, seconds, key


def arm_weights(arm, maps):
    if arm == "single":
        return reconstruction_weights(maps["single"], maps["single_supported"], SETTINGS["rho"])
    signal = maps["mean"] if arm == "mean" else consensus_signal(maps["mean"], maps["variance"])
    weights = reconstruction_weights(signal, maps["supported"], SETTINGS["rho"])
    if arm == "shuffled":
        weights = torch.from_numpy(np.random.default_rng(SETTINGS["shuffle_seed"]).permuted(
            weights.numpy(), axis=1))
    return weights


def map_evidence(maps, seconds, key, audit, train):
    result = dict(cache_key=key, compute_seconds=seconds,
                  array_sha256={k: array_digest(v.numpy()) for k, v in maps.items()},
                  shape=list(maps["single"].shape), supported_fraction=float(maps["supported"].float().mean()),
                  variance_quantiles=np.quantile(maps["variance"].numpy(), [0, .25, .5, .75, .99, 1]).tolist())
    result["weights"] = {}
    previous = None
    for arm in ARMS[2:]:
        weights = arm_weights(arm, maps)
        torch.testing.assert_close(weights.mean(1), torch.ones(len(train)), atol=1e-6, rtol=0)
        record = dict(mean=float(weights.mean()), minimum=float(weights.min()), maximum=float(weights.max()),
                      rms_distance_from_uniform=float((weights-1).square().mean().sqrt()),
                      sha256=array_digest(weights.numpy()))
        if arm == "mean":
            previous = weights
        if arm == "consensus":
            record["mean_absolute_difference_from_mean_arm"] = float((weights-previous).abs().mean())
        if audit:
            clean = audit["clean_train"]
            record["mean_ink_weight"] = float(weights.numpy()[clean > 0].mean())
            record["mean_symbol_weight"] = float(weights.numpy()[train != clean].mean())
        result["weights"][arm] = record
    return result


def capture(model, centers, arrays):
    saved = {"centers": centers.detach().cpu().numpy()}
    for split, values in arrays.items():
        codes = predict(model.encoder, values)
        saved[split+"_embedding"] = codes.cpu().numpy()
        saved[split] = student_q(codes, centers).argmax(1).cpu().numpy().astype(np.uint8)
    return saved


def run(domain, output, raw_cache, map_cache, device):
    seed_all(0)
    cfg, pixels, meta, provenance, shape, primary, audit = prepare(domain, raw_cache)
    digests = {name: array_digest(value) for name, value in pixels.items()}
    manifest(output, cfg, device, SOURCES, dataset=domain, primary_split=primary,
             arms=list(ARMS), map_settings=SETTINGS, data=provenance, image_sha256=digests,
             weighting_stage="clustering_only", shape=list(shape))
    evaluation = output/"evaluation.npz"
    if evaluation.exists():
        with np.load(evaluation) as saved:
            assert set(saved.files) == set(meta)
            for key, value in meta.items():
                np.testing.assert_array_equal(saved[key], value)
    else:
        save_predictions(evaluation, **meta)
    arrays = {name: (torch.from_numpy(values).to(device, dtype=torch.float32)/50 if domain == "svhn"
                     else torch.from_numpy(values).to(device)*SCALE) for name, values in pixels.items()}
    train = arrays["train"]
    maps, seconds, key = build_maps(train, shape, map_cache/domain, digests["train"], device)
    evidence = map_evidence(maps, seconds, key, audit, pixels["train"])
    save_json(output/"maps.json", evidence)
    print(f"{domain}: frozen maps computed in {seconds:.1f}s; support={evidence['supported_fraction']:.4f}", flush=True)
    sample = arrays[primary][:8]/SCALE
    preview = maps_for_batch(sample.reshape(-1, *shape), torch.Generator().manual_seed(SETTINGS["map_seed"]+1), True)
    preview["images"] = sample.reshape(-1, *shape)
    preview["consensus"] = consensus_signal(preview["mean"], preview["variance"])
    preview["weights"] = reconstruction_weights(preview["consensus"], preview["supported"], SETTINGS["rho"])
    save_predictions(output/"preview.npz", ids=meta["test_ids"][:8],
                     **{k: v.cpu().numpy() for k, v in preview.items()})
    del pixels, preview, audit, sample
    record_path = output/"initialization.json"
    checkpoint = output/"initialization.pt"
    begin = time.perf_counter()
    if checkpoint.exists() and record_path.exists():
        from idec_final.model import Autoencoder
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        initial = Autoencoder(cfg["dims"]).to(device)
        initial.load_state_dict(state["model"])
        initial_centers = state["centers"]
        initialization = json.loads(record_path.read_text())
    else:
        initial, initial_centers = initialize_logged(train, torch.ones_like(train), cfg, 0, domain)
        initialization = dict(seconds=time.perf_counter()-begin,
                              fingerprint=fingerprint([*initial.parameters(), initial_centers]))
        torch.save(dict(model=initial.state_dict(), centers=initial_centers), checkpoint)
        save_json(record_path, initialization)
    signature = fingerprint([*initial.parameters(), initial_centers])
    assert signature == initialization["fingerprint"]
    for arm in ARMS:
        destination, record_file = output/f"{arm}_0.npz", output/f"{arm}_0.json"
        if destination.exists() and record_file.exists():
            record = json.loads(record_file.read_text())
            assert record["predictions_sha256"] == sha256(destination) and record["start_sha256"] == signature
            continue
        model = copy.deepcopy(initial)
        assert fingerprint([*model.parameters(), initial_centers]) == signature
        weights = None if arm in {"dec", "idec"} else arm_weights(arm, maps).to(device).repeat(1, shape[0])
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        if arm == "dec":
            centers, _ = fit_clusters(model, initial_centers, train, "kl", cfg)
        else:
            centers = refine(model, initial_centers, train, weights, cfg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fit_seconds = time.perf_counter()-start
        saved = capture(model, centers, arrays)
        save_predictions(destination, **saved)
        save_json(record_file, dict(arm=arm, seed=0, fit_seconds=fit_seconds, start_sha256=signature,
                                   predictions_sha256=sha256(destination), evaluation_sha256=sha256(evaluation)))
        print(f"{domain}: {arm} saved; refinement {fit_seconds:.1f}s", flush=True)
        del model, centers, weights, saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", choices=DOMAINS, nargs="+", default=list(DOMAINS))
    parser.add_argument("--output", type=Path, default=STUDY/"results")
    parser.add_argument("--svhn-cache", type=Path, default=ROOT/".cache/svhn")
    parser.add_argument("--map-cache", type=Path, default=ROOT/".cache/consensus")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with threadpool_limits(4):
        for domain in args.datasets:
            run(domain, args.output/domain, args.svhn_cache, args.map_cache, torch.device(args.device))
