"""Learn IDEC reconstruction targets from agreement between two unlabeled teacher encoders."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from adaptive_saliency_study import combined_weights
from clean_neighborhood_study import save_predictions
from cluster_feature_selection import nearest, reconstruction_target
from external_analysis import check_manifest
from external_study import manifest
from gaussian_refinement_study import fit, spatial_weights
from gaussian_saliency_study import donor_order
from gaussian_transfer_study import SOURCES as TRANSFER_SOURCES, prepare, protocol
from geometry_study import SCALE
from idec_final.experiment import assignments
from idec_final.utils import ROOT, predict, save_json, sha256
from varied_study import pretrain, finetune


STUDY = ROOT / "neighborhood_structure"
DATASETS = ("usps", "fashion")
ARMS = ("pixels", "graph", "single", "permuted", "saliency", "shuffled")
TRANSFER_ARMS = ("pixels", "graph", "saliency")
SOURCES = (*TRANSFER_SOURCES, "cluster_feature_selection.py", "neighborhood_structure/design.md",
           "neighborhood_structure_study.py")
TEACHER_SEEDS = (126, 127)


def affinity(ids, squared):
    radii = np.maximum(squared[:, -1].astype(np.float64), 1e-8)
    distances = squared / np.sqrt(radii[:, None] * radii[ids])
    n, k = ids.shape
    assert not np.any(ids == np.arange(n)[:, None])
    return sparse.csr_matrix((np.exp(-distances).ravel(), (np.repeat(np.arange(n), k), ids.ravel())),
                             shape=(n, n))


def spectral_target(directed, width):
    graph = directed.maximum(directed.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    if np.any(degree <= 0):
        raise ValueError("Every fitting example needs a positive-degree neighbor.")
    inv_root = sparse.diags(1 / np.sqrt(degree))
    normalized = (inv_root @ graph @ inv_root).tocsr()
    # The global degree vector is the trivial eigenmode. Remove only that mode.
    unit = np.sqrt(degree / degree.sum())
    operator = LinearOperator(graph.shape, matvec=lambda v: normalized @ v - unit * np.dot(unit, v),
                              dtype=np.float64)
    starts = np.random.default_rng(126).normal(size=len(unit))
    eig, vectors = eigsh(operator, k=width, which="LA", tol=1e-9, v0=starts)
    order = np.argsort(-eig)
    eig, vectors = eig[order], vectors[:, order]
    np.testing.assert_allclose(vectors.T @ unit, 0, atol=2e-6)
    np.testing.assert_allclose(normalized @ vectors, vectors * eig, atol=2e-6)
    codes = vectors * eig
    codes /= np.maximum(np.linalg.norm(codes, axis=1, keepdims=True), 1e-12)
    info = dict(components=int(connected_components(graph, directed=False)[0]), eigenvalues=eig.tolist())
    return codes.astype(np.float32), info


def membership(ids, candidates):
    return (ids[:, :, None] == candidates[:, None, :]).any(axis=2)


@torch.no_grad()
def occlusion_grid(images, fill, encoders, banks, device, original_ids=None):
    # A training query always excludes its own ID, including after occlusion.
    in_bank = original_ids is not None
    if original_ids is None:
        original_ids = [nearest(bank, predict(enc, images).cpu().numpy(), device)[0]
                        for enc, bank in zip(encoders, banks, strict=True)]
    anchor, other = original_ids
    shared = membership(anchor, other)
    total = shared.sum(axis=1)
    side = int(np.sqrt(images.shape[1]))
    patch = 4
    if side * side != images.shape[1] or side % patch:
        raise ValueError("Image saliency requires square images divisible into 4-by-4 patches.")
    patches = side // patch
    scores = np.zeros((len(images), patches, patches), np.float32)
    for row in range(patches):
        for col in range(patches):
            ys, xs = slice(row * patch, (row + 1) * patch), slice(col * patch, (col + 1) * patch)
            changed = images.reshape(-1, side, side).clone()
            changed[:, ys, xs] = fill.reshape(side, side)[ys, xs]
            retained = shared.copy()
            for enc, bank in zip(encoders, banks, strict=True):
                query = predict(enc, changed.flatten(1)).cpu().numpy()
                masked_ids, _ = nearest(bank, query, device, same=in_bank)
                retained &= membership(anchor, masked_ids)
            scores[:, row, col] = (total - retained.sum(axis=1)) / np.maximum(total, 1)
    return scores


def pixel_saliency(grid, side, device):
    patches = torch.as_tensor(grid, device=device)
    values = F.interpolate(patches[:, None], size=(side, side), mode="bilinear",
                           align_corners=False).flatten(1)
    return (255 * values / (values + values.mean(1, keepdim=True)).clamp_min(1e-12)).round().to(torch.uint8)


def tensors(name, cache, device):
    images, marked, meta = prepare(name, cache, protocol(name))
    evaluation = ROOT / "gaussian_transfer/results" / name / "evaluation.npz"
    with np.load(evaluation) as archived:
        assert set(archived.files) == set(meta)
        for key, value in meta.items():
            np.testing.assert_array_equal(archived[key], value)
    arrays = (images["train"], images["test"], marked)
    return tuple(torch.from_numpy(x).to(device) * SCALE for x in arrays)


def prepare_targets(name, folder, train, marked, device):
    cfg = protocol(name)
    evaluation = ROOT / "gaussian_transfer/results" / name / "evaluation.npz"
    manifest(folder, cfg, device, SOURCES, dataset=name, teacher_seeds=list(TEACHER_SEEDS),
             evaluation_sha256=sha256(evaluation))
    if all((folder / f).exists() for f in ("fit_targets.npz", "audit_maps.npz", "graph_summary.json")):
        return
    encoders, banks, ids, graphs = [], [], [], []
    for seed in TEACHER_SEEDS:
        teacher, _ = pretrain(train, train, "none", cfg, seed)
        encoder = teacher.encoder.eval()
        bank = predict(encoder, train).cpu().numpy()
        ordered, squared = nearest(bank, bank, device, same=True)
        encoders.append(encoder)
        banks.append(bank)
        ids.append(ordered)
        graphs.append(affinity(ordered, squared))
    first, second = graphs
    agreement = first.multiply(second).sqrt() + 0.05 * (first + second)
    width = min(cfg["dims"][-1], train.shape[1], len(train)-1)
    consensus, consensus_info = spectral_target(agreement, width)
    single, single_info = spectral_target(first, width)
    fill = train.mean(0)
    scores = occlusion_grid(train, fill, encoders, banks, device, ids)
    save_predictions(folder / "fit_targets.npz", graph=consensus, single=single, grid=scores,
                     donor=donor_order(len(train)), neighbors_a=ids[0].astype(np.int32),
                     neighbors_b=ids[1].astype(np.int32))
    # Read-only held-out audit. These maps are never loaded by fit_students.
    test_scores = occlusion_grid(marked, fill, encoders, banks, device)
    save_predictions(folder / "audit_maps.npz", grid=test_scores)
    shared = membership(*ids).sum(1)
    save_json(folder / "graph_summary.json",
              dict(n_fit=len(train), neighbors=int(ids[0].shape[1]), mean_shared=float(shared.mean()),
                   no_shared=int((shared == 0).sum()), graph=consensus_info, single=single_info))
    print(f"{name} targets and audit maps saved", flush=True)


def fit_students(name, folder, arrays, arms, seeds, device):
    cfg = protocol(name)
    evidence = check_manifest(folder, name, SOURCES)
    assert evidence["config"] == cfg and evidence["teacher_seeds"] == list(TEACHER_SEEDS)
    train, clean, marked = arrays
    with np.load(folder / "fit_targets.npz") as raw:
        graph, single, donor = raw["graph"], raw["single"], raw["donor"]
        saliency = pixel_saliency(raw["grid"], int(np.sqrt(train.shape[1])), device)
    assert graph.shape == single.shape == (len(train), cfg["dims"][-1])
    assert np.all(donor != np.arange(len(train))) and np.array_equal(np.sort(donor), np.arange(len(train)))
    embedding, _ = np.linalg.qr(np.random.default_rng(9126).normal(size=(train.shape[1], graph.shape[1])))
    pixel_rms = float(np.sqrt(np.mean(np.square(train.cpu().numpy()), dtype=np.float64)))
    gaussian = spatial_weights(train, "centroid") if set(arms) & {"saliency", "shuffled"} else None
    for arm in arms:
        if arm in ("saliency", "shuffled"):
            weights = combined_weights(gaussian, saliency if arm == "saliency" else saliency[donor])
        elif arm == "pixels":
            target = train
        else:
            codes = single if arm == "single" else graph
            target = reconstruction_target(codes, embedding.astype(np.float32), pixel_rms)
            if arm == "permuted":
                target = target[donor]
            np.testing.assert_allclose(np.mean(np.square(target), dtype=np.float64), pixel_rms**2, rtol=4e-6)
            target = torch.from_numpy(target).to(device)
        for seed in seeds:
            dest = folder / f"{arm}_{seed}.npz"
            if dest.exists():
                continue
            if arm in ("saliency", "shuffled"):
                model, centers = fit(train, weights, cfg, seed)
            else:
                model, centers = pretrain(train, target, "none", cfg, seed)
                centers, _ = finetune(model, centers, train, target, cfg)
            saved = {k: assignments(model, centers, v).astype(np.uint8)
                     for k, v in (("train", train), ("clean", clean), ("altered", marked))}
            save_predictions(dest, **saved)
            print(f"{name} {arm} seed {seed} saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="usps")
    parser.add_argument("--phase", choices=("all", "prepare", "fit"), default="all")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/external")
    parser.add_argument("--output", type=Path, default=ROOT / "scratch/neighborhood_structure")
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(5))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    folder = args.output / args.dataset
    with threadpool_limits(4):
        arrays = tensors(args.dataset, args.cache, device)
        if args.phase in ("all", "prepare"):
            prepare_targets(args.dataset, folder, arrays[0], arrays[2], device)
        if args.phase in ("all", "fit"):
            arms = args.arms or (ARMS if args.dataset == "usps" else TRANSFER_ARMS)
            seeds = args.seeds or (range(5) if args.dataset == "usps" else (0,))
            fit_students(args.dataset, folder, arrays, arms, seeds, device)
