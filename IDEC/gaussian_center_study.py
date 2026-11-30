"""Matched center ablation and fresh training entry point for MNIST/SVHN."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import save_predictions
from external_study import manifest
from idec_final.utils import ROOT, save_json, seed_all, sha256
from mnist_gaussian_diagnosis import SOURCES as MNIST_SOURCES, data as mnist_data, snapshot
from mnist_gaussian_study import config as mnist_config, gaussian_signals
from saliency_reweight_study import refine
from saliency_screen_study import visual_map, weights_from_map
from svhn_saliency_study import SOURCES as SVHN_SOURCES, config as svhn_config, initialize_logged, load_data

STUDY = ROOT/'gaussian_center'
ARMS = ('uniform', 'fixed', 'adaptive', 'adaptive_product')
SOURCES = tuple(dict.fromkeys((*MNIST_SOURCES, *SVHN_SOURCES,
                              'gaussian_center/design.md', 'gaussian_center_study.py')))


def fixed_signal(side, device):
    axis = torch.arange(side, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    squared = (xx-(side-1)/2).square()+(yy-(side-1)/2).square()
    return (-squared/(2*(side/4)**2)).exp().reshape(1, -1)


def reconstruction_weights(images, arm, shape):
    channels, height, width = shape
    if height != width or images.shape[1] != channels*height*width:
        raise ValueError('Expected flattened square NCHW images.')
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == 'uniform':
        return torch.ones_like(images)
    if arm == 'fixed':
        return weights_from_map(fixed_signal(width, images.device)).repeat(1, channels).expand(len(images), -1)
    saliency = torch.cat([visual_map(b, 'frequency', shape) for b in images.split(512)])
    signals, _ = gaussian_signals(saliency, width)
    return weights_from_map(signals[arm]).repeat(1, channels)


def run(output, cache, device, datasets, arms, seeds):
    for dataset in datasets:
        seed_all(0)
        cfg = mnist_config() if dataset == 'mnist' else svhn_config()
        cfg['seeds'] = list(seeds)
        shape = (1, 28, 28) if dataset == 'mnist' else (3, 32, 32)
        if dataset == 'mnist':
            images, evaluation = mnist_data(device)
        else:
            raw, evaluation, _ = load_data(cache, cfg)
            images = {k: torch.from_numpy(v).to(device, dtype=torch.float32)/50 for k, v in raw.items()}
            del raw
        parent = ROOT/('mnist_idec' if dataset == 'mnist' else 'svhn_three_seed')/'results/evaluation.npz'
        with np.load(parent) as saved:
            assert set(saved.files) == set(evaluation)
            for key, value in evaluation.items():
                np.testing.assert_array_equal(value, saved[key])
        folder = output/dataset
        manifest(folder, cfg, device, SOURCES, dataset=dataset, arms=list(arms), seeds=list(seeds),
                 shape=list(shape), sigma=shape[-1]/4, floor=.25,
                 weighting_stage='pretrain_and_clustering', evaluation_source_sha256=sha256(parent))
        ep = folder/'evaluation.npz'
        if not ep.exists():
            save_predictions(ep, **evaluation)
        else:
            with np.load(ep) as saved:
                for key, value in evaluation.items():
                    np.testing.assert_array_equal(value, saved[key])
        for arm in arms:
            start = time.perf_counter()
            weights = reconstruction_weights(images['train'], arm, shape)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            map_seconds = time.perf_counter()-start
            torch.testing.assert_close(weights.mean(1), torch.ones(len(weights), device=device), atol=1e-6, rtol=0)
            map_record = dict(map_seconds=map_seconds, minimum=float(weights.min()), maximum=float(weights.max()),
                              mean=float(weights.mean()), first_map_sha256=hashlib.sha256(weights[0].cpu().numpy().tobytes()).hexdigest())
            mp = folder/f'{arm}_weights.json'
            if not mp.exists():
                save_json(mp, map_record)
            for seed in seeds:
                path = folder/f'{arm}_{seed}.npz'
                record_path = path.with_suffix('.json')
                if path.exists() and record_path.exists():
                    assert json.loads(record_path.read_text())['predictions_sha256'] == sha256(path)
                    continue
                start = time.perf_counter()
                model, centers = initialize_logged(images['train'], weights, cfg, seed, f'{dataset} {arm} s{seed}')
                pre_seconds = time.perf_counter()-start
                initial_path = folder/f'initial_{arm}_{seed}.npz'
                snapshot(initial_path, model, centers, images)
                start = time.perf_counter()
                centers = refine(model, centers, images['train'], None if arm == 'uniform' else weights, cfg)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                ref_seconds = time.perf_counter()-start
                snapshot(path, model, centers, images)
                torch.save(dict(model=model.state_dict(), centers=centers), folder/f'{arm}_{seed}.pt')
                save_json(record_path, dict(dataset=dataset, arm=arm, seed=seed,
                          pretrain_seconds=pre_seconds, refinement_seconds=ref_seconds,
                          predictions_sha256=sha256(path), initial_sha256=sha256(initial_path), evaluation_sha256=sha256(ep)))
                print(f'{dataset} {arm} seed {seed}: saved', flush=True)
                del model, centers
            del weights
        del images


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=('mnist', 'svhn'), default=['mnist', 'svhn'])
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=['fixed'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--output', type=Path, default=STUDY/'results')
    parser.add_argument('--cache', type=Path, default=ROOT/'.cache/svhn')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Datasets, arms and seeds must not contain duplicates.')
    with threadpool_limits(4):
        run(args.output, args.cache, torch.device(args.device), args.datasets, args.arms, args.seeds)
