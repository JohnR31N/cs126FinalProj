"""Verify the six new fixed-center fits and extend the unchanged 18-row table."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze import csv_write
from external_analysis import check_manifest
from gaussian_center_study import ARMS, SOURCES, STUDY, mnist_config, svhn_config
from idec_final.utils import ROOT, save_json, sha256
from mnist_idec_analysis import analyze as verify_existing
from svhn_three_seed_analysis import METRICS, score

SEEDS = (0, 1, 2)
PAIRS = (('adaptive', 'uniform'), ('adaptive', 'fixed'), ('adaptive_product', 'adaptive'))


def summarize(rows):
    grid = {(r['dataset'], r['arm'], r['seed']): r for r in rows}
    expected = {(d, a, s) for d in ('mnist', 'svhn') for a in ARMS for s in SEEDS}
    if len(rows) != 24 or set(grid) != expected:
        raise ValueError('Require exactly 24 unique dataset/method/seed rows.')
    summaries, pairs, contrasts = [], [], []
    for dataset in ('mnist', 'svhn'):
        for arm in ARMS:
            row = dict(dataset=dataset, arm=arm, n_seeds=3)
            for metric in METRICS:
                values = np.array([grid[dataset, arm, s][metric] for s in SEEDS])
                row[metric+'_mean'], row[metric+'_sd'] = float(values.mean()), float(values.std(ddof=1))
            summaries.append(row)
        for first, second in PAIRS:
            current = []
            for seed in SEEDS:
                row = dict(dataset=dataset, first=first, second=second, seed=seed,
                           **{m: grid[dataset, first, seed][m]-grid[dataset, second, seed][m] for m in METRICS})
                pairs.append(row)
                current.append(row)
            for metric in METRICS:
                values = np.array([r[metric] for r in current])
                contrasts.append(dict(dataset=dataset, first=first, second=second, metric=metric,
                                      mean_delta=float(values.mean()), sample_sd_delta=float(values.std(ddof=1)),
                                      wins=int((values>0).sum()), ties=int((values==0).sum()), losses=int((values<0).sum())))
    return summaries, pairs, contrasts


def check_state(path, n_train, n_test):
    with np.load(path) as saved:
        values = dict(saved)
    assert set(values) == {'train', 'test', 'centers', 'test_embedding'}
    assert values['train'].shape == (n_train,) and values['test'].shape == (n_test,)
    z, c = values['test_embedding'], values['centers']
    assert z.shape == (n_test, 10) and c.shape == (10, 10)
    assert np.isfinite(z).all() and np.isfinite(c).all()
    nearest = np.concatenate([np.square(b[:, None].astype(np.float64)-c).sum(2).argmin(1)
                              for b in np.array_split(z, 80)])
    np.testing.assert_array_equal(nearest, values['test'])
    return values, float(z.var(axis=0, dtype=np.float64).sum())


def analyze(results, output):
    verify_existing(ROOT/'mnist_idec/results', output/'inherited')
    rows = []
    with (output/'inherited/per_seed.csv').open() as file:
        for row in csv.DictReader(file):
            rows.append(dict(dataset=row['dataset'], arm=row['arm'], seed=int(row['seed']),
                             **{m:float(row[m]) for m in METRICS}, occupied=int(row['occupied'])))
    details, timings, initial_rows = {}, [], []
    for dataset, n_train, n_test in [('mnist', 60000, 10000), ('svhn', 73257, 26032)]:
        folder = results/dataset
        evidence = check_manifest(folder, dataset, SOURCES)
        assert evidence['arms'] == ['fixed'] and evidence['seeds'] == list(SEEDS)
        assert evidence['sigma'] == (7 if dataset == 'mnist' else 8) and evidence['floor'] == .25
        expected_config = mnist_config() if dataset == 'mnist' else svhn_config()
        expected_config['seeds'] = list(SEEDS)
        assert evidence['config'] == expected_config
        assert evidence['weighting_stage'] == 'pretrain_and_clustering'
        parent = ROOT/('mnist_idec' if dataset == 'mnist' else 'svhn_three_seed')/'results/evaluation.npz'
        assert evidence['evaluation_source_sha256'] == sha256(parent)
        with np.load(folder/'evaluation.npz') as evaluation, np.load(parent) as original:
            for key in original.files:
                np.testing.assert_array_equal(evaluation[key], original[key])
            train_y, test_y = evaluation['train_class'], evaluation['test_class']
        for seed in SEEDS:
            path = folder/f'fixed_{seed}.npz'
            rec = json.loads(path.with_suffix('.json').read_text())
            assert rec['dataset'] == dataset and rec['arm'] == 'fixed' and rec['seed'] == seed
            assert rec['predictions_sha256'] == sha256(path)
            assert rec['evaluation_sha256'] == sha256(folder/'evaluation.npz')
            state, variance = check_state(path, n_train, n_test)
            metrics, _, mapping = score(train_y, test_y, state['train'], state['test'])
            rows.append(dict(dataset=dataset, arm='fixed', seed=seed,
                             **{m:metrics[m] for m in METRICS}, occupied=metrics['occupied']))
            initial = folder/f'initial_fixed_{seed}.npz'
            assert rec['initial_sha256'] == sha256(initial)
            before, _ = check_state(initial, n_train, n_test)
            initial_scores, _, _ = score(train_y, test_y, before['train'], before['test'])
            initial_rows.append(dict(dataset=dataset, seed=seed, **initial_scores))
            timings.append(dict(dataset=dataset, seed=seed, pretrain_seconds=rec['pretrain_seconds'],
                                refinement_seconds=rec['refinement_seconds']))
            details[f'{dataset}/fixed_{seed}'] = dict(predictions_sha256=sha256(path),
                         test_embedding_variance=variance, test_mapping=mapping.tolist(),
                         test_cluster_sizes=np.bincount(state['test'], minlength=10).tolist())
            print(f'{dataset} fixed s{seed}: ACC={metrics["test_hungarian_acc_pct"]:.4f}', flush=True)
    summary, paired, contrasts = summarize(rows)
    for name, values in [('per_seed', rows), ('summary', summary), ('paired', paired),
                         ('paired_summary', contrasts), ('timing', timings), ('initial_scores', initial_rows)]:
        csv_write(output/f'{name}.csv', values)
    save_json(output/'diagnostics.json', details)
    save_json(output/'verification.json', dict(final_rows_verified=24, new_fixed_fits=6,
              new_initial_states_verified=6, unchanged_inherited_fits=18, source_hashes_checked=True,
              prediction_hashes_checked=True, metrics='Independent ACC/NMI/ARI and nearest-center assignment checks',
              aggregation='Per-dataset means and sample SD; three matched seeds; no significance claim'))


def analyze_fresh(results, output):
    """Score a complete fresh grid without borrowing any archived model result."""
    rows, details = [], {}
    for dataset, n_train, n_test in [('mnist',60000,10000),('svhn',73257,26032)]:
        folder = results/dataset
        evidence = check_manifest(folder, dataset, SOURCES)
        if set(evidence['arms']) != set(ARMS) or evidence['seeds'] != list(SEEDS):
            raise ValueError('Fresh-grid scoring requires all four arms and seeds 0/1/2.')
        cfg = mnist_config() if dataset=='mnist' else svhn_config(); cfg['seeds']=list(SEEDS)
        assert evidence['config']==cfg
        ep = folder/'evaluation.npz'
        with np.load(ep) as saved:
            train_y, test_y = saved['train_class'], saved['test_class']
            assert train_y.shape==(n_train,) and test_y.shape==(n_test,)
            np.testing.assert_array_equal(saved['train_ids'],np.random.default_rng(126).permutation(n_train))
            np.testing.assert_array_equal(saved['test_ids'],np.arange(n_test))
        for arm in ARMS:
            for seed in SEEDS:
                path=folder/f'{arm}_{seed}.npz'; rec=json.loads(path.with_suffix('.json').read_text())
                assert (rec['dataset'],rec['arm'],rec['seed'])==(dataset,arm,seed)
                assert rec['predictions_sha256']==sha256(path) and rec['evaluation_sha256']==sha256(ep)
                state, variance=check_state(path,n_train,n_test)
                scores,_,_=score(train_y,test_y,state['train'],state['test'])
                rows.append(dict(dataset=dataset,arm=arm,seed=seed,**{m:scores[m] for m in METRICS},occupied=scores['occupied']))
                ip=folder/f'initial_{arm}_{seed}.npz'
                assert rec['initial_sha256']==sha256(ip)
                check_state(ip,n_train,n_test)
                details[f'{dataset}/{arm}_{seed}']=dict(predictions_sha256=sha256(path),test_embedding_variance=variance)
    summary,paired,contrasts=summarize(rows)
    output.mkdir(parents=True,exist_ok=True)
    for name,values in [('per_seed',rows),('summary',summary),('paired',paired),('paired_summary',contrasts)]:
        csv_write(output/f'{name}.csv',values)
    save_json(output/'verification.json',dict(final_rows_verified=24,initial_states_verified=24,
              inherited_fits=0,source_hashes_checked=True,predictions_checked_from_embeddings=True))
    save_json(output/'diagnostics.json',details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=STUDY/'results')
    parser.add_argument('--output', type=Path, default=STUDY)
    parser.add_argument('--fresh-grid', action='store_true', help='Score all 24 newly fitted models, without archived rows.')
    args = parser.parse_args()
    (analyze_fresh if args.fresh_grid else analyze)(args.results, args.output)
