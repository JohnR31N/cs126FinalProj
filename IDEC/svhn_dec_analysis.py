"""Independently score the paired SVHN DEC/IDEC experiment."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze import csv_write
from external_analysis import check_manifest
from gaussian_center_analysis import check_state
from idec_final.utils import ROOT, save_json, sha256
from svhn_dec_study import SOURCES, STUDY, config
from svhn_three_seed_analysis import METRICS, score


def analyze(results,output):
    manifest=check_manifest(results,'svhn_rgb',SOURCES)
    cfg=config(); cfg['seeds']=[0,1,2]
    assert manifest['config']==cfg and manifest['arms']==['dec','idec']
    with np.load(results/'evaluation.npz') as saved, np.load(ROOT/'svhn_three_seed/results/evaluation.npz') as original:
        for key in original.files: np.testing.assert_array_equal(saved[key],original[key])
        train_y,test_y=saved['train_class'],saved['test_class']
    rows,initials,timings,details=[],[],[],{}
    for seed in (0,1,2):
        rec=json.loads((results/f'initial_{seed}.json').read_text())
        ip=results/f'initial_{seed}.npz'
        assert sha256(ip)==rec['predictions_sha256']
        state,_=check_state(ip,73257,26032)
        before,_,_=score(train_y,test_y,state['train'],state['test'])
        initials.append(dict(seed=seed,**before))
        for arm in ('dec','idec'):
            path=results/f'{arm}_{seed}.npz'
            record=json.loads(path.with_suffix('.json').read_text())
            assert record['arm']==arm and record['seed']==seed
            assert record['start_sha256']==rec['fingerprint']
            assert record['predictions_sha256']==sha256(path)
            assert record['evaluation_sha256']==sha256(results/'evaluation.npz')
            assert record['trace'][0]['step']==0 and record['trace'][-1]['step']==5600
            if arm=='dec': assert record['decoder_before']==record['decoder_after']
            state,variance=check_state(path,73257,26032)
            metrics,_,mapping=score(train_y,test_y,state['train'],state['test'])
            rows.append(dict(arm=arm,seed=seed,**metrics))
            details[f'{arm}_{seed}']=dict(test_mapping=mapping.tolist(),test_embedding_variance=variance,
                    test_cluster_sizes=np.bincount(state['test'],minlength=10).tolist(),start_sha256=record['start_sha256'])
            timings.append(dict(arm=arm,seed=seed,shared_pretrain_seconds=rec['pretrain_seconds'],refinement_seconds=record['refinement_seconds']))
            print(f'{arm} s{seed}: ACC={metrics["test_hungarian_acc_pct"]:.4f}, NMI={metrics["nmi"]:.5f}, ARI={metrics["ari"]:.5f}')
    grid={(r['arm'],r['seed']):r for r in rows}
    paired=[dict(seed=s,**{m:grid['idec',s][m]-grid['dec',s][m] for m in METRICS}) for s in (0,1,2)]
    summaries=[]
    for arm in ('dec','idec'):
        r=dict(arm=arm,n_seeds=3)
        for metric in METRICS:
            values=np.array([grid[arm,s][metric] for s in (0,1,2)])
            r[metric+'_mean'],r[metric+'_sd']=float(values.mean()),float(values.std(ddof=1))
        summaries.append(r)
    contrast=[]
    for metric in METRICS:
        values=np.array([r[metric] for r in paired])
        contrast.append(dict(metric=metric,mean_delta=float(values.mean()),sample_sd_delta=float(values.std(ddof=1)),
                             wins=int((values>0).sum()),ties=int((values==0).sum()),losses=int((values<0).sum())))
    output.mkdir(parents=True,exist_ok=True)
    for name,values in [('per_seed',rows),('summary',summaries),('paired',paired),('paired_summary',contrast),
                        ('initial_scores',initials),('timing',timings)]: csv_write(output/f'{name}.csv',values)
    save_json(output/'diagnostics.json',details)
    save_json(output/'verification.json',dict(final_rows_verified=6,initial_states_verified=3,
              matched_initialization_hashes=True,decoder_unchanged_for_dec=True,independent_metrics=True,
              test_predictions_recomputed_from_embeddings=True,aggregation='Three paired seeds; sample SD; no significance claim'))
    lines=[r'\begin{tabular}{lrrr}\toprule',r'Method & ACC (\%) & NMI & ARI\\\midrule']
    for row in summaries:
        values=[f"{row[m+'_mean']:.{d}f} $\\pm$ {row[m+'_sd']:.{d}f}" for m,d in [('test_hungarian_acc_pct',2),('nmi',3),('ari',3)]]
        lines.append(' & '.join([row['arm'].upper(),*values])+r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    (output/'table.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    lines=[r'\begin{tabular}{lrrr}\toprule',r'Seed & DEC ACC & IDEC ACC & IDEC $-$ DEC\\\midrule']
    for seed in (0,1,2):
        lines.append(f"{seed} & {grid['dec',seed]['test_hungarian_acc_pct']:.2f} & {grid['idec',seed]['test_hungarian_acc_pct']:.2f} & {paired[seed]['test_hungarian_acc_pct']:+.2f}"+r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    (output/'seeds.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=STUDY/'results')
    parser.add_argument('--output',type=Path,default=STUDY)
    args=parser.parse_args(); analyze(args.results,args.output)
