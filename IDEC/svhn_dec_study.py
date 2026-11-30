"""Compare DEC and IDEC on SVHN from three identical paired initializations."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from clean_neighborhood_study import save_predictions
from dec_background_study import fingerprint, fit_clusters
from external_study import manifest
from idec_final.model import Autoencoder
from idec_final.utils import ROOT, save_json, seed_all, sha256
from mnist_gaussian_diagnosis import snapshot
from svhn_saliency_study import SOURCES as BASE, config, initialize_logged, load_data

STUDY = ROOT/'svhn_dec'
SOURCES = tuple(dict.fromkeys((*BASE, 'mnist_gaussian_diagnosis.py', 'dec_background_study.py',
                              'svhn_dec/design.md', 'svhn_dec_study.py')))


def run(output, cache, device):
    seed_all(0)
    cfg = config(); cfg['seeds'] = [0,1,2]
    raw, evaluation, files = load_data(cache,cfg)
    manifest(output,cfg,device,SOURCES,dataset='svhn_rgb',arms=['dec','idec'],files=files,
             comparison='Same uniform pretrained weights and K-means centers within each seed')
    ep=output/'evaluation.npz'
    if not ep.exists(): save_predictions(ep,**evaluation)
    else:
        with np.load(ep) as saved:
            for key,value in evaluation.items(): np.testing.assert_array_equal(value,saved[key])
    arrays={k:torch.from_numpy(v).to(device,dtype=torch.float32)/50 for k,v in raw.items()}
    del raw
    weights=torch.ones_like(arrays['train'])
    for seed in (0,1,2):
        checkpoint=output/f'initial_{seed}.pt'
        initial_path=output/f'initial_{seed}.npz'
        initial_record=output/f'initial_{seed}.json'
        if checkpoint.exists() and initial_record.exists():
            saved=torch.load(checkpoint,map_location=device,weights_only=True)
            initial=Autoencoder(cfg['dims']).to(device); initial.load_state_dict(saved['model'])
            centers=saved['centers']; record=json.loads(initial_record.read_text())
        else:
            start=time.perf_counter()
            initial,centers=initialize_logged(arrays['train'],weights,cfg,seed,f'SVHN paired s{seed}')
            seconds=time.perf_counter()-start
            snapshot(initial_path,initial,centers,arrays)
            torch.save(dict(model=initial.state_dict(),centers=centers),checkpoint)
            record=dict(seed=seed,pretrain_seconds=seconds,fingerprint=fingerprint([*initial.parameters(),centers]),
                        predictions_sha256=sha256(initial_path))
            save_json(initial_record,record)
        signature=fingerprint([*initial.parameters(),centers])
        assert signature==record['fingerprint'] and sha256(initial_path)==record['predictions_sha256']
        for arm,kind in [('dec','kl'),('idec','uniform')]:
            path=output/f'{arm}_{seed}.npz'
            if path.exists() and path.with_suffix('.json').exists():
                old=json.loads(path.with_suffix('.json').read_text())
                assert old['start_sha256']==signature and old['predictions_sha256']==sha256(path)
                continue
            model=copy.deepcopy(initial)
            assert fingerprint([*model.parameters(),centers])==signature
            decoder_before=fingerprint(model.decoder.parameters())
            start=time.perf_counter()
            final_centers,trace=fit_clusters(model,centers,arrays['train'],kind,cfg)
            if device.type=='cuda': torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            decoder_after=fingerprint(model.decoder.parameters())
            if arm=='dec': assert decoder_before==decoder_after
            snapshot(path,model,final_centers,arrays)
            torch.save(dict(model=model.state_dict(),centers=final_centers),output/f'{arm}_{seed}.pt')
            save_json(path.with_suffix('.json'),dict(arm=arm,seed=seed,start_sha256=signature,
                      decoder_before=decoder_before,decoder_after=decoder_after,refinement_seconds=elapsed,
                      predictions_sha256=sha256(path),evaluation_sha256=sha256(ep),trace=trace))
            print(f'SVHN paired {arm} seed {seed}: saved ({elapsed:.1f}s refinement)',flush=True)
            del model,final_centers
        del initial,centers


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=STUDY/'results')
    parser.add_argument('--cache',type=Path,default=ROOT/'.cache/svhn')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    with threadpool_limits(4): run(args.output,args.cache,torch.device(args.device))
