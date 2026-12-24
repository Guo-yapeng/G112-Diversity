"""Reproduce the historical export transform vs the v2 transform on validation scenes only."""
from pathlib import Path
import os, gc, fcntl
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch

import final_views70 as f
import g21_ir
import t34_train as ft
import dual_validate as dv
from v2_entry import HERE, RAW, prepared, sha
from v2_run import event, dump, read, now, environment

ROOT = Path(os.environ['D']) / os.getenv('G21_CHECK','ir_compare')
RUNS = {0: 'g01_v2_f0_1218_a/G01', 2: 'g04_f2_v2_1218_a/finetune/G01'}


def fold(k):
    run = HERE/'dual_runs'/RUNS[k]
    cfg = read(run/'config.json')
    assert cfg['fold'] == k and cfg['train_labels'] == 'v2'
    ds = prepared(k,'val')
    ck = ft.restore(run,'best',cfg)
    assert ck['epoch'] == 8
    model, _ = f.tv.build(ck['ema'],1536)
    del ck
    event(ROOT,'loaded',fold=k)
    def load(n):
        new, digest, info = g21_ir.inspect_input(RAW,n)
        if not info['revised']:
            return new, new, False
        old, digest2 = f.unpack(RAW,n)
        assert digest == digest2
        return old, new, True

    with ThreadPoolExecutor(5) as pool:
        items = dict(zip(ds.names,pool.map(load,ds.names),strict=True))
    changed = sum(r[2] for r in items.values())
    assert changed == {0:314,2:325}[k]
    arms = {}
    rowset = {}
    for j, mode in enumerate(['legacy','v2']):
        data = {n:r[j] for n,r in items.items()}
        rows = []
        for ids,pixels in f.batches(data,ds.names,1536,False):
            out = f.forward(model,pixels.contiguous().cuda(),False)
            rows.extend(dict(name=n,pred=pred) for n,pred in zip(ids,out,strict=True))
        assert [x['name'] for x in rows] == ds.names
        s = dv.score_predictions(rows,k)
        def compact(v):
            assert v['complete_fold'] and not v['invalid_pred'] and not v['truncated_pred']
            return dict(m=[100*v[q] for q in ['map','ap50','ap75']],ap=[100*t['ap'] for t in v['per_class']])
        arms[mode] = dict(official=compact(s),v2=compact(s['dual']['v2']),digest=s['dual']['predictions_sha256'])
        rowset[mode] = rows
        event(ROOT,'score',fold=k,arm=mode,raw=100*s['map'],v2=100*s['dual']['v2']['map'])
    del items, data, model
    gc.collect()
    torch.cuda.empty_cache()
    reference = read(run/'recheck.json')['validation']
    return dict(weights=sha(run/'best.pt'),images=len(ds.names),revised=changed,
                reference=100*reference['map'],scores=arms)


if __name__=='__main__':
    os.umask(0o077)
    with (HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ROOT.mkdir(mode=0o700)
        environment(42)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        cv.setNumThreads(1)
        report=dict(started=now(),code=sha(Path(__file__)),ir=sha(HERE/'g21_ir.py'),folds={})
        for k in RUNS:
            report['folds'][str(k)] = fold(k)
            dump(ROOT/f'f{k}.json',report['folds'][str(k)])
        dump(ROOT/'summary.json',dict(**report,finished=now()))
        event(ROOT,'complete',sha256=sha(ROOT/'summary.json'))
