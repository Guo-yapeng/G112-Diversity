"""CPU replay, coordinate ablation, and joint fusion for the fixed T01/T02 views."""
import argparse
import gzip
import json
import os
import time
from pathlib import Path
import numpy as np
import dual_validate as dv
import v2_entry as v
from t12_fusion import fuse, self_test
from t12_views import job_folder, load_reference, check_scores, save_records
from v2_entry import require
from v2_run import read, dump, event, now
from v2_validate import official, METRIC
from s2_train import size_counts

SINGLES = {'T01-A':'native', 'flip_only':'flip', 'small_only':'small', 'T02-A':'large'}
COMBOS = {
    'T01-B': ('coords', ['native','flip']),
    'T01-C': ('joint', ['native','flip']),
    'T02-B': ('joint', ['native','small']),
    'T02-C': ('joint', ['native','large']),
    'T02-D': ('joint', ['native','small','large']),
    'T02-B-box': ('coords', ['native','small']),
    'T02-C-box': ('coords', ['native','large']),
    'T02-D-box': ('coords', ['native','small','large']),
}
THRESHOLD = .60


def load_predictions(path, item):
    info = item['snapshot']
    f = path/info['file']
    require(f.parent == path and v.sha(f) == info['sha256'], 'Snapshot file mismatch')
    with gzip.open(f,'rt') as h:
        rows = json.load(h)
    require(dv.digest(rows) == item['scores']['dual']['predictions_sha256'], 'Prediction mismatch')
    return rows


def merge(preds, keys, mode):
    out = []
    for views in zip(*(preds[k] for k in keys), strict=True):
        require(len({r['name'] for r in views}) == 1, 'Frame mismatch')
        boxes = fuse([r['pred'] for r in views], mode=mode, threshold=THRESHOLD)
        if mode == 'coords':
            require([(b[0],b[-1]) for b in boxes] == [(b[0],b[-1]) for b in views[0]['pred']],
                    'Coordinate-only ablation changed class or score')
        require(all(b[5] >= c[5] for b,c in zip(boxes, boxes[1:])), 'Invalid ranking')
        out.append(dict(name=views[0]['name'],pred=boxes))
    return out


def labels(base):
    return {
        'official': {n:official(n).tolist() for n in base.names},
        'v2': {n:np.loadtxt(v.V2/'labels'/Path(n).with_suffix('.txt'), dtype=np.float64,
                            encoding='utf-8-sig', ndmin=2).reshape(-1,5).tolist() for n in base.names}
    }


def run(source, dest):
    self_test()
    status = read(source/'status.json')
    require(status['event']=='views_completed' and status['sha256']==v.sha(source/'views.json'),
            'GPU stage incomplete')
    artifact = read(source/'views.json')
    plan, views = artifact['plan'], artifact['views']
    require(all(v.sha(v.HERE/n)==h for n,h in plan['code'].items()), 'Changed sources')
    ref = load_reference()['scores']
    require(views['native']['scores']==ref, 'Baseline mismatch')
    base = v.prepared(0,'val')
    lab = labels(base)
    pred = {k:load_predictions(source,u) for k,u in views.items()}
    report = dict(start=now(),job=source.name, plan=plan, views_sha256=status['sha256'],
                  threshold=THRESHOLD,code={f:v.sha(v.HERE/f) for f in ('t12_eval.py','t12_fusion.py','s2_train.py')},
                  variants={})
    for key in [*SINGLES, *COMBOS]:
        t0 = time.monotonic()
        if key in SINGLES:
            mode, keys = 'single', [SINGLES[key]]
            rows = pred[keys[0]]
            snap = views[keys[0]]['snapshot']
            fuse_s, metric = 0., METRIC
        else:
            mode, keys = COMBOS[key]
            rows = merge(pred, keys, mode)
            fuse_s = time.monotonic()-t0
            metric = METRIC + '/' + mode + '-iou0.60'
            snap = save_records(dest,key,rows)
        scores = dv.score_predictions(rows,fold=0,metric=metric)
        check_scores(scores, ref)
        if mode == 'single':
            require(scores == views[keys[0]]['scores'], 'CPU replay mismatch')
        stats = {}
        for src,gt in lab.items():
            counts = size_counts([dict(r,gt=gt[r['name']]) for r in rows])
            require(sum(r[0] for r in counts) == (4608 if src=='official' else 4588), 'Size mismatch')
            stats[src] = counts
        info = dict(mode=mode, keys=keys, scores=scores, sizes=stats, snapshot=snap,
                    fuse_s=round(fuse_s,4),forward_s=round(sum(views[k]['forward_s'] for k in keys),4),
                    scoring_and_save_s=round(time.monotonic()-t0-fuse_s,3))
        report['variants'][key]=info
        dump(dest/(key+'.json'),info)
        event(dest,'paired',variant=key,official=round(100*scores['map'],5),
              v2=round(100*scores['dual']['v2']['map'],5))
    report.update(finished=now())
    dump(dest/'summary.json',report)
    event(dest,'completed',sha256=v.sha(dest/'summary.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--id',required=True)
    args=parser.parse_args()
    os.umask(0o077)
    source=job_folder(args.id)
    require((source/'status.json').is_file(),'No view stage')
    target=source/'fusion'
    target.mkdir(exist_ok=False)
    event(target,'checking',pid=os.getpid())
    try:
        run(source,target)
    except BaseException as e:
        event(target,'failed',error=repr(e))
        raise
