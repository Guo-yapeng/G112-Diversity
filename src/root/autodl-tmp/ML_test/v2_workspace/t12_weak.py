"""Exploratory fixed four-class policy applied uniformly to each view set. CPU only."""
import argparse
import os
from pathlib import Path
import time
import numpy as np

import dual_validate as dv
import v2_entry as v
from v2_entry import require
from v2_run import read, dump, now
from s2_train import size_counts
from t12_eval import load_predictions, labels, SINGLES, THRESHOLD
from t12_fusion import fuse
from t12_stats import scores, prep, contrast
from t12_views import save_records, check_scores, job_folder

WEAK = frozenset([4, 7, 8, 9])
TESTS = {'T01-W':('T01-B','T01-C'), 'T02-B-W':('T02-B-box','T02-B'),
         'T02-C-W':('T02-C-box','T02-C'), 'T02-D-W':('T02-D-box','T02-D')}


def hybrid(views):
    # Split by predicted class before fusion. A global, cross-class limit is applied last.
    combined = []
    for weak, mode in [(False,'coords'), (True,'joint')]:
        subset = [[b for b in view if (b[0] in WEAK)==weak] for view in views]
        combined.extend(fuse(subset,mode=mode,threshold=THRESHOLD))
    return sorted(combined,key=lambda r:-r[-1])[:100]


def main(job):
    root = job_folder(job)
    parent = root/'fusion'
    dest = root/'weak'
    template = read(parent/'bootstrap.json')
    require(template['summary_sha256']==v.sha(parent/'summary.json') and template['all_replayed'],
            'Expected a verified parent run')
    require(template['code_sha256']==v.sha(v.HERE/'t12_stats.py'),'Statistics implementation changed')
    report = read(parent/'summary.json')
    require(all(v.sha(v.HERE/f)==h for f,h in {**report['code'],**report['plan']['code']}.items()),
            'Source drift')
    ref = report['variants']
    origin = ref['T01-A']['scores']
    base = v.prepared(0,'val')
    gt = labels(base)
    groups = {n:base.info[n]['scene_group'] for n in base.names}
    ids = {s:i for i,s in enumerate(sorted(set(groups.values())))}
    require(len(ids) == 291, 'Wrong fold')
    os.umask(0o077)
    dest.mkdir(exist_ok=False)
    info = dict(started=now(),job=job,parent=template['summary_sha256'],code_sha256=v.sha(Path(__file__).resolve()),
                classes=sorted(WEAK),threshold=THRESHOLD,seed=template['seed'],trials=template['trials'],variants={})
    singles = {view:load_predictions(root,ref[k]) for k,view in SINGLES.items()}
    for key,(coord,joint) in TESTS.items():
        keys = ref[coord]['keys']
        require(keys==ref[joint]['keys'],'Mixed views')
        t = time.monotonic()
        rows = [dict(name=n,pred=hybrid([singles[k][i]['pred'] for k in keys]))
                for i,n in enumerate(base.names)]
        elapsed = time.monotonic()-t
        metric = 'COCO101-top100/weak4-joint-rest-coords-iou0.60'
        out = dv.score_predictions(rows,0,metric=metric)
        check_scores(out,origin)
        snap = save_records(dest,key,rows)
        stats = {name:size_counts([dict(r,gt=truth[r['name']]) for r in rows]) for name,truth in gt.items()}
        item = dict(keys=keys,mode='weak4',forward_s=ref[coord]['forward_s'],fuse_s=round(elapsed,4),
                    snapshot=snap,scores=out,sizes=stats)
        again = load_predictions(dest,item)
        require(out==dv.score_predictions(again,0,metric=metric),'CPU replay mismatch')
        info['variants'][key] = item
        dump(dest/(key+'.json'),item)
        print(key,out['map'],out['dual']['v2']['map'],flush=True)
    rng = np.random.default_rng(template['seed'])
    samples = np.stack([np.bincount(row,minlength=291) for row in rng.integers(0,291,(2000,291))])
    valid = np.ones(len(samples),bool)
    matrices = {}
    for name,source in gt.items():
        mat = np.zeros((12,291),dtype=np.int64)
        for n,boxes in source.items():
            for r in boxes:
                mat[int(r[0]),ids[groups[n]]] += 1
        matrices[name] = mat
        valid &= (samples@mat.T > 0).all(axis=1)
    weights = np.vstack([np.ones(291,dtype=int),samples[valid]])
    info['valid'] = int(valid.sum())
    require(info['valid']==template['valid'],'Scene samples changed')
    info['bootstrap'] = {}
    for name,truth in gt.items():
        totals = (weights@matrices[name].T).T.copy()
        dist = {}
        for key in ['T01-A', *[k[0] for k in TESTS.values()], *TESTS]:
            variant = (info['variants'] if key in TESTS else ref)[key]
            source = dest if key in TESTS else (root if key=='T01-A' else parent)
            rows = load_predictions(source,variant)
            counts, parts = prep([dict(r,gt=truth[r['name']]) for r in rows],ids,groups)
            require(np.array_equal(counts,matrices[name]),'Missing labels')
            target = variant['scores']
            if name=='v2':
                target = target['dual']['v2']
            dist[key] = scores(parts,target,weights,totals,key=='T02-D-W')
        info['bootstrap'][name] = {k:dict(base=contrast(dist[k],dist['T01-A']),
                                       coords=contrast(dist[k],dist[pair[0]])) for k,pair in TESTS.items()}
        print(name,'paired contrasts OK',flush=True)
    info.update(finished=now(),replayed=True)
    dump(dest/'summary.json',info)
    print('Completed',v.sha(dest/'summary.json'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--id',required=True)
    main(parser.parse_args().id)
