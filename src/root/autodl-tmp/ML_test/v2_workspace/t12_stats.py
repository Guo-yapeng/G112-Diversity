"""Replay and paired scene bootstrap of T01/T02 for both label sources."""
import argparse
from pathlib import Path
import numpy as np
import v2_metrics as met
import v2_entry as v
from v2_entry import require
from v2_run import read, dump, now
from t12_views import job_folder
from t12_eval import labels, load_predictions, merge, SINGLES
from dual_validate import score_predictions

import numba as nb
from numba import prange
nb.set_num_threads(min(8,nb.get_num_threads()))
@nb.njit(parallel=True,cache=False)
def boot(gids, truepos, weights, totals, thresholds):
 out=np.zeros((len(weights),10),np.float64)
 for z in prange(len(weights)):
  atom=weights[z]
  rank=np.empty(len(gids),np.int64)
  s=0
  for i in range(len(gids)):
   s+=atom[gids[i]]
   rank[i]=s
  for j in range(10):
   tp=0
   for t in truepos[j]:
    tp+=atom[gids[t]]
   high=0.
   ix=100
   while ix>=0 and thresholds[ix]>tp/totals[z]:ix-=1
   ap=0.
   for ii in range(len(truepos[j])-1,-1,-1):
    t=truepos[j][ii]
    weight=atom[gids[t]]
    if weight==0: continue
    p=tp/rank[t]
    if p>high:high=p
    tp-=weight
    while ix>=0 and (thresholds[ix]>tp/totals[z] or tp==0):
     ap+=high
     ix-=1
   out[z,j]=ap/101.
 return out
def prep(rec, ids, groups):
 gt=np.zeros((12,291),dtype=np.int64)
 rows=[[] for _ in range(12)]
 for r in rec:
  z=ids[groups[r['name']]]
  y=np.array(r['gt']).reshape(-1,5)
  det,err,cut=met._predictions(r['pred'])
  assert not err and not cut
  gt[:,z]+=np.bincount(y[:,0].astype(int),minlength=12)
  for c in np.unique(det[:,0].astype(int)):
   b=det[det[:,0]==c]
   rows[c].append((np.full(len(b),z),b[:,-1],met._match(b,y[y[:,0]==c])))
 return gt,rows


def scores(rows, ref, weights, totals, test):
    by_class = []
    for c, parts in enumerate(rows):
        g, p, h = map(np.concatenate, zip(*parts))
        order = np.argsort(-p, kind="stable")
        positives = tuple(np.flatnonzero(h[order,t]) for t in range(10))
        ap = boot(g[order], positives, weights, totals[c], met.RECALL)
        row = ref['per_class'][c]
        require(abs(ap[0].mean()-row['ap']) < 1.e-12 and abs(ap[0,0]-row['ap50']) < 1.e-12
                and abs(ap[0,5]-row['ap75']) < 1.e-12, 'AP mismatch')
        if test:
            for i in [1, 250, len(weights)-1]:
                mult = weights[i,g]
                full = met._ap([(np.repeat(p,mult),np.repeat(h,mult,axis=0))], totals[c,i])
                require(np.max(np.abs(ap[i]-full)) < 1.e-12,'Resampled AP mismatch')
        by_class.append(ap.mean(axis=1))
    arr = np.column_stack(by_class)
    require(abs(arr[0].mean()-ref['map']) < 1.e-12, 'mAP mismatch')
    return arr*100


def contrast(x, y):
    d = (x - y).mean(axis=1)
    return dict(delta=d[0], lo=np.quantile(d[1:],.025), hi=np.quantile(d[1:],.975),
                positive=np.mean(d[1:] > 0))


def validate(root):
    folder = root/'fusion'
    status = read(folder/'status.json')
    require(status['event']=='completed' and status['sha256']==v.sha(folder/'summary.json'), 'Run incomplete')
    report = read(folder/'summary.json')
    require(all(v.sha(v.HERE/f)==h for f,h in {**report['code'],**report['plan']['code']}.items()),
            'Code changed')
    variants = report['variants']
    base = v.prepared(0,'val')
    gt = labels(base)
    groups = {n:base.info[n]['scene_group'] for n in base.names}
    ids = {s:i for i,s in enumerate(sorted(set(groups.values())))}
    require(len(ids) == 291, 'Scene count')
    rng = np.random.default_rng(20261217)
    samples = np.stack([np.bincount(row,minlength=291) for row in rng.integers(0,291,(2000,291))])
    counts = {}
    valid = np.ones(len(samples),bool)
    for name, source in gt.items():
        mat = np.zeros((12,291),dtype=np.int64)
        for n,rows in source.items():
            for r in rows:
                mat[int(r[0]),ids[groups[n]]] += 1
        counts[name] = mat
        valid &= (samples@mat.T > 0).all(axis=1)
    weights = np.vstack([np.ones(291,dtype=int),samples[valid]])
    totals = {n:(weights@m.T).T.copy() for n,m in counts.items()}
    result = dict(summary_sha256=status['sha256'], code_sha256=v.sha(Path(__file__).resolve()),
                  seed=20261217,trials=2000,valid=int(valid.sum()),groups=291,started=now())
    dists = {k:{} for k in gt}
    singles = {}
    for key, detail in variants.items():
        single = key in SINGLES
        rec = load_predictions(root if single else folder, detail)
        if single:
            singles[SINGLES[key]] = rec
        else:
            require(rec==merge(singles, detail['keys'], detail['mode']), 'Fusion not reproducible')
            require(score_predictions(rec,0,metric=detail['scores']['metric']) == detail['scores'],
                    'Dual replay failed')
        for name,truth in gt.items():
            mat, rows = prep([dict(r,gt=truth[r['name']]) for r in rec],ids,groups)
            require(np.array_equal(mat,counts[name]), 'Resampling changed support')
            ref = detail['scores'] if name=='official' else detail['scores']['dual']['v2']
            dists[name][key] = scores(rows,ref,weights,totals[name],key in ('T01-A','T01-C','T02-C'))
        print(now(), key, 'verified',flush=True)
    for name, dist in dists.items():
        result[name] = {k:contrast(a,dist['T01-A']) for k,a in dist.items()}
        result[name+'_pairs'] = {a+' vs '+b:contrast(dist[a],dist[b]) for a,b in
            [('T01-C','T01-B'),('T02-C','T01-C'),('T02-D','T02-C'),('T02-B','T01-C')]}
    result.update(finished=now(),all_replayed=True)
    target = folder/'bootstrap.json'
    if target.exists():
        prior = read(target)
        require(all(result[k]==prior[k] for k in result if k not in ('started','finished')), 'Different replay')
    else:
        dump(target, result)
    print('All dual metrics verified, paired samples',result['valid'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--id',required=True)
    validate(job_folder(parser.parse_args().id))
