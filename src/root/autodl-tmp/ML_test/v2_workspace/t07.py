"""T07. Predefined two-model ensembling of T06 replayed v2 validation detections."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
import time

import numpy as np
import numba
import dual_validate as dv
import t05
import t06
import t345_stats as st
import v2_entry as v
from t12_eval import load_predictions
from t12_fusion import _pairs, _view, fuse
from t12_views import check_scores, save_records
from v2_entry import require, sha
from v2_run import read, dump, event, now, write_atomic


def weighted(left,right,w):
    """Joint class-aware boxes and confidence, missing partner contributes zero."""
    a,b=_view(left).copy(),_view(right).copy()
    i,j=_pairs(a,b,.60)
    a[:,5]*=w
    b[:,5]*=1.-w
    if len(i):
        tot=a[i,5]+b[j,5]
        ratio=np.divide(b[j,5],tot,out=np.full(len(j),1.-w),where=tot>0)
        xy=a[i,1:5]+(b[j,1:5]-a[i,1:5])*ratio[:,None]
        half=xy[:,2:]/2.
        xy[:,:2]=np.clip(xy[:,:2],half,1.-half)
        a[i,1:5]=xy
        a[i,5]=tot
    out=np.concatenate((a,np.delete(b,j,axis=0)))
    return [[int(c),x,y,u,h,s] for c,x,y,u,h,s in out[np.argsort(-out[:,5],kind='stable')[:100]].tolist()]


def combine(a,b,mode):
    if mode=='joint':
        return fuse([a,b],'joint',.60)
    if mode in ('joint-21','joint-12'):
        return weighted(a,b,2./3 if mode=='joint-21' else 1./3)
    require(mode in t06.MODES,'Unplanned mode')
    views=[a,b] if mode.endswith('-S') else [b,a]
    return t05._combine(views,'coords' if mode.startswith('box-') else 'weak4')


def merge(left,right,mode):
    result=[]
    for a,b in zip(left,right,strict=True):
        require(a['name']==b['name'],'Different frame')
        out=combine(a['pred'],b['pred'],mode)
        require(len(out)<=100 and all(x[5]>=y[5] for x,y in zip(out,out[1:])),'Wrong top 100')
        _view(out)
        result.append(dict(name=a['name'],pred=out))
    return result


def self_test():
    t05.self_test()
    a=[0,.5,.5,.5,.5,.75]
    b=[0,.625,.5,.5,.5,.25]
    q=[7,.5,.5,.5,.5,.5]
    for k in t06.MODES:
        require(combine([],[],k)==[], 'Empty test')
        require(np.allclose(combine([a],[a],k),[a]),'Self test')
    require(combine([a],[b,q],'box-S')==[[0,.53125,.5,.5,.5,.75]],'Box anchor')
    require(combine([a],[b,q],'weak-T')==[[7,.5,.5,.5,.5,.25],[0,.53125,.5,.5,.5,.25]] or
            combine([a],[b,q],'weak-T')==[[0,.53125,.5,.5,.5,.25],[7,.5,.5,.5,.5,.25]], 'Weak anchor')
    require(np.allclose(weighted([a],[b],2./3),[[0,.5+.125/7,.5,.5,.5,7./12]]),'Weighted centroid')
    for x,y in [([a,a],[b,q]),([],[a]),([a]*100,[q]*100),([a,b],[a])]:
        require(weighted(x,y,.5)==fuse([x,y],'joint',.60),'Equal weight parity')
    require(np.isclose(weighted([],[q],1./3)[0][-1],1./3),'Missing partner test')


def inputs(d):
    s=st.completed(d,'summary.json')
    require(all(sha(d/f)==h for f,h in s['files'].items()),'T06 record mismatch')
    plan=read(d/'plan.json')
    require(all(sha(v.HERE/f)==h for f,h in plan['code'].items()),'T06 source changed')
    require(plan['modes']==t06.MODES and plan['pairs']==t06.PAIRS and
            plan['threshold']==t05.THRESHOLD==.60 and plan['primary']==t06.PRIMARY,'Different plan')
    return plan,read(d/'controls.json')


def sources(ctrl,ids):
    return {k:load_predictions(t06.parents()[k[0]],ctrl[k]) for k in set(ids)}


def work(d,pair):
    numba.set_num_threads(min(3,numba.get_num_threads()))
    plan,ctrl=inputs(d)
    ctx=st.Pairing()
    require(ctx.info==plan['resampling'],'Scene population')
    a,b=plan['pairs'][pair]
    dest=d/'T07'
    records=sources(ctrl,[a,b])
    dist={}
    for mode in plan['modes']:
        t=time.monotonic()
        key=pair+'-'+mode
        rows=merge(records[a],records[b],mode)
        fuse_s=round(time.monotonic()-t,5)
        score=dv.score_predictions(rows,0,metric='COCO101-top100/T07-'+mode+'-iou0.60')
        check_scores(score,ctx.ref)
        snapshot=save_records(dest,key,rows)
        info=dict(pair=pair,mode=mode,sources=[a,b],scores=score,snapshot=snapshot,
                  forward_s=round(ctrl[a]['forward_s']+ctrl[b]['forward_s'],4),
                  views=len(ctrl[a]['keys'])+len(ctrl[b]['keys']),fuse_s=fuse_s)
        require(load_predictions(dest,info)==rows,'Snapshot replay failure')
        draws,sz=ctx.assess(rows,score,key==t06.PRIMARY)
        for lab,r in draws.items():
            dist[lab+key]=r
        info.update(sizes=sz,seconds=round(time.monotonic()-t,4),finished=now())
        dump(dest/(key+'.json'),info)
        print(now(),key,round(score['map']*100,6),round(score['dual']['v2']['map']*100,6),flush=True)
    write_atomic(dest/(pair+'.npz'),lambda f:np.savez_compressed(f,**dist))
    return pair


def verify_best(d,ctrl,results,keys):
    records=sources(ctrl,[i for k in keys for i in results[k]['sources']])
    for key in keys:
        row=results[key]
        a,b=row['sources']
        data=load_predictions(d/'T07',row)
        require(data==merge(records[a],records[b],row['mode']),'Candidate replay failure')
        require(dv.score_predictions(data,0,metric=row['scores']['metric'])==row['scores'],
                'Dual score mismatch')


def run(d,dest):
    self_test()
    plan,ctrl=inputs(d)
    meta=dict(started=now(),job=d.name,plan_sha256=sha(d/'plan.json'),
              t06_sha256=sha(d/'summary.json'),script_sha256=sha(v.HERE/'t07.py'),
              primary=plan['primary'],pairs=plan['pairs'],modes=plan['modes'],
              resampling=plan['resampling'],workers=4,threads_per_worker=3)
    dump(dest/'plan.json',meta)
    event(dest,'launched',primary=plan['primary'],count=len(plan['pairs'])*len(plan['modes']))
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        task=[pool.submit(work,d,pair) for pair in plan['pairs']]
        for f in as_completed(task):
            event(dest,'pair_done',pair=f.result())
    results={pair+'-'+mode:read(dest/(pair+'-'+mode+'.json')) for pair in plan['pairs'] for mode in plan['modes']}
    rank=lambda k:results[k]['scores']['map']
    best={pair:max([k for k,z in results.items() if z['pair']==pair],key=rank) for pair in plan['pairs']}
    winner=max(results,key=rank)
    checks=sorted(set([*best.values(),winner,plan['primary']]))
    event(dest,'rechecking',winner=winner)
    verify_best(d,ctrl,results,checks)
    inputs(d)
    require(sha(v.HERE/'t07.py')==meta['script_sha256'],'Changed T07')
    files=[dest/(k+'.json') for k in results]+[dest/(k+'.npz') for k in plan['pairs']]+[dest/'plan.json']
    dump(dest/'summary.json',dict(**meta,winner=winner,best=best,verified=checks,finished=now(),
                                  files={f.name:sha(f) for f in files},variants=results))
    event(dest,'completed',winner=winner,sha256=sha(dest/'summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--id',required=True)
    os.umask(0o077)
    d=t06.folder(p.parse_args().id)
    dest=d/'T07'
    dest.mkdir(exist_ok=False)
    event(dest,'checking',pid=os.getpid())
    try:
        run(d,dest)
    except BaseException as e:
        event(dest,'failed',error=repr(e))
        raise
