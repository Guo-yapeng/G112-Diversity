"""Post-hoc protection of G02-D's two rare classes in G04 direct ranking.
Predict from raw detector outputs, without labels or the earlier calibrated scores.
"""
from collections import Counter
import os
import numpy as np
import dual_validate as dv
import g04_features as data
import g04_fit as learn
import g04_tables as tab
import g04_run as runner
import g04_audit as audit
import g04_direct as direct
import g02_bootstrap as boot
import g03_compare as fusion
import g03_review as old
from g02_cpu import sigmoid
from g02_rare import KEEP
from v2_entry import require,sha
from v2_run import now,read,dump,event
from t12_eval import labels,load_predictions
from t12_views import save_records

OUT=data.OUT/'protected'


def predict(arr,ds,groups,epoch,models):
    """Use previously fitted, held-out quality models and raw G01/G03 frames only."""
    offset=0
    frames=[]
    for sizes in arr['count']:
        block=[]
        for count in sizes:
            block.append({k:v[offset:offset+count] for k,v in arr.items() if k!='count'})
            offset+=count
        frames.append(tab.describe(block,epoch))
    pair=np.repeat(np.arange(len(ds.names)),[len(r['ix']) for r in frames])
    frame=np.repeat(np.arange(len(ds.names)),100)
    pred=np.concatenate([z['a'] for z in frames])
    anchor=np.concatenate([z['ix']+i*100 for i,z in enumerate(frames)])
    peer=np.concatenate([z['b'][z['iy']] for z in frames])
    common,side,summary=[np.concatenate([row[k] for row in frames]) for k in ('common','side','za')]
    weights=np.full((len(pair),4),np.nan)
    prob=np.full(len(pred),np.nan)
    for k,fit in enumerate(models):
        m=fit['model']
        idx=groups[pair]==k
        u=m['mix']
        shared=learn.transform(common[idx],u['x'])@u['coeff']+u['bias']
        weights[idx]=sigmoid(shared[:,None]+learn.transform(side[idx],u['side'])@u['edge_coeff'])
        use=groups[frame]==k
        prob[use]=sigmoid(learn.reg.logit(pred[use,5])+learn.reg.apply(m['rank'],summary[use]))
    require(np.isfinite(prob).all() and np.isfinite(weights).all(),'Incomplete replay')
    geometry=pred[:,1:5].copy()
    geometry[anchor]=runner.coords(pred[anchor],peer,weights)
    g,h=[],[]
    for i,name in enumerate(ds.names):
        ix=slice(100*i,100*i+100)
        direct_rows=[];protected=[]
        for p,y,z in zip(pred[ix],geometry[ix],prob[ix],strict=True):
            head=[int(p[0]),*y.tolist()]
            direct_rows.append([*head,float(z)])
            protected.append([*head,float(p[5] if p[0] in KEEP else z)])
        for result,p in [(g,direct_rows),(h,protected)]:
            result.append(dict(name=name,pred=sorted(p,key=lambda b:-b[5])))
    return g,h


def check():
    meta=read(data.INPUT/'summary.json')
    require(sha(data.INPUT/'features.npz')==meta['sha256'] and
            sha(direct.OUT/'summary.json')==read(direct.OUT/'status.json')['sha256'] and
            sha(runner.RUN/'summary.json')==read(direct.OUT/'summary.json')['source'] and
            list(KEEP)==read(data.prior.H/'posthoc/summary.json')['restored_ids']==[7,11],'Not a locked protocol')
    with np.load(data.INPUT/'features.npz',allow_pickle=False) as f:
        arr={k:f[k] for k in f.files}
    ds,scene,groups=data.verify()
    cases={}
    for ep in (12,8):
        path=runner.RUN/f'e{ep}'
        require(sha(path/'models.json')==read(path/'summary.json')['models_sha256'],'Model changed')
        models=read(path/'models.json')
        for m in models:
            require(set(m['held'])==set(np.asarray(scene)[groups==m['fold']]) and
                    set(m['held']).isdisjoint(m['fit']),'Wrong held-out partition')
        cases[ep]=predict(arr,ds,groups,ep,models)
    # Score only after all predictions are fixed.
    scenes=dict(zip(ds.names,scene))
    truth=labels(ds)
    ids,weights,totals,n,omit=boot.design(scenes,truth)
    calc=lambda rows,s:audit.stat(rows,s,scenes,ids,truth,weights,totals)
    baseline,score=fusion.controls()
    mats={'base':calc(baseline,score)}
    ref=old.alternatives(baseline,load_predictions(old.ROOT,dict(
        snapshot=read(old.ROOT/'epoch_008.json')['snapshot'],
        scores=read(old.ROOT/'epoch_008.json')['validation'])))[0]
    mats['8-matched']=calc(ref,dv.score_predictions(ref,0))
    orig=audit.gt_masks(baseline,truth)
    report=dict(started=now(),posthoc=True,keep=list(KEEP),code=sha(data.v.HERE/'g04_protected.py'),
                direct=sha(direct.OUT/'summary.json'),run=sha(runner.RUN/'summary.json'),
                label_free_replay=True,epochs={},contrasts={})
    for ep,(g,h) in cases.items():
        path=runner.RUN/f'e{ep}'
        cg=read(direct.OUT/'summary.json')['epochs'][str(ep)]
        g0=load_predictions(direct.OUT,cg)
        require(all(Counter(map(tuple,x['pred']))==Counter(map(tuple,y['pred'])) for x,y in zip(g,g0,strict=True)),
                'Direct predictions not reproducible from raw scores')
        require(dv.score_predictions(g,0)==cg['scores'],'G replay')
        before=read(path/'C.json')
        prior=read(path/'E.json')
        e=load_predictions(path,prior)
        score=dv.score_predictions(h,0)
        for get in (lambda s:s,lambda s:s['dual']['v2']):
            for i,r in enumerate(get(score)['per_class']):
                source=before if i in KEEP else cg
                require(get(source['scores'])['per_class'][i]==r,'Class protection changed other classes')
        epoch=read(old.ROOT/f'epoch_{ep:03d}.json')
        det=load_predictions(old.ROOT,dict(scores=epoch['validation'],snapshot=epoch['snapshot']))
        joint=fusion.merge(baseline,det)[0]['joint']
        mats[f'{ep}-joint']=calc(joint,dv.score_predictions(joint,0))
        mats[f'{ep}-E']=calc(e,prior['scores'])
        mats[f'{ep}-G']=calc(g,cg['scores'])
        mats[f'{ep}-H']=calc(h,score)
        counts=audit.overlap(orig,audit.gt_masks(det,truth),audit.gt_masks(joint,truth),audit.gt_masks(h,truth),truth)
        entry=dict(snapshot=save_records(OUT,f'H{ep}',h),scores=score,hits=counts)
        require(load_predictions(OUT,entry)==h,'Archive replay')
        report['epochs'][str(ep)]=entry
        event(OUT,'protected',epoch=ep,official=score['map'],v2=score['dual']['v2']['map'])
    pairs=[('12-H','8-H')]
    for ep in (12,8):
        for partner in ('base','8-matched',f'{ep}-G',f'{ep}-joint',f'{ep}-E'):
            pairs.append((f'{ep}-H',partner))
    for a,b in pairs:
        report['contrasts'][a+' vs '+b]={lab:boot.contrast(mats[a][lab]-mats[b][lab],n,omit)['all'] for lab in truth}
    dump(OUT/'summary.json',dict(**report,finished=now()))
    event(OUT,'completed',sha256=sha(OUT/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    try:
        check()
    except BaseException as exc:
        event(OUT,'failed',error=repr(exc))
        raise
