"""G04 CPU features. Only frozen pre-calibration predictions enter the feature table."""
import os
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import v2_entry as v
import dual_validate as dv
from v2_entry import sha,require
from v2_run import now,read,dump,event,write_atomic
from t12_eval import load_predictions
import g02_cpu as aux
import g01_g02_replay as prior
import g03_compare as fusion
import g03_review as review

OUT=v.HERE/'dual_runs/g04_quality_f0_v2_1218_a'
INPUT=OUT/'inputs'
PREV=review.ROOT
ORDER=['native','flip','small','large']
TAGS=['G01','G03-12','G03-08']


def verify():
    train,ds=v.prepared(0,'train'),v.prepared(0,'val')
    scenes=[ds.info[n]['scene_group'] for n in ds.names]
    groups=aux.grouped_split(scenes)
    require(len(ds.names)==667 and len(set(scenes))==291 and len(train)==1333 and
            set(scenes).isdisjoint(train.info[n]['scene_group'] for n in train.names),'Scene overlap')
    split=read(prior.H/'fold0/split.json')
    models=read(prior.H/'fold0/models.json')
    for name,scene,group,row in zip(ds.names,scenes,groups,split,strict=True):
        require(row==dict(name=name,scene=scene,group=group) and
                scene in models[group]['held_scenes'] and scene not in models[group]['fit_scenes'],
                'Invalid G02 holdout')
    require(sha(PREV/'summary.json')==review.STATUS and
            sha(prior.DEST/'summary.json')==fusion.HASH,'Changed G03 or control')
    locked=read(prior.DEST/'summary.json')['hashes']
    require(all(sha(v.HERE/path)==h for path,h in locked.items()),'Changed G01 archives')
    return ds,scenes,groups


def source(ds):
    ga=read(prior.G/'summary.json')
    tb=read(prior.T/'summary.json')
    require(sha(prior.T/'summary.json')==ga['control_sha256'],'Wrong T08 source')
    def take(p,m):
        rows=load_predictions(p,m)
        require([x['name'] for x in rows]==ds.names,'Frame order')
        return rows
    a=ga['variants']['G01-oldtiles']
    raw=take(prior.G,a)
    require(dv.score_predictions(raw,0,metric=a['scores']['metric'])==a['scores'],'G01 baseline')
    heads=[raw]
    hashes=[a['snapshot']['sha256']]
    for ep in (12,8):
        meta=read(PREV/f'epoch_{ep:03d}.json')
        rows=take(PREV,dict(snapshot=meta['snapshot'],scores=meta['validation']))
        require(dv.score_predictions(rows,0)==meta['validation'],'G03 validation mismatch')
        heads.append(rows)
        hashes.append(meta['snapshot']['sha256'])
    views=[]
    for path,entry in [(prior.G,ga),(prior.T,tb)]:
        for key in ORDER:
            view=entry['views'][key]
            views.append(take(path,view))
            hashes.append(view['snapshot']['sha256'])
    return heads,views,hashes


def feature(image,parts,views):
    pred=np.concatenate(parts)
    require(np.isfinite(pred).all() and (pred[:,3:5]>0).all(),'Bad candidate')
    edge,contrast=aux.edge_signals(image,aux.corners(pred),pred[:,[3,4,3,4]])
    support=[]
    for view in views:
        scores=aux.iou(pred,view)*(pred[:,0,None]==view[None,:,0])
        idx=scores.argmax(1)
        best=scores[np.arange(len(pred)),idx]
        keep=best>=.30
        support.append(np.column_stack((best,view[idx,5]*keep,
                       np.where(keep[:,None],view[idx,1:5],pred[:,1:5]))))
    return dict(pred=pred,edge=edge.astype('f'),contrast=contrast.astype('f'),
                views=np.stack(support,axis=1).astype('f'),
                count=np.asarray(list(map(len,parts)),dtype=np.int64)[None])


def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    INPUT.mkdir()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    event(INPUT,'verifying',pid=os.getpid())
    ds,scenes,groups=verify()
    heads,views,hashes=source(ds)
    full=v.prepared(0,'full')
    index={name:i for i,name in enumerate(full.names)}
    # Native pixels are read only for the held-out detector roster. No GT passed to feature().
    def extract(i):
        name=ds.names[i]
        row=full.get(index[name],width=None,augment_seed=None,weak_depth=0.)
        require(row['channels']==v.CHANNELS and row['image_id']==name,'Wrong image')
        parts=[np.asarray(h[i]['pred'],dtype=np.float64).reshape(-1,6) for h in heads]
        raw=[np.asarray(w[i]['pred'],dtype=np.float64).reshape(-1,6) for w in views]
        return feature(row['image'],parts,raw)
    plan=dict(started=now(),groups=np.bincount(groups).tolist(),scenes=len(set(scenes)),
              v2=v.INPUT_HASH,inputs=hashes,detectors=TAGS,view_order=ORDER,fold=0,
              files={k:sha(v.HERE/k) for k in ['g04_features.py','g02_cpu.py','v2_entry.py',
                     'dual_validate.py','g03_compare.py','g03_review.py','g01_g02_replay.py','t12_eval.py']})
    dump(INPUT/'plan.json',plan)
    dump(INPUT/'split.json',[dict(name=n,scene=s,group=int(k)) for n,s,k in zip(ds.names,scenes,groups)])
    event(INPUT,'verified',images=len(ds.names),scenes=len(set(scenes)),groups=plan['groups'])
    blocks=[]
    with ThreadPoolExecutor(5) as pool:
        for i,x in enumerate(pool.map(extract,range(len(ds.names))),1):
            blocks.append(x)
            if i%100==0 or i==len(ds.names):
                event(INPUT,'pixels',images=i)
    merged={k:np.concatenate([x[k] for x in blocks]) for k in blocks[0]}
    require(all(np.isfinite(x).all() for x in merged.values()) and
            (merged['count'][:,0]==100).all(),'Invalid features')
    target=INPUT/'features.npz'
    write_atomic(target,lambda f:np.savez(f,**merged))
    with np.load(target,allow_pickle=False) as f:
        require(all(np.array_equal(f[k],x) for k,x in merged.items()),'Feature roundtrip')
    dump(INPUT/'summary.json',dict(**plan,finished=now(),sha256=sha(target),
         split_sha256=sha(INPUT/'split.json'),counts=merged['count'].sum(0).tolist()))
    event(INPUT,'completed',sha256=sha(INPUT/'summary.json'))


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        if INPUT.exists() and not (INPUT/'summary.json').exists():
            event(INPUT,'failed',reason=repr(exc))
        raise
