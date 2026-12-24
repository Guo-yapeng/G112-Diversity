"""G19B. Evaluate frozen quality heads on training-set holdouts, then export separately.
No optimization, no detector or calibration fitting and no communication with the platform.
"""
import argparse
from collections import Counter
import gc
import gzip
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import g19_quality as q
import dual_validate as dv
from v2_entry import HERE, sha
from v2_run import read, dump, event, now

G19 = 'eb16d49d4f76a6870b5a6529c3dbc1507940e72e7b0013831703e4edc82a48a2'
G21 = 'c67d437df526d9abd8626be09b28399cf587ec790b537fe3bae20f1fc42112f5'
MODEL_DIR = HERE/'full_runs/g19_export_v2_1218_a'
ROOT = Path(os.environ['G19B'])
HEADS = tuple(f'iou_{t}.txt' for t in range(50,100,5))
TAGS = ('Curve','Direct12','CurveHalf','Curve125','Curve150','High','Low','BallHalf','Mix125')
# Main comparison is the first extrapolation. Opposite IoU weights are diagnostics.
WEIGHTS = {'High':[1]*5+[2]*5, 'Low':[2]*5+[1]*5}


def check_source():
    assert sha(q.RUN/'summary.json') == G19 == read(q.RUN/'status.json')['sha256']
    meta=read(q.RUN/'summary.json')
    assert meta['plan']['code']==sha(HERE/'g19_quality.py')
    assert q.lgb.__version__==meta['plan']['lightgbm']
    return meta


def variants(path,features,direct):
    X,s=features
    assert X.shape==(len(s),185) and np.isfinite(X).all()
    z=q.logit(s)
    evidence=[]
    digests={}
    for tag in HEADS:
        model=q.lgb.Booster(model_file=str(path/tag))
        assert model.num_feature()==185 and model.current_iteration()==68
        digests[tag]=sha(path/tag)
        residual=model.predict(X,raw_score=True,num_threads=5)
        evidence.append(q.sigmoid(z+residual.clip(-3,3)))
    prob=np.column_stack(evidence)
    curve=prob.mean(1)
    delta=q.logit(curve)-z
    out={'Curve':curve, 'Direct12':s, 'CurveHalf':q.sigmoid((q.logit(curve)+z)*.5)}
    for tag,alpha in [('Curve125',1.25),('Curve150',1.5)]:
        out[tag]=q.sigmoid(z+alpha*delta)
    for tag,weight in WEIGHTS.items():
        out[tag]=np.average(prob,axis=1,weights=weight)
    cls=np.array([box[0] for r in direct for box in r['pred']])
    out['BallHalf']=np.where(cls==7,out['CurveHalf'],curve)
    # Post-hoc factorial combination after the first two-fold evaluation.
    out['Mix125']=np.where(cls==7,out['CurveHalf'],out['Curve125'])
    assert tuple(out)==TAGS
    assert all(np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in out.values())
    return out,digests


def equal_boxes(before,after):
    assert len(before)==len(after)
    for left,right in zip(before,after,strict=True):
        assert left['name']==right['name'] and len(right['pred'])==100
        assert Counter(tuple(t[:5]) for t in left['pred'])==Counter(tuple(t[:5]) for t in right['pred'])


def replay_error(a,b):
    """Require identical image, class, box and rank. Only allow float roundoff in scores."""
    equal_boxes(a,b)
    x,y=[np.asarray([row['pred'] for row in rows],float) for rows in (a,b)]
    assert np.array_equal(x[:,:,:5],y[:,:,:5])
    err=float(abs(x[:,:,5]-y[:,:,5]).max())
    assert err<=1.e-12,err
    return err


def fold(k,meta,folder):
    path=q.RUN/f'f{k}'
    assert sha(path/'summary.json')==meta['folds'][str(k)]
    archived=read(path/'summary.json')['arms']
    models=read(path/'models.json')
    assert models['source']==2-k and models['target']==k and models['labels']=='v2'
    data=q.r.archives(k)
    ds=data['ds']
    assert ds.split=='val' and len(ds.names)=={0:667,2:666}[k]
    direct,h12=q.branch(data,False)
    scores,digests=variants(path,q.make_features(data,direct,h12,False),direct)
    assert all(models['models'][key]==v for key,v in digests.items())
    del data,h12
    scenes={name:ds.info[name]['scene_group'] for name in ds.names}
    labs=q.labels(ds)
    ids,w,tot,n,omit=q.ref.boot.design(scenes,labs)
    results={}
    errors={}
    for tag in TAGS:
        rows=q.rerank(direct,scores[tag])
        equal_boxes(direct,rows)
        if tag in archived:
            previous=q.load_predictions(path,archived[tag])
            errors[tag]=replay_error(rows,previous)
            rows=previous
        s=dv.score_predictions(rows,k)
        if tag in archived:
            assert s==archived[tag]['scores'],tag
        stats=q.ref.audit.stat(rows,s,scenes,ids,labs,w,tot)
        if tag=='Curve':
            ref=stats
        arm={}
        for lab,d in [('official',s),('v2',s['dual']['v2'])]:
            assert d['complete_fold'] and d['pred']==100*len(rows)
            assert not d['invalid_pred'] and not d['truncated_pred']
            changes=q.ref.boot.contrast(stats[lab]-ref[lab],n,omit)
            arm[lab]=dict(m=[100*d[t] for t in ('map','ap50','ap75')],
                          ap=[100*c['ap'] for c in d['per_class']],delta=changes)
        results[tag]=dict(metrics=arm,pred=s['dual']['predictions_sha256'])
        event(folder,'evaluated',fold=k,tag=tag,raw=arm['official']['m'][0],v2=arm['v2']['m'][0])
    for lab in labs:
        ap=lambda tag: results[tag]['metrics'][lab]['ap']
        assert all(a==(ap('CurveHalf') if i==7 else ap('Curve125'))[i]
                   for i,a in enumerate(ap('Mix125')))
    return dict(images=len(ds.names),scenes=len(ids),usable_reps=n,heads=digests,replay=errors,arms=results)


def validate():
    meta=check_source()
    folder=ROOT/'val'
    folder.mkdir(mode=0o700,parents=True)
    plan=dict(started=now(),code=sha(Path(__file__)),source=G19,primary='Curve125 vs Curve',
              arms=TAGS,weights=WEIGHTS,folds=[0,2],labels='dual-v2-1',test=False,training=False,
              post_hoc=['BallHalf','Mix125'],initial_run='07cce6c67626b11d5711a5e59e226065c92c9c74d28c772a9bbcf53f0dfdbb8b')
    dump(folder/'plan.json',plan)
    event(folder,'start')
    results={}
    for k in (0,2):
        results[str(k)]=fold(k,meta,folder)
        dump(folder/f'f{k}.json',results[str(k)])
        gc.collect()
    dump(folder/'summary.json',dict(finished=now(),plan=plan,folds=results))
    event(folder,'complete',sha256=sha(folder/'summary.json'))

def table(source,ds,head):
    assert sha(source/'tables.npz')==read(source/'features.json')['features']
    with np.load(source/'tables.npz',allow_pickle=False) as f:
        arr={k:f[k] for k in f.files}
    assert arr['count'].shape==(1000,3) and (arr['count'][:,0]==100).all()
    direct,h=q.pro.predict(arr,ds,np.zeros(1000,int),12,[head])
    x=q.make_features(dict(arr=arr,outer_model=head),direct,h,False)
    return direct,variants(MODEL_DIR,x,direct)


def replay(ds,head,old):
    # Reproduce archived G19 per-image payloads to check that frozen heads are correct.
    from earlier_v2_exports import pack
    controls=ROOT/'controls'
    controls.mkdir(mode=0o700)
    largest=0.
    direct,(prob,digest)=table(old,ds,head)
    for tag in ['Curve','CurveHalf']:
        pred=q.rerank(direct,prob[tag])
        pack(controls,tag,pred)
        with zipfile.ZipFile(MODEL_DIR/'exports'/('G19-'+tag)/'results.zip') as z, \
             zipfile.ZipFile(controls/'exports'/tag/'results.zip') as replica:
            assert len(z.namelist())==len(pred)
            for row in pred:
                actual=replica.read(Path(row['name']).stem+'.txt')
                archived=z.read(Path(row['name']).stem+'.txt')
                if actual!=archived:
                    a,b=[np.fromstring(v.decode('ascii'),sep=' ').reshape(100,6)
                         for v in (actual,archived)]
                    assert np.array_equal(a[:,:5],b[:,:5])
                    largest=max(largest,float(abs(a[:,5]-b[:,5]).max()))
                    assert largest<=1e-12
    return digest,largest


def export(tags):
    from earlier_v2_exports import DS, HEAD, REFERENCE, pack
    from g09_infer import formatted
    check_source()
    val=ROOT/'val'
    assert sha(val/'summary.json')==read(val/'status.json')['sha256']
    assert read(val/'summary.json')['plan']['code']==sha(Path(__file__))
    assert set(tags).issubset(set(TAGS)-{'Direct12'}) and len(set(tags))==len(tags)
    assert read(MODEL_DIR/'status.json')['event']=='complete'
    src=read(MODEL_DIR/'sources.json')
    assert src['validation']==G19 and src['labels']=='v2' and src['frames']==1333
    assert src['derived']==sha(REFERENCE/'features.json') and src['code']==sha(HERE/'g19_export.py')
    ir=Path(os.environ['IR'])
    assert sha(ir/'summary.json')==read(ir/'status.json')['sha256']==G21
    receipt=read(ir/'summary.json')
    assert sha(ir/'features.json')==receipt['features'] and sha(ir/'plan.json')==receipt['plan']
    assert read(ir/'plan.json')['G06']==q.identity(HEAD)
    out=ROOT/os.getenv('G19B_EXPORT','export')
    out.mkdir(mode=0o700)
    event(out,'started',arms=tags,training=False)
    old_digests,err=replay(DS,HEAD,REFERENCE)
    event(out,'replayed',views=2,images=1000)
    gc.collect()
    direct,(prob,digest)=table(ir,DS,HEAD)
    assert old_digests==digest
    snap=receipt['packages']['G21-IR-Direct12']['snapshot']
    assert sha(ir/snap['file'])==snap['sha256']
    with gzip.open(ir/snap['file'],'rt') as f:
        corrected_error=replay_error(direct,json.load(f))
    packages={}
    for tag in tags:
        name='G19B-IR-'+tag
        rows=q.rerank(direct,prob[tag])
        equal_boxes(direct,rows)
        serialized,clipped=formatted(rows,DS.names)
        pack(out,name,serialized)
        path=out/'exports'/name/'results.zip'
        packages[name]=dict(sha256=sha(path),size=path.stat().st_size,images=len(rows),arm=tag,edge_rounding=clipped)
    dump(out/'summary.json',dict(finished=now(),code=sha(Path(__file__)),source=G19,ir=G21,
        validation=sha(val/'summary.json'),heads=digest,packages=packages,replayed=True,submitted=False,
        old_max_score_error=err,ir_max_score_error=corrected_error))
    event(out,'complete',sha256=sha(out/'summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--export',nargs='+',choices=TAGS)
    args=p.parse_args()
    os.umask(0o077)
    q.torch.set_num_threads(1)
    assert not q.torch.cuda.is_available() and __debug__
    if args.export:
        export(args.export)
    else:
        validate()
