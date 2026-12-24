"""Replay G13 validation and pool the same v2 out-of-fold training examples for H12."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
import g13_rank as rank
import v2_entry as v
import dual_validate as dv
from v2_entry import require,sha
from v2_run import read,identity
from t12_eval import load_predictions

G13='da6ddf2a596e726b2fc2e1ea1d9ea81b891953b5b0addf2af3c7ddc95d5a1ba3'
NAMES_HASH='2ee74829dedb862e28418a0c9d02a400125e1b06e5070f7ed9ef62e79009cbc3'
TAGS=('final','light')
FOLDS=(0,2)
TOL=1e-12


def verified():
    p=rank.RUN
    require(sha(p/'summary.json')==read(p/'status.json')['sha256']==G13 and
            sha(rank.ref.G06/'summary.json')==rank.ref.BASE_HASH,'G13/G06 archive drift')
    run=read(p/'summary.json')
    require(sha(p/'sources.json')==run['sources'] and
            all(sha(v.HERE/n)==h for n,h in run['plan']['code'].items()),'G13 inputs changed')
    require(rank.KEEP==(7,11) and rank.ARMS['final']==('final',1.)
            and rank.ARMS['light']==('final',.5) and rank.CAP==1.25
            and rank.PENALTY==.008,'Unexpected protocol')
    return run


def archive(k):
    side=rank.archives(k)
    require(side['sources']==read(rank.RUN/'sources.json')[str(k)],'Unexpected feature sources')
    return side


def samples(side,k):
    # Only scene-held-out inner H12 proposals. Outer transfer fields are excluded.
    inside={key:side[key] for key in ('arr','groups','models','inner')}
    x,_,p=rank.matrix(inside,True)
    names=side['ds'].names
    scenes=side['scenes'].tolist()
    require([r['name'] for r in inside['inner']]==names and
            len(p)==len(names)==len(scenes),'Misaligned G13 fit')
    hits=[]
    total=0
    for n,pred in zip(names,p,strict=True):
        gt=np.loadtxt(v.V2/'labels'/Path(n).with_suffix('.txt'),encoding='utf-8-sig',ndmin=2).reshape(-1,5)
        total+=len(gt)
        hits.append(rank.quality(pred,gt))
    require(total=={0:4588,2:4569}[k],'Bad v2 GT count')
    use=~np.isin(p[:,:,0].ravel(),rank.KEEP)
    s=p[:,:,5].ravel()[use]
    freq=Counter(scenes)
    w=np.repeat([1/np.sqrt(freq[g]) for g in scenes],100)[use]*(.1+np.sqrt(s))
    y=np.concatenate(hits)[use]
    stats=dict(fold=k,frames=len(names),scenes=len(freq),gt=total,samples=len(s),
               positive=int(y.any(1).sum()),dimensions=x.shape[1])
    return dict(x=x[use],y=y.mean(1),w=w,s=s,stats=stats,names=names,scenes=scenes)


def fit(parts):
    cats=lambda k:np.concatenate([p[k] for p in parts])
    return rank.lr.fit(cats('x'),cats('y'),cats('w'),rank.PENALTY,offset=rank.lr.logit(cats('s')))


def fit_pooled():
    """Fit the final-geometry residual once across both disjoint sets of inner predictions."""
    ledger=verified()
    items=[samples(archive(k),k) for k in FOLDS]
    names=[n for part in items for n in part['names']]
    scenes={s for part in items for s in part['scenes']}
    counts=[p['stats'] for p in items]
    for k,stats in zip(FOLDS,counts,strict=True):
        expected=ledger['details'][str(2-k)]
        require(all(expected[key]==value for key,value in stats.items() if key!='fold')
                and expected['fit']==k,'Unexpected G13 fit samples')
    summed=lambda key:sum(p[key] for p in counts)
    require(len(set(names))==len(names)==1333 and len(scenes)==summed('scenes')==577
            and summed('gt')==9157 and summed('samples')==130200,'Repeated frame/scene or unexpected total')
    model=fit(items)
    stats=dict(frames=len(names),scenes=len(scenes),gt=summed('gt'),samples=summed('samples'),
               positive=summed('positive'),dimensions=37,by_fold=counts,names_sha256=identity(names),
               G13=G13,labels='v2',training='inner scene-held-out H12 only',protected=list(rank.KEEP))
    return dict(model=model,stats=stats,model_digest=identity(model))


def compare(a,b):
    require([r['name'] for r in a]==[r['name'] for r in b],'Frame order mismatch')
    left,right=[np.asarray([r['pred'] for r in rows],dtype=np.float64) for rows in (a,b)]
    err=float(np.max(np.abs(left-right)))
    require(left.shape==right.shape==(len(a),100,6) and err<=TOL,'Prediction mismatch')
    return err


def predict(arr,h12,quality,pooled):
    """No fitting. Inputs must be unrounded H12 rows, in the original feature order."""
    names=[r['name'] for r in h12]
    n=len(names)
    require(len(set(names))==n and n in (1000,667,666) and all(len(r['pred'])==100 for r in h12),
            'Invalid H12 roster')
    require(quality['epoch']==12 and quality['keep']==list(rank.KEEP)
            and quality['train_labels']=='v2','H12 source')
    require(identity(pooled['model'])==pooled['model_digest'],'Residual coefficients changed')
    if n==1000:
        require(hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest()==NAMES_HASH,'G09 roster')
        require(sha(rank.ref.G06/'summary.json')==rank.ref.BASE_HASH,'G06 drift')
        meta=read(rank.ref.G06/'summary.json')['pooled']['12']
        ck=rank.ref.G06/meta['file']
        require(sha(ck)==meta['sha256'] and quality==read(ck) and pooled['stats']['G13']==G13 and
                pooled['stats']['names_sha256']==quality['names_sha256'] and
                pooled['stats']['samples']==130200,'Expected pooled H12/G13 only')
    count=arr['count']
    require(count.shape==(n,3) and np.issubdtype(count.dtype,np.integer) and
            (count[:,0]==100).all() and (count>=0).all() and (count<=100).all(),'Candidate counts')
    total=int(count.sum())
    require(arr['pred'].shape==(total,6) and arr['views'].shape==(total,8,6) and
            all(len(arr[k])==total and np.isfinite(arr[k]).all() for k in ('pred','views','edge','contrast')),
            'G09 feature layout')
    compare(h12,rank.tr.apply(SimpleNamespace(names=names),arr,quality))
    side=dict(arr=arr,outer=h12,outer_model=quality)
    x,_,p=rank.matrix(side,False)
    require(x.shape==(100*n,37) and p.shape==(n,100,6),'Offset dimensions')
    s=p[:,:,5]
    protect=np.isin(p[:,:,0],rank.KEEP)
    shift=rank.lr.apply(pooled['model'],x).reshape(s.shape).clip(-rank.CAP,rank.CAP)
    result={}
    for tag in TAGS:
        score=rank.lr.sigmoid(rank.lr.logit(s)+rank.ARMS[tag][1]*shift)
        require(np.isfinite(score).all() and ((score>=0)&(score<=1)).all(),'Invalid score')
        frames=[]
        for i,r in enumerate(h12):
            initial=r['pred']
            pred=[list(b) if protect[i,j] else [*b[:5],float(score[i,j])] for j,b in enumerate(initial)]
            pred.sort(key=lambda b:-b[5])
            require(Counter(tuple(b[:5]) for b in pred)==Counter(tuple(b[:5]) for b in initial)
                    and [b for b in pred if b[0] in rank.KEEP]==[b for b in initial if b[0] in rank.KEEP],
                    'Changed geometry, class or protected score')
            frames.append(dict(name=r['name'],pred=pred))
        result[tag]=frames
    return result


def test():
    """Fit each original source independently and replay final and light on the opposite fold."""
    run=verified()
    data={k:archive(k) for k in FOLDS}
    require(set(data[0]['scenes']).isdisjoint(data[2]['scenes']),'Validation scene crossover')
    report={}
    for k in FOLDS:
        root=rank.RUN/f'f{k}'
        require(sha(root/'summary.json')==run['folds'][str(k)] and
                sha(root/'residual.json')==run['details'][str(k)]['sha256'],'Fold archive drift')
        meta=read(root/'summary.json')['arms']
        ref=read(root/'residual.json')
        src,dest=data[2-k],data[k]
        sample=samples(src,2-k)
        model=fit([sample])
        require(ref['fit']==2-k and ref['target']==k and
                all(np.allclose(model[key],ref['models']['final'][key],rtol=0,atol=TOL) for key in model),
                'G13 coefficient mismatch')
        require(dest['outer_model']['names_sha256']==identity(src['ds'].names) and
                dest['outer']==load_predictions(root,meta['H12']),'Wrong transfer')
        state=dict(model=model,model_digest=identity(model),stats=sample['stats'])
        preds=predict(dest['arr'],dest['outer'],dest['outer_model'],state)
        cases={}
        for tag,rows in preds.items():
            expected=load_predictions(root,meta[tag])
            error=compare(rows,expected)
            require(all([b[:5] for b in a['pred']]==[b[:5] for b in bframe['pred']]
                        for a,bframe in zip(rows,expected,strict=True)),'Rank order changed')
            scores=dv.score_predictions(rows,k)
            orig=meta[tag]['scores']
            for r,q in ((scores,orig),(scores['dual']['v2'],orig['dual']['v2'])):
                require(r['map']==q['map'] and r['per_class']==q['per_class'],'G13 dual AP mismatch')
            cases[tag]=dict(exact=rows==expected,max_error=error,official=scores['map'],v2=scores['dual']['v2']['map'])
        report[str(k)]=dict(source=2-k,frames=len(dest['outer']),replay=cases)
    return report


if __name__=='__main__':
    print(test(),flush=True)
