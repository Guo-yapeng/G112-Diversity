"""G04: frozen candidates, group-held-out lightweight models, v2-only fits and dual scoring."""
from collections import defaultdict,deque
import os
import time
import numpy as np
import dual_validate as dv
import g04_tables as tab
import g04_fit as learn
import g04_features as data
import g03_compare as fusion
from g02_cpu import logit,sigmoid,corners
from v2_run import read,dump,now,event,identity
from t12_views import save_records
from t12_eval import load_predictions
import v2_entry as v
from v2_entry import sha,require

ROOT=data.OUT
RUN=ROOT/'crossfit'
ARMS={'A':'select','B':'box_weight','C':'edge_weights','D':'rank_only','E':'edge_and_rank','F':'edge_rank_and_extras'}
PRIMARY='E'
FILES=['g04_run.py','g04_fit.py','g04_tables.py','g04_features.py','g02_cpu.py',
       'g03_compare.py','dual_validate.py','v2_metrics.py','v2_entry.py','t12_views.py','t12_eval.py']


def align(frame,raw):
    # The calibrated scores are an inference-only fallback. Resolve reordering by exact box identity.
    lookup=defaultdict(deque)
    for i,row in enumerate(raw):
        lookup[tuple(row[:5])].append(i)
    order=[]
    for row in frame['pred']:
        key=tuple(row[:5])
        require(bool(lookup[key]),'Calibrated anchor differs from raw geometry')
        order.append(lookup[key].popleft())
    require(len(order)==len(raw)==100 and sorted(order)==list(range(100)),'Not a permutation')
    return np.asarray(order)


def coords(a,b,w):
    left,right=corners(a),corners(b)
    x=left+w*(right-left)
    y=np.c_[(x[:,:2]+x[:,2:])*.5,x[:,2:]-x[:,:2]]
    require(np.isfinite(y).all() and (y[:,2:]>0).all() and (y<=1).all() and (y>=0).all(),
            'Invalid blended boxes')
    return y


def render(inputs,z,est):
    a=z['a']
    pair=z['id_a']
    b=z['other']
    arr=a[:,1:5]
    boxes={}
    for mode in ('choose','blend','edge'):
        val=arr.copy()
        if mode=='choose':
            keep=est[mode].astype(bool)
            val[pair[keep]]=b[keep,1:5]
        else:
            w=est[mode]
            val[pair]=coords(a[pair],b,w[:,None] if w.ndim==1 else w)
        boxes[mode]=val
    result={k:[] for k in ARMS}
    count=dict(pairs=len(pair),selected=int(est['choose'].sum()),whole_mean=float(est['blend'].mean()),
               edge_mean=float(est['edge'].mean()),extra_candidates=len(est['extra']),extra_kept=0)
    alphas=learn.PARAM
    novel=np.column_stack((z['unmatched'][:,:5],est['extra']))
    for i,row in enumerate(inputs):
        start=100*i
        at=start+align(row,a[start:start+100])
        labels=a[at,0].astype(int)
        before=np.asarray([p[5] for p in row['pred']])
        raw=logit(before)
        shift=(est['rank'][at]-raw).clip(-alphas['shift_limit'],alphas['shift_limit'])
        strength=np.where(np.isin(labels,[7,11]),alphas['rare_rank_alpha'],alphas['rank_alpha'])
        score=sigmoid(raw+strength*shift)
        for k,key in zip(ARMS,('choose','blend','edge',None,'edge','edge'),strict=True):
            geom=(arr if key is None else boxes[key])[at]
            prob=score if k in ('D','E','F') else before
            samples=[[int(c),*xy,float(s)] for c,xy,s in zip(labels,geom.tolist(),prob,strict=True)]
            if k=='F':
                more=novel[z['frame_extra']==i]
                more=more[more[:,5]>=alphas['extra_floor']]
                extension=[[int(p[0]),*p[1:]] for p in more.tolist()]
                kept=sorted(enumerate(samples+extension),key=lambda x:-x[1][5])[:100]
                count['extra_kept']+=sum(j>=100 for j,_ in kept)
                samples=[p for j,p in kept]
            elif k in ('D','E'):
                samples.sort(key=lambda p:-p[5])
            else:
                require([(p[0],p[5]) for p in samples]==[(p[0],p[5]) for p in row['pred']],'Changed score')
            require(len(samples)==100,'Candidate budget')
            result[k].append(dict(name=row['name'],pred=samples))
    return result,count


def run():
    started=time.monotonic()
    code={f:sha(v.HERE/f) for f in FILES}
    event(RUN,'checking',pid=os.getpid())
    p=dict(started=now(),fold=0,primary_epoch=12,repeat_epoch=8,primary=PRIMARY,arms=ARMS,
           labels='fit on v2 only, evaluate official and v2',params=learn.PARAM,calibrated_scores='after fit only',
           rule=dict(min_iou=tab.PAIR,min_extra_score=tab.MIN_EXTRA,topk=100),
           input_digest=sha(data.INPUT/'summary.json'),code=code,controls=['G01-oldtiles-D','G03 joint','G03 matched 8'])
    dump(RUN/'plan.json',p)
    arrays,ds,scenes,groups,truth=tab.read_data()
    listed=read(data.INPUT/'summary.json')['inputs']
    require(listed[0]==read(data.prior.G/'summary.json')['variants']['G01-oldtiles']['snapshot']['sha256'],'Wrong anchor')
    anchor,base=fusion.controls()
    require([r['name'] for r in anchor]==ds.names and base['dual']['v2_labels_sha256']==dv.digest(zip(ds.names,truth_list(truth))),
            'Wrong G04 roster or labels')
    require(base==read(data.PREV/'comparison/summary.json')['base'],'Baseline score drift')
    event(RUN,'anchor_verified',images=len(anchor),official=base['map'],v2=base['dual']['v2']['map'])
    summary={}
    for epoch in (12,8):
        folder=RUN/f'e{epoch}'
        folder.mkdir(exist_ok=False)
        z=tab.tables(arrays,truth,epoch)
        event(RUN,'fitting',epoch=epoch,pairs=len(z['ix']),positive=int(z['positive'].sum()))
        outputs,models=learn.crossfit(z,groups,scenes)
        dump(folder/'models.json',models)
        require(identity(read(folder/'models.json'))==identity(models),'Model persistence')
        if epoch==12:
            require(identity(models) in (ROOT/'holdout_check.log').read_text(),'Model reproducibility')
        event(RUN,'fitted',epoch=epoch,model_sha256=sha(folder/'models.json'),holdout_test=True)
        variants,counts=render(anchor,z,outputs)
        mini=dict(counts=counts,models_sha256=sha(folder/'models.json'),variants={})
        for name,rows in variants.items():
            scores=dv.score_predictions(rows,0)
            snap=save_records(folder,name,rows)
            entry=dict(scores=scores,snapshot=snap)
            require(load_predictions(folder,entry)==rows,'Archive drift')
            require(all(scores['dual'][k]==base['dual'][k] for k in ('official_labels_sha256','v2_labels_sha256','names_sha256')),
                    'Label source drift')
            require(scores['pred']==66700,'Wrong prediction count')
            delta={}
            for label,sc,ref in [('official',scores,base),('v2',scores['dual']['v2'],base['dual']['v2'])]:
                delta[label]={k:100*(sc[k]-ref[k]) for k in dv.KEYS}
                delta[label]['classes']={x['name']:100*(x['ap']-y['ap']) for x,y in zip(sc['per_class'],ref['per_class'])}
            entry['delta_pp']=delta
            dump(folder/(name+'.json'),entry)
            mini['variants'][name]=entry
            event(RUN,'scored',epoch=epoch,arm=name,official=scores['map'],v2=scores['dual']['v2']['map'],
                  ap75=scores['ap75'],delta_pp=delta['official']['map'])
        dump(folder/'summary.json',mini)
        summary[str(epoch)]=mini
        del variants,outputs,z
    require(all(sha(v.HERE/k)==digest for k,digest in code.items()),'Sources changed')
    dump(RUN/'summary.json',dict(plan=p,baseline=base,results=summary,finished=now(),seconds=time.monotonic()-started))
    event(RUN,'completed',sha256=sha(RUN/'summary.json'))


def truth_list(y):
    return [x.tolist() for x in y]


if __name__=='__main__':
    os.umask(0o077)
    RUN.mkdir(exist_ok=False)
    try:
        run()
    except BaseException as e:
        event(RUN,'failed',error=repr(e))
        raise
