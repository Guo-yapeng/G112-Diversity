"""CPU-only paired review of archived G03 validation predictions. No detector training."""
from pathlib import Path
import json
import os
import numpy as np
import dual_validate as dv
import g03_compare as fusion
import g02_bootstrap as boot
import t12_stats as paired
import t06_hits as hits
import v2_entry as v
import v2_metrics as met
from t12_eval import labels,load_predictions
from v2_entry import sha,require
from v2_run import read,dump,identity,event,now
from t12_views import save_records

ROOT=v.HERE/'dual_runs/g03_frcnn_f0_v2_1218_a'
OUT=ROOT/'review_cpu'
STATUS='183aab2a94fede58984945ae40aa0f0fc06bdb1d9e1dbf92e3ef4d5099543336'


def audit():
    s=read(ROOT/'summary.json')
    t=read(ROOT/'training.json')
    cfg=read(ROOT/'config.json')
    c=s['comparisons']
    require(read(ROOT/'status.json')['event']=='completed' and
            sha(ROOT/'summary.json')==read(ROOT/'status.json')['sha256']==STATUS and
            sha(ROOT/'training.json')==s['training'] and t==read(ROOT/'recheck.json')
            and c==read(ROOT/'comparison/summary.json'),'Incomplete job')
    require(t['signature']==identity(cfg) and t['complete'] and t['epochs']==12 and t['steps']==1008 and
            cfg['train_labels']=='v2' and cfg['fold']==0 and cfg['code']==read(ROOT/'sources.json')
            and all(sha(v.HERE/k)==h for k,h in cfg['code'].items()),'Invalid config')
    require(sha(v.PROJECT/'checkpoints'/cfg['official'])==cfg['weight_sha256'],'Wrong official weight')
    heads={}
    for tag in ('best','last','ema_004','ema_008','ema_012'):
        h=read(ROOT/(tag+'.json'))
        require(h['sha256']==sha(ROOT/(tag+'.pt')) and h['signature']==t['signature']
                and h['tag']==tag and h['job']==ROOT.name and h['step']==84*h['epoch'],'Weight mismatch')
        heads[tag]=h
    epochs=[]
    for i in range(1,13):
        e=read(ROOT/f'epoch_{i:03d}.json')
        require(e['epoch']==i and e['step']==i*84 and e['samples']==1344 and
                e['sampling']==cfg['sampling'][str(i)] and np.isfinite(list(e['losses'].values())).all()
                and ('validation' in e)==(i%4==0),'Epoch audit')
        epochs.append(e)
    winner=max([z for z in epochs if 'validation' in z],key=lambda z:z['validation']['map'])
    require(winner['epoch']==12 and t['matches_logged'] and winner['validation']==t['scores']
            and heads['best']==t['best'] and t['best']['epoch']==12 and heads['last']['step']==1008,
            'Best checkpoint verification')
    import torch
    best=torch.load(ROOT/'best.pt',map_location='cpu',weights_only=True)['ema']
    for tag in ('last','ema_012'):
        ck=torch.load(ROOT/(tag+'.pt'),map_location='cpu',weights_only=True)
        require(best.keys()==ck['ema'].keys() and all(torch.equal(a,ck['ema'][k]) for k,a in best.items()),
                'Unexpected EMA drift')
        del ck
    event(OUT,'weights_verified',step=1008)
    return c,t,heads,epochs


def alternatives(anchor,other):
    # Keep matched coordinates and score adjustment, block new candidates for decomposition.
    # Post-hoc diagnostic: apply just one extra confidence rule with unchanged geometry/counts.
    fixed=[];boost=[]
    for a,b in zip(anchor,other,strict=True):
        matched,_=fusion.pair(a['pred'],b['pred'])
        row1=[];row2=[]
        for i,box in enumerate(a['pred']):
            x=list(box);y=list(box)
            if i in matched:
                z=b['pred'][matched[i]]
                w=fusion.RULE['max_box_weight']*z[-1]
                x[1:5]=[(1-w)*u+w*t for u,t in zip(x[1:5],z[1:5])]
                x[5]+=fusion.RULE['support_boost']*z[5]*x[5]*(1-x[5])
                p=box[5]
                factor=1+z[5]
                y[5]=(factor*p)/(1-p+factor*p)
            row1.append(x)
            row2.append(y)
        for rows,out in ((row1,fixed),(row2,boost)):
            rows.sort(key=lambda p:-p[-1])
            out.append(dict(name=a['name'],pred=rows))
    return fixed,boost


def counts(anchor,other,combined,truth):
    # Assign each GT with the metric's tie-breaking, separately for each candidate list.
    result={}
    for lab,refs in truth.items():
        out={t:{} for t in hits.IOU_KEYS}
        chunks=[]
        for a,b,c in zip(anchor,other,combined,strict=True):
            gt=np.asarray(refs[a['name']],dtype=float).reshape(-1,5)
            ps=[met._predictions(r['pred'])[0] for r in [a,b,c]]
            for cls in np.unique(gt[:,0]):
                z=gt[gt[:,0]==cls]
                masks=[hits._assign(p[p[:,0]==cls],z)>=0 for p in ps]
                chunks.append((z,*masks))
        gt,ha,hb,hc=[np.concatenate(a) for a in zip(*chunks)]
        for j,key in enumerate(hits.IOU_KEYS):
            for name,keep in [('all',np.ones(len(gt),bool)),('small',gt[:,3]*1024*gt[:,4]*576 < 32**2)]:
                a,b,c=(x[keep,j] for x in (ha,hb,hc))
                out[key][name]=dict(gt=len(a),original=int(a.sum()),detector=int(b.sum()),joint=int(c.sum()),
                    extra_available=int((~a&b).sum()),extra_recovered=int((~a&b&c).sum()),
                    new_by_fusion=int((~a&~b&c).sum()),lost=int((a&~c).sum()))
        result[lab]=out
    return result


def main():
    c,t,heads,epochs=audit()
    fusion.self_test()
    ds=v.prepared(0,'val')
    truth=labels(ds)
    groups={n:ds.info[n]['scene_group'] for n in ds.names}
    ids,weights,totals,n,omit=boot.design(groups,truth)
    anchor,base=fusion.controls()
    require(c['base']==base and c['primary']=='joint','Wrong comparison')
    cases={'base':(anchor,base)}
    history={}
    for ep in (4,8,12):
        e=epochs[ep-1]
        rows=load_predictions(ROOT,dict(snapshot=e['snapshot'],scores=e['validation']))
        require(dv.score_predictions(rows,0)==e['validation'],'Validation replay failure')
        variants,stats=fusion.merge(anchor,rows)
        matched,odds=alternatives(anchor,rows)
        variants.update(matched=matched,odds2=odds)
        history[str(ep)]={}
        if ep==12:
            require(rows==load_predictions(ROOT,t) and stats==c['stats'],'Reloaded predictions differ')
            cases['G03']=(rows,t['scores'])
        for name,items in variants.items():
            score=dv.score_predictions(items,0)
            history[str(ep)][name]=[[s[k] for k in dv.KEYS] for s in (score,score['dual']['v2'])]
            if ep==12:
                if name in fusion.ARMS:
                    saved=c['variants'][name]
                    require(items==load_predictions(ROOT/'comparison',saved) and saved['scores']==score,'Changed fusion')
                else:
                    snap=save_records(OUT,name,items)
                    saved=dict(scores=score,snapshot=snap)
                    require(load_predictions(OUT,saved)==items,'Snapshot mismatch')
                    dump(OUT/(name+'.json'),saved)
                cases[name]=(items,score)
        event(OUT,'epoch_replayed',epoch=ep)
    data=counts(anchor,cases['G03'][0],cases['joint'][0],truth)
    for lab,rows in data.items():
        for iou,row in rows.items():
            for scope,r in row.items():
                ref=read(ROOT/'comparison/joint_hits.json')[lab][iou][scope]
                require(r['lost']==ref['a_only'] and r['extra_recovered']+r['new_by_fusion']==ref['b_only']
                        and r['original']==ref['both']+ref['a_only'],'GT assignment mismatch')
    mats={}
    for name,(frames,score) in cases.items():
        require([a['name'] for a in frames]==ds.names,'Different frame order')
        parts=boot.collect(frames,groups,ids,truth)
        mats[name]={}
        for lab,p in parts.items():
            require(dv.digest(truth[lab].items())==score['dual'][lab+'_labels_sha256'],'Label hash mismatch')
            ref=score if lab=='official' else score['dual']['v2']
            mats[name][lab]=paired.scores(p,ref,weights,totals[lab],test=True)
        event(OUT,'resampled',variant=name)
    contrasts={}
    pairs=[(k,'base') for k in cases if k!='base']+[
        ('joint','support'),('joint','matched'),('matched','support'),('odds2','support'),('odds2','joint')]
    for k0,k1 in pairs:
        item={}
        for lab in truth:
            delta=mats[k0][lab]-mats[k1][lab]
            u=boot.contrast(delta,n,omit)['all']
            u.update(leave_out_tricycle=float(delta[0,:11].mean()),per_class=delta[0].tolist())
            item[lab]=u
        contrasts[k0+'-'+k1]=item
    report=dict(sha256=STATUS,finished=now(),verified_weights=heads,epochs=len(epochs),
                exact_replay=True,groups=len(ids),valid=n,trials=boot.REPS,valid_omissions=len(omit),
                seed=boot.SEED,contrasts=contrasts,overlap=data,history=history,
                code={k:sha(v.HERE/k) for k in ['g03_review.py','g02_bootstrap.py','t12_stats.py','t06_hits.py']})
    dump(OUT/'summary.json',report)
    event(OUT,'completed',sha256=sha(OUT/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    try:
        main()
    except BaseException as e:
        event(OUT,'failed',error=repr(e))
        raise
