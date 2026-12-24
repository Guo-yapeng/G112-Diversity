"""G04 strict archived replay, scene-paired sensitivity and GT recovery."""
import os
from pathlib import Path
import numpy as np
import g04_features as data
import g04_run as runner
import g04_fit as learn
import g04_tables as tab
import g03_compare as fusion
import g03_review as old
import dual_validate as dv
import t06_hits as hits
import g02_bootstrap as boot
import t12_stats as paired
import v2_entry as v
import v2_metrics as met
from v2_entry import require,sha
from v2_run import read,dump,event,now,identity
from t12_eval import labels,load_predictions

OUT=data.OUT/'audit'


def stat(frames,ref,scenes,ids,labs,weights,totals):
    require([x['name'] for x in frames]==list(scenes),'Unexpected frame order')
    chunks=boot.collect(frames,scenes,ids,labs)
    result={}
    for lab,parts in chunks.items():
        require(dv.digest(labs[lab].items())==ref['dual'][lab+'_labels_sha256'],'Label drift')
        score=ref if lab=='official' else ref['dual']['v2']
        result[lab]=paired.scores(parts,score,weights,totals[lab],test=True)
    return result


def owners(rows,truth):
    # One boolean array per IoU and each distinct ground truth, in original label order.
    p=met._predictions(rows)[0]
    result=np.zeros((len(truth),3),bool)
    for cls in np.unique(truth[:,0]):
        idx=truth[:,0]==cls
        result[idx]=hits._assign(p[p[:,0]==cls],truth[idx])>=0
    return result


def gt_masks(rows,labs):
    return {lab:np.concatenate([owners(r['pred'],np.asarray(gt[r['name']]).reshape(-1,5))
                                for r in rows]) for lab,gt in labs.items()}


def overlap(base,detector,pre,new,labs):
    out={}
    for lab,refs in labs.items():
        gt=np.concatenate([np.asarray(g).reshape(-1,5) for g in refs.values()])
        out[lab]={}
        for j,t in enumerate(('50','75','90')):
            out[lab][t]={}
            for scope,keep in [('all',np.ones(len(gt),bool)),
                               ('small',gt[:,3]*gt[:,4]*1024*576<32**2),
                               ('weak4',np.isin(gt[:,0],(4,7,8,9)))]:
                a,b,p,z=(r[lab][keep,j] for r in (base,detector,pre,new))
                out[lab][t][scope]=dict(gt=len(a),base=int(a.sum()),joint=int(p.sum()),g04=int(z.sum()),
                       added=int((~a&z).sum()),lost=int((a&~z).sum()),unique_g03=int((~a&b).sum()),
                       recovered=int((~a&b&z).sum()),lost_again=int((~a&b&p&~z).sum()),
                       rescued=int((~a&b&~p&z).sum()),new=int((~a&~b&z).sum()))
    return out


def run():
    root=runner.RUN
    job=read(root/'summary.json')
    require(sha(root/'summary.json')==read(root/'status.json')['sha256'] and
            all(sha(v.HERE/n)==h for n,h in job['plan']['code'].items()),'Changed run')
    ds,scene,groups=data.verify()
    scenes=dict(zip(ds.names,scene))
    labs=labels(ds)
    ids,weights,totals,n,omitted=boot.design(scenes,labs)
    last=read(old.OUT/'summary.json')
    require(last['valid']==n and last['seed']==boot.SEED,'Bootstrap differs from G03')
    base,score=fusion.controls()
    mats={'base':stat(base,score,scenes,ids,labs,weights,totals)}
    orig=gt_masks(base,labs)
    report=dict(started=now(),run_sha256=sha(root/'summary.json'),seed=boot.SEED,trials=boot.REPS,valid=n,
                groups=len(ids),omissions=len(omitted),code=sha(v.HERE/'g04_audit.py'),
                inputs=sha(data.INPUT/'summary.json'),hits={},contrasts={},references={})
    arr,_,_,_,truth=tab.read_data()
    for ep in (12,8):
        folder=root/f'e{ep}'
        small=job['results'][str(ep)]
        require(small==read(folder/'summary.json') and small['models_sha256']==sha(folder/'models.json'),'Model archive')
        models=read(folder/'models.json')
        z=tab.tables(arr,truth,ep)
        out={}
        # Replay all individually held-out predictions from the persisted coefficients.
        # Inference below has no access to the training target arrays.
        for k in ['quality','novel','gain','gt','positive']:
            del z[k]
        for fold,m in enumerate(models):
            require(m['fold']==fold and set(m['held'])==set(np.asarray(scene)[groups==fold])
                    and set(m['fit'])==set(np.asarray(scene)[groups!=fold]) and
                    not set(m['held'])&set(m['fit']),'Incorrect scene exclusion')
            for k,(mask,part) in learn.infer(z,m['model'],fold,groups).items():
                if k not in out:
                    out[k]=np.full((len(mask),*part.shape[1:]),np.nan)
                out[k][mask]=part
        require(all(np.isfinite(x).all() for x in out.values()),'Incomplete model replay')
        replay,counts=runner.render(base,z,out)
        require(counts==small['counts'],'Replay count drift')
        epoch=read(old.ROOT/f'epoch_{ep:03d}.json')
        det=load_predictions(old.ROOT,dict(scores=epoch['validation'],snapshot=epoch['snapshot']))
        merged=fusion.merge(base,det)[0]['joint']
        locked=old.alternatives(base,det)[0]
        for name,frames in [('joint',merged),('matched',locked)]:
            s=dv.score_predictions(frames,0)
            require(s['map']==last['history'][str(ep)][name][0][0] and
                    s['dual']['v2']['map']==last['history'][str(ep)][name][1][0],'Different prior scores')
            tag=f'{ep}-{name}'
            mats[tag]=stat(frames,s,scenes,ids,labs,weights,totals)
            report['references'][tag]=[s['map'],s['dual']['v2']['map']]
        b=gt_masks(det,labs)
        j=gt_masks(merged,labs)
        for key,item in small['variants'].items():
            rows=load_predictions(folder,item)
            require(rows==replay[key] and item==read(folder/(key+'.json')),'Prediction replay drift')
            tag=f'{ep}-{key}'
            mats[tag]=stat(rows,item['scores'],scenes,ids,labs,weights,totals)
            report['hits'][tag]=overlap(orig,b,j,gt_masks(rows,labs),labs)
            event(OUT,'replayed',variant=tag)
    pairs=[(k,'base') for k in mats if k!='base']
    for ep in (12,8):
        pairs.extend((f'{ep}-{a}',f'{ep}-{b}') for a,b in [('E','joint'),('E','matched'),
                     ('E','D'),('F','E'),('F','joint'),('D','joint')])
    pairs.extend([('12-E','8-E'),('12-E','8-matched')])
    for a,b in pairs:
        stats={}
        for lab in labs:
            delta=mats[a][lab]-mats[b][lab]
            x=boot.contrast(delta,n,omitted)
            stats[lab]=dict(all=x['all'],weak4=x['weak4'],without_rare=x['without_ball_tricycle'])
        report['contrasts'][a+' vs '+b]=stats
    report['finished']=now()
    dump(OUT/'summary.json',report)
    event(OUT,'completed',sha256=sha(OUT/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    try:
        run()
    except BaseException as exc:
        event(OUT,'failed',error=repr(exc))
        raise
