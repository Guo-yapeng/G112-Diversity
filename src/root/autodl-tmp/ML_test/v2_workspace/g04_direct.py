"""Post-hoc CPU ablation. Same G04 edge fusion, replace score blending by direct held-out quality."""
import os
import numpy as np
import dual_validate as dv
import g02_bootstrap as boot
import g04_features as data
import g04_tables as tab
import g04_fit as learn
import g04_run as runner
import g04_audit as audit
import g03_compare as fusion
from g02_cpu import sigmoid
from t12_views import save_records
from t12_eval import labels,load_predictions
from v2_entry import require,sha
from v2_run import now,read,event,dump

OUT=data.OUT/'direct'


def main():
    require(read(audit.OUT/'status.json')['sha256']==sha(audit.OUT/'summary.json') and
            read(audit.OUT/'summary.json')['run_sha256']==sha(runner.RUN/'summary.json'),'Unverified source')
    arr,ds,scene,groups,truth=tab.read_data()
    base,prior=fusion.controls()
    scene_map=dict(zip(ds.names,scene))
    labs=labels(ds)
    ids,w,totals,n,omit=boot.design(scene_map,labs)
    stat=lambda frames,s:audit.stat(frames,s,scene_map,ids,labs,w,totals)
    ref=stat(base,prior)
    report=dict(code=sha(data.v.HERE/'g04_direct.py'),started=now(),source=sha(runner.RUN/'summary.json'),
                posthoc=True,rule='unblended score model for all 12 classes; same geometry as E',epochs={})
    for ep in (12,8):
        folder=runner.RUN/f'e{ep}'
        require(sha(folder/'models.json')==read(folder/'summary.json')['models_sha256'],'Wrong models')
        models=read(folder/'models.json')
        z=tab.tables(arr,truth,ep)
        score=np.full(len(z['a']),np.nan)
        for m in models:
            mask=groups[z['frame_a']]==m['fold']
            use=np.flatnonzero(mask)
            require(not set(m['held'])&set(m['fit']) and
                    set(np.asarray(scene)[groups==m['fold']])==set(m['held']),'Scene leak')
            raw=learn.reg.logit(z['a'][use,5])
            score[use]=sigmoid(raw+learn.reg.apply(m['model']['rank'],z['za'][use]))
        require(np.isfinite(score).all(),'Missing scores')
        original=read(folder/'E.json')
        edge=load_predictions(folder,read(folder/'C.json'))
        full=load_predictions(folder,original)
        rows=[]
        for i,(a,c,e) in enumerate(zip(base,edge,full,strict=True)):
            idx=100*i+runner.align(a,z['a'][100*i:100*i+100])
            require(sorted(p[:5] for p in c['pred'])==sorted(p[:5] for p in e['pred']),'Geometry changed')
            ranked=[[*p[:5],float(q)] for p,q in zip(c['pred'],score[idx],strict=True)]
            rows.append(dict(name=c['name'],pred=sorted(ranked,key=lambda x:-x[5])))
        s=dv.score_predictions(rows,0)
        g=stat(rows,s)
        orig=stat(full,original['scores'])
        comparisons={}
        for key,baseline in [('E',orig),('base',ref)]:
            comparisons[key]={lab:boot.contrast(g[lab]-baseline[lab],n,omit)['all'] for lab in labs}
        entry=dict(snapshot=save_records(OUT,f'G{ep}',rows),scores=s,contrasts=comparisons)
        require(load_predictions(OUT,entry)==rows,'Post-hoc replay')
        report['epochs'][str(ep)]=entry
        event(OUT,'direct',epoch=ep,official=s['map'],v2=s['dual']['v2']['map'])
    dump(OUT/'summary.json',dict(**report,finished=now()))
    event(OUT,'completed',sha256=sha(OUT/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    try:
        main()
    except BaseException as exc:
        event(OUT,'failed',error=repr(exc))
        raise
