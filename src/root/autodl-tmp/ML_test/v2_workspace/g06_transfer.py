"""G06: fixed G04-H transfer between Fold 0 and Fold 2. Fit final heads only on out-of-fold features."""
from pathlib import Path
import os
from collections import Counter
import numpy as np
import torch
import v2_entry as v
import dual_validate as dv
import g04_tables as tab
import g04_fit as fit
import g04_protected as pro
import g03_review as old
from t12_eval import load_predictions,labels
from t12_views import save_records
from v2_run import read,dump,now,event,identity
from v2_entry import require,sha

ROOT=v.HERE/'full_runs/g06_g09_v2_1218_a'
OUT=ROOT/'G06'
Z=v.HERE/'dual_runs/g04_quality_f0_v2_1218_a'
B=v.HERE/'dual_runs/g04_f2_v2_1218_a'
PIN={0:'f69f87add3bc4c3d87eb5913d40c61473efc01525735ae695086a4addae2c1a3',
     2:'abfc9b69cbb70fad2fc5d3b5f4a9c67f016163bd0ca9792b093050785541d2b3'}


def source(k):
    ds=v.prepared(k,'val')
    train=v.prepared(k,'train')
    scenes=[ds.info[n]['scene_group'] for n in ds.names]
    require(set(scenes).isdisjoint(train.info[n]['scene_group'] for n in train.names),'Detector leak')
    if k==0:
        folder=Z/'inputs'
        info=read(folder/'summary.json')
        require(sha(folder/'summary.json')==read(folder/'status.json')['sha256']
                and info['sha256']==PIN[k] and [x['name'] for x in read(folder/'split.json')]==ds.names,'Fold 0')
        order,views=info['detectors'],info['view_order']
        raw=read(Z/'protected/summary.json')['epochs']
    else:
        summary=read(B/'quality/summary.json')
        require(summary['complete'] and sha(B/'quality/summary.json')==read(B/'summary.json')['scores'],'Fold 2')
        folder=B/'quality'/summary['attempt']
        info=summary['inputs']
        require(info['feature_sha256']==PIN[k] and read(B/'roster.json')['val']==ds.names,'Fold 2')
        order,views=info['order'],info['views']
        raw={str(ep):summary['results'][f'H{ep}'] for ep in (8,12)}
    require(order==['G01','G03-12','G03-08'] and views==['native','flip','small','large'],'Order')
    file=folder/'features.npz'
    require(sha(file)==PIN[k],'Changed features')
    with np.load(file,allow_pickle=False) as fp:
        arr={k:fp[k] for k in fp.files}
    require(arr['count'].shape==(len(ds),3) and (arr['count'][:,0]==100).all(),'Missing candidates')
    truth=[np.loadtxt(v.V2/'labels'/Path(n).with_suffix('.txt'),encoding='utf-8-sig',ndmin=2).reshape(-1,5)
           for n in ds.names]
    require(sum(map(len,truth))=={0:4588,2:4569}[k],'Training labels')
    # The existing G03 controls are read solely for paired comparisons.
    reference={}
    for ep in (8,12):
        where=Z/'protected' if k==0 else folder
        r=raw[str(ep)]
        prior=load_predictions(where,r)
        require([x['name'] for x in prior]==ds.names and dv.score_predictions(prior,k)==r['scores'],'H replay')
        if k==0:
            base,sc=pro.fusion.controls()
            m=read(old.ROOT/f'epoch_{ep:03d}.json')
            det=load_predictions(old.ROOT,dict(scores=m['validation'],snapshot=m['snapshot']))
            control=old.alternatives(base,det)[0]
        else:
            control=load_predictions(folder,summary['results'][f'matched{ep}'])
        reference[ep]=(r['scores'],dv.score_predictions(control,k))
    return ds,scenes,arr,truth,reference


def model(data,ep):
    names=[n for ds,_,_,_,_ in data for n in ds.names]
    scenes=[s for _,ls,_,_,_ in data for s in ls]
    require(len(names)==len(set(names))==len(scenes),'Repeated frame')
    counts=Counter(scenes)
    arr={key:np.concatenate([part[2][key] for part in data]) for key in data[0][2]}
    truth=[y for item in data for y in item[3]]
    z=tab.tables(arr,truth,ep)
    weights=np.array([1/counts[g]**.5 for g in scenes])
    # Entire fitting set, with no test inputs or labels.
    m=fit.learn(z,weights,1,np.zeros(len(names),dtype=int))
    require(m['samples']==100*len(names) and m['matched']>0,'Missing anchors')
    return dict(model=m,epoch=ep,images=len(names),scenes=len(counts),names_sha256=identity(names),
                train_labels='v2',gt=sum(map(len,truth)),features='raw G01 G03-12 G03-8',keep=[7,11])


def apply(ds,arr,m):
    return pro.predict(arr,ds,np.zeros(len(ds.names),dtype=int),m['epoch'],[m])[1]


def execute():
    os.umask(0o077)
    torch.set_num_threads(1)
    ROOT.mkdir()
    OUT.mkdir()
    originals=read(B/'plan.json')['sources']
    require(all(sha(v.HERE/n)==h for n,h in originals.items()),'Locked helper changed')
    dump(OUT/'plan.json',dict(started=now(),sources=originals,script=sha(Path(__file__)),epochs=[8,12],
        primary='H8',rules=fit.PARAM,training='only v2 out-of-fold candidates',features={str(k):p for k,p in PIN.items()},
        transfer='fit one fold, score the other, both directions',production='pooled OOF, no resubstitution scores'))
    event(OUT,'checking')
    data={k:source(k) for k in (0,2)}
    require(set(data[0][1]).isdisjoint(data[2][1]) and sum(len(vv[1]) for vv in data.values())==1333,
            'Across-fold overlap')
    event(OUT,'verified',frames=1333)
    tests={}
    for ep in (8,12):
        for src,tgt in [(0,2),(2,0)]:
            key=f'H{ep}_from{src}_to{tgt}'
            m=model([data[src]],ep)
            path=OUT/(key+'_model.json')
            dump(path,m)
            ds,scenes,arr,_,refs=data[tgt]
            prior,ctrl=refs[ep]
            rows=apply(ds,arr,read(path))
            scores=dv.score_predictions(rows,tgt)
            result=dict(scores=scores,snapshot=save_records(OUT,key,rows),fit=src,target=tgt,epoch=ep,
                        model_sha256=sha(path),delta_pp={})
            require(load_predictions(OUT,result)==rows and scores['pred']==len(ds)*100,'Bad transfer snapshot')
            for name,get in [('official',lambda s:s),('v2',lambda s:s['dual']['v2'])]:
                s=get(scores)
                require(s['gt']==get(ctrl)['gt'] and s['complete_fold'] and not s['invalid_pred']
                        and not s['truncated_pred'],'Incomplete validation')
                result['delta_pp'][name]=dict(vs_matched=100*(s['map']-get(ctrl)['map']),
                        vs_crossfit=100*(s['map']-get(prior)['map']),ap75_vs_matched=100*(s['ap75']-get(ctrl)['ap75']))
            dump(OUT/(key+'.json'),result)
            tests[key]=result
            event(OUT,'scored',arm=key,official=scores['map'],v2=scores['dual']['v2']['map'],
                  delta=result['delta_pp']['official']['vs_matched'])
    heads={}
    for ep in (8,12):
        m=model([data[0],data[2]],ep)
        path=OUT/f'H{ep}_pooled.json'
        dump(path,m)
        require(read(path)==m and (m['images'],m['scenes'],m['gt'])==(1333,577,9157),'Pooled data')
        heads[str(ep)]=dict(file=path.name,sha256=sha(path),images=m['images'],scenes=m['scenes'])
        event(OUT,'pooled',epoch=ep)
    dump(OUT/'summary.json',dict(complete=True,plan=sha(OUT/'plan.json'),transfer=tests,pooled=heads,finished=now()))
    event(OUT,'complete',sha256=sha(OUT/'summary.json'))


if __name__=='__main__':
    execute()
