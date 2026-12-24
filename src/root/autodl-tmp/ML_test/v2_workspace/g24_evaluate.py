"""Reproduce the frozen G19B Curve125, then score held-out G24 branches."""
import argparse
import gc
import os
from pathlib import Path
import cv2
import numpy as np
import torch
import g19b_curve_c as curve
import g16_fusion as fusion
import g24_combine as mix
import t12_views as tv
from t12_eval import load_predictions, labels
from v2_run import read, dump, event, now
from v2_entry import HERE, require, sha, INPUT_HASH

q=curve.q
ref=q.ref
ANCHOR='c65e85235c714b4a3b0cb798d9b4e4022c6fef1382e94eabb6d5450126ac45fd'
PATH=q.RUN/'f0'
BASE='G19B'
FILES=['g24_combine.py','g24_evaluate.py','g16_fusion.py','g19_quality.py','g19b_curve_c.py',
       'g04_protected.py','g04_features.py','g04_audit.py','g02_bootstrap.py','t06_hits.py','dual_validate.py']


def scored(arr,ds,head,expected):
    direct,h12=q.pro.predict(arr,ds,np.zeros(len(ds.names),int),12,[head])
    x=q.make_features(dict(arr=arr,outer_model=head),direct,h12,False)
    scores,digests=curve.variants(PATH,x,direct)
    require(digests==expected,'Curve heads changed')
    rows=q.rerank(direct,scores['Curve125'])
    curve.equal_boxes(direct,rows)
    return rows,direct


def replay(folder,source,meta):
    data=q.r.archives(0)
    ds=data['ds']
    require(len(ds.names)==667 and ds.split=='val' and len(set(data['scenes']))==291,'Split mismatch')
    require(sha(PATH/'summary.json')==meta['folds']['0'],'G19 metadata drift')
    models=read(PATH/'models.json')
    require(models['source']==2 and models['target']==0 and models['labels']=='v2'
            and all(models['models'][k]==h for k,h in source['heads'].items()),'Wrong calibration')
    rows,direct=scored(data['arr'],ds,data['outer_model'],source['heads'])
    arm=ref.save_arm(folder,BASE,rows,0)
    for tag,s in [('Curve125',arm['scores']),('Direct12',curve.dv.score_predictions(direct,0))]:
        t=source['arms'][tag]
        for lab,record in [('official',s),('v2',s['dual']['v2'])]:
            require(all(abs(100*record[key]-value)<1e-8 for key,value in
                        zip(('map','ap50','ap75'),t['metrics'][lab]['m'],strict=True)),'Base metrics changed')
        if tag=='Curve125':
            require(s['dual']['predictions_sha256']==t['pred'],'Control predictions changed')
    return dict(scores=arm['scores'],snapshot=arm['snapshot'],sources=data['sources'])


def main(folder,views,control):
    os.umask(0o077)
    folder.mkdir(mode=0o700)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require(not torch.cuda.is_available() and __debug__,'CPU evaluation expected')
    src=curve.ROOT/'val/f0.json'
    require(sha(src)==ANCHOR,'Fold 0 control changed')
    source=read(src)
    meta=curve.check_source()
    plan=dict(started=now(),code={k:sha(HERE/k) for k in FILES},policy=mix.POLICY,
              source=ANCHOR,heads=source['heads'],v2=INPUT_HASH,test=False,training=False,
              paired_bootstrap=ref.boot.REPS,seed=ref.boot.SEED,fold=0,images=667,scenes=291)
    dump(folder/'plan.json',plan)
    if control is None:
        event(folder,'checking')
        result=replay(folder,source,meta)
        dump(folder/'summary.json',dict(plan=plan,control=result,finished=now()))
        event(folder,'complete',sha256=sha(folder/'summary.json'))
        return
    require(sha(control/'summary.json')==read(control/'status.json')['sha256'],'Invalid control')
    baseline=read(control/'summary.json')
    require(baseline['plan']['source']==ANCHOR and baseline['plan']['heads']==source['heads'],'Control change')
    require(sha(views/'summary.json')==read(views/'status.json')['sha256'],'Bad G24 views')
    first=read(views/'summary.json')
    require(first['plan']['protocol']==mix.POLICY and
            first['plan']['code']['g24_combine.py']==plan['code']['g24_combine.py'],'Protocol changed')
    event(folder,'checking_sources')
    fixed=fusion._check()
    ds=fixed['ds']
    scene={n:ds.info[n]['scene_group'] for n in ds.names}
    labs=labels(ds)
    ids,w,tot,n,omit=ref.boot.design(scene,labs)
    require(n==source['usable_reps'] and len(ids)==291,'Resampling drift')
    base=baseline['control']
    original=load_predictions(control,base)
    stats=ref.audit.stat(original,base['scores'],scene,ids,labs,w,tot)
    anchors=read(fusion.data.prior.G/'summary.json')
    old={k:load_predictions(fusion.data.prior.G,anchors['views'][k]) for k in mix.VIEWS}
    new={k:load_predictions(views,first['views'][k]) for k in mix.VIEWS}
    require(fixed['proof']['model']==base['sources']['outer_model'],'Different calibration')
    arms={BASE:base}
    for tag in mix.ARMS:
        directory=folder/tag
        directory.mkdir(mode=0o700)
        event(folder,'starting',arm=tag)
        joint=mix.combine(tag,old,new)
        four,raw=fusion.anchor(joint,fixed['tiles'])
        stages={k:ref.save_arm(directory,k,rows,0) for k,rows in [('four',four),('tiles',raw)]}
        arr=fusion.extract(directory,ds,[raw,*fixed['peers']],list(joint.values())+fixed['old_views'])
        rows,direct=scored(arr,ds,fixed['model'],source['heads'])
        stages['direct']=ref.save_arm(directory,'direct',direct,0)
        dump(directory/'stages.json',stages)
        arm=ref.save_arm(folder,tag,rows,0)
        current=ref.audit.stat(rows,arm['scores'],scene,ids,labs,w,tot)
        delta={k:ref.boot.contrast(current[k]-stats[k],n,omit) for k in labs}
        hit=ref.hits.compare(original,rows,labs,scene)
        arms[tag]=dict(**arm,delta=delta,hits=hit,stages=sha(directory/'stages.json'))
        dump(folder/(tag+'_paired.json'),arms[tag])
        event(folder,'compared',arm=tag,raw_pp=delta['official']['all']['delta_pp'],v2_pp=delta['v2']['all']['delta_pp'])
        del arr,current,rows,direct,four,raw,joint,stages
        gc.collect()
    require(all(sha(HERE/k)==h for k,h in plan['code'].items()),'Code drift')
    dump(folder/'summary.json',dict(plan=plan,arms=arms,paired_reps=n,proof=fixed['proof'],finished=now(),
         control=sha(control/'summary.json'),views=sha(views/'summary.json')))
    event(folder,'complete',sha256=sha(folder/'summary.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--views',type=Path)
    parser.add_argument('--control',type=Path)
    a=parser.parse_args()
    try:
        main(a.folder,a.views,a.control)
    except BaseException as exc:
        if a.folder.is_dir() and not (a.folder/'summary.json').exists():
            event(a.folder,'failed',error=repr(exc))
        raise
