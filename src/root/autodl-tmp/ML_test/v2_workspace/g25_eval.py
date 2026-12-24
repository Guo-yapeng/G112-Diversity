"""Fold 0 counterfactual 2048px view replacements, frozen quality heads."""
import gc
import os
import sys
from pathlib import Path
import cv2
import torch
import g24_evaluate as old
import g25_views as job
from v2_entry import HERE,require,sha
from v2_run import read,dump,event,now
from t12_eval import labels,load_predictions

P=job.P
ref=old.ref
f=old.fusion
A_REF='59a8f6ef0aa0a8c0e9c348791e4ff69daeb48a12b5d16bc5c43483b8477c2f7c'


def run(folder):
    os.umask(0o077)
    folder.mkdir(mode=0o700)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)
    require(not torch.cuda.is_available() and __debug__,'CPU only')
    event(folder,'preflight')
    sources=job.preflight()
    vdir=job.ROOT/'validation'
    require(sha(vdir/'summary.json')==read(vdir/'status.json')['sha256'],'B incomplete')
    require(sha(job.S03/'views.json')==A_REF==read(job.S03/'status.json')['sha256'],'S03 drift')
    va=read(job.S03/'views.json')
    vb=read(vdir/'summary.json')
    require(va['plan']['checkpoint']['sha256']==sources['weights']['L70'] and
            va['plan']['data']==job.RULE['v2'] and not va['plan']['tf32'] and va['plan']['precision']=='FP32'
            and va['plan']['fold']==0 and vb['plan']['weights']==sources['weights'] and
            vb['plan']['code']==sources['code'],'View provenance')
    control=read(P/'paired/summary.json')
    require(sha(P/'views/summary.json')==control['views'] and sha(P/'control/summary.json')==control['control']
            and all(sha(HERE/k)==h for k,h in control['plan']['code'].items()),'G24 behavior changed')
    meta=old.curve.check_source()
    require(sha(old.PATH/'summary.json')==meta['folds']['0'],'Frozen quality head changed')
    fixed=f._check()
    ds=fixed['ds']
    scene={n:ds.info[n]['scene_group'] for n in ds.names}
    labs=labels(ds)
    ids,w,tot,n,omit=ref.boot.design(scene,labs)
    require(len(ids)==291 and n==control['paired_reps']==394,'Scene design drift')
    anchor=read(f.data.prior.G/'summary.json')['views']
    common={k:load_predictions(f.data.prior.G,anchor[k]) for k in ('native','flip','small')}
    variants={'control':(P/'views',read(P/'views/summary.json')['views']['large']),
              'A':(job.S03,va['views']['large']),'B':(vdir,vb['views']['B']),
              'C':(f.data.prior.G,anchor['large'])}
    plan=dict(sources=sources,code=sha(Path(__file__)),reference=job.PREV,protocol=job.RULE,
              b=sha(vdir/'summary.json'),a=A_REF,g24=control['views'],heads=control['plan']['heads'],
              fixed={k:anchor[k]['snapshot']['sha256'] for k in common},paired_reps=n,
              bootstrap=ref.boot.REPS,seed=ref.boot.SEED,images=len(ds.names),scenes=len(ids),
              label_hashes={lab:control['arms']['Large']['scores']['dual'][lab+'_labels_sha256'] for lab in labs})
    dump(folder/'plan.json',plan)
    arms={}
    for tag,(path,record) in variants.items():
        require((record['width'],record['height'],record['flip'],record['batch'])==(2048,1152,False,8),'Resolution drift')
        event(folder,'computing',arm=tag)
        sub=folder/tag
        sub.mkdir(mode=0o700)
        large=load_predictions(path,record)
        require([r['name'] for r in large]==ds.names,'View order')
        job.tv.check_scores(record['scores'],job.tv.load_reference()['scores'])
        joint={**common,'large':large}
        four,raw=f.anchor(joint,fixed['tiles'])
        arr=f.extract(sub,ds,[raw,*fixed['peers']],list(joint.values())+fixed['old_views'])
        rows,direct=old.scored(arr,ds,fixed['model'],plan['heads'])
        arm=ref.save_arm(folder,tag,rows,0)
        s=arm['scores']
        if tag in ('control','C'):
            prior=control['arms']['Large' if tag=='control' else 'G19B']
            refpath=P/('paired' if tag=='control' else 'control')
            expected=load_predictions(refpath,prior)
            error=old.curve.replay_error(rows,expected)
            require(s==prior['scores'] and error==0,'Historical control not identical')
            event(folder,'exact_replay',arm=tag,images=len(rows))
        stats=ref.audit.stat(rows,s,scene,ids,labs,w,tot)
        if tag=='control':
            reference=stats
            baseline=rows
        delta={lab:ref.boot.contrast(stats[lab]-reference[lab],n,omit) for lab in labs}
        hit=ref.hits.compare(baseline,rows,labs,scene)
        arms[tag]=dict(**arm,delta=delta,hits=hit,large=record,
                       four=old.curve.dv.score_predictions(four,0),
                       tiles=old.curve.dv.score_predictions(raw,0),
                       direct=old.curve.dv.score_predictions(direct,0))
        dump(folder/(tag+'_stats.json'),arms[tag])
        event(folder,'finished_arm',arm=tag,official=100*s['map'],v2=100*s['dual']['v2']['map'],
              delta=delta['official']['all']['delta_pp'])
        del rows,arr,large,direct,raw,four,joint
        gc.collect()
    require(all(sha(HERE/k)==h for k,h in control['plan']['code'].items()),'End drift')
    dump(folder/'summary.json',dict(plan=plan,finished=now(),arms=arms,training=False,test=False,
                                   replay=['control','C'],exact=True))
    event(folder,'complete',sha256=sha(folder/'summary.json'))


if __name__=='__main__':
    folder=job.ROOT/sys.argv[1]
    try:
        run(folder)
    except BaseException as exc:
        if folder.is_dir() and not (folder/'summary.json').exists():
            event(folder,'error',error=repr(exc))
        raise
