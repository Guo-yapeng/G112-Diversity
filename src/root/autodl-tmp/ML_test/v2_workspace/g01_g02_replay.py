"""Frozen G02-D score calibration on G01 Fold 0 validation predictions only."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import os
import cv2
import numpy as np
import dual_validate as dv
import g02_cpu as cpu
from g02_rare import KEEP
from t12_views import save_records
from t12_eval import load_predictions
import v2_entry as v
from v2_entry import require, sha
from v2_run import now, read, dump, event

ROOT=v.HERE/'dual_runs'
TRAIN=ROOT/'g01_v2_f0_1218_a'
G=TRAIN/'comparison'
H=ROOT/'g02_t10c_v2_1218_a'
T=ROOT/cpu.SOURCES[0]
BASE='T10-C'
ARMS=(BASE,'G01-four','G01-oldtiles','G01-all','G01-tiles')
DEST=ROOT/'g01_g02_replay_f0_1218_a'


def run(dest):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    v.torch.set_num_threads(1)
    paths=[G/'summary.json',H/'fold0/models.json',H/'fold0/split.json']
    hashes=[sha(p) for p in paths]
    require(hashes==['064a086633f5b9d5c830893380cf87ab691cfb97b0dddd58bd043653f551529e',
                     '01732bc2e8f6186c4865ee9cabf2c224fde7806ec27d65ec72023952ddc174cb',
                     '6733eac5afc36afa4f8aad271464140a0e5bad63dd96a94bd696dcda8dfb66cf'],'Sources changed')
    report,models,split=[read(p) for p in paths]
    plan=read(H/'plan.json')
    cfg=read(H/'posthoc/summary.json')
    require(report['control_sha256']==sha(T/'summary.json') and report['replayed'] and
            cfg['restored_ids']==list(KEEP) and sha(v.HERE/'g02_rare.py')==cfg['code_sha256'] and
            all(sha(v.HERE/k)==h for k,h in plan['code_sha256'].items()) and
            cpu.CONFIG==plan['config'],'Mismatch in fixed control, rules or features')
    ds=v.prepared(0,'val')
    train=v.prepared(0,'train')
    scenes=[ds.info[n]['scene_group'] for n in ds.names]
    require(set(scenes).isdisjoint(train.info[n]['scene_group'] for n in train.names),'Detector overlap')
    groups=cpu.grouped_split(scenes)
    for name,scene,k,item in zip(ds.names,scenes,groups,split,strict=True):
        m=models[k]
        require(item==dict(name=name,scene=scene,group=k) and k==m['group'] and
                scene in m['held_scenes'] and scene not in m['fit_scenes'],'G02 holdout mismatch')
    details=dict(started=now(),arms=list(ARMS),fold=0,refit=False,keep=list(KEEP),
                 code=sha(v.HERE/'g01_g02_replay.py'),hashes=dict(zip(map(str,paths),hashes)),
                 images=len(ds.names),scenes=len(set(scenes)),group_sizes=np.bincount(groups).tolist())
    dump(dest/'plan.json',details)
    def load(directory,meta):
        rows=load_predictions(directory,meta)
        require([r['name'] for r in rows]==ds.names,'Wrong validation roster')
        return rows
    views={d:[load(d,src['views'][k]) for k in cpu.VIEW_KEYS]
           for d,src in [(T,read(T/'summary.json')),(G,report)]}
    inputs={key:load(T if key==BASE else G,report['variants'][key]) for key in ARMS}
    reference=read(H/'posthoc/fold0.json')
    prior=load(H/'posthoc',reference)
    event(dest,'anchors_verified',fold=0,images=len(ds.names))

    def one(i):
        # Image pixels only. Labels never enter the confidence transform.
        frame=ds.get(i,width=None,augment_seed=None,weak_depth=0.)
        require(frame['image_id']==ds.names[i] and frame['channels']==v.CHANNELS,'Native pixels')
        m=models[groups[i]]
        result={}
        for key in ARMS:
            orig=inputs[key][i]['pred']
            p,bad,extra=cpu._predictions(orig)
            require(not bad and not extra and p.tolist()==orig,'Invalid anchor')
            directory=T if key in (BASE,'G01-tiles') else G
            side,q=cpu.features(frame['image'],p,[vv[i]['pred'] for vv in views[directory]])
            _,scores=cpu.refine(p,side,q,m)
            rows=[b for b in orig if b[0] in KEEP]
            rows.extend([*b[:5],float(s)] for b,s in zip(orig,scores,strict=True) if b[0] not in KEEP)
            rows.sort(key=lambda b:-b[5])
            require(Counter(tuple(x[:5]) for x in rows)==Counter(tuple(x[:5]) for x in orig),'Box change')
            if key==BASE:
                require(np.allclose(rows,prior[i]['pred'],atol=1e-12,rtol=0),'Failed frozen G02-D replay')
            result[key]=dict(name=ds.names[i],pred=rows)
        return result

    out={k:[] for k in ARMS}
    with ThreadPoolExecutor(5) as pool:
        for i,parts in enumerate(pool.map(one,range(len(ds.names))),1):
            for k in ARMS:
                out[k].append(parts[k])
            if i%100==0 or i==len(ds.names):
                event(dest,'applied',images=i)
    result={}
    for k,rows in out.items():
        s=dv.score_predictions(rows,0)
        anchor=report['variants'][k]['scores']
        for a,b in ((s,anchor),(s['dual']['v2'],anchor['dual']['v2'])):
            require(all(a['per_class'][i]==b['per_class'][i] for i in KEEP),'Protected class drift')
        if k==BASE:
            for a,b in ((s,reference['scores']),(s['dual']['v2'],reference['scores']['dual']['v2'])):
                require(a['per_class']==b['per_class'],'G02-D replay drift')
        entry=dict(scores=s,snapshot=save_records(dest,k+'-D',rows))
        require(load_predictions(dest,entry)==rows,'Prediction digest')
        result[k+'-D']=entry
        dump(dest/(k+'-D.json'),entry)
        event(dest,'scored',arm=k,official=s['map'],v2=s['dual']['v2']['map'])
    dump(dest/'summary.json',dict(**details,results=result,finished=now()))
    event(dest,'completed',sha256=sha(dest/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    DEST.mkdir(exist_ok=False)
    try:
        run(DEST)
    except BaseException as e:
        event(DEST,'failed',reason=repr(e))
        raise
