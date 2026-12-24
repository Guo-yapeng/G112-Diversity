"""CPU-only G25 export. Freeze G24-Large's other ten view sources and all heads."""
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import gc
import os
import sys
import time
import cv2
import torch
import numpy as np
import g25_views as job
from g25_views import e,ROOT,P,IR
from v2_entry import require,sha,HERE
from v2_run import read,dump,event,now,identity

o=e.o
old=e.old
curve=e.curve
q=curve.q


def wait_for(path,limit=900):
    start=time.monotonic()
    while not path.is_file():
        if read(ROOT/'test/status.json')['event']=='failed' or time.monotonic()-start>limit:
            raise RuntimeError('Missing verified view '+path.name)
        time.sleep(2)
    return read(path)


def large_view(folder,key,meta):
    require(meta['images']==1000 and meta['width']==2048 and not meta['flip'],'Wrong test geometry')
    with patch.object(o.export,'DEST',folder):
        return o.export.load(key,dict(views={key:meta}))


def compare_package(replay,original):
    with ZipFile(replay) as a,ZipFile(original) as b:
        require(a.namelist()==b.namelist() and len(b.namelist())==1000,'Package roster changed')
        mismatches=sum(a.read(k)!=b.read(k) for k in b.namelist())
        require(mismatches==0,'Reference text mismatch: '+str(mismatches))
    return dict(original=sha(original),replay=sha(replay),equal_txt=1000)


def main(dest):
    os.umask(0o077)
    dest.mkdir(mode=0o700)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)
    require(not torch.cuda.is_available() and __debug__,'CPU-only export')
    event(dest,'checking')
    sources=job.preflight()
    base,inputs=e.verify()
    test=ROOT/'test'
    meta=read(test/'plan.json')
    require(meta['code']==sources['code'] and meta['rule']==job.RULE and meta['weights']==sources['weights'],'View plan drift')
    require(sha(P/'export/views.json')==read(P/'export/summary.json')['views'],'G24 snapshot list')
    g24=read(P/'export/views.json')['views']['G24_large']
    frozen=read(IR/'views.json')
    with patch.object(o.export,'DEST',IR):
        heads,views=o.assemble(frozen)
    prior=dict(zip(e.mix.VIEWS,views[:4],strict=True))
    tiles={x['name']:o.tile.project(x['tiles']) for x in old.load(IR,'F02_tiles')}
    require(len(tiles)==845 and old.anchor(prior,tiles)==heads[0],'Full base anchor drift')
    with patch.object(o.frames,'unpack',e.g21_ir.unpack),patch.object(o.frames,'DEST',dest):
        memory,digest=o.frames.preload(old.NAMES)
    require(digest==inputs['input_digest']==identity(read(IR/'inputs.json'))==identity(read(test/'inputs.json')),
            'Expected the same 1,000 raw inputs')
    fixed={k:v['snapshot']['sha256'] for k,v in frozen['views'].items() if k!='G07_large'}
    require(len(fixed)==10,'Expected ten immutable sources')
    plan=dict(start=now(),code=sha(Path(__file__)),sources=sources,inputs=digest,recipe=job.RULE,
              heads=base['heads'],frozen=fixed,calibrator=identity(old.HEAD),test_plan=sha(test/'plan.json'),
              control_large=g24,train=False,submitted=False)
    dump(dest/'plan.json',plan)
    exports={}
    details={}
    for arm in ['control',*job.ARMS]:
        if arm=='control':
            big=large_view(P/'export','G24_large',g24)
            large_meta=g24
            tag='Replay-G24-Large'
        else:
            data=wait_for(test/(arm+'_ready.json'))
            require(data['input_digest']==digest,'Input drift')
            large_meta=data['view']
            big=large_view(test,arm+'_large',large_meta)
            tag=job.TAGS[arm]
        event(dest,'features_start',arm=arm)
        joint={**prior,'large':big}
        require(all(joint[k] is prior[k] for k in ('native','flip','small')),'Non-large view changed')
        anchors=old.anchor(joint,tiles)
        arr=o.tables(dest,memory,[anchors,*heads[1:]],[*joint.values(),*views[4:]])
        direct,h12=q.pro.predict(arr,old.DS,np.zeros(1000,int),12,[old.HEAD])
        features=q.make_features(dict(arr=arr,outer_model=old.HEAD),direct,h12,False)
        pred,hashes=curve.variants(curve.MODEL_DIR,features,direct)
        require(hashes==base['heads'],'Ranking models changed')
        result=q.rerank(direct,pred['Curve125'])
        curve.equal_boxes(direct,result)
        if arm=='control':
            replay=dest/'reference'
            replay.mkdir(mode=0o700)
            e.deploy(replay,tag,result,{})
            proof=compare_package(replay/'exports'/tag/'results.zip',P/'export/exports'/job.PREV/'results.zip')
            require(proof['original']==job.OLD,'Wrong G24 reference')
            dump(dest/'replay.json',proof)
            event(dest,'reference_identical',files=proof['equal_txt'])
        else:
            e.deploy(dest,tag,result,exports)
            details[arm]=dict(tag=tag,snapshot=large_meta['snapshot'],counts=arr['count'].sum(0).tolist())
            event(dest,'ready',arm=arm,package=tag,sha256=exports[tag]['sha256'])
        del big,joint,anchors,arr,direct,h12,features,pred,result
        gc.collect()
    final=wait_for(test/'summary.json')
    require(sha(test/'summary.json')==read(test/'status.json')['sha256'] and
            all(final['views'][k]['snapshot']==item['snapshot'] for k,item in details.items()),'Test metadata mismatch')
    require(len(exports)==3 and len({r['sha256'] for r in exports.values()})==3 and
            all(sha(dest/v['file'])==v['sha256'] for v in exports.values()),'Package drift')
    dump(dest/'summary.json',dict(finished=now(),plan=plan,packages=exports,arms=details,reference=proof,
                                  test=sha(test/'summary.json'),training=False,submitted=False))
    event(dest,'complete',sha256=sha(dest/'summary.json'))


if __name__=='__main__':
    folder=ROOT/sys.argv[1]
    try:
        main(folder)
    except BaseException as exc:
        if folder.is_dir() and not (folder/'summary.json').exists():
            event(folder,'error',error=repr(exc))
        raise
