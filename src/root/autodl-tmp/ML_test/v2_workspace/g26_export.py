"""Reproduce the exact G25-A text predictions, then export the three G26 arms."""
import gc
import os
import sys
import time
from unittest.mock import patch
import numpy as np
import cv2
import torch
import g26 as g
from g25_export import large_view,compare_package
from v2_entry import require,sha,HERE
from v2_run import identity,read,dump,event,now

e=g.prev.e
o=e.o
old=e.old
curve=e.curve
q=curve.q
IR=g.prev.IR


def main(dest):
    os.umask(0o077)
    dest.mkdir(mode=0o700)
    require(not torch.cuda.is_available() and __debug__,'CPU export only')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    event(dest,'checking')
    src=g.preflight()
    reference=read(g.PREV/'export/summary.json')
    old_test=read(g.PREV/'test/summary.json')
    base,inputs=e.verify()
    frozen=read(IR/'views.json')
    require(base['heads']==reference['plan']['heads'] and identity(old.HEAD)==reference['plan']['calibrator']
            and all(frozen['views'][k]['snapshot']['sha256']==h for k,h in reference['plan']['frozen'].items()),
            'Changed G25 ranking or source')
    with patch.object(o.export,'DEST',IR):
        heads,views=o.assemble(frozen)
    prior=dict(zip(e.mix.VIEWS,views[:4],strict=True))
    tiles={x['name']:o.tile.project(x['tiles']) for x in old.load(IR,'F02_tiles')}
    require(len(tiles)==845 and old.anchor(prior,tiles)==heads[0],'G21 anchor drift')
    large=old_test['views']['A']
    require(large['snapshot']==reference['arms']['A']['snapshot'],'Unverified G25-A large')
    prior['large']=large_view(g.PREV/'test','A_large',large)
    test=g.ROOT/'test'
    with patch.object(o.frames,'unpack',e.g21_ir.unpack),patch.object(o.frames,'DEST',dest):
        memory,digest=o.frames.preload(old.NAMES)
    require(digest==inputs['input_digest']==identity(read(IR/'inputs.json'))==identity(read(test/'inputs.json'))
            ==reference['plan']['inputs'],'Input mismatch')
    for _ in range(600):
        if (test/'summary.json').exists() and read(test/'status.json')['event']=='complete':
            break
        require(read(test/'status.json')['event']!='failed','Failed F01 inference')
        time.sleep(1)
    complete=g.checked(test,read(test/'status.json')['sha256'])
    require(complete['plan']['checkpoint']['sha256']==g.F01 and complete['plan']['inputs']==digest
            and complete['plan']['rule']==g.RULE and complete['plan']['code']==src['code'],'Test provenance')
    with patch.object(o.export,'DEST',test):
        fresh={key:o.export.load('F01_'+key,complete) for key in ['native','flip']}
    fixed={k:h for k,h in reference['plan']['frozen'].items() if k not in ('G07_native','G07_flip')}
    fixed['L70_large']=large['snapshot']['sha256']
    require(len(fixed)==9,'Expected nine frozen sources')
    plan=dict(sources=src,code=sha(HERE/'g26_export.py'),rule=g.RULE,heads=base['heads'],
              inputs=digest,calibrator=identity(old.HEAD),fixed=fixed,test=sha(test/'summary.json'),
              views={k:{'G07':frozen['views']['G07_'+k]['snapshot']['sha256'],
                        'F01':complete['views']['F01_'+k]['snapshot']['sha256']} for k in fresh})
    dump(dest/'plan.json',plan)
    packages={}
    arms={}
    for tag in g.ARMS:
        event(dest,'features_start',arm=tag)
        joint=g.joint(tag,prior,fresh)
        anchors=old.anchor(joint,tiles)
        arr=o.tables(dest,memory,[anchors,*heads[1:]],[*joint.values(),*views[4:]])
        direct,h12=q.pro.predict(arr,old.DS,np.zeros(1000,int),12,[old.HEAD])
        features=q.make_features(dict(arr=arr,outer_model=old.HEAD),direct,h12,False)
        pred,hashes=curve.variants(curve.MODEL_DIR,features,direct)
        require(hashes==plan['heads'],'Quality head drift')
        result=q.rerank(direct,pred['Curve125'])
        curve.equal_boxes(direct,result)
        arms[tag]=dict(views={k:plan['views'][k]['F01' if k in g.ARMS[tag] else 'G07'] for k in fresh},
                       counts=arr['count'].sum(0).tolist())
        if tag=='control':
            replay=dest/'reference'
            replay.mkdir(mode=0o700)
            e.deploy(replay,g.BASE,result,{})
            proof=compare_package(replay/'exports'/g.BASE/'results.zip',g.PREV/'export/exports'/g.BASE/'results.zip')
            require(proof['original']==g.WINNER,'G25-A drift')
            dump(dest/'replay.json',proof)
            event(dest,'reference_identical',files=proof['equal_txt'])
        else:
            label=g.TAGS[tag]
            e.deploy(dest,label,result,packages)
            event(dest,'ready',arm=tag,package=label,sha256=packages[label]['sha256'])
        del arr,features,pred,direct,h12,result,joint,anchors
        gc.collect()
    require(len(packages)==len({a['sha256'] for a in packages.values()})==3 and
            all(sha(dest/r['file'])==r['sha256'] for r in packages.values()),'Package integrity')
    dump(dest/'summary.json',dict(finished=now(),plan=plan,arms=arms,packages=packages,
                                  reference=proof,training=False,submitted=False))
    event(dest,'complete',sha256=sha(dest/'summary.json'))


if __name__=='__main__':
    folder=g.ROOT/sys.argv[1]
    try:
        main(folder)
    except BaseException as exc:
        if folder.is_dir() and not (folder/'summary.json').exists():
            event(folder,'failed',error=repr(exc))
        raise
