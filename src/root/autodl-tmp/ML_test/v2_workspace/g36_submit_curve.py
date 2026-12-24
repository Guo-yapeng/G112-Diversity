"""Replay the official G25-A test pipeline with exactly one changed native view."""
import gc
from pathlib import Path
from t12_views import save_records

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



ROOT=Path(os.environ['SUB36'])
test=ROOT/'native'


def main(dest,tags):
    require(not torch.cuda.is_available() and __debug__,'CPU only')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    event(dest,'checking')
    assert sha(g.PREV/'export/summary.json')==g.EXPORT==read(g.PREV/'export/status.json')['sha256']
    assert sha(IR/'summary.json')==curve.G21
    reference=read(g.PREV/'export/summary.json')
    old_test=read(g.PREV/'test/summary.json')
    inputs=read(IR/'features.json')
    assert sha(IR/'features.json')==read(IR/'summary.json')['features']
    assert sha(IR/'views.json')==read(IR/'summary.json')['views']
    assert all(sha(curve.MODEL_DIR/k)==v for k,v in reference['plan']['heads'].items())
    assert sha(HERE/'g19b_curve_c.py')==read(curve.ROOT/'export/summary.json')['code']
    frozen=read(IR/'views.json')
    require(identity(old.HEAD)==reference['plan']['calibrator']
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
    with patch.object(o.frames,'unpack',e.g21_ir.unpack),patch.object(o.frames,'DEST',dest):
        memory,digest=o.frames.preload(old.NAMES)
    require(digest==inputs['input_digest']==identity(read(IR/'inputs.json'))==reference['plan']['inputs'],'Input mismatch')
    plan=dict(heads=reference['plan']['heads'],inputs=digest,source=g.EXPORT,code=sha(HERE/'g36_submit_curve.py'),
              train=False,submitted=False,tags=tags)
    dump(dest/'plan.json',plan)
    if 'control' in tags:
        for k in ['native','flip','small','large']:
            save_records(dest,'prior_'+k,prior[k])
    done={}
    for tag in tags:
        joint=dict(prior)
        if tag!='control':
            start=time.monotonic()
            while not (test/'summary.json').is_file():
                assert time.monotonic()-start<1200 and read(test/'status.json')['event']!='failed'
                time.sleep(2)
            native=read(test/'summary.json')
            assert native['reference_exact']==1000 and native['plan']['input_digest']==digest
            with patch.object(o.export,'DEST',test):
                joint['native']=o.export.load(tag,native)
        event(dest,'features_start',arm=tag)
        assert list(joint)==['native','flip','small','large']
        anchors=old.anchor(joint,tiles)
        arr=o.tables(dest,memory,[anchors,*heads[1:]],[*joint.values(),*views[4:]])
        direct,h12=q.pro.predict(arr,old.DS,np.zeros(1000,int),12,[old.HEAD])
        features=q.make_features(dict(arr=arr,outer_model=old.HEAD),direct,h12,False)
        pred,hashes=curve.variants(curve.MODEL_DIR,features,direct)
        require(hashes==plan['heads'],'Quality head drift')
        result=q.rerank(direct,pred['Curve125'])
        curve.equal_boxes(direct,result)
        if tag=='control':
            replay=dest/'reference'
            replay.mkdir(mode=0o700)
            e.deploy(replay,g.BASE,result,{})
            proof=compare_package(replay/'exports'/g.BASE/'results.zip',g.PREV/'export/exports'/g.BASE/'results.zip')
            require(proof['original']==g.WINNER,'G25-A drift')
            dump(dest/'replay.json',proof)
        rows,_=o.formatted(result,old.NAMES)
        snap=save_records(dest,tag,rows)
        done[tag]=snap
        dump(dest/(tag+'.json'),snap)
        event(dest,'ready',arm=tag,sha256=snap['sha256'])
        del anchors,arr,direct,h12,features,pred,result,rows,joint
        gc.collect()
    dump(dest/'summary.json',dict(plan=plan,arms=done,finished=now()))
    event(dest,'complete',sha256=sha(dest/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    out=ROOT/sys.argv[1]
    out.mkdir(mode=0o700)
    try:
        main(out,sys.argv[2:])
    except BaseException as exc:
        event(out,'failed',reason=repr(exc))
        raise
