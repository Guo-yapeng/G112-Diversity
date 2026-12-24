"""Prepare offline test features solely from the verified full-v2 G09 predictions."""
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import gc,os,sys,zipfile
import numpy as np
import g09_infer as o
from v2_run import read,dump,event,now,identity,space
from v2_entry import require,sha

DEST=o.ROOT.parent/'g13_export_v2_1218_a'

def verify():
    heads=o.setup()
    old=read(o.DEST/'complete.json')
    previous=o.DEST/old['attempt']
    scripts=read(o.ROOT/'inference_sources.json')
    require(all(sha(o.v.HERE/k)==h for k,h in scripts.items()),'Changed inference code')
    require(sha(o.DEST/'complete.json')==read(o.DEST/'status.json')['sha256'] and old['verified']
            and sha(previous/'views.json')==old['view_manifest'] and sha(previous/'plan.json')==old['plan']
            and sha(o.export.CHECK)==old['check_script'],'G09 receipt')
    for key in ('G07','G08'):
        require(sha(o.ROOT/key/'complete.json')==read(o.ROOT/key/'status.json')['sha256']
                ==read(previous/'plan.json')['models'][key],'Training receipt')
    require(sha(o.DEST/old['packages']['H12']['file'])==old['packages']['H12']['sha256'],'H12 hash')
    return heads[12],old,previous

def baseline(arr,quality,old):
    names=o.export.NAMES
    h12=o.rank.apply(SimpleNamespace(names=names),arr,quality)
    rows,_=o.formatted(h12,names)
    with zipfile.ZipFile(o.DEST/old['packages']['H12']['file']) as z:
        require(len(z.namelist())==1000 and z.testzip() is None,'Invalid H12')
        for r in rows:
            require(z.read(Path(r['name']).stem+'.txt')==o.export.serialize(r['pred']),'H12 replay mismatch')
    return h12

def run():
    os.umask(0o077)
    sys.addaudithook(o.queue.guard)
    require(not o.torch.cuda.is_available(),'CPU only')
    quality,old,previous=verify()
    DEST.mkdir(mode=0o700)
    event(DEST,'preparing',space=space(),images=1000)
    summary=read(previous/'views.json')
    require(len(summary['views'])==11,'Prediction coverage')
    with patch.object(o.export,'DEST',previous):
        candidates,views=o.assemble(summary)
    event(DEST,'provenance_checked',views=11)
    with patch.object(o.frames,'DEST',DEST):
        memory,digest=o.frames.preload(o.export.NAMES)
    require(digest==identity(read(DEST/'inputs.json'))==old['input_digest'],'Changed test input')
    arr=o.tables(DEST,memory,candidates,views)
    del memory,candidates,views
    gc.collect()
    require(arr['count'].sum(0).tolist()==old['counts'],'Wrong test counts')
    np.savez_compressed(DEST/'tables.npz',**arr)
    baseline(arr,quality,old)
    dump(DEST/'features.json',dict(finished=now(),input_digest=digest,counts=old['counts'],
          G09=sha(o.DEST/'complete.json'),h12_sha256=old['packages']['H12']['sha256'],
          replay_exact=True,source=sha(Path(__file__)),features=sha(DEST/'tables.npz')))
    event(DEST,'ready',features=sha(DEST/'features.json'))

if __name__=='__main__':
    run()
