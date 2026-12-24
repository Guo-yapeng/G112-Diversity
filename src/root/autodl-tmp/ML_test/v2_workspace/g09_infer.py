"""G09, offline production pipeline. Strict full-v2 sources. Fresh test views. No fitting or platform submission."""
import gc,gzip,json,os,sys,time,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

import v2_entry as v
from v2_entry import require,sha
from v2_run import read,dump,event,now,identity,space,environment,seed_all,parameter_digest
import full_train as ft
import g03_model as sensor
import g04_features as features
import g06_transfer as rank
import g07_queue as queue
import g08_train as faster
import final_views70 as frames
import final_export70 as export
import t09_tiles as tile
import t05
import t12_views as tv
from t12_eval import load_predictions

ROOT=queue.ROOT
DEST=ROOT/'G09'
VIEWS=['native','flip','small','large']


def setup():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)
    export.check_setup()
    plan=read(ROOT/'plan.json')
    require(sha(rank.OUT/'summary.json')==plan['G06']==read(rank.OUT/'status.json')['sha256']
            and plan['input']==v.INPUT_HASH and plan['raw']==v.SOURCE_HASH
            and plan['G07']==queue.F01 and plan['G08']==queue.COCO and plan['tiles']==queue.F02,
            'Bad production plan')
    require(all(sha(v.HERE/k)==h for k,h in plan['code'].items()) and
            all(sha(v.HERE/k)==h for k,h in read(rank.OUT/'plan.json')['sources'].items()),'Code drift')
    require(export.KEYS==features.ORDER==VIEWS and
            tv.PLAN==[('native',1536,False),('flip',1536,True),('small',1024,False),('large',2048,False)]
            and list(rank.pro.KEEP)==[7,11],'View order')
    require(frames.verify_projection()==8 and all(sorted(f.name for f in (frames.TEST/k).iterdir())==export.NAMES
            for k in ('visible','depth','infrared')),'Projection or roster')
    heads={}
    for e in (8,12):
        meta=read(rank.OUT/'summary.json')['pooled'][str(e)]
        p=rank.OUT/meta['file']
        require(p.name==f'H{e}_pooled.json' and sha(p)==meta['sha256'],'Head provenance')
        heads[e]=read(p)
        require(heads[e]['epoch']==e and heads[e]['keep']==[7,11] and heads[e]['images']==1333
                and heads[e]['train_labels']=='v2' and heads[e]['model']['samples']==133300,'Head input')
    return heads


def dfine(folder,tag,epoch,arm,digest):
    cfg=read(folder/'config.json')
    file=folder/(tag+'.pt')
    require(sha(file)==digest and cfg['v2']==v.INPUT_HASH and cfg['source']==v.SOURCE_HASH
            and cfg['train_labels']=='v2' and cfg['split']=='full' and cfg['exp']==arm
            and cfg['weight_sha256']==queue.F01,'Wrong D-FINE parent')
    ck=ft.checkpoint(folder,tag,cfg)
    require(ck['kind']=='ema' and ck['epoch']==epoch and ck['step']==125*epoch,'Incorrect D-FINE EMA')
    return ck['ema']


def detector(ep):
    root=ROOT/'G08'
    cfg=read(root/'config.json')
    meta=read(root/'complete.json')
    require(cfg['weight_sha256']==queue.COCO and cfg['v2_hash']==v.INPUT_HASH and cfg['split']=='full' and
            cfg['train_labels']=='v2' and cfg['epochs']==12 and meta['heads'][str(ep)]==read(root/f'ema_{ep:03d}.json')
            and meta['step']==1500 and identity(cfg)==meta['signature'],'G08 provenance')
    seed_all(42)
    net=sensor.build(queue.OFFICIAL,queue.COCO)
    require(parameter_digest(net)==meta['initial'],'Changed architecture')
    ck=faster.restore(root,f'ema_{ep:03d}',identity(cfg))
    require(ck['epoch']==ep and ck['step']==ep*125 and 'net' not in ck,'Wrong G08 weights')
    net.load_state_dict(ck['ema'],strict=True)
    return net.cuda().eval()


@torch.inference_mode()
def rcnn_pass(folder,memory,ep):
    net=detector(ep)
    names=export.NAMES
    results=[]
    tag='G08_'+str(ep)
    for ids,pix in frames.batches(memory,names,1536,False):
        for i in range(0,len(ids),4):
            x=pix[i:i+4].contiguous().cuda()
            y=sensor.decode(net(x))
            results.extend(dict(name=n,pred=r) for n,r in zip(ids[i:i+4],y,strict=True))
        if len(results)%200==0:
            event(folder,'faster_rcnn',epoch=ep,images=len(results))
    require([r['name'] for r in results]==names and all(len(r['pred'])<=100 for r in results),'G08 roster')
    item=dict(snapshot=tv.save_records(folder,tag,results),images=len(names),width=1536,flip=False)
    dump(folder/(tag+'.json'),item)
    return tag,item


def gather(folder,memory):
    g=ROOT/'G07'
    meta=read(g/'complete.json')
    require(meta['step']==1000 and meta['source']==queue.F01 and
            meta['ema']==read(g/'epoch_008_ema.json'),'G07 provenance')
    states={'G07':dfine(g,'epoch_008_ema',8,'G07',meta['ema']['sha256']),
            'F02':dfine(queue.OLD/'branch70/F02','epoch_006_ema',6,'F02',queue.F02)}
    saved={}
    for width,keys in [(1536,['native','flip']),(1024,['small']),(2048,['large'])]:
        saved.update(frames.execute(memory,export.NAMES,states,width,keys))
    saved.update(frames.execute(memory,export.HIGH,states,1536,['tiles'],True))
    del states
    for ep in (8,12):
        ft.release()
        key,item=rcnn_pass(folder,memory,ep)
        saved[key]=item
    ft.release()
    require(len(saved)==11,'Missing inference pass')
    dump(folder/'views.json',dict(views=saved,finished=now()))
    return dict(views=saved)


def assemble(summary):
    parts={k:export.load(k,summary) for k in summary['views']}
    four=t05.merge_views({k:parts['G07_'+k] for k in VIEWS},VIEWS,'weak4')
    boxes={r['name']:tile.project(r['tiles']) for r in parts['F02_tiles']}
    require(len(boxes)==845 and all(len(r['tiles'])==4 for r in parts['F02_tiles']),'Wrong tiles')
    anchors=[]
    for r in four:
        n=r['name']
        a=tile.combine(r['pred'],boxes[n],'weak') if n in boxes else r['pred']
        require(len(a)==100,'Anchor size')
        anchors.append(dict(name=n,pred=a))
    require([x['name'] for x in anchors]==export.NAMES,'Anchor order')
    # Exactly the three heads and eight views used for both OOF feature tables.
    return [anchors,parts['G08_12'],parts['G08_8']],[parts[a+'_'+k] for a in ('G07','F02') for k in VIEWS]


def tables(folder,memory,heads,views):
    def one(i):
        n=export.NAMES[i]
        pixels=frames.project(memory[n],memory[n][0].shape[1])
        def array(w):
            require(w[i]['name']==n,'Frame mismatch')
            return np.asarray(w[i]['pred'],dtype=np.float64).reshape(-1,6)
        return features.feature(pixels,[array(h) for h in heads],[array(w) for w in views])
    blocks=[]
    with ThreadPoolExecutor(5) as pool:
        for i,b in enumerate(pool.map(one,range(len(export.NAMES))),1):
            blocks.append(b)
            if i%200==0:event(folder,'features',images=i)
    arr={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    require(all(np.isfinite(a).all() for a in arr.values()) and arr['count'].shape==(1000,3)
            and (arr['count'][:,0]==100).all(),'Invalid image features')
    return arr

def formatted(rows,names):
    # Float32 decodes at a border can round up. Only clamp sub-pixel numerical overshoot.
    fixed=0
    result=[]
    require([r['name'] for r in rows]==names,'Wrong order')
    for sample in rows:
        pred=[]
        require(len(sample['pred'])==100,'Anchor budget')
        for c,x,y,w,h,p in sample['pred']:
            bw=min(w,2*x,2*(1-x))
            bh=min(h,2*y,2*(1-y))
            require(0<bw<=w and 0<bh<=h and max(w-bw,h-bh)<=2.01e-7,'Out-of-frame box')
            fixed+=int(bw!=w or bh!=h)
            pred.append([int(c),x,y,bw,bh,p])
        require(len(export.serialize(pred).splitlines())==len(pred),'Unexpected serialization')
        result.append(dict(name=sample['name'],pred=pred))
    return result,fixed


def check():
    heads=setup()
    seed_all(42)
    net=sensor.build(queue.OFFICIAL,queue.COCO)
    digest=parameter_digest(net)
    require(digest=='14de99a6531f309c1faad22080494a9009a48c24d75391f0c8fd956e9db6cc5d'
            and not faster.optimizer(net).state,'Fresh Faster R-CNN initialization')
    require(faster.STEPS==125 and abs(faster.schedule(125)-1)<1e-12 and abs(faster.schedule(1500)-.1)<1e-12,
            'G08 schedule')
    del net
    dfine(queue.OLD/'branch70/F02','epoch_006_ema',6,'F02',queue.F02)
    print('G08 and F02 initialization OK')
    # All 12 full-set orders, including crop counts, checked against the unmodified F02 branch.
    from train_prep.dataset import _boxes
    from g07_views import _paired
    ds=v.prepared(0,'full')
    orders=queue.full_order(ds)
    labels=[_boxes(v.V2/'labels'/Path(n).with_suffix('.txt')) for n in ds.names]
    counts=[]
    for ep,(keys,s) in orders.items():
        count=0
        for i,e,m in keys:
            choices,*_=_paired(labels[i],ds.info[ds.names[i]]['source_format'],i,e,m,42,(864,1536))
            count+=len(choices[0][1])
        counts.append(count)
        if ep<=8:
            require(count==read(queue.OLD/f'branch70/F02/metrics_{ep:03d}.json')['boxes'],'G08 geometry')
    # Verify serialization against detector-held-out predictions. No test images in this check.
    data=read(rank.B/'quality/summary.json')
    folder=rank.B/'quality'/data['attempt']
    with np.load(folder/'features.npz',allow_pickle=False) as f:
        arr={k:f[k] for k in f.files}
    val=v.prepared(2,'val')
    checked={}
    for ep in (8,12):
        key=f'H{ep}_from0_to2'
        m=read(rank.OUT/(key+'_model.json'))
        rows=rank.apply(val,arr,m)
        require(rows==load_predictions(rank.OUT,read(rank.OUT/(key+'.json'))),'Transfer replay')
        unpacked,fixed=formatted(rows,val.names)
        checked[str(ep)]=dict(images=len(unpacked),adjusted=fixed,matched=True)
        require(heads[ep]['model']['rank'].keys()==m['model']['rank'].keys(),'Head schema')
    print('PREFLIGHT',json.dumps(dict(passed=True,initial=digest,epochs=counts,projection=8,
                      replay=checked,views=VIEWS,images=len(export.NAMES),tiles=len(export.HIGH))))


def run():
    os.umask(0o077)
    sys.addaudithook(queue.guard)
    require(not (DEST/'complete.json').exists(),'Already packaged')
    environment(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    heads=setup()
    scripts=read(ROOT/'inference_sources.json')
    require(all(sha(v.HERE/k)==h for k,h in scripts.items()),'Changed inference code')
    for key in ('G07','G08'):
        require(sha(ROOT/key/'complete.json')==read(ROOT/key/'status.json')['sha256'],'Training receipt')
    folder=DEST/('run_'+str(time.time_ns()))
    folder.mkdir()
    event(DEST,'inference',attempt=folder.name,images=1000,free_gib=space())
    outputs=folder/'exports'
    outputs.mkdir()
    dump(folder/'plan.json',dict(start=now(),code=scripts,input=v.INPUT_HASH,names=frames.NAMES_HASH,
         models={k:sha(ROOT/k/'complete.json') for k in ('G07','G08')},f02=queue.F02,
         heads=read(rank.OUT/'summary.json')['pooled'],views=tv.PLAN,precision='FP32, TF32 off',
         candidates=['H8','H12'],primary='H8',training=False))
    with patch.object(frames,'DEST',folder),patch.object(export,'DEST',folder),patch.object(export,'OUT',outputs):
        memory,digest=frames.preload(export.NAMES)
        require(digest==identity(read(folder/'inputs.json')),'Test input integrity')
        summary=gather(folder,memory)
        candidates,views=assemble(summary)
        arr=tables(folder,memory,candidates,views)
        del memory,candidates,views
        gc.collect()
        packs={}
        ds=SimpleNamespace(names=export.NAMES)
        for ep in (8,12):
            key='H'+str(ep)
            raw=rank.apply(ds,arr,heads[ep])
            rows,fixed=formatted(raw,export.NAMES)
            meta=export.export(key,rows)
            output=outputs/key/'results.zip'
            require(meta['images']==1000 and meta['boxes']==100000 and meta['max_boxes']==100
                    and meta['sha256']==sha(output),'Export count')
            with zipfile.ZipFile(output) as archive:
                for r in rows:
                    keyname=Path(r['name']).stem+'.txt'
                    text=archive.read(keyname)
                    require(text==export.serialize(r['pred']),'Serialization drift')
            packs[key]=dict(**meta,file=str(output.relative_to(DEST)),border_rounding=fixed,
                            snapshot=tv.save_records(folder,key,rows))
        require(packs['H8']['sha256']!=packs['H12']['sha256'],'Identical exports')
    require(all(sha(v.HERE/k)==h for k,h in scripts.items()),'Code drift')
    dump(DEST/'complete.json',dict(finished=now(),verified=True,attempt=folder.name,packages=packs,
         view_manifest=sha(folder/'views.json'),input_digest=digest,plan=sha(folder/'plan.json'),
         check_script=sha(export.CHECK),counts=arr['count'].sum(0).tolist(),submitted=False))
    event(DEST,'complete',sha256=sha(DEST/'complete.json'))


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        check()
    else:
        require(len(sys.argv)==1,'No extra arguments')
        try:
            run()
        except BaseException as exc:
            event(DEST,'failed',error=repr(exc))
            raise
