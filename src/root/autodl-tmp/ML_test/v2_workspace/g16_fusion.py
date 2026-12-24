"""Frozen G06 H12 transfer on Fold 0 control, G15 and G16 epoch-4 EMAs."""
import gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
import g01_eval as baseline
import g04_features as data
import g06_transfer as transfer
import g10_roi as ref
import t05
import t09
import t12_views as tv
import dual_validate as dv
import v2_entry as v
from v2_entry import require,sha
from v2_run import environment,read,dump,now,event,space,identity
from t12_eval import load_predictions,labels

NAMES=['control','G15','G16']
ORDER=['native','flip','small','large']
KEY='H12_from2_to0'
FILES=sorted(set(ref.FILES+list(t09.sources())+[
    'g16_fusion.py','g01_eval.py','g01_g02_replay.py','g04_features.py','g02_cpu.py',
    'g04_fit.py','g04_tables.py','g04_protected.py','g04_run.py','g06_transfer.py']))


def anchor(views,tiles):
    mode,keys=t05.VARIANTS['T05-D']
    require(mode=='weak4' and keys==ORDER==data.ORDER,'Changed four-view protocol')
    four=t05.merge_views(views,keys,mode)
    return four,t09.combine(four,tiles,'weak')


def block(ds,i,heads,views):
    sample=ds.get(i,width=None,augment_seed=None,weak_depth=0.)
    require(sample['channels']==v.CHANNELS and sample['image_id']==ds.names[i],'Native view drift')
    def rows(group):
        require(all(s[i]['name']==ds.names[i] for s in group),'Misaligned prediction')
        return [np.asarray(s[i]['pred'],dtype=np.float64).reshape(-1,6) for s in group]
    return data.feature(sample['image'],rows(heads),rows(views))


def _check():
    """CPU only. Recreate the original H12 from archived non-production inputs."""
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    t05.self_test()
    t09.tile.self_test()
    ds=v.prepared(0,'val')
    train=v.prepared(0,'train')
    group=lambda d:{d.info[n]['scene_group'] for n in d.names}
    require(len(ds)==667 and len(group(ds))==291 and not group(train)&group(ds),'Wrong fold')
    require(sha(ref.G06/'summary.json')==ref.BASE_HASH and
            sha(baseline.CONTROL/'summary.json')==baseline.DIGEST and
            sha(data.PREV/'summary.json')==data.review.STATUS,'Changed controls')
    meta=read(data.INPUT/'summary.json')
    require(sha(data.INPUT/'summary.json')==read(data.INPUT/'status.json')['sha256']
            and sha(data.INPUT/'features.npz')==meta['sha256']==transfer.PIN[0]
            and meta['detectors']==data.TAGS and meta['view_order']==ORDER
            and [r['name'] for r in read(data.INPUT/'split.json')]==ds.names,'G04 inputs')
    # No full-data or test predictions. G06 fit is from the other fold only.
    record=read(ref.G06/'summary.json')['transfer'][KEY]
    file=ref.G06/(KEY+'_model.json')
    require(record['fit']==2 and record['target']==0 and record['epoch']==12
            and sha(file)==record['model_sha256'],'H12 transfer direction')
    model=read(file)
    src=v.prepared(2,'val')
    require(model['epoch']==12 and model['keep']==[7,11] and model['train_labels']=='v2'
            and model['names_sha256']==identity(src.names) and group(ds).isdisjoint(group(src)),
            'Wrong source or overlapping scene')
    heads,views,hashes=data.source(ds)
    require(hashes==meta['inputs'],'Changed views or G03 archive')
    config=read(baseline.CONTROL/'summary.json')
    require(config['rule']==t09.RULE and config['choice_mode']=='weak','Tile rule')
    tiles=t09.replay_tiles(baseline.CONTROL,config['tiles'])
    orig=dict(zip(ORDER,views[:4],strict=True))
    four,raw=anchor(orig,tiles)
    known=read(data.prior.G/'summary.json')
    require(raw==heads[0] and four==load_predictions(data.prior.G,known['variants']['G01-four']),
            'G01 + T08 tile replay failed')
    with np.load(data.INPUT/'features.npz',allow_pickle=False) as f:
        arr={k:f[k] for k in f.files}
    begin=np.r_[0,arr['count'].sum(1).cumsum()]
    require(len(begin)==len(ds)+1 and begin[-1]==len(arr['pred']),'G04 count drift')
    # Re-run native extraction on examples including both source dimensions.
    samples={0,len(ds)//2,len(ds)-1}
    for fmt in ('jpg','png'):
        samples.add(next(i for i,n in enumerate(ds.names) if ds.info[n]['source_format']==fmt))
    for i in sorted(samples):
        out=block(ds,i,heads,views)
        for name,x in out.items():
            expected=arr[name][i:i+1] if name=='count' else arr[name][begin[i]:begin[i+1]]
            require(np.array_equal(x,expected),'G04 feature drift '+name)
    replay=transfer.apply(ds,arr,model)
    h12=load_predictions(ref.G06,record)
    require([row['name'] for row in replay]==[row['name'] for row in h12]==ds.names,'H12 order drift')
    exact=(replay==h12)
    error=float(np.max(np.abs(np.asarray([r['pred'] for r in replay])-np.asarray([r['pred'] for r in h12]))))
    require(error<=1e-12 and dv.score_predictions(h12,0)==record['scores'],'H12 baseline drift')
    if not exact:
        scored=dv.score_predictions(replay,0)
        for a,b in ((scored,record['scores']),(scored['dual']['v2'],record['scores']['dual']['v2'])):
            require(a['per_class']==b['per_class'] and a['map']==b['map'],'Roundoff affected H12 scores')
    proof=dict(images=len(ds),scenes=len(group(ds)),samples_checked=len(samples),tiles=len(tiles),
               G06=ref.BASE_HASH,H12=record['snapshot'],model=record['model_sha256'],features=meta['sha256'],
               inputs=hashes,t08=baseline.DIGEST,raw=record['scores']['map'],v2=record['scores']['dual']['v2']['map'],
               exact=exact,max_error=error)
    return dict(proof=proof,ds=ds,model=model,tiles=tiles,peers=heads[1:],old_views=views[4:],h12=h12)


def self_test():
    return _check()['proof']


def checkpoint(src):
    file=src/'ema_04.pt'
    meta=read(src/'ema_04.json')
    ep=read(src/'epoch_004.json')
    require(sha(file)==meta['sha256'] and ep.get('epoch',4)==4 and meta.get('epoch',4)==4,'Bad EMA')
    tv.check_scores(ep['validation'],ep['validation'])
    require(ep['validation']['dual']['fold']==0,'Wrong epoch fold')
    return dict(sha256=meta['sha256'],epoch_hash=sha(src/'epoch_004.json'),
                snapshot=ep['snapshot'],scores=ep['validation'])


def predict(src,folder,ck,ds,tiles):
    require(checkpoint(src)==ck,'EMA changed')
    state=torch.load(src/'ema_04.pt',map_location='cpu',weights_only=True)
    require(state['epoch']==4,'Unexpected EMA epoch')
    require(tv.PLAN==[('native',1536,False),('flip',1536,True),('small',1024,False),('large',2048,False)],
            'Unexpected scale or mirror')
    # Use exactly the G01 view runner including its FP32 native prediction replay.
    meta=t05._views(folder,state['ema'],ck['scores'],ds.names)
    del state
    dump(folder/'views.json',meta)
    views={k:load_predictions(folder,meta[k]) for k in ORDER}
    require(views['native']==load_predictions(src,ck),'Epoch-4 native prediction drift')
    four,raw=anchor(views,tiles)
    stage={k:ref.save_arm(folder,k,rows,0) for k,rows in [('four',four),('oldtiles',raw)]}
    dump(folder/'stages.json',dict(views=meta,variants=stage))
    return raw,[views[k] for k in ORDER]


def extract(folder,ds,heads,views):
    def go(i):
        return block(ds,i,heads,views)
    parts=[]
    with ThreadPoolExecutor(5) as pool:
        for i,part in enumerate(pool.map(go,range(len(ds))),1):
            parts.append(part)
            if i%200==0 or i==len(ds):
                event(folder,'pixels',images=i)
    arr={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    require(arr['count'].shape==(667,3) and (arr['count'][:,0]==100).all() and
            all(np.isfinite(u).all() for u in arr.values()),'Feature integrity')
    return arr


def paired(folder,ds,arms):
    groups={n:ds.info[n]['scene_group'] for n in ds.names}
    labs=labels(ds)
    ids,w,tot,n,omit=ref.boot.design(groups,labs)
    out=dict(valid=n,groups=len(ids),omissions=len(omit),arms=arms,contrasts={},hits={},paired={},paired_hits={})
    rows={k:load_predictions(folder,a) for k,a in arms.items()}
    stats={k:ref.audit.stat(rows[k],a['scores'],groups,ids,labs,w,tot) for k,a in arms.items()}
    for a,b in [(k,'H12') for k in NAMES]+[('G15','control'),('G16','control'),('G16','G15')]:
        key=a if b=='H12' else a+'_vs_'+b
        report={lab:ref.boot.contrast(stats[a][lab]-stats[b][lab],n,omit) for lab in labs}
        out['contrasts' if b=='H12' else 'paired'][key]=report
        out['hits' if b=='H12' else 'paired_hits'][key]=ref.hits.compare(rows[b],rows[a],labs,groups)
        event(folder,'sensitivity',arm=a,baseline=b,raw_pp=report['official']['all']['delta_pp'],
              v2_pp=report['v2']['all']['delta_pp'])
    return out


def run(root,names):
    """Called with the parent GPU lock after the three training arms have been released."""
    root=Path(root)
    require(list(names)==NAMES,'Arm list drift')
    folder=root/'fusion'
    folder.mkdir(mode=0o700)
    event(folder,'checking',space=space())
    try:
        environment(42)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        gc.collect()
        torch.cuda.empty_cache()
        code={k:sha(v.HERE/k) for k in FILES}
        inputs={k:checkpoint(root/k) for k in NAMES}
        fixed=_check()
        plan=dict(started=now(),code=code,inputs=inputs,proof=fixed['proof'],fold=0,epoch=4,
                  v2=v.INPUT_HASH,source=v.SOURCE_HASH,views=tv.PLAN,batch=8,tf32=False,precision='FP32',
                  checkpoint_rule='epoch 4 EMA',head=KEY,labels=['official','v2'],
                  bootstrap=[ref.boot.SEED,ref.boot.REPS],primary=['G15_vs_control','G16_vs_control'])
        dump(folder/'plan.json',plan)
        event(folder,'baseline_replayed',exact=fixed['proof']['exact'])
        arms={'H12':ref.save_arm(folder,'H12',fixed['h12'],0)}
        ds=fixed['ds']
        stages={}
        for name in NAMES:
            sub=folder/(name+'_views')
            sub.mkdir(mode=0o700)
            event(folder,'views',arm=name,space=space())
            raw,views=predict(root/name,sub,inputs[name],ds,fixed['tiles'])
            arr=extract(sub,ds,[raw,*fixed['peers']],views+fixed['old_views'])
            rows=transfer.apply(ds,arr,fixed['model'])
            arms[name]=ref.save_arm(folder,name,rows,0)
            stages[name]=sha(sub/'stages.json')
            del arr,views,raw,rows
            gc.collect()
        out=paired(folder,ds,arms)
        require(all(sha(v.HERE/k)==h for k,h in code.items()) and
                all(checkpoint(root/k)==inputs[k] for k in NAMES),'Input drift')
        dump(folder/'summary.json',dict(**out,plan=plan,stages=stages,finished=now()))
        digest=sha(folder/'summary.json')
        event(folder,'completed',sha256=digest,space=space())
        return digest
    except BaseException as exc:
        event(folder,'failed',error=repr(exc))
        raise


if __name__=='__main__':
    print(self_test(),flush=True)
