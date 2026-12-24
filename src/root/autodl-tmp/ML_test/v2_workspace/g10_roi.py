"""Frozen, cross-fold H12 proposal review. No fitting or test images."""
from pathlib import Path
import fcntl
import os
import time
import numpy as np
import torch
from torchvision.ops import box_convert, clip_boxes_to_image
import v2_entry as v
import v2_metrics as met
import dual_validate as dv
import g03_train
import g03_model as sensor
import g02_bootstrap as boot
import g04_audit as audit
import t06_hits as hits
from v2_entry import require,sha
from v2_run import read,dump,event,now,environment,identity,space
from t12_eval import labels,load_predictions
from t12_views import save_records
from s2_fast_io import load

ROOT=v.HERE/'dual_runs'
G06=v.HERE/'full_runs/g06_g09_v2_1218_a/G06'
BASE_HASH='ef62ecff774e4c1a79493f5c8444de5fabd4656cc4c16602072dc36b365c4a8e'
DET={0:ROOT/'g03_frcnn_f0_v2_1218_a',2:ROOT/'g04_f2_v2_1218_a/detector'}
WEIGHTS=v.PROJECT/'checkpoints/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth'
COCO='dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf'
RUN=ROOT/'g10_roi_v2_1218_a'
HW=(sensor.H,sensor.W)
KEEP=(7,11)
FILES='g10_roi.py g03_model.py g03_train.py g04_audit.py g02_bootstrap.py v2_entry.py s2_fast_io.py v2_metrics.py v2_run.py dual_validate.py t06_hits.py t12_views.py t12_eval.py t12_stats.py'.split()

def inputs(fold):
    base=DET[fold]
    cfg=read(base/'config.json')
    require(cfg['fold']==fold and cfg['coverage']==(1333 if fold==0 else 1334) and
            cfg['v2_hash']==v.INPUT_HASH and cfg['source_hash']==v.SOURCE_HASH and cfg['weight_sha256']==COCO
            and cfg['train_labels']=='v2' and cfg['input_hw']==list(HW),'Model protocol')
    for k,h in cfg['code'].items():
        paths=[v.HERE/k]
        if fold==2:
            paths.append(base.parent/'src'/k)
        require(any(p.is_file() and sha(p)==h for p in paths),'Missing training source '+k)
    require(cfg['code']['g03_model.py']==sha(v.HERE/'g03_model.py'),'Changed network')
    roster=read((base if fold==0 else base.parent)/'roster.json')
    train,val=v.prepared(fold,'train'),v.prepared(fold,'val')
    groups=lambda ds:{ds.info[n]['scene_group'] for n in ds.names}
    require(roster['train']==train.names and roster['val']==val.names and
            len(train)+len(val)==2000 and not groups(train)&groups(val) and
            all(set(pool)<=set(train.names) for pool in train.templates.values()),'Roster')
    require(sha(G06/'summary.json')==BASE_HASH,'H12 archive changed')
    info=read(G06/'summary.json')['transfer'][f'H12_from{2-fold}_to{fold}']
    require(info['fit']==2-fold and info['target']==fold and info['epoch']==12,'Transfer direction')
    h=load_predictions(G06,info)
    m=read(base/'epoch_012.json')
    det=load_predictions(base,dict(scores=m['validation'],snapshot=m['snapshot']))
    require([r['name'] for r in h]==val.names==[r['name'] for r in det] and
            all(len(r['pred'])==100 for r in h),'Frame mismatch')
    require(dv.score_predictions(h,fold)==info['scores'],'H12 replay')
    state=g03_train.restore(base,'ema_012',identity(cfg))
    require(state['epoch']==12,'Wrong epoch')
    net=sensor.build(WEIGHTS,COCO)
    net.load_state_dict(state['ema'],strict=True)
    net.requires_grad_(False).eval().cuda()
    return train,val,h,det,net

def policy():
    return dict(seed=42,folds=[0,2],G06=BASE_HASH,epoch=12,keep_scores=list(KEEP),
                source=v.SOURCE_HASH,v2=v.INPUT_HASH,precision='FP32 TF32 off',hw=list(HW),
                base='H12 opposite fold quality models',bootstrap=[boot.SEED,boot.REPS],
                detector={str(f):read(p/'ema_012.json')['sha256'] for f,p in DET.items()},
                code={k:sha(v.HERE/k) for k in FILES})

def save_arm(root,key,rows,fold):
    scores=dv.score_predictions(rows,fold)
    for s in (scores,scores['dual']['v2']):
        require(s['complete_fold'] and not (s['invalid_pred'] or s['truncated_pred']) and
                s['pred']==100*len(rows),'Invalid '+key)
    result=dict(scores=scores,snapshot=save_records(root,key,rows))
    require(rows==load_predictions(root,result),'Snapshot mismatch')
    dump(root/(key+'.json'),result)
    event(root,'scores',arm=key,raw=scores['map'],v2=scores['dual']['v2']['map'],
          ap50=scores['ap50'],ap75=scores['ap75'])
    return result

def report(root,val,arms):
    scene={n:val.info[n]['scene_group'] for n in val.names}
    labs=labels(val)
    ids,w,tot,n,omit=boot.design(scene,labs)
    results=dict(valid=n,groups=len(ids),omissions=len(omit),arms=arms,contrasts={},hits={})
    orig=load_predictions(root,arms['H12'])
    ref=audit.stat(orig,arms['H12']['scores'],scene,ids,labs,w,tot)
    for k,meta in arms.items():
        if k=='H12':
            continue
        rows=load_predictions(root,meta)
        mat=audit.stat(rows,meta['scores'],scene,ids,labs,w,tot)
        results['contrasts'][k]={lab:boot.contrast(mat[lab]-ref[lab],n,omit) for lab in labs}
        results['hits'][k]=hits.compare(orig,rows,labs,scene)
        event(root,'sensitivity',arm=k,raw_pp=results['contrasts'][k]['official']['all']['delta_pp'])
    dump(root/'summary.json',results)
    event(root,'completed',sha256=sha(root/'summary.json'))
    return sha(root/'summary.json')

def proposal(rows):
    p=torch.tensor([r['pred'] for r in rows],device='cuda',dtype=torch.float32).reshape(-1,6)
    boxes=box_convert(p[:,1:5],'cxcywh','xyxy')*p.new_tensor([sensor.W,sensor.H]*2)
    boxes=clip_boxes_to_image(boxes,HW)
    require((boxes[:,2:]>boxes[:,:2]).all().item(),'Degenerate H12 proposal')
    return p,boxes

def examine(net,features,boxes,cls,batch):
    head=net.det.roi_heads
    parts=list(boxes.chunk(batch))
    feat=head.box_roi_pool(features,parts,[HW]*batch)
    logit,reg=head.box_predictor(head.box_head(feat))
    posterior=logit.softmax(1)
    ind=torch.arange(len(cls),device=cls.device)
    decoded=head.box_coder.decode(reg,parts)
    return posterior[ind,cls],posterior[:,0],posterior.argmax(1)==cls,decoded[ind,cls]

def second_pass(net,features,batch):
    p,boxes=proposal(batch)
    cls=p[:,0].long()+1
    a,bg,same,decoded=examine(net,features,boxes,cls,len(batch))
    bound=(boxes[:,2:]-boxes[:,:2]).repeat(1,2)*.25
    step=(decoded-boxes).clamp(-bound,bound)*.5
    changed=same & (a>=.5)
    final=clip_boxes_to_image(boxes+step*changed[:,None],HW)
    b,postbg,_,_=examine(net,features,final,cls,len(batch))
    xywh=box_convert(final,'xyxy','cxcywh')/p.new_tensor([sensor.W,sensor.H]*2)
    raw=torch.cat([a[:,None],bg[:,None],b[:,None],postbg[:,None],changed[:,None],xywh,decoded],1)
    return raw.reshape(len(batch),100,-1).cpu().numpy()

def assemble(frames,stats):
    arms={key:[] for key in ('score','box','joint')}
    require(np.isfinite(stats).all(),'Nonfinite RoI')
    for frame,stat in zip(frames,stats,strict=True):
        temp={k:[] for k in arms}
        for orig,r in zip(frame['pred'],stat.tolist(),strict=True):
            c,prob=orig[0],orig[5]
            xywh=r[5:9] if r[4] else orig[1:5]
            f=lambda posterior:prob if c in KEEP else (prob*posterior)**.5
            temp['score'].append([*orig[:5],f(r[0])])
            temp['box'].append([c,*xywh,prob])
            temp['joint'].append([c,*xywh,f(r[2])])
        for k,rows in temp.items():
            if k!='box':
                rows.sort(key=lambda b:-b[5])
            arms[k].append(dict(name=frame['name'],pred=rows))
    return arms

@torch.inference_mode()
def infer(root,fold,h,native,net):
    valid=v.V2Dataset(fold,'val',width=sensor.W)
    loader=load(valid,4,4,42,prefetch=1)
    cache={}
    handle=net.det.backbone.register_forward_hook(lambda m,i,o:cache.update(o))
    seen=0
    blocks=[]
    for x,_,meta in loader:
        batch=h[seen:seen+len(x)]
        require([r['name'] for r in batch]==[s['name'] for s in meta],'Bad image order')
        out=list(sensor.decode(net(x.cuda(non_blocking=True))))
        require(out==[r['pred'] for r in native[seen:seen+len(x)]],'G03 native replay '+str(seen))
        blocks.append(second_pass(net,cache,batch))
        cache.clear()
        seen+=len(x)
        if seen==4 or seen%160==0 or seen==len(h):
            event(root,'verified_images',count=seen,gib=torch.cuda.max_memory_allocated()/2**30)
    handle.remove()
    require(seen==len(h),'Partial')
    arr=np.concatenate(blocks)
    with (root/'roi.npz').open('xb') as f:
        np.savez_compressed(f,roi=arr)
    require(np.array_equal(arr,np.load(root/'roi.npz')['roi']),'RoI replay')
    event(root,'extracted',moved=int(arr[:,:,4].sum()),sha256=sha(root/'roi.npz'))
    return arr

def run():
    os.umask(0o077)
    RUN.mkdir(mode=0o700)
    event(RUN,'checking',pid=os.getpid(),space=space())
    environment(42)
    met.self_test()
    hits.self_test()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    plan=dict(**policy(),score='geometric mean same class, bg inclusive',box='same top class >=.5, clip delta at 25%, half step',joint='repool corrected boxes')
    dump(RUN/'plan.json',plan)
    done={}
    for fold in (0,2):
        here=RUN/f'f{fold}'
        here.mkdir()
        event(RUN,'loading',fold=fold)
        train,val,h,native,net=inputs(fold)
        event(RUN,'inferring',fold=fold,images=len(h),train=len(train),space=space())
        z=infer(here,fold,h,native,net)
        del net
        torch.cuda.empty_cache()
        arms={'H12':save_arm(here,'H12',h,fold)}
        for key,rows in assemble(h,z).items():
            arms[key]=save_arm(here,key,rows,fold)
        done[str(fold)]=report(here,val,arms)
        event(RUN,'fold_done',fold=fold,sha256=done[str(fold)])
    require(all(plan[k]==a for k,a in policy().items()),'Protocol changed')
    dump(RUN/'summary.json',dict(finished=now(),plan=plan,folds=done))
    event(RUN,'completed',sha256=sha(RUN/'summary.json'),space=space())

if __name__=='__main__':
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
