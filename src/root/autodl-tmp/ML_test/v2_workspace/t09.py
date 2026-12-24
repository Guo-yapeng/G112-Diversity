"""T09. Same S03 v2 validation fold, with fixed four-corner tile inference."""
import argparse
import fcntl
import gc
import gzip
import json
import os
import re
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import dual_validate as dv
import t05
import t09_tiles as tile
import t12_views as tv
import t345_stats as st
import v2_entry as v
from t12_eval import load_predictions
from v2_batches import make_loader, worker_init
from v2_entry import HERE, require, sha
from v2_run import dump, read, event, now, identity, environment, space
from v2_validate import decode

PREV=tv.ROOT/'t06_t07_v2_f0_1217_a'
OLD=tv.ROOT/'t34_s03_v2_f0_1217_a'
BASE_HASH='4df65434a13aedebe116ac44f869d00347e91a8855587bfcd9d95c2dc418e623'
JOINT_HASH='486df3298d9c5540fa295376064279459039243e469b09e97e1a9cc03180134e'
VARIANTS={'T09-B':('native','box'),'T09-C':('native','weak'),'T09-D':('four','weak')}
RULE=dict(input=list(tile.FRAME),crop=list(tile.CROP),output=list(tile.OUTPUT),
          offsets=[list(o) for o in tile.OFFSETS],interior_margin=tile.EDGE_PX,
          owner='center_half_open',cross_tile_iou=tile.DEDUP_IOU,match_iou=tile.MATCH_IOU,
          weak=sorted(tile.WEAK),unmatched_weak_score='half',fallback='640x360 unchanged',
          topk=100,batch=8,precision='FP32',tf32=False,variants={k:list(a) for k,a in VARIANTS.items()},
          primary='T09-D vs SD',choice='max official T09 B/C/D, ties in that order; compare with SA and SD regardless',
          combine='T10-A replay S03 choice, B T08 four, C T08 same tile choice; D only if gate passes',
          gate=dict(pair=['SD','T10-B'],iou=.75,each_min_fraction=.01,each_min_groups=20,
                    labels=['official','v2'],mode='weak-T',anchor='T08',reference='DD-weak-T'))


def folder(name):
    require(re.fullmatch(r't08_[a-z0-9_]{1,58}',name),'Unexpected job')
    d=tv.ROOT/name
    require(d.resolve()==d and d.is_dir(),'Bad experiment root')
    return d


def sources():
    return {name:sha(HERE/name) for name in ('t09.py','t09_tiles.py','t05.py','t12_fusion.py',
            't12_views.py','t12_eval.py','t345_stats.py','t12_stats.py','v2_entry.py','v2_batches.py',
            'dual_validate.py','v2_metrics.py','v2_validate.py','v2_run.py','s2_train.py')}


def check_plan(root):
    plan=read(root/'schedule.json')
    require(plan['job']==root.name and plan['rule']==RULE and
            all(sha(HERE/n)==h for n,h in plan['code'].items()),'Different scheduled design')
    require(plan['training']==sha(root/'plan.json'),'Training plan mismatch')
    return plan


def check8(root):
    plan=read(root/'plan.json')
    result=st.completed(root,'summary.json')
    run=root/'T08'
    require(result['job']==root.name and result['plan_sha256']==sha(root/'plan.json') and
            result['recheck_sha256']==sha(run/'recheck.json') and result['recheck']==read(run/'recheck.json'),
            'T08 report changed')
    require(all(sha(HERE/n)==h for n,h in result['code'].items()),'Changed trainer')
    cfg=read(run/'config.json')
    require(cfg==plan['config'] and cfg['source_checkpoint']==tv.load_reference()['checkpoint'] and
            cfg['train_labels']=='v2' and cfg['fold']==0,'Bad T08 provenance')
    best=read(run/'best.json')
    epochs=result['epochs']
    selected=max([e for e in epochs if 'validation' in e],key=lambda e:e['validation']['map'])
    require(len(epochs)==8 and [e['epoch'] for e in epochs if 'validation' in e]==[2,4,6,8] and
            best==result['recheck']['checkpoint']==result['checkpoints']['best'] and
            best['signature']==identity(cfg) and best['epoch']==selected['epoch'] and
            best['step']==best['epoch']*84 and sha(run/'best.pt')==best['sha256'] and
            result['complete']['steps']==672 and result['complete']['best_map']==selected['validation']['map'],
            'T08 selection failure')
    require(all(e==read(run/f"epoch_{i:03d}.json") for i,e in enumerate(epochs,1)),'Epoch record changed')
    return result


def references():
    require(sha(PREV/'summary.json')==BASE_HASH and sha(PREV/'T07/summary.json')==JOINT_HASH,
            'T06/T07 archive mismatch')
    summary=st.completed(PREV,'summary.json')
    require(sha(PREV/'controls.json')==summary['files']['controls.json'] and
            sha(PREV/'plan.json')==summary['files']['plan.json'],'Changed controls')
    p=read(PREV/'plan.json')
    require(sha(OLD/'controls/summary.json')==p['controls_sha256'] and
            sha(st.PARENT/'views.json')==p['s03_views_sha256'] and
            sha(OLD/'T03/recheck.json')=='9a491dd656907941deabb67c91b3b605a23540b9934c0844d51d8d178f2afe68',
            'Source validation archive changed')
    return read(PREV/'controls.json')


def verify(rows,score):
    tv.check_scores(score,tv.load_reference()['scores'])
    require(dv.score_predictions(rows,0,metric=score['metric'])==score,'Full paired replay failed')


def checked(dest,entry):
    rows=load_predictions(dest,entry)
    verify(rows,entry['scores'])
    return rows


def save_result(dest,key,rows,cost,seconds,mode,ref=None):
    score=dv.score_predictions(rows,0,metric='COCO101-top100/'+mode) if ref is None else ref
    tv.check_scores(score,tv.load_reference()['scores'])
    entry=dict(snapshot=tv.save_records(dest,key,rows),scores=score,mode=mode,
               forward_s=round(cost,4),fuse_s=round(seconds,4))
    require(load_predictions(dest,entry)==rows,'Fused data changed')
    dump(dest/(key+'.json'),entry)
    event(dest,'scored',variant=key,official=score['map'],v2=score['dual']['v2']['map'])
    return entry


class TileFrames(Dataset):
    def __init__(self,base):
        self.data=base
        self.ids=[]
        for i,n in enumerate(base.names):
            m=base.info[n]
            shape=int(m['width']),int(m['height'])
            require(shape in [tile.FRAME,(640,360)],'Unknown frame resolution')
            if shape==tile.FRAME:
                self.ids.append(i)
        require(len(self.ids)==618 and len(base.names)==667,'Wrong tile coverage')
        self.names=[base.names[i] for i in self.ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,i):
        x=self.data.get(self.ids[i],width=None,augment_seed=None,weak_depth=0.)
        require(x['channels']==v.CHANNELS and x['image_id']==self.names[i],'Unexpected layout')
        return torch.from_numpy(np.stack(tile.tiles(x['image']))).permute(0,3,1,2),x['image_id']


@torch.inference_mode()
def tile_pass(dest,model,ds):
    event(dest,'tiling',view='tiles',count=len(ds))
    loader=DataLoader(ds,batch_size=2,shuffle=False,num_workers=5,prefetch_factor=1,multiprocessing_context='spawn',
                      worker_init_fn=worker_init,pin_memory=True,generator=torch.Generator().manual_seed(42))
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    frames=[]
    times=[]
    for pixels,names in loader:
        x=pixels.reshape(-1,7,864,1536).contiguous().cuda(non_blocking=True)
        require(x.shape[0]==8,'Unexpected tile batch')
        if not frames:
            require(torch.isfinite(x).all().item() and ((x[:,5:]==0)|(x[:,5:]==1)).all().item(),'Invalid input')
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        pred=model(x)
        end.record()
        decoded=decode(pred)
        times.append(begin.elapsed_time(end))
        for j,n in enumerate(names):
            frames.append(dict(name=n,tiles=decoded[4*j:4*j+4]))
        if len(frames)%150==0:
            event(dest,'tile_progress',view='tiles',images=len(frames),seconds=round(time.monotonic()-start,1))
        del x,pred,pixels
    require([r['name'] for r in frames]==ds.names,'Different tiling roster')
    return frames,dict(images=len(ds),tiles=len(ds)*4,skip=667-len(ds),batches=len(times),
               forward_s=round(sum(times)/1000,4),wall_s=round(time.monotonic()-start,3),
               peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))


def raw_tiles(dest,info):
    path=dest/'tile_raw.json.gz'
    require(info['raw']['file']==path.name and sha(path)==info['raw']['sha256'],'Tile prediction integrity')
    with gzip.open(path,'rt') as f:
        return json.load(f)


def projected(data):
    return {row['name']:tile.project(row['tiles']) for row in data}


def archive_tiles(dest,model,ds):
    raw,info=tile_pass(dest,model,ds)
    info['raw']=tv.save_records(dest,'tile_raw',raw)
    require(raw_tiles(dest,info)==raw,'Tile replay')
    t=time.monotonic()
    boxes=projected(raw)
    info.update(project_s=round(time.monotonic()-t,4),boxes=sum(map(len,boxes.values())),
                projected=dv.digest(list(boxes.items())))
    dump(dest/'tiles.json',info)
    event(dest,'tiles_done',view='tiles',boxes=info['boxes'],forward_s=info['forward_s'])
    return info,boxes


def replay_tiles(dest,info):
    raw=raw_tiles(dest,info)
    require([r['name'] for r in raw]==TileFrames(v.prepared(0,'val')).names,'Tile names')
    boxes=projected(raw)
    require(dv.digest(list(boxes.items()))==info['projected'],'Projection changed')
    return boxes


def combine(base,boxes,mode):
    require(len(boxes)==618 and len(base)==667,'Partial tile experiment')
    results=[]
    for row in base:
        n=row['name']
        if n in boxes:
            y=tile.combine(row['pred'],boxes[n],mode)
            require(len(y)<=100 and all(u[5]>=w[5] for u,w in zip(y,y[1:])),'Unexpected ordering')
            if mode=='box':
                require([(q[0],q[5]) for q in y]==[(q[0],q[5]) for q in row['pred']],'Score drift')
            results.append(dict(name=n,pred=y))
        else:
            results.append(row)
    require(sum(r['name'] not in boxes for r in results)==49,'Wrong fallback count')
    return results

def run(root,dest):
    schedule=check_plan(root)
    job=check8(root)
    environment(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tile.self_test()
    t05.self_test()
    ref=tv.load_reference()
    cfg=tv.core.verify_run(tv.SOURCE)
    require(identity(cfg)==ref['config_sha256'] and sha(tv.SOURCE/'best.pt')==tv.WEIGHT,'S03 mismatch')
    require(space()>2.,'Disk budget')
    ctrl=references()
    ds=v.V2Dataset(0,'val',width=1536)
    selected=TileFrames(ds.data)
    require(ds.data.names==read(root/'roster.json')['val']==read(tv.SOURCE/'roster.json')['val'],
            'Fold drift')
    plan=dict(job=root.name,started=now(),code=sources(),schedule_sha256=sha(root/'schedule.json'),
              rule=schedule['rule'],t08_sha256=sha(root/'summary.json'),s03=ref['checkpoint'],
              input=v.INPUT_HASH,source=v.SOURCE_HASH,fold=0,gpu=torch.cuda.get_device_name(0),
              torch=str(torch.__version__),t08=job['checkpoints']['best'])
    dump(dest/'plan.json',plan)
    native=checked(OLD/'controls',ctrl['SA'])
    four=checked(OLD/'controls',ctrl['SD'])
    original=read(st.PARENT/'views.json')['views']
    first={k:load_predictions(st.PARENT,r) for k,r in original.items()}
    require(first['native']==native and t05.merge_views(first,ctrl['SD']['keys'],'weak4')==four,
            'Four-view S03 drift')
    del first
    ema=tv.core.read_checkpoint(tv.SOURCE,'best',cfg)['ema']
    model,geometry=tv.build(ema,1536)
    loader=make_loader(ds,8,8,42)
    single=tv.infer(dest,'native',model,loader,False,ref['scores'],geometry)
    del loader
    require(load_predictions(dest,single)==native,'Fresh S03 native differs')
    event(dest,'baseline_reproduced',view='native')
    info,boxes=archive_tiles(dest,model,selected)
    del model,ema
    gc.collect()
    torch.cuda.empty_cache()
    variants={'T09-A':single}
    bases={'native':native,'four':four}
    costs={'native':single['forward_s'],'four':ctrl['SD']['forward_s']}
    for key,(source,mode) in VARIANTS.items():
        start=time.monotonic()
        rows=combine(bases[source],boxes,mode)
        variants[key]=save_result(dest,key,rows,costs[source]+info['forward_s'],time.monotonic()-start,key)
    winner=max(VARIANTS,key=lambda k:variants[k]['scores']['map'])
    event(dest,'rechecking',variant=winner)
    replay=replay_tiles(dest,info)
    for key,(source,mode) in VARIANTS.items():
        require(combine(bases[source],replay,mode)==checked(dest,variants[key]),'T09 combination drift')
    require(sources()==plan['code'] and check_plan(root)==schedule,'Changed T09 logic')
    dump(dest/'summary.json',dict(**plan,winner=winner,tiles=info,variants=variants,replayed=True,finished=now()))
    event(dest,'completed',variant=winner,sha256=sha(dest/'summary.json'))


def start(label,fn):
    p=argparse.ArgumentParser()
    p.add_argument('--id',required=True)
    os.umask(0o077)
    root=folder(p.parse_args().id)
    with (HERE/'stage1/single_gpu.lock').open('rb') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest=root/label
        dest.mkdir(exist_ok=False)
        try:
            event(dest,'checking',pid=os.getpid())
            fn(root,dest)
        except BaseException as exc:
            event(dest,'failed',error=repr(exc))
            raise


if __name__=='__main__':
    start('T09',run)
