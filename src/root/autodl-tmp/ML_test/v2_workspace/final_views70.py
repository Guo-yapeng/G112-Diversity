"""Offline D-FINE test passes using the v2 input pipeline and two preselected full-data EMAs."""
import fcntl
import gc
import hashlib
import os
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time

import cv2 as cv
import numpy as np
import torch

import full_train as ft
import t12_views as tv
import t09_tiles as tile
import v2_entry as v
from v2_entry import require, sha
from v2_run import dump, environment, event, identity, read, now, space
from v2_validate import decode
from train_prep import modalities as m

ROOT = v.HERE/'full_runs/full_v2_f01e20_f02_1217_a'
DEST = ROOT/'test70'
TEST = v.PROJECT/'datasets/test'
MODELS = {
    'F02': (ROOT/'branch70/F02', 'epoch_006_ema', '96dcc4b90d2b1609f367e3fa563f50e42f2ac45c6f34f84f6a173daabc339848'),
    'F01': (ROOT/'F01', 'epoch_070_ema', 'ad3fe10494bc66c1741edc6a726de8f6f694b533336e3d1c769596c0bfb1d308')}
NAMES_HASH = '2ee74829dedb862e28418a0c9d02a400125e1b06e5070f7ed9ef62e79009cbc3'
SOURCE = Path(__file__).resolve()


def unpack(folder, name):
    jpg = name.lower().endswith('.jpg')
    def load(kind):
        path = folder/kind/name
        require(path.resolve(strict=True)==path and path.is_file(), 'Invalid input path')
        raw = path.read_bytes()
        im = cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_UNCHANGED)
        require(im is not None, 'Bad image')
        return im, hashlib.sha256(raw).hexdigest()
    (rgb,a),(raw,b),(dep,c) = (load(d) for d in ('visible','infrared','depth'))
    size = (360,640) if jpg else (1080,1920)
    require(raw.shape==rgb.shape==(*size,3) and rgb.dtype==raw.dtype==np.uint8 and dep.shape[:2]==size
            and (dep.dtype,dep.ndim)==((np.uint8,3) if jpg else (np.uint16,2)), 'Unexpected image format')
    ir = cv.cvtColor(raw,cv.COLOR_BGR2GRAY)
    if jpg:
        dep = cv.cvtColor(dep,cv.COLOR_BGR2GRAY)
    im, dm = m.ir_mask(raw,ir,jpg), m.depth_mask(dep,jpg)
    lo, hi = m.limits(ir,im)
    return (cv.cvtColor(rgb,cv.COLOR_BGR2RGB),ir,dep,im,dm,lo,hi,jpg), (a,b,c)


def project(data, width):
    rgb,ir,dep,im,dm,lo,hi,jpg = data
    size = (width,width*9//16)
    def resize(x, mode=cv.INTER_NEAREST_EXACT):
        return x if width==rgb.shape[1] else cv.resize(x,size,interpolation=mode)
    color = resize(rgb,cv.INTER_AREA if width<rgb.shape[1] else cv.INTER_LINEAR).astype(np.float32)/255
    irx = resize(m.ir_values(ir,lo,hi))
    dx = m.depth_values(resize(dep),jpg)
    a,b = (resize(y)==255 for y in (im,dm))
    irx[~a]=0
    dx[~b]=0
    return np.dstack((color,irx,dx,a,b)).astype(np.float32,copy=False)


def verify_projection():
    base = v.prepared(0,'full')
    checked = 0
    for ext in ('.jpg','.png'):
        idx = next(i for i,n in enumerate(base.names) if n.lower().endswith(ext))
        data,_ = unpack(v.RAW,base.names[idx])
        for width in (1024,1536,2048,None):
            sample = base.get(idx,width=width,augment_seed=None,weak_depth=0.)
            x = project(data, width or data[0].shape[1])
            require(sample['channels']==v.CHANNELS and np.array_equal(x,sample['image']), 'v2 projection discrepancy')
            checked+=1
    return checked


def preload(names):
    memory = {}
    hashes = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,(name,(data,digests)) in enumerate(zip(names,pool.map(lambda n:unpack(TEST,n),names)),1):
            memory[name] = data
            hashes[name] = digests
            if i%250==0:
                event(DEST,'input_ready',images=i)
    dump(DEST/'inputs.json',hashes)
    return memory, identity(hashes)


def batches(data,names,width,tiles):
    def sample(name):
        pixels = project(data[name],width if not tiles else 1920)
        if tiles:
            return torch.from_numpy(np.stack(tile.tiles(pixels))).permute(0,3,1,2)
        return torch.from_numpy(pixels).permute(2,0,1)
    batch = 2 if tiles else 8
    with ThreadPoolExecutor(max_workers=6) as pool:
        todo = deque()
        for i,name in enumerate(names):
            todo.append(pool.submit(sample,name))
            if len(todo)==batch*3:
                yield names[i+1-len(todo):i+1-len(todo)+batch], torch.stack([todo.popleft().result() for _ in range(batch)])
        while todo:
            start = len(names)-len(todo)
            yield names[start:start+batch], torch.stack([todo.popleft().result() for _ in range(min(len(todo),batch))])


@torch.inference_mode()
def forward(model,x,flip):
    out = model(x.flip(-1) if flip else x)
    preds = decode(out)
    return tv.unflip(preds) if flip else preds


def execute(data,names,states,width,views,tiles=False):
    arms = ['F02'] if tiles else list(states)
    models = {a:tv.build(states[a],width)[0] for a in arms}
    results = {(a,key):[] for a in arms for key in views}
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    event(DEST,'view_start',views=list(views),arms=arms,frames=len(names))
    count = 0
    for frame_ids,pixels in batches(data,names,width,tiles):
        x = pixels.reshape(-1,7,width*9//16,width).contiguous().cuda()
        require(len(x)==len(frame_ids)*(4 if tiles else 1), 'Bad batch')
        if count==0:
            require(torch.isfinite(x).all().item() and ((x[:,5:]==0)|(x[:,5:]==1)).all().item(),'Invalid inputs')
        for a in arms:
            for key in views:
                boxes = forward(models[a],x,key=='flip')
                require(len(boxes)==len(x), 'Decode count')
                for i,n in enumerate(frame_ids):
                    row = dict(name=n,tiles=boxes[4*i:4*i+4]) if tiles else dict(name=n,pred=boxes[i])
                    results[a,key].append(row)
        count+=len(frame_ids)
        del x,pixels
        if count%200==0 or count==len(names):
            event(DEST,'progress',views=list(views),frames=count,seconds=round(time.monotonic()-start,2))
    elapsed = time.monotonic()-start
    peak = round(torch.cuda.max_memory_allocated()/2**30,3)
    del models
    gc.collect()
    torch.cuda.empty_cache()
    info = {}
    for (a,key),rows in results.items():
        require([r['name'] for r in rows]==names, 'Changed view roster')
        tag = a+'_'+key
        info[tag] = dict(snapshot=tv.save_records(DEST,tag,rows),images=count,width=width,flip=key=='flip')
        dump(DEST/(tag+'.json'),info[tag])
    event(DEST,'saved',keys=list(info),seconds=round(elapsed,2),peak_gib=peak)
    return info


def run():
    environment(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cv.setNumThreads(1)
    require(space()>3.5,'Disk headroom')
    require(tv.PLAN==[('native',1536,False),('flip',1536,True),('small',1024,False),('large',2048,False)],'View plan')
    require(sha(ROOT/'branch70/complete.json')=='764f6a74eee0ea99499b7d7758b2c9f5804c90e972b0a3dc6d444f3a9cc50e26'
            and sha(ROOT/'continue72/complete.json')=='4b4199b85fa50d0a6e6ed0696eae1574d56bc8862850e3c756e272f3645d664f','Completion records')
    ft.check_sources(ROOT,read(ROOT/'inputs.json'))
    tile.self_test()
    event(DEST,'input_parity')
    checked = verify_projection()
    names = sorted(p.name for p in (TEST/'visible').iterdir())
    require(len(names)==1000 and len({Path(n).stem.casefold() for n in names})==1000 and
            hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest()==NAMES_HASH and
            all(sorted(p.name for p in (TEST/d).iterdir())==names for d in ['depth','infrared']), 'Test roster')
    frames = [n for n in names if n.lower().endswith('.png')]
    require(len(frames)==845,'High-resolution roster')
    refs,states = {},{}
    for arm,(folder,tag,digest) in MODELS.items():
        cfg = read(folder/'config.json')
        meta = read(folder/(tag+'.json'))
        require(meta['sha256']==digest and cfg['v2']==v.INPUT_HASH and cfg['train_labels']=='v2'
                and cfg['split']=='full' and cfg['exp']==arm and meta['kind']=='ema','Incorrect input model')
        obj = ft.checkpoint(folder,tag,cfg)
        require(obj['epoch']==(70 if arm=='F01' else 6),'Wrong selected epoch')
        states[arm] = obj['ema']
        refs[arm] = meta
    code = {p.name:sha(p) for p in (SOURCE,v.HERE/'t12_views.py',v.HERE/'t09_tiles.py',v.HERE/'v2_validate.py',
                                     v.HERE/'train_prep/modalities.py',v.HERE/'train_prep/dataset.py')}
    shutil.copyfile(SOURCE,DEST/SOURCE.name)
    plan = dict(started=now(),source=refs,code=code,names_sha256=NAMES_HASH,views=tv.PLAN,images=1000,
                tile_images=845,tiles=3380,skip=155,fp32=True,tf32=False,batch=8,parity=checked,
                outputs={'SD':'F01 four views','T10-C':[4,7,8,9],'X-8':[4,7]},v2=v.INPUT_HASH)
    dump(DEST/'plan.json',plan)
    event(DEST,'verified',parity=checked,images=len(names))
    data,digest = preload(names)
    saved = {}
    for width,views in [(1536,['native','flip']),(1024,['small']),(2048,['large'])]:
        saved.update(execute(data,names,states,width,views))
    saved.update(execute(data,frames,states,1536,['tiles'],True))
    require(len(saved)==9 and all(sha(DEST/r['snapshot']['file'])==r['snapshot']['sha256'] for r in saved.values()),'View checksums')
    require(sha(SOURCE)==code[SOURCE.name] and all(sha(d/(tag+'.pt'))==h for d,tag,h in MODELS.values()),'Source drift')
    dump(DEST/'complete.json',dict(finished=now(),plan=plan,input_digest=digest,views=saved,free_gib=space()))
    event(DEST,'completed',receipt=sha(DEST/'complete.json'))


if __name__=='__main__':
    os.umask(0o077)
    require(DEST.resolve()==DEST and TEST.resolve()==TEST,'Paths')
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        DEST.mkdir(mode=0o700,exist_ok=False)
        event(DEST,'checking',pid=os.getpid())
        try:
            run()
        except BaseException as exc:
            event(DEST,'failed',error=repr(exc))
            raise
