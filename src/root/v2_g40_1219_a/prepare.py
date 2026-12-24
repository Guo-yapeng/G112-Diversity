"""Read the same G21 v2 mask projection used by G29, in isolated process memory."""
import time,os,sys,gzip,json,csv,hashlib,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor as Pool
import numpy as np,cv2 as cv
cv.setNumThreads(1)
HERE=Path(__file__).resolve().parent
ROOT=Path('/root/autodl-tmp/ML_test/v2_workspace')
sys.path.insert(0,str(ROOT))
import g21_ir
from train_prep import modalities as m
V2=ROOT/'processed_data/v2'
DATA=ROOT.parent/'datasets'
MM={r['image_id']:r for r in csv.DictReader((V2/'metadata/images.csv').open(encoding='utf-8-sig'))}
assert len(MM)==2000
def loadboxes():
    a=Path('/root/v2_g28_1219_a/round24/paired_020/Protect.json.gz')
    b=Path('/root/v2_g29_1219_a/export/exports/G29-Protect/results.zip')
    va={r['name']:np.array(r['pred']) for r in json.load(gzip.open(a))}
    te={}
    names=sorted(p.name for p in (DATA/'test/visible').glob('*') if p.suffix in ('.jpg','.png'))
    with zipfile.ZipFile(b) as z:
        assert len(z.namelist())==len(names)==1000 and z.testzip() is None
        for name in names:te[name]=np.fromstring(z.read(Path(name).stem+'.txt').decode(),sep=' ').reshape(100,6)
    assert not set(te)&set(MM) and len(va)==667 and set(va)=={k for k,r in MM.items() if r['val_fold']=='0'}
    assert not {MM[n]['scene_group'] for n in va}&{MM[n]['scene_group'] for n in set(MM)-set(va)}
    return va,te
N=112
offs=np.float32(((np.arange(N)+.5)/N-.5)*2.0)
def step(args):
    name,tag,boxes=args
    train=tag in ('train','hold')
    raw,dig=g21_ir.unpack(DATA/('test' if tag=='test' else 'train'),name)
    rgb,ir,dep,im,dm,lo,hi,jpg=raw
    if train:
        for typ,ma in [('infrared',im),('depth',dm)]:
            old=cv.imread(str(V2/'masks'/typ/Path(name).with_suffix('.png')),0)
            assert np.array_equal(old,ma),(name,typ)
        ann=np.fromstring((V2/'labels'/Path(name).with_suffix('.txt')).read_text(encoding='utf-8-sig'),sep=' ').reshape(-1,5)
        ids=np.arange(len(ann))
    else:
        # Geometry only. Predictions below this low cutoff retain their original coordinates.
        ids=np.flatnonzero((boxes[:,5]>.009)&(~np.isin(boxes[:,0],(7,11))))
        ann=boxes[ids,:5]
    if not len(ann):return None
    h,w=rgb.shape[:2]
    cx,cy,bw,bh=np.float32(ann[:,1:5]*[w,h,w,h]).T
    x=np.broadcast_to((cx[:,None]+bw[:,None]*offs)[:,None,:],(len(ann),N,N)).copy().reshape(-1,N)-.5
    y=np.broadcast_to((cy[:,None]+bh[:,None]*offs)[:,:,None],(len(ann),N,N)).copy().reshape(-1,N)-.5
    def read(a,method=cv.INTER_NEAREST):
        return cv.remap(a,x,y,method,borderMode=cv.BORDER_REPLICATE)
    color=read(rgb,cv.INTER_LINEAR)
    mi,md=read(im)==255,read(dm)==255
    ix=m.ir_values(read(ir),lo,hi);dx=m.depth_values(read(dep),jpg)
    mat=np.dstack([color, np.where(mi,ix*255,0).round().astype('uint8'), np.where(md,dx*255,0).round().astype('uint8'),mi.astype('uint8')*255,md.astype('uint8')*255])
    frame=mat.reshape(len(ann),N,N,7)
    info=np.column_stack((ids,ann,bw,bh))
    return frame,info
def collect(tag,names,boxes):
    started=time.time()
    items=[(name,tag,None if boxes is None else boxes[name]) for name in names]
    with Pool(10) as pool:
        rows=list(pool.map(step,items))
    ids=[i for i,obj in enumerate(rows) if obj is not None]
    arr=np.concatenate([rows[i][0] for i in ids])
    meta=np.concatenate([np.column_stack([np.full(len(rows[i][1]),i),rows[i][1]]) for i in ids])
    print('prepared',tag,len(names),arr.shape,'seconds',round(time.time()-started,1),flush=True)
    return dict(names=names,crops=arr,meta=meta)
def main():
    va,te=loadboxes()
    print('sources',len(va),len(te),flush=True)
    train=sorted(set(MM)-set(va))
    assert len(train)==1333
    bins={}
    for tag,n,boxes in [('train',train,None),('val',sorted(va),va),('hold',sorted(va),None),('test',sorted(te),te)]:
        bins[tag]=collect(tag,n,boxes)
    assert len(bins['hold']['meta'])==4588 and len(bins['train']['meta'])==9910
    deadline=time.time()+420
    while not (HERE/'run_now').exists():
        if time.time()>deadline:raise TimeoutError('No training driver')
        time.sleep(1)
    from roi import run
    run(bins)
if __name__=='__main__':main()
