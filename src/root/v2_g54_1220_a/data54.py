import copy,os,hashlib,shutil,fcntl
from pathlib import Path
import numpy as np
import v2_entry as v, v2_run as r, g28_train as g
from v2_entry import require as check
D=Path(os.environ['G54']); C=Path(os.environ['CACHE54']); S=Path(os.environ['G51']); O=g.O
EPOCHS=(4,8,12,16,20,24)
PINS={'Hard':'e0362082102d936143958243ce8ec96000c9b596f482b56453b6511a64240bb9','Distribution':'47189eb318edca2ca79cda79cbdd1e2110401301244fdad11092fe7e042ab8f0','Random':'054b9e5e7ec0b685d77a537570bde892c66bfaa3c585f61d6b6b12d5b119c82f'}
COUNTS={'Hard':(9910,4588),'Random':(9629,4869),'Distribution':(9964,4534)}
def digest(path):
    check(path.resolve(strict=True)==path,'unsafe path')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()
def acquire():
    f=(v.HERE/'stage1/single_gpu.lock').open('rb');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def space():
    free=[round(shutil.disk_usage(k).free/2**30,2) for k in (D,C)]
    check(min(free)>1.35,'low disk space');return free
def split(tag):
    path=S/(tag+'.json');check(digest(path)==PINS[tag],'changed roster');s=r.read(path)
    tr,va=set(s['train']),set(s['val']);refs=s['refs']
    check((len(tr),len(va))==(1333,667) and len(s['train'])+len(s['val'])==2000 and not tr&va and set(refs)==tr|va,'split overlap/size')
    for name,ls in refs.items():
        check(len(ls)==len(set(k[0] for k in ls)) and all(n in tr and n!=name and corr>=.58 and pts>=15 for n,corr,pts in ls),'reference leakage')
    check(sum(bool(refs[n]) for n in va)=={'Distribution':536,'Random':470,'Hard':113}[tag],'reference coverage drift')
    return s
def datasets(tag):
    s=split(tag);full=v.prepared(0,'full');check(set(s['refs'])==set(full.names),'wrong images')
    out=[]
    for role in ['train','val']:
        ds=copy.copy(full); ds.split=role;ds.names=s[role];ds.info={n:full.info[n] for n in ds.names}
        ds.templates={k:[n for n in ds.names if role=='train' and .25<float(ds.info[n][k+'_valid_ratio'])<.90] for k in ('ir','depth')}
        check(all(set(a)<=set(s['train']) for a in ds.templates.values()),'mask pool leakage');out.append(ds)
    groups=[{x.info[n]['scene_group'] for n in x.names} for x in out];overlap=len(groups[0]&groups[1])
    check(overlap==s['summary']['shared_scenes'] and (overlap==0)==(tag=='Hard'),'scene audit')
    check(tuple(sum(int(ds.info[n]['output_boxes']) for n in ds.names) for ds in out)==COUNTS[tag],'label counts')
    return out
def plan(tag,tr,va):
    old=r.read(O/'B/plan.json'); src={s:digest(v.HERE/s) for s in g.SOURCES}
    check(old['code']==src and old['data']==v.INPUT_HASH and old['raw']==v.SOURCE_HASH,'input code drift')
    check(digest(O/'model.safetensors')==g.m.COCO_SHA256==old['coco_sha'],'bad init')
    order=g.ViewOrder(tr,g.SEED,True); sampling={}
    for e in range(1,25):
        a=order.reset(e);check(a['samples']==1344 and all(0<=int(i)<len(tr) and ep==e and occ in (0,1) for i,ep,occ in order.keys),'order')
        sampling[str(e)]=a
    cfg=dict(run='G54-'+tag,split_sha=PINS[tag],base=src,files={n:digest(D/n) for n in ['data54.py','train54.py','protocol54.md','env54.sh']},data=v.INPUT_HASH,raw=v.SOURCE_HASH,counts=list(COUNTS[tag]),train=len(tr),val=len(va),template_counts={k:len(b) for k,b in tr.templates.items()},seed=g.SEED,hw=list(g.HW),channels=list(v.CHANNELS),sampling=sampling,init='DEIMv2-L COCO only',revision=g.p.REV,sha256=g.m.COCO_SHA256,commit=g.p.CODE,archive=g.p.TAR,micro=g.MICRO,acc=g.ACC,steps=g.PER,peak=g.PEAK,optimizer='AdamW fused, clip=0.1; G28 schedule and EMA',train_precision='BF16 forward FP32 loss; BN stats fixed',epochs=24,eval_epochs=list(EPOCHS),eval='FP32, TF32 off, top100 no augmentation',primary=20,device=g.torch.cuda.get_device_name(),torch=str(g.torch.__version__))
    return cfg,order
