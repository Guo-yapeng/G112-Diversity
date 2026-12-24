"""Frozen G45-Rank inputs and remote project conventions. Run in the mltest env."""
from pathlib import Path
from functools import lru_cache
import os, sys, csv, json, hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
D=Path(__file__).resolve().parent
R=Path('/root/autodl-tmp/ML_test')
W=R/'v2_workspace'
run=lambda n:Path('/root')/f'v2_g{n}_1219_a'
G45,G47,G48=map(run,(45,47,48))
os.environ.update({k:str(v) for k,v in dict(G31=run(31),G32=Path('/root/v2_g32_1219_b'),G45=G45,SUB36=run('36_submit')).items()})
sys.path[:0]=list(map(str,(W,G45,G47)))
import numpy as np
from scipy.special import expit,logit
from candidates45 import iou,corners,sha,load
import learn45,refit47,v2_metrics as met,g28_combine as exporter
BASE='G45-Rank'
CATS=met.CLASSES
SUB=R/'submissions/v2_g49_1219'

def save_csv(file,rows):
    with (D/file).open('w',encoding='utf-8-sig',newline='') as f:
        o=csv.DictWriter(f,fieldnames=list(rows[0]));o.writeheader();o.writerows(rows)

def save(file,obj):
    (D/file).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

@lru_cache(None)
def frozen(split):
    assert split in ('val','test')
    names,_,_=load(split)
    pin={r['name']:r['sha256'] for r in map(json.loads,(G45/'rank.log').read_text().splitlines()) if r['event']=='saved'}
    source=G45/f'{split}_rank.npz'
    assert sha(source)==pin[split]
    with np.load(source) as f: p=f['rank']
    assert p.shape==(len(names),100,6) and np.all(np.diff(p[...,5],axis=1)<=0)
    assert np.isfinite(p).all() and (p[...,3:5]>0).all() and np.isin(p[...,0],range(12)).all()
    stems={Path(n).stem for n in names}
    if split=='test':
        assert len(stems)==len(names)==1000
        for mod in ['visible','depth','infrared']:
            files=list((R/'datasets/test'/mod).glob('*'))
            assert len(files)==1000 and {x.stem for x in files}==stems
    support=[]
    data=[json.loads((run(38)/f'{split}_{s}.json').read_bytes()) for s in ('support','more')]
    held=set(names) if split=='val' else set()
    for name,a,b in zip(names,*data,strict=True):
        assert name==a['name']==b['name']
        links={r['ref'] for r in a['support']+b['support'] if r['ref'] not in held and r['corr']>=.58 and r['inliers']>=15}
        assert name not in links
        support.append(len(links))
    assert (sum(map(bool,support)),sum(support))==((111,168) if split=='val' else (803,4377))
    p.flags.writeable=False
    return names,p,np.array(support)>0

@lru_cache(None)
def validation():
    names=frozen('val')[0]
    scenes,ids,_,gt=learn45.layout(names)
    src=R/'datasets/train/labels'
    raw=[np.fromstring((src/Path(n).with_suffix('.txt')).read_text(encoding='utf-8-sig'),sep=' ').reshape(-1,5) for n in names]
    assert sum(map(len,raw))==4608 and sum(map(len,gt))==4588
    assert len(set(zip(scenes,ids)))==len(set(scenes))==291 and set(ids)==set(range(5))
    with np.load(G45/'rank_weights.npz') as f: assert np.array_equal(f['folds'],ids)
    return dict(official=raw,v2=gt),scenes,ids

def assess(p,y,mask=None):
    names=frozen('val')[0]
    seq=(dict(name=n,pred=a,gt=g) for j,(n,a,g) in enumerate(zip(names,p,y,strict=True)) if mask is None or mask[j])
    r=met.evaluate(seq)
    assert r['invalid_pred']==r['truncated_pred']==0
    return r

def assign(pred,gt,verify=False):
    """Greedy by descending score, with GT identity retained. Check against project metric."""
    assert np.all(np.diff(pred[:,5])<=0)
    ov=iou(pred,gt)
    sim=ov*(pred[:,None,0]==gt[None,:,0])
    ids=np.full((len(pred),10),-1,dtype=int)
    used=np.zeros((len(gt),10),bool)
    for i in np.flatnonzero(sim.max(1,initial=0)>=.5):
        for j in np.argsort(sim[i],kind='stable')[::-1]:
            if sim[i,j]<.5:break
            take=(sim[i,j]>=met.IOU)&~used[j]&(ids[i]<0)
            ids[i,take]=j
            used[j]|=take
    if verify:
        for c in np.unique(pred[:,0]):
            keep=pred[:,0]==c
            assert np.array_equal(ids[keep]>=0,met._match(pred[keep],gt[gt[:,0]==c]))
    return ids,used,ov

def sort(p):
    return np.take_along_axis(p,np.argsort(-p[...,5],axis=1,kind='stable')[...,None],axis=1)

def targets(p,y):
    return np.stack([assign(a,g,True)[0]>=0 for a,g in zip(p,y,strict=True)])

if __name__=='__main__':
    met.self_test()
    names,p,ref=frozen('val')
    test=frozen('test')
    y,scenes,folds=validation()
    meta={'rosters':{},'scores':{},'fold_images':np.bincount(folds).tolist(),'scenes':len(set(scenes))}
    for tag in ['val','test']:
        n,z,r=frozen(tag)
        meta['rosters'][tag]=dict(images=len(n),matched=int(r.sum()),rank=sha(G45/f'{tag}_rank.npz'),names=hashlib.sha256('\n'.join(n).encode()).hexdigest())
    for k,g in y.items():
        r=assess(p,g);meta['scores'][k]=r
        print(k,r['gt'],[round(100*r[u],5) for u in ('map','ap50','ap75')],targets(p,g).sum((0,1)))
    save('baseline.json',meta)
