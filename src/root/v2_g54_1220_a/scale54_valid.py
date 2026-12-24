"""Fixed, label-free proposal-scale audit. No tuning or adaptation to test frames."""
import time,sys,torch
from concurrent.futures import ThreadPoolExecutor
from data54 import *
from checks54 import table,t
import extract51 as off,stem50 as stem

# Only geometry statistic: select the best 15 proposals with positive dimensions.
# Never repair an invalid size by abs/clamping, and never change any scored predictions.
checks=[]
def features(z,b):
    check(z.shape==(len(b),300,564) and b.shape[1:]==(300,4),'COCO cache size')
    conf=z[:,:,448:528].astype('f').max(-1)
    valid=(b[:,:,2:]>0).all(2);idx=np.arange(len(z))[:,None]
    check(np.isfinite(b).all() and np.isfinite(conf).all() and valid.sum(1).min()>=15,'invalid tensor or insufficient valid proposals')
    raw=np.argsort(-conf,axis=1,kind='stable')[:,:15];invalid=~valid[idx,raw]
    top=np.argsort(-np.where(valid,conf,-np.inf),axis=1,kind='stable')[:,:15]
    check(np.array_equal(top[~invalid.any(1)],raw[~invalid.any(1)]) and valid[idx,top].all(),'valid top-k ordering')
    checks.append([len(b),int((~valid).sum()),int(invalid.any(1).sum()),int(invalid[:,:5].sum()),int(invalid.sum())])
    boxes=b[idx,top,2:].astype('f');scale=(boxes[...,0]*1536*boxes[...,1]*864)**.5;score=1/(1+np.exp(-conf[idx,top]))
    check(np.isfinite(scale).all() and np.isfinite(score).all(),'proxy invalid');return scale,score

def cached():
    pin=r.read(S/'coco.json');check(pin['sha']==digest(off.CACHE) and pin['source']==g.m.COCO_SHA256 and pin['code']==digest(S/'extract51.py'),'COCO mismatch')
    with np.load(off.CACHE) as f:
        names=f['names'].tolist();check(sorted(t.a.ALL)==names and f['official'].item()==pin['source'],'COCO source')
        return names,*features(f['z'],f['b'])

@torch.inference_mode()
def test_features():
    file=D/'scale_test.npz';receipt=D/'scale_receipt.json';ns=t.a.TEST;check(ns==t.roster('TestFull')['val'] and len(ns)==1000 and not set(ns)&set(t.a.ALL),'test order')
    if receipt.exists():
        a=r.read(receipt);check(a['sha256']==digest(file) and a['code']==digest(Path(__file__).resolve()),'proxy drift')
        with np.load(file) as f:check(f['names'].tolist()==ns,'test drift');return ns,f['scale'],f['score']
    lock=acquire();r.environment(42);torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    net=off.original();h=hashlib.sha256();parts=[];tic=time.monotonic()
    with ThreadPoolExecutor(7) as pool:
        def submit(i):return [pool.submit(t.image,n) for n in ns[i:i+4]]
        jobs=[submit(j*4) for j in range(5)]
        for j in range(0,len(ns),4):
            batch=[q.result() for q in jobs.pop(0)];jobs.append(submit(j+20))
            for n,(_,hashes) in zip(ns[j:j+4],batch):h.update((n+' '+','.join(hashes)+'\n').encode())
            x=torch.stack([v for v,_ in batch]).cuda();parts.append(features(*off.features(net,x,j==0)))
            if (j+4)%200==0:print('scale proxy',j+4,round(time.monotonic()-tic,1))
    check(h.hexdigest()==stem.I.TEST_SHA,'test image integrity');scale,score=[np.concatenate(u) for u in zip(*parts)]
    r.write_atomic(file,lambda f:np.savez(f,names=ns,scale=scale,score=score))
    logs=dict(fields=['frames','bad_all_300','affected_frames','replaced_top5','replaced_top15'],train=checks[0],test=np.sum(checks[1:],0).tolist(),original=digest(D/'scale54.py'),code=digest(Path(__file__).resolve()),rule='stable top 15 with positive width and height before sqrt; size audit only')
    check(logs['train'][0]==2000 and logs['test'][0]==1000,'missing frames');r.dump(D/'scale_geometry.json',logs);print(logs,flush=True)
    r.dump(receipt,dict(sha256=digest(file),code=digest(Path(__file__).resolve()),official=g.m.COCO_SHA256,images=h.hexdigest(),test_gt=False));return ns,scale,score

def main(control):
    from scipy.stats import wasserstein_distance
    ns,scale,score=cached();index={n:j for j,n in enumerate(ns)};rows=[]
    groups={tag:np.array([index[n] for n in split(tag)['val']]) for tag in PINS}
    if not control:
        test,sz,prob=test_features();groups['TestFull']=np.arange(len(ns),len(ns)+len(test));scale=np.vstack((scale,sz));score=np.vstack((score,prob))
    for tag,idx in groups.items():
        for k in [5,15]:
            a=scale[idx,:k].ravel();conf=score[idx,:k].ravel();dist='' if control else wasserstein_distance(np.log2(a.clip(min=.01)),np.log2(sz[:,:k].ravel().clip(min=.01)))
            row=dict(split=tag,images=len(idx),topk=k,small_pct=100*(a<32).mean(),medium_pct=100*((a>=32)&(a<96)).mean(),large_pct=100*(a>=96).mean(),median=float(np.median(a)),avg_max_class_conf=conf.mean(),log2size_w1_vs_test=dist)
            rows.append(row);print(row,flush=True)
    table((D/('control' if control else 'P0'))/'scale_proxy.csv',rows)

if __name__=='__main__':main('--cpu' in sys.argv)
