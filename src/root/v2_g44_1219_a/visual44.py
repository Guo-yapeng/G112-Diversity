"""Candidate descriptors. Use a fixed COCO model for comparable test/validation vectors."""
from chips44 import D,a,m,torch,fcntl,loadboxes,chips,r,time,np,event
from torch.nn.functional import normalize
import json
@torch.no_grad()
def describe(net,rows):
    raw,meta=rows
    features=[]
    for j,x in enumerate(raw.split(96)):
        x=x.cuda().float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):
            # Same representation in both arms. The three-modal detector supplies
            # the candidates. COCO semantic features complement the native sensors.
            z=net.detector.backbone(((x[:,:3].float().contiguous()-net.mean)/net.std))
        feat=[]
        for t in z:
            t=t.float()
            d=t.shape[-1]//4
            center=t[:,:,d:-d,d:-d].mean((2,3))
            avg=t.mean((2,3))
            peak=t[:,:,d:-d,d:-d].amax((2,3))
            feat.extend([normalize(center),normalize(center-avg),.5*normalize(peak)])
        s=x[:,:,50:-50,50:-50]
        c=s.mean((2,3)); std=s.flatten(2).std(-1)
        aux=torch.cat([c,std,c-x.mean((2,3)),x.flatten(2).std(-1)],1)
        features.append((torch.cat(feat,1).cpu(),aux.cpu()))
        if j==0: event('batch',n=len(raw),dim=sum(t.shape[1] for t in feat))
    f,t=zip(*features)
    return torch.cat(f),torch.cat(t),meta
def save(tag,names,T,train,query):
    f,u,y=train
    q,w,ids=query
    mean=f.mean(0)
    _,s,R=torch.pca_lowrank((f-mean).cuda(),q=320,center=False,niter=3)
    R=R.cpu();s=s.cpu()
    basis=((f-mean)@R)
    mu=basis.std(0)
    X=normalize(basis/mu.pow(.35))
    Q=normalize((q-mean)@R/mu.pow(.35))
    label=y[:,2].long()
    y1=torch.nn.functional.one_hot(label,12).float()
    # Per-class one-vs-rest supervised ridge, no labels from queries.
    reg=torch.linalg.solve(X.T@X+torch.eye(320)*1.5,X.T@y1)
    ridge=Q@reg
    neigh=[]
    for k in range(12):
        sim=Q@X[label==k].T
        neigh.append(torch.stack([sim.max(1).values,sim.topk(min(5,sim.shape[1])).values.mean(1)],1))
    knn=torch.stack(neigh,1)
    path=D/f'vision_{tag}.npz'
    with path.open('xb') as fh:np.savez_compressed(fh,names=names,info=ids.numpy(),aux=w.numpy(),
        features=q.half().numpy(),knn=knn.numpy(),ridge=ridge.numpy())
    event('vision',tag=tag,labels=len(label),n=len(q),sha=a.sha(path),sec=round(time.time()-T,2))
def main():
    lock=(a.W/'stage1/single_gpu.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r.environment(441)
    T=time.time()
    net,_,proof=m.build(a.G28/'deimv2',a.G28/'model.safetensors')
    event('v44',code=a.sha(__file__),coco=proof['sha256'])
    net.eval().cuda().requires_grad_(False)
    va,te=loadboxes()
    tr=describe(net,chips(a.TR))
    assert len(tr[0])==9910
    hold=describe(net,chips(a.VAL,va))
    save('fold',a.VAL,T,tr,hold)
    # Train the test variant separately on all 2,000 training images.
    add=describe(net,chips(a.VAL))
    full=tuple(torch.cat([v,w]) for v,w in zip(tr,add))
    assert len(full[0])==14498
    tst=describe(net,chips(a.TEST,te))
    save('full',a.TEST,T,full,tst)
    event('finished',sec=round(time.time()-T,2))
if __name__=='__main__':main()
