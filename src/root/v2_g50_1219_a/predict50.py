"""Paired query evaluation, no annotations. Retain only model outputs and gate summaries."""
from stem50 import (torch,a,np,event,sha,D,OUT,sys,os,Path,decode,start,time,json,Trunk)
from train50 import cache_read,grab,gpu,SEEDS,classifier
from model50 import QueryFusion,MODES,G50,corners
import argparse

def load_heads(folder,modes=MODES,seeds=SEEDS,full=False):
    heads={};weight=classifier(full)
    for mode in modes:
        members=[]
        for seed in seeds:
            path=folder/f'{mode}_{seed}.pt'
            ck=torch.load(path,map_location='cpu',weights_only=True)
            info=ck['info']
            assert info['mode']==mode and info['seed']==seed
            assert all(sha(D/k)==v for k,v in info['source'].items())
            head=QueryFusion(weight,mode)
            if not full:assert torch.equal(weight,ck['state']['classifier'])
            ck['state']['classifier']=weight
            head.load_state_dict(ck['state'],strict=True)
            members.append(head.eval().cuda())
        heads[mode]=members
    return heads

def top_indices(d):
    good=(corners(d['box']).clamp(0,1).view(len(d['box']),300,2,2).diff(dim=2)>0).all(-1).squeeze(-1)
    scores=d['logits'].sigmoid().masked_fill(~good.unsqueeze(-1),-1).flatten(1)
    idx=scores.argsort(dim=1,descending=True,stable=True)[:,:100]
    return torch.arange(len(idx),device=idx.device)[:,None],idx//12,idx%12

def as_rows(logits,boxes):return np.asarray(decode(dict(pred_logits=logits,pred_boxes=boxes)),dtype=np.float64)

@torch.no_grad()
def forward(d,heads,individual=True,seeds=SEEDS):
    z={};idx,q,c=top_indices(d)
    raw=d['logits'];box=d['box']
    z['base']=as_rows(raw,box)
    assert np.array_equal(z['base'][...,0],c.cpu().numpy())
    z['px']=d['scale'][idx,q].cpu().numpy()
    z['quality']=d['quality'][idx,q].float().cpu().numpy()
    for mode,models in heads.items():
        states=[h(d) for h in models]
        if individual:
            for seed,s in zip(seeds,states,strict=True):
                z[mode+str(seed)]=as_rows(s['pred_logits'],s['pred_boxes'])
        def avg(key):return torch.stack([p[key] for p in states],0).double().mean(0).float()
        l=avg('pred_logits');b=avg('pred_boxes')
        z[mode]=as_rows(l,b)
        z[mode+'_c']=as_rows(l,box)
        z[mode+'_b']=as_rows(raw,b)
        # The same query and same class, not the same row after re-sorting.
        delta=(l-raw)[idx,q,c]
        dif=(corners(b).clamp(0,1)-corners(box).clamp(0,1))[idx,q]
        z[mode+'_change']=torch.cat((delta[...,None],dif),-1).cpu().numpy()
        z[mode+'_gate']=avg('gate')[idx,q].cpu().numpy()
    return z

def collect(chunks,names,path):
    z={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    assert all(t.shape[:2]==(len(names),100) and np.isfinite(t).all() for t in z.values())
    for k,t in z.items():
        if t.shape[-1]==6 and t.ndim==3:
            assert (np.diff(t[...,5])<=0).all() and (t[...,3:5]>0).all()
            assert np.isin(t[...,0],range(12)).all() and t[...,1:].min()>=0 and t[...,1:].max()<=1
    if names==a.VAL:
        with np.load(Path(os.environ['G48'])/'ablate48.npz') as f:
            assert f['names'].tolist()==names
            hist=f['pred'][:,0]
            event('g48_comparison',exact=bool(np.array_equal(hist,z['base'])),max_diff=float(np.max(abs(hist-z['base']))))
            np.testing.assert_allclose(hist,z['base'],rtol=0,atol=1e-6)
    with path.open('xb') as f:np.savez_compressed(f,names=names,**z)
    event('archive',path=str(path),sha=sha(path),fields=list(z))
    return z

def validation(folder,modes=MODES,seeds=SEEDS):
    lock=start();tic=time.time()
    d=cache_read('val',a.VAL,300)
    heads=load_heads(folder,modes,seeds)
    chunks=[]
    for i in range(0,len(a.VAL),32):
        x=gpu(grab(d,slice(i,i+32)))
        chunks.append(forward(x,heads,seeds=seeds))
        if i%160==0:event('predict',i=i,sec=round(time.time()-tic,2))
    collect(chunks,a.VAL,folder/'val.npz')
    event('done',sec=round(time.time()-tic,2))

if __name__=='__main__':
    validation(D/(sys.argv[1] if len(sys.argv)>1 else 'primary'))
