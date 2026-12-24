"""Three independently fitted heads; query/ROI/sensor data from official COCO, no tuned project weights."""
from memory52 import *
from extract51 import CACHE
from curve51 import start,gt,read,m
from train50 import supervision
from torch import nn
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
SEED=5202;TAGS=('Hard','Random','Distribution')
def net():
    h=nn.Sequential(nn.Linear(572,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,128),nn.GELU(),nn.Linear(128,12))
    nn.init.constant_(h[-1].bias,-4.5);return h
def unpack(z,b):
    q,r,c,s=z.split([224,224,80,36],dim=-1)
    geom=torch.cat([b[...,:2],b[...,2:].clamp_min(1e-4).log()*.25],-1)
    return torch.cat([F.layer_norm(q,(224,)),F.layer_norm(r,(224,)),(c+6)*.25,(s-.5)*2,geom,(c.amax(-1,keepdim=True)*.5).expand(-1,-1,4)],-1)
def train(tag,ns,x,b,z):
    split=roster(tag);tr=split['train'];assert set(tr).isdisjoint(split['val']) and len(tr)==1333
    ids={n:i for i,n in enumerate(ns)};it=torch.tensor([ids[n] for n in tr],device=x.device)
    # Training target construction sees only this arm's own training roster.
    raw=[gt(n,'v2') for n in tr];score=z[it,:,448:528].amax(-1,keepdim=True).expand(-1,-1,12).cpu().contiguous()
    y=supervision(dict(box=b[it].cpu(),logits=score),raw)['cls'].to(x.device)
    assert y.shape==(1333,300,12) and (y.sum((0,1))>0).all()
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED);h=net().to(x.device)
    opt=torch.optim.AdamW(h.parameters(),lr=.002,weight_decay=.01);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=.0001)
    init=hashlib.sha256(b''.join(v.cpu().numpy().tobytes() for v in h.state_dict().values())).hexdigest()
    for ep in range(12):
        h.train();losses=[]
        for k in torch.as_tensor(rng.permutation(len(tr)),device=x.device).split(32):
            out=h(x[it[k]]);t=y[k];pos=t>0;w=torch.where(pos,.5+t*.5,.75*out.sigmoid().detach().square())
            loss=(w*F.binary_cross_entropy_with_logits(out,t,reduction='none')).sum()/pos.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(h.parameters(),3.0);opt.step();losses.append(loss.detach())
        schedule.step();v=torch.stack(losses).mean().item();assert np.isfinite(v)
        if ep in (0,11):event('fit',split=tag,epoch=ep+1,loss=v,init=init[:12])
    dest=HERE/(tag+'_head.pt');checkpoint=dict(split=tag,seed=SEED,epochs=12,initial=init,roster=sha(G51/(tag+'.json')),source=m.COCO_SHA256,head=h.cpu().state_dict())
    with dest.open('xb') as f:torch.save(checkpoint,f)
    model=net();model.load_state_dict(torch.load(dest,map_location='cpu',weights_only=True)['head']);model=model.eval().to(x.device);h=h.eval().to(x.device)
    with torch.no_grad():
        torch.testing.assert_close(model(x[:4]),h(x[:4]),atol=0,rtol=0)
        logits=torch.cat([model(part) for part in x.split(48)]);assert torch.isfinite(logits).all()
        return init,retrieve(tag,ns,z[...,:224],logits,b)
def evaluate(job):
    tag,p=job;return score('Probe',tag,p)
def main():
    lock=start();torch.set_num_threads(2);met.self_test();receipt=read(G51/'coco.json')
    assert sha(CACHE)==receipt['sha'] and receipt['source']==m.COCO_SHA256
    with np.load(CACHE) as f:
        assert f['official'].item()==m.COCO_SHA256;ns=f['names'].tolist();assert ns==sorted(a.ALL)
        z=torch.from_numpy(f['z']).cuda().float();b=torch.from_numpy(f['b']).cuda().float()
    x=unpack(z,b);assert x.shape==(2000,300,572) and torch.isfinite(x).all()
    outputs=[train(tag,ns,x,b,z) for tag in TAGS];assert len(set(u for u,_ in outputs))==1
    del x,z,b;torch.cuda.empty_cache();lock.close();event('all_heads_replayed')
    with ProcessPoolExecutor(3,mp_context=mp.get_context('spawn')) as pool:
        res=list(pool.map(evaluate,[(k,p) for k,(_,p) in zip(TAGS,outputs)]))
    table('probe.csv',[u for row in res for u in row]);event('done')
if __name__=='__main__':main()
