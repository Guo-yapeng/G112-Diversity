"""Class-conditioned four-sided distributional regression on aligned RGB, thermal and depth features."""
from prep44 import D,event,a,torch,math,np,time,r
from torch import nn
import torch.nn.functional as F
BATCH=96
EPOCHS=16
def conv(i,o,k=3,s=1):
    return nn.Sequential(nn.Conv2d(i,o,k,stride=s,padding=k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU())
def space(n):
    return ((torch.arange(n)+.5)/n-.5)*1.60
def square(n):
    h=space(n)
    return torch.stack(torch.meshgrid(h,h,indexing='xy'),dim=-1)[None]
class Edge(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('fine',square(96))
        self.register_buffer('middle',square(24))
        self.register_buffer('axis',space(48)[None,None,:])
        self.register_buffer('sides',torch.tensor([-.5,-.5,.5,.5])[None,:,None])
        self.low=nn.Sequential(conv(10,24,3,2),conv(24,32))
        self.pyramid=nn.ModuleList(conv(224,24,1) for _ in range(3))
        self.cond=nn.Sequential(nn.Linear(16,64),nn.SiLU(),nn.Linear(64,64))
        self.context=nn.Sequential(conv(72,64),conv(64,64))
        self.combine=nn.Sequential(conv(96,48),conv(48,32))
        self.attend=nn.Conv2d(32,4,1)
        self.read=nn.Sequential(nn.Conv1d(32,32,3,padding=1),nn.SiLU(),nn.Conv1d(32,1,1))
    def forward(self,raw,meta,maps,jitter=False,flipped=False,view=1.):
        n=len(meta)
        one=F.one_hot(meta[:,2].long(),12).float()
        side=meta[:,7:9]
        pos=meta[:,3:5]
        off,span=meta[:,9:11],meta[:,11:13]
        if jitter:
            mag=.025+.062*torch.rand(n,1,device='cuda')
            sh=torch.randn_like(off).clamp(-2,2)*mag
            sc=(torch.randn_like(off).clamp(-2,2)*mag*1.45).exp()
            flip=torch.rand(n,device='cuda')<.5
        else:
            sh=torch.zeros_like(off)
            sc=torch.ones_like(off)*view
            flip=torch.full((n,),flipped,device='cuda',dtype=torch.bool)
        sign=torch.stack([1-2*flip.float(),torch.ones_like(flip,dtype=torch.float32)],dim=1)
        cond=torch.cat([one,(side*sc).clamp(min=1.).log()-4,(pos-.5)*sign],1)
        target=torch.cat([(-.5-sh*sign)/sc+.5,(.5-sh*sign)/sc-.5],1)
        def grid(q):
            return ((sh-off)[:,None,None]+q*(sc*sign)[:,None,None])*2/span[:,None,None]
        def roi(x,g):
            return F.grid_sample(x.float(),g,padding_mode='border',align_corners=False)
        with torch.autocast('cuda',enabled=False):
            patch=roi(raw,grid(self.fine))/255.
            color=patch[:,:3]
            mean=color.mean(1,keepdim=True)
            edge=mean-F.avg_pool2d(mean,7,1,3,count_include_pad=False)
            mask=(patch[:,5:]>.8).float()
            texture=torch.cat([color*2-1,(color-color.mean((2,3),keepdim=True))*3,
                ((patch[:,3:5]-.5)*2*mask),edge*10,mask.mean(1,keepdim=True)],1)
        low=self.low(texture)
        middle=grid(self.middle)
        sem=torch.cat([roi(c(z),middle) for c,z in zip(self.pyramid,maps)],dim=1)
        deep=self.context(sem)+self.cond(cond)[:,:,None,None]
        mix=self.combine(torch.cat([low,F.interpolate(deep,size=(48,48),mode='bilinear',align_corners=False)],1))
        att=self.attend(mix)
        rows=[]
        for idx in range(4):
            dim=2+idx%2
            rows.append((mix*att[:,idx:idx+1].softmax(dim)).sum(dim))
        logits=self.read(torch.cat(rows,0)).float().reshape(4,n,48).transpose(0,1)
        rel=self.axis-self.sides
        logits=logits.masked_fill(rel.abs()>.34,-1e4)
        prob=logits.softmax(-1)
        offset=(prob*rel).sum(-1)
        dev=(prob*(rel-offset[:,:,None]).abs()).sum(-1)
        return offset,dev,logits,rel,target
def training_batch(bank,idx):
    raw,info,maps=bank
    return raw[idx],info[idx],tuple(t[idx] for t in maps)
@torch.no_grad()
def evaluate(net,query,queries,tag,epoch):
    start=time.time()
    raw,info,maps=query
    net.eval()
    outputs=[]
    for i in range(0,len(info),BATCH):
        sl=slice(i,i+BATCH)
        x=raw[sl].cuda()
        meta=info[sl].float().cuda()
        data=[z[sl].cuda() for z in maps]
        vals=[]
        for flip,scale in ((False,1.),(True,1.),(False,.94),(False,1.08)):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                delta,dev,*_=net(x,meta,data,False,flip,scale)
            if flip:
                delta=delta[:,[2,1,0,3]]*delta.new_tensor([-1,1,-1,1])
                dev=dev[:,[2,1,0,3]]
            vals.append(torch.cat([delta*scale+(scale-1)*net.sides.squeeze(-1),dev*scale],dim=1))
        outputs.append(torch.stack(vals,1).cpu().numpy())
    arr=np.concatenate(outputs)
    assert np.isfinite(arr).all()
    dst=D/f'{tag}_{epoch}.npz'
    with dst.open('xb') as f:np.savez_compressed(f,names=queries,meta=info.numpy(),est=arr)
    event('predicted',tag=tag,epoch=epoch,shape=arr.shape,sha=a.sha(dst),seconds=round(time.time()-start,1))
def train_edge(train,query,queries,tag):
    r.seed_all(4407)
    net=Edge().cuda().to(memory_format=torch.channels_last)
    raw,meta,maps=train
    bank=(raw.cuda(),meta.float().cuda(),[t.cuda() for t in maps])
    steps=len(raw)//BATCH
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=EPOCHS*steps,pct_start=.12,div_factor=12,final_div_factor=25)
    event('train',tag=tag,steps=steps,epochs=EPOCHS,seed=4407,code=a.sha(__file__))
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1,EPOCHS+1):
        start=time.time()
        net.train()
        stats=[]
        perm=torch.randperm(len(raw),device='cuda')[:steps*BATCH]
        for step,idx in enumerate(perm.split(BATCH)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                offset,dev,logits,rel,target=net(*training_batch(bank,idx),jitter=True)
            dist=target.clamp(-.30,.30)
            heat=(-.5*((dist[:,:,None]-rel)/.026)**2).softmax(-1)
            loss=-(heat*logits.log_softmax(-1)).sum(-1).mean()+5*F.smooth_l1_loss(offset,dist,beta=.025)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            stats.append([loss.item(),float(target.abs().mean()),float((offset.detach()-target).abs().mean())])
            if ep==1 and step in (0,9):
                event('first',step=step,loss=loss.item(),norm=float(norm),seconds=round(time.time()-start,1))
        event('epoch',tag=tag,epoch=ep,avg=np.mean(stats,axis=0).round(5).tolist(),
              seconds=round(time.time()-start,2),peak=round(torch.cuda.max_memory_allocated()/2**30,2))
        if ep in (8,16):
            ck=D/f'{tag}_{ep}.pt'
            with ck.open('xb') as f:torch.save(net.state_dict(),f)
            event('checkpoint',tag=tag,epoch=ep,sha=a.sha(ck))
            evaluate(net,query,queries,tag,ep)
