"""Three-modal class-conditioned box refinement, isolated pilot and all-v2 refit."""
import numpy as np,torch,time,math,os,json,sys
from torch import nn
import torch.nn.functional as F
from pathlib import Path
here=Path(__file__).resolve().parent
torch.set_num_threads(2)
torch.backends.cudnn.benchmark=True
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
def unit(i,o,s=1):
    return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.BatchNorm2d(o),nn.SiLU())
class Side(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,32))
        self.low=nn.Sequential(unit(8,32,2),unit(32,32))
        self.mid=nn.Sequential(unit(32,48,2),unit(48,48),unit(48,48))
        self.deep=nn.Sequential(unit(48,80,2),unit(80,80),unit(80,64))
        self.mix=nn.Sequential(unit(144,48),unit(48,32),nn.Conv2d(32,4,1))
        self.register_buffer('grid',torch.linspace(-31/40,31/40,32)[None,None,:])
        self.register_buffer('sides',torch.tensor([-.5,-.5,.5,.5])[None,:,None])
    def forward(self,x,code):
        x=self.low(x)+self.embed(code)[:,:,None,None]
        a=self.mid(x)
        b=self.deep(a)
        h=self.mix(torch.cat((x,F.interpolate(a,scale_factor=2,mode='nearest'),F.interpolate(b,scale_factor=4,mode='nearest')),dim=1)).float()
        logits=torch.stack((h[:,0].mean(1),h[:,1].mean(2),h[:,2].mean(1),h[:,3].mean(2)),dim=1)
        return logits,(logits.softmax(-1)*self.grid).sum(-1)-self.sides.squeeze(-1)
def data(d):
    x=torch.from_numpy(d['crops']).cuda().permute(0,3,1,2)
    info=torch.from_numpy(d['meta']).cuda().float()
    c=F.one_hot(info[:,2].long(),12).float()
    dim=info[:,-2:].clamp(min=1).log()-4
    pos=info[:,3:5]-.5
    return x,torch.cat([c,dim,pos],1)
def aug(x,code,jitter=True,variant=0):
    n=len(x)
    grid=(torch.arange(64,device='cuda')-31.5)/40
    # In source crops one GT width corresponds to half of the source array.
    if jitter:
        shift=torch.randn(n,2,device='cuda').clamp(-2,2)*.063
        scale=1+(torch.randn(n,2,device='cuda').clamp(-2,2)*.093)
    else:
        shift=torch.zeros(n,2,device='cuda')
        scale=torch.ones_like(shift)
    gx=shift[:,0:1]+grid[None]*scale[:,0:1]
    gy=shift[:,1:2]+grid[None]*scale[:,1:2]
    mat=torch.stack([gx[:,None,:].expand(n,64,64),gy[:,:,None].expand(n,64,64)],dim=-1)
    crop=F.grid_sample(x.float(),mat,align_corners=False,padding_mode='border')/255.
    target=torch.cat([(-.5-shift)/scale+.5,(.5-shift)/scale-.5],1)
    if jitter:
        flip=torch.rand(n,device='cuda')<.5
        crop=torch.where(flip[:,None,None,None],crop.flip(3),crop)
        target=torch.where(flip[:,None],target[:,[2,1,0,3]]*target.new_tensor([-1,1,-1,1]),target)
        code=code.clone()
        code[:,12:14]+=scale.log()
        code[:,14]*=torch.where(flip,-1.,1.)
    elif variant==1:
        crop=crop.flip(3)
        code=code.clone()
        code[:,14]*=-1
    color=crop[:,:3]
    mods=crop[:,3:5]
    mask=(crop[:,5:]>0.8).float()
    if jitter:mask=mask*(torch.rand(n,2,1,1,device='cuda')>.12)
    if variant==2:mask=mask*0
    high=(color.mean(1,keepdim=True)-F.avg_pool2d(color.mean(1,keepdim=True),7,1,3,count_include_pad=False))*10
    col=(color-color.mean((2,3),keepdim=True))*4
    out=torch.cat([col,(mods-.5)*mask*2,mask,high.clamp(-3,3)],dim=1)
    return out.contiguous(memory_format=torch.channels_last),code,target
@torch.no_grad()
def infer(net,pool,variant=0):
    net.eval()
    x,y=pool
    vals=[]
    for a,b in zip(x.split(192),y.split(192)):
        batch,code,_=aug(a,b,False,variant)
        with torch.autocast(device_type='cuda',dtype=torch.float16):z,delta=net(batch,code)
        if variant==1:delta=delta[:,[2,1,0,3]]*delta.new_tensor([-1,1,-1,1])
        vals.append(torch.cat([delta,z.softmax(-1).amax(-1)],-1))
    result=torch.cat(vals).cpu().numpy()
    assert np.isfinite(result).all()
    return result
def train(stage,tr,va,bins,epochs):
    seed=19040
    torch.manual_seed(seed)
    net=Side().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02,fused=True)
    x,code=tr
    bs=192;steps=(len(x)//bs)*epochs
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0025,total_steps=steps,pct_start=.1,div_factor=12,final_div_factor=30)
    t=time.time()
    print('start',stage,len(x),len(va[0]),'epochs',epochs,flush=True)
    for ep in range(1,epochs+1):
        stats=[];net.train()
        for ii in torch.randperm(len(x),device='cuda')[:len(x)//bs*bs].split(bs):
            batch,ctx,target=aug(x[ii],code[ii])
            target=target.clamp(-.225,.225)
            y=((net.grid-net.sides-target[:,:,None])/.035)
            distr=torch.softmax(-.5*y*y,dim=-1)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                logit,delta=net(batch,ctx)
            loss=-(distr*logit.log_softmax(-1)).sum(-1).mean()+6*F.smooth_l1_loss(delta,target,beta=.045)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            sched.step()
            stats.append(torch.stack([loss.detach(),(delta.detach()-target).abs().mean()]))
        cur=torch.stack(stats).mean(0).cpu().numpy()
        print(stage,ep,cur,round(time.time()-t,1),flush=True)
        assert np.isfinite(cur).all()
        if ep in (epochs//2,epochs):
            values={'normal':infer(net,va),'flip':infer(net,va,1)}
            if ep==epochs and stage=='pilot':values['noaux']=infer(net,va,2)
            name='val' if stage=='pilot' else 'test'
            np.savez_compressed(here/f'{stage}_{ep}.npz',names=bins[name]['names'],meta=bins[name]['meta'],**values)
            torch.save(dict(model=net.state_dict(),epoch=ep,stage=stage),here/f'{stage}_{ep}.pt')
    print('finished',stage,round(time.time()-t,2),flush=True)
def run(bins):
    print('GPU',torch.cuda.get_device_name(),torch.__version__,flush=True)
    tr=data(bins['train'])
    va=data(bins['val'])
    train('pilot',tr,va,bins,24)
    del va
    # Full-training targets are kept separate until the preplanned pilot is complete.
    more=data(bins['hold'])
    full=tuple(torch.cat([a,b]) for a,b in zip(tr,more))
    del tr,more
    train('full',full,data(bins['test']),bins,24)
    print('DONE',flush=True)
