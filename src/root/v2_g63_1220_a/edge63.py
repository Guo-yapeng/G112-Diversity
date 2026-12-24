"""Small class-conditioned two-axis distributional box regressor for multi-sensor patches."""
from patches63 import *
import torch,copy
from torch import nn
from torch.nn import functional as F
from collections import OrderedDict
assert not os.environ.get('CUDA_VISIBLE_DEVICES');torch.set_num_threads(3);torch.set_num_interop_threads(1)
B=160;STEPS=2100;HALF=10;BIN=.025;LEVEL=2*HALF+1
def block(i,o,k=3,s=1):return nn.Sequential(nn.Conv2d(i,o,k,s,k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU(inplace=True))
def normalize(u,mode,training):
    v=u.permute(0,3,1,2).float()/255;rgb,ir,dep,mi,md=torch.split(v,[3,1,1,1,1],1);n=len(u)
    if training:
        mi=mi*(torch.rand((n,1,1,1))>.14);md=md*(torch.rand((n,1,1,1))>.14)
        rgb=(rgb*(.83+.34*torch.rand((n,1,1,1)))+.16*(torch.rand((n,3,1,1))-.5)).clamp(0,1)
    elif mode=='rgb':mi=mi*0;md=md*0
    elif mode=='no_ir':mi=mi*0
    elif mode=='no_d':md=md*0
    else:assert mode=='all'
    gray=rgb.mean(1,keepdim=True);vals=torch.cat([gray,ir,dep],1);mask=torch.cat([torch.ones_like(mi),mi,md],1);den=mask.sum((2,3),keepdim=True).clamp_min(1);res=(vals-(vals*mask).sum((2,3),keepdim=True)/den)*mask
    contrast=res/(.0025+(res.square().sum((2,3),keepdim=True)/den)).sqrt()
    return torch.cat([(rgb-.45)*3,(ir-.5)*3*mi,(dep-.5)*3*md,mi,md,contrast.clamp(-4,4)],1).contiguous(memory_format=torch.channels_last)
class Border(nn.Module):
    def __init__(self):
        super().__init__();self.trunk=nn.Sequential(block(10,16,5,2),block(16,24,3,2),block(24,24),block(24,40,3,2),block(40,32));self.aux=nn.Sequential(nn.Linear(15,32),nn.SiLU());self.head=nn.Sequential(nn.Linear(32*25+32,128,bias=False),nn.BatchNorm1d(128),nn.SiLU(),nn.Dropout(.10),nn.Linear(128,4*LEVEL));self.register_buffer('bins',torch.arange(-HALF,HALF+1,dtype=torch.float)*BIN)
    def forward(self,u,z,mode='all'):
        h=self.trunk(normalize(u,mode,self.training));s=self.head(torch.cat([h.flatten(1),self.aux(z)],1)).reshape(-1,4,LEVEL);p=s.softmax(-1);a=(p*self.bins).sum(-1);std=((p*self.bins.square()).sum(-1)-a.square()).clamp_min(0).sqrt();return a,std,s
def flip(x,y):
    w=torch.tensor([-1.,1.,-1.,1.]);return x.flip(2),y[:,[2,1,0,3]]*w
def lossfn(z,p,y):
    t=(y/BIN+HALF).clamp(0,2*HALF-.0001);left=t.long();v=t-left;ce=-z.log_softmax(-1);pick=lambda i:ce.gather(2,i[:,:,None]).squeeze(-1);loss=((1-v)*pick(left)+v*pick(left+1)).mean();l1=F.smooth_l1_loss(p,y,beta=.018);return loss+10*l1
def model():return Border().to(memory_format=torch.channels_last)
def fit(x,z,y,steps=STEPS,seed=SEED):
    torch.manual_seed(seed);x=torch.from_numpy(x);z=torch.from_numpy(z);y=torch.from_numpy(y);net=model();avg=copy.deepcopy(net).eval().requires_grad_(False);opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.018);schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003,total_steps=steps,pct_start=.075,cycle_momentum=False,final_div_factor=12)
    start=time.monotonic();window=[];perm=torch.randperm(len(x));loc=0;log=[];print('parameters',sum(u.numel() for u in net.parameters()),'rows',len(x),flush=True)
    for j in range(1,steps+1):
        if loc+B>len(x):perm=torch.randperm(len(x));loc=0
        ids=perm[loc:loc+B];loc+=B;u=x[ids];t=y[ids];meta=z[ids]
        if j%2==0:u,t=flip(u,t)
        opt.zero_grad(set_to_none=True);p,_,scores=net(u,meta);loss=lossfn(scores,p,t);loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),4.,error_if_nonfinite=True);opt.step();schedule.step()
        with torch.no_grad():
            rate=max(.025,2./(j+1))
            for a,b0 in zip(avg.state_dict().values(),net.state_dict().values(),strict=True):
                if a.is_floating_point():a.lerp_(b0,rate)
                else:a.copy_(b0)
            window.append([float(loss),float(t.abs().mean()),float((p-t).abs().mean()),float(norm)])
        if j in (1,15,60,steps) or j%150==0:
            u0=np.mean(window,0);window=[];dt=time.monotonic()-start;row=dict(step=j,seconds=round(dt,2),items_s=round(j*B/dt,1),loss=round(u0[0],5),before=round(u0[1],6),after=round(u0[2],6),grad=round(u0[3],4),lr=opt.param_groups[0]['lr']);log.append(row);print(row,flush=True)
    return avg,log
@torch.inference_mode()
def infer(net,x,z,mode='all'):
    net.eval();out=[]
    for start in range(0,len(x),B):
        a=torch.from_numpy(x[start:start+B]);u=torch.from_numpy(z[start:start+B]);h,s,_=net(a,u,mode);v,r,_=net(a.flip(2),u,mode);v=v[:,[2,1,0,3]]*torch.tensor([-1.,1.,-1.,1.]);r=r[:,[2,1,0,3]]
        out.append(torch.cat([.5*(h+v),.5*(s+r),abs(h-v),h],1))
    y=torch.cat(out).numpy();assert y.shape==(len(x),16) and np.isfinite(y).all();return y
def trial():
    ns=split('Hard')['train'][::7];x,z,y,h=stream(ns,[None]*len(ns),'fit');n=int(len(x)*.8)//REPS*REPS;print('smoke training',x.shape,n,h,flush=True);net,log=fit(x[:n],z[:n],y[:n],105);p=infer(net,x[n:],z[n:]);print('smoke abs',abs(y[n:]).mean(),abs(p[:,:4]-y[n:]).mean(),p[:,4:8].mean(),flush=True)
if __name__=='__main__':trial()
