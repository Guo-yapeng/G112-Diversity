"""Registered object attention with a learned no-match choice, independent semantic and side updates."""
import torch
from torch import nn
from torch.nn import functional as F
from context53 import corners,Q
def block(i,o):return nn.Sequential(nn.Linear(i,o),nn.LayerNorm(o),nn.SiLU())
def zero(i,o):
    l=nn.Linear(i,o);nn.init.zeros_(l.weight);nn.init.zeros_(l.bias);return l
def boxes(b,ds):
    step=ds*b[...,2:].clamp_min(1e-6).repeat(1,1,2);l,r=step.chunk(2,-1)
    return b+torch.cat([(l+r)*.5,r-l],-1)
def gather(d,i):return {k:t[i] for k,t in d.items()}
class Local(nn.Module):
    def __init__(self):
        super().__init__();self.q=block(224,32);self.r=block(224,16);self.s=block(36,16)
        self.e=block(60,16);self.h=nn.Sequential(block(32+16+16+16+12+12+2,80),block(80,64))
        self.cls=nn.Sequential(nn.Dropout(.12),zero(64,12));self.loc=nn.Sequential(block(64+16+4,32),nn.Dropout(.1),zero(32,1))
        self.register_buffer('eye',torch.eye(4))
    def forward(self,f):
        edge=self.e(f['edge']);size=f['b'][...,2:].clamp_min(.001).log()*.33
        h=self.h(torch.cat([self.q(f['q']*15),self.r(f['roi']*15),self.s(f['sen']),edge.mean(2),f['p'],(f['z']*.2).clamp(-2,1),size],-1))
        dl=.85*self.cls(h).tanh()
        loc=torch.cat([h.unsqueeze(2).expand(-1,-1,4,-1),edge,self.eye.expand(*h.shape[:2],4,4)],-1)
        ds=.075*self.loc(loc).squeeze(-1).tanh()
        return dict(h=h,e=edge,dl=dl,ds=ds)

class Memory(nn.Module):
    def __init__(self):
        super().__init__();self.q=nn.Linear(64,24);self.k=nn.Linear(64,24)
        self.link=nn.Sequential(block(24+24+24+20+4+12+12,56),block(56,40))
        self.vote=nn.Sequential(nn.Dropout(.08),zero(40,2));self.reject=zero(64,2)
        self.out=nn.Sequential(block(64+40+12+1,48),nn.Dropout(.1),zero(48,13))
        self.loc=nn.Sequential(block(64+40+16+16+4+3,48),nn.Dropout(.1),zero(48,2))
        self.register_buffer('eye',torch.eye(4))
    def forward(self,bank,i,links,prior_only=False):
        ind=links['index'];g=links['geom'];shift=links['offset'];valid=links['valid']
        h=bank['h'][i];z=bank['z'][i];e=bank['e'][i];B,N=h.shape[:2]
        def lookup(name):return bank[name].flatten(0,1)[ind]
        def expand(t):return t.unsqueeze(2).expand(-1,-1,6,-1)
        q=expand(self.q(h));k=self.k(lookup('h'));peer=lookup('z');diff=(peer-z.unsqueeze(2)).clamp(-2,2)
        pair=self.link(torch.cat([q,k,q*k,g,shift,peer.sigmoid(),diff],-1))
        # Appearance and spatial agreement form a prior, not a hard match. The null logit is always finite.
        sem,roi,cls,patch,ov,distance,scale,conflict=g[...,:8].unbind(-1)
        prior=1.6*(sem-.50)+1.1*(roi-.5)+.6*patch+1.5*(ov-.45)-.55*distance-.7*scale-.6*conflict
        logits=torch.stack([prior+.55*(cls-.5),prior+1.8*(ov-.65)-.5*distance+.25*g[...,13]],-1)
        learn=0. if prior_only else 1.
        logits=logits+learn*self.vote(pair);null=learn*self.reject(h).unsqueeze(2)
        if self.training:valid=valid&(torch.rand_like(prior)>.10)
        w=torch.cat([logits.masked_fill(~valid[...,None],-1e4),null],2).softmax(2)[:,:,:-1]
        wc,wl=w.split(1,-1);mc=wc.sum(2);ml=wl.sum(2);cs=(wc*pair).sum(2);ls=(wl*pair).sum(2)
        # Transport semantic support along the matched query; one class can benefit even if another is rejected.
        delta=(wc*diff).sum(2);ct=learn*self.out(torch.cat([h,cs,delta,mc],-1))
        dl=.70*ct[...,:1].sigmoid()*delta+.45*mc*ct[...,1:].tanh()
        # Independently correct the four sides, scaled by the original object's dimensions.
        x=shift.clamp(-.16,.16);d=(wl*x).sum(2);mad=(wl*(x-d.unsqueeze(2)).abs()).sum(2)
        edge=(wl.unsqueeze(-1)*lookup('e')).sum(2)
        side=torch.cat([torch.cat([h,ls],-1).unsqueeze(2).expand(-1,-1,4,-1),e,edge,self.eye.expand(B,N,-1,-1),
                        (10*d).unsqueeze(-1),(10*mad).unsqueeze(-1),ml.unsqueeze(-1).expand(-1,-1,4,1)],-1)
        gate=learn*self.loc(side);ds=.60*(gate[...,0]-.65).sigmoid()*d+.035*ml*gate[...,1].tanh()
        return dict(dl=dl,ds=ds,coverage=torch.cat([mc,ml],-1))
def objective(data,target,p,stage):
    q=target['iou'];t=target['cls'];z=data['z'];b=data['b'];prob=z.sigmoid();extra=stage=='memory'
    w=torch.where(t>0,.5+.5*t,.001+.9*prob.pow(1.4))
    dl,ds=p['dl'],p['ds'];logit=z+dl;off=ds
    if extra:logit=logit+data['dl'];off=off+data['ds']
    c=F.binary_cross_entropy_with_logits(logit,t,reduction='none')
    cls=((c+(.025 if extra else .06)*dl.square())*w).sum()/w.sum().clamp_min(1.)
    err=(corners(boxes(b,off)).clamp(0,1)-target['loc'])/b[...,2:].clamp_min(.002).repeat(1,1,2)
    reg=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.02,reduction='none');wt=q.square()*(q>=.40)
    loc=((reg+.45*ds.square()).mean(-1)*wt).sum()/wt.sum().clamp_min(1.)
    return cls+5*loc,torch.stack([cls,loc]).detach()
