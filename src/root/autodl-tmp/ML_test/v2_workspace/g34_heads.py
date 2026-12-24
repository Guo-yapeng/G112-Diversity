"""Two independent localization increments. Fixed scores, routing and query selection."""
from copy import deepcopy
import torch
from torch import nn
import g33_local as local
from g34_core import Tap,h,clip


class Extractor(Tap):
    def __call__(self,x):
        d=super().__call__(x)
        assert self.idx==5 and len(d['last'])==6
        d['tap']=self
        d['gate']=((d['cls']!=7)&(d['cls']!=11)).unsqueeze(-1).float()
        return d

    @torch.no_grad()
    def replay_last(self,d,fifth):
        refs=self.integrate(d,fifth)
        pos=self.dec.query_pos_head(refs).clamp(-10.,10.)
        args=d['last']
        q=args[0]
        out=self.last(q,refs.unsqueeze(2),*args[2:5],pos)
        return self.dec.dec_bbox_head[self.idx](out+q)


class Delta(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(256)
        self.body=nn.Sequential(nn.Linear(256+132+2,128),nn.SiLU(),
                                nn.Linear(128,128),nn.SiLU(),nn.Linear(128,132,bias=False))
        nn.init.zeros_(self.body[-1].weight)

    def forward(self,d,i):
        q=self.norm(d['q'+str(i)])
        prior=d['history'][i-1]
        sides=prior.unflatten(-1,(4,33)).softmax(-1).flatten(-2)
        wh=d['tap'].integrate(d,prior)[...,2:].clamp_min(1e-7).log()/4.
        z=torch.cat([q,4.*sides,wh],-1)
        inc=2.*self.body(z).tanh()
        updated=d['history'][i]+inc
        if i==4:
            # The original decoder detaches reference points, but carries
            # the cumulative distribution forward with its gradient intact.
            updated=d['tap'].replay_last(d,updated)+updated
        refined=d['tap'].integrate(d,updated)
        delta=clip(h._take(refined,d['ids']))-d['box']
        wh=d['wh'].repeat(1,1,2)
        move=delta.clamp(min=-.10*wh,max=.10*wh)*d['gate']
        return dict(boxes=(d['box']+move).clamp(0.,1.),offset=move/wh.clamp_min(1e-7),
                    exact_raw=refined,score=d['score'])


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.six=Delta()
        self.five=deepcopy(self.six)

    def forward(self,d):
        return self.six(d,5),self.five(d,4)


def losses(d,out,targets):
    lb,s=local.loss(d,out[0],targets)
    lc,t=local.loss(d,out[1],targets)
    assert s==t
    return lb,lc,dict(positive=s['positive'],supervised_edges=s['edges'],candidates=s['active'])


@torch.no_grad()
def decode(d,out):
    b,c=[local.unpack(d,p) for p in out]
    return dict(control=b['control'],B=b['B'],C=c['B'])
