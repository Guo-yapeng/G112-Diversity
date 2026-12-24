"""G50. Query-conditioned routing inside the DEIMv2 prediction path.

No image ID, ground truth, ranking from other detectors or view matching.
The logit shortcut is exact since the pretrained classifier is linear:
    W(q + dq) + b + LQE = pretrained_logits + W dq.
A second route predicts an outward residual to the FDR integral *before*
the official distance2bbox operation. Both paths start at exact identity.
"""
from stem50 import torch, nn, F, packed, Trunk, sizes

MODES=('fixed','shared','split')

def block(n,h):
    return nn.Sequential(nn.Linear(n,h),nn.LayerNorm(h),nn.SiLU())

def zero(n,h):
    last=nn.Linear(n,h)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return last

def corners(box):
    radius=box[...,2:]*.5
    return torch.cat((box[...,:2]-radius,box[...,:2]+radius),-1)

class QueryFusion(nn.Module):
    def __init__(self,cls_weight,mode='split'):
        super().__init__()
        assert mode in MODES and cls_weight.shape==(12,224)
        self.mode=mode
        self.register_buffer('classifier',cls_weight.detach().clone())
        self.register_buffer('scale',cls_weight.new_tensor([4.]))
        self.register_buffer('identity',torch.eye(4))
        self.decode=packed('dfine_utils').distance2bbox
        self.query=nn.Sequential(nn.LayerNorm(224),nn.Linear(224,48),nn.SiLU())
        self.context=block(48+12+2+4+16,48)
        self.mods=nn.ModuleList(nn.Sequential(nn.LayerNorm(224),nn.Linear(224,24),nn.SiLU()) for _ in range(3))
        self.edge=nn.Sequential(block(36,32),nn.Linear(32,20),nn.SiLU())
        self.token=block(24+20+6+3,40)
        self.router=nn.Sequential(block(40+48+6+2,40),zero(40,2))
        self.cls=nn.Sequential(block(48+40,64),nn.Dropout(.15),zero(64,225))
        self.loc=nn.Sequential(block(48+40+20+33+4+3,64),nn.Dropout(.1),block(64,32),zero(32,1))

    def forward(self,d,cls_gain=1.,loc_gain=1.):
        q=d['query'];B,Q=q.shape[:2]
        size=(d['scale'].clamp_min(1).log2()-5.)/3.
        prob=d['prob'].float()
        uncert=prob.topk(4,dim=-1).values.flatten(-2)
        drift=(corners(d['box'])-corners(d['prev']))/sizes(d['prev']).repeat(1,1,2)
        drift=(drift*20).clamp(-3,3)
        ctx=self.context(torch.cat((self.query(q),d['logits'].sigmoid(),size,drift,uncert),-1))
        # Keep modality identities separate until the per-task softmax.
        enc=torch.stack([f(t.float()) for f,t in zip(self.mods,d['token'].unbind(2))],2)
        ab,sg,cover=d['profile'].float().chunk(3,-1)
        edge=self.edge(torch.cat((torch.log1p(80*ab),torch.asinh(40*sg),cover),-1))
        valid_side=cover.mean(-1,keepdim=True)
        edge=edge*valid_side
        quality=d['quality'].float()
        onehot=self.identity[:3,:3].expand(B,Q,-1,-1)
        token=self.token(torch.cat((enc,edge.mean(2),quality,onehot),-1))
        cond=torch.cat((ctx,size),-1).unsqueeze(2).expand(-1,-1,3,-1)
        routes=self.router(torch.cat((cond,token,quality),-1))
        if self.mode=='fixed':routes=routes*0.
        if self.mode=='shared':routes=routes.mean(-1,keepdim=True).expand_as(routes)
        # Soft reliability prior; invalid sensors have exactly zero mass.
        coverage=(quality[...,2]+quality[...,3])*.5
        avail=torch.cat((torch.ones_like(coverage[...,:1]),coverage[...,1:]),-1)
        prior=avail.clamp_min(1e-6).log().masked_fill(avail==0,-torch.inf)
        gate=(routes+prior.unsqueeze(-1)).softmax(2)
        gcls,gloc=gate.unbind(-1)
        semantic=(token*gcls.unsqueeze(-1)).sum(2)
        spatial=(token*gloc.unsqueeze(-1)).sum(2)
        local=(edge*gloc[:, :, None, :, None]).sum(3)
        # Scale-aware hidden-state correction and a class-agnostic quality term.
        dq=self.cls(torch.cat((ctx,semantic),-1))
        delta=F.linear(dq[...,:224],self.classifier)+dq[...,224:]
        delta=1.5*torch.tanh(delta/1.5)
        logits=d['logits']+cls_gain*delta
        # Shared side decoder: operate in each edge's own outward coordinate system.
        side_meta=torch.stack((size.repeat(1,1,2),drift,d['dist']),-1)
        obj=torch.cat((ctx,spatial),-1).unsqueeze(2).expand(-1,-1,4,-1)
        geom=torch.cat((obj,local,prob,self.identity.expand(B,Q,4,4),side_meta),-1)
        shift=.08*self.loc(geom).squeeze(-1).tanh()
        ratio=(sizes(d['box'])/sizes(d['ref'])).repeat(1,1,2)
        dist=d['dist']+loc_gain*shift*ratio*self.scale
        boxes=self.decode(d['ref'],dist,self.scale)
        return dict(pred_logits=logits,pred_boxes=boxes,gate=gate,shift=shift,delta=delta)

class G50(nn.Module):
    """Image-to-300-query model. Head weights only; frozen checkpoint stored separately."""
    def __init__(self,trunk,head):
        super().__init__()
        self.trunk=trunk.eval()
        self.head=head

    def train(self,mode=True):
        super().train(mode)
        self.trunk.eval()
        return self

    def forward(self,x,**kw):
        return self.head(self.trunk(x),**kw)
