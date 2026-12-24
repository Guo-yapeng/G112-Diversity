"""G50-B. Reflective cross-attention in query space, with bounded task gates.
The original and mirrored streams share the G28 weights. The second stream
has no detection selection: all 300 hidden states are available as memory.
"""
from model50 import nn, F, torch, packed, corners, sizes, block, zero
from mirror50 import memory

ARMS=('blind','paired','dual')

def retrieve(d,peer):
    """Geometry / semantic attention with a null key and competition between anchors."""
    box=d['box'];other=peer['peer_box']
    z=d['logits'];prob=z.sigmoid();v=peer['peer_logits'].sigmoid()
    p=corners(box).clamp(0,1);t=corners(other).clamp(0,1)
    inter=(torch.minimum(p[:,:,None,2:],t[:,None,:,2:])-torch.maximum(p[:,:,None,:2],t[:,None,:,:2])).clamp_min(0).prod(-1)
    union=(p[...,2:]-p[...,:2]).prod(-1).unsqueeze(2)+(t[...,2:]-t[...,:2]).prod(-1).unsqueeze(1)-inter
    ov=inter/union.clamp_min(1e-9)
    def sim(x,y):return torch.bmm(F.normalize(x,dim=-1),F.normalize(y,dim=-1).transpose(1,2)).clamp(0,1)
    sem=sim(prob,v);align=sim(d['query'],peer['peer_q'].float())
    affinity=ov.pow(6)*(.1+.9*sem).square()*(.35+.65*align)
    claim=affinity*prob.amax(-1).unsqueeze(-1)
    owner=(claim/claim.amax(1,keepdim=True).clamp_min(1e-7)).sqrt()
    strength=affinity*v.amax(-1).unsqueeze(1).pow(1.25)
    attn=strength/(strength.sum(-1,keepdim=True)+.0002)
    def pool(x):return torch.bmm(attn,x)
    def mean(x):return (attn*x).sum(-1,keepdim=True)
    agreement=mean(ov);exclusive=mean(owner).clamp(0,1)
    aux=pool(v)*(.12+.88*exclusive)
    logit_delta=(torch.logit(aux.clamp(.0001,.9999))-z).clamp(-2,2)
    # Average same-side distances, not decoded/ranked detection rows.
    delta=(pool(corners(other))-attn.sum(-1,keepdim=True)*corners(box))/sizes(box).repeat(1,1,2)
    outward=box.new_tensor([-1,1]).repeat_interleave(2)
    step=delta.clamp(-.16,.16)*outward*(agreement*exclusive).clamp(0,1)
    u=pool(peer['peer_unc'].float().flatten(2)).view(*z.shape[:2],4,3)
    quality=pool(peer['peer_quality'].float().flatten(2)).view(*z.shape[:2],3,6)
    stats=torch.cat((attn.sum(-1,keepdim=True),agreement,exclusive,mean(align),mean(sem),
                     prob.amax(-1,keepdim=True),aux.amax(-1,keepdim=True),attn.amax(-1,keepdim=True)),dim=-1)
    return dict(other_q=pool(peer['peer_q'].float()).half(),joint=stats,alt=aux,
                other_u=u,other_quality=quality,dl=logit_delta,ds=step)

class PairedHead(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in (*ARMS,'static')
        self.mode=mode
        self.register_buffer('reg_scale',torch.tensor([4.]))
        self.register_buffer('eye',torch.eye(4))
        self.decode=packed('dfine_utils').distance2bbox
        self.q=nn.Sequential(nn.LayerNorm(224),nn.Linear(224,24),nn.SiLU())
        self.context=block(24*2+12*2+8+2+4,48)
        self.visual=nn.ModuleList(nn.Sequential(nn.LayerNorm(224),nn.Linear(224,16),nn.SiLU()) for _ in range(3))
        self.spatial=block(36,16)
        self.mod=block(16+16+12+3,24)
        self.r=nn.Sequential(block(48+24+2,32),zero(32,2))
        self.sc=nn.Sequential(block(48+24+12,48),nn.Dropout(.1),zero(48,1))
        self.geo=nn.Sequential(block(48+24+16+6+4+1,48),nn.Dropout(.1),zero(48,1))

    def forward(self,d,cls_gain=1.,loc_gain=1.):
        box=d['box'];z=d['logits'];B,Q=z.shape[:2]
        size=(d['scale'].clamp_min(1.).log2()-5.)/3.
        q=self.q(d['query']);k=self.q(d['other_q'].float())
        h=self.context(torch.cat((q,k,z.sigmoid(),d['alt'],d['joint'],size,d['ds']*10),-1))
        feat=torch.stack([m(x.float()) for m,x in zip(self.visual,d['token'].unbind(2))],2)
        ab,sg,mask=d['profile'].float().chunk(3,-1)
        edge=self.spatial(torch.cat((torch.log1p(ab*80),torch.asinh(sg*40),mask),-1))*mask.mean(-1,keepdim=True)
        qual=d['quality'].float()
        sensor=self.mod(torch.cat((feat,edge.mean(2),qual,d['other_quality'],self.eye[:3,:3].expand(B,Q,-1,-1)),-1))
        cond=torch.cat((h,size),-1).unsqueeze(2).expand(-1,-1,3,-1)
        a=self.r(torch.cat((cond,sensor),-1))
        if self.mode=='paired':a=a.mean(-1,keepdim=True).expand_as(a)
        if self.mode in ('blind','static'):a=a*0.;sensor=sensor*0.;edge=edge*0.
        avail=qual[...,2:4].mean(-1);avail=torch.cat((torch.ones_like(avail[:,:,:1]),avail[:,:,1:]),-1)
        gate=(a+avail.clamp_min(1e-6).log().masked_fill(avail==0,-torch.inf).unsqueeze(-1)).softmax(2)
        cls,loc=gate.unbind(3)
        info=(cls.unsqueeze(-1)*sensor).sum(2)
        region=(loc.unsqueeze(-1)*sensor).sum(2)
        sides=(edge*loc[:,:,None,:,None]).sum(3)
        u=d['prob'].float().topk(3,-1).values
        both=torch.cat((h,region),-1).unsqueeze(2).expand(-1,-1,4,-1)
        geometry=torch.cat((both,sides,u,d['other_u'],self.eye.expand(B,Q,-1,-1),d['ds'].unsqueeze(-1)*10.),-1)
        alpha=.8*self.sc(torch.cat((h,info,d['dl']),-1)).sigmoid()
        beta=.8*self.geo(geometry).squeeze(-1).sigmoid()
        if self.mode=='static':alpha=alpha*0.+.4;beta=beta*0.+.4
        move=loc_gain*beta*d['ds']
        ratio=(sizes(box)/sizes(d['ref'])).repeat(1,1,2)
        dist=d['dist']+self.reg_scale*ratio*move
        return dict(pred_logits=z+cls_gain*alpha*d['dl'],pred_boxes=self.decode(d['ref'],dist,self.reg_scale),
                    gate=gate,alpha=alpha,beta=beta,shift=move,delta=alpha*d['dl'])

class G50B(nn.Module):
    """Two passes of the same frozen backbone; no additional sensor inputs."""
    def __init__(self,trunk,head):
        super().__init__();self.trunk=trunk.eval();self.head=head
    def train(self,mode=True):
        super().train(mode);self.trunk.eval();return self
    def forward(self,x,**kwargs):
        d=self.trunk(x);other=memory(self.trunk(x.flip(-1)))
        return self.head({**d,**retrieve(d,other)},**kwargs)
