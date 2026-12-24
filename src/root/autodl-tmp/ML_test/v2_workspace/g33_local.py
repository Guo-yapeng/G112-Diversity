"""High-resolution features for D-FINE's final localization pass. No annotation input."""
import torch
from torch import nn
import torch.nn.functional as F
import g31_heads as h


def sample_p2(x,refs,maps):
    # Relative sample offsets include a small context margin on all four sides.
    a=x.new_tensor([-.72,-.46,0.,.46,.72])
    yy,xx=torch.meshgrid(a,a,indexing='ij')
    knots=torch.stack([xx,yy],-1).reshape(1,1,25,2)
    xy=refs[...,:2].unsqueeze(2)
    wh=refs[...,2:].unsqueeze(2)
    grid=2*(xy+wh*knots)-1
    def pull(f):
        assert f.shape[-2:]==(x.shape[-2]//4,x.shape[-1]//4)
        return F.grid_sample(f,grid,padding_mode='zeros',align_corners=False).permute(0,2,3,1)
    return [pull(a) for a in maps]+[pull(F.avg_pool2d(x[:,5:7],4,4))]


def strength(box,hw):
    size=box*box.new_tensor([hw[1],hw[0]])
    short=size.amin(-1,keepdim=True)
    return ((64.-short)/32.).clamp(0.,1.)


class Extractor:
    """Capture prior FDR distributions and real inputs to the final decoder layer."""
    def __init__(self,model):
        self.model=model
        self.handles=[]
        self.ctx=None
        core=model.gated
        dec=self.dec=core.detector.decoder
        self.idx=dec.eval_idx
        assert self.idx>=1 and self.idx==dec.decoder.eval_idx
        self.last=dec.decoder.layers[self.idx]
        def hook(key):
            def fn(m,args,out):
                if self.ctx is None:
                    return
                if key=='integral':
                    self.ctx[key].append(args)
                elif key=='args':
                    self.ctx[key]=args
                    self.ctx['base_output']=out
                elif key=='initial':
                    self.ctx[key]=out[3][-1]
                else:
                    self.ctx[key]=out
            return fn
        for key,layer in [('rgb',core.detector.backbone.stages[0]),('ir',core.ir.stages[1]),
                          ('depth',core.depth.stages[1]),('args',self.last),
                          ('integral',dec.integral),('initial',dec.decoder)]:
            self.handles.append(layer.register_forward_hook(hook(key)))

    def close(self):
        for x in self.handles:
            x.remove()
        self.handles.clear()

    @torch.no_grad()
    def __call__(self,x):
        assert self.handles and not self.model.training and x.shape[1]==7
        ctx=self.ctx={'integral':[]}
        try:
            raw=self.model(x)
        finally:
            self.ctx=None
        assert len(ctx['integral'])==self.idx+1
        args=ctx['args']
        assert len(args)==6 and args[0].shape[1:]==(300,256)
        refs=args[1].squeeze(2)
        assert refs.shape[1:]==(300,4)
        ids,cls,box,score,logit=h._select(raw)
        wh=box[...,2:]-box[...,:2]
        strength_out=strength(wh,x.shape[-2:])
        strength_out*=((cls!=7)&(cls!=11)).unsqueeze(-1)
        return dict(raw=raw,args=args,initial=ctx['initial'],base_output=ctx['base_output'],project=ctx['integral'][-1][1],
                    previous=ctx['integral'][-2][0],refs=refs,ids=ids,cls=cls,box=box,
                    score=score,height=x.shape[-2],width=x.shape[-1],
                    features=sample_p2(x,refs,[ctx[k] for k in ('rgb','ir','depth')]),
                    gate=strength_out,wh=wh)

    def refine(self,d,adapter):
        from importlib import import_module
        distance2bbox=import_module(type(self.last).__module__).distance2bbox
        args=d['args']
        q=args[0]
        inc=adapter(q,d['refs'],d['features'],(d['height'],d['width']))
        # New Q/K/V for final self-attention and deformable cross-attention.
        out=self.last(q+inc,*args[1:])
        # The frozen final box head had zero gradient at its input on the probe.
        # This bias-free residual is exactly zero when the query update is zero.
        correction=adapter.fdr(out-d['base_output'])
        corners=self.dec.dec_bbox_head[self.idx](out+q)+d['previous']+correction
        refined=distance2bbox(d['initial'],self.dec.integral(corners,d['project']),self.dec.reg_scale)
        center,size=h._take(refined,d['ids']).chunk(2,-1)
        raw=torch.cat((center-size*.5,center+size*.5),-1).clamp(0.,1.)
        wh=d['wh'].repeat(1,1,2)
        delta=raw-d['box']
        move=torch.maximum(torch.minimum(delta,.10*wh),-.10*wh)*d['gate']
        boxes=(d['box']+move).clamp(0.,1.)
        return dict(boxes=boxes,offset=move/wh.clamp_min(1e-7),exact_raw=refined,score=d['score'])


class LocalQuery(nn.Module):
    def __init__(self,use_p2=True):
        super().__init__()
        self.use_p2=use_p2
        self.proj=nn.ModuleList([nn.Sequential(nn.LayerNorm(n),nn.Linear(n,12,bias=False)) for n in (128,24,24)])
        self.mix=nn.Linear(38,2)
        self.embed=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,32),nn.SiLU())
        self.join=nn.Sequential(nn.Linear(25*14+32+2,128),nn.LayerNorm(128),nn.SiLU(),
                                nn.Linear(128,128),nn.SiLU(),nn.Linear(128,256))
        nn.init.zeros_(self.join[-1].weight)
        nn.init.zeros_(self.join[-1].bias)
        self.fdr=nn.Linear(256,4*33,bias=False)
        nn.init.xavier_uniform_(self.fdr.weight,gain=2.)

    def forward(self,q,ref,features,hw):
        if not self.use_p2:
            features=[torch.zeros_like(x) for x in features]
        rgb,ir,depth=[m(f) for m,f in zip(self.proj,features[:3])]
        mask=features[-1]
        ir=ir*mask[...,0:1]
        depth=depth*mask[...,1:2]
        gate=self.mix(torch.cat((rgb,ir,depth,mask),-1)).sigmoid()
        merged=rgb+gate[...,0:1]*ir+gate[...,1:2]*depth
        points=torch.cat([merged,mask],-1).flatten(-2)
        wh=ref[...,2:].clamp_min(1e-7)
        z=torch.cat((points,self.embed(q),wh.log()/4.),-1)
        return strength(wh,hw)*.5*self.join(z).tanh()


def loss(d,pred,targets):
    gt,hits=h._targets(d,targets)
    live=(d['gate'][...,0]>0)&(hits[...,0]>0)
    gt_ok=gt.new_tensor([1/d['width'],1/d['height']]*2)
    valid=(gt>gt_ok)&(gt<1-gt_ok)&live[...,None]
    rel=(gt-d['box'])/d['wh'].repeat(1,1,2).clamp_min(1e-7)
    reg=F.smooth_l1_loss(pred['offset'],rel.clamp(-.1,.1),reduction='none',beta=.02)
    reg=(reg*valid).sum()/valid.sum().clamp_min(1)
    a=torch.where(valid,pred['boxes'],d['box'])
    b=torch.where(valid,gt,d['box'])
    area=lambda t:(t[...,2:]-t[...,:2]).clamp_min(0).prod(-1)
    inter=(torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2])).clamp_min(0).prod(-1)
    iou=inter/(area(a)+area(b)-inter).clamp_min(1e-10)
    used=valid.any(-1)
    loss=10*reg+((1-iou)*used).sum()/used.sum().clamp_min(1)
    return loss,dict(positive=int(live.sum()),edges=int(valid.sum()),active=int((d['gate']>0).sum()))


@torch.no_grad()
def unpack(d,pred):
    rows=h.decode(d,pred)
    assert rows['C']==rows['control']
    old,new=d['box'],pred['boxes']
    assert torch.equal(new[d['gate'][...,0]==0],old[d['gate'][...,0]==0])
    assert bool(((new-old).abs()<=.10*d['wh'].repeat(1,1,2)+2.e-7).all())
    return dict(control=rows['control'],B=rows['B'])
