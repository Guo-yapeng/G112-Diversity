"""G36: shared frozen G01 backbone and decoder. P2 feeds the existing fused P3."""
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
import v2_entry as v
from pt_train import fp32


class Trunk:
    def __init__(self,model):
        self.model=model
        core=model.gated
        self.decoder=core.detector.decoder
        self.cache=None
        self.hooks=[]
        def hook(k):
            def record(m,args,y):
                if self.cache is not None:
                    assert k not in self.cache
                    self.cache[k]=y
            return record
        for k,m in [('rgb',core.detector.backbone.stages[0]),('ir',core.ir.stages[1]),
                    ('depth',core.depth.stages[1])]:
            self.hooks.append(m.register_forward_hook(hook(k)))

    def close(self):
        for x in self.hooks:
            x.remove()
        self.hooks.clear()

    @torch.no_grad()
    def __call__(self,x):
        assert self.cache is None and not self.model.training and x.shape[1:]==(7,864,1536)
        core=self.model.gated
        self.cache=d={}
        try:
            image=x[:,v.DFINE_ORDER]
            rgb=core.detector.backbone(image[:,:3])
            ir=core.ir(image[:,3:4],image[:,6:7])
            depth=core.depth(image[:,4:5],image[:,5:6])
            masks=image[:,[6,5]]
            d['features']=[layer(r,i,z,masks,core.variant)
                           for layer,r,i,z in zip(core.fusion,rgb,ir,depth,strict=True)]
            d['mask']=F.avg_pool2d(masks,4,4)
        finally:
            self.cache=None
        p=d['features'][0]
        assert p.shape[1:]==(512,108,192)
        for k,c in [('rgb',128),('ir',24),('depth',24)]:
            assert d[k].shape[1:]==(c,216,384) and not d[k].requires_grad
        return d

    def mode(self,active):
        self.decoder.train(active)
        for m in self.decoder.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm):
                m.eval()

    def original(self,d):
        assert not self.decoder.training
        return self.decoder(self.model.gated.detector.encoder(d['features']))


def project(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.GroupNorm(4,cout),nn.SiLU())


class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb=project(128,24)
        self.ir=project(24,8)
        self.depth=project(24,8)
        self.mix=nn.Sequential(nn.Conv2d(42,64,3,2,1,bias=False),nn.GroupNorm(8,64),nn.SiLU(),
                               nn.Conv2d(64,64,3,padding=1,groups=64,bias=False),
                               nn.GroupNorm(8,64),nn.SiLU())
        self.out=nn.Conv2d(64,512,1,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,d):
        mask=d['mask']
        z=torch.cat((self.rgb(d['rgb']),self.ir(d['ir'])*mask[:,:1],
                     self.depth(d['depth'])*mask[:,1:],mask),1)
        return self.out(self.mix(z))


class Arm(nn.Module):
    def __init__(self,model,extra):
        super().__init__()
        self.encoder=deepcopy(model.gated.detector.encoder).requires_grad_(False)
        self.encoder.input_proj[0].requires_grad_(True)
        self.encoder.fpn_blocks[-1].requires_grad_(True)
        self.extra=Detail() if extra else None
        self.eval()

    def shared(self):
        return [p for p in self.encoder.parameters() if p.requires_grad]

    def forward(self,d,decoder,targets=None,disable=False):
        assert not self.encoder.training
        features=list(d['features'])
        if self.extra is not None and not disable:
            x=features[0]
            features[0]=x+self.extra(d).to(x.dtype)
        return decoder(self.encoder(features),targets)

    def pack(self):
        return {k:p.detach().cpu().clone() for k,p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def restore(self,state):
        params={k:p for k,p in self.named_parameters() if p.requires_grad}
        assert list(state)==list(params)
        for k,x in state.items():
            params[k].copy_(x)
            assert torch.equal(params[k].cpu(),x)


def setup(model):
    return nn.ModuleDict({k:Arm(model,k=='C') for k in ('B','C')}).cuda().eval()


def update(arm,ex,d,criterion,targets,seed):
    # Repeat the denoising choices on paired inputs. Decoder weights and BN statistics are frozen.
    torch.manual_seed(seed)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        result=arm(d,ex.decoder,targets)
    assert 'dn_meta' in result and 'aux_outputs' in result and 'enc_aux_outputs' in result
    losses=criterion(fp32(result),targets)
    loss=sum(losses.values())
    assert loss.isfinite()
    (loss/2).backward()
    return float(loss.detach())
