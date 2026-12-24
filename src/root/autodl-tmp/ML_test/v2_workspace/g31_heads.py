"""G31-B/C: sparse refinement of a frozen G01 detector's actual top-100 queries."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v2_metrics import _match


def _take(x, index):
    return x.gather(1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def _select(raw):
    logits, boxes = raw['pred_logits'].float(), raw['pred_boxes'].float()
    if logits.shape[1:] != (300, 12) or boxes.shape[1:] != (300, 4):
        raise ValueError('Expected 300 D-FINE queries and 12 classes')
    a = (boxes[:, :, :2]-boxes[:, :, 2:]/2).clamp(0, 1)
    b = (boxes[:, :, :2]+boxes[:, :, 2:]/2).clamp(0, 1)
    good = (b > a).all(-1)
    flat = logits.sigmoid().masked_fill(~good.unsqueeze(-1), -1).flatten(1)
    ids = flat.argsort(dim=1, descending=True, stable=True)[:, :100]
    score = flat.gather(1, ids)
    if not bool((score >= 0).all() & logits.isfinite().all() & boxes.isfinite().all()):
        raise ValueError('Invalid detector output')
    q = ids // 12
    corners = torch.cat((_take(a, q), _take(b, q)), -1)
    return q, ids % 12, corners, score, logits.flatten(1).gather(1, ids)


def _grid(box, hw):
    """Three positions along each edge. Axis normal to it goes inside, edge, outside."""
    x0, y0, x1, y1 = box.unbind(-1)
    dx, dy = x1-x0, y1-y0
    knots = box.new_tensor([.2, .5, .8])
    x = x0[..., None] + dx[..., None]*knots
    y = y0[..., None] + dy[..., None]*knots
    X = torch.stack((x0[..., None].expand_as(x), x, x1[..., None].expand_as(x), x), 2)
    Y = torch.stack((y, y0[..., None].expand_as(y), y, y1[..., None].expand_as(y)), 2)
    offset = torch.stack((-.06*dx, -.06*dy, .06*dx, .06*dy), -1)
    unit = box.new_tensor([1./hw[1], 1./hw[0]]*2)
    normal = offset.sign() * torch.maximum(offset.abs(), 3*unit)
    normal = normal[..., None] * box.new_tensor([[1.,0.],[0.,1.]]*2)
    origin = torch.stack((X,Y), -1).unsqueeze(-2)
    sample = origin + normal[:, :, :, None, None, :] * box.new_tensor([-1.,0.,1.])[:, None]
    return (2*sample-1).reshape(len(box), -1, 3, 2)


def _sample(feature, grid):
    # Linear projection commutes with bilinear sampling. Project after sampling
    # to avoid storing trainable dense P2/P3 maps for two independent heads.
    sampled = F.grid_sample(feature.float(), grid, align_corners=False, padding_mode='zeros')
    return sampled.permute(0, 2, 3, 1).reshape(len(feature), 100, 4, 3, 3, -1)


class Extractor:
    """Read-only hooks. Use one live extractor per frozen eval detector and close after use."""
    def __init__(self, model):
        self.model = model
        gated = model.gated
        det = gated.detector
        dec = det.decoder
        idx = dec.eval_idx
        self.handles = []
        self.saved = None
        def capture(key, pos):
            def hook(module, args, out):
                if self.saved is not None:
                    if key in self.saved:
                        raise RuntimeError('Duplicate feature hook: '+key)
                    self.saved[key] = (out if pos is None else args[pos]).detach()
            return hook
        layers = [('query', dec.dec_score_head[idx], 0),
                  ('distribution', dec.decoder.lqe_layers[idx], 1)]
        for name, stream, first in (('rgb', det.backbone, 0), ('ir', gated.ir, 1),
                                     ('depth', gated.depth, 1)):
            for level in range(2):
                layers.append((name+str(level), stream.stages[first+level], None))
        for key, layer, pos in layers:
            self.handles.append(layer.register_forward_hook(capture(key, pos)))

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @torch.no_grad()
    def __call__(self, x):
        if self.model.training or not self.handles or x.ndim != 4 or x.shape[1]!=7:
            raise ValueError('Require live hooks and eval detector with v2 input')
        if x.dtype != torch.float32:
            raise ValueError('Use FP32 for the frozen detector')
        fields = {}
        self.saved = fields
        try:
            raw = self.model(x)
        finally:
            self.saved = None
        ids, cls, box, score, logits = _select(raw)
        grid = _grid(box, x.shape[-2:])
        data = dict(raw=raw, query=_take(fields['query'], ids).float(), cls=cls,
                    box=box, score=score, logits=logits, height=x.shape[2], width=x.shape[3])
        prob = _take(fields['distribution'], ids).float().reshape(len(x),100,4,33).softmax(-1)
        data['prob'] = prob
        valid = []
        for lv, stride in enumerate((4,8)):
            maps = [fields[key+str(lv)] for key in ('rgb','ir','depth')]
            if any(v.shape[-2:] != (x.shape[2]//stride,x.shape[3]//stride) for v in maps):
                raise ValueError('Unexpected feature stride')
            valid.append(_sample(F.avg_pool2d(x[:,5:7], stride, stride), grid))
        for name in ('rgb','ir','depth'):
            data[name] = torch.cat([_sample(fields[name+str(i)], grid) for i in range(2)], dim=-1)
        data['mask'] = torch.stack(valid,-2)  # ...,scale,modality
        return data


def _zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class _Stream(nn.Module):
    """Separate P2 and P3 projections, including per-sample sensor validity."""
    def __init__(self, widths):
        super().__init__()
        self.widths = widths
        self.projections = nn.ModuleList(nn.Sequential(nn.LayerNorm(w),nn.Linear(w,8,bias=False))
                                         for w in widths)

    def forward(self, x, masks=None):
        parts = x.split(self.widths,-1)
        out = [layer(f) for f,layer in zip(parts,self.projections)]
        if masks is not None:
            out = [a*masks[...,i:i+1] for i,a in enumerate(out)]
        return torch.cat(out,-1)


class _Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = _Stream((128,512))
        self.ir = _Stream((24,32))
        self.depth = _Stream((24,32))
        self.gate = nn.Linear(50,2)
        self.query = nn.Sequential(nn.LayerNorm(256), nn.Linear(256,32), nn.SiLU())
        # Inside/edge/outside means and two absolute contrasts, support, 33 bins,
        # side identity, query state, source class, size and original score.
        self.join = nn.Sequential(nn.Linear(16*5+2+33+4+32+12+3,96), nn.LayerNorm(96),
                                  nn.SiLU(),nn.Linear(96,48),nn.SiLU())

    def forward(self,d):
        x = self.rgb(d['rgb'])
        ir = self.ir(d['ir'],d['mask'][...,0])
        depth = self.depth(d['depth'],d['mask'][...,1])
        validity = d['mask'].mean(dim=(-4,-3,-2))
        context = torch.cat([a.mean((-3,-2)) for a in (x,ir,depth)] + [validity],-1)
        gate = self.gate(context).sigmoid()[..., None, None,:]
        feat = x + gate[...,0:1]*ir + gate[...,1:2]*depth
        inside,center,outside = feat.unbind(-2)
        edges = torch.cat((inside,center,outside,(center-inside).abs(),
                           (outside-center).abs()),-1).mean(-2)
        scale = (d['box'][...,2:]-d['box'][...,:2]).clamp_min(1e-6).log()/4.
        info = torch.cat((self.query(d['query']), F.one_hot(d['cls'],12).float(),
                          scale,d['score'].unsqueeze(-1)),-1)
        side = torch.eye(4,device=edges.device,dtype=edges.dtype).expand(*edges.shape[:2],4,4)
        return self.join(torch.cat((edges, validity, d['prob'], side,
                                    info.unsqueeze(-2).expand(-1,-1,4,-1)),dim=-1))


class Boundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.evidence = _Evidence()
        self.edge = _zero(nn.Linear(48,2))

    def forward(self,d):
        delta, confidence = self.edge(self.evidence(d)).unbind(-1)
        return .10*delta.tanh()*confidence.sigmoid()


class Quality(nn.Module):
    def __init__(self):
        super().__init__()
        self.evidence = _Evidence()
        self.calibrate = nn.Sequential(nn.Linear(4*48,64),nn.SiLU(),_zero(nn.Linear(64,10)))

    def forward(self,d):
        return self.calibrate(self.evidence(d).flatten(-2))


def _allowed(d):
    return (d['cls']!=7) & (d['cls']!=11)


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.boundary = Boundary()
        self.quality = Quality()

    def forward(self,d):
        wh = d['box'][...,2:]-d['box'][...,:2]
        offsets = self.boundary(d)*_allowed(d).unsqueeze(-1)
        boxes = (d['box']+offsets*wh.repeat(1,1,2)).clamp(0.,1.)
        delta = self.quality(d)
        adjusted = d['logits'].unsqueeze(-1) + delta
        # A zero-initialized branch must preserve every score, including ties.
        # Compute the logistic difference using expm1. Differently strided
        # sigmoid kernels can differ by an ulp even with zero adjustment.
        base = d['score'].unsqueeze(-1)
        change = torch.expm1(delta.clamp(-4., 4.))
        correction = (base*(1-base)*change/(1+base*change)).mean(-1)
        score = (d['score']+.35*correction*_allowed(d)).clamp(0.,1.)
        return dict(offsets=offsets,boxes=boxes,score=score,adjusted=adjusted)


def _targets(d, targets):
    from v2_metrics import IOU
    # Use the same greedy one-to-one assignment as v2_metrics at every IoU.
    corners = d['box'].double()
    pred = torch.cat((d['cls'][...,None],(corners[...,2:]+corners[...,:2])/2,
                      corners[...,2:]-corners[...,:2],d['score'][...,None]),-1).cpu().numpy()
    gt = torch.cat([torch.cat((t['labels'][:,None],t['boxes']),1) for t in targets]).double().cpu().numpy()
    counts = [len(t['labels']) for t in targets]
    if len(pred)!=len(counts):
        raise ValueError('Target batch size mismatch')
    matched = np.zeros((*pred.shape[:2],10),dtype=np.float32)
    truth = np.zeros_like(pred[...,1:5],dtype=np.float32)
    for i,ann in enumerate(np.split(gt,np.cumsum(counts)[:-1])):
        for c in np.unique(ann[:,0]):
            y=ann[ann[:,0]==c]
            idx=np.flatnonzero(pred[i,:,0]==c)
            if not len(idx):
                continue
            p=pred[i,idx]
            matched[i,idx]=_match(p,y)
            a,b=p[:,None,1:5],y[None,:,1:5]
            lo=np.maximum(a[...,:2]-a[...,2:]/2,b[...,:2]-b[...,2:]/2)
            hi=np.minimum(a[...,:2]+a[...,2:]/2,b[...,:2]+b[...,2:]/2)
            inter=np.maximum(hi-lo,0).prod(2)
            iou=inter/(a[...,2:].prod(2)+b[...,2:].prod(2)-inter).clip(min=1e-12)
            for k in np.flatnonzero(matched[i,idx,0]):
                j=len(y)-1-iou[k,::-1].argmax()
                if iou[k,j]<IOU[0]:
                    raise ValueError('Mismatch between boundary and quality targets')
                box=y[j,1:5]
                truth[i,idx[k]]=np.r_[box[:2]-box[2:]/2,box[:2]+box[2:]/2]
                iou[:,j]=-1
    return d['box'].new_tensor(truth),d['box'].new_tensor(matched)


def losses(batch,headout,targets):
    gt,hits=_targets(batch,targets)
    positive=hits[...,0].bool() & _allowed(batch)
    wh=batch['box'][...,2:]-batch['box'][...,:2]
    rel=(gt-batch['box'])/wh.repeat(1,1,2).clamp_min(1e-6)
    tol=gt.new_tensor([1./batch['width'],1./batch['height']]*2)
    valid=(gt>tol)&(gt<1-tol)&positive.unsqueeze(-1)
    label=rel.clamp(-.10,.10)
    regression=F.smooth_l1_loss(headout['offsets'],label,reduction='none',beta=.02)
    regression=(regression*valid).sum()/valid.sum().clamp_min(1)
    # Hold truncated/unsupervised edges exactly fixed during IoU loss computation.
    a=torch.where(valid,headout['boxes'],batch['box'])
    b=torch.where(valid,gt,batch['box'])
    inter=(torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2])).clamp_min(0).prod(-1)
    area=lambda z:(z[...,2:]-z[...,:2]).clamp_min(0).prod(-1)
    iou=inter/(area(a)+area(b)-inter).clamp_min(1e-10)
    use=valid.any(-1)
    boundary=10*regression+((1.-iou)*use).sum()/use.sum().clamp_min(1)
    weight=(.03+batch['score'].sqrt())*_allowed(batch)
    quality=F.binary_cross_entropy_with_logits(headout['adjusted'],hits,reduction='none').mean(-1)
    quality=(quality*weight).sum()/weight.sum().clamp_min(1)
    stats=dict(positive=int(positive.sum()),supervised_edges=int(valid.sum()),
               candidates=int(_allowed(batch).sum()))
    return boundary,quality,stats


@torch.no_grad()
def decode(batch,headout):
    def rows(box, score, sort):
        a,b=box.double().chunk(2,-1)
        out=torch.cat((batch['cls'][...,None],(a+b)/2,b-a,score[...,None]),-1)
        if not bool(out.isfinite().all() & (b>a).all()):
            raise ValueError('Invalid refined detection')
        if sort:
            out=_take(out,score.argsort(dim=1,descending=True,stable=True))
        return [[[int(c),x,y,w,h,s] for c,x,y,w,h,s in frame] for frame in out.cpu().tolist()]
    return dict(control=rows(batch['box'],batch['score'],False),
                B=rows(headout['boxes'],batch['score'],False),
                C=rows(batch['box'],headout['score'],True))
