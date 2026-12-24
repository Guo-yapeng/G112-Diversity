"""Read the reference boxes, query features and distribution increments of D-FINE."""
import importlib
import torch
import g31_heads as h


def clip(x):
    a,b=x.chunk(2,-1)
    return torch.cat([a-b*.5,a+b*.5],-1).clamp(0.,1.)


class Tap:
    def __init__(self,model):
        self.model=model
        self.dec=dec=model.gated.detector.decoder
        self.idx=dec.eval_idx
        self.handles=[]
        self.ctx=None
        assert self.idx>=1 and self.idx==dec.decoder.eval_idx
        self.last=dec.decoder.layers[self.idx]
        self.dist=importlib.import_module(type(self.last).__module__).distance2bbox
        def hook(key):
            def grab(m,args,out):
                if self.ctx is None:
                    return
                c=self.ctx
                if key=='history':
                    c[key].append(args[0])
                    c['project']=args[1]
                elif key=='initial':
                    c[key]=out[3][-1]
                elif key=='last':
                    c[key]=args
                elif key.startswith('z'):
                    c[key]=args[0].abs().amax(-1)==0
                else:
                    c[key]=args[0]
            return grab
        for k,m in [('last',self.last),('history',dec.integral),('initial',dec.decoder)]:
            self.handles.append(m.register_forward_hook(hook(k)))
        for i in range(self.idx-1,self.idx+1):
            mlp=dec.dec_bbox_head[i]
            self.handles.extend([mlp.register_forward_hook(hook('q'+str(i))),
                                 mlp.layers[-1].register_forward_hook(hook('z'+str(i)))])

    def close(self):
        for hook in self.handles:
            hook.remove()
        self.handles.clear()

    def integrate(self,d,corners):
        return self.dist(d['initial'],self.dec.integral(corners,d['project']),self.dec.reg_scale)

    @torch.no_grad()
    def __call__(self,x):
        assert not self.model.training and self.handles and x.dtype==torch.float32
        c=self.ctx={'history':[]}
        try:
            raw=self.model(x)
        finally:
            self.ctx=None
        assert len(c['history'])==self.idx+1
        ids,cls,box,score,logit=h._select(raw)
        c.update(raw=raw,ids=ids,cls=cls,box=box,score=score,wh=box[...,2:]-box[...,:2],
                 width=x.shape[-1],height=x.shape[-2])
        assert c['last'][1].shape==(len(x),300,1,4)
        return c


@torch.no_grad()
def decode(d,xyxy):
    return h.decode(d,dict(boxes=xyxy,score=d['score']))['B']
