"""G50: frozen DEIMv2-L trunk; preserve all decoder queries, before TopK."""
import os,sys,math,fcntl,json,time,shutil,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
D=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/ML_test/v2_workspace')
OUT=W/'analysis_g50_1219'
for i in (28,29,43,45,47,48,49):
    os.environ['G'+str(i)]=f'/root/v2_g{i}_1219_a'
sys.path.insert(0,os.environ['G45'])
import infer45 as I
from infer45 import a,m,r,event,torch,np,sha,decode
from torch import nn
from torch.nn import functional as F
WIDTH=1536
SEED=5019
PINS={'infer45.py':'044b6ae7af448af89a8806f5b7699f27273cd6fd5fef3a7095a355d21032307b',
      'data43.py':'86f693e239f9547bd30d48b3378dae4794a30f0f7374e2a3fad4415262a1d1c1',
      'g28_model.py':'a1229d89cdeae7da4bf59a688c5605f79695b807174a9872fe8e64463aa5baa6'}
def start():
    lock=(W/'stage1/single_gpu.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for s in (I,a,m):assert sha(s.__file__)==PINS[Path(s.__file__).name]
    r.environment(SEED)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    event('start',gpu=torch.cuda.get_device_name(),py=sys.version.split()[0],torch=torch.__version__,code=sha(__file__),free=round(shutil.disk_usage(OUT).free/2**30,2))
    return lock

def packed(module):
    return m._official(a.G28/'deimv2')('deim.'+module)

def sizes(box):
    return box[...,2:].clamp_min(1e-5)

def sample(f,grid):
    return F.grid_sample(f,grid.mul(2).sub(1),mode='bilinear',align_corners=False,padding_mode='zeros').permute(0,2,3,1)

def evidence(x,box,streams):
    # Penultimate decoder reference. No GT, score threshold, NMS or class routing.
    B,Q=box.shape[:2]
    wh=sizes(box)
    px=wh*box.new_tensor([x.shape[3],x.shape[2]])
    scale=px.prod(-1).sqrt().clamp_min(1).log2()-5
    priors=(-1.35*(scale[...,None]-box.new_tensor([0.,1.,2.])).square()).softmax(-1)
    roi=box[...,:2].unsqueeze(2)+wh.unsqueeze(2)*box.new_tensor([[0,0],[-.28,-.28],[-.28,.28],[.28,-.28],[.28,.28]])
    tok=[]
    for stream in streams:
        pooled=torch.stack([sample(f,roi).mean(2) for f in stream],2)
        tok.append((pooled*priors[...,None]).sum(2))
    # Outward profiles across each side. Avoid interpreting invalid/zero padding as an edge.
    along=torch.linspace(-.45,.45,16,device=x.device)
    norm=torch.linspace(-1.,1.,13,device=x.device)
    axis=box.new_tensor([[-1.,0.],[0.,-1.],[1.,0.],[0.,1.]])
    band=torch.maximum(wh*.14,box.new_tensor([4./x.shape[3],4./x.shape[2]]))
    start=box[...,:2].unsqueeze(2)+axis*wh.unsqueeze(2)*.5
    s=start[...,None,:]+(axis*band.unsqueeze(2))[...,None,:]*norm[:,None]
    t=(axis.flip(-1).abs()*wh.unsqueeze(2))[...,None,:]*along[:,None]
    grid=(s.unsqueeze(-2)+t.unsqueeze(-3)).reshape(B,Q,-1,2)
    lum=x[:,0:1]*.299+x[:,1:2]*.587+x[:,2:3]*.114
    support=torch.cat([torch.ones_like(lum),x[:,5:7]],1)
    v=torch.cat((lum,x[:,3:5]),1)
    parts=sample(torch.cat((v*support,support),1),grid).view(B,Q,4,13,16,6)
    raw,mask=parts.chunk(2,-1)
    pix=raw/mask.clamp_min(.05)
    diff=pix.diff(dim=3)
    valid=torch.minimum(mask[:,:,:,1:],mask[:,:,:,:-1])
    den=valid.sum(4).clamp_min(1.)
    ab=(diff.abs()*valid).sum(4)/den
    signed=(diff*valid).sum(4)/den
    cover=valid.mean(4)
    profile=torch.cat([ab,signed,cover],3).permute(0,1,2,4,3)
    # ROI reliability and scene contrast, separately in each modality.
    z=sample(torch.cat((v*support,support),1),roi)
    value,seen=z.chunk(2,-1)
    mu=value.sum(2)/seen.sum(2).clamp_min(1.)
    sigma=(((value-seen*mu.unsqueeze(2)).square().sum(2)/seen.sum(2).clamp_min(1.))+1e-8).sqrt()
    small_v=v[:,:,::16,::16];small_s=support[:,:,::16,::16]
    den=small_s.sum((2,3)).clamp_min(1)
    avg=(small_v*small_s).sum((2,3))/den
    std=(((small_v-avg[:,:,None,None]).square()*small_s).sum((2,3))/den).sqrt()
    quality=torch.stack([mu,sigma,seen.mean(2),cover.mean((2,3)),avg[:,None].expand_as(mu),std[:,None].expand_as(mu)],-1)
    return dict(token=torch.stack(tok,2).half(),profile=profile.half(),quality=quality.half(),scale=px)

class Trunk(nn.Module):
    """Record the last Transformer state, FDR distributions and per-modality pyramids."""
    def __init__(self,full=False,width=WIDTH):
        super().__init__()
        self.net=I.model(full,width)
        dec=self.net.detector.decoder
        self.idx=dec.eval_idx
        assert self.idx==3 and dec.reg_max==32 and float(dec.reg_scale)==4
        proj=packed('dfine_utils').weighting_function(32,dec.up,dec.reg_scale)
        self.register_buffer('project',proj)
        self.eval()

    def cls_weight(self):return self.net.detector.decoder.dec_score_head[self.idx].weight.detach().clone()

    @torch.no_grad()
    def forward(self,x,check=False):
        assert not self.net.training and x.shape[1]==7 and x.dtype==torch.float
        net=self.net;det=net.detector;dec=det.decoder
        rgb=det.backbone(net._rgb(x))
        ir=net.ir(x[:,3:4],x[:,5:6],rgb)
        dep=net.depth(x[:,4:5],x[:,6:7],rgb)
        feats=det.encoder([a+b+c for a,b,c in zip(rgb,ir,dep)])
        memo={}
        def last(layer,args,out):
            memo['query']=out
            memo['prev']=args[1].squeeze(2)
        def fdr(layer,args,out):
            memo['corners']=out[2][-1]
            memo['ref']=out[3][-1]
        h1=dec.decoder.layers[self.idx].register_forward_hook(last)
        h2=dec.decoder.register_forward_hook(fdr)
        try:base=dec(feats)
        finally:h1.remove();h2.remove()
        dist=dec.integral(memo['corners'],self.project)
        prob=memo['corners'].view(len(x),300,4,33).softmax(-1)
        d=dict(query=memo['query'],ref=memo['ref'],prev=memo['prev'],dist=dist,prob=prob.half(),box=base['pred_boxes'],logits=base['pred_logits'])
        d.update(evidence(x,memo['prev'],(rgb,ir,dep)))
        if check:
            native=net(x)
            replay=packed('dfine_utils').distance2bbox(memo['ref'],dist,dec.reg_scale)
            logit=dec.decoder.lqe_layers[self.idx](dec.dec_score_head[self.idx](memo['query']),memo['corners'])
            for key,value in [('pred_boxes',replay),('pred_logits',logit)]:
                torch.testing.assert_close(value,native[key],atol=1e-6,rtol=1e-6)
                torch.testing.assert_close(base[key],native[key],atol=0,rtol=0)
            event('replay',shapes={k:list(v.shape) for k,v in d.items()},native_exact=True)
        return {k:f.contiguous() for k,f in d.items()}

def batches(bank,names,width=WIDTH,bs=4,flip=False):
    with ThreadPoolExecutor(6) as pool:
        def submit(i):return [pool.submit(I.project,(bank[n][0],width)) for n in names[i:i+bs]]
        jobs=[submit(0),submit(bs)]
        for i in range(0,len(names),bs):
            x=torch.stack([j.result() for j in jobs.pop(0)]).cuda(non_blocking=True)
            jobs.append(submit(i+2*bs))
            yield x.flip(-1) if flip else x

def digest(bank,names):
    h=hashlib.sha256()
    for n in names:h.update((n+' '+','.join(bank[n][2])+'\n').encode())
    return h.hexdigest()

def dump(path,obj):
    assert shutil.disk_usage(path.parent).free>1250*2**20
    with path.open('xb') as f:torch.save(obj,f)
    return (path.name,sha(path),path.stat().st_size)

@torch.inference_mode()
def cache(tag,net,bank,names,flip=False):
    tic=time.time();files=[];buf=[];count=0;start=0
    for x in batches(bank,names,flip=flip):
        d=net(x,check=count==0)
        buf.append({k:v.cpu() for k,v in d.items()});count+=len(x)
        if count%128 and count<len(names):continue
        data={k:torch.cat([b[k] for b in buf]) for k in d}
        assert all(v.shape[:2]==(count-start,300) and torch.isfinite(v).all() for v in data.values())
        dest=OUT/f'{tag}_{start:04}.pt'
        files.append(dump(dest,dict(data=data,names=names[start:count])))
        event('cache',tag=tag,count=count,sec=round(time.time()-tic,1),gpu_GB=round(torch.cuda.max_memory_allocated()/2**30,2))
        start=count;buf.clear()
    assert start==len(names)
    info=dict(files=files,source=sha(__file__),ema=sha(a.G28/'B/ema_020.pt'),raw=digest(bank,names),flip=flip,shape=[len(names),300])
    with (OUT/f'{tag}.json').open('x') as f:json.dump(info,f,indent=2)

def main():
    lock=start();net=Trunk()
    assert sha(a.G28/'B/ema_020.pt')=='f91f697538b1f025459d57f4359baa20447e3c6ab1cfb7b97f3ab551d733a696'
    demo=a.load(a.TR[:4]);net(next(batches(demo,a.TR[:4])),True)
    event('preflight_passed')
    if 'smoke' in sys.argv:return
    bank=a.load(a.ALL)
    assert digest(bank,a.ALL)==I.HOLD_SHA and [sum(len(bank[n][1]) for n in ns) for ns in (a.TR,a.VAL)]==[9910,4588]
    if 'flip' in sys.argv:cache('flip',net,bank,a.TR,True)
    else:
        cache('train',net,bank,a.TR)
        cache('val',net,bank,a.VAL)
    event('done')
if __name__=='__main__':main()
