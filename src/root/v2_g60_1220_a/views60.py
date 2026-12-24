"""Split-specific three extra deterministic views. The original 1536 predictions are not replaced."""
from pathlib import Path
import sys,os,time,hashlib,json,shutil,torch,cv2 as cv,numpy as np
from concurrent.futures import ThreadPoolExecutor
from data54 import acquire,g,split,PINS,r,O
from measure54 import read_pair
from flow55 import sha,atomic,read,dump
import store53 as st
from stem50 import I,a
from v2_validate import decode
import g21_ir
D=Path(os.environ['G60']);C=Path(os.environ['CACHE60']);G54=Path(os.environ['G54']);C54=Path(os.environ['CACHE54']);G45=Path('/root/v2_g45_1219_a')
PINS45={'val':'7894088196fe3bd0f3a5b83b9036d2770090f20e3ebc9723813221d17e48403c','test':'16268ade79916df3740933a3c0471f08f1db2acb20731709a53e84b3b56b26f5'}
def historical(tag,ns,p):
    assert tag in ('Hard','TestFull');name='val' if tag=='Hard' else 'test';f=G45/(name+'_views.npz');key=sha(f);assert key==PINS45[name]
    with np.load(f) as z:assert z['names'].tolist()==ns;v=z['pred']
    # G45 ran batch 4 (both orientations); use identical single-view baseline to G50/G58 regardless of ties.
    delta=np.abs(v[:,0]-p).max((1,2));print(tag,'historical anchor differences',int((delta>1.e-6).sum()),flush=True);assert int((delta>1.e-6).sum())==(3 if tag=='Hard' else 0);v[:,0]=p
    return v,key
def raw(n):
    assert n in a.ALL and n not in a.TEST
    return g21_ir.unpack(a.DATA/'train',n)
def images(ns):
    assert len(ns)==667 and len(set(ns))==len(ns);start=time.monotonic();bank={};h=hashlib.sha256()
    with ThreadPoolExecutor(7) as pool:
        for n,(data,dig) in zip(ns,pool.map(raw,ns),strict=True):
            h.update((n+' '+','.join(dig)+'\n').encode());bank[n]=data
    print('images',len(bank),round(time.monotonic()-start,2),h.hexdigest(),flush=True);return bank,h.hexdigest()
def build(tag,ep,width,ema,device):
    assert width in (1536,2048) and ep==20;folder=O/'B' if tag=='Hard' else G54/tag;path=(folder if tag=='Hard' else C54/tag)/'ema_020.pt';s=split(tag);plan=read(folder/'plan.json');roster=read(folder/'roster.json')
    assert all(roster[k]==s[k] for k in ['train','val']);assert sha(path)==ema
    if tag!='Hard':assert plan['split_sha']==PINS[tag] and plan['init']=='DEIMv2-L COCO only'
    state=torch.load(path,weights_only=True,map_location='cpu');assert state['epoch']==ep and state['plan']==r.identity(plan)
    net,_,pf=g.m.build(O/'deimv2',O/'model.safetensors',(width*9//16,width));weights=state['ema'];assert pf['sha256']==g.m.COCO_SHA256
    fixed=[]
    for k,t in net.state_dict().items():
        if k in ('detector.decoder.anchors','detector.decoder.valid_mask'):
            if width==1536:assert torch.equal(t,weights[k])
            weights[k]=t;fixed.append(k)
    assert len(fixed)==2;net.load_state_dict(weights,strict=True);return net.requires_grad_(False).eval().to(device)
@torch.inference_mode()
def extra(tag,width,bank,ema,p,bs=2):
    tic=time.monotonic();net=build(tag,20,width,ema,'cuda');ns=list(bank);batches=[];torch.cuda.reset_peak_memory_stats();ver=[]
    with ThreadPoolExecutor(6) as pool:
        def submit(i):return [pool.submit(I.project,(bank[n],width)) for n in ns[i:i+bs]]
        work=[submit(bs*j) for j in range(5)]
        for k in range(0,len(ns),bs):
            x=torch.stack([u.result() for u in work.pop(0)]).cuda(non_blocking=True);work.append(submit(k+5*bs));assert x.shape[-1]==width
            if width==1536:
                if k==0 and bs==2:
                    native=np.asarray(decode(net(x)));ver.append(float(abs(native-p[:bs]).max()));assert ver[-1]<=1.3e-7,ver[-1]
                out=np.asarray(decode(net(x.flip(-1))),float)[:,None];out[:,:, :,1]=1-out[:,:,:,1]
            else:
                n=len(x);arr=np.asarray(decode(net(torch.cat((x,x.flip(-1)),0))),float);arr[n:,:,1]=1-arr[n:,:,1];out=np.stack([arr[:n],arr[n:]],axis=1)
            batches.append(out)
            if k in (0,100,300,500):print('inference',tag,width,bs,k,round(time.monotonic()-tic,2),round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
    v=np.vstack(batches);assert v.shape==(len(ns),1 if width==1536 else 2,100,6) and np.isfinite(v).all() and (np.diff(v[...,5],axis=-1)<=0).all()
    return v,dict(bs=bs,first_replay=ver,sec=round(time.monotonic()-tic,2))
def source(tag,ema):
    return dict(sha=sha(Path(__file__).resolve()),tag=tag,ema=ema,split=PINS[tag],g45=sha(Path(I.__file__).resolve()),coco=g.m.COCO_SHA256,inputs=read(G54/tag/'plan.json')['raw'],precision='FP32 TF32 off')
def fetch(tag,ns,p,ema):
    if tag in ('Hard','TestFull'):return historical(tag,ns,p)
    assert ns==split(tag)['val'];views=[p[:,None]];ch=hashlib.sha256();checks=[]
    for width in (1536,2048):
        file=C/f'{tag}_{width}.npz';rec=read(D/f'{tag}_{width}.json');assert rec['source']==source(tag,ema) and sha(file)==rec['sha']
        checks.append(rec['images']);ch.update(rec['sha'].encode())
        with np.load(file) as f:assert f['names'].tolist()==ns;views.append(f['views'])
    assert len(set(checks))==1;return np.concatenate(views,axis=1),ch.hexdigest()
def run(tag):
    assert tag in ['Distribution','Random'] and (G54/'verified.json').is_file();lock=acquire();g.p.initialize();assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    ns=split(tag)['val'];_,p,ema,_=read_pair(tag,20);assert len(p)==667;bank,dig=images(ns);src=source(tag,ema)
    for w in [1536,2048]:
        path=C/f'{tag}_{w}.npz';receipt=D/f'{tag}_{w}.json';assert shutil.disk_usage(C).free>1.6*2**30
        if receipt.exists():assert read(receipt)['images']==dig;continue
        torch.cuda.empty_cache();out=None
        try:out=extra(tag,w,bank,ema,p,2)
        except torch.cuda.OutOfMemoryError:print('OOM, try bs1',tag,w,flush=True)
        if out is None:
            torch.cuda.empty_cache();out=extra(tag,w,bank,ema,p,1)
        pred,info=out;atomic(path,lambda h:np.savez_compressed(h,names=ns,views=pred));dump(receipt,dict(sha=sha(path),source=src,images=dig,**info));print('saved',tag,w,info,flush=True)
    v,key=fetch(tag,ns,p,ema);assert v.shape==(667,4,100,6) and np.array_equal(v[:,0],p);print('finished',tag,key,flush=True)
@torch.inference_mode()
def smoke():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');torch.set_num_threads(3);s=split('Hard');n=s['val'][0];_,p,ema,_=read_pair('Hard',20)
    for width in [1536,2048]:
        net=build('Hard',20,width,ema,'cpu');x=I.project((raw(n)[0],width))[None];q=np.asarray(decode(net(x)));assert q.shape==(1,100,6) and np.isfinite(q).all();print('cpu forward',n,width,q.shape,'top class/score',q[0,0,[0,5]],flush=True)
    print('CPU shape smoke only. Not a GPU numeric replay.')
if __name__=='__main__':
    if sys.argv[1]=='--cpu':smoke()
    else:run(sys.argv[1])
