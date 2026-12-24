"""Frozen split-specific EMA20; hook native queries, never the G28/G29 default constructor."""
import time,sys,torch
from concurrent.futures import ThreadPoolExecutor
from data54 import *
import train53 as t, stem50 as stem
from measure54 import read_pair

class SplitTrunk(stem.Trunk):
    def __init__(self,net):
        torch.nn.Module.__init__(self);self.net=net;dec=net.detector.decoder;self.idx=dec.eval_idx
        check(self.idx==3 and dec.reg_max==32 and float(dec.reg_scale)==4,'decoder')
        self.register_buffer('project',stem.packed('dfine_utils').weighting_function(32,dec.up,dec.reg_scale));self.eval()

def load_ema(tag,device):
    check(tag in PINS,'split');folder=O/'B' if tag=='Hard' else D/tag;path=(folder if tag=='Hard' else C/tag)/'ema_020.pt'
    rec=r.read(D/tag/'score_020.json');sha=digest(path);check(sha==rec['ema'] and rec['roster']==PINS[tag],'weight/roster mismatch')
    plan=r.read(folder/'plan.json');s=split(tag);ns=r.read(folder/'roster.json')
    check(ns['train']==s['train'] and ns['val']==s['val'],'EMA mismatch')
    if tag!='Hard':check(plan['split_sha']==PINS[tag] and plan['init']=='DEIMv2-L COCO only','wrong split or initialization')
    ck=torch.load(path,weights_only=True,map_location='cpu');check(ck['epoch']==20 and ck['plan']==r.identity(plan),'checkpoint identity')
    model=g.m.build(O/'deimv2',O/'model.safetensors',g.HW)[0];model.load_state_dict(ck['ema'],strict=True)
    return SplitTrunk(model.requires_grad_(False).eval().to(device)),sha

def chunks(ns,sizes):
    # Preserve FP32 eval order, including both tail batches of size one.
    offsets=np.cumsum([0]+list(sizes));starts=[(j,min(j+2,int(b))) for a,b in zip(offsets,offsets[1:]) for j in range(int(a),int(b),2)]
    check(offsets[-1]==len(ns) and not set(ns)&set(t.a.TEST),'gallery scope')
    with ThreadPoolExecutor(7) as pool:
        def submit(pair):return [pool.submit(t.image,n) for n in ns[slice(*pair)]]
        jobs=[submit(z) for z in starts[:10]]
        for k,(j,end) in enumerate(starts):
            batch=[task.result() for task in jobs.pop(0)]
            if k+10<len(starts):jobs.append(submit(starts[k+10]))
            yield j,end,torch.stack([x for x,_ in batch]),[h for _,h in batch]

def source(tag):
    return dict(epoch=20,roster=PINS[tag],ema=r.read(D/tag/'score_020.json')['ema'],impl=digest(Path(__file__).resolve()),stem=digest(Path(stem.__file__).resolve()),store=t.SRC['store53.py'],img=r.read(S/'coco.json')['images'],precision='FP32 TF32 off')

@torch.inference_mode()
def extract(tag):
    run=D/tag;dest=C/tag;dest.mkdir(exist_ok=True);file=dest/'features.pt';receipt=run/'features.json';src=source(tag)
    if receipt.exists():
        q=r.read(receipt);check(q['source']==src and q['sha256']==digest(file),'feature cache drift');return
    lock=acquire();g.p.initialize();space();s=split(tag);ns=s['train']+s['val'];model,sha=load_ema(tag,'cuda');tr,va,reference,_=read_pair(tag,20)
    check(reference==sha and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'invalid precision/EMA')
    tic=time.monotonic();parts=[];raw={};start=time.monotonic()
    for j,end,x,hashes in chunks(ns,(1333,667)):
        raw.update(zip(ns[j:end],hashes));d=model(x.cuda(non_blocking=True),check=j in (0,1333));u=t.compact(d);parts.append(t.moved(u,'cpu'))
        if end in (2,500,1000,1333,1667,2000):print('features',tag,end,round(time.monotonic()-start,1),flush=True)
    h=hashlib.sha256()
    for n in sorted(ns):h.update((n+' '+','.join(raw[n])+'\n').encode())
    check(h.hexdigest()==src['img'],'image checksum');pack=t.cat(parts)
    check(all(y.shape[0]==len(ns) and torch.isfinite(y).all() for y in pack.values()),'broken cache')
    check(tuple(pack['q'].shape)==(2000,96,224) and tuple(pack['l'].shape)==(2000,300,12),'feature shapes')
    base=t.base(pack['l'].cuda(),pack['b'].cuda());ref=np.concatenate([tr,va]);delta=abs(base-ref)
    # G51 Hard's train images were evaluated in two class-balanced panels, with a padded tail.
    test=delta[1333:] if tag=='Hard' else delta
    check(float(test.max())<=1.3e-7,'native top100 replay failed: '+str(float(test.max())))
    r.write_atomic(file,lambda f:torch.save(dict(names=ns,features=pack,source=src),f));entry=dict(source=src,sha256=digest(file),images=len(ns),val_error=float(delta[1333:].max()),train_error=float(delta[:1333].max()),seconds=round(time.monotonic()-tic,1))
    r.dump(receipt,entry);print('saved',tag,entry,flush=True)

@torch.inference_mode()
def smoke_cpu():
    torch.set_num_threads(2);model,sha=load_ema('Hard','cpu');s=split('Hard');ns=[s['val'][0],next(n for n in s['val'] if n.endswith('.png'))];b=next(chunks(ns,[2]))[2]
    z=t.compact(model(b,check=True));check(z['q'].shape==(2,96,224) and z['l'].shape==(2,300,12),'smoke shape')
    check(all(torch.isfinite(q).all() for q in z.values()),'smoke invalid');print('CPU shape / hook replay OK',sha,ns)

if __name__=='__main__':
    if sys.argv[1]=='--cpu':smoke_cpu()
    else:extract(sys.argv[1])
