"""Compact query store for single-frame G28/29 and independent G52 split probes."""
import os,sys,time,json,hashlib,csv,math,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
D=Path(__file__).resolve().parent
G50,G51,G52=[D.parent/f'v2_g{i}_1219_a' for i in (50,51,52)]
sys.path.insert(0,str(G52))
from memory52 import roster,a,torch,np,decode,sha,event,F,active
from stem50 import I,W,start,Trunk,OUT
from train50 import cache_read
from extract51 import CACHE
import g21_ir
from probe52 import unpack,net as probe_net
STORE=W/'analysis_g53_1219';Q=96
def order(l):return l.amax(-1).argsort(dim=1,stable=True,descending=True)[:,:Q]
def top(x,idx):return x[torch.arange(len(x),device=x.device)[:,None],idx]
def compact(d):
    b,l=d['box'],d['logits'];idx=order(l);p={k:top(d[k],idx) for k in ('query','token','prob','quality','dist','profile')}
    s=torch.cat([p['quality'].flatten(2).float(),p['prob'].float().topk(3,dim=-1).values.flatten(2),p['dist'].float(),p['token'][:,:,1:].float().norm(dim=-1).log1p()],-1)
    assert s.shape[-1]==36
    return dict(q=p['query'].half(),roi=p['token'][:,:,0].half(),sen=s.half(),edge=p['profile'][...,:12].half(),l=l.float(),b=b.float(),idx=idx)
def cat(parts):return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}
def moved(x,device):return {k:t.to(device) for k,t in x.items()}
def base(l,b):return np.asarray(decode(dict(pred_logits=l,pred_boxes=b)))
def image(n):
    data,dig=g21_ir.unpack(a.DATA/('test' if n in testset else 'train'),n)
    return I.project((data,1536)),dig
testset=set(a.TEST)
@torch.inference_mode()
def extract():
    lock=start();tic=time.time();model=Trunk(True);STORE.mkdir(exist_ok=True)
    assert sha(a.G29/'B/ema_020.pt')=='9d2726bea20d33dc86adffbb31e58ffb1ac968bf71174a01b8bd3ae646fa112d'
    with np.load(G50/'test.npz') as f:assert f['names'].tolist()==a.TEST;expected=f['base']
    for tag,ns in [('test',a.TEST),('gallery',sorted(a.ALL))]:
        pin=I.TEST_SHA if tag=='test' else json.loads((G51/'coco.json').read_text())['images'];h=hashlib.sha256();parts=[];path=STORE/f'{tag}.pt'
        if path.is_file():
            info=json.loads((D/f'{tag}_cache.json').read_text());assert info['sha']==sha(path) and info['raw']==pin;continue
        with ThreadPoolExecutor(7) as pool:
            def submit(i):return [pool.submit(image,n) for n in ns[i:i+4]]
            jobs=[submit(j*4) for j in range(4)]
            for i in range(0,len(ns),4):
                chunk=[t.result() for t in jobs.pop(0)];jobs.append(submit(i+16))
                for n,(_,ds) in zip(ns[i:i+4],chunk):h.update((n+' '+','.join(ds)+'\n').encode())
                d=model(torch.stack([v for v,_ in chunk]).cuda(),check=i==0);pack=compact(d)
                if tag=='test':np.testing.assert_allclose(base(pack['l'],pack['b']),expected[i:i+4],atol=1e-7,rtol=0)
                parts.append(moved(pack,'cpu'))
                if not i or (i+4)%200==0:event('cache',tag=tag,n=i+4,elapsed=round(time.time()-tic,1))
        assert h.hexdigest()==pin and shutil.disk_usage(STORE).free>2*2**30
        u=cat(parts);assert len(u['q'])==len(ns) and all(torch.isfinite(v).all() for v in u.values())
        with path.open('xb') as f:torch.save(dict(names=ns,features=u),f)
        with (D/f'{tag}_cache.json').open('x') as f:json.dump(dict(raw=pin,sha=sha(path),code=sha(__file__),images=len(ns),ema=sha(a.G29/'B/ema_020.pt')),f,indent=2)
        event('saved',tag=tag,bytes=path.stat().st_size,verified=True)
    event('done')
def full():
    parts=[];ns=[]
    for tag in ('gallery','test'):
        info=json.loads((D/f'{tag}_cache.json').read_text());path=STORE/f'{tag}.pt';assert info['sha']==sha(path) and info['code']==sha(__file__)
        ck=torch.load(path,map_location='cpu',weights_only=True);parts.append(ck['features']);ns+=ck['names']
    assert ns==sorted(a.ALL)+a.TEST;return ns,cat(parts)
def hard():
    return a.TR+a.VAL,cat([compact(cache_read(tag,ns,300)) for tag,ns in [('train',a.TR),('val',a.VAL)]])
@torch.no_grad()
def probe(tag):
    ck=torch.load(G52/(tag+'_head.pt'),weights_only=True,map_location='cpu');assert ck['roster']==sha(G51/(tag+'.json'))
    net=probe_net();net.load_state_dict(ck['head']);net=net.eval().cuda();parts=[]
    assert sha(CACHE)==json.loads((G51/'coco.json').read_text())['sha']
    with np.load(CACHE) as f:
        ns=f['names'].tolist();assert ns==sorted(a.ALL) and f['official'].item()==ck['source']
        z=torch.from_numpy(f['z']).cuda().float();b=torch.from_numpy(f['b']).cuda().float()
    x=unpack(z,b);l=torch.cat([net(t) for t in x.split(48)]);idx=order(l);y=top(z,idx)
    return ns,moved(dict(q=y[:,:,:224].half(),roi=y[:,:,224:448].half(),sen=y[:,:,-36:].half(),edge=y.new_zeros(len(y),Q,4,3,12).half(),l=l,b=b,idx=idx),'cpu')
if __name__=='__main__':extract()
