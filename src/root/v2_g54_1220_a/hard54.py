"""Only fill the missing 821 pictures of G28-B's early training curve. No extra updates."""
import time,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
import torch
from data54 import *
from measure54 import read_hard
from v2_validate import decode

@torch.inference_mode()
def main():
    run=D/'Hard';s=split('Hard');root=O/'B';lock=acquire();g.p.initialize();space()
    check(all(digest(v.HERE/n)==sha for n,sha in r.read(root/'plan.json')['code'].items()),'G28 source drift')
    tr=v.V2Dataset(0,'train',1536);va=v.V2Dataset(0,'val',1536)
    check(tr.data.names==s['train'] and va.data.names==s['val'],'wrong Hard data')
    with np.load(S/'train_004.npz') as f:panel=f['names'].tolist()
    ix=[i for i,n in enumerate(s['train']) if n not in set(panel)];names=[s['train'][i] for i in ix]
    check(len(ix)==821 and len(set(panel))==512,'missing panel')
    def fetch(j):
        x,y=tr[j];check(y['name']==s['train'][j],'name drift');return x
    todo=[e for e in EPOCHS if e<20 and not (run/f'extra_{e:03d}.npz').exists()];jobs=[]
    if todo:
        with ThreadPoolExecutor(7) as pool:bank=list(pool.map(fetch,ix))
        test=torch.stack([va[i][0] for i in range(2)]).cuda()
        net=g.m.build(O/'deimv2',O/'model.safetensors',g.HW)[0].eval().requires_grad_(False).cuda()
    for ep in EPOCHS:
        if ep in todo:
            t=time.monotonic();hist=read_hard(ep,True);file=root/f'ema_{ep:03d}.pt';sha=digest(file)
            ck=torch.load(file,map_location='cpu',weights_only=True);check(ck['epoch']==ep and ck['plan']==r.identity(r.read(root/'plan.json')),'bad Hard checkpoint')
            net.load_state_dict(ck['ema'],strict=True);del ck
            replay=np.asarray(decode(net(test)));np.testing.assert_allclose(replay,hist[:2],rtol=0,atol=1e-6)
            rows=[]
            for j in range(0,len(ix),2):
                batch=torch.stack([bank[j],bank[min(j+1,len(ix)-1)]]).cuda(non_blocking=True)
                rows.extend(decode(net(batch))[:len(ix)-j])
            arr=np.asarray(rows,dtype=float);check(arr.shape==(821,100,6) and np.isfinite(arr).all(),'Hard missing rows')
            r.write_atomic(run/f'extra_{ep:03d}.npz',lambda f:np.savez(f,names=names,pred=arr,ema=sha))
            r.event(run,'completed_complement',epoch=ep,sec=round(time.monotonic()-t,1),max_error=float(abs(replay-hist[:2]).max()))
        jobs.append(subprocess.Popen([sys.executable,str(D/'measure54.py'),'Hard',str(ep)],stdin=subprocess.DEVNULL))
    check(all(k.wait()==0 for k in jobs),'Hard measurement error')
    r.dump(run/'complete.json',dict(source='G28-B',primary=20,scores={str(e):digest(run/f'score_{e:03d}.json') for e in EPOCHS}))
    r.event(run,'complete',epochs=list(EPOCHS))

if __name__=='__main__':main()
