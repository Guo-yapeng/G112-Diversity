"""G51 P0. Audit train fit with the same non-augmented G28 FP32 evaluation path."""
import sys,os,json,time,gzip,csv,hashlib,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
G50=Path('/root/v2_g50_1219_a')
sys.path.insert(0,str(G50))
from stem50 import start,a,torch,m,r,sha,event,np,decode,W
import v2_entry as v,v2_metrics as met
RUN=a.G28/'B'
EPOCHS=(4,8,12,16,20,24)
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
def tables(file,rows):
    with (D/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def gt(n,lab):
    root=a.V if lab=='v2' else W.parent/'datasets/train'
    return np.fromstring((root/'labels'/Path(n).with_suffix('.txt')).read_text(encoding='utf-8-sig'),sep=' ').reshape(-1,5)
def assess(names,p,lab='v2'):
    assert len(names)==len(p)==len(set(names))
    out=met.evaluate(dict(name=n,pred=b,gt=gt(n,lab)) for n,b in zip(names,p))
    assert out['invalid_pred']==out['truncated_pred']==0
    return out
def previous(ep):
    rec=read(RUN/f'epoch_{ep:03d}.json');data=rec['dual'];path=RUN/data['file']
    assert sha(path)==data['predictions_sha256']
    rows=json.loads(gzip.decompress(path.read_bytes()))
    assert [u['name'] for u in rows]==a.VAL
    return rec,np.asarray([u['pred'] for u in rows],dtype=float)
def sample():
    counts=np.stack([np.bincount(gt(n,'v2')[:,0].astype(int),minlength=12) for n in a.TR])
    assert counts.sum()==9910 and len(counts)==1333
    # Fix one stratified panel before looking at any train predictions.
    rng=np.random.default_rng(5101);goal=counts.sum(0)*512/len(counts)
    sets=[np.sort(rng.choice(len(counts),512,replace=False)) for _ in range(512)]
    idx=min(sets,key=lambda u:(((counts[u].sum(0)-goal)**2)/goal).sum())
    assert (counts[idx].sum(0)>0).all()
    return idx.tolist()

@torch.inference_mode()
def main():
    lock=start();tic=time.time();met.self_test()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=read(RUN/'plan.json');assert cfg['hw']==[864,1536] and cfg['data']==v.INPUT_HASH
    assert all(sha(W/name)==pin for name,pin in cfg['code'].items())
    train=v.V2Dataset(0,'train',width=1536,seed=None);valid=v.V2Dataset(0,'val',width=1536,seed=None)
    assert train.data.names==a.TR and valid.data.names==a.VAL and not set(a.TR)&set(a.VAL)
    idx=sample();names=[a.TR[i] for i in idx];n=len(names)
    assert not set(names)&set(a.VAL)
    event('probe',n=n,scene_count=len({a.info[j]['scene_group'] for j in names}),code=sha(__file__))
    def fetch(i):
        x,y=train[i];assert y['name']==a.TR[i]
        return x
    with ThreadPoolExecutor(7) as pool:bank=list(pool.map(fetch,idx))
    test=torch.stack([valid[i][0] for i in range(2)]).cuda()
    net=m.build(a.G28/'deimv2',a.G28/'model.safetensors',hw=(864,1536))[0].eval().requires_grad_(False).cuda()
    event('inputs',seconds=round(time.time()-tic,1))
    for ep in (20,24,4,8,12,16):
        then=time.time();rec,hist=previous(ep);file=RUN/f'ema_{ep:03d}.pt'
        dest=D/f'train_{ep:03d}.npz'
        assert sha(file)==rec['dual']['ema_sha256']
        ck=torch.load(file,weights_only=True,map_location='cpu');assert ck['epoch']==ep
        net.load_state_dict(ck['ema'],strict=True);del ck
        pred=np.asarray(decode(net(test)))
        np.testing.assert_allclose(pred,hist[:2],rtol=0,atol=1e-6)
        event('replay',epoch=ep,max_abs=float(abs(pred-hist[:2]).max()))
        if dest.exists():
            with np.load(dest) as f:assert f['names'].tolist()==names and f['ema'].item()==sha(file) and f['pred'].shape==(n,100,6)
            continue
        z=[]
        for j in range(0,n,2):
            x=torch.stack(bank[j:j+2]).cuda(non_blocking=True)
            z.extend(decode(net(x)))
            if (j+2)%128==0:event('predict',epoch=ep,n=j+2,sec=round(time.time()-then,2))
        p=np.asarray(z,dtype=float);assert p.shape==(n,100,6) and np.isfinite(p).all()
        with dest.open('xb') as f:np.savez_compressed(f,names=names,pred=p,ema=sha(file))
        g=assess(names,p);event('epoch',epoch=ep,train=100*g['map'],hard=100*rec['dual']['v2'],elapsed=round(time.time()-tic,1))
    event('done')
if __name__=='__main__':main()
