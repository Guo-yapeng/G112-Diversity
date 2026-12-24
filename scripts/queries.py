"""Rebuild only the native G50 base and the G53 store used downstream, not experimental heads."""
import hashlib, json, os, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import store53 as s
import torch

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scratch',type=Path,help='Separate read-only-source verification run')
    args=ap.parse_args()
    lock=s.start()
    net=s.Trunk(True)
    folder,receipts,base = s.STORE,s.D,s.G50
    if args.scratch:
        args.scratch.mkdir(parents=True,exist_ok=False)
        folder,receipts,base=args.scratch/'data',args.scratch,args.scratch
    folder.mkdir(exist_ok=True)
    weights=s.a.G29/'B/ema_020.pt'
    pin=s.sha(weights)
    assert pin == json.loads((weights.parent/'summary.json').read_bytes())['best_sha256']
    for tag,names in [('test',s.a.TEST),('gallery',sorted(s.a.ALL))]:
        path = folder/f'{tag}.pt'
        note = receipts/f'{tag}_cache.json'
        assert not path.exists() and not note.exists()
        expected = s.I.TEST_SHA if tag=='test' else json.loads((s.G51/'coco.json').read_bytes())['images']
        h=hashlib.sha256()
        parts=[]
        with ThreadPoolExecutor(7) as pool:
            def batch(i):
                return [pool.submit(s.image,n) for n in names[i:i+4]]
            queue=[batch(j*4) for j in range(4)]
            for i in range(0,len(names),4):
                rows=[t.result() for t in queue.pop(0)]
                queue.append(batch(i+16))
                for n,(_,ds) in zip(names[i:i+4],rows,strict=True):
                    h.update((n+' '+','.join(ds)+'\n').encode())
                d=net(torch.stack([x for x,_ in rows]).cuda(),check=i==0)
                parts.append(s.moved(s.compact(d),'cpu'))
                if (i+4)%200==0:print(tag,i+4,flush=True)
        assert h.hexdigest()==expected
        u=s.cat(parts)
        assert len(u['q'])==len(names) and all(torch.isfinite(v).all() for v in u.values())
        with path.open('xb') as fh:
            torch.save(dict(names=names,features=u),fh)
        with note.open('x') as fh:
            json.dump(dict(raw=expected,sha=s.sha(path),code=s.sha(s.__file__),images=len(names),ema=pin,
                           builder=s.sha(Path(__file__))),fh,indent=2)
        if tag=='test':
            p=s.base(u['l'],u['b'])
            with (base/'test.npz').open('xb') as f:
                np.savez_compressed(f,names=names,base=p)
        print(tag,s.sha(path),'images',len(names),flush=True)
        if args.scratch:
            old=torch.load(s.STORE/path.name,map_location='cpu',weights_only=True)
            assert old['names']==names and set(u)==set(old['features'])
            for k,t in u.items():
                torch.testing.assert_close(t,old['features'][k],atol=0,rtol=0)
            print('Verified exact tensors:',tag,sorted(u))
if __name__=='__main__':main()
