"""Verified, read-only visual feature providers. No test-trained weights in held-out runs."""
from survey57 import b,sha,dump,read,table,atomic,np,sys,os,time,met,assign,baseline,iou,ov,gt,Path,split,read_pair
from data54 import PINS
import store53 as st
import torch
from scipy.special import expit,logit
from core49 import sort
D=Path(os.environ['G58']);C=Path(os.environ['CACHE58']);G54=Path(os.environ['G54']);C54=Path(os.environ['CACHE54']);G53=Path(os.environ['G53']);G50=Path(os.environ['G50'])
def data(tag,dev=False):
    torch.set_num_threads(2);assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    if tag=='TestFull':
        assert not dev;s=b.roster(tag);ns,raw=st.full();n=len(s['train']);ema=sha(st.a.G29/'B/ema_020.pt');assert ema==read(st.a.G29/'B/summary.json')['best_sha256']
        with np.load(G50/'test.npz') as z:assert z['names'].tolist()==s['val'];p=z['base']
        meta={'mode':'G29_full','src':[sha(G53/(u+'_cache.json')) for u in ('gallery','test')]}
    else:
        s=split(tag);n=len(s['train']);_,p,ema,_=read_pair(tag,20)
        if dev:
            assert tag=='Hard';ns,raw=st.hard();meta={'mode':'G28_TF32','src':[sha(st.OUT/(u+'.json')) for u in ('train','val')]}
            with np.load(G53/'outputs/G28.npz') as z:
                print('g28',z.files[:6],flush=True);assert z['names'].tolist()==s['val'];p=z['base']
        else:
            rec=read(G54/tag/'features.json');path=C54/tag/'features.pt';assert rec['sha256']==sha(path) and rec['source']['ema']==ema and rec['source']['roster']==PINS[tag];d=torch.load(path,map_location='cpu',weights_only=True);ns=d['names'];raw=d['features'];assert d['source']==rec['source'];meta={'mode':'G54_FP32','src':rec['sha256']}
    assert set(ns[:n])==set(s['train']) and ns[n:]==s['val'] and not set(ns[:n])&set(ns[n:]) and len(set(ns))==len(ns);meta.update(ema=ema,train=n,val=len(ns)-n)
    assert torch.equal(raw['idx'],st.order(raw['l']));native=st.base(raw['l'][n:],raw['b'][n:]);print('decode',tag,p.shape,np.max(abs(native-p)),flush=True);np.testing.assert_allclose(p,native,atol=1.3e-7,rtol=0)
    z={k:a.cpu().numpy() for k,a in raw.items()};assert np.isfinite(z['q']).all() and np.isfinite(z['roi']).all()
    return ns,n,z,p,meta
if __name__=='__main__':
    tag=sys.argv[1];ns,n,z,p,meta=data(tag,'--dev' in sys.argv);print(meta)
    for k,v in z.items():print(k,v.shape,v.dtype)
