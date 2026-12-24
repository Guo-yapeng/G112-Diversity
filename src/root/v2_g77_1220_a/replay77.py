"""Replay the paired four-view comparison under the exact fold detector. Full train only in its own process."""
from refit77 import check,D,C,Path,np,sha,read,atomic,dump,os,torch,Quality,apply,sys
import source58 as src,run62 as r,fusion60 as f,register65 as s65,local68 as l
from mix61 import restore,diff,change,split
from export58 import exporter
def models(tag):
    full=tag=='TestFull';d=D if full else Path(os.environ['G71']);c=C if full else Path(os.environ['CACHE71']);path=c/(tag+'_heads.pt');h=read(d/(tag+'_heads.json'));assert h['models']==sha(path) and h['source']['policy']==sha(d/'frozen.sha256') and h['heads']==5
    if full:assert read(d/'fit.json')['model']==h and read(d/'fit.json')['test_labels']==False
    else:assert read(d/tag/'receipt.json')['source']['model']==h
    nets=[]
    for state in torch.load(path,map_location='cpu',weights_only=True):net=Quality();net.load_state_dict(state);nets.append(net.eval())
    assert len(nets)==5;return nets,h['models']
def run(tag):
    check();assert tag in ('Hard','Distribution','Random','TestFull');test=tag=='TestFull';names,n,z,p,meta=src.data(tag,tag=='Hard');ns=names[n:];ema=meta['ema'];s=l.b.roster(tag) if test else split(tag);assert ns==s['val'] and set(names[:n])==set(s['train']) and not set(ns)&set(s['train']);assert len(ns)==(1000 if test else 667)
    if test:
        assert ns==exporter.test_names(Path(os.environ['W']).parent/'datasets/test');train=src.st.base(torch.from_numpy(z['l'][:n]),torch.from_numpy(z['b'][:n]));index={v:i for i,v in enumerate(names[:n])};lib=train[[index[u] for u in s['train']]];assert n==2000 and ema==read(D/'fit.json')['ema']
    else:
        lib,_,h,_=l.read_pair(tag,20);assert n==1333 and h==ema
    v,key=f.fetch(tag,ns,p,ema);assert np.array_equal(v[:,0],p);t=r.m.token(z);g,mu,gs=r.gallery(names,n,t,z);pred,st=r.infer(p,False,t,n,z,g,mu,gs,controls=False);a=r.selected(pred,False,controls=False);a0=f.arms(p,v,z,t,n,False);assert np.array_equal(a['base'],a0['bank']);zero=np.zeros(p.shape[:2]);ap=s65.compose(p,a0['spatial'],a['expert'],zero,a0['unified'],a0['ranking'])['appearance']
    digest=l.init(s,lib);assert set(l.mem)==set(s['train']);assert not any(k in l.mem for k in ns)
    if test:assert digest==read(D/'fit.json')['targets']
    i,j,z0=l.get(tag,s,ap,False);arms,_,counts=l.summarize(ap,i,j,z0,False,tag,tag);u=arms['neighbor'];m=diff(ap,restore(ap,u));nets,w=models(tag);d,_,_=apply(nets,ap,i,j,z0,False,'bits');blend=change(ap,.5*(m+d));without=np.array([not s['refs'][k] for k in ns]);assert np.array_equal(blend[without],ap[without]);restore(a0['views'],blend)
    assert np.array_equal(blend[np.isin(blend[:,:,0],l.RARE)],ap[np.isin(ap[:,:,0],l.RARE)])
    out=dict(spatial=a0['spatial'],views=a0['views'],appearance=ap,neighbor=u,blend=blend);refs={}
    if not test:
        for k,keys in [(60,['spatial','views']),(65,['appearance']),(69,['neighbor']),(72,['blend'])]:
            h,arr=s65.get(k,tag,ns,*keys);refs[str(k)]=h
            for name,arr0 in zip(keys,arr,strict=True):np.testing.assert_array_equal(out[name],arr0)
    else:assert len(i)>0 and len(set(i))>700
    path=C/(tag+'_replay.npz');rec=D/(tag+'_replay.json')
    if not path.exists():atomic(path,lambda fp:np.savez_compressed(fp,names=ns,**out))
    with np.load(path) as file:
        assert file['names'].tolist()==ns
        for key0,array in out.items():np.testing.assert_array_equal(file[key0],array)
    proof=dict(tag=tag,test=test,heads=w,views=key,targets=digest,source=meta,heldout_sources=refs,counts=counts,images=len(ns),verified_fields=list(out),sha=sha(path),code=sha(D/'replay77.py'),frozen=sha(D/'frozen.sha256'),plan=sha(D/'replay.sha256'),test_labels=False)
    if not rec.exists():dump(rec,proof)
    assert read(rec)==proof;print('REPLAY OK',tag,len(ns),counts,flush=True)
if __name__=='__main__':run(sys.argv[1])
