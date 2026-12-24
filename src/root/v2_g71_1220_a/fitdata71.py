"""Use E20 training queries only, with the query image excluded from the references. No box targets stored."""
import local68 as l
from local68 import Path,os,sys,sha,atomic,dump,read,np,mp,ProcessPoolExecutor,gt,ov,f,table,RARE
from core49 import assign
from gate55 import folds
D=Path(os.environ['G71']);C=Path(os.environ['CACHE71'])
def train_roster(tag,s):
    if tag!='TestFull':return s
    # For a future full-data fit select only precomputed image pairs from training to training.
    refs={n:[] for n in s['train']};valid=set(s['train']);assert valid==set(f.ns[:2000])
    for k,(i,j) in enumerate(f.pair):
        if i>=2000:continue
        n,r=f.ns[i],f.ns[j];assert r in valid and n!=r;refs[n].append([r,float(f.geo['corr'][k]),int(f.geo['inliers'][k])])
    for n in refs:refs[n].sort(key=lambda x:(-x[1],-x[2],x[0]))
    return dict(train=s['train'],val=s['val'],refs=refs)
def build(job):
    n,rs=job;assert n in l.mem and n not in rs and all(r in l.mem for r in rs);p=l.mem[n][:,:6];g=gt(n,'v2');ix=np.flatnonzero((p[:,5]>=.055)&~np.isin(p[:,0],RARE));z=np.zeros((len(ix),3,13))
    if not len(ix):return ix,z.astype("f"),np.empty((0,3),dtype="f")
    for k,r in enumerate(rs):z[:,k]=l.evidence(p[ix],f.lookup[n,r],r,None)[:,:13]
    hit=assign(p,g,True)[0][ix]>=0;y=np.c_[hit[:,:3].mean(1),hit[:,3:6].mean(1),hit[:,6:].mean(1)]
    return ix,z.astype('f'),y.astype('f')
def fitdata(tag,s,p,ema):
    s=train_roster(tag,s);ns=s['train'];assert set(ns)==set(l.mem) and not set(ns)&set(s['val']);ids=folds(s);fold=dict(zip(ns,ids));jobs=[]
    for n in ns:
        rs=[t[0] for t in s['refs'][n][:3]];assert all(fold[n]==fold[v] and n!=v for v in rs)
        if rs:jobs.append((n,rs))
    name=C/(tag+'_fit.npz');note=D/(tag+'_fit.json');key=dict(sha=sha(D/'fitdata71.py'),ema=ema,proposals=l.hashlib.sha256(p.tobytes()).hexdigest(),jobs=l.hashlib.sha256(repr(jobs).encode()).hexdigest(),code68=sha(l.D/'local68.py'))
    if not note.exists():
        print('build',tag,len(jobs),flush=True);index={n:i for i,n in enumerate(ns)}
        with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:out=list(pool.map(build,jobs,chunksize=6))
        i=np.repeat([index[n] for n,rs in jobs],[len(ix) for ix,z,y in out]);j=np.concatenate([ix for ix,z,y in out]);z=np.vstack([z for ix,z,y in out]);y=np.vstack([y for ix,z,y in out]);assert len(y)==len(i)==len(j)==len(z) and z.shape[1:]==(3,13) and np.isfinite(z).all()
        atomic(name,lambda fd:np.savez_compressed(fd,names=ns,i=i,j=j,z=z,y=y,fold=ids[i]));dump(note,dict(key=key,sha=sha(name),images=len(jobs),proposals=len(i),group_sizes=np.bincount(ids[i]).tolist()))
    rec=read(note);assert rec['key']==key and sha(name)==rec['sha'];print(tag,rec['group_sizes'],flush=True)
    with np.load(name) as a:
        assert a['names'].tolist()==ns and np.array_equal(a['fold'],ids[a['i']]);return [a[k] for k in ('i','j','z','y','fold')],rec['sha']
def run(tag):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');s,p,q,ema=l.get_bank(tag);l.init(s,p);fitdata(tag,s,p,ema)
if __name__=='__main__':run(sys.argv[1])
