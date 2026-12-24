"""Image-only spatial verification cache. No model checkpoints or annotations."""
import cv2 as cv,numpy as np,os,time,hashlib,json,sys,shutil,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
D=Path(os.environ['G55']);C=Path(os.environ['CACHE55']);R=Path(os.environ['G53']);W=Path(os.environ['W']);S=Path(os.environ['G51'])
IM=R.parent/'v2_g38_1219_a/gray.npy';H=R/'warps.npz';BASE=C/'motion';BS=180
PINS={IM:'88f81f0dbb309f8abc7c73831a7b02518ca9995900854e8a917faa85900780cc',H:'3f49c18c2b7e4ee4c82fd6b56b604187ce7ccbe2fde040e7c35845d3ef9f3b6e'}
def sha(p):
    assert p.resolve(strict=True)==p;h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def atomic(p,fn):
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    with tmp.open('xb') as f:fn(f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def dump(p,x):atomic(p,lambda f:f.write((json.dumps(x,allow_nan=False,indent=2)+'\n').encode()))
def load():
    global src,ns,ix,pair,project,lookup,geo
    cv.setNumThreads(1);cv.ocl.setUseOpenCL(False)
    assert all(sha(p)==d for p,d in PINS.items());src=np.load(IM,mmap_mode='r');assert src.shape==(3000,360,640)
    with np.load(H) as f:geo=dict(f)
    ns=geo['names'].tolist();ix={n:i for i,n in enumerate(ns)};pair=geo['pairs'];assert len(pair)==6572 and len(ix)==3000
    assert (pair[:,1]<2000).all() and (pair[:,1]!=pair[:,0]).all()
    d=np.diag([640.,360.,1.]);project=d@geo['H']@np.linalg.inv(d);lookup={(ns[i],ns[j]):k for k,(i,j) in enumerate(pair)}
    assert len(lookup)==len(pair)
GRID=np.mgrid[4:360:8,4:640:8][::-1].reshape(2,-1).T.copy().astype('f');N=len(GRID);assert N==3600
LK=dict(winSize=(17,17),maxLevel=3,criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,16,.025),flags=cv.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=5e-5)
def track(i):
    q,r=pair[i];a,b=src[r],src[q];p=GRID[:,None,:];start=cv.perspectiveTransform(p,project[i]);guess=start.copy()
    ok=np.all((guess[:,0]>=-8)&(guess[:,0]<[648,368]),axis=-1);guess[~ok]=p[~ok]
    to,v,e=cv.calcOpticalFlowPyrLK(a,b,p,guess,**LK);ok&=v.ravel().astype(bool)&np.all((to[:,0]>=0)&(to[:,0]<[640,360]),axis=-1)
    to[~ok]=p[~ok];back,w,d=cv.calcOpticalFlowPyrLK(b,a,to,p.copy(),**LK);ok&=w.ravel().astype(bool)
    vec=to[:,0]-start[:,0];fb=np.linalg.norm(back[:,0]-GRID,axis=-1);err=(e[:,0]+d[:,0])*.5
    ok&=np.isfinite(vec).all(1)&(np.abs(vec).max(1)<200)&(fb<8)&(err<65)&(err>=0)
    y=np.zeros((N,4),dtype=np.int16);y[:,2:]=-1
    y[ok,:2]=np.rint(vec[ok]*32);y[ok,2]=np.rint(fb[ok]*64);y[ok,3]=np.rint(err[ok]*16)
    return y
def part(start):
    file=BASE/('%05d.npy'%start);info=file.with_suffix('.json');code=sha(Path(__file__).resolve());end=min(len(pair),start+BS)
    if info.is_file():
        row=read(info);assert row['file']==file.name and row['code']==code and row['sha']==sha(file);return row
    data=np.stack([track(i) for i in range(start,end)]);assert data.shape==(end-start,N,4);valid=data[:,:,2]>=0
    atomic(file,lambda f:np.save(f,data,allow_pickle=False));row=dict(file=file.name,sha=sha(file),code=code,n=end-start,valid=int(valid.sum()),stable=int((valid&(data[:,:,2]<64)&(data[:,:,3]<240)).sum()))
    dump(info,row);return row
def main():
    load();BASE.mkdir(exist_ok=True);assert shutil.disk_usage(C).free>3.4*2**30;t=time.monotonic()
    controls=np.stack([track(j) for j in [0,42,1079,3881,6010]])
    ok=controls[:,:,2]>=0;assert ok.sum()>N;print('flow fixture',ok.sum(1),np.quantile(controls[ok][:,2]/64,[.1,.5,.9]),flush=True)
    rows=[]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        for block in pool.map(part,range(0,len(pair),BS)):
            rows.append(block);print('tracks',sum(x['n'] for x in rows),len(pair),round(time.monotonic()-t,2),flush=True)
    assert sum(u['n'] for u in rows)==len(pair)
    for i,k in enumerate([0,42,1079,3881,6010]):assert np.array_equal(np.load(BASE/rows[k//BS]['file'],mmap_mode='r')[k%BS],controls[i])
    record=dict(source={str(k):v for k,v in PINS.items()},code=sha(Path(__file__).resolve()),blocks=rows,points=N,pairs=len(pair),valid=sum(s['valid'] for s in rows),stable=sum(s['stable'] for s in rows),sec=round(time.monotonic()-t,2));dump(D/'motion.json',record);print('motion complete',record['stable'],record['sec'])
def bank():
    info=read(D/'motion.json');assert info['code']==sha(Path(__file__).resolve());out=[]
    for block in info['blocks']:
        p=BASE/block['file'];assert sha(p)==block['sha'];out.append(np.load(p,mmap_mode='r'))
    assert sum(map(len,out))==6572;return out

if __name__=='__main__':main()
