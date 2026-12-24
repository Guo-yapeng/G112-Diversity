from pathlib import Path
import numpy as np,cv2,time,os,json
from concurrent.futures import ThreadPoolExecutor as Pool
cv2.setNumThreads(1)
D=Path(__file__).resolve().parent
base=Path('/root/autodl-tmp/ML_test/datasets')
def image(p):
    a=cv2.imread(str(p),0)
    assert a is not None
    return cv2.resize(a,(640,360),interpolation=cv2.INTER_AREA)
def prep(p):
    a=image(p)
    x=cv2.resize(a,(80,45),interpolation=cv2.INTER_AREA).astype('f')
    g=cv2.GaussianBlur(x,(9,9),2)
    def norm(x):
        x=x-x.mean()
        return x/max(.01,np.linalg.norm(x))
    v=np.stack([norm(x),norm(x-g),norm(np.abs(x-g))]).reshape(3,-1)
    return a,v
def compute():
    t=time.time()
    paths=[p for tag in ['train','test'] for p in sorted((base/tag/'visible').glob('*')) if p.suffix.lower() in {'.png','.jpg'}]
    assert len(paths)==3000
    with Pool(10) as pool:
        frames,features=zip(*pool.map(prep,paths))
    print('loaded',len(paths),time.time()-t,flush=True)
    frames=np.asarray(frames)
    features=np.asarray(features)
    names=np.array([p.name for p in paths])
    S=np.asarray([f@f[:2000].T for f in features.transpose(1,0,2)])
    score=(S[0]+S[1]*2+S[2])/4
    np.fill_diagonal(score,-1)
    top=np.argsort(-score,axis=1)[:,:8]
    for sub in [slice(2000),slice(2000,None)]:
        u=score.max(1)[sub]
        print('corr',np.percentile(u,[5,20,40,50,60,80,90]),[(v,int((u>v).sum()))for v in (.4,.5,.6,.75,.85,.95)],flush=True)
    np.savez(D/'gallery.npz',names=names,top=top,score=score)
    np.save(D/'gray.npy',frames)
    print('saved',time.time()-t,flush=True)
if __name__=='__main__':
    compute()
