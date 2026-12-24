"""Registration cache from RGB evidence only. Replay accepted G51 transforms exactly."""
from pathlib import Path
import sys,hashlib,time,json
D=Path(__file__).resolve().parent;G51=D.parent/'v2_g51_1219_a'
sys.path.insert(0,str(G51))
from graph51 import names,sift,cv2,np,sc,im,Pool
def transform(i,j):
    if points[i] is None or points[j] is None:return
    u,a=points[i]
    v,b=points[j]
    if min(len(a),len(b))<18:return
    m=cv2.BFMatcher(cv2.NORM_L2).knnMatch(b,a,k=2)
    good=[(p.queryIdx,p.trainIdx) for p,q in m if p.distance<.77*q.distance]
    if len(good)<14:return
    k,l=np.array(good).T
    z,w=v[k],u[l]
    h,ok=cv2.findHomography(z,w,cv2.RANSAC,2.2,maxIters=450,confidence=.998)
    if h is None:return
    ok=ok.ravel().astype(bool)
    if ok.sum()<14 or ok.mean()<.27:return
    z=z[ok]
    d=np.ptp(z,axis=0)
    if d[0]<45 or d[1]<38:return
    center=np.array([[320,180],[420,180],[320,280]],dtype='f')
    tr=cv2.perspectiveTransform(center[None],h)[0]
    jac=(tr[1:]-tr[:1])/100
    det=np.linalg.det(jac)
    if not .38<det<2.65 or min(jac[0,0],jac[1,1])<.58 or np.linalg.cond(jac)>1.65:return
    a=im[i]
    b=cv2.warpPerspective(im[j],h,(640,360),flags=cv2.INTER_LINEAR)
    score=float(sc[i,j])
    A=cv2.resize(a,(160,90),interpolation=cv2.INTER_AREA).astype('f')
    B=cv2.resize(b,(160,90),interpolation=cv2.INTER_AREA).astype('f')
    valid=cv2.erode((B>1).astype('uint8'),np.ones((5,5),'uint8'))>0
    if valid.sum()<3000:return
    def corr(t,r):
        t=t-t.mean()
        r=r-r.mean()
        return float((t*r).sum()/max(1.,np.linalg.norm(t)*np.linalg.norm(r)))
    co=corr(A[valid],B[valid])
    assert co>=.58 and ok.sum()>=15
    # Normalize the coordinate system to box coordinates; retain spatial support of the fit.
    xy=w[ok];err=xy-cv2.perspectiveTransform(z[None],h)[0]
    scale=np.diag([640.,360.,1.]);H=np.linalg.inv(scale)@h@scale
    by_quality=np.argsort(np.linalg.norm(err,axis=1),kind='stable');take=by_quality[np.linspace(0,len(xy)-1,min(64,len(xy))).astype(int)]
    a=np.full((64,4),-10.,np.float32);a[:len(take)]=np.c_[xy[take],err[take]]/[640,360,640,360]
    return H,co,int(ok.sum()),float(np.linalg.norm(err,axis=1).mean()),a
def run():
    global points
    now=time.time();ix={n:i for i,n in enumerate(names)};pairs={}
    for tag in ('Hard','Random','Distribution','TestFull'):
        t=json.loads((G51/(tag+'.json')).read_bytes());lib=set(t['train']);assert not lib&set(t['val'])
        for n,rr in t['refs'].items():
            for r,c,k in rr[:3]:
                assert r in lib and r!=n and c>=.58 and k>=15
                assert pairs.setdefault((ix[n],ix[r]),(c,k))==(c,k)
    ab=sorted(pairs);print('pairs',len(pairs),flush=True)
    with Pool(10) as p:
        points=list(p.map(sift,range(len(names))));print('sift',time.time()-now,flush=True)
        results=list(p.map(lambda ij:transform(*ij),ab))
    assert all(u is not None for u in results)
    H,c,k,err,pts=map(np.asarray,zip(*results));gold=np.array([pairs[t] for t in ab]);np.testing.assert_allclose(c,gold[:,0],rtol=0,atol=1e-6);assert np.array_equal(k,gold[:,1]);assert np.isfinite(H).all()
    with (D/'warps.npz').open('xb') as f:np.savez_compressed(f,names=names,pairs=ab,H=H.astype('f'),corr=c,inliers=k,error=err,pts=pts)
    print('verified',len(ab),'error_pixels',np.quantile(err,[.1,.5,.9]),'sec',round(time.time()-now,2),flush=True)
if __name__=='__main__':run()
