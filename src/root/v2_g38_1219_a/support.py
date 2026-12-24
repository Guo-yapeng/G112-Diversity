"""Retrieve v2 training exemplars, verify camera geometry, and compute image-supported spatial priors."""
from gallery import *
from collections import Counter
import csv
root=Path('/root/autodl-tmp/ML_test/v2_workspace/processed_data/v2')
f=np.load(D/'gallery.npz')
names=f['names'].tolist()
sc=f['score']
im=np.load(D/'gray.npy',mmap_mode='r')
fold={t['image_id']:int(t['val_fold']) for t in csv.DictReader((root/'metadata/images.csv').open(encoding='utf-8-sig'))}
assert len(set(names))==3000 and set(fold)==set(names[:2000])
labels=[np.fromstring((root/'labels'/Path(n).with_suffix('.txt')).read_text(encoding='utf-8-sig'),sep=' ').reshape(-1,5) for n in names[:2000]]
def sift(i):
    engine=cv2.SIFT_create(nfeatures=650,contrastThreshold=.028)
    key,desc=engine.detectAndCompute(im[i],None)
    if desc is None:return None
    return np.float32([k.pt for k in key]),np.sqrt(desc/(desc.sum(1,keepdims=True)+1e-6))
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
    if co<.27 and ok.sum()<40:return
    # Reject poor transfer and parallax locally, with a bounded template search.
    out=[]
    for c,x,y,bw,bh in labels[j]:
        corners=np.float32([[x-bw/2,y-bh/2],[x+bw/2,y-bh/2],[x+bw/2,y+bh/2],[x-bw/2,y+bh/2]])*[640,360]
        proj=cv2.perspectiveTransform(corners[None],h)[0]
        lo,hi=proj.min(0),proj.max(0)
        mid=(lo+hi)/2
        size=hi-lo
        if (size<2).any() or (size>[590,340]).any() or min(mid)<0 or (mid>[639,359]).any():continue
        dist=np.sqrt((((z-corners.mean(0))/np.maximum([bw*640,bh*360],18))**2).sum(1))
        near=int((dist<1.1).sum())
        reach=float(dist.min())
        # Estimate projection with center of each side as well, limiting affine inflation.
        axis=cv2.perspectiveTransform(((corners+np.roll(corners,1,axis=0))/2)[None],h)[0]
        size=.7*np.ptp(axis,axis=0)+.3*size
        pad=np.maximum(size*.06,1.8)
        x0,y0=np.maximum(0,np.round(mid-size/2-pad)).astype(int)
        x1,y1=np.minimum([640,360],np.round(mid+size/2+pad)).astype(int)
        if min(x1-x0,y1-y0)<6:continue
        r=int(min(18,max(3,min(size)*.18)))
        x2,y2=max(0,x0-r),max(0,y0-r)
        roi=b[y0:y1,x0:x1]
        if roi.std()<4 or np.mean(roi==0)>.20:continue
        sim=cv2.matchTemplate(a[y2:y1+r,x2:x1+r],roi,cv2.TM_CCOEFF_NORMED)
        _,mx,_,best=cv2.minMaxLoc(sim)
        if mx<.38:continue
        dx,dy=best[0]+x2-x0,best[1]+y2-y0
        conf=float(sim[y0-y2,x0-x2])
        mid=mid+np.array([dx,dy])*(.85 if mx-conf>.025 else .35)
        coords=np.r_[mid,size]/[640,360,640,360]
        out.append([int(c),*coords.tolist(),float(mx),conf,near,reach])
    return dict(ref=names[j],inliers=int(ok.sum()),ratio=float(ok.mean()),corr=co,global_sim=score,boxes=out)
def prior(i):
    eligible=(0<=np.arange(2000))&(np.arange(2000)!=i)
    order=np.argsort(-sc[i])
    top=[int(j) for j in order if eligible[j] and sc[i,j]>.185][:6]
    support=[t for j in top if (t:=transform(i,j)) is not None]
    assert all(s['ref'] in fold and s['ref']!=names[i] for s in support)
    return dict(name=names[i],support=support)
if __name__=='__main__':
    t=time.time()
    with Pool(12) as pool:
        points=list(pool.map(sift,range(len(names))))
        print('sift',time.time()-t,flush=True)
        for typ,idx in [('test',range(2000,3000)),('val',[i for i,n in enumerate(names[:2000]) if fold[n]==0])]:
            ans=list(pool.map(prior,idx))
            print(typ,'queries',len(ans),'supported',sum(bool(r['support']) for r in ans),'strong',sum(any(s['corr']>.80 for s in r['support']) for r in ans),'boxes',Counter(b[0] for r in ans for s in r['support'] for b in s['boxes'] if b[5]>.75),time.time()-t,flush=True)
            (D/(typ+'_support.json')).write_text(json.dumps(ans,separators=(',',':'),allow_nan=False))

