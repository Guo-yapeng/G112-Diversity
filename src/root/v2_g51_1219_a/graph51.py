"""Image-only reference graph. Cache top candidates broadly, then remask and rerank within each gallery."""
import re,sys,os,json,csv,time,hashlib,cv2,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor as Pool
D=Path(__file__).resolve().parent
R=Path('/root/autodl-tmp/ML_test');W=R/'v2_workspace';G38=D.parent/'v2_g38_1219_a'
cv2.setNumThreads(1)
with np.load(G38/'gallery.npz') as f:names=f['names'].tolist();sc=f['score']
im=np.load(G38/'gray.npy',mmap_mode='r')
assert sc.shape==(3000,2000) and im.shape==(3000,360,640) and len(set(names))==3000
assert all(sc[i,i]==-1 for i in range(2000))
meta={r['image_id']:(r['scene_group'],int(r['val_fold'])) for r in csv.DictReader((W/'processed_data/v2/metadata/images.csv').open(encoding='utf-8-sig'))}
assert set(meta)==set(names[:2000])
train=np.array([meta[n][1]!=0 for n in names[:2000]])
# Same SIFT, RANSAC and correlation as G38; no source labels, boxes, or predictions.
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
    if co>=.58 and ok.sum()>=15:return [int(j),float(co),int(ok.sum())]
def key(n):
    if n.split('.')[0].isdigit():return n[-3:]+str(len(n)),int(n.split('.')[0])
    if n.startswith('shuming_'):return 'shuming',int(n.split('_')[1])
    m=re.search(r'(\d{6}_\d{3})(?:_suppl)?_(\d{8})\.png$',n)
    if m:return m[1],int(m[2])
    return n,0
keys=[key(n) for n in names]
def orders(i):
    first,d=keys[i];limit=120 if '_' in first else 14
    near=sorted((abs(b-d),j) for j,(a,b) in enumerate(keys[:2000]) if a==first and j!=i and abs(b-d)<=limit)
    ranked=np.argsort(-sc[i]);ranked=ranked[sc[i,ranked]>.165]
    return ranked,np.array([j for _,j in near],dtype=int)
def candidates(i,gallery):
    sim,near=orders(i)
    return set(map(int,sim[gallery[sim]][:10]))|set(map(int,near[gallery[near]][:7]))
def row(i):
    sim,near=orders(i)
    ids=set(map(int,sim[:20]))|set(map(int,near[:14]))
    if i<2000 and not train[i]:ids.update(candidates(i,train))
    assert i not in ids
    return dict(i=i,checked=sorted(ids),refs=[t for j in sorted(ids) if (t:=transform(i,j)) is not None])
def dump(file,d):
    with (D/file).open('x') as f:json.dump(d,f,allow_nan=False,separators=(',',':'))
def graph():
    global points
    t=time.monotonic()
    with Pool(9) as pool:
        points=list(pool.map(sift,range(3000)))
        print('sift',round(time.monotonic()-t,1),flush=True)
        ans=[]
        for i,r in enumerate(pool.map(row,range(3000))):
            ans.append(r)
            if (i+1)%500==0:print('rows',i+1,round(time.monotonic()-t,1),flush=True)
    dump('geometry.json',dict(names=names,rows=ans))
    for v in (np.where(~train)[0],range(2000,3000)):
        s=[]
        for i in v:
            sim,near=orders(i);allowed=set(near[:7])|set(sim[:10])
            if i<2000:allowed=(allowed|set(sim[train[sim]][:10]))&set(np.where(train)[0])
            s.append(sum(j in allowed for j,*_ in ans[i]['refs']))
        print('historical gallery',len(v),sum(map(bool,s)),sum(s),flush=True)
def sensors():
    sys.path.insert(0,str(W));import g21_ir
    def get(i):
        n=names[i];p=R/'datasets'/('train' if i<2000 else 'test')
        data,_=g21_ir.unpack(p,n)
        if i<2000:
            for tag,mask in zip(('infrared','depth'),data[3:5]):
                assert np.array_equal(mask,cv2.imread(str(W/'processed_data/v2/masks'/tag/Path(n).with_suffix('.png')),0))
        return [int(n.endswith('.jpg')),float(im[i].mean()),float(im[i].std()),*[np.mean(v==255) for v in data[3:5]]]
    with Pool(6) as pool:v=np.array(list(pool.map(get,range(3000))))
    assert v.shape==(3000,5) and np.isfinite(v).all()
    print('features',v[:2000].mean(0),v[2000:].mean(0))
    with (D/'features.npz').open('xb') as f:np.savez_compressed(f,names=names,x=v)
if __name__=='__main__':{'graph':graph,'sensors':sensors}[sys.argv[1]]()
