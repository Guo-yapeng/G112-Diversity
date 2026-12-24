"""Search matching targets in the original unlabeled query pixels. No GT geometry in any template."""
from chips80 import DATA,Path,sha,read,dump,atomic,table,sig,sys,os,np,cv,hashlib,time,ThreadPoolExecutor
import local68 as l, flow55 as f, track55 as t
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
D=Path(os.environ['G81']);C=Path(os.environ['CACHE81']);WH=t.WH;S=t.S
def check(key='scan.sha256'):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for row in (D/key).read_text().splitlines():
        h,name=row.split('  ');assert sha(D/name)==h,name
    return sha(D/key)
def pixels(job):
    n,role=job;path=DATA/role/'visible'/n;assert path.resolve()==path and path.is_file() and Path(n).name==n;blob=path.read_bytes();a=cv.imdecode(np.frombuffer(blob,'u1'),cv.IMREAD_GRAYSCALE);assert a.shape==((360,640) if n.endswith('.jpg') else (1080,1920));return n,a,hashlib.sha256(blob).hexdigest()
def grid(k):return np.mgrid[:k,:k][::-1].transpose(1,2,0).copy().astype('f')+.5-k*.5
STEPS={k:grid(k) for k in (32,60)};rad={k:np.linalg.norm(grid(61-k),axis=2)/24 for k in (28,32,36)}
def chip(n,center,step,k):
    img=raw[n];r=img.shape[1]/640;g=((STEPS[k]*step+center)*r-.5).astype('f');return cv.remap(img,g,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
def interp(u):
    a,b,c=map(float,u);return np.clip(.5*(a-c)/min(-.0001,a+c-2*b),-.5,.5)
def search(a,b):
    best=-10
    for k in (32,28,36):
        tmp=a if k==32 else cv.resize(a,(k,k),interpolation=cv.INTER_LINEAR);v=cv.matchTemplate(b,tmp,cv.TM_CCOEFF_NORMED);w=v-.095*rad[k]**2-.018*(k!=32);_,score,_,(x,y)=cv.minMaxLoc(w)
        if score>best:
            dx=interp(w[y,x-1:x+2]) if 0<x<w.shape[1]-1 else 0.;dy=interp(w[y-1:y+2,x]) if 0<y<w.shape[0]-1 else 0.;r=np.array([x+dx,y+dy])+(k-60)*.5;best=score;answer=(r,k/32,float(v[y,x]),float(score-w.mean())/max(.02,float(w.std())))
    return answer
def metrics(a,b):
    x=a.astype('f');y=b.astype('f');c=np.s_[7:25,7:25];cor=lambda p,q:float(cv.matchTemplate(p,q,cv.TM_CCOEFF_NORMED)[0,0]) if p.std()>.2 and q.std()>.2 else 0.
    def edges(u):return np.stack([cv.Sobel(u,cv.CV_32F,i,1-i,ksize=3) for i in [1,0]],-1)
    return cor(x[c],y[c]),cor(edges(x),edges(y)),float(np.mean(abs(x-y)))/40,float(np.sqrt(x[c].std()*y[c].std()))
def one(task):
    i,n,r,slot=task;k=f.lookup[n,r];ri=f.pair[k,1];assert f.ns[ri]==r and f.ns[f.pair[k,0]]==n and n!=r;v=teachers[r];v=v[(v[:,5]>=.17)&(v[:,3]*640>=3)&(v[:,4]*360>=3)][:48];out=[]
    if not len(v):return out
    keep=np.tril(l.ov(v,v),-1).max(1)<.55;v=v[keep];b=v[:,1:5]*S;pts=t.warp(b[:,None,:2]+t.EDGES*b[:,None,2:],f.project[k]);cx=np.c_[(pts[:,1,0]+pts[:,0,0])*.5,(pts[:,2,1]+pts[:,3,1])*.5];wh=np.c_[pts[:,1,0]-pts[:,0,0],pts[:,3,1]-pts[:,2,1]];track=motion[k//f.BS][k%f.BS]
    for box,teach,center,sz in zip(b,v,cx,wh,strict=True):
        if not ((center>0)&(center<WH)&(sz>2)&(sz<WH*1.05)&(sz>box[2:]*.4)&(sz<box[2:]*2.5)).all():continue
        d,aux=t.local(box,k,track);origin=center+d;step=sz/24;template=chip(r,box[:2],box[2:]/24,32);dest=chip(n,origin,step,60);offset,ratio,cc,prom=search(template,dest)
        if cc<.24:continue
        best=origin+offset*step;extent=sz*ratio;target=chip(n,best,extent/24,32);ct,edge,mad,tex=metrics(template,target);lx=np.maximum(best-extent/2,0);ux=np.minimum(best+extent/2,WH);area=(ux-lx)/extent
        if (area<.70).any() or (ux-lx<2).any():continue
        # This query box is the center and scale maximizing the template response, not a transformed annotation.
        local=np.r_[(ux+lx)*.5/WH,(ux-lx)/WH];a0=(origin-sz*.5).clip(0,WH);b0=(origin+sz*.5).clip(0,WH)
        if (b0-a0<1).any():continue
        flow=np.r_[(a0+b0)*.5/WH,(b0-a0)/WH];z=[i,slot,teach[0],*local,teach[5],teach[6],teach[7],cc,ct,edge,mad,tex,prom,np.linalg.norm(offset)/24,ratio,float(f.geo['corr'][k]),aux[3],*flow];out.append(z)
    return out
def initial(tag):
    global teachers,motion
    s,lib,_,ema=l.get_bank(tag);tr=s['train'];ns=s['val'];assert not set(tr)&set(ns) and len(ns)==(1000 if tag=='TestFull' else 667);y=l.labels(tr,lib);teachers=dict(zip(tr,np.concatenate([lib,y],axis=2),strict=True));f.load();motion=f.bank();t.fixture();jobs=[(i,n,a[0],j) for i,n in enumerate(ns) for j,a in enumerate(s['refs'][n][:3])];assert all(r in teachers and n not in teachers and n!=r and (n,r) in f.lookup for i,n,r,j in jobs);assert len(set((n,r) for _,n,r,_ in jobs))==len(jobs);return ns,jobs,dict(tag=tag,plan=check(),proposals=sig(lib),ema=ema,teacher_bits=sig(y),pairs=hashlib.sha256(repr(jobs).encode()).hexdigest(),links=len(jobs),train=len(tr),query=len(ns),query_labels=False)
def run(tag,smoke=False):
    global raw
    start=time.monotonic();ns,jobs,meta=initial(tag);path=C/(tag+'_tracks.npz');rec=D/(tag+'_tracks.json')
    if not smoke and rec.exists():
        d=read(rec);assert d['meta']==meta and d['sha']==sha(path);print('verified',tag,flush=True);return
    if smoke:jobs=jobs[:18]
    items=sorted({(n,'test' if tag=='TestFull' else 'train') for i,n,r,j in jobs}|{(r,'train') for i,n,r,j in jobs});raw={};h=hashlib.sha256()
    with ThreadPoolExecutor(6) as pool:
        for n,a,b0 in pool.map(pixels,items):raw[n]=a;h.update((n+' '+b0+'\n').encode())
    print(tag,'pixel cache',len(items),'elapsed',round(time.monotonic()-start,1),'links',len(jobs),flush=True);rows=[]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        for i,part in enumerate(pool.map(one,jobs,chunksize=4),1):
            rows.extend(part)
            if i%400==0:print('search',i,len(rows),round(time.monotonic()-start,1),flush=True)
    a=np.array(rows,dtype='d');assert np.isfinite(a).all() and a.shape==(len(rows),24) and (a[:,5:7]>0).all();print('track',a.shape,'fg',int((a[:,8]>0).sum()),'ncc',np.quantile(a[:,10],[.1,.5,.9]),'time',round(time.monotonic()-start,1),flush=True)
    if smoke:return
    assert not path.exists();atomic(path,lambda fd:np.savez_compressed(fd,names=ns,tracks=a))
    with np.load(path) as q:np.testing.assert_array_equal(q['tracks'],a);assert q['names'].tolist()==ns
    dump(rec,dict(meta=meta,images=h.hexdigest(),rows=len(rows),sha=sha(path),seconds=round(time.monotonic()-start,1)))
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2)
