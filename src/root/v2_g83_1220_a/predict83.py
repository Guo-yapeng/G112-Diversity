"""Independent overlap views of an unlabelled query. Decode before mapping to the original image."""
from zoom83 import *
from dataclasses import dataclass
from collections import deque
VIEWS=[(0.,0.,1.,1.),(.5,.5,.51,.55)]+[(x,y,.61,.645) for y in [0.,1.] for x in [0.,1.]]
def guard():
    for line in (D/'predict.sha256').read_text().splitlines():
        s,n=line.split('  ');assert sha(D/n)==s,n
    check();return sha(D/'predict.sha256')
def get_image(task):
    n,test=task;d,h=g21_ir.unpack(a.DATA/('test' if test else 'train'),n);return d,','.join(h)
def crop(d,num):
    h,w=d[0].shape[:2];x,y,fw,fh=VIEWS[num];bw,bh=round(w*fw),round(h*fh);l,t=round(x*(w-bw)),round(y*(h-bh));rect=(l,t,bw,bh);return project(d,rect,False),np.array(rect)/[w,h,w,h]
def globalize(p,roi,flips):
    q=p.copy();q[flips,:,1]=1.-q[flips,:,1];q[:,:,1:3]=roi[:,None,:2]+q[:,:,1:3]*roi[:,None,2:4];q[:,:,3:5]*=roi[:,None,2:4];assert np.all(q[:,:,3:5]>0.) and np.all(np.isfinite(q));return q
def peek(p,hm):
    n=len(p);b=np.arange(n)[:,None];i=(p[:,:,1]*(B//8)).astype(int).clip(0,B//8-1);j=(p[:,:,2]*(H//8)).astype(int).clip(0,H//8-1);c=p[:,:,0].astype(int);v=hm.float().sigmoid();u=F.max_pool2d(v,5,1,2);return u[b,c,j,i].cpu().numpy()
def model(tag):
    tr,ns,init,dig=roster(tag);dest=D/tag;ck=dest/'ema7.pt';rec=read(dest/'fit.json');assert rec['sha']==sha(ck) and rec['plan']['train']==identity(tr) and rec['plan']['holdout']==identity(ns) and rec['plan']['source']==dig and rec['plan']['plan']==check();obj=torch.load(ck,map_location='cpu',weights_only=True);assert obj['plan']==rec['plan'];net,_,_=m.build(O/'deimv2',O/'model.safetensors',hw=(H,B));net.focus=Focus();net.load_state_dict(obj['ema'],strict=True);return net.eval().requires_grad_(False).cuda(),ns,rec
@torch.inference_mode()
def infer(net,records):
    inp=torch.from_numpy(np.stack([x[0] for x in records])).cuda(non_blocking=True);v=np.stack([x[1] for x in records]);v2=np.concatenate((v,v));flip=np.arange(2*len(records))>=len(records);out,z=forward(net,torch.cat((inp,inp.flip(3)),0));p=np.asarray(decode(out));heat=peek(p,z);q=globalize(p,v2,flip);return np.concatenate((q,heat[:,:,None]),2).reshape(2,len(records),100,7).transpose(1,0,2,3),v
def run(tag):
    lock=start();key=guard();net,ns,rec=model(tag);tic=time.monotonic();dest=D/tag;note=dest/'views.json';file=C/(tag+'_views.npz');test=tag=='TestFull'
    if note.exists():
        old=read(note);assert old['plan']==key and old['model']==rec['sha'] and sha(file)==old['sha'];print('pred verified',tag);return
    assert not file.exists() and not set(ns)&set(roster(tag)[0]);digest=hashlib.sha256();parts=[];roi=[];imgs=0;first=True
    with ThreadPoolExecutor(6) as io:
        def fetch(i):return [(n,io.submit(get_image,(n,test))) for n in ns[i:i+4]]
        chunks=deque([fetch(i) for i in range(0,12,4)])
        for j in range(0,len(ns),4):
            until();chunk=chunks.popleft();chunks.append(fetch(j+12));raw=[]
            for n,res in chunk:
                data,h=res.result();digest.update((n+' '+h+'\n').encode());raw.append(data)
            todo=[(idx,k) for idx in range(len(raw)) for k in range(len(VIEWS))];futs=[io.submit(crop,raw[idx],k) for idx,k in todo];val=[];rois=[]
            for k in range(0,len(futs),4):
                rows=[f.result() for f in futs[k:k+4]];a1,b1=infer(net,rows)
                if first:
                    first=False;a2,b2=infer(net,rows);np.testing.assert_array_equal(a1,a2);np.testing.assert_array_equal(b1,b2);assert np.allclose(b1[0],[0,0,1,1]);event('inference_probe',shape=list(a1.shape),peak=round(torch.cuda.max_memory_allocated()/2**30,2))
                val.append(a1);rois.append(b1)
            p=np.concatenate(val).reshape(len(raw),2*len(VIEWS),100,7);v=np.repeat(np.concatenate(rois),2,0).reshape(len(raw),2*len(VIEWS),4);parts.append(p);roi.append(v);imgs+=len(raw)
            if imgs%80==0 or j==0 or imgs==len(ns):event('views',tag=tag,images=imgs,seconds=round(time.monotonic()-tic,1))
    p=np.concatenate(parts);v=np.concatenate(roi);assert p.shape==(len(ns),12,100,7) and np.isfinite(p).all() and np.all(p[:,:,:,1:]>=0) and np.all(p[:,:,:,1:]<=1.) and np.all(np.diff(p[:,:,:,5],axis=2)<=0);lo=p[:,:,:,1:3]-p[:,:,:,3:5]/2;hi=p[:,:,:,1:3]+p[:,:,:,3:5]/2;assert np.all(lo>=v[:,:,None,:2]-1.e-9) and np.all(hi<=(v[:,:,None,:2]+v[:,:,None,2:])+1.e-9)
    if test:assert digest.hexdigest()==I.TEST_SHA
    atomic(file,lambda fd:np.savez_compressed(fd,names=ns,roi=v,det=p));
    with np.load(file) as f:
        assert f['names'].tolist()==ns;np.testing.assert_array_equal(f['det'],p);np.testing.assert_array_equal(f['roi'],v)
    dump(note,dict(sha=sha(file),plan=key,test=test,images=digest.hexdigest(),rows=list(p.shape),model=rec['sha'],seconds=round(time.monotonic()-tic,1),query_labels=False));event('predict_verified',tag=tag,sha=sha(file))
if __name__=='__main__':run(sys.argv[1])
