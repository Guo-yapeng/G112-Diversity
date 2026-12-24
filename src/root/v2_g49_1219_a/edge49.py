"""Extract lateral boundary evidence using original remote triplets, no labels."""
from rank49 import *
import g21_ir as ir
from train_prep import modalities as mods
from concurrent.futures import ThreadPoolExecutor
import cv2
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
DIR=np.array([-1,-1,1,1])
GRID=np.arange(-12,13)/100.

def primary(a):
    ids=np.flatnonzero((a[:,5]>=.035)&~np.isin(a[:,0],(7,11)))
    sim=iou(a[ids],a[ids])*(a[ids,None,0]==a[None,ids,0])
    keep=[]
    for j in range(len(ids)):
        if not keep or sim[j,keep].max()<.60:keep.append(j)
    return ids[keep]

def source_edges(a,v):
    n=len(a);q=v.reshape(-1,6)
    same=q[None,:,0]==a[:,None,0]
    m=(iou(a,q)*same).reshape(n,len(v),-1)
    ix=(m*np.sqrt(v[None,:,:,5])).argmax(2)
    s=np.take_along_axis(m,ix[:,:,None],axis=2)[:,:,0]
    box=v[np.arange(len(v))[None,:],ix]
    delta=(corners(box)-corners(a)[:,None,:])/np.tile(a[:,None,3:5],2)*DIR
    return delta.transpose(0,2,1),s,box[:,:,5]

def profiles(a,data):
    rgb,thermal,depth,im,dm,low,high,jpg=data;h,w=im.shape
    n=len(a);size=np.tile(a[:,3:5],2);center=corners(a)
    # For each of four outward orientations, sample 32 parallel lines per band.
    span=np.linspace(-.46,.46,32)
    normal=center[:,:,None,None]+size[:,:,None,None]*GRID[None,None,:,None]*DIR[None,:,None,None]
    along=np.tile(a[:,[2,1]],2)[:,:,None,None]+size[:,[1,0,3,2],None,None]*span
    x=np.where([[[[True]],[[False]],[[True]],[[False]]]],normal,along)*w
    y=np.where([[[[True]],[[False]],[[True]],[[False]]]],along,normal)*h
    step=(size*[w,h,w,h])*.012
    dx=(step.clip(1.,6.)*[1,0,1,0])[:,:,None,None]
    dy=(step.clip(1.,6.)*[0,1,0,1])[:,:,None,None]
    def sample(t):
        i=(x+t*dx).astype(np.int32).clip(0,w-1)
        j=(y+t*dy).astype(np.int32).clip(0,h-1)
        return rgb[j,i].astype('f')/255.,mods.ir_values(thermal[j,i],low,high),mods.depth_values(depth[j,i],jpg),im[j,i]==255,dm[j,i]==255
    a0,b0,c0,i0,d0=sample(-1);a1,b1,c1,i1,d1=sample(1)
    raw=[np.abs(a1-a0).mean(-1),np.abs(b1-b0)*i0*i1,np.abs(c1-c0)*d0*d1]
    parts=[]
    for r in raw:
        signal=np.stack([r.mean(-1),np.sqrt(np.square(r).mean(-1)),r[:,:,:,8:24].mean(-1)],axis=2)
        q=signal/(signal.mean(-1,keepdims=True)+.015)
        parts.append(q.clip(0,5))
    return np.concatenate(parts,axis=2).astype('f')

def extract(split):
    names,p,_=frozen(split);full,local,_,_,_=sources(split,False)
    root=R/'datasets'/('test' if split=='test' else 'train')
    def frame(i):
        idx=primary(p[i]);name=names[i]
        data,dig=ir.unpack(root,name)
        if not len(idx):return dig,None
        a=p[i,idx]
        whole=source_edges(a,full[i]);small=source_edges(a,local[i])
        delta,ov,conf=[np.concatenate([x,y],axis=-1) for x,y in zip(whole,small)]
        return dig,(np.column_stack([np.full(len(idx),i),idx]),delta,ov,conf,profiles(a,data))
    start=time.time();parts=[];h=hashlib.sha256()
    with ThreadPoolExecutor(6) as pool:
        for idx,(dig,part) in enumerate(pool.map(frame,range(len(names)))):
            if part is not None:parts.append(part)
            h.update((names[idx]+' '+','.join(dig)+'\n').encode())
            if idx%200==0:print(split,idx,round(time.time()-start,1),flush=True)
    if split=='test':
        assert h.hexdigest()=='24e4ef9e743aa9b3d488a43e3f95ec1ab35eed0c2e0181b8cf387f9361ef544a'
    ij,delta,ov,conf,edge=map(np.concatenate,zip(*parts))
    print(split,len(ij),edge.shape,round(time.time()-start,1),h.hexdigest())
    assert np.isfinite(edge).all() and edge.shape==(len(ij),4,9,25)
    np.savez_compressed(D/f'edges_{split}.npz',ij=ij,delta=delta,ov=ov,conf=conf,edge=edge,triplets=h.hexdigest())

if __name__=='__main__':
    for split in sys.argv[1:]:extract(split)
