"""Conservative log-odds residuals; input and output rows [class,cx,cy,w,h,score]."""
import os,sys,csv
from pathlib import Path
import numpy as np
from scipy.special import logit,expit
from score50 import baseline
from core49 import sort
from measure54 import read_pair,split
from paired57 import compare
from flow55 import sha,read,dump
from fuse55 import vote
from track55 import tracks
import audit51 as b
D=Path(os.environ['G61']);C=Path(os.environ['CACHE61']);RARE=(7,11)
def check():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    for u in (D/'frozen.sha256').read_text().splitlines():
        h,p=u.split('  ');assert sha(D/p)==h,p
def load(num,kind,ns,p,*keys):
    path=Path(os.environ['CACHE'+str(num)])/(kind+('_arms' if num==55 else '')+'.npz');root=Path(os.environ['G'+str(num)])
    rec=read(root/kind/'receipt.json');assert rec['arms']==sha(path) and rec['plan']==sha(root/'frozen.sha256')
    with np.load(path) as z:
        assert ns==z['names'].tolist();np.testing.assert_array_equal(p,z['base']);return rec['arms'],[z[k] for k in keys]
def order(a):return np.lexsort(tuple(a[...,k] for k in range(4,-1,-1)),axis=1)
def restore(p,q):
    # Identical rectangles within a class are indistinguishable. Preserve descending scores within an exact duplicate group.
    i=order(p);j=order(q);a=np.arange(len(p))[:,None];out=p.copy()
    assert np.array_equal(p[a,i,:5],q[a,j,:5]);out[a,i,5]=q[a,j,5];assert np.array_equal(sort(out),q);return out
def diff(p,q):
    assert np.array_equal(p[:,:,:5],q[:,:,:5]);u=p[:,:,5];v=q[:,:,5];m=u!=v;z=np.zeros(u.shape);z[m]=logit(v[m].clip(1e-7,1-1e-7).astype('d'))-logit(u[m].clip(1e-7,1-1e-7).astype('d'));return z
def change(p,d):
    a=p.copy();m=d!=0;s=a[:,:,5];s[m]=expit(logit(s[m].clip(1e-7,1-1e-7).astype('d'))+d[m]);return sort(a)
def forward(ns,p,lib):
    rank=p.copy();loc=p.copy();both=p.copy()
    for i,(n,q) in enumerate(zip(ns,p,strict=True)):
        if len(lib[n]):rank[i],loc[i],both[i],_=vote(q,lib[n],'local',None,True)
    return rank,loc,sort(both)
def bi(f,r):
    pos=np.maximum(r,0);dn=np.minimum(r,0);return (np.maximum(pos,f)+.20*np.minimum(pos,f)+dn).clip(-1.3,1.3)
def union(x,y):
    # Downweight the weaker of correlated contributors, cancel when they disagree.
    return (x+y-.55*np.sign(x)*np.minimum(np.abs(x),np.abs(y))*(x*y>0)).clip(-1.55,1.55)
def mix(p,fd,rd,md,weight):
    x=weight*bi(fd,rd);return change(p,union(x,md))
def stage(kind,phase):
    check();route=kind=='Route';tag='Hard' if route else kind;s=split(tag);ns=s['val'];tr,p,ema,_=read_pair(tag,20);active=b.active(tag,ns);w=.4 if route else 1.
    if route:p=baseline('val',ns)[1]
    assert not set(ns)&set(s['train']);meta=dict(ema=ema,route=route,weight=w)
    meta['fwd'],(fixed,)=load(55,kind,ns,p,'fixed');meta['rev'],(rev,bad)=load(59,kind,ns,p,'consistent','wrong')
    lib=tracks(tag,s,tr,ema);rank,loc,both=forward(ns,p,lib);np.testing.assert_array_equal(fixed,both);fd=diff(p,rank);rd=diff(p,restore(p,rev));wrong=diff(p,restore(p,bad));x=w*bi(fd,rd)
    assert fd.min()>=0 and np.all(x[~active]==0) and np.all(x[np.isin(p[:,:,0],RARE)]==0)
    meta['counts']=dict(forward=int((fd>0).sum()),rev_pos=int((rd>0).sum()),rev_neg=int((rd<0).sum()),both=int(((rd>0)&(fd>0)).sum()),conflict=int(((rd<0)&(fd>0)).sum()))
    arms=dict(base=p,fixed_rank=sort(rank),bi=change(p,x));print(kind,phase,meta['counts'],flush=True)
    if phase=='A':
        ill=tracks(tag,s,tr,ema,True);alt=diff(p,forward(ns,p,ill)[0]);arms.update(fixed_loc=loc,fixed=fixed,reverse=rev,bi_loc=change(loc,x),complement=change(p,w*(fd+np.minimum(rd,0))),naive=change(p,w*(fd+rd)),wrong=change(p,w*bi(alt,wrong)))
        if route:arms['fixed_rank']=change(p,w*fd)
        for q in arms.values():
            assert np.array_equal(q[~active],p[~active]);assert np.array_equal(q[np.isin(q[:,:,0],RARE)],p[np.isin(p[:,:,0],RARE)])
        key='bi';more=['fixed_rank','fixed','reverse','wrong','naive']
    else:
        assert phase=='B';meta['memory'],(roi,noise)=load(58,'Route_TF32' if route else kind,ns,p,'roi_guard','wrong');md=diff(p,restore(p,roi));nd=diff(p,restore(p,noise))
        meta['coco'],(coco,)=load(57,kind,ns,p,'contrast');cd=diff(p,restore(p,coco));joint=mix(p,fd,rd,md,w);common=~np.isin(p[:,:,0],RARE)
        arms.update(roi=roi,joint=joint,common=change(p,union(x,md)*common),fixed_roi=change(p,union(w*fd,md)),wrong=mix(p,fd,rd,nd,w),coco=coco,bi_coco=change(p,union(x,cd)),triple=change(p,union(x,union(md,cd))),add=change(p,x+md))
        assert np.array_equal(joint[~active],roi[~active]);key='joint';more=['roi','bi','fixed_roi','wrong','triple']
    compare(D,C,kind+'_'+phase,tag,ns,arms,key,meta,more,score_only=phase=='B')
if __name__=='__main__':stage(*sys.argv[1:])
