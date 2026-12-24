from limits66 import np,os,Path,split,rank49,read,sha,ov,corners,compare,RARE,table,assign,gt,dump
from register65 import get
from local68 import ramp
import hashlib
D=Path(os.environ['G79']);C=Path(os.environ['CACHE79'])
def obs(p,v,roi):
    sim=ov(p,v);score=v[:,5];j=(sim**1.65*(.1+score)**.55).argmax(1);u=sim[np.arange(len(p)),j];q=v[j];s=score[j];box=corners(q)
    # Image edges are genuine edges; artificial tile cuts are rejected.
    if roi is not None:
        l=roi[:2];r=l+roi[2:];edge=np.minimum(np.where(l>.0001,(box[:,:2]-l)/q[:,3:5],3.),np.where(r<.9999,(r-box[:,2:])/q[:,3:5],3.)).min(1);s=s*ramp(edge,.012,.20)
    return q,u,s
def paired(p,u,w,ru,rw):
    a,i,s=obs(p,u,ru);b,j,t=obs(p,w,rw);h=ov(a,b).diagonal();m=(s+t).clip(min=1e-5);target=(a[:,1:5]*s[:,None]+b[:,1:5]*t[:,None])/m[:,None];q=ramp(np.minimum(i,j),.33,.60)*ramp(h,.52,.79)*ramp(np.minimum(s,t),.065,.32);loose=((i>.32)&(j>.32)&(s>.08)&(t>.08)).astype(float)
    lim=np.tile(p[:,3:5],2)*[.20,.20,.28,.28];return np.clip(target-p[:,1:5],-lim,lim),q,loose
def vote(p,v,loc,roi):
    z=np.zeros((len(p),3,4));scale=np.sqrt(p[:,3]*p[:,4]*1536.*864.);idx=np.flatnonzero((scale<64.)&(p[:,5]>.008)&~np.isin(p[:,0],RARE))
    if not len(idx):return z
    a=p[idx];s=scale[idx];gate=ramp(64-s,0,34)*ramp(a[:,5],.008,.050);assert np.allclose(roi[:4],roi[4:]);sets=[paired(a,loc[k],loc[k+4],roi[k],roi[k+4]) for k in range(4)];d,q,j=map(np.stack,zip(*sets));g,h,t=paired(a,v[2],v[3],None,None)
    def pool(w):return (d*w[:,:,None]).sum(0)/w.sum(0).clip(min=1.)[:,None]
    z[idx]=np.stack([pool(q),pool(j),g*h[:,None]],1)*gate[:,None,None];return z
def apply(p,full,local,roi):
    offsets=np.stack([vote(*items) for items in zip(p,full,local,roi,strict=True)])
    def put(index,a,coeff=1.):
        delta=offsets[:,:,index]*a*coeff;r=p.copy();m=np.any(delta!=0,2);r[:,:,1:5][m]+=delta[m];box=corners(r[m]);lo=box[:,:2].clip(0,1);hi=box[:,2:].clip(0,1);r[:,:,1:5][m]=np.c_[(lo+hi)/2,hi-lo];return r
    out=dict(base=p,crop=put(0,.29),weak=put(0,.13),strong=put(0,.56),reverse=put(0,-.29),center=put(0,.29,[1,1,0,0]),size=put(0,.29,[0,0,1,1]),fixed=put(1,.29),global2048=put(2,.29))
    for name,v in out.items():
        mask=np.any(p!=v,axis=2);assert np.array_equal(p[:,:,[0,5]],v[:,:,[0,5]]) and np.array_equal(p[np.isin(p[:,:,0],RARE)],v[np.isin(p[:,:,0],RARE)]) and np.all((p[:,:,3]*p[:,:,4]*1536*864)[mask]<64**2) and np.all(v[:,:,3:5]>0)
    return out
def hits(ns,p):
    lab=[];scale=[];best=[]
    for n,v in zip(ns,p,strict=True):
        g=gt(n,'v2');lab.append(assign(v,g,True)[1]);scale.append(np.sqrt(g[:,3]*g[:,4]*1536*864));best.append(ov(v,g).max(0,initial=0))
    return np.vstack(lab),np.concatenate(scale),np.concatenate(best)
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    for line in (D/'frozen.sha256').read_text().splitlines():
        h,path=line.split('  ');assert sha(D/path)==h,path
    ns=split('Hard')['val'];h,(p,)=get(68,'Route',ns,'neighbor');v,local,roi,*_=rank49.sources('val',False);sig=read(Path(os.environ['G66'])/'source.json')
    for name,tensor in [('full',v),('local',local)]:assert sig[name]==hashlib.sha256(np.ascontiguousarray(tensor)).hexdigest()
    assert roi.shape==(len(ns),8,4) and rank49.frozen('val')[0]==ns;out=apply(p,v,local,roi);base,s,prior=hits(ns,p);rows=[]
    for k,v in out.items():
        m,t,best=hits(ns,v);assert np.array_equal(s,t);change=np.any(v!=p,axis=2)
        for name,mask in [('small',s<32),('near',(s>=32)&(s<64)),('all',s>0)]:
            vals=dict(arm=k,size=name,changed=int(change.sum()),gt=int(mask.sum()),ceiling75=int((best[mask]>=.75).sum()));a=m[mask];b=base[mask]
            for u,col in [(50,0),(75,5),(90,8)]:vals.update({f'hit{u}':int(a[:,col].sum()),f'won{u}':int((a[:,col]&~b[:,col]).sum()),f'lost{u}':int((b[:,col]&~a[:,col]).sum())})
            rows.append(vals)
        print(k,vals['changed'],rows[-3]['hit75'],vals['hit75'],flush=True)
    table(D/'sizes.csv',rows);compare(D,C,'Route','Hard',ns,out,'crop',dict(prior=h,images=sig,roi=hashlib.sha256(np.ascontiguousarray(roi)).hexdigest(),sizes=sha(D/'sizes.csv')),['fixed','global2048','reverse','center','size'],False)
if __name__=='__main__':run()
