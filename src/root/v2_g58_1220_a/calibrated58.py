"""Residual calibration; fit only to selected detector outputs from the training roster."""
from memory58 import *
def xmatrix(a,s):
    c=a[:,4].astype(int);p=a[:,7];cls=np.eye(12)[c];core=np.c_[p,p**2,p**.5,logit(p.clip(.001,.999)),np.sqrt(a[:,3]),a[:,9],p-a[:,9],cls,cls*p[:,None]]
    r=s[:,:,1,:];q=s[:,:,0,:];v=np.c_[r.reshape(len(s),-1),s[:,1,1,0]-s[:,0,1,0],q[:,1,0],q[:,0,0]];x=np.c_[v,v*p[:,None],np.maximum(v-.7,0),np.abs(r[:,1,0]-r[:,0,0])];return core,x
def train_model(ns,t,z,n):
    assert len(ns)==n==1333
    p=st.base(torch.from_numpy(z['l'][:n]),torch.from_numpy(z['b'][:n]));info=prepare(z,t,n,p,False,start=0);a,s=retrieve(info);ix,j=a[:,:2].T.astype(int);x,u=xmatrix(a,s)
    gt_match=np.stack([assign(pred,gt(name,'v2'))[0]>=0 for name,pred in zip(ns,p,strict=True)]);h=gt_match[ix,j];y=np.c_[h[:,0],h[:,:5].mean(1),h[:,5:].mean(1),h[:,5]]
    print('fit',x.shape,u.shape,h[:,0].sum(),flush=True)
    return dict(core=fit(x,y),res=fit(np.c_[x,u],y))
def calibrated(a,s,model):
    x,u=xmatrix(a,s)
    def logits(k,r):return logit(apply(model[k],r)[:,1:3].mean(1).clip(.001,.999))
    return np.clip(logits('res',np.c_[x,u])-logits('core',x),-.85,.85)
def additions(p,a,s,model):
    cls=a[:,4].astype(int);i,j=a[:,:2].T.astype(int);prob=a[:,5];taper=np.clip((.88-prob)/.38,0,1);valid=np.clip((a[:,6]-.40)/.40,0,1)*np.clip(a[:,7]/.12,0,1)*taper
    raw=s[:,1,1,0]-s[:,0,1,0];pos=s[:,1,1,0];neg=s[:,0,1,0];cal=calibrated(a,s,model)*valid;d=deltas(a,s)['roi'];guard=(a[:,8]>0)&(a[:,6]>.68)
    strong=np.clip((np.maximum(pos,neg)-.55)/.22,0,1);appearance=d*strong;uniqueness=(1.-np.minimum(1.,(s[:,1,1,2]+s[:,0,1,2])*2.))
    # Avoid double-counting uncertain duplicate boxes. Keep only the top overlapping candidate of a class.
    duplicate=np.zeros(len(a),bool)
    for k in range(len(p)):
        r=np.flatnonzero(i==k);idx=j[r];u=ov(p[k,idx],p[k]);duplicate[r]=((u>.52)&(np.arange(100)<idx[:,None])).any(1)
    adjusted=(.6*cal+.38*appearance)*guard*(~duplicate)
    ds={'roi':d,'positives':np.clip((pos-.6)*2.0,0,1)*valid,'ambiguous':-np.clip((neg-.6)*2.0,0,1)*valid,'strong':appearance,'cal':cal,'adapt':adjusted,'primary_only':d*guard*(~duplicate),'top3':d*uniqueness,'roi_common':d*(~np.isin(cls,RARE))}
    return dict(base=p,**{k:shift(p,a,u) for k,u in ds.items()})
