# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from scipy.special import logit
import numpy as np
from .local68 import ramp as ramp
from .chips80 import size as size
def inputs(p,idx,x,route):
    a=p[idx[:,0],idx[:,1]];s=a[:,5];c=a[:,0].astype(int);z=logit(s.clip(.0001,.9999));cl=np.eye(12)[c];sz=np.log2(size(a).clip(5,160)/48);ratio=np.log(a[:,3]/a[:,4]*16/9).clip(-2,2);r=np.sqrt(s);lf=x[:,53];dup=x[:,52];whole=x[:,0];local=x[:,1];u=x[:,:32];pr=x[:,12:16];jh=x[:,36:40];rel=x[:,48:51];best=np.maximum(whole,local);contrast=local-whole;heat=x[:,9];gain=1.-ramp(s,.48,.91);bg=(1.-ramp(best,.01,.17));occl=x[:,17];lik=np.sqrt((u[:,:16]).clip(0,1));spread=x[:,32:48].clip(0,.25)
    b=np.c_[np.ones(len(a)),z,cl,sz,ratio,sz**2,z.clip(-2.,2.),r,(cl.T*sz).T];box=np.c_[x[:,51:],np.abs(ratio),sz,sz*sz,s,dup*r,lf*r];visual=np.c_[u,lik,spread*5,rel,heat*local,best,bg,bg*occl,best-s,contrast,(whole*local)**.5,heat*bg,pr.max(1),jh.mean(1)*5,local*(1-occl)]
    joined=np.c_[visual,visual*(sz[:,None].clip(-1.,1.)),visual*(s[:,None]-.4),visual*lf[:,None],box];assert np.isfinite(joined).all() and np.isfinite(b).all();return b,box,visual,joined,c,z

def apply_state(b,x,st):return (((x-st['mu'])/st['sd']).clip(-4.,4.)-b@st['proj'])@st['coef']/st['slope']

