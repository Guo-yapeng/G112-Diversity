# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
import numpy as np
from .local68 import ramp as ramp
from .probe55 import ov as ov
RARE=[7, 11]
def evidence(p,route):
    xx=np.stack([overlap(x) for x in p]);top,nxt,leader=xx.transpose(2,0,1);s=p[:,:,5];q=ramp(s,.013 if route else .088,.091 if route else .38);valid=ramp(leader,.036 if route else .14,.26 if route else .61);distance=ramp(top,.74,.963);novelty=ramp(top,.47,.75);extra=ramp(nxt,.6,.90);dupe=ramp(top,.93,.992);strength=(.28+.72*q)*(.55+.45*valid);primary=-(.81*distance+.34*dupe+.26*extra+.13*novelty)*strength;hard=-(1.08*distance+.76*dupe+.32*extra)*q;mask=~np.isin(p[:,:,0],RARE);smooth=-(top**2)*1.27;bonus=(ramp(top,.38,.61)*(1.-ramp(top,.74,.86)))*(1-q)*.49*valid;penalty=ramp(top,.50,.92)*(.19+.81*q)*valid;variants=dict(diverse=primary,strong=primary*1.77,mild=primary*.55,strict=hard,reverse=-primary,exact=-dupe*.92,smooth=smooth,excess=primary*extra,soft=-penalty,high=-distance*strength,bonus=bonus,balance=primary+bonus,protect=-(.88*distance+.5*dupe)*q*valid,tail=primary*(1.-q));return {k:x*mask for k,x in variants.items()}

def overlap(p):
    o=np.tril(ov(p,p),-1);j=o.argmax(1);k=np.arange(len(p));t=o[k,j];s=p[:,5];other=s[j];m=o.copy();m[k,j]=0.;b=m.max(1);return np.c_[t,b,other]

