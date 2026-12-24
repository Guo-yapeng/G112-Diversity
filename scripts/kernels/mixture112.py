# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from scipy.special import expit
from scipy.special import logit
from .core49 import sort as sort
def apply(p,delta):
    ok=delta!=0;x=p.copy();x[:,:,5][ok]=expit(logit(p[:,:,5][ok].clip(1.e-9,1.-1.e-9))+delta[ok]);return sort(x)

