# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from .candidates45 import corners as corners
import numpy as np
def apply(p,d):
    x=p.copy();m=np.any(d!=0,1);x[m,1:5]+=d[m];z=corners(x[m]).clip(0,1);x[m,1:5]=np.c_[(z[:,:2]+z[:,2:])*.5,z[:,2:]-z[:,:2]];return x

