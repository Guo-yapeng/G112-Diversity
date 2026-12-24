# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
import numpy as np
def corners(x):
    return np.concatenate([x[...,1:3]-.5*x[...,3:5],x[...,1:3]+.5*x[...,3:5]],-1)

def iou(p,q):
    a,b=corners(p)[:,None],corners(q)[None]
    intersection=np.maximum(0.,np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).prod(2)
    return intersection/(p[:,None,3:5].prod(-1)+q[None,:,3:5].prod(-1)-intersection).clip(1e-12)

