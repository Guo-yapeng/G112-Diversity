# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
import numpy as np
def sort(p):
    return np.take_along_axis(p,np.argsort(-p[...,5],axis=1,kind='stable')[...,None],axis=1)

