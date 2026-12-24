# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
import numpy as np
def size(x):return np.sqrt(x[...,3]*x[...,4]*(1536*864))

