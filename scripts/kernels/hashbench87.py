# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
import hashlib as hashlib
import numpy as np
def hashpred(v):
    assert v.ndim==3 and v.shape[1:]==(100,6);return hashlib.sha256(str((v.shape,v.dtype.str)).encode()+np.ascontiguousarray(v).tobytes()).hexdigest()

