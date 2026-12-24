# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from .candidates45 import iou as iou
def ov(p,q):return iou(p,q)*(p[:,None,0]==q[:,0])

