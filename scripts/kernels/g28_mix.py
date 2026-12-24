# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from .t12_fusion import _view as _view
import numpy as np
RULE={'anchor': 'G25-A-L70-Large', 'primary': 'Support', 'topk': 100, 'classes': 12, 'match': 'same class, one-to-one, descending IoU', 'match_iou': 0.6, 'score': 'p*(1+q)/(1+p*q), q=DEIM confidence times IoU', 'box': 'interpolate toward the matched DEIM box by box_cap*q/(p+q)', 'box_cap': 0.3, 'joint': {'min_score': 0.25, 'scale': 0.35, 'cap': 0.2, 'max_per_frame': 2, 'max_per_class': 1, 'max_displaced': 0.02, 'same_class_exclude': 0.35, 'cross_class_exclude': 0.65, 'cross_class_min_score': 0.1}, 'order': 'stable descending score'}
def check(test, detail):
    if not test:
        raise ValueError(detail)

def validate(pred):
    """Validate complete, per-image top 100. Tiny edge roundoff follows T12."""
    if not isinstance(pred, list) or len(pred) != RULE['topk']:
        raise ValueError('Expected exactly 100 predictions per frame')
    x = np.asarray(pred)
    check(x.dtype.kind in 'fiu', 'Prediction values must be numeric')
    x = _view(x)
    check(np.all(x[1:, 5] <= x[:-1, 5]), 'Input scores must be descending')
    return x

