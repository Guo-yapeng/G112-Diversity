# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
import numpy as np
def _view(rows):
    a = np.asarray(rows, dtype=np.float64)
    if a.shape == (0,):
        return a.reshape(0, 6)
    if a.ndim != 2 or a.shape[1] != 6 or len(a) > 100:
        raise ValueError('Expected up to 100 detections of six numbers per view')
    cls = a[:, 0]
    if (not np.isfinite(a).all() or np.any(cls != np.floor(cls))
            or np.any((cls < 0) | (cls >= 12)) or np.any(a[:, 3:5] <= 0)
            or np.any((a[:, 1:] < 0) | (a[:, 1:] > 1))):
        raise ValueError('Invalid class, coordinates or score')
    xy, half = a[:, 1:3], a[:, 3:5] / 2
    if np.any(xy < half - 1e-7) or np.any(xy > 1 - half + 1e-7):
        raise ValueError('Detection outside image bounds')
    return a

