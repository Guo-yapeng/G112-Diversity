"""Per-image, class-aware fusion on detections in the original image frame."""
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


def _pairs(current, incoming, threshold):
    """Greedy descending IoU, with ties broken by cluster then detection order."""
    i, j = np.nonzero(current[:, None, 0] == incoming[None, :, 0])
    if not len(i):
        return i, j
    a, b = current[i, 1:5], incoming[j, 1:5]
    xy1, xy2 = a[:, :2], b[:, :2]
    wh1, wh2 = a[:, 2:], b[:, 2:]
    lo = np.maximum(xy1 - wh1 / 2, xy2 - wh2 / 2)
    hi = np.minimum(xy1 + wh1 / 2, xy2 + wh2 / 2)
    inter = np.maximum(hi - lo, 0).prod(axis=1)
    union = wh1.prod(axis=1) + wh2.prod(axis=1) - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    ok = np.flatnonzero(iou >= threshold)
    used_i, used_j = set(), set()
    take = []
    for k in ok[np.argsort(-iou[ok], kind='stable')]:
        if i[k] not in used_i and j[k] not in used_j:
            used_i.add(i[k])
            used_j.add(j[k])
            take.append(k)
    return i[take], j[take]


def fuse(views, mode='joint', threshold=0.60):
    """Fuse two or three ordered views of one image, using normalized cx, cy, w, h.

    Each view matches existing confidence-weighted boxes once. In coords mode
    the first view defines all scores, rows and order. In joint mode each
    unmatched view contributes zero score to that cluster. Stable ties retain
    the order in which clusters were created.
    """
    if mode not in ('joint', 'coords') or len(views) not in (2, 3) or not 0 < threshold <= 1:
        raise ValueError('Expected joint or coords, two or three views and IoU in (0, 1]')
    base = _view(views[0])
    clusters = base.copy()
    count = np.ones(len(base), dtype=np.int64)
    for rows in views[1:]:
        other = _view(rows)
        i, j = _pairs(clusters, other, threshold)
        if len(i):
            count[i] += 1
            total = clusters[i, 5] + other[j, 5]
            # All-zero scores get equal coordinate weights.
            fraction = np.divide(other[j, 5], total, out=1. / count[i], where=total > 0)
            box = clusters[i, 1:5]
            box += (other[j, 1:5] - box) * fraction[:, None]
            half = box[:, 2:] / 2
            box[:, :2] = np.clip(box[:, :2], half, 1 - half)
            clusters[i, 1:5] = box
            clusters[i, 5] = total
        if mode == 'joint' and len(j) < len(other):
            keep = np.ones(len(other), dtype=bool)
            keep[j] = False
            clusters = np.concatenate((clusters, other[keep]))
            count = np.concatenate((count, np.ones(len(other) - len(j), dtype=np.int64)))
    if mode == 'coords':
        clusters[:, 5] = base[:, 5]
    else:
        clusters[:, 5] /= len(views)
        clusters = clusters[np.argsort(-clusters[:, 5], kind='stable')[:100]]
    return [[int(c), x, y, w, h, s] for c, x, y, w, h, s in clusters.tolist()]


def self_test():
    a = [0, .5, .5, .5, .5, .75]
    b = [0, .625, .5, .5, .5, .25]  # Exact IoU 0.60 with a.
    c = [1, *a[1:]]
    assert fuse([[], []]) == fuse([[], [a]], 'coords') == []
    assert fuse([[a], [a], [a]]) == [a]
    assert fuse([[a], [b]]) == [[0, .53125, .5, .5, .5, .5]]
    assert len(fuse([[a], [b]], threshold=.61)) == 2
    assert fuse([[a], [c]]) == [[*a[:5], .375], [*c[:5], .375]]
    assert fuse([[a, a], [a]]) == [a, [*a[:5], .375]]
    assert fuse([[a], [a, a]]) == [a, [*a[:5], .375]]
    assert fuse([[b, a], [a]], 'coords') == [b, a]
    assert fuse([[b], [a, c]], 'coords') == [[0, .53125, .5, .5, .5, .25]]
    assert fuse([[], [a], [a]]) == [[*a[:5], .5]]
    assert fuse([[a], [b], [a]]) == fuse([[a], [a], [b]])
    assert fuse([[[*a[:5], 0]], [[*b[:5], 0]]]) == [[0, .5625, .5, .5, .5, 0.]]
    assert fuse([[a] * 100, [c] * 100]) == [[*a[:5], .375]] * 100
    for bad in ([a] * 101, [[12, *a[1:]]], [[*b[:5], np.nan]], [[0, 0, 0, .5, .5, 1.]]):
        try:
            fuse([[a], bad])
        except ValueError:
            continue
        raise AssertionError('Invalid input was accepted')


if __name__ == '__main__':
    self_test()
    print('T01/T02 fusion tests passed')
