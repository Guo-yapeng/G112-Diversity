"""T09/T10 four-corner inference on 1920x1080 frames. No GT inputs."""
import cv2
import numpy as np

from t12_fusion import _view, fuse

FRAME = (1920, 1080)
CROP = (1152, 648)
OUTPUT = (1536, 864)
OFFSETS = ((0, 0), (768, 0), (0, 432), (768, 432))
EDGE_PX = 2
DEDUP_IOU = .75
MATCH_IOU = .60
WEAK = frozenset((4, 7, 8, 9))


def tiles(x):
    """Return TL, TR, BL, BR contiguous HWC float32 arrays, each 864x1536x7."""
    if x.shape != (FRAME[1], FRAME[0], 7) or x.dtype != np.float32:
        raise ValueError('Expected float32 (1080, 1920, 7)')
    result = []
    for left, top in OFFSETS:
        roi = x[top:top+CROP[1], left:left+CROP[0]]
        rgb = cv2.resize(roi[:, :, :3], OUTPUT, interpolation=cv2.INTER_LINEAR)
        aux = cv2.resize(roi[:, :, 3:], OUTPUT, interpolation=cv2.INTER_NEAREST_EXACT)
        result.append(np.dstack((rgb, aux)))
    return result


def _dedup(rows):
    """Suppress same-class duplicates across different crops only, in score order."""
    rows = rows[np.argsort(-rows[:, 5], kind='stable')]
    lo = rows[:, 1:3] - rows[:, 3:5]/2
    hi = rows[:, 1:3] + rows[:, 3:5]/2
    area = rows[:, 3:5].prod(axis=1)
    keep = []
    dropped = np.zeros(len(rows), dtype=bool)
    for i, row in enumerate(rows):
        if dropped[i]:
            continue
        keep.append(i)
        if len(keep) == 100:
            break
        j = np.flatnonzero((rows[:, 0] == row[0]) & (rows[:, 6] != row[6]) & ~dropped)
        j = j[j > i]
        if len(j):
            inter = np.maximum(np.minimum(hi[i], hi[j])-np.maximum(lo[i], lo[j]), 0).prod(axis=1)
            dropped[j] = inter >= DEDUP_IOU * (area[i] + area[j] - inter)
    return [[int(c), x, y, w, h, s] for c, x, y, w, h, s in rows[keep, :6].tolist()]


def project(pred_list):
    """Map four lists of [class,cx,cy,w,h,score] to one normalized frame Top100.

    Keep only the quadrant owning the box center (ties go right and down).
    Reject edges within 2 original pixels of an internal crop boundary.
    Retain true outer borders. Resolve cross-crop duplicates at IoU >= .75,
    breaking equal scores by tile order, then original prediction order.
    """
    if len(pred_list) != 4:
        raise ValueError('Expected four tile prediction lists')
    parts = []
    for tile, (offset, pred) in enumerate(zip(OFFSETS, pred_list)):
        rows = _view(pred)
        side = np.asarray(offset) > 0
        center = rows[:, 1:3] * CROP
        size = rows[:, 3:5] * CROP
        margin = np.where(side, center, CROP-center) - size/2
        center += offset
        owner = (center >= np.asarray(FRAME)/2) == side
        ok = (owner & (margin > EDGE_PX)).all(axis=1)
        parts.append(np.column_stack((rows[ok, 0], center[ok]/FRAME, size[ok]/FRAME,
                                      rows[ok, 5], np.full(ok.sum(), tile))))
    return _dedup(np.concatenate(parts))


def combine(base, projected, mode):
    """Fuse one frame by same-class greedy IoU >= .60 with score-weighted boxes.

    box: retain base order, classes, scores and unmatched boxes.
    weak: non-weak classes contribute unchanged base candidates only.
    Fuse weak-class scores by averaging, with zero for a missing partner.
    Global Top100 may displace any class. Ties favor non-weak base rows.
    """
    if mode == 'box':
        return fuse([base, projected], 'coords', MATCH_IOU)
    if mode != 'weak':
        raise ValueError('Expected box or weak')
    _view(base)
    _view(projected)
    fixed = [list(r) for r in base if r[0] not in WEAK]
    weak = [[r for r in view if r[0] in WEAK] for view in (base, projected)]
    joint = fuse(weak, 'joint', MATCH_IOU)
    return sorted(fixed + joint, key=lambda r: -r[5])[:100]


def self_test():
    x = np.zeros((1080, 1920, 7), np.float32)
    x[:, :, 0] = x[:, :, 3] = np.arange(1920)
    x[:, :, 1] = x[:, :, 6] = np.arange(1080)[:, None]
    for img, (left, top) in zip(tiles(x), OFFSETS, strict=True):
        assert img.shape == (864, 1536, 7) and img.dtype == x.dtype and img.flags.c_contiguous
        assert np.array_equal(img[0, 0, [0, 1, 3, 6]], [left, top, left, top])
        assert np.array_equal(img[-1, -1, [3, 6]], [left+1151, top+647])
        assert np.allclose(img[1, 1, :2], [left+.625, top+.625])
        assert np.array_equal(img[1, 1, [3, 6]], [left+1, top+1])
    assert project([[], [], [], []]) == []
    cell = [0, .5, .5, .25, .25, .75]
    assert np.allclose(project([[cell]]*4), [[0, x, y, .15, .15, .75]
                       for y in (.3, .7) for x in (.3, .7)])
    edge = [1, .25, .25, .5, .5, .6]
    cut = [1, .75, .25, .5, .5, .6]
    assert np.allclose(project([[edge, cut], [edge], [], []]), [[1, .15, .15, .3, .3, .6]])
    mid = [[[7, x, y, .1, .1, .1*i]] for i, (x, y) in
           enumerate([(5/6, 5/6), (1/6, 5/6), (5/6, 1/6), (1/6, 1/6)])]
    assert np.allclose(project(mid), [[7, .5, .5, .06, .06, .3]])
    left = [0, .83, .5, .1, .1, .7]
    right = [0, .17, .5, .1, .1, .8]
    assert [r[5] for r in project([[left, [1, *left[1:]]], [right], [], []])] == [.8, .7]
    assert len(project([[cell]*100]*4)) == 100
    a = [0, .5, .5, .5, .5, .75]
    b = [0, .625, .5, .5, .5, .25]
    c, d = [7, *a[1:]], [7, *b[1:]]
    assert combine([a], [b, c], 'box') == [[0, .53125, .5, .5, .5, .75]]
    assert combine([a, c], [b, d], 'weak') == [a, [7, .53125, .5, .5, .5, .5]]
    assert combine([c], [], 'weak') == combine([], [c], 'weak') == [[*c[:5], .375]]
    assert combine([b]*100, [c], 'weak') == [[*c[:5], .375]] + [b]*99


if __name__ == '__main__':
    self_test()
    print('T09 tile tests passed')
