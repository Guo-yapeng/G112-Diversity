"""Offline approximation of the contest mAP@50-95 for raw validation labels.

The contest defines the IoU sweep and image-wide top 100. For unspecified
details we use COCO-style greedy matching, 101-point interpolated precision
and macro averaging over classes with GT. Equal scores retain input order.
"""
import json

import numpy as np


CLASSES = ('person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car',
           'ball', 'light', 'garbage can', 'uav', 'tricycle')
IOU = np.linspace(.50, .95, 10)
RECALL = np.linspace(0., 1., 101)
MAX_DETS = 100


def _predictions(rows):
    valid = []
    for row in rows:
        try:
            c, x, y, w, h, score = map(float, row)
        except (TypeError, ValueError, OverflowError):
            continue
        if (c.is_integer() and 0 <= c < len(CLASSES) and 0 <= score <= 1
                and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            valid.append((c, x, y, w, h, score))
    valid.sort(key=lambda p: -p[-1])
    pred = np.asarray(valid[:MAX_DETS], dtype=float).reshape(-1, 6)
    return pred, len(rows) - len(valid), len(valid) - len(pred)


def _match(pred, gt):
    """One image and class, descending score. Each threshold has its own GT mask."""
    hits = np.zeros((len(pred), len(IOU)), dtype=bool)
    if not len(gt):
        return hits
    # Use original normalized extents, including any area outside the image.
    p, g = pred[:, None, 1:5], gt[None, :, 1:5]
    lo = np.maximum(p[..., :2] - p[..., 2:] / 2, g[..., :2] - g[..., 2:] / 2)
    hi = np.minimum(p[..., :2] + p[..., 2:] / 2, g[..., :2] + g[..., 2:] / 2)
    inter = np.maximum(hi - lo, 0).prod(axis=2)
    union = p[..., 2:].prod(axis=2) + g[..., 2:].prod(axis=2) - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    used = np.zeros((len(gt), len(IOU)), dtype=bool)
    for d in np.flatnonzero(iou.max(axis=1) >= IOU[0]):
        # COCO resolves equal IoU in favor of the last available annotation.
        for j in np.argsort(iou[d], kind='stable')[::-1]:
            if iou[d, j] < IOU[0]:
                break
            take = (iou[d, j] >= IOU) & ~used[j] & ~hits[d]
            hits[d] |= take
            used[j] |= take
            if hits[d].all():
                break
    return hits


def _ap(chunks, positives):
    if not chunks:
        return np.zeros(len(IOU))
    scores, hits = zip(*chunks)
    order = np.argsort(-np.concatenate(scores), kind='stable')
    tp = np.concatenate(hits)[order].cumsum(axis=0)
    precision = tp / np.arange(1, len(tp) + 1)[:, None]
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    envelope = np.vstack((envelope, np.zeros(len(IOU))))  # unreachable recall
    return np.array([envelope[np.searchsorted(t / positives, RECALL), k].mean()
                     for k, t in enumerate(tp.T)])


def evaluate(records):
    """Each record contains a unique name, raw gt [cls,cx,cy,w,h] rows and
    pred rows with confidence appended. Include images with no detections.
    """
    seen = set()
    counts = np.zeros(len(CLASSES), dtype=np.int64)
    chunks = [[] for _ in CLASSES]
    invalid = truncated = 0
    for record in records:
        name = record['name']
        if name in seen:
            raise ValueError(f'Duplicate image: {name}')
        seen.add(name)
        gt = np.asarray(record['gt'], dtype=float)
        if gt.shape == (0,):
            gt = gt.reshape(0, 5)
        if (gt.ndim != 2 or gt.shape[1] != 5 or not np.isfinite(gt).all()
                or not np.isin(gt[:, 0], np.arange(len(CLASSES))).all()):
            raise ValueError(f'Invalid raw GT: {name}')
        counts += np.bincount(gt[:, 0].astype(int), minlength=len(CLASSES))
        pred, bad, excess = _predictions(record['pred'])
        invalid += bad
        truncated += excess
        for c in np.unique(pred[:, 0].astype(int)):
            p = pred[pred[:, 0] == c]
            chunks[c].append((p[:, -1], _match(p, gt[gt[:, 0] == c])))

    per_class, included = [], []
    for c, label in enumerate(CLASSES):
        row = dict(id=c, name=label, gt=int(counts[c]),
                   pred=sum(len(s) for s, _ in chunks[c]), ap=None, ap50=None, ap75=None)
        if counts[c]:
            ap = _ap(chunks[c], counts[c])
            included.append(ap)
            row.update(ap=float(ap.mean()), ap50=float(ap[0]), ap75=float(ap[5]))
        per_class.append(row)
    avg = np.mean(included, axis=0) if included else np.zeros(len(IOU))
    return dict(map=float(avg.mean()), ap50=float(avg[0]), ap75=float(avg[5]),
                images=len(seen), gt=int(counts.sum()), pred=sum(r['pred'] for r in per_class),
                invalid_pred=invalid, truncated_pred=truncated, per_class=per_class)


def self_test():
    def one(gt, pred):
        return evaluate([dict(name='a', gt=gt, pred=pred)])

    a, b = [0, .25, .5, .25, .25], [0, .75, .5, .25, .25]
    other = [11, *a[1:]]
    assert evaluate([])['map'] == one([a], [])['map'] == 0
    assert one([], [a + [1]])['per_class'][0]['ap'] is None
    assert one([a, other], [a + [1]])['map'] == .5
    assert one([a, a], [a + [1], a + [1]])['map'] == 1
    assert np.isclose(one([a, a], [a + [1]])['map'], 51 / 101)
    dup = one([a, b], [b + [.1], a + [.8], a + [.9]])
    assert np.isclose(dup['map'], (51 + 50 * 2 / 3) / 101)
    cross = evaluate([dict(name='a', gt=[a], pred=[a + [.5]]),
                      dict(name='b', gt=[], pred=[a + [.9]])])
    assert cross['map'] == .5
    edge = one([[0, 0, .5, .5, .5]], [[0, .125, .5, .25, .5, 1]])
    assert (edge['map'], edge['ap50'], edge['ap75']) == (.1, 1, 0)
    # The second detection must fall back to an unused GT at exactly IoU .75.
    p = [0, .5, .5, .4375, .5]
    overlap = one([p, [0, .5625, .5, .4375, .5]], [p + [1], p + [.9]])
    assert overlap['ap75'] == 1 and np.isclose(overlap['map'], (6 + 4 * 51 / 101) / 10)
    bad = [a, a + [float('nan')], [12, *a[1:], 1], [0, -1, .5, .5, .5, 1]]
    cap = one([a], bad + [a + [.1]] + [other + [.9]] * 100)
    assert cap['map'] == 0 and cap['pred'] == 100 and cap['truncated_pred'] == 1
    assert cap['invalid_pred'] == len(bad) and one([a], bad + [a + [0]])['map'] == 1
    json.dumps(cap, allow_nan=False)


if __name__ == '__main__':
    self_test()
    print('v2_metrics self-test passed')
