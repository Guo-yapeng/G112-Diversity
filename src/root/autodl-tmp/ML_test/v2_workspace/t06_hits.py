"""GT-level overlap diagnostics, independent of model fusion and AP scoring."""
import json

import numpy as np
import v2_metrics as met


COLS = (0, 5, 8)
IOU_KEYS = ('50', '75', '90')


def _assign(pred, gt):
    """One image and one class. Return matched confidence per GT, -1 if missed."""
    out = np.full((len(gt), len(COLS)), -1., dtype=float)
    if not len(gt) or not len(pred):
        return out
    # Preserve the evaluator's hits, including its one-to-one decisions at every
    # IoU. Recover the GT indices with the same last-annotation tie breaker.
    hits = met._match(pred, gt)
    p, g = pred[:, None, 1:5], gt[None, :, 1:5]
    lo = np.maximum(p[..., :2] - p[..., 2:] / 2, g[..., :2] - g[..., 2:] / 2)
    hi = np.minimum(p[..., :2] + p[..., 2:] / 2, g[..., :2] + g[..., 2:] / 2)
    inter = np.maximum(hi - lo, 0).prod(axis=2)
    union = p[..., 2:].prod(axis=2) + g[..., 2:].prod(axis=2) - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    for k, t in enumerate(COLS):
        for i in np.flatnonzero(hits[:, t]):
            scores = np.where(out[:, k] < 0, iou[i], -1.)
            j = len(gt) - 1 - scores[::-1].argmax()
            if scores[j] < met.IOU[t]:
                raise ValueError('Hit cannot be mapped to an unused GT')
            out[j, k] = pred[i, -1]
    return out


def _counts(a, b, scenes):
    ha, hb = a >= 0, b >= 0
    row = dict(gt=len(a), both=int((ha & hb).sum()), neither=int((~ha & ~hb).sum()))
    for key, scores, only in (('a_only', a, ha & ~hb), ('b_only', b, hb & ~ha)):
        conf = scores[only]
        row[key] = len(conf)
        row[key+'_groups'] = len(np.unique(scenes[only]))
        row[key+'_median'] = round(float(np.median(conf)), 6) if len(conf) else None
        row[key+'_ge025'] = int((conf >= .25).sum())
    return row


def _summarize(frames, lab):
    size = sum(len(lab[n]) for n, *_ in frames)
    cls = np.empty(size, dtype=int)
    scene = np.empty(size, dtype=int)
    small = np.empty(size, dtype=bool)
    a = np.empty((size, len(COLS)))
    b = np.empty_like(a)
    start = 0
    for name, group, pa, pb in frames:
        gt = np.asarray(lab[name], dtype=float)
        if not len(gt):
            continue
        if (gt.shape != (len(gt), 5) or not np.isfinite(gt).all() or
                not np.isin(gt[:, 0], np.arange(len(met.CLASSES))).all()):
            raise ValueError('Invalid GT')
        block = slice(start, start+len(gt))
        scene[block] = group
        cls[block] = gt[:, 0]
        small[block] = gt[:, 3] * 1024 * gt[:, 4] * 576 < 32**2
        for c in np.unique(cls[block]):
            keep = gt[:, 0] == c
            idx = start + np.flatnonzero(keep)
            for dest, pred in ((a, pa), (b, pb)):
                dest[idx] = _assign(pred[pred[:, 0] == c], gt[keep])
        start += len(gt)
    result = {}
    scopes = {'all': slice(None), 'small': small, 'weak4': np.isin(cls, (4, 7, 8, 9))}
    for col, key in enumerate(IOU_KEYS):
        def summarize(mask):
            return _counts(a[mask, col], b[mask, col], scene[mask])
        result[key] = {scope: summarize(mask) for scope, mask in scopes.items()}
        result[key]['per_class'] = [summarize(cls == c) for c in range(len(met.CLASSES))]
    return result


def compare(a, b, labels, groups):
    """Use the same top-100 predictions for both independent label references.

    Return [label]['50'|'75'|'90']['all'|'small'|'weak4'|'per_class'].
    Each count refers to individual GT annotations, not detection pairs.
    'per_class' is ordered by class ID. Unique-hit confidence summaries are
    descriptive only. No confidence cut or GT information enters fusion.
    """
    frames, names, ids = [], set(), {}
    for aa, bb in zip(a, b, strict=True):
        n = aa['name']
        if n != bb['name'] or n in names:
            raise ValueError('Misaligned or repeated image')
        names.add(n)
        frames.append((n, ids.setdefault(groups[n], len(ids)),
                       met._predictions(aa['pred'])[0], met._predictions(bb['pred'])[0]))
    if set(labels) != {'official', 'v2'} or any(set(lab) != names for lab in labels.values()):
        raise ValueError('Need complete aligned labels for each reference')
    return {tag: _summarize(frames, lab) for tag, lab in labels.items()}


def self_test():
    assert np.allclose(met.IOU[list(COLS)], [.5, .75, .9])
    p = [0, .5, .5, .4375, .5]
    q = [0, .5625, .5, .4375, .5]
    weak = [7, .75, .5, .01, .01]
    # Two high-score predictions for the same GT, with a fallback at IoU .75.
    pa = [p+[.4], p+[.9]]
    pb = [q+[.7], weak+[0.]]
    a = [dict(name=n, pred=pa) for n in ('f', 'g')]
    b = [dict(name=n, pred=pb) for n in ('f', 'g')]
    gt = {n:[p, q, weak] for n in ('f', 'g')}
    r = compare(a, b, {'official':gt, 'v2':{'f':[p, q], 'g':[]}}, dict(f=42, g=42))
    mid = r['official']['75']
    assert mid['all'] == dict(gt=6, both=2, neither=0, a_only=2, b_only=2,
                              a_only_groups=1, b_only_groups=1, a_only_median=.9,
                              b_only_median=0., a_only_ge025=2, b_only_ge025=0)
    assert mid['small'] == mid['weak4'] == mid['per_class'][7]
    assert mid['small']['b_only'] == 2 and r['v2']['75']['all']['gt'] == 2
    assert r['official']['90']['all']['both'] == 0
    assert r['official']['90']['all']['b_only'] == 4
    assert r['v2']['50']['small']['a_only_median'] is None
    assert _assign(np.array([p+[.9]]), np.array([p, p]))[:, 0].tolist() == [-1., .9]
    json.dumps(r, allow_nan=False)


if __name__ == '__main__':
    self_test()
    print('T06 GT overlap checks passed')
