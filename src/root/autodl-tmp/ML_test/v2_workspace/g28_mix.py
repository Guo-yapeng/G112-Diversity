"""G28-C. Frozen, annotation-free rules for held-out and submission inference."""
from collections import Counter
import numpy as np
from t12_fusion import _pairs, _view

RULE = {
    'anchor': 'G25-A-L70-Large',
    'primary': 'Support',
    'topk': 100,
    'classes': 12,
    'match': 'same class, one-to-one, descending IoU',
    'match_iou': 0.60,
    'score': 'p*(1+q)/(1+p*q), q=DEIM confidence times IoU',
    'box': 'interpolate toward the matched DEIM box by box_cap*q/(p+q)',
    'box_cap': 0.30,
    'joint': {
        'min_score': 0.25, 'scale': 0.35, 'cap': 0.20,
        'max_per_frame': 2, 'max_per_class': 1, 'max_displaced': 0.02,
        'same_class_exclude': 0.35, 'cross_class_exclude': 0.65,
        'cross_class_min_score': 0.10
    },
    'order': 'stable descending score'
}
ARMS = ('Single', 'Support', 'Box', 'Matched', 'Joint')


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


def iou(a, b):
    """Aligned row IoU. A single row on either side broadcasts as needed."""
    lo = np.maximum(a[:, 1:3]-a[:, 3:5]*.5, b[:, 1:3]-b[:, 3:5]*.5)
    hi = np.minimum(a[:, 1:3]+a[:, 3:5]*.5, b[:, 1:3]+b[:, 3:5]*.5)
    inter = (hi-lo).clip(min=0.).prod(1)
    return inter/(a[:, 3:5].prod(1) + b[:, 3:5].prod(1) - inter)


def _ordered(x):
    return x[np.argsort(-x[:, 5], kind='stable')]


def _independent(matched, baseline, peer, used):
    """Add only distinct high-confidence detections in place of low-score tails."""
    settings = RULE['joint']
    joint = matched.copy()
    count, available = Counter(), ~used
    adds = []
    for j in np.flatnonzero(available & (peer[:, 5] >= settings['min_score'])):
        if len(adds) >= settings['max_per_frame']:
            break
        candidate = peer[j].copy()
        cls = int(candidate[0])
        if count[cls] >= settings['max_per_class']:
            continue
        old = len(matched) - 1 - len(adds)
        new_score = min(settings['cap'], settings['scale']*candidate[5])
        if matched[old, 5] > settings['max_displaced'] or new_score <= matched[old, 5]:
            break
        # Check both pre- and post-refinement anchors and earlier accepted rows.
        seen = np.vstack((baseline, joint))
        overlap = iou(candidate[None, :], seen)
        same = seen[:, 0] == cls
        if np.any(same & (overlap >= settings['same_class_exclude'])):
            continue
        if np.any(~same & (overlap >= settings['cross_class_exclude'])
                  & (seen[:, 5] >= settings['cross_class_min_score'])):
            continue
        # New rows are not allowed to compete for the same object across classes.
        if adds and np.any(overlap[-len(adds):] >= settings['cross_class_exclude']):
            continue
        candidate[5] = new_score
        joint[old] = candidate
        adds.append(cls)
        count[cls] += 1
    return _ordered(joint), adds


def one(anchor, incoming):
    p = validate(anchor)
    b = validate(incoming)
    i, j = _pairs(p, b, RULE['match_iou'])
    check(len(i) == len(set(i)) == len(set(j)), 'Nonunique association')
    quality = iou(p[i], b[j]) * b[j, 5]
    old = p[i, 5]
    scores = old * (1 + quality) / (1 + old * quality)
    alpha = RULE['box_cap'] * np.divide(quality, old + quality,
                                       out=np.zeros_like(quality), where=old+quality > 0)
    coords = p[i, 1:5] + alpha[:, None] * (b[j, 1:5] - p[i, 1:5])
    rank, box, both = p.copy(), p.copy(), p.copy()
    rank[i, 5] = both[i, 5] = scores
    box[i, 1:5] = both[i, 1:5] = coords
    check(np.array_equal(rank[:, :5], p[:, :5]), 'Support changed class or geometry')
    check(np.array_equal(box[:, [0, 5]], p[:, [0, 5]]), 'Box changed class or confidence')
    check(np.array_equal(both[:, :5], box[:, :5]) and
          np.array_equal(both[:, 5], rank[:, 5]), 'Joint did not share paired updates')
    used = np.zeros(len(b), dtype=bool)
    used[j] = True
    combined = _ordered(both)
    joint, added = _independent(combined, p, b, used)
    result = dict(Single=b, Support=_ordered(rank), Box=box, Matched=combined, Joint=joint)
    data = dict(matches=len(i), matched_images=int(len(i)>0),
                scores_changed=int(np.sum(old != scores)),
                boxes_changed=int(np.sum(np.any(p[i, 1:5] != coords, axis=1))),
                additions=len(added), frames_with_additions=int(bool(added)))
    return result, data, added


def apply(anchors, incoming, names):
    check(len(names) == len(set(names)) > 0, 'Bad roster')
    out = {key: [] for key in ARMS}
    counts, new = Counter(), Counter()
    for n, left, right in zip(names, anchors, incoming, strict=True):
        check(n == left['name'] == right['name'], 'Frame order or ID differs')
        try:
            variants, info, classes = one(left['pred'], right['pred'])
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid predictions in {n}: {exc}') from exc
        counts.update(info)
        new.update(classes)
        for key, values in variants.items():
            # Keep the DEIM proposal list bit-for-bit identical in single-model scoring.
            if key == 'Single':
                rows = right['pred']
            else:
                rows = [[int(c), x, y, w, h, s] for c,x,y,w,h,s in values.tolist()]
                validate(rows)
            out[key].append(dict(name=n, pred=rows))
    return out, dict(**counts, added_by_class=[new[c] for c in range(RULE['classes'])])


def self_test():
    ref = [[4, .45, .35, .12, .1, .60], [0, .1, .1, .10, .08, .28]]
    ref += [[0, .25, .2, .08, .08, .005]] * 98
    det = [[4, .46, .35, .12, .10, .91], [4, .44, .35, .12, .1, .88],
           [2, .1, .1, .10, .08, .84], [9, .8, .8, .12, .12, .72],
           [9, .4, .81, .11, .10, .65], [2, .72, .48, .10, .08, .28],
           [5, .5, .2, .07, .10, .27]]
    det += [[8, .61, .75, .08, .08, .01]] * 93
    arms, log, added = one(ref, det)
    check(added == [9,2] and log['matches'] == 1, 'Independent addition policy')
    check(arms['Support'][0,5] > .6 and .45 < arms['Box'][0,1] < .46, 'Match failed')
    check(np.array_equal(arms['Box'][:,5], np.asarray(ref)[:,5]), 'Box moved scores')
    check(len(arms['Joint']) == 100 and np.all(arms['Joint'][1:,5] <= arms['Joint'][:-1,5]),
          'Output top-100 or order')
    check(np.array_equal(arms['Single'], np.asarray(det)), 'Single changed')
    # A protected anchor tail cannot be displaced.
    kept = [ref[0]] * 100
    test, info, _ = one(kept, det)
    check(info['additions'] == 0 and np.array_equal(test['Matched'],test['Joint']), 'Protected tail')
    empty = [[7,.1,.1,.01,.01,0.]]*100
    test, _, _ = one(ref,empty)
    check(np.array_equal(test['Joint'],ref), 'Unmatched frame changed')
    z, _, _ = one(empty, empty)
    check(np.array_equal(z['Joint'],empty), 'Zero confidence produced invalid geometry')
    # At IoU exactly 0.60 a one-to-one match is accepted.
    left = [[0,.375,.5,.5,.25,.90]] + empty[1:]
    right = [[0,.5,.5,.5,.25,.90]] + empty[1:]
    check(one(left,right)[0]['Box'][0,1] > .375, 'Boundary threshold')
    for invalid in [ref[:-1], ref[::-1], [[12,.1,.1,.1,.1,.8]]+ref[1:],
                    [[0,.1,.1,.7,.7,.8]]+ref[1:], [[0,.1,.1,.1,.1,np.nan]]+ref[1:]]:
        try:
            validate(invalid)
        except ValueError:
            continue
        raise AssertionError('Invalid prediction accepted')
    baseline = [dict(name='a.png',pred=ref)]
    predicted = [dict(name='a.png',pred=det)]
    out, info = apply(baseline,predicted,['a.png'])
    check(out['Single']==predicted and info['additions']==2, 'Frame replay')


if __name__ == '__main__':
    self_test()
    print('G28 mix self-test passed')
