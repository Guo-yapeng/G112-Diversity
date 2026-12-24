"""G02 CPU-only, scene-cross-fitted refinement of archived T10-C validation boxes.

Each source fold has its own five refiners. Only v2 labels of four inner groups
train each refiner. The historic detector and recipe were selected on validation
data, so this is an exploratory ablation, not an independent leaderboard estimate.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import time

if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')

import numpy as np
from v2_metrics import _match, _predictions

N_SPLITS = 5
TAGS = ('G02-A', 'G02-B', 'G02-C')
VIEW_KEYS = ('native', 'flip', 'small', 'large')
DIRECTIONS = np.array([-1., -1., 1., 1.])  # outward from left, top, right, bottom
SOURCES = {0: 't08_t10_s03_v2_f0_1217_b/T10', 2: 't11_f2_v2_1217_a/partial25b/T11'}
# Compressed snapshot digests from the archived T10 and shortened T11 reports.
PINNED = {
    0: ('d258523023e7303c9e9e1af3ccb95bfcc4ec3b8c6522656bca65e6c85450a20f',
        'f1cd8c6f49bb87714d836117c57163c6dafb654f8d136b93765e98fd2e9bb6c1',
        '56010672e9a6deb4748a74c35fb09ccae43eb53fc992689654e5d36dc84606d6',
        'bd5ae65a5d1c3ea647fe09b0e8a585bcab7fa9468e7086c07f83d12913b29684',
        'c9894c4eaa80f0118a24f5b869961b615b9dabb5e35c3cd4aa18186bc67a6113'),
    2: ('609f3ad81d88605e06398256b5abba08ace3fb658c4ca1d4841ca68a29dda053',
        '7111050ddacea4914b47613f5464691a2075b9b563c213e9101bc47a9d24e05e',
        '8ff4a6afea0683dd1b5e90128d2e1da0cfff9e649b83a79947cb1c5d3329df6c',
        'fb5e56a82370b70e4b2a6d8bd6587b91af06670d790d70ddeaa9cc7bacae5e0b',
        '7f4c8cfe60c17985756ff16c3f29867d481b8b2e142d7b51e08bbe584bb4af24'),
}
CONFIG = dict(groups=N_SPLITS, positives_iou=.50, view_iou=.40, side_ridge=.04,
              side_shrink=.75, max_shift=.08, score_ridge=.008, score_shrink=.55,
              max_logit_shift=1.25)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def grouped_split(scenes):
    counts = Counter(scenes)
    check(len(counts) >= N_SPLITS and all(counts), 'Insufficient or empty scenes')
    load, mapping = [0] * N_SPLITS, {}
    # Label-free and independent of file order. Keep large scenes intact.
    for scene in sorted(counts, key=lambda g: (-counts[g], hashlib.sha256(g.encode()).digest())):
        part = int(np.argmin(load))
        mapping[scene] = part
        load[part] += counts[scene]
    return np.array([mapping[s] for s in scenes])


def corners(a):
    return np.column_stack((a[:, 1:3] - a[:, 3:5] / 2, a[:, 1:3] + a[:, 3:5] / 2))


def iou(a, b):
    x, y = corners(a)[:, None], corners(b)[None]
    intersection = (np.minimum(x[..., 2:], y[..., 2:]) -
                    np.maximum(x[..., :2], y[..., :2])).clip(0).prod(axis=2)
    return intersection / (a[:, 3:5].prod(axis=1)[:, None] +
                           b[:, 3:5].prod(axis=1)[None] - intersection)


def logit(score):
    p = score.clip(1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1 / (1 + np.exp(-x.clip(-30, 30)))


def edge_signals(image, boxes, size):
    """Sample paired strips around each side at native resolution, ignoring invalid pairs."""
    h, w, channels = image.shape
    check(channels == 7, 'Requires native v2 channel order')
    extent = size * [w, h, w, h]
    origin = boxes * [w, h, w, h]
    normal = origin[:, :, None, None] + DIRECTIONS[None, :, None, None] * (
        np.maximum(extent * .03, .75)[:, :, None, None] * np.arange(-4, 5)[None, None, :, None]
        + np.maximum(extent * .015, .70)[:, :, None, None] * [-1., 1.])
    tangent = origin[:, [1, 0, 1, 0], None] + (
        extent[:, [1, 0, 1, 0], None] * np.linspace(.08, .92, 12))
    horizontal = np.array([False, True, False, True])[None, :, None, None, None]
    x = np.floor(np.where(horizontal, tangent[:, :, None, None, :], normal[..., None])).astype(int)
    y = np.floor(np.where(horizontal, normal[..., None], tangent[:, :, None, None, :])).astype(int)
    valid = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(axis=3)
    a, b = np.moveaxis(image[y.clip(0, h - 1), x.clip(0, w - 1)], 3, 0)
    d = np.abs(a - b)
    valid_aux = (a[..., 5:] > .99) & (b[..., 5:] > .99)
    signals = np.concatenate((d[..., :3].mean(axis=-1, keepdims=True),
                              d[..., 3:5] * valid_aux), axis=-1)
    strip = (signals * valid[..., None]).mean(axis=3)
    strength = strip.mean(axis=2)
    profile = strip / (.02 + strength[:, :, None, :])
    center = profile[:, :, 4, :]
    asymmetry = profile[:, :, 5:, :] - profile[:, :, 3::-1, :]
    direction = np.einsum('nsom,o->nsm', asymmetry, np.arange(1, 5)) / 20
    side = np.concatenate((strength, center, direction, asymmetry.reshape(len(boxes), 4, 12),
                           (valid_aux & valid[..., None]).mean(axis=(2, 3))), axis=2)
    return side, np.column_stack((strength.mean(axis=1), center.mean(axis=1),
                                  np.abs(direction).mean(axis=1)))


def features(image, pred, views):
    """Predictors never use class labels from GT, scene IDs or image IDs."""
    check(len(views) == 4, 'Four T08 views required')
    n = len(pred)
    extent, boxes = pred[:, [3, 4, 3, 4]], corners(pred)
    h, w = image.shape[:2]
    size = extent * [w, h, w, h]
    edge, contrast = edge_signals(image, boxes, extent)
    support, confidence, shifts = [], [], []
    for rows in views:
        v = np.asarray(rows, dtype=float).reshape(-1, 6)
        if not len(v):
            support.append(np.zeros(n))
            confidence.append(np.zeros(n))
            shifts.append(np.zeros((n, 4)))
            continue
        match = iou(pred, v) * (pred[:, 0, None] == v[None, :, 0])
        idx = match.argmax(axis=1)
        best = match[np.arange(n), idx]
        ok = best >= CONFIG['view_iou']
        support.append(best)
        confidence.append(v[idx, 5] * ok)
        shifts.append((((corners(v)[idx] - boxes) * DIRECTIONS / extent).clip(-.3, .3))
                      * ok[:, None])
    support, confidence = np.column_stack(support), np.column_stack(confidence)
    shifts = np.stack(shifts, axis=2)
    count = (support >= CONFIG['view_iou']).sum(axis=1)
    average = shifts.sum(axis=2) / count.clip(1)[:, None]
    spread = np.sqrt((np.square(shifts).sum(axis=2) / count.clip(1)[:, None] -
                      np.square(average)).clip(0))
    overlap = iou(pred, pred)
    np.fill_diagonal(overlap, 0)
    same = pred[:, 0, None] == pred[None, :, 0]
    rivals = overlap * pred[None, :, 5]
    peers = np.column_stack([(overlap * same).max(axis=1, initial=0),
                             (rivals * same).max(axis=1, initial=0),
                             (rivals * ~same).max(axis=1, initial=0)])
    onehot = np.eye(12)[pred[:, 0].astype(int)]
    border = np.minimum(boxes, 1 - boxes) / extent
    common = np.column_stack((pred[:, 5], logit(pred[:, 5]), np.log(size[:, :2].clip(.5)),
                              np.log(size[:, 0] / size[:, 1]), onehot, peers, count,
                              support.mean(axis=1), confidence.mean(axis=1)))
    quality = np.column_stack((common, support, confidence, confidence.std(axis=1),
                               spread.mean(axis=1), np.abs(average).mean(axis=1),
                               (border < .03).sum(axis=1), contrast))
    side = np.concatenate((np.broadcast_to(common[:, None, :], (n, 4, common.shape[1])),
                           np.broadcast_to(np.eye(4), (n, 4, 4)), edge, shifts,
                           np.stack([average, spread, np.log(size.clip(.5)), border < .03],
                                    axis=2)), axis=2)
    return side.astype(np.float32), quality.astype(np.float32)


def targets(pred, gt):
    """Compute one image's v2-only targets. Each prediction is in descending score order."""
    check(np.all(np.diff(pred[:, 5]) <= 0), 'Unsorted T10-C predictions')
    quality, offsets = np.zeros(len(pred)), np.full((len(pred), 4), np.nan)
    for c in np.unique(pred[:, 0]):
        ix = np.flatnonzero(pred[:, 0] == c)
        p, g = pred[ix], gt[gt[:, 0] == c]
        if not len(g):
            continue
        hits = _match(p, g)
        quality[ix] = hits.mean(axis=1)
        # Same one-to-one assignment at .50 as the metric, including its tie break.
        overlaps = iou(p, g)
        for i in np.flatnonzero(hits[:, 0]):
            j = len(g) - 1 - overlaps[i, ::-1].argmax()
            check(overlaps[i, j] >= CONFIG['positives_iou'], 'Invalid positive match')
            idx = ix[i]
            delta = corners(g[j:j+1])[0] - corners(p[i:i+1])[0]
            offsets[idx] = (delta * DIRECTIONS / p[i, [3, 4, 3, 4]]).clip(-.25, .25)
            overlaps[:, j] = -1
    return offsets, quality


def fit(x, y, weights, penalty, offset=None):
    """Weighted ridge, or logistic IRLS with original detection log odds as offset."""
    check(len(x) and np.isfinite(x).all() and np.isfinite(y).all(), 'Invalid training data')
    x = x.astype(float)
    weights = weights / weights.sum()
    mean = weights @ x
    sd = np.sqrt(weights @ np.square(x - mean)).clip(1e-5)
    z = np.column_stack((np.ones(len(x)), ((x - mean) / sd).clip(-5, 5)))
    reg = np.eye(z.shape[1]) * penalty
    reg[0, 0] = 1e-6
    if offset is None:
        coef = np.linalg.solve(z.T @ (z * weights[:, None]) + reg, z.T @ (weights * y))
    else:
        coef = np.zeros(z.shape[1])
        for _ in range(12):
            prob = sigmoid(offset + z @ coef)
            grad = z.T @ (weights * (prob - y)) + reg @ coef
            curvature = weights * prob * (1 - prob)
            step = np.linalg.solve(z.T @ (z * curvature[:, None]) + reg, grad)
            coef -= step / max(1., abs(step).max() / 2.)
            if abs(step).max() < 1e-7:
                break
    check(np.isfinite(coef).all(), 'Nonfinite model')
    return dict(mean=mean.tolist(), sd=sd.tolist(), coef=coef.tolist())


def apply(model, x):
    z = ((x - model['mean']) / model['sd']).clip(-5, 5)
    return model['coef'][0] + z @ model['coef'][1:]


def refine(pred, side, quality, model):
    shift = apply(model['side'], side) * CONFIG['side_shrink']
    cap = CONFIG['max_shift']
    box = corners(pred) + shift.clip(-cap, cap) * DIRECTIONS * pred[:, [3, 4, 3, 4]]
    box = box.clip(0, 1)
    coords = np.column_stack(((box[:, :2] + box[:, 2:]) / 2, box[:, 2:] - box[:, :2]))
    delta = apply(model['score'], quality) * CONFIG['score_shrink']
    limit = CONFIG['max_logit_shift']
    score = sigmoid(logit(pred[:, 5]) + delta.clip(-limit, limit))
    check((coords[:, 2:] > 0).all() and np.isfinite(score).all(), 'Invalid refinement')
    return coords, score


def crossfit(scenes, parts, data):
    pred, side, quality, offsets, hits = [np.concatenate(x) for x in zip(*data)]
    groups = np.repeat(parts, [len(x[0]) for x in data])
    counts = Counter(scenes)
    weights = np.repeat([counts[g] ** -.5 for g in scenes], [len(x[0]) for x in data])
    coords = np.full((len(pred), 4), np.nan)
    scores = np.full(len(pred), np.nan)
    models = []
    for k in range(N_SPLITS):
        held = groups == k
        fit_scenes = {s for s, j in zip(scenes, parts) if j != k}
        held_scenes = {s for s, j in zip(scenes, parts) if j == k}
        check(held.any() and fit_scenes.isdisjoint(held_scenes), 'Scene leakage or empty split')
        pos = ~held & np.isfinite(offsets[:, 0])
        check(pos.any(), 'No positive v2 matches')
        side_model = fit(side[pos].reshape(-1, side.shape[-1]), offsets[pos].ravel(),
                         np.repeat(weights[pos] * np.sqrt(pred[pos, 5] + .05), 4),
                         CONFIG['side_ridge'])
        score_model = fit(quality[~held], hits[~held], weights[~held] *
                          (.10 + np.sqrt(pred[~held, 5])), CONFIG['score_ridge'],
                          offset=logit(pred[~held, 5]))
        model = dict(group=k, fit_scenes=sorted(fit_scenes), held_scenes=sorted(held_scenes),
                     fit_images=int(sum(parts != k)), held_images=int(sum(parts == k)),
                     fit_boxes=int(sum(~held)), matched=int(sum(pos)), held_boxes=int(sum(held)),
                     side=side_model, score=score_model)
        coords[held], scores[held] = refine(pred[held], side[held], quality[held], model)
        models.append(model)
    check(np.isfinite(coords).all() and np.isfinite(scores).all(), 'Missing holdouts')
    return models, coords, scores


def variant(tag, frames, coords, scores):
    rows, start = [], 0
    for frame in frames:
        output = []
        for j, p in enumerate(frame['pred'], start):
            c = p[1:5] if tag == 'G02-B' else coords[j].tolist()
            s = p[5] if tag == 'G02-A' else float(scores[j])
            output.append([p[0], *c, s])
        start += len(output)
        output.sort(key=lambda b: -b[5])
        rows.append(dict(name=frame['name'], pred=output))
    check(start == len(coords) == len(scores), 'Candidate count mismatch')
    return rows


def run_fold(run, fold, workers):
    import dual_validate as dv
    import v2_entry as v
    from v2_run import read, dump, event
    from t12_views import save_records

    dest = run / f'fold{fold}'
    dest.mkdir()
    path = v.HERE / 'dual_runs' / SOURCES[fold]
    ds, train, full = (v.prepared(fold, split) for split in ('val', 'train', 'full'))
    scenes = [ds.info[n]['scene_group'] for n in ds.names]
    check(set(scenes).isdisjoint(train.info[n]['scene_group'] for n in train.names)
          and set(ds.names).isdisjoint(train.names), 'Detector training scene overlap')
    parts = grouped_split(scenes)
    split = [dict(name=n, scene=s, group=int(g)) for n, s, g in zip(ds.names, scenes, parts)]
    dump(dest / 'split.json', split)
    meta = read(path / 'T10-C.json')
    inputs = {}
    for tag, sha in zip(('T10-C', *VIEW_KEYS), PINNED[fold]):
        directory = path / 'T08' if fold == 2 and tag != 'T10-C' else path
        fn = directory / (tag + '.json.gz')
        check(v.sha(fn) == sha, 'Snapshot mismatch: ' + tag)
        with gzip.open(fn, 'rt') as f:
            inputs[tag] = json.load(f)
        check([r['name'] for r in inputs[tag]] == ds.names, 'Wrong frame roster: ' + tag)
    frames = inputs['T10-C']
    base = dv.score_predictions(frames, fold)
    expected = meta['scores']
    for key in ('predictions_sha256', 'v2_labels_sha256', 'official_labels_sha256'):
        check(base['dual'][key] == expected['dual'][key], 'Baseline hash drift')
    check(base['map'] == expected['map'] and base['dual']['v2']['map'] ==
          expected['dual']['v2']['map'], 'Baseline score drift')
    dump(dest / 'T10-C.json', dict(scores=base, source=SOURCES[fold], snapshot=meta['snapshot']))
    event(run, 'baseline_verified', fold=fold, images=len(frames), scenes=len(set(scenes)),
          official=base['map'], v2=base['dual']['v2']['map'])
    indices = {n: i for i, n in enumerate(full.names)}

    def extract(i):
        name = ds.names[i]
        # Only these validation IDs can enter. The full loader returns v2 labels, with
        # unaugmented native images, whereas the standard val loader returns raw labels.
        item = full.get(indices[name], width=None, augment_seed=None, weak_depth=0.)
        check(item['image_id'] == name and item['channels'] == v.CHANNELS, 'Loader mismatch')
        pred, bad, extra = _predictions(frames[i]['pred'])
        check(not bad and not extra and pred.tolist() == frames[i]['pred'], 'Candidate order drift')
        views = [inputs[k][i]['pred'] for k in VIEW_KEYS]
        return (pred, *features(item['image'], pred, views), *targets(pred, item['labels']))

    data = []
    with ThreadPoolExecutor(workers) as pool:
        for i, sample in enumerate(pool.map(extract, range(len(frames))), 1):
            data.append(sample)
            if i % 100 == 0 or i == len(frames):
                event(run, 'features', fold=fold, images=i, total=len(frames))
    models, coords, scores = crossfit(scenes, parts, data)
    dump(dest / 'models.json', models)
    del data
    out = {}
    for tag in ('T10-C', *TAGS):
        if tag == 'T10-C':
            result = base
        else:
            rows = variant(tag, frames, coords, scores)
            result = dv.score_predictions(rows, fold)
            check([c['pred'] for c in result['per_class']] ==
                  [c['pred'] for c in base['per_class']], 'Class count changed')
            snap = save_records(dest, tag, rows)
            dump(dest / (tag + '.json'), dict(scores=result, snapshot=snap))
        info = {}
        for label, score, control in [('official', result, base),
                                      ('v2', result['dual']['v2'], base['dual']['v2'])]:
            info[label] = {key: score[key] for key in ('map', 'ap50', 'ap75')}
            info[label]['delta_pp'] = {k: 100 * (score[k] - control[k]) for k in dv.KEYS}
            info[label]['class_delta_pp'] = {
                a['name']: 100 * (a['ap'] - b['ap'])
                for a, b in zip(score['per_class'], control['per_class'])}
        out[tag] = info
        event(run, 'scored', fold=fold, variant=tag, official=info['official']['map'],
              v2=info['v2']['map'])
    dump(dest / 'summary.json', out)
    return out


def self_test():
    """Small CPU check, including a counterfactual change to every held scene's labels."""
    rng = np.random.default_rng(219)
    scenes = ['s' + str(i // 2) for i in range(30)]
    groups = grouped_split(scenes)
    check(np.array_equal(groups, grouped_split(scenes[::-1])[::-1]), 'Split instability')
    data, frames = [], []
    for i in range(len(scenes)):
        image = rng.random((48, 80, 7), dtype=np.float32)
        image[..., 5:] = 0
        p = np.array([[0, .23, .24, .17, .22, .85], [0, .24, .24, .17, .22, .8],
                      [1, .92, .94, .16, .12, .70], [2, .50, .50, .04, .05, .01]])
        gt = p[[0, 2], :5].copy()
        gt[0, 1] += rng.uniform(-.012, .012)
        x = features(image, p, [p, p, [], p])
        y = targets(p, gt)
        check(np.isfinite(y[0][:, 0]).tolist() == [True, False, True, False],
              'Duplicate assignment or uncovered GT')
        data.append((p, *x, *y))
        frames.append(dict(name=str(i), pred=p.tolist()))
    m, c, s = crossfit(scenes, groups, data)
    altered = [(*item[:3], *targets(item[0], np.empty((0, 5)))) if g == 0 else item
               for g, item in zip(groups, data)]
    m2, c2, s2 = crossfit(scenes, groups, altered)
    ix = np.repeat(groups == 0, 4)
    check(m[0] == m2[0] and np.array_equal(c[ix], c2[ix]) and np.array_equal(s[ix], s2[ix]),
          'Held-out labels leaked into model or predictions')
    for tag in TAGS:
        for src, dst in zip(frames, variant(tag, frames, c, s)):
            _, bad, excess = _predictions(dst['pred'])
            check(not bad and not excess and len(dst['pred']) == len(src['pred']), 'Bad output')
            if tag == 'G02-A':
                check([p[5] for p in dst['pred']] == [p[5] for p in src['pred']], 'Score changed')
            if tag == 'G02-B':
                check(sorted(p[:5] for p in dst['pred']) == sorted(p[:5] for p in src['pred']),
                      'Coordinates changed')
    print('G02 CPU self-test passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id')
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2, 3))
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    check(re.fullmatch(r'g02_[a-z0-9_]{1,60}', args.id or ''), 'Invalid G02 job ID')
    import cv2
    import v2_entry as v
    from v2_run import event, dump, now

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    v.torch.set_num_threads(1)
    run = v.HERE / 'dual_runs' / args.id
    run.mkdir()
    started = time.monotonic()
    try:
        files = ('g02_cpu.py', 'v2_entry.py', 'v2_run.py', 'dual_validate.py', 'v2_metrics.py',
                 't12_views.py', 'v2_validate.py')
        plan = dict(job=args.id, started=now(), workers=args.workers, device='cpu',
                    protocol=__doc__, inputs=SOURCES, snapshots=PINNED,
                    snapshot_order=['T10-C', *VIEW_KEYS], config=CONFIG,
                    code_sha256={k: v.sha(v.HERE / k) for k in files},
                    source_sha256=v.SOURCE_HASH, v2_sha256=v.INPUT_HASH,
                    variants=dict(zip(TAGS, ['coordinates only', 'scores only', 'both'])),
                    numpy=np.__version__, opencv=cv2.__version__)
        dump(run / 'plan.json', plan)
        event(run, 'started', workers=args.workers)
        results = {}
        for fold in SOURCES:
            results[str(fold)] = run_fold(run, fold, args.workers)
            dump(run / 'summary.json', dict(plan=plan, folds=results, complete=False))
        seconds = time.monotonic() - started
        dump(run / 'summary.json', dict(plan=plan, folds=results, finished=now(),
                                        seconds=seconds, complete=True))
        event(run, 'completed', seconds=seconds)
    except BaseException as exc:
        event(run, 'failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
