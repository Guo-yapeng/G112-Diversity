"""G21. Validation-only localization diagnostic on original detector candidates.

The oracle can choose one REAL box from an anchor's matched set. It never copies
a GT coordinate into a predicted box. Selection uses GT and is not deployable.
Only aggregate metrics are saved. Import load_fold / matches for label-free
candidate assembly, never choose() for fitting or inference.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from t12_fusion import _pairs
import v2_metrics as met

THRESHOLD = .60
KEYS = ('native', 'flip', 'small', 'large')
STAGES = (('G01', tuple('G01_'+k for k in KEYS)),
          ('T08', tuple('T08_'+k for k in KEYS)),
          ('tiles', ('T08_tiles',)),
          ('G03', ('G03_12', 'G03_08')),
          ('X36', ('X36',)))
HERE = Path(__file__).resolve().parent
ROOT = HERE/'dual_runs'
REFERENCE = ROOT/'g17_g19_v2_1218_a'
XROOT = Path(os.environ.get('WORKX', '/root/v2_g20_1218_a'))/'review45'


def matches(a, b, threshold=THRESHOLD):
    """Greedy 1:1 association in a single image with a single source, no GT."""
    a = np.asarray(a, dtype=float).reshape(-1, 6)
    b = np.asarray(b, dtype=float).reshape(-1, 6)
    return _pairs(a, b, threshold)


def reference(k):
    from v2_entry import sha
    from v2_run import read
    assert k in (0, 2)
    assert sha(REFERENCE/'summary.json') == read(REFERENCE/'status.json')['sha256']
    meta = read(REFERENCE/'summary.json')
    folder = REFERENCE/f'f{k}'
    assert sha(folder/'summary.json') == meta['folds'][str(k)]
    return folder, read(folder/'summary.json')['arms']


def load_fold(k, include_x=False):
    """Return (val dataset, anchors, sources), all lists in ds.names order.

    Anchors: Direct12, G17. Sources: ordered G01/T08 single views,
    projected T08 tiles (empty list for JPEGs), FRCNN epochs 12 and 8,
    optionally G20 X36 on Fold 0 only. No GT enters association.
    """
    import dual_validate as dv
    import t09
    import v2_entry as v
    from t12_eval import load_predictions
    from v2_run import read
    ds = v.prepared(k, 'val')
    tr = v.prepared(k, 'train')
    assert k in (0, 2) and ds.split == 'val' and len(ds.names) == {0:667, 2:666}[k]
    assert {ds.info[n]['scene_group'] for n in ds.names}.isdisjoint(
        tr.info[n]['scene_group'] for n in tr.names)

    def take(folder, item):
        assert item['scores']['dual']['fold'] == k
        rows = load_predictions(folder, item)
        assert [r['name'] for r in rows] == ds.names
        return rows

    folder, meta = reference(k)
    anchors = {key:take(folder, meta[key]) for key in ('Direct12', 'G17')}
    assert all(len(r['pred']) == 100 for rows in anchors.values() for r in rows)
    if k == 0:
        g = ROOT/'g01_v2_f0_1218_a/comparison'
        t = ROOT/'t08_t10_s03_v2_f0_1217_b/T10'
        d = ROOT/'g03_frcnn_f0_v2_1218_a'
        assert v.sha(g/'summary.json') == '064a086633f5b9d5c830893380cf87ab691cfb97b0dddd58bd043653f551529e'
        assert v.sha(d/'summary.json') == '183aab2a94fede58984945ae40aa0f0fc06bdb1d9e1dbf92e3ef4d5099543336'
        ga = read(g/'summary.json')
        assert v.sha(t/'summary.json') == ga['control_sha256']
        ta = read(t/'summary.json')
        gv, tv, tiles = ga['views'], ta['views'], ta['tiles']
    else:
        r = ROOT/'g04_f2_v2_1218_a'
        t = ROOT/'t11_f2_v2_1217_a/partial25b/T11/T08'
        d = r/'detector'
        ga = read(r/'views/summary.json')
        assert ga['fold'] == 2 and ga['control']['reproduced']
        assert ga['control']['t08'] == v.sha(t/'views.json')
        assert ga['control']['tiles'] == v.sha(t/'tiles.json')
        g = r/'views'/ga['relative']
        assert (r/'views') in g.resolve().parents
        gv, tv, tiles = ga['views'], read(t/'views.json'), read(t/'tiles.json')
    out = {}
    for tag, path, items in [('G01', g, gv), ('T08', t, tv)]:
        for view in KEYS:
            out[tag+'_'+view] = take(path, items[view])
    # replay_tiles() in the Fold 0 library has a fixed Fold 0 roster.
    # Verify the same snapshot and projection against this fold's own roster.
    boxes = t09.projected(t09.raw_tiles(t, tiles))
    assert dv.digest(list(boxes.items())) == tiles['projected']
    assert set(boxes) == {name for name in ds.names if name.lower().endswith('.png')}
    out['T08_tiles'] = [dict(name=n, pred=boxes.get(n, [])) for n in ds.names]
    for ep in (12, 8):
        item = read(d/f'epoch_{ep:03}.json')
        out[f'G03_{ep:02d}'] = take(d, dict(snapshot=item['snapshot'], scores=item['validation']))
    if k == 0 and include_x:
        assert v.sha(XROOT/'summary.json') == read(XROOT/'status.json')['sha256']
        assert v.sha(XROOT/'X36.json') == read(XROOT/'summary.json')['snapshots']['X36']
        out['X36'] = take(XROOT, read(XROOT/'X36.json'))
    return ds, anchors, out


def options(base, peers):
    """Dense array [anchor, 1+sources, 6] with zero-score original-box fallback."""
    items = np.repeat(base[:, None, :], len(peers)+1, axis=1)
    items[:, 1:, 5] = 0
    present = np.zeros(items.shape[:2], bool)
    present[:, 0] = True
    for index, rows in enumerate(peers, 1):
        b = np.asarray(rows, float).reshape(-1, 6)
        i, j = matches(base, b)
        items[i, index] = b[j]
        present[i, index] = True
    return items, present


def overlap(candidates, gt):
    a = candidates[:, :, None, 1:5]
    b = gt[None, None, :, 1:5]
    low = np.maximum(a[..., :2]-a[..., 2:]/2, b[..., :2]-b[..., 2:]/2)
    high = np.minimum(a[..., :2]+a[..., 2:]/2, b[..., :2]+b[..., 2:]/2)
    inter = np.maximum(0., high-low).prod(axis=-1)
    union = a[..., 2:].prod(axis=-1)+b[..., 2:].prod(axis=-1)-inter
    ov = np.divide(inter, union, out=np.zeros_like(inter), where=union>0)
    return ov * (candidates[:, :, None, 0] == gt[None, None, :, 0])


def choose(candidates, ov, stop):
    """GT-assisted greedy localization, measured with the real evaluator.

    A high-ranked anchor claims the remaining same-class GT with highest
    achievable IoU, provided it can reach 0.50. Each GT can be claimed once.
    Among choices reaching the same number of IoU cuts, retain the earliest
    source (original first). Multi-object conflicts make this a diagnostic,
    not a mathematical upper bound.
    """
    p = candidates[:, 0].copy()
    if not ov.shape[2]:
        return p, 0
    best = ov[:, :stop].max(axis=1)
    changed = 0
    for i in np.flatnonzero(best.max(axis=1) >= .50):
        j = len(best[i])-1-best[i, ::-1].argmax()
        if best[i, j] < .50:
            continue
        count = np.searchsorted(met.IOU, ov[i, :stop, j], side='right')
        s = count.argmax()
        if s:
            p[i, 1:5] = candidates[i, s, 1:5]
            changed += 1
        best[:, j] = 0
    return p, changed


def compact(score):
    assert score['invalid_pred'] == score['truncated_pred'] == 0
    assert score['pred'] == 100*score['images']
    out = {key:round(100*score[key], 6) for key in ('map', 'ap50', 'ap75')}
    for key in ('ap', 'ap75'):
        out['class_'+key] = [round(r[key]*100, 4) for r in score['per_class']]
    return out


def hits75(p, g):
    from t06_hits import _assign
    hits = np.zeros(len(g), bool)
    for c in np.unique(g[:, 0]):
        keep = g[:, 0] == c
        hits[keep] = _assign(p[p[:, 0] == c], g[keep])[:, 1] >= 0
    return hits


def diagnose(rows, sources, labs, known):
    # Use each truth independently. A truth-assisted choice for one label set
    # must never be reused as a supposedly independent prediction on the other.
    tags = [k for k, keys in STAGES if keys[0] in sources]
    sizes = np.cumsum([1]+[len(keys) for k, keys in STAGES if k in tags]).tolist()
    assert list(sources) == [key for k, keys in STAGES if k in tags for key in keys]
    stages = dict(zip(['base']+tags, sizes, strict=True))
    records = {label:{s:[] for s in stages} for label in labs}
    changes = {label:{s:np.zeros(5, np.int64) for s in stages} for label in labs}
    for i, row in enumerate(rows):
        n = row['name']
        p = np.asarray(row['pred'], dtype=float)
        assert p.shape == (100, 6) and np.all(np.diff(p[:, 5]) <= 0)
        assert all(v[i]['name'] == n for v in sources.values())
        items, _ = options(p, [v[i]['pred'] for v in sources.values()])
        for label, truth in labs.items():
            g = np.asarray(truth[n], dtype=float).reshape(-1, 5)
            ov = overlap(items, g)
            small = (g[:, 3]*1024)*(g[:, 4]*576) < 32**2
            base = hits75(p, g)
            for key, stop in stages.items():
                alt, swaps = (p, 0) if stop == 1 else choose(items, ov, stop)
                assert np.array_equal(alt[:, [0,5]], p[:, [0,5]])
                detected = base if stop == 1 else hits75(alt, g)
                gain, loss = detected & ~base, base & ~detected
                changes[label][key] += (swaps, gain.sum(), loss.sum(), (gain&small).sum(), (loss&small).sum())
                records[label][key].append(dict(name=n, pred=alt, gt=g))

    out = {}
    for label, groups in records.items():
        expected = known if label == 'official' else known['dual']['v2']
        assert met.evaluate(groups['base'])['per_class'] == expected['per_class']
        ref = compact(expected)
        prior = ref
        out[label] = {}
        for tag, values in groups.items():
            score = ref.copy() if tag == 'base' else compact(met.evaluate(values))
            rel = {k+'_pp':round(score[k]-ref[k], 6) for k in ('map','ap75')}
            rel['increment_pp'] = round(score['map']-prior['map'], 6)
            rel['without_ball_tricycle_pp'] = round(float(np.mean([
                score['class_ap'][j]-ref['class_ap'][j] for j in range(11) if j != 7])), 5)
            rel.update(zip(('swaps','gained75','lost75','small_gained75','small_lost75'),
                           changes[label][tag].tolist(), strict=True))
            out[label][tag] = dict(score, **rel)
            prior = score
    return out


def self_test():
    base = np.array([[0,.45,.3,.2,.2,.8], [0,.43,.3,.2,.2,.4], [1,.45,.3,.2,.2,.1]])
    given = base.copy()
    gt = np.array([[0,.50,.3,.20,.20]])
    peer = [[0,.49,.3,.2,.2,.1], [2,.45,.3,.2,.2,1.]]
    mat, present = options(base, [peer, [], [base[0].tolist()]])
    assert present[:, 1].tolist() == [True, False, False] and not present[:, 2].any()
    ov = overlap(mat, gt)
    final, n = choose(mat, ov, 4)
    assert n == 1 and final[0, 1] == .49 and final[0, 1] != gt[0, 1]
    assert np.array_equal(base, given) and np.array_equal(final[:, [0, 5]], base[:, [0, 5]])
    assert np.array_equal(final[1:], base[1:])
    assert choose(mat, ov[:, :, :0], 4)[1] == 0 and choose(mat, ov, 1)[1] == 0
    # Original stays when a slightly better view crosses no AP threshold.
    close = base[:1].copy()
    close[:, 1] = .451
    mat, _ = options(base[:1], [close])
    assert choose(mat, overlap(mat, gt), 2)[1] == 0
    # Do not spend two improved boxes on one target.
    mat, _ = options(base[:2], [[[0,.48,.3,.2,.2,.8], [0,.47,.3,.2,.2,.7]]])
    assert choose(mat, overlap(mat, gt), 2)[1] == 1


def run(out, include_x):
    import torch
    import dual_validate as dv
    from t12_eval import labels
    from v2_entry import sha, INPUT_HASH
    from v2_run import now, dump, event
    os.umask(0o077)
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    out.mkdir(mode=0o700)
    plan = dict(started=now(), labels=['official','v2'], classes=met.CLASSES,
                v2=INPUT_HASH, script=sha(Path(__file__).resolve()), threshold=THRESHOLD,
                test=False, fits=False, include_x=include_x, cumulative=STAGES,
                method='greedy one-to-one AP-cut gain, per-label oracle, original preferred on ties',
                unit='percentage points', references=sha(REFERENCE/'summary.json'))
    dump(out/'plan.json', plan)
    event(out,'start')
    report = dict(plan=plan, folds={})
    scenes = set()
    for k in (0, 2):
        ds, anchors, sources = load_fold(k, include_x)
        labs = labels(ds)
        _, meta = reference(k)
        groups = {ds.info[n]['scene_group'] for n in ds.names}
        assert groups.isdisjoint(scenes)
        scenes.update(groups)
        item = dict(images=len(ds.names), scenes=len(groups), arms={},
                    sources={name:dv.digest(values) for name,values in sources.items()})
        event(out, 'loaded', fold=k, images=len(ds.names))
        for name, rows in anchors.items():
            known = meta[name]['scores']
            assert all(dv.digest(t.items()) == known['dual'][lab+'_labels_sha256'] for lab,t in labs.items())
            result = diagnose(rows, sources, labs, known)
            item['arms'][name] = result
            event(out, 'diagnosed', fold=k, anchor=name,
                  map_pp={tag:s['map_pp'] for tag,s in result['official'].items()})
        dump(out/f'fold{k}.json', item)
        report['folds'][str(k)] = item
        del ds, anchors, sources, labs
    report['finished'] = now()
    dump(out/'summary.json', report)
    event(out, 'complete', sha256=sha(out/'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--x36', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT/'g21_oracle_v2_1218_a')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions required')
    self_test()
    if args.self_test:
        print('G21 self-test passed')
    else:
        run(args.out.resolve(), args.x36)
