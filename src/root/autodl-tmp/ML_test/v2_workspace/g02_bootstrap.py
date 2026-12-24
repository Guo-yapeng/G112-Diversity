"""Paired scene bootstrap on frozen G02 out-of-fold predictions, no refit or tuning."""
import argparse
import os
import re
import time

if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='2')

import numpy as np
import v2_metrics as met
from g02_cpu import SOURCES, TAGS, check

SEED = 20261218
REPS = 400
BASE = 'T10-C'


def design(scenes, labels):
    """Same scene multiplicities for every arm and both label references."""
    ids = {s: i for i, s in enumerate(sorted(set(scenes.values())))}
    g = len(ids)
    rng = np.random.default_rng(SEED)
    counts = {}
    for lab, truth in labels.items():
        matrix = np.zeros((len(met.CLASSES), g), dtype=np.int64)
        for name, boxes in truth.items():
            for b in boxes:
                matrix[int(b[0]), ids[scenes[name]]] += 1
        counts[lab] = matrix
    samples = np.stack([np.bincount(x, minlength=g) for x in rng.integers(0, g, (REPS, g))])
    # Additional leave-one-scene-out sensitivity computed without refitting.
    omit = np.ones((g, g), dtype=np.int64) - np.eye(g, dtype=np.int64)

    def valid(rows):
        return np.logical_and.reduce([(rows @ mat.T > 0).all(axis=1) for mat in counts.values()])

    keep = valid(omit)
    samples = samples[valid(samples)]
    check(len(samples) > 250 and keep.any(), 'Too few samples with all classes present')
    weights = np.vstack((np.ones(g, dtype=np.int64), samples, omit[keep]))
    totals = {k: (weights @ m.T).T.copy() for k, m in counts.items()}
    return ids, weights, totals, len(samples), np.array(sorted(ids))[keep]


def collect(frames, scenes, ids, labels):
    chunks = {k: [[] for _ in met.CLASSES] for k in labels}
    for f in frames:
        p, bad, excess = met._predictions(f['pred'])
        check(not bad and not excess, 'Invalid prediction archive')
        name = f['name']
        gt = {k: np.asarray(truth[name]).reshape(-1, 5) for k, truth in labels.items()}
        for c in np.unique(p[:, 0].astype(int)):
            a = p[p[:, 0] == c]
            members = np.full(len(a), ids[scenes[name]], dtype=np.int64)
            for k, y in gt.items():
                chunks[k][c].append((members, a[:, 5], met._match(a, y[y[:, 0] == c])))
    for classes in chunks.values():
        for parts in classes:
            if not parts:
                parts.append((np.empty(0, int), np.empty(0), np.empty((0, len(met.IOU)), bool)))
    return chunks


def contrast(delta, n, omitted):
    """AP in percentage points. Intervals are conditional on archived fitted predictions."""
    result = {}
    for scope, subset in [('all', range(12)), ('weak4', (4, 7, 8, 9)),
                          ('without_ball_tricycle', [i for i in range(11) if i != 7])]:
        d = delta[:, list(subset)].mean(axis=1)
        sampled = d[1:n+1]
        leave = d[n+1:]
        check(len(leave) == len(omitted) and np.isfinite(d).all(), 'Invalid contrast')
        result[scope] = dict(delta_pp=float(d[0]), lo_pp=float(np.quantile(sampled, .025)),
                             hi_pp=float(np.quantile(sampled, .975)),
                             positive_fraction=float(np.mean(sampled > 0)),
                             leave_one=dict(min_pp=float(leave.min()), max_pp=float(leave.max()),
                                            min_scene=str(omitted[leave.argmin()]),
                                            max_scene=str(omitted[leave.argmax()]),
                                            positive=int((leave > 0).sum())))
    return result


def bootstrap(run, fold, tags, summary):
    import dual_validate as dv
    import t12_stats as paired
    import v2_entry as v
    from t12_eval import labels, load_predictions
    from v2_run import now, read

    ds = v.prepared(fold, 'val')
    truth = labels(ds)
    scenes = {n: ds.info[n]['scene_group'] for n in ds.names}
    ids, weights, totals, n, omitted = design(scenes, truth)
    out = dict(scenes=len(ids), valid=n, valid_leave_one=len(omitted),
               weights_sha256=dv.digest(weights.tolist()), comparisons={}, sources={})
    dest = run / f'fold{fold}'
    splits = read(dest / 'split.json')
    models = read(dest / 'models.json')
    check([row['name'] for row in splits] == ds.names, 'Wrong split roster')
    for item in splits:
        s = scenes[item['name']]
        m = models[item['group']]
        check(item['scene'] == s and s in m['held_scenes'] and s not in m['fit_scenes'],
              'Holdout scene leakage')
    baseline = {}
    for tag in (BASE, *tags):
        meta = read(dest / (tag + '.json'))
        directory = v.HERE / 'dual_runs' / SOURCES[fold] if tag == BASE else dest
        frames = load_predictions(directory, meta)
        check([f['name'] for f in frames] == ds.names, 'Reordered or missing images')
        chunks = collect(frames, scenes, ids, truth)
        out['sources'][tag] = meta['snapshot']['sha256']
        for lab, parts in chunks.items():
            scores = meta['scores']
            check(dv.digest(truth[lab].items()) == scores['dual'][lab + '_labels_sha256'],
                  'Label revision mismatch')
            ref = scores if lab == 'official' else scores['dual']['v2']
            # t12_stats checks full mAP, AP50, AP75 and three exact repeated-row samples.
            matrix = paired.scores(parts, ref, weights, totals[lab], test=True)
            check(abs(matrix[0].mean() - summary[tag][lab]['map'] * 100) < 1e-10,
                  'Recorded mAP mismatch')
            if tag == BASE:
                baseline[lab] = matrix
            else:
                info = contrast(matrix - baseline[lab], n, omitted)
                out['comparisons'].setdefault(tag, {})[lab] = info
                print(now(), fold, tag, lab, info['all'], flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    parser.add_argument('--all', action='store_true', help='Also assess the coordinates-only arm')
    args = parser.parse_args()
    check(re.fullmatch(r'g02_[a-z0-9_]{1,60}', args.id), 'Invalid G02 job ID')
    import v2_entry as v
    from v2_run import now, read, dump

    run = v.HERE / 'dual_runs' / args.id
    output = run / ('bootstrap_all.json' if args.all else 'bootstrap.json')
    check(not output.exists(), 'Bootstrap already archived')
    summary = read(run / 'summary.json')
    check(summary['complete'] and read(run / 'status.json')['event'] == 'completed',
          'G02 job incomplete')
    check(all(v.sha(v.HERE / name) == digest for name, digest in
              summary['plan']['code_sha256'].items()), 'G02 sources changed')
    start = time.monotonic()
    tags = TAGS if args.all else TAGS[1:]
    report = dict(protocol=__doc__, seed=SEED, trials=REPS, variants=tags, started=now(),
                  summary_sha256=v.sha(run / 'summary.json'), folds={},
                  code={k: v.sha(v.HERE / k)
                        for k in ('g02_bootstrap.py', 't12_eval.py', 't12_stats.py')})
    for fold in SOURCES:
        report['folds'][str(fold)] = bootstrap(run, fold, tags, summary['folds'][str(fold)])
    report.update(finished=now(), seconds=time.monotonic() - start)
    dump(output, report)
    print('Paired diagnostics complete', output, report['seconds'], flush=True)


if __name__ == '__main__':
    main()
