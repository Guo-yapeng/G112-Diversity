"""Default scorer for new v2 runs. One set of predictions, two fixed label sources."""
import hashlib
import json
from pathlib import Path

import numpy as np

import v2_entry as v
from v2_entry import require
from v2_metrics import evaluate
from v2_validate import METRIC, official, validate as _infer_official

PROTOCOL = 'dual-v2-1'
KEYS = ('map', 'ap50', 'ap75')


def digest(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
        h.update(b'\n')
    return h.hexdigest()


def predictions(records):
    return [dict(name=r['name'], pred=r['pred']) for r in records]


def _score(records, base, limit, known=None, metric=METRIC):
    names = base.names[:limit]
    require(base.out == v.V2 and base.split == 'val' and names, 'Expected a v2 validation fold')
    require([r['name'] for r in records] == names, 'Missing, duplicate or out-of-order frame')
    folds = {int(base.info[n]['val_fold']) for n in names}
    require(len(folds) == 1, 'Mixed validation folds')
    fold = folds.pop()
    require(names == v.prepared(fold, 'val').names[:limit], 'Not the canonical split')
    pred_hash = digest(predictions(records))
    raw, clean = [], []
    for r in records:
        name = r['name']
        ref = official(name).tolist() if known is None else r['gt']
        path = v.V2 / 'labels' / Path(name).with_suffix('.txt')
        gt = np.loadtxt(path, encoding='utf-8-sig', dtype=np.float64, ndmin=2).reshape(-1, 5)
        meta = base.info[name]
        require(len(ref) == int(meta['raw_boxes']) and len(gt) == int(meta['output_boxes']),
                'Unexpected label count for ' + name)
        require(np.isfinite(gt).all() and (gt[:, 3:] > 0).all(), 'Invalid v2 boxes')
        raw.append(dict(name=name, gt=ref, pred=r['pred']))
        clean.append(dict(name=name, gt=gt.tolist(), pred=r['pred']))
    primary = dict(known) if known is not None else evaluate(raw)
    secondary = evaluate(clean)
    for score in (primary, secondary):
        score.update(metric=metric, complete_fold=limit is None)
        require(score['images'] == len(names) and score['invalid_pred'] == score['truncated_pred'] == 0,
                'Invalid results or more than 100 predictions per image')
        if limit is None:
            require(all(c['gt'] for c in score['per_class']), 'Incomplete class coverage')
    require(digest(predictions(clean)) == pred_hash == digest(predictions(raw)), 'Changed predictions')
    for x, y in zip(primary['per_class'], secondary['per_class']):
        require((x['id'], x['pred']) == (y['id'], y['pred']), 'Class or prediction mismatch')
    # Preserve the official score at the top level for existing callbacks and EMA selection.
    primary['dual'] = dict(
        protocol=PROTOCOL, primary='official', secondary='v2', fold=fold,
        names_sha256=digest(names), predictions_sha256=pred_hash,
        official_labels_sha256=digest((r['name'], r['gt']) for r in raw),
        v2_labels_sha256=digest((r['name'], r['gt']) for r in clean),
        v2=secondary, delta_pp={k: (secondary[k] - primary[k]) * 100 for k in KEYS},
    )
    return primary


def score_predictions(records, fold, *, metric=METRIC):
    """Score final, ordered per-image detections, including fused views. Ignore supplied GT."""
    return _score(list(records), v.prepared(fold, 'val'), None, metric=metric)


def validate(model, mode, loader, on_batch=None, limit=None, keep_records=False):
    """Same API as the original validator, additionally returns scores['dual']['v2']."""
    known, records = _infer_official(model, mode, loader, on_batch, limit, keep_records=True)
    result = _score(records, loader.dataset.data, limit, known)
    return (result, records) if keep_records else result
