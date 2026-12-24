"""T05. Paired single-view and fixed post-processing comparisons on a new EMA.

The T03/T04 winner is frozen before computing these scores. Prefixes B/C/D
correspond to horizontal flip, three scales and four views, respectively.
"""
import argparse
import gc
import os
import re
import time

import numpy as np

from t12_fusion import _pairs, _view, fuse, self_test as fusion_test


THRESHOLD = 0.60
WEAK = frozenset((4, 7, 8, 9))
VARIANTS = {
    'T05-A': ('single', ['native']),
    'T05-B': ('coords', ['native', 'flip']),
    'T05-B-W': ('weak4', ['native', 'flip']),
    'T05-C-box': ('coords', ['native', 'small', 'large']),
    'T05-C': ('weak4', ['native', 'small', 'large']),
    'T05-D-box': ('coords', ['native', 'flip', 'small', 'large']),
    'T05-D': ('weak4', ['native', 'flip', 'small', 'large']),
}


def _ordered(views, mode):
    """Extend the T12 ordered matches to four views. Truncate only at the end."""
    base = _view(views[0])
    clusters = base.copy()
    count = np.ones(len(base), dtype=np.int64)
    for rows in views[1:]:
        other = _view(rows)
        i, j = _pairs(clusters, other, THRESHOLD)
        if len(i):
            count[i] += 1
            total = clusters[i, 5] + other[j, 5]
            ratio = np.divide(other[j, 5], total, out=1. / count[i], where=total > 0)
            box = clusters[i, 1:5]
            box += (other[j, 1:5] - box) * ratio[:, None]
            half = box[:, 2:] / 2
            box[:, :2] = np.clip(box[:, :2], half, 1 - half)
            clusters[i, 1:5] = box
            clusters[i, 5] = total
        if mode == 'joint' and len(j) < len(other):
            keep = np.ones(len(other), dtype=bool)
            keep[j] = False
            clusters = np.concatenate((clusters, other[keep]))
            count = np.concatenate((count, np.ones(keep.sum(), dtype=np.int64)))
    if mode == 'coords':
        clusters[:, 5] = base[:, 5]
    elif mode == 'joint':
        clusters[:, 5] /= len(views)
        clusters = clusters[np.argsort(-clusters[:, 5], kind='stable')[:100]]
    else:
        raise ValueError('Unknown ordered fusion mode')
    return [[int(c), x, y, w, h, s] for c, x, y, w, h, s in clusters.tolist()]


def _combine(views, mode):
    def combine(parts, method):
        if len(parts) == 4:
            return _ordered(parts, method)
        return fuse(parts, mode=method, threshold=THRESHOLD)

    if mode == 'coords':
        result = combine(views, 'coords')
        if [(b[0], b[5]) for b in result] != [(b[0], b[5]) for b in views[0]]:
            raise ValueError('Anchor classes or scores changed')
        return result
    if mode != 'weak4':
        raise ValueError('Unknown T05 fusion mode')
    combined = []
    for weak, method in [(False, 'coords'), (True, 'joint')]:
        subset = [[b for b in view if (b[0] in WEAK) == weak] for view in views]
        combined.extend(combine(subset, method))
    return sorted(combined, key=lambda b: -b[5])[:100]


def merge_views(preds, keys, mode):
    """Return ordered [{name, pred}, ...] using predictions in native coordinates."""
    if mode == 'single' and len(keys) == 1:
        return preds[keys[0]]
    if not 2 <= len(keys) <= 4 or len(set(keys)) != len(keys) or keys[0] != 'native':
        raise ValueError('Expected unique views starting with native')
    merged = []
    for frames in zip(*(preds[key] for key in keys), strict=True):
        if len({r['name'] for r in frames}) != 1:
            raise ValueError('Different view rosters')
        boxes = _combine([r['pred'] for r in frames], mode)
        if any(a[5] < b[5] for a, b in zip(boxes, boxes[1:])):
            raise ValueError('Unsorted scores')
        merged.append(dict(name=frames[0]['name'], pred=boxes))
    return merged


def self_test():
    fusion_test()
    a, b = [0, .5, .5, .5, .5, .75], [7, .375, .5, .5, .5, .25]
    c = [7, .5, .5, .5, .5, .75]
    for mode in ('coords', 'joint'):
        for parts in ([[a, b], [c]], [[a, b], [], [c, a]]):
            if _ordered(parts, mode) != fuse(parts, mode=mode, threshold=THRESHOLD):
                raise RuntimeError('T12 parity failure')
    if (_combine([[a, b], [c], [], []], 'weak4') != [a, [7, .46875, .5, .5, .5, .25]]
            or _combine([[], [], [], [c]], 'weak4') != [[*c[:5], .1875]]
            or _combine([[], [a], [a], [a]], 'coords') != []
            or len(_combine([[a]*100, [b]*100, [], []], 'weak4')) != 100):
        raise RuntimeError('Four-view weighting or truncation failure')


def _selected(root, ref):
    """Check both completed runs and independently confirm the official-score selection."""
    import v2_entry as v
    from v2_entry import require
    from v2_run import identity, read
    from t12_eval import load_predictions
    from t12_views import SOURCE, WEIGHT, check_scores

    status = read(root/'status.json')
    selection = read(root/'selection.json')
    winner = selection['winner']
    require(status['event'] == 'completed' and status['winner'] == winner
            and status['sha256'] == v.sha(root/'selection.json'), 'Unverified selection')
    seal = read(root/'sources.json')
    require(all(v.sha(v.HERE/n) == h for n, h in seal.items()), 'Trainer sources changed')
    plan = read(root/'plan.json')
    require(plan['source'] == read(SOURCE/'best.json') and plan['job'] == root.name
            and plan['roster_sha256'] == v.sha(root/'roster.json') == v.sha(SOURCE/'roster.json'),
            'Wrong training source or roster')
    checks = {}
    for arm in ('T03', 'T04'):
        run = root/arm
        cfg = read(run/'config.json')
        complete = read(run/'complete.json')
        result = read(run/'recheck.json')
        require(cfg == plan['configs'][arm] and cfg['exp'] == arm and cfg['targeted_crop'] == (arm == 'T04')
                and cfg['source_checkpoint'] == plan['source'] and cfg['weight_sha256'] == WEIGHT
                and cfg['v2'] == v.INPUT_HASH and cfg['source'] == v.SOURCE_HASH
                and cfg['fold'] == 0 and cfg['input_hw'] == [864, 1536] and cfg['mode'] == 'gated'
                and not cfg['val_tf32'] and cfg['selection'] == 'official_map'
                and cfg['validation'] == ref['dual']['protocol'], 'Unexpected training arm')
        require(read(run/'status.json')['event'] == 'verified' and not result['tf32']
                and complete['epochs'] == 8 and complete['steps'] == 672
                and complete['signature'] == identity(cfg) and complete['best_epoch'] == result['epoch'],
                'Incomplete or unverified training')
        scores = {i:read(run/f'epoch_{i:03d}.json')['validation']['map'] for i in (2, 4, 6, 8)}
        require(max(scores, key=scores.get) == result['epoch'] and max(scores.values()) == complete['best_map'],
                'Best EMA selection drift')
        for tag in ('best', 'last'):
            header = read(run/(tag+'.json'))
            epoch = result['epoch'] if tag == 'best' else 8
            require(header['run'] == str(run) and header['tag'] == tag and epoch in (2, 4, 6, 8)
                    and header['epoch'] == epoch and header['step'] == 84*epoch
                    and header['signature'] == identity(cfg)
                    and header['sha256'] == v.sha(run/(tag+'.pt')), 'Checkpoint identity mismatch')
        require(result['checkpoint'] == read(run/'best.json'), 'Recheck is not for best EMA')
        check_scores(result['validation'], ref)
        load_predictions(run, dict(snapshot=result['snapshot'], scores=result['validation']))
        checks[arm] = result
    require(winner in checks and selection['checkpoint'] == checks[winner]['checkpoint']
            and selection['recheck_sha256'] == v.sha(root/winner/'recheck.json')
            and winner == max(checks, key=lambda k:checks[k]['validation']['map']),
            'Winner is not the highest official recheck')
    return selection, checks


def _views(dest, ema, ref, roster):
    import torch
    import v2_entry as v
    import t12_views as tv
    from v2_entry import require
    from v2_batches import make_loader
    from v2_validate import decode
    from v2_run import event

    views = {}
    for width in (1536, 1024, 2048):
        ds = v.V2Dataset(0, 'val', width=width)
        require(ds.data.names == roster, 'Validation split differs from S03')
        model, geometry = tv.build(ema, width)
        if width == 2048:
            with torch.inference_mode():
                probe = torch.stack([ds[i][0] for i in (0, 1)]).cuda()
                torch.cuda.reset_peak_memory_stats()
                require(len(decode(model(probe))) == 2, 'Large probe failed')
                peak = torch.cuda.max_memory_allocated()
                require(4*peak < .88*torch.cuda.get_device_properties(0).total_memory,
                        'Insufficient headroom at batch 8')
                event(dest, 'large_probe_ok', batch=2, peak_gib=round(peak/2**30, 3))
                del probe
        loader = make_loader(ds, 8, 8, 42)
        for key, w, mirror in tv.PLAN:
            if w == width:
                # infer enforces exact native predictions, both label hashes and all metrics.
                views[key] = tv.infer(dest, key, model, loader, mirror, ref, geometry)
        del model, loader, ds
        gc.collect()
        torch.cuda.empty_cache()
    require(views['native']['scores'] == ref, 'Best fine-tuned EMA did not reproduce')
    return views


def _score(dest, views, ref):
    import v2_entry as v
    import dual_validate as dv
    from v2_entry import require
    from t12_views import check_scores, save_records
    from t12_eval import labels, load_predictions
    from v2_run import dump, event
    from s2_train import size_counts

    gt = labels(v.prepared(0, 'val'))

    def sizes(rows):
        stats = {s:size_counts([dict(r, gt=truth[r['name']]) for r in rows])
                 for s, truth in gt.items()}
        require([sum(r[0] for r in stats[k]) for k in ('official', 'v2')] == [4608, 4588],
                'Missing boxes in size metrics')
        return stats

    def verify(item):
        rows = load_predictions(dest, item)
        s = item['scores']
        check_scores(s, ref)
        require(dv.score_predictions(rows, 0, metric=s['metric']) == s, 'Dual replay mismatch')
        item['sizes'] = sizes(rows)
        return rows

    preds = {}
    for key, view in views.items():
        preds[key] = verify(view)
        dump(dest/(key+'.json'), view)
    variants = {}
    for name, (mode, keys) in VARIANTS.items():
        start = time.monotonic()
        rows = merge_views(preds, keys, mode)
        item = dict(mode=mode, keys=keys,
                    fuse_s=0. if mode == 'single' else round(time.monotonic()-start, 4),
                    forward_s=round(sum(views[k]['forward_s'] for k in keys), 4),
                    peak_allocated_gib=max(views[k]['peak_allocated_gib'] for k in keys))
        if mode == 'single':
            item.update({k:views['native'][k] for k in ('scores','snapshot','sizes')})
        else:
            metric = 'COCO101-top100/' + mode + '-iou0.60'
            item['scores'] = dv.score_predictions(rows, 0, metric=metric)
            item['snapshot'] = save_records(dest, name, rows)
            require(verify(item) == rows, 'Fusion snapshot changed')
        variants[name] = item
        dump(dest/(name+'.json'), item)
        event(dest, 'paired', variant=name, official=item['scores']['map'],
              v2=item['scores']['dual']['v2']['map'])
    return variants


def run(root, dest):
    import torch
    import v2_entry as v
    import t12_views as tv
    from v2_entry import require
    from v2_run import dump, environment, event, identity, now, read

    environment(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    self_test()
    baseline = tv.load_reference()
    original = tv.core.verify_run(tv.SOURCE)
    require(identity(original) == baseline['config_sha256'] and v.sha(tv.SOURCE/'best.pt') == tv.WEIGHT,
            'S03 reference drift')
    selection, checks = _selected(root, baseline['scores'])
    winner = selection['winner']
    ref = checks[winner]['validation']
    best = selection['checkpoint']
    files = ('t05.py', 't12_views.py', 't12_eval.py', 't12_fusion.py', 'dual_validate.py',
             's2_train.py', 'v2_validate.py', 'v2_entry.py', 'v2_metrics.py', 'v2_run.py', 'v2_batches.py')
    plan = dict(job=root.name, started=now(), winner=winner, checkpoint=best, selection=selection,
                selection_sha256=v.sha(root/'selection.json'), s03=baseline['checkpoint'],
                recheck_sha256={k:v.sha(root/k/'recheck.json') for k in checks},
                source=v.SOURCE_HASH, data=v.INPUT_HASH, fold=0, precision='FP32', tf32=False,
                batch=8, workers=8, seed=42, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                code={n:v.sha(v.HERE/n) for n in files}, plan=tv.PLAN, combinations=VARIANTS,
                threshold=THRESHOLD, classes=sorted(WEAK))
    dump(dest/'plan.json', plan)
    event(dest, 'loading', winner=winner, epoch=best['epoch'])
    state = torch.load(root/winner/'best.pt', map_location='cpu', weights_only=True)
    require(all(state[k] == best[k] for k in ('run','tag','signature','epoch','step')),
            'Bad EMA provenance')
    views = _views(dest, state['ema'], ref, read(tv.SOURCE/'roster.json')['val'])
    del state
    dump(dest/'views.json', views)
    event(dest, 'views_completed', native_reproduced=True)
    variants = _score(dest, views, ref)
    require(all(v.sha(v.HERE/n) == h for n,h in plan['code'].items()), 'Source changed during T05')
    report = dict(**plan, views=views, variants=variants, native_reproduced=True,
                  replayed=True, finished=now())
    dump(dest/'summary.json', report)
    event(dest, 'completed', winner=winner, sha256=v.sha(dest/'summary.json'))


def main():
    import fcntl
    import v2_entry as v
    from v2_entry import require
    from v2_run import event

    parser = argparse.ArgumentParser()
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    require(re.fullmatch(r't34_[a-z0-9_]{1,60}', args.id), 'Invalid training run')
    os.umask(0o077)
    root = v.HERE/'dual_runs'/args.id
    require(root.resolve() == root and (root/'selection.json').is_file(), 'Missing selection')
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest = root/'T05'
        dest.mkdir(exist_ok=False)
        try:
            event(dest, 'checking', pid=os.getpid())
            run(root, dest)
        except BaseException as exc:
            event(dest, 'failed', error=repr(exc))
            raise


if __name__ == '__main__':
    main()
