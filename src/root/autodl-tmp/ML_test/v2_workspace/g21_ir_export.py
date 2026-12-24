"""G21, restore v2 thermal preprocessing for frozen full-data G17 and Direct12.
Run under the remote v2 environment. No fitting, external services or submission.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import g09_infer as o
import g13_export_inputs as prep
import g13_submit as rr
import g21_ir
from earlier_v2_exports import pack
from v2_entry import HERE, require, sha
from v2_run import dump, event, now, identity, read

ROOT = Path('/root/v2_g21_1218_a/ir_export')
G13_SHA = 'b3ada614b142f9f43d255797c54fd59fe47d8e88bc72819ee653c36fc0c85441'


def inputs(dest, names, expected):
    def one(n):
        data, hashes, info = g21_ir.inspect_input(o.frames.TEST, n)
        previous, old_hashes = o.frames.unpack(o.frames.TEST, n)
        require(hashes == old_hashes, 'Raw inputs changed')
        require(all(np.array_equal(data[i], previous[i]) for i in (0, 1, 2, 4, 7)),
                'Unexpected non-thermal change')
        delta = int(np.count_nonzero(data[3] != previous[3]))
        require(delta == info['pixels'] and previous[5:7] == info['old_limits']
                and data[5:7] == info['new_limits'], 'Inconsistent IR delta')
        return data, hashes, delta > 0 or data[5:7] != previous[5:7]

    memory, digest, changed = {}, {}, []
    with ThreadPoolExecutor(6) as pool:
        for n, (data, hashes, diff) in zip(names, pool.map(one, names), strict=True):
            memory[n] = data
            digest[n] = hashes
            if diff:
                changed.append(n)
            if len(memory) % 250 == 0:
                event(dest, 'loaded', images=len(memory), revised=len(changed))
    require(identity(digest) == expected, 'G09 test roster or pixels changed')
    dump(dest / 'inputs.json', digest)
    return memory, changed


def infer(dest, memory, previous, names, high, changed, full):
    # G09.gather writes only to the isolated rerun folder. Restore full rosters
    # before loading the original archive and building the new full-view tables.
    fresh = dest / 'rerun'
    fresh.mkdir(mode=0o700)
    todo = names if full else changed
    todo_set = set(todo)
    tiles = [n for n in high if n in todo_set]
    require(len(tiles) == len(todo) or full, 'Only PNG inputs may have a revised border')
    prior = read(previous / 'views.json')
    require(len(prior['views']) == 11, 'Incomplete original views')
    event(dest, 'inference', revised=len(changed), rerun=len(todo), reused=len(names)-len(todo))
    if todo:
        with patch.object(o.frames, 'DEST', fresh), patch.object(o.export, 'NAMES', todo), \
                patch.object(o.export, 'HIGH', tiles):
            update = o.gather(fresh, memory)
        require(update['views'].keys() == prior['views'].keys(), 'Changed pass names')
    saved = {}
    for key, meta in prior['views'].items():
        roster = high if key == 'F02_tiles' else names
        if todo:
            with patch.object(o.export, 'DEST', fresh), patch.object(o.export, 'NAMES', todo), \
                    patch.object(o.export, 'HIGH', tiles):
                revised = {row['name']: row for row in o.export.load(key, update)}
            require(set(revised) == todo_set.intersection(roster), 'Incomplete replacement')
        else:
            revised = {}
        if full:
            rows = [revised[n] for n in roster]
        else:
            with patch.object(o.export, 'DEST', previous):
                old = o.export.load(key, prior)
            rows = [revised[n] if n in todo_set else r for n, r in zip(roster, old, strict=True)]
        require([r['name'] for r in rows] == roster, 'Incomplete roster')
        saved[key] = dict(meta, images=len(rows), snapshot=o.tv.save_records(dest, key, rows))
        dump(dest / (key + '.json'), saved[key])
    dump(dest / 'views.json', dict(views=saved, finished=now()))
    event(dest, 'views_ready', sha256=sha(dest / 'views.json'))


def g17(direct, final):
    items = []
    for d, f in zip(direct, final, strict=True):
        boxes = ([b for b in d['pred'] if b[0] in (7, 11)] +
                 [b for b in f['pred'] if b[0] not in (7, 11)])
        require(d['name'] == f['name'] and Counter(tuple(b[:5]) for b in boxes) ==
                Counter(tuple(b[:5]) for b in d['pred']), 'Class selection changed boxes')
        items.append(dict(name=d['name'], pred=sorted(boxes, key=lambda b: -b[5])))
    return items


def main(dest, full):
    os.umask(0o077)
    sys.addaudithook(o.queue.guard)
    o.environment(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with patch.object(o.frames, 'unpack', g21_ir.unpack):
        quality, old, previous = prep.verify()
    receipts = read(prep.DEST / 'summary.json')
    head = prep.DEST / 'g13_pooled.json'
    require(sha(head) == receipts['model'] == G13_SHA and receipts['G13'] == rr.G13
            and receipts['G09'] == sha(o.DEST / 'complete.json')
            and sha(Path(rr.__file__)) == receipts['code']['g13_submit.py'], 'G13 head changed')
    pooled = read(head)
    names, high = o.export.NAMES, o.export.HIGH
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    plan = dict(started=now(), input_digest=old['input_digest'], G09=receipts['G09'],
                G13=sha(head), G06=identity(quality), all=full, training=False, tf32=False,
                code={Path(p).name:sha(Path(p)) for p in (__file__, g21_ir.__file__, rr.__file__, o.__file__)})
    dump(dest / 'plan.json', plan)
    event(dest, 'start', sha256=sha(dest / 'plan.json'))
    memory, changed = inputs(dest, names, old['input_digest'])
    with (HERE / 'stage1/single_gpu.lock').open('rb') as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        infer(dest, memory, previous, names, high, changed, full)
    with patch.object(o.export, 'DEST', dest):
        candidates, views = o.assemble(read(dest / 'views.json'))
    arr = o.tables(dest, memory, candidates, views)
    del memory, candidates, views
    gc.collect()
    with (dest / 'tables.npz').open('xb') as stream:
        np.savez_compressed(stream, **arr)
    dump(dest / 'features.json', dict(input_digest=old['input_digest'], revised=len(changed),
         features=sha(dest / 'tables.npz'), views=sha(dest / 'views.json'), counts=arr['count'].sum(0).tolist()))
    event(dest, 'features_ready', sha256=sha(dest / 'features.json'))
    direct, protected = o.rank.pro.predict(arr, SimpleNamespace(names=names),
                                           np.zeros(len(names), dtype=int), 12, [quality])
    scored = rr.predict(arr, protected, quality, pooled)
    arms = dict(G17=g17(direct, scored['final']), Direct12=direct)
    packages = {}
    for label, rows in arms.items():
        snapshot = o.tv.save_records(dest, label, rows)
        variant = 'G21-IR-' + label
        formatted, adjusted = o.formatted(rows, names)
        pack(dest, variant, formatted)
        output = dest / 'exports' / variant / 'results.zip'
        packages[variant] = dict(snapshot=snapshot, images=len(rows), border_rounding=adjusted,
                                 file=str(output.relative_to(dest)), size=output.stat().st_size,
                                 sha256=sha(output))
    dump(dest / 'summary.json', dict(finished=now(), plan=sha(dest / 'plan.json'),
         features=sha(dest / 'features.json'), views=sha(dest / 'views.json'),
         revised=len(changed), packages=packages, submitted=False))
    event(dest, 'complete', revised=len(changed), sha256=sha(dest / 'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='Run every view on every image')
    parser.add_argument('--suffix', default='', help='Use a fresh sibling on retry')
    args = parser.parse_args()
    require(not args.suffix or args.suffix.isalnum(), 'Invalid suffix')
    main(ROOT.with_name(ROOT.name + '_' + args.suffix) if args.suffix else ROOT, args.all)
