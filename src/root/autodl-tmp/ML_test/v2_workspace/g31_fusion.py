"""G31. Change only the Fold 0 G01 1536 native view in G25-A and replay Curve125.

Usage: python -B -u g31_fusion.py NEW_OUTPUT INPUT_FOLDER
CPU, Fold 0 validation only. No training, submission or test-set access.
"""
import gc
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('WORKX', '/root/v2_g20_1218_a')
os.environ.setdefault('G19B', '/root/v2_g19b_1218_a')  # import-time setting only
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'

import cv2
import torch
import g24_evaluate as old
import g28_combine as stage
import g28_extra as extra
from t12_eval import load_predictions
from v2_entry import HERE, INPUT_HASH, SOURCE_HASH, require, sha
from v2_run import dump, event, now, read

f = old.fusion
dv = old.curve.dv
S03 = HERE/'dual_runs/t12_s03_v2_f0_1217_a'
S03_VIEWS = '59a8f6ef0aa0a8c0e9c348791e4ff69daeb48a12b5d16bc5c43483b8477c2f7c'
DEIM = Path(os.environ.get('G28', '/root/v2_g28_1219_a'))/'B/val_020.json.gz'
DEIM_HASH = 'ec66bb018a21264387b72e187cccc730bd300c7e4f3d9f0c033656650933e5d6'
PROTECT = '1bba1a7bc1613a5dc2ada3e111ff636581a2be28a8d8ed713f0b2736580a3c33'
CONTROL = 'e2b5fca0f46197203ec14d40b59dfb06d04c98aa309420cc6adf03be3cad93fe'


def check(scores, ref, labels):
    old.tv.check_scores(scores, ref)
    for key, digest in labels.items():
        require(scores['dual'][key+'_labels_sha256'] == digest, 'Label revision mismatch: '+key)


def prepare():
    expected, ref, source = stage.frozen_anchor()
    require(dv.digest(expected) == ref['dual']['predictions_sha256'] == CONTROL, 'G25-A drift')
    meta = read(Path(source['source'])/'summary.json')['plan']
    fixed_hash = meta['fixed'] if 'fixed' in meta else meta['views']['G01']
    require(sha(old.PATH/'summary.json') == old.curve.check_source()['folds']['0'], 'G19 drift')
    fixed = f._check()
    ds = fixed['ds']
    require([r['name'] for r in expected] == ds.names and len(ds.names) == 667, 'Fold roster')
    require(sha(S03/'views.json') == S03_VIEWS, 'S03 views changed')
    s = read(S03/'views.json')
    require(s['plan']['fold'] == 0 and s['plan']['data'] == INPUT_HASH and
            s['plan']['precision'] == 'FP32' and not s['plan']['tf32'], 'S03 source')
    g01 = f.data.prior.G
    g = read(g01/'summary.json')['views']
    entries = {k: (g01, g[k]) for k in ('native', 'flip', 'small')}
    entries['large'] = (S03, s['views']['large'])
    views, digests = {}, {}
    for (k, (path, info)), width in zip(entries.items(), (1536, 1536, 1024, 2048), strict=True):
        require((info['width'], info['height'], info['flip'], info['batch']) ==
                (width, width*9//16, k == 'flip', 8), 'View geometry: '+k)
        digests[k] = info['snapshot']['sha256']
        if k != 'large':
            require(digests[k] == fixed_hash[k], 'G01 view changed: '+k)
        check(info['scores'], ref, source['labels'])
        views[k] = load_predictions(path, info)
        require([r['name'] for r in views[k]] == ds.names, 'View roster: '+k)
    peer = None
    if DEIM.is_file():
        require(sha(DEIM) == DEIM_HASH, 'DEIM Fold 0 epoch 20 drift')
        peer = stage.incoming(DEIM, ds.names)
    return fixed, views, peer, expected, ref, dict(anchor=source, heads=meta['heads'], views=digests,
            labels=source['labels'], fixed=fixed['proof'], deim=DEIM_HASH if peer is not None else None)


def run(dest, src, tags):
    require(__debug__ and not torch.cuda.is_available(), 'CPU fusion with assertions required')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    event(dest, 'checking', tags=tags)
    fixed, views, peer, expected, ref, plan = prepare()
    ds = fixed['ds']
    paths = {key: src/(key+'.json.gz') for key in tags}
    control = stage.incoming(paths['control'], ds.names)
    same = control == views['native'] and dv.digest(control) == dv.digest(views['native'])
    code = set(old.FILES + ['g31_fusion.py', 'g28_combine.py', 'g28_extra.py', 'g28_mix.py',
                            't12_eval.py', 't12_views.py', 't05.py', 't09.py'])
    plan.update(fold=0, images=667, scenes=291, v2=INPUT_HASH, raw=SOURCE_HASH, test=False,
                training=False, submitted=False, input=str(src), changed_view='native', rule='Curve125',
                historical='reference', paired_baseline='control', native_replay_exact=same,
                native={k:sha(file) for k,file in paths.items()}, code={k:sha(HERE/k) for k in sorted(code)})
    dump(dest/'plan.json', plan)
    arms = {}
    for tag in ['reference', *tags]:
        event(dest, 'computing', arm=tag)
        if tag == 'reference':
            native = views['native']
        else:
            native = control if tag == 'control' else stage.incoming(paths[tag], ds.names)
            require(sha(paths[tag]) == plan['native'][tag], 'Native file changed')
        if tag == 'control' and same:
            # Only reuse outputs already verified against both historical digests.
            arm = dict(arms['reference'], reused='reference')
            for suffix, item in [('',arm), ('_Protect',arm.get('protect'))]:
                if item is not None:
                    data = load_predictions(dest, item)
                    result = dict(item, snapshot=old.tv.save_records(dest, tag+suffix, data))
                    require(load_predictions(dest,result) == data, 'Control copy mismatch')
                    if suffix:
                        arm['protect'] = result
                    else:
                        arm = result
            arms[tag] = arm
            dump(dest/'control.json', arm)
            event(dest,'control_reused', source='reference')
            continue
        joint = {**views, 'native': native}
        require(list(joint) == ['native','flip','small','large'], 'View order')
        folder = dest/tag
        folder.mkdir(mode=0o700)
        four, raw = f.anchor(joint, fixed['tiles'])
        arr = f.extract(folder, ds, [raw, *fixed['peers']], list(joint.values()) + fixed['old_views'])
        rows, direct = old.scored(arr, ds, fixed['model'], plan['heads'])
        if tag == 'reference':
            require(rows == expected and dv.digest(rows) == CONTROL, 'G25-A replay mismatch')
        arm = old.ref.save_arm(dest, tag, rows, 0)
        check(arm['scores'], ref, plan['labels'])
        if tag == 'reference':
            require(arm['scores'] == ref, 'G25-A dual metrics changed')
            event(dest, 'exact_replay', images=len(rows), digest=CONTROL)
        arm['stages'] = {key:dv.digest(data) for key,data in
                         [('native',native), ('four',four), ('tiles',raw), ('direct',direct), ('curve125',rows)]}
        if peer is not None:
            mixed, detail = extra.blend(rows, peer, ds.names)
            filtered = mixed['Protect']
            if tag == 'reference':
                require(dv.digest(filtered) == PROTECT, 'G28-R24 Protect replay mismatch')
            protect = old.ref.save_arm(dest, tag+'_Protect', filtered, 0)
            check(protect['scores'], ref, plan['labels'])
            arm['protect'] = dict(**protect, changes=detail)
            del mixed, filtered
        arms[tag] = arm
        dump(folder/'summary.json', arm)
        event(dest, 'arm_finished', arm=tag, official=arm['scores']['map']*100,
              v2=arm['scores']['dual']['v2']['map']*100)
        del rows, direct, arr, four, raw, native, joint
        gc.collect()
    require(all(sha(HERE/k) == h for k,h in plan['code'].items()), 'Code changed')
    require(all(sha(paths[k]) == h for k,h in plan['native'].items()), 'Input changed')
    dump(dest/'summary.json', dict(plan=plan, arms=arms, exact_replay=same, reference_replay=True,
                                   paired_baseline='control', finished=now(),
                                   training=False, test=False, submitted=False))
    event(dest, 'complete', sha256=sha(dest/'summary.json'))


if __name__ == '__main__':
    os.umask(0o077)
    require(len(sys.argv) == 3, 'Expected NEW_OUTPUT INPUT_FOLDER')
    out, inputs = [Path(v).resolve() for v in sys.argv[1:]]
    variants = [k for k in ('A','B','C') if (inputs/(k+'.json.gz')).is_file()]
    require(variants and (inputs/'control.json.gz').is_file(), 'Need control and native variants')
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not any(out.iterdir()), 'Use an empty output folder')
    try:
        run(out, inputs, ['control', *variants])
    except BaseException as error:
        event(out, 'failed', error=repr(error))
        raise
