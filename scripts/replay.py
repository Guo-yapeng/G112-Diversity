"""Recompute the winning test archive without the training environment or test labels."""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '2' if k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS') else '1'
import argparse, hashlib, json, sys, zlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
from kernels import (score50, local68, combine81, vote88, calibrate89, guided93,
                     local95, modes111, diversity110, mixture112, export49, hashbench87)

def check(ok, message):
    if not ok:
        raise ValueError(message)

def arr(filename, names):
    with np.load(filename, allow_pickle=False) as a:
        check(a['names'].tolist() == names, str(filename) + ': order mismatch')
        return {k: a[k] for k in a if k != 'names'}

def stage(key, p):
    check(p.shape == (1000, 100, 6) and np.isfinite(p).all(), key)
    print(key, hashbench87.hashpred(p), flush=True)

def compute(directory):
    with np.load(directory / 'TestFull_views.npz', allow_pickle=False) as z:
        ns, views, roi = z['names'].tolist(), z['det'], z['roi']
    check(len(set(ns)) == len(ns) == 1000 and views.shape == (1000, 12, 100, 7), 'views')
    check(roi.shape == (1000, 12, 4) and np.array_equal(roi[:, ::2], roi[:, 1::2]), 'roi')
    base = score50.zipread(directory / 'G62-Foreground.zip', ns)
    stage('G62', base)
    a = arr(directory / 'TestRoute_features.npz', ns)
    p68 = local68.summarize(base, a['i'], a['j'], a['z'], True, 'TestFull', 'TestRoute')[0]['neighbor']
    stage('G68', p68)
    tracks = arr(directory / 'TestFull_tracks.npz', ns)['tracks']
    cuts = np.searchsorted(tracks[:, 0], np.arange(len(ns) + 1))
    bank = [tracks[i:j] for i,j in zip(cuts[:-1], cuts[1:])]
    p = combine81.compose(p68, bank, True, ['loc'])[0]['loc']
    stage('G81', p)
    familiar = np.abs(p - p68).max(2) > 1e-10
    geom, idx, features = vote88.compose(p, views, roi, familiar, True, ['geometry','original','recover'])
    anchors = p[idx[:,0], idx[:,1]]
    keep = (anchors[:,5] > .0021) & ~np.isin(anchors[:,0], (7,11))
    idx = idx[keep]
    x = calibrate89.inputs(p, idx, features[keep].astype(float), True)
    with np.load(directory / 'calibrator.npz', allow_pickle=False) as f:
        offset = calibrate89.apply_state(x[0], x[3], dict(f))
    joint = guided93.ranking(p, idx, offset, True)
    z = arr(directory / 'TestFull_logits.npz', ns)
    check(np.all(z['idx'][:,0] == 0), 'G90 case id')
    neg = guided93.negative(p, z['idx'][:,1:3].astype(int), z['out'].astype(float), True)
    arms, stats = local95.compose('TestFull', p, geom, familiar, joint, neg, views, roi)
    p95 = arms['rescue']
    stage('G95', p95)
    print('G95 insert/upgrade:', stats['rescue'], flush=True)
    rows = [modes111.insert(q, modes111.detect(q, v, r, True), True, 'single')
            for q,v,r in zip(p95, views, roi, strict=True)]
    paired = np.stack([q for q,n in rows])
    change = diversity110.evidence(paired, True)['balance']
    result = mixture112.apply(paired, change)
    stage('G112', result)
    print('G112 new/adjusted:', sum(n for _,n in rows), int((change != 0).sum()), flush=True)
    for x,y in zip(p95, result, strict=True):
        np.testing.assert_array_equal(x[np.isin(x[:,0],(7,11))], y[np.isin(y[:,0],(7,11))])
    return ns, p95, result

def main():
    if not __debug__:
        raise RuntimeError('Do not use python -O: original kernels use assert')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs', type=Path, default=ROOT/'inputs', help='Directory containing the six private inputs')
    ap.add_argument('--reference', type=Path, default=ROOT/'results/results.zip',
                    help='Historical results.zip for non-strict comparison if ZIP bytes differ')
    ap.add_argument('--output', type=Path, default=ROOT/'out/results.zip')
    ap.add_argument('--strict', action='store_true', help='Require identical FP arrays and ZIP bytes')
    ap.add_argument('--new-run', action='store_true', help='Different predictions, no historical equality checks')
    args = ap.parse_args()
    check(not (args.strict and args.new_run), 'incompatible switches')
    required = [s[66:] for s in (ROOT/'manifests/inputs.sha256').read_text('ascii').splitlines()]
    missing = [name for name in required if not (args.inputs/name).is_file()]
    if missing:
        ap.error('Private inputs missing: ' + ', '.join(missing) +
                 '. Use --inputs DIR (see README.md), or run scripts/verify.py for source checks.')
    ns, parent, result = compute(args.inputs)
    raw = export49.make(ns, result)
    export49.readback(BytesIO(raw), ns, result)
    digest = hashlib.sha256(raw).hexdigest()
    print('Recomputed ZIP:', digest, 'zlib:', zlib.ZLIB_RUNTIME_VERSION)
    if not args.new_run:
        ref = json.loads((ROOT/'manifests/G112-Diversity.json').read_text(encoding='utf8'))['arms']['TestFull']
        exact = ref['exact'] == hashbench87.hashpred(result) and ref['inputs']['parent'] == hashbench87.hashpred(parent)
        print('Exact G95 and G112 arrays:', exact, 'Exact ZIP:', digest == ref['sha256'])
        if args.strict:
            check(exact and digest == ref['sha256'], 'Strict check failed; review BLAS, OS, Python and zlib versions')
        if digest != ref['sha256']:
            # Fallback compares all files, never uses the reference to generate predictions.
            file = args.reference
            if not file.is_file():
                ap.error('ZIP differs. Provide --reference with the historical results.zip for comparison.')
            check(hashlib.sha256(file.read_bytes()).hexdigest() == ref['sha256'], 'Bad reference ZIP')
            with ZipFile(file) as gold, ZipFile(BytesIO(raw)) as test:
                check(test.namelist() == gold.namelist(), 'Bad file order')
                mismatches = [name for name in gold.namelist() if test.read(name) != gold.read(name)]
                if mismatches:
                    print('Different TXT bytes:', len(mismatches), 'checking numerical tolerance instead')
                    target = score50.zipread(file, ns)
                    np.testing.assert_array_equal(target[:,:,0], result[:,:,0])
                    np.testing.assert_allclose(target[:,:,1:], result[:,:,1:], atol=1e-10, rtol=0)
                    print('Numerical agreement only, not byte-identical')
                else:
                    print('All TXT bytes identical, ZIP container differs')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        check(args.output.read_bytes() == raw, 'Output already exists and differs. Select --output.')
    else:
        with args.output.open('xb') as writer:
            writer.write(raw)
    print('OK:', args.output)
if __name__ == '__main__':
    main()
