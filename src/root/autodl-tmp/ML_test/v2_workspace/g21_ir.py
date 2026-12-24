"""Offline final_views70.unpack replacement with the train_prep v2 IR border rule.

Call unpack(folder, name) for inference. The audit below is training-only and
does not affect the decision for any image.
"""
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from train_prep import modalities as m


def _residual_edge(bgr, raw):
    """Equivalent to review_v2/sensors.py rgb_residue, before mask intersection."""
    delta = cv.absdiff(cv.multiply(bgr, (.15, .15, .15, 0), dtype=cv.CV_32F),
                       raw.astype(np.float32))
    match = cv.inRange(delta, (0, 0, 0), (.501,) * 3)
    kernel = np.ones((7, 7), np.uint8)
    core = cv.erode(match, kernel)
    pad = cv.copyMakeBorder(core, 1, 1, 1, 1, cv.BORDER_CONSTANT, value=255)
    cv.floodFill(pad, None, (0, 0), 127, flags=4)
    return cv.dilate(cv.inRange(pad[1:-1, 1:-1], 127, 127), kernel) & match


def _revise(bgr, raw, mask):
    """Apply the v2 PNG residual screen in place. Return pixels removed."""
    x = bgr[::8, ::8].astype('f').reshape(-1, 3)
    y = raw[::8, ::8].astype('f').reshape(-1, 3)
    residual = y - .15 * x
    if (np.max(abs(residual), axis=1) < .501).mean() <= .001:
        return 0
    xc = x - x.mean(1, keepdims=True)
    alpha = round(float((xc * (y - y.mean(1, keepdims=True))).sum() /
                        max(1, (xc * xc).sum())), 5)
    low = round(float((residual.mean(1) < -.51).mean()), 7)
    if not (.12 <= alpha <= .18 and low < .001):
        return 0
    edge = _residual_edge(bgr, raw) & mask
    area = cv.countNonZero(edge)
    non_dark = cv.countNonZero(edge & cv.inRange(bgr, (16, 16, 16), (255, 255, 255)))
    if area < .005 * edge.size or non_dark <= 2000:
        return 0
    mask[edge > 0] = 0
    return area


def inspect_input(folder, name):
    """Return the same data and digests as unpack, plus IR change statistics."""
    folder = Path(folder).absolute()
    if Path(name).name != name or Path(name).suffix.lower() not in ('.jpg', '.png'):
        raise ValueError('Unexpected triplet name')
    jpg = name.lower().endswith('.jpg')

    def load(kind):
        path = folder / kind / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError('Invalid input path')
        blob = path.read_bytes()
        image = cv.imdecode(np.frombuffer(blob, np.uint8), cv.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError('Bad image')
        return image, hashlib.sha256(blob).hexdigest()

    (bgr, a), (raw, b), (dep, c) = (load(k) for k in ('visible', 'infrared', 'depth'))
    size = (360, 640) if jpg else (1080, 1920)
    if not (raw.shape == bgr.shape == (*size, 3) and raw.dtype == bgr.dtype == np.uint8
            and dep.shape[:2] == size and (dep.dtype, dep.ndim) ==
            ((np.uint8, 3) if jpg else (np.uint16, 2))):
        raise ValueError('Unexpected image format')
    gray = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
    if jpg:
        dep = cv.cvtColor(dep, cv.COLOR_BGR2GRAY)
    mask = m.ir_mask(raw, gray, jpg)
    old = m.limits(gray, mask)
    pixels = 0 if jpg else _revise(bgr, raw, mask)
    new = m.limits(gray, mask) if pixels else old
    data = (cv.cvtColor(bgr, cv.COLOR_BGR2RGB), gray, dep, mask,
            m.depth_mask(dep, jpg), *new, jpg)
    info = dict(revised=bool(pixels), pixels=pixels, old_limits=old, new_limits=new)
    return data, (a, b, c), info


def unpack(folder, name):
    data, hashes, _ = inspect_input(folder, name)
    return data, hashes


def audit(source, v2, workers=6):
    """Check every native IR/depth mask and both IR limits against archived v2."""
    source, v2 = Path(source), Path(v2)
    with (v2 / 'metadata/images.csv').open(encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f))
    if len(records) != 2000 or len({r['image_id'] for r in records}) != 2000:
        raise ValueError('Expected the complete v2 training manifest')

    def check(row):
        name = row['image_id']
        data, _, info = inspect_input(source, name)
        out = Counter(images=1, revised=int(info['revised']), pixels_removed=info['pixels'],
                      limits_changed=int(info['old_limits'] != info['new_limits']),
                      jpg=int(data[-1]), total_pixels=data[3].size)
        out['flag_errors'] = int(info['revised'] != bool(int(row['ir_padding_revised'])))
        if info['revised']:
            out['revised_fold_' + row['val_fold']] = 1
        for key, value in zip(('ir_p01', 'ir_p99'), info['new_limits']):
            out[key + '_errors'] = int(value != int(row[key]))
        for kind, actual in zip(('infrared', 'depth'), data[3:5]):
            path = v2 / 'masks' / kind / Path(name).with_suffix('.png')
            expected = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_UNCHANGED)
            if expected is None or expected.shape != actual.shape or expected.dtype != actual.dtype:
                raise ValueError('Invalid archived mask')
            out[kind + '_pixel_errors'] = cv.countNonZero(cv.absdiff(actual, expected))
        return out

    total = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(check, records):
            total.update(row)
    return dict(total)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('datasets/train'))
    parser.add_argument('--v2', type=Path, default=Path('processed_data/v2'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    summary = audit(args.source, args.v2, args.workers)
    print(json.dumps(summary, sort_keys=True), flush=True)
    if any(count for key, count in summary.items() if key.endswith('_errors')):
        raise SystemExit(1)
