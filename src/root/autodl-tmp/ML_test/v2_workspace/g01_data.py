"""G01 Fold 0 views. Keep the T08 sampler and photometry, replace half the geometry."""
from collections import Counter
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

import v2_entry as v
from v2_entry import require
from t09_tiles import FRAME, CROP, OUTPUT, OFFSETS
from t34_views import TrainingViews as T08Views, _paired


POLICY = dict(frame_wh=list(FRAME), crop_wh=list(CROP), output_wh=list(OUTPUT),
              offsets_xy=[list(p) for p in OFFSETS], tiles=672, background_tiles=32,
              max_background_per_batch=1, max_tiles_per_image=1, batch=8,
              min_retained_area=.80, reject_cut_window=True, seed=42, stream=201,
              selection='shuffle T08 keys, background then foreground, uniform legal corner',
              photometry='T08 stream 0, including its original crop draws',
              native='v2 train PNG only, RGB linear, IR/depth/masks nearest-exact')


def _clip(labels, corner):
    """Return normalized YOLO targets, (0,5) for background, None for unsafe cuts."""
    origin = np.asarray(OFFSETS[corner])
    center = labels[:, 1:3] * FRAME
    half = labels[:, 3:] * FRAME / 2
    lo, hi = center - half, center + half
    start, end = np.maximum(lo, origin), np.minimum(hi, origin + CROP)
    inside = (end - start).clip(0).prod(axis=1)
    keep = inside > 1e-6
    # The same protection as train_prep.dataset._crop. Never train a badly
    # truncated object as background by silently dropping its annotation.
    if np.any(keep & (inside < POLICY['min_retained_area'] * (hi-lo).prod(axis=1))):
        return None
    out = labels[keep].copy()
    out[:, 1:3] = ((start[keep] + end[keep]) * .5 - origin) / CROP
    out[:, 3:] = (end[keep] - start[keep]) / CROP
    return out


def _native(meta):
    return (meta['source_format'] == 'png' and (int(meta['width']), int(meta['height'])) == FRAME)


def plan_epoch(ds, keys):
    """Returns a sparse key -> corner map plus JSON-safe counts for the whole epoch."""
    from train_prep.dataset import _boxes
    require(ds.split == 'train' and ds.out == v.V2 and len(ds) == 1333
            and all(int(ds.info[n]['val_fold']) != 0 for n in ds.names), 'Expected v2 Fold 0 train')
    require(len(keys) == len(set(keys)) == 1344, 'Unexpected T08 budget or duplicate key')
    epoch = keys[0][1]
    require(73 <= epoch <= 80 and all(0 <= i < len(ds) and e == epoch and m in (0, 1)
                                       for i, e, m in keys), 'Unexpected sampler key')
    labels, legal = {}, {}
    for i, _, _ in keys:
        if i in labels:
            continue
        name = ds.names[i]
        labels[i] = (ds.items[i]['labels'] if hasattr(ds, 'items')
                     else _boxes(ds.out / 'labels' / Path(name).with_suffix('.txt')))
        if _native(ds.info[name]):
            legal[i] = {c: y for c in range(4) if (y := _clip(labels[i], c)) is not None}

    # Keep an original T08 view whenever a frame is sampled twice. Limit
    # backgrounds to one per batch so CDN always sees positive examples.
    rng = np.random.default_rng([POLICY['seed'], epoch, POLICY['stream']])
    mapping, images, bg_batches = {}, set(), set()
    for background, end in ((True, POLICY['background_tiles']), (False, POLICY['tiles'])):
        for j in rng.permutation(len(keys)):
            if len(mapping) == end:
                break
            key = keys[j]
            i, batch = key[0], int(j) // POLICY['batch']
            if i in images or (background and batch in bg_batches):
                continue
            corners = [c for c, y in legal.get(i, {}).items() if (len(y) == 0) == background]
            if not corners:
                continue
            mapping[key] = int(rng.choice(corners))
            images.add(i)
            if background:
                bg_batches.add(batch)
        require(len(mapping) == end, 'Insufficient safe native crops for G01 budget')

    counts = np.zeros((2, 12), dtype=np.int64)
    geometry = hashlib.sha256()
    target_views = low_resolution = 0
    for key in keys:
        i, e, m = key
        meta = ds.info[ds.names[i]]
        target_views += int(meta['scene_group'] == 'g0895')
        low_resolution += int(i not in legal)
        corner = mapping.get(key)
        if corner is None:
            choices, *_ = _paired(labels[i], meta['source_format'], i, e, m, 42, OUTPUT[::-1])
            rect, y = choices[0]
        else:
            left, top = OFFSETS[corner]
            rect = (left, top, left + CROP[0], top + CROP[1])
            y = legal[i][corner]
        counts[int(corner is not None)] += np.bincount(y[:, 0].astype(int), minlength=12)
        geometry.update(np.asarray([i, e, m, mapping.get(key, -1), *rect, len(y)], dtype='<i8').tobytes())
        geometry.update(y.astype('<f8', copy=False).tobytes())
    hist = Counter(mapping.values())
    stats = dict(samples=len(keys), original=len(keys)-len(mapping), tiles=len(mapping),
                 background_tiles=len(bg_batches), tile_corners=[hist[c] for c in range(4)],
                 low_resolution_original=low_resolution, target_views=target_views,
                 rejected_windows=sum(4 - len(opts) for opts in legal.values()),
                 boxes=int(counts.sum()), boxes_by_class=counts.sum(0).tolist(),
                 tile_boxes=int(counts[1].sum()), tile_boxes_by_class=counts[1].tolist(),
                 geometry_sha256=geometry.hexdigest())
    return mapping, stats


class TrainingViews:
    """The RAM source is already downsampled. Read native v2 only for planned tiles."""
    def __init__(self, train, seed, shape, targeted=False, *, mapping):
        require(seed == 42 and tuple(shape) == OUTPUT[::-1] and not targeted, 'Unexpected T08 settings')
        self.original = T08Views(train, seed, shape, False)
        self.native = v.prepared(0, 'train')
        require(self.native.names == train.names, 'Fold 0 train roster mismatch')
        self.mapping = mapping

    def __len__(self):
        return len(self.original)

    def __getitem__(self, key):
        corner = self.mapping.get(key)
        if corner is None:
            return self.original[key]
        i, e, m = key
        sample = self.native.get(i, width=None, augment_seed=None, weak_depth=0.)
        src, boxes = sample['image'], sample['labels']
        require(_native(sample['metadata']) and src.shape == (*FRAME[::-1], 7)
                and src.dtype == np.float32 and sample['channels'] == v.CHANNELS,
                'Expected native seven-channel v2 PNG')
        labels = _clip(boxes, corner)
        require(labels is not None and np.all(labels[:, 3:] > 0), 'Unsafe tile')
        _, (flip, jpeg, gamma), _, _ = _paired(boxes, sample['depth_format'], i, e, m, 42, OUTPUT[::-1])

        # Same projection as t09_tiles.tiles, materializing only the chosen corner.
        left, top = OFFSETS[corner]
        roi = src[top:top+CROP[1], left:left+CROP[0]]
        rgb = cv2.resize(roi[:, :, :3], OUTPUT, interpolation=cv2.INTER_LINEAR)
        aux = cv2.resize(roi[:, :, 3:], OUTPUT, interpolation=cv2.INTER_NEAREST_EXACT)
        x = np.dstack((rgb, aux))
        if flip:
            x = x[:, ::-1].copy()
            labels[:, 1] = 1. - labels[:, 1]
        if jpeg is not None:
            bgr = (np.clip(x[:, :, :3], 0, 1) * 255).round().astype(np.uint8)[:, :, ::-1]
            ok, blob = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
            require(ok, 'JPEG transform failed')
            x[:, :, :3] = cv2.imdecode(blob, cv2.IMREAD_COLOR)[:, :, ::-1].astype('f') / 255
        if gamma is not None:
            x[:, :, :3] = np.power(x[:, :, :3], gamma)
        require(np.all(labels[:, 1:3] - labels[:, 3:] / 2 >= -1e-7) and
                np.all(labels[:, 1:3] + labels[:, 3:] / 2 <= 1+1e-7), 'Invalid tile boxes')
        target = dict(labels=torch.as_tensor(labels[:, 0], dtype=torch.int64),
                      boxes=torch.as_tensor(labels[:, 1:], dtype=torch.float32),
                      name=sample['image_id'], group=sample['group'], depth_format=sample['depth_format'])
        return torch.from_numpy(x).permute(2, 0, 1).contiguous(), target
