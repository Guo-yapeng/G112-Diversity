"""T03/T04 paired v2 training views. Sampler keys carry the actual augmentation epoch."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import v2_entry as v
from v2_entry import require

WEAK = (4, 7, 8, 9)


def _targets(boxes):
    area = boxes[:, 3] * 1024 * boxes[:, 4] * 576
    return np.flatnonzero(np.isin(boxes[:, 0], WEAK) & (area < 32**2))


class _TargetRNG:
    """Reuse the protected crop algorithm, restricting only its choice of center."""
    def __init__(self, ids, key):
        self.ids = ids
        self.rng = np.random.default_rng([*key, 34])

    def choice(self, candidates):
        selected = self.rng.choice(self.ids)
        require(selected in candidates, 'Target outside protected crop candidates')
        return selected

    def uniform(self, *args):
        return self.rng.uniform(*args)


def _paired(boxes, fmt, index, epoch, occurrence, seed, shape):
    from train_prep.dataset import _crop
    h, w = shape
    key = (seed, epoch, index, occurrence)
    rng = np.random.default_rng([*key, 0])
    draw = rng.random()
    whole = (0, 0, w, h)
    # Always consume S03's crop draws before flipping and photometric transforms.
    regular = _crop(boxes, w, h, rng) if draw < .25 else (whole, boxes)
    flip = rng.random() < .5
    jpeg = int(rng.integers(65, 93)) if fmt == 'png' and rng.random() < .10 else None
    gamma = rng.uniform(.8, 1.25) if rng.random() < .20 else None
    ids = _targets(boxes)
    eligible = bool(len(ids))
    directed = regular
    if eligible and draw < .50:
        directed = _crop(boxes, w, h, _TargetRNG(ids, key))
    return (regular, directed), (flip, jpeg, gamma), eligible, draw


class TrainingViews:
    def __init__(self, train, seed, shape, targeted=False):
        require(train.split == 'full' and train.out == v.V2, 'Expected v2 training partition')
        require(tuple(shape) == (864, 1536), 'T03/T04 require 1536x864')
        self.ds, self.seed, self.shape, self.targeted = train, seed, shape, targeted

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, key):
        index, epoch, occurrence = key
        h, w = self.shape
        sample = self.ds.get(index, width=w, augment_seed=None, weak_depth=0.)
        choices, (flip, jpeg, gamma), _, _ = _paired(
            sample['labels'], sample['depth_format'], index, epoch, occurrence, self.seed, self.shape)
        (l,t,r,b), labels = choices[int(self.targeted)]
        x = sample['image']
        labels = labels.copy()
        if (l,t,r,b) != (0,0,w,h):
            roi = x[t:b,l:r]
            rgb = cv2.resize(roi[:,:,:3], (w,h), interpolation=cv2.INTER_LINEAR)
            aux = cv2.resize(roi[:,:,3:], (w,h), interpolation=cv2.INTER_NEAREST_EXACT)
            x = np.dstack((rgb,aux))
        if flip:
            x = x[:,::-1].copy()
            labels[:,1] = 1. - labels[:,1]
        if jpeg is not None:
            bgr = (np.clip(x[:,:,:3],0,1)*255).round().astype(np.uint8)[:,:,::-1]
            ok, blob = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY,jpeg])
            require(ok, 'JPEG transform failed')
            x[:,:,:3] = cv2.imdecode(blob,cv2.IMREAD_COLOR)[:,:,::-1].astype('f')/255
        if gamma is not None:
            x[:,:,:3] = np.power(x[:,:,:3],gamma)
        require(x.shape == (h,w,7) and len(labels) and np.all(labels[:,3:] > 0), 'Invalid training view')
        require(np.all(labels[:,1:3]-labels[:,3:]/2 >= -1e-7) and
                np.all(labels[:,1:3]+labels[:,3:]/2 <= 1+1e-7), 'Invalid training boxes')
        target = dict(labels=torch.as_tensor(labels[:,0], dtype=torch.int64),
                      boxes=torch.as_tensor(labels[:,1:], dtype=torch.float32),
                      name=sample['image_id'], group=sample['group'], depth_format=sample['depth_format'])
        return torch.from_numpy(x).permute(2,0,1).contiguous(), target
