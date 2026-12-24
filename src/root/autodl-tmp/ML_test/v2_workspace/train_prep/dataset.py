"""Read CPU-prepared triplets as NumPy arrays. No training framework required."""
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .modalities import depth_values, ir_values
else:
    from modalities import depth_values, ir_values

CHANNELS = ("R", "G", "B", "IR", "depth", "ir_valid", "depth_valid")


def _load(path):
    a = cv.imdecode(np.fromfile(path,dtype=np.uint8), cv.IMREAD_UNCHANGED)
    if a is None:
        raise OSError(path)
    return a


def _boxes(path):
    return np.loadtxt(path,dtype=np.float64,ndmin=2,encoding="utf-8-sig").reshape(-1,5)


def _crop(boxes, width, height, rng):
    """Reject entire candidate crops when any included box is badly cut."""
    visible = boxes[:,1:]*[width,height,width,height]
    lt, rb = visible[:,:2]-visible[:,2:]*.5, visible[:,:2]+visible[:,2:]*.5
    area = np.prod(rb-lt,axis=1)
    ids = np.flatnonzero(area<96**2)
    if ids.size:
        for _ in range(12):
            size = np.array([16,9])*int(rng.uniform(.55,.9)*(width//16))
            origin = np.clip(visible[rng.choice(ids),:2]-rng.uniform(.25,.75,2)*size,
                             0,[width,height]-size).astype(int)
            start,end = np.maximum(lt,origin),np.minimum(rb,origin+size)
            inside = (end-start).clip(0).prod(axis=1)
            if np.any((inside>1e-6)&(inside<.8*area)):
                continue
            keep = inside>1e-6
            new = boxes[keep].copy()
            new[:,1:3] = ((start[keep]+end[keep])*.5-origin)/size
            new[:,3:] = (end[keep]-start[keep])/size
            return (*origin,*(origin+size)),new
    return (0,0,width,height),boxes


class PreparedTrain:
    """Validation always uses unmodified source labels. Sampling and augmentation are opt-in."""

    def __init__(self, source="datasets/train", out="processed_data/v1", fold=0, split="train"):
        if split not in {"train","val","full"} or fold not in (0,1,2):
            raise ValueError((fold,split))
        self.source, self.out, self.split = Path(source), Path(out), split
        with (self.out/'metadata/images.csv').open(encoding="utf-8-sig", newline="") as f:
            self.info = {r["image_id"]:r for r in csv.DictReader(f)}
        self.names = (sorted(self.info) if split=="full" else
                      (self.out/f"splits/fold{fold}/{split}.txt").read_text(encoding="utf-8-sig").splitlines())
        # Sample only the training partition. No masks are borrowed from a held-out scene.
        self.templates = {}
        for key in ('ir','depth'):
            self.templates[key] = [name for name in self.names if
                                   split!='val' and .25<float(self.info[name][key+'_valid_ratio'])<.90]

    def _cutout(self, key, rng, size):
        name=rng.choice(self.templates[key])
        folder='infrared' if key=='ir' else 'depth'
        mask=_load(self.out/'masks'/folder/Path(name).with_suffix('.png'))
        return cv.resize(mask,size,interpolation=cv.INTER_NEAREST_EXACT)!=255

    def __len__(self):
        return len(self.names)

    def epoch_indices(self, seed, balance=False):
        """Optional extra views. At most one extra image per positive group, <=2x per image."""
        if self.split=="val":
            if balance:
                raise ValueError("Validation is never resampled")
            return list(range(len(self)))
        rng = np.random.default_rng(seed)
        order = list(range(len(self)))
        if balance:
            groups, positives = {}, {i:set() for i in range(12)}
            for i,name in enumerate(self.names):
                g=self.info[name]["scene_group"]
                labels = _boxes(self.out/"labels"/(Path(name).stem+'.txt'))
                ids=set(labels[:,0].astype(int))
                groups.setdefault(g,[]).append((i,ids))
                for c in ids:
                    positives[c].add(g)
            for members in groups.values():
                weights = [max([0.]+[min(2.,np.sqrt(.10*len(groups)/len(positives[c])))-1 for c in ids])
                           for i,ids in members]
                if rng.random() < max(weights):
                    order.append(members[rng.choice(len(members),p=np.array(weights)/sum(weights))][0])
        rng.shuffle(order)
        return order

    def get(self, index, width=None, augment_seed=None, weak_depth=0.0):
        """HWC float32, YOLO rows and provenance. Native size by default. No edits on disk."""
        if self.split=="val" and augment_seed is not None:
            raise ValueError("Do not augment the validation set")
        if not 0 <= weak_depth <= 1:
            raise ValueError("weak_depth must be in [0,1]")
        if width is not None and (not isinstance(width,int) or width<16):
            raise ValueError("width must be an integer >=16")
        name=self.names[index]
        stem = Path(name).stem
        meta=self.info[name]
        rgb=cv.cvtColor(_load(self.source/'visible'/name),cv.COLOR_BGR2RGB)
        ir=cv.cvtColor(_load(self.source/'infrared'/name),cv.COLOR_BGR2GRAY)
        d=_load(self.source/'depth'/name)
        jpg=meta['source_format']=='jpg'
        if jpg:
            d=cv.cvtColor(d,cv.COLOR_BGR2GRAY)
        im,dm=(_load(self.out/f'masks/{sub}/{stem}.png') for sub in ('infrared','depth'))
        h,w=rgb.shape[:2]
        if not all(a.shape==(h,w) for a in (d,ir,im,dm)):
            raise ValueError(name+" shape mismatch")
        root=self.source if self.split=="val" else self.out
        boxes=_boxes(root/'labels'/(stem+'.txt'))
        rect, flip = (0,0,w,h), False
        if augment_seed is not None:
            rng=np.random.default_rng(augment_seed)
            if rng.random()<.25:
                rect,boxes=_crop(boxes,w,h,rng)
            flip = bool(rng.random()<.5)
            if flip:
                boxes[:,1]=1-boxes[:,1]
        x,y,x1,y1=rect
        size = (x1-x,y1-y) if width is None else (int(width), round(width*(y1-y)/(x1-x)))
        def project(a,mode=cv.INTER_NEAREST_EXACT):
            view=a[y:y1,x:x1]
            if view.shape[:2] != size[::-1]:
                view=cv.resize(view,size,interpolation=mode)
            return cv.flip(view,1) if flip else view
        rgb=project(rgb,cv.INTER_AREA if size[0] < x1-x else cv.INTER_LINEAR)
        im,dm=project(im),project(dm)
        ir=project(ir_values(ir,int(meta['ir_p01']),int(meta['ir_p99'])))
        depth=depth_values(project(d),jpg)
        mask=(im==255).astype(np.float32)
        conf=(dm==255).astype(np.float32)
        conf[dm==127]=weak_depth
        if augment_seed is not None and not jpg and rng.random()<.1:
            ok,encoded=cv.imencode('.jpg',cv.cvtColor(rgb,cv.COLOR_RGB2BGR),
                                    [cv.IMWRITE_JPEG_QUALITY,int(rng.integers(65,92))])
            if not ok:
                raise ValueError('JPEG augmentation failed')
            rgb=cv.cvtColor(cv.imdecode(encoded,cv.IMREAD_COLOR),cv.COLOR_BGR2RGB)
        rgb=rgb.astype(np.float32)/255
        if augment_seed is not None:
            if rng.random()<.20:
                rgb=np.power(rgb,rng.uniform(.8,1.25)).astype(np.float32)
            if self.templates['ir'] and mask.mean()>.9 and rng.random()<.10:
                mask[self._cutout('ir',rng,size)]=0
            if rng.random()<.02:
                conf.fill(0.)
            elif self.templates['depth'] and conf.mean()>.5 and rng.random()<.15:
                conf[self._cutout('depth',rng,size)]=0
        ir[mask==0]=0
        depth[conf==0]=0
        image=np.dstack((rgb,ir,depth,mask,conf)).astype(np.float32,copy=False)
        return dict(image_id=name, image=image, labels=boxes, channels=CHANNELS,
                    group=meta['scene_group'], window=tuple(map(int,rect)), flipped=flip,
                    depth_format=meta['source_format'], metadata=meta)
