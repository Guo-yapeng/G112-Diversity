"""Fresh v2 reads, common deterministic views, and controlled modality ablations."""
from collections import Counter
import hashlib
import math
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import v2_entry as v

EXPERIMENTS = {
    'E01': ('rgb', False, False),
    'E02': ('rgb_ir', False, False),
    'E03': ('rgb_depth', False, False),
    'E04': ('gated', False, False),
    'E05': ('gated', True, False),
    'E06': ('gated', True, True),
}
HEIGHT, WIDTH = 576, 1024
BUDGET = 1344  # 1,333 unique train images before rebalancing; 84 steps of 16.
require = v.require


def train_view(ds, index, epoch, occurrence, seed, degrade):
    # The generic v2 augment_seed couples geometry with sensor noise. Keep the
    # common transformations identical across all six experiments instead.
    sample = ds.get(index, width=WIDTH, augment_seed=None, weak_depth=0.)
    x, labels = sample['image'], sample['labels'].copy()
    rng = np.random.default_rng([seed, epoch, index, occurrence, 0])
    if rng.random() < .25:
        from train_prep.dataset import _crop
        (l,t,r,b), labels = _crop(labels, WIDTH, HEIGHT, rng)
        if (l,t,r,b) != (0,0,WIDTH,HEIGHT):
            roi = x[t:b,l:r]
            rgb = cv2.resize(roi[:,:,:3], (WIDTH,HEIGHT), interpolation=cv2.INTER_LINEAR)
            aux = cv2.resize(roi[:,:,3:], (WIDTH,HEIGHT), interpolation=cv2.INTER_NEAREST_EXACT)
            x = np.dstack((rgb,aux))
    if rng.random() < .5:
        x = x[:,::-1].copy()
        labels[:,1] = 1. - labels[:,1]
    if sample['depth_format']=='png' and rng.random() < .10:
        bgr = (np.clip(x[:,:,:3],0,1)*255).round().astype(np.uint8)[:,:,::-1]
        ok, blob = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(65,93))])
        require(ok,'JPEG transform')
        x[:,:,:3] = cv2.imdecode(blob,cv2.IMREAD_COLOR)[:,:,::-1].astype('f')/255
    if rng.random() < .20:
        x[:,:,:3] = np.power(x[:,:,:3],rng.uniform(.8,1.25))
    if degrade:
        noise = np.random.default_rng([seed, epoch, index, occurrence, 1])
        for key,val,mask,p in [('ir',3,5,.10),('depth',4,6,.15)]:
            if noise.random() < .02:
                x[:,:,mask] = 0
            elif ds.templates[key] and noise.random() < p:
                x[:,:,mask][ds._cutout(key,noise,(WIDTH,HEIGHT))] = 0
            x[:,:,val] *= x[:,:,mask]
    require(len(labels)>0 and np.all(labels[:,3:] > 0),'Empty target after transform')
    require(np.all(labels[:,1:3]-labels[:,3:]/2 >= -1e-7) and
            np.all(labels[:,1:3]+labels[:,3:]/2 <= 1+1e-7),'Non-normalized train box')
    target = dict(labels=torch.as_tensor(labels[:,0],dtype=torch.int64),
                  boxes=torch.as_tensor(labels[:,1:],dtype=torch.float32),
                  name=sample['image_id'], group=sample['group'], depth_format=sample['depth_format'])
    return torch.from_numpy(x).permute(2,0,1).contiguous(),target


class TrainingViews:
    def __init__(self, train, seed, degrade):
        require(train.split=='train' and train.out==v.V2, 'v2 train roster required')
        self.ds,self.seed,self.degrade = train,seed,degrade

    def __getitem__(self,key):
        i,ep,occ = key
        return train_view(self.ds,i,ep,occ,self.seed,self.degrade)

    def __len__(self):
        return len(self.ds)


class ViewOrder:
    """Epoch and occurrence travel in the index so persistent workers never reuse stale seeds."""
    def __init__(self, train, seed, balanced):
        self.ds,self.seed,self.balanced = train,seed,balanced
        self.keys=[]

    def reset(self,epoch,probe=False):
        rng = np.random.default_rng([self.seed,epoch,113])
        names = self.ds.names
        if probe:
            ordered = sorted(range(len(names)),key=lambda i:-int(self.ds.info[names[i]]['output_boxes']))
            ids = ordered[:8] + [i for i in ordered if names[i].endswith('.jpg')][:4]+ordered[8:12]
        else:
            ids = self.ds.epoch_indices(self.seed+epoch, balance=self.balanced)
            counts = Counter(ids)
            if len(ids)>BUDGET:
                # Keep the selected repeated views. Only trim randomly chosen
                # singletons from the base roster, at a fixed optimizer budget.
                singles = [i for i in ids if counts[i]==1]
                drop = set(rng.choice(singles, len(ids)-BUDGET, replace=False))
                ids = [i for i in ids if i not in drop]
            elif len(ids)<BUDGET:
                groups = [self.ds.info[n]['scene_group'] for n in names]
                used = {groups[i] for i,c in counts.items() if c>1}
                for i in rng.permutation(len(names)):
                    if groups[i] not in used:
                        ids.append(int(i))
                        used.add(groups[i])
                    if len(ids)==BUDGET:
                        break
            require(len(ids)==BUDGET and max(Counter(ids).values())<=2,'Sampling budget')
            rng.shuffle(ids)
        occur = Counter()
        self.keys=[]
        for i in ids:
            self.keys.append((i,epoch,occur[i]))
            occur[i]+=1
        return dict(samples=len(ids), unique=len(occur), repeated=len(ids)-len(occur),
                    order_sha256=hashlib.sha256(np.asarray(self.keys,dtype='<i8').tobytes()).hexdigest())

    def __len__(self):
        return len(self.keys)

    def __iter__(self):
        return iter(self.keys)


def worker_init(worker):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)


def make_loader(data,batch,workers,seed,sampler=None):
    opts=dict(persistent_workers=True, prefetch_factor=2, multiprocessing_context='spawn') if workers else {}
    return DataLoader(data,batch_size=batch,num_workers=workers,worker_init_fn=worker_init,
                      sampler=sampler,shuffle=False,drop_last=False,pin_memory=True,
                      collate_fn=v.collate, generator=torch.Generator().manual_seed(seed),**opts)


def prediction(model, x, mode, targets=None):
    if mode=='rgb':
        return model.gated.detector(x[:,:3],targets)
    if mode in ('rgb_ir','rgb_depth'):
        drop = (4,6) if mode=='rgb_ir' else (3,5)
        x = x.clone()
        x[:,drop]=0
    else:
        require(mode=='gated','Unknown modality')
    return model(x,targets)
