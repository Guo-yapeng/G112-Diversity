"""Resolution travels with each spawned worker. Keep the phase 1 RGB transforms."""
import cv2
import numpy as np
import torch
import v2_entry as v
from v2_entry import require


def train_view(ds, index, epoch, occurrence, seed, shape):
    height,width=shape
    sample = ds.get(index, width=width, augment_seed=None, weak_depth=0.)
    x, labels = sample['image'], sample['labels'].copy()
    rng = np.random.default_rng([seed, epoch, index, occurrence, 0])
    if rng.random() < .25:
        from train_prep.dataset import _crop
        (l,t,r,b), labels = _crop(labels, width, height, rng)
        if (l,t,r,b) != (0,0,width,height):
            roi = x[t:b,l:r]
            rgb = cv2.resize(roi[:,:,:3], (width,height), interpolation=cv2.INTER_LINEAR)
            aux = cv2.resize(roi[:,:,3:], (width,height), interpolation=cv2.INTER_NEAREST_EXACT)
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
    require(x.shape==(height,width,7),'Unexpected v2 view shape')
    require(len(labels)>0 and np.all(labels[:,3:] > 0),'Empty target after transform')
    require(np.all(labels[:,1:3]-labels[:,3:]/2 >= -1e-7) and
            np.all(labels[:,1:3]+labels[:,3:]/2 <= 1+1e-7),'Non-normalized train box')
    target = dict(labels=torch.as_tensor(labels[:,0],dtype=torch.int64),
                  boxes=torch.as_tensor(labels[:,1:],dtype=torch.float32),
                  name=sample['image_id'], group=sample['group'], depth_format=sample['depth_format'])
    return torch.from_numpy(x).permute(2,0,1).contiguous(),target


class TrainingViews:
    def __init__(self, train, seed, shape):
        require(train.split=='train' and train.out==v.V2, 'v2 train roster required')
        self.ds,self.seed,self.shape = train,seed,shape

    def __getitem__(self,key):
        i,ep,occ = key
        return train_view(self.ds,i,ep,occ,self.seed,self.shape)

    def __len__(self):
        return len(self.ds)
