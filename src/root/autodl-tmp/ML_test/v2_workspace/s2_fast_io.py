"""Private RAM for one verified 1536x864 v2 session, before any augmentation."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import mmap
import os
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import v2_entry as v
from v2_batches import worker_init
from s2_views import TrainingViews

H,W=864,1536
N=H*W
STRIDE=N*13
GIB=2**30
require=v.require


def arrays(mem,index):
    # Two float32 auxiliary planes, exact uint8 source RGB and binary masks.
    start=index*STRIDE
    aux=np.ndarray((H,W,2),np.float32,buffer=mem,offset=start)
    rgb=np.ndarray((H,W,3),np.uint8,buffer=mem,offset=start+8*N)
    masks=np.ndarray((H,W,2),np.uint8,buffer=mem,offset=start+11*N)
    return rgb,aux,masks


def unpack(mem,index):
    rgb,aux,masks=arrays(mem,index)
    x=np.empty((H,W,7),np.float32)
    # The same single float32 division by 255 as in PreparedTrain.get.
    x[:,:,:3]=rgb.astype(np.float32)/255
    x[:,:,3:5]=aux
    x[:,:,5:]=masks
    return x


class RamSet:
    def __init__(self,base,store):
        self.split=base.split
        self.names=base.names
        self.info=base.info
        self.templates=base.templates
        self.out=base.out
        self.path=store.path
        self.offset=store.offsets[self.split]
        self.items=store.items[self.split]
        self.mem=None

    def __getstate__(self):
        return dict(self.__dict__,mem=None)

    def __len__(self):
        return len(self.names)

    def get(self,index,width=None,augment_seed=None,weak_depth=0.):
        require(width==W and augment_seed is None and weak_depth==0.,'RAM request differs from preflight')
        if self.mem is None:
            with open(self.path,'rb') as stream:
                self.mem=mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ)
        sample=self.items[index]
        require(sample['image_id']==self.names[index],'Name mismatch in RAM')
        return dict(sample,image=unpack(self.mem,self.offset+index),labels=sample['labels'].copy())


class SessionViews:
    def __init__(self,train,val,progress=print,threads=5):
        start=time.monotonic()
        require(train.split=='train' and val.split=='val' and train.out==val.out==v.V2,
                'Expected the two v2 partitions')
        require(not set(train.names)&set(val.names),'Name overlap')
        require((len(train),len(val))==(1333,667),'Wrong fold size')
        self.offsets={'train':0,'val':len(train)}
        self.items={}
        size=(len(train)+len(val))*STRIDE
        require(shutil.disk_usage('/dev/shm').free>size+8*GIB,'Insufficient shared memory')
        limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
        current=int(Path('/sys/fs/cgroup/memory.current').read_text())
        require(limit=='max' or int(limit)-current>size+22*GIB,'Insufficient host memory')
        self.backing=tempfile.TemporaryFile(dir='/dev/shm')
        os.posix_fallocate(self.backing.fileno(),0,size)
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        dig=hashlib.sha256()
        with mmap.mmap(self.backing.fileno(),size,access=mmap.ACCESS_WRITE) as mem:
            for base in (train,val):
                partition=base.split
                data=[]
                def build(i):
                    j=self.offsets[partition]+i
                    sample=base.get(i,width=W,augment_seed=None,weak_depth=0.)
                    image=sample.pop('image')
                    require(image.shape==(H,W,7) and image.dtype==np.float32,'Unexpected v2 layout')
                    rgb,aux,masks=arrays(mem,j)
                    rgb[:]=np.rint(image[:,:,:3]*255).astype('uint8')
                    aux[:]=image[:,:,3:5]
                    masks[:]=image[:,:,5:]
                    same=np.array_equal(image.view('u4'),unpack(mem,j).view('u4'))
                    require(same,'RAM roundtrip differs at '+sample['image_id'])
                    h=hashlib.sha256(image)
                    h.update(sample['labels'].tobytes())
                    return sample,h.digest()
                with ThreadPoolExecutor(threads) as executor:
                    for i,(sample,digest) in enumerate(executor.map(build,range(len(base))),1):
                        data.append(sample)
                        dig.update(sample['image_id'].encode())
                        dig.update(digest)
                        if i%250==0 or i==len(base):
                            progress('ram',partition,i,round(time.monotonic()-start,1))
                self.items[partition]=data
        # Discard the writable handle. The new handle lives only for this process.
        ro=open('/proc/self/fd/'+str(self.backing.fileno()),'rb')
        self.backing.close()
        self.backing=ro
        self.path=f'/proc/{os.getpid()}/fd/{ro.fileno()}'
        self.digest=dig.hexdigest()
        self.info=dict(images=len(train)+len(val),raw_bitwise_equal=True,
                       seconds=round(time.monotonic()-start,2),bytes=size,sha256=self.digest)

    def apply(self,base):
        require(base.out==v.V2 and base.split in self.items,'Unexpected data')
        require([it['image_id'] for it in self.items[base.split]]==base.names,'Order changed')
        return RamSet(base,self)

    def close(self):
        self.backing.close()


def load(data,batch,workers,seed,sampler=None,prefetch=2,pin=True):
    return DataLoader(data,batch_size=batch,sampler=sampler,shuffle=False,drop_last=False,
                      num_workers=workers,pin_memory=pin,persistent_workers=True,
                      multiprocessing_context='spawn',prefetch_factor=prefetch,
                      worker_init_fn=worker_init,collate_fn=v.collate,
                      generator=torch.Generator().manual_seed(seed))
