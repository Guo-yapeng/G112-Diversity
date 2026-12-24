"""Pack all 2000 fresh v2 inputs in read-only RAM. No previous session or split is opened."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,mmap,os,shutil,tempfile,time
from pathlib import Path
import cv2
import numpy as np
import v2_entry as v
from v2_entry import require
from s2_fast_io import H,W,GIB,STRIDE,arrays,unpack,RamSet,load
from s2_views import train_view
from full_sampler import N,roster

class FullSession:
    def __init__(self,base):
        from train_prep.dataset import _boxes
        start=time.monotonic()
        roster(base)
        require(base.out==v.V2 and base.source==v.RAW,'Not v2')
        size=N*STRIDE
        require(shutil.disk_usage('/dev/shm').free>size+8*GIB,'Insufficient shared memory')
        limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
        current=int(Path('/sys/fs/cgroup/memory.current').read_text())
        require(limit=='max' or int(limit)-current>size+22*GIB,'Insufficient system memory')
        self.offsets={'full':0}
        self.items={'full':[]}
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        dig=hashlib.sha256()
        classes=np.zeros(12,dtype=np.int64)
        with tempfile.TemporaryFile(dir='/dev/shm') as tmp:
            os.posix_fallocate(tmp.fileno(),0,size)
            with mmap.mmap(tmp.fileno(),size,access=mmap.ACCESS_WRITE) as mem:
                def build(i):
                    s=base.get(i,width=W,augment_seed=None,weak_depth=0.)
                    name=base.names[i]
                    y=_boxes(v.V2/'labels'/Path(name).with_suffix('.txt'))
                    require(name==s['image_id'] and s['channels']==v.CHANNELS and np.array_equal(s['labels'],y)
                            and len(y)==int(base.info[name]['output_boxes'])>0,'Invalid v2 image or label')
                    x=s.pop('image')
                    require(x.shape==(H,W,7) and x.dtype==np.float32,'Layout')
                    rgb,aux,masks=arrays(mem,i)
                    rgb[:]=np.rint(x[:,:,:3]*255).astype('uint8')
                    aux[:]=x[:,:,3:5]
                    masks[:]=x[:,:,5:]
                    require(np.array_equal(x.view('u4'),unpack(mem,i).view('u4')),'Non-exact RAM')
                    h=hashlib.sha256(x)
                    h.update(y.tobytes())
                    return s,h.digest()
                with ThreadPoolExecutor(5) as pool:
                    for i,(s,h) in enumerate(pool.map(build,range(N)),1):
                        self.items['full'].append(s)
                        dig.update(s['image_id'].encode())
                        dig.update(h)
                        classes+=np.bincount(s['labels'][:,0].astype(int),minlength=12)
                        if i%250==0: print('full v2 RAM',i,round(time.monotonic()-start,1),flush=True)
            self.backing=open('/proc/self/fd/'+str(tmp.fileno()),'rb')
        self.path=f'/proc/{os.getpid()}/fd/{self.backing.fileno()}'
        self.digest=dig.hexdigest()
        require(classes.sum()==14498 and classes.min()>0,'Invalid full class coverage')
        self.info=dict(images=N,boxes=int(classes.sum()),classes=classes.tolist(),raw_bitwise_equal=True,
                       seconds=round(time.monotonic()-start,2),bytes=size,sha256=self.digest)
    def apply(self,base):
        require(base.split=='full' and base.out==v.V2 and [it['image_id'] for it in self.items['full']]==base.names,'Bad RAM roster')
        return RamSet(base,self)
    def close(self): self.backing.close()

class FullViews:
    def __init__(self,base,store):
        self.ds=store.apply(base)
    def __len__(self): return len(self.ds)
    def __getitem__(self,key):
        return train_view(self.ds,*key,42,(H,W))
