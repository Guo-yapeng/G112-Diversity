"""Fresh v2 frame store. Independent train / validation and full / test pairs."""
import sys,os,hashlib,json,cv2 as cv,time,csv,random,math,fcntl,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/ML_test/v2_workspace')
sys.path.insert(0,str(W))
import g21_ir
from train_prep import modalities as m
cv.setNumThreads(1)
G28=Path(os.environ['G28'])
G29=Path(os.environ['G29'])
DATA=W.parent/'datasets'
V=W/'processed_data/v2'
info={r['image_id']:r for r in csv.DictReader((V/'metadata/images.csv').open(encoding='utf-8-sig'))}
F=json.loads((G28/'B/roster.json').read_text())
ALL=json.loads((G29/'B/roster.json').read_text())['names']
VAL=F['val']
TR=F['train']
TEST=sorted(p.name for p in (DATA/'test/visible').glob('*') if p.suffix in ('.jpg','.png'))
assert set(TR)|set(VAL)==set(info)==set(ALL) and (len(TR),len(VAL),len(ALL),len(TEST))==(1333,667,2000,1000)
assert set(VAL)=={n for n,r in info.items() if r['val_fold']=='0'}
assert not {info[n]['scene_group'] for n in VAL}&{info[n]['scene_group'] for n in TR}
assert not set(TEST)&set(info)
H,B=512,896
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def event(kind,**kw):
    print(json.dumps({'time':time.strftime('%F %T'),'event':kind,**kw},ensure_ascii=False),flush=True)
def grab(n):
    train=n in info
    data,dig=g21_ir.unpack(DATA/('train' if train else 'test'),n)
    if train:
        for typ,mask in zip(('infrared','depth'),data[3:5]):
            assert np.array_equal(mask,cv.imread(str(V/'masks'/typ/Path(n).with_suffix('.png')),0)),n
        p=V/'labels'/Path(n).with_suffix('.txt')
        ann=np.fromstring(p.read_text(encoding='utf-8-sig'),sep=' ').reshape(-1,5)
        assert len(ann)>0 and (ann[:,3:]>0).all()
        dig+=sha(p),
    else:ann=None
    return data,ann,dig
def load(names):
    now=time.monotonic()
    with ThreadPoolExecutor(9) as pool:
        bank=dict(zip(names,pool.map(grab,names)))
    h=hashlib.sha256()
    for n,(d,y,dig) in bank.items():
        h.update((n+' '+','.join(dig)+'\n').encode())
    event('data',images=len(bank),seconds=round(time.monotonic()-now,1),sha256=h.hexdigest())
    return bank
def project(d,r,flip):
    rgb,ir,dep,im,dm,lo,hi,jpg=d
    x,y,w,h=r
    def resize(a,mode=cv.INTER_NEAREST_EXACT):
        return cv.resize(a[y:y+h,x:x+w],(B,H),interpolation=mode)
    out=np.empty((7,H,B),np.float32)
    out[:3]=resize(rgb,cv.INTER_LINEAR).transpose(2,0,1)
    out[:3]*=1/255
    out[5]=resize(im)==255
    out[6]=resize(dm)==255
    out[3]=m.ir_values(resize(ir),lo,hi)*out[5]
    out[4]=m.depth_values(resize(dep),jpg)*out[6]
    return out[:,:,::-1].copy() if flip else out
def train_sample(arg):
    bank,n,seed=arg
    rng=np.random.default_rng(seed)
    d,a,_=bank[n]
    h,w=d[0].shape[:2]
    dim=np.array([w,h])
    p=a[:,1:3]*dim
    radius=a[:,3:]*dim*.5
    weak=np.isin(a[:,0],(4,8,9))
    opt=np.flatnonzero(weak) if weak.any() and rng.random()<.78 else np.arange(len(a))
    idx=rng.choice(opt)
    rect=(0,0,w,h)
    y=a.copy()
    # Reject unsafe cuts. A small sliver (<3%) may be omitted. Larger fragments keep >=70%.
    if rng.random()<.89:
        for k in range(22):
            size=np.rint(dim*rng.uniform(.41,.73)).astype(int)
            start=np.rint(p[idx]-size*rng.uniform(.08,.92,size=2)).astype(int).clip(0,dim-size)
            lt=np.maximum(p-radius,start)
            rb=np.minimum(p+radius,start+size)
            frac=(rb-lt).clip(0).prod(1)/(4*radius.prod(1))
            if frac[idx]<.9 or ((frac>.03)&(frac<.70)).any():continue
            sel=frac>=.7
            y=a[sel].copy()
            y[:,1:3]=((lt[sel]+rb[sel])*.5-start)/size
            y[:,3:]=(rb[sel]-lt[sel])/size
            rect=(*start,*size)
            break
    flip=rng.random()<.5
    image=project(d,rect,flip)
    if flip:y[:,1]=1-y[:,1]
    if rng.random()<.25:np.power(image[:3],rng.uniform(.8,1.25),out=image[:3])
    assert np.isfinite(y).all() and (y[:,3:]>0).all()
    return image,y,rect[2]!=w
def eval_sample(arg):
    bank,n,j,flip=arg
    d=bank[n][0]
    h,w=d[0].shape[:2]
    a,b=round(w*.58),round(h*.58)
    rect=((j%2)*(w-a),(j//2)*(h-b),a,b)
    return project(d,rect,flip),np.array(rect)/[w,h,w,h]
if __name__=='__main__':
    start=time.time()
    lock=(W/'stage1/single_gpu.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    event('launch',pid=os.getpid(),free_GiB=round(shutil.disk_usage(D).free/2**30,2),data_sha=sha(__file__))
    bank=load(ALL)
    assert [sum(len(bank[n][1]) for n in names) for names in (TR,VAL)]==[9910,4588]
    event('verified',masks=4000,fold_train=len(TR),validation=len(VAL))
    while not (D/'start').is_file():
        if time.time()>start+660:raise TimeoutError()
        time.sleep(.5)
    from learn43 import train
    train(bank,start)

