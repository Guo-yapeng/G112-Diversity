"""G83: multimodal zoom expert with an auxiliary dense query initializer on the encoded stride-8 grid."""
from data54 import acquire,g,split,PINS,r,O,space
from stem50 import a,I,m,decode,torch,np,event
from flow55 import read,sha,dump,atomic
from measure54 import read_pair,gt
import os,time,math,hashlib,sys,copy,cv2 as cv,datetime as dt,shutil
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import g21_ir
D=Path(os.environ['G83']);C=Path(os.environ['CACHE83']);SEED=8320;H=768;B=1280;MICRO=8;EPOCHS=7;LR=dict(dinov3=1.75e-6,detector=5.25e-5,sensors=.00011,focus=.00055)
END=dt.datetime.fromisoformat(os.environ['SPRINT_END_UTC']).timestamp();cv.setNumThreads(1)
def until(margin=1200):
    if time.time()>END-margin:raise TimeoutError('reserve deadline')
def check():
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,p=row.split('  ');assert sha(D/p)==h
    return sha(D/'frozen.sha256')
def identity(names):return hashlib.sha256(repr(names).encode()).hexdigest()
def roster(tag):
    if tag=='TestFull':tr=a.ALL;va=a.TEST;path=a.G29/'B/ema_020.pt';ema='9d2726bea20d33dc86adffbb31e58ffb1ac968bf71174a01b8bd3ae646fa112d'
    else:
        s=split(tag);tr=s['train'];va=s['val'];_,_,ema,_=read_pair(tag,20);path=(O/'B' if tag=='Hard' else Path(os.environ['CACHE54'])/tag)/'ema_020.pt'
    assert not set(tr)&set(va) and len(set(tr))==len(tr) and len(set(va))==len(va) and sha(path)==ema;return tr,va,path,ema
class Focus(nn.Module):
    def __init__(self):
        super().__init__();self.local=nn.Sequential(nn.Conv2d(224,80,1,bias=False),nn.GroupNorm(8,80),nn.SiLU(),nn.Conv2d(80,80,3,padding=1,groups=4,bias=False),nn.GroupNorm(8,80),nn.SiLU());self.heat=nn.Conv2d(80,12,1);self.route=nn.Conv2d(80,224,1,bias=False);nn.init.constant_(self.heat.bias,-4.3);nn.init.zeros_(self.route.weight)
    def forward(self,f):
        x=self.local(f);heat=self.heat(x);gain=.25+heat.sigmoid().amax(1,keepdim=True);return f+gain*self.route(x),heat
def build(path):
    net,criterion,proof=m.build(O/'deimv2',O/'model.safetensors',hw=(H,B));state=torch.load(path,map_location='cpu',weights_only=True);assert state['epoch']==20 and proof['sha256']==m.COCO_SHA256;w=state['ema']
    for k in ('detector.decoder.anchors','detector.decoder.valid_mask'):w[k]=net.state_dict()[k]
    net.load_state_dict(w,strict=True);net=net.cuda();opt=g.optimizer(net);net.focus=Focus().cuda();opt.add_param_group(dict(params=list(net.focus.parameters()),label='focus',lr=LR['focus'],weight_decay=.0001));ema=copy.deepcopy(net).eval().requires_grad_(False);return net,ema,criterion.train().cuda(),opt
def forward(net,x,y=None):
    rgb=net.detector.backbone(net._rgb(x));ir=net.ir(x[:,3:4],x[:,5:6],rgb);depth=net.depth(x[:,4:5],x[:,6:7],rgb);feat=list(net.detector.encoder([a0+b0+c for a0,b0,c in zip(rgb,ir,depth)]));feat[0],z=net.focus(feat[0]);return net.detector.decoder(feat,y),z
def target(y):
    out=np.zeros((12,H//8,B//8),'f');dim=np.array([B//8,H//8]);
    for label,cx,cy,w,h in y:
        ix,iy=np.minimum((np.array([cx,cy])*dim).astype(int),dim-1);sx,sy=np.clip(np.array([w,h])*dim*.14,.8,5.5);xx,yy=np.ceil(3*np.array([sx,sy])).astype(int);l,r=max(0,ix-xx),min(B//8,ix+xx+1);u,d=max(0,iy-yy),min(H//8,iy+yy+1);v=out[int(label),u:d,l:r];z=np.exp(-.5*(((np.arange(l,r)-ix)/sx)**2+((np.arange(u,d)[:,None]-iy)/sy)**2));np.maximum(v,z,out=v)
    return out
def auxloss(z,t):
    z=z.float();q=z.sigmoid();pos=(t==1);w=(1-t)**4;return (pos*(1-q)**2*F.softplus(-z)+w*q**2*F.softplus(z)).sum()/pos.sum().clamp_min(1)
def project(d,region,flip):
    col,ir,dep,im,dm,lo,hi,jpg=d;x,y,w,h=region
    def rz(a0,how=cv.INTER_NEAREST_EXACT):return cv.resize(a0[y:y+h,x:x+w],(B,H),interpolation=how)
    out=np.empty((7,H,B),'f');out[:3]=rz(col,cv.INTER_AREA if w>B else cv.INTER_LINEAR).transpose(2,0,1);out[:3]/=255.;out[5]=rz(im)==255;out[6]=rz(dm)==255;out[3]=a.m.ir_values(rz(ir),lo,hi)*out[5];out[4]=a.m.depth_values(rz(dep),jpg)*out[6];return out[:,:,::-1].copy() if flip else out
def sample(row):
    n,ep,j=row;data,y,_=bank[n];h,w=data[0].shape[:2];dim=np.array([w,h]);rng=np.random.default_rng([SEED,ep,j]);loc=y[:,1:3]*dim;rad=y[:,3:5]*dim*.5;wt=np.array([.65,1.55,.7,1.,2.2,1.25,.9,1.75,2.1,2.2,1.25,2.4])[y[:,0].astype(int)];wt*=np.clip((y[:,3]*y[:,4]*600)**(-.23),.65,2.2);idx=rng.choice(len(y),p=wt/wt.sum());rect=(0,0,w,h);z=y.copy()
    if rng.random()<.91:
        for rep in range(28):
            rate=rng.uniform(.355,.76);dim2=np.rint(dim*[rate,rate*rng.uniform(.94,1.18)]).astype(int);start=np.rint(loc[idx]-dim2*rng.uniform(.13,.87,size=2)).astype(int).clip(0,dim-dim2);lt=np.maximum(loc-rad,start);rb=np.minimum(loc+rad,start+dim2);frac=(rb-lt).clip(0).prod(1)/(4*rad.prod(1))
            if frac[idx]<.95 or ((frac>.045)&(frac<.61)).any():continue
            keep=frac>=.61;z=y[keep].copy();z[:,1:3]=((lt[keep]+rb[keep])*.5-start)/dim2;z[:,3:5]=(rb[keep]-lt[keep])/dim2;rect=(*start,*dim2);break
    flip=rng.random()<.5;x=project(data,rect,flip)
    if flip:z[:,1]=1.-z[:,1]
    if ep<6:
        if rng.random()<.28:np.power(x[:3],rng.uniform(.78,1.26),out=x[:3])
        if rng.random()<.13:
            k=rng.choice([3,4]);x[k]=0;x[k+2]=0
    assert len(z)>0 and np.isfinite(z).all() and (z[:,3:]>0).all();return x,z.astype('f'),target(z),int(rect[2]!=w)
def update(model,rows,j,steps,ep):
    net,ema,loss,opt=model;opt.zero_grad(set_to_none=True);scale=(.12+.88*min(1,j/32))*(.16+.84*.5*(1+math.cos(math.pi*max(0,(j/steps-1)/(EPOCHS-1)))))
    for group in opt.param_groups:group['lr']=LR[group['label']]*scale
    stats=[]
    for off in range(0,16,MICRO):
        r0=rows[off:off+MICRO];x=torch.from_numpy(np.stack([u[0] for u in r0])).cuda();hm=torch.from_numpy(np.stack([u[2] for u in r0])).cuda();ts=torch.from_numpy(np.concatenate([u[1] for u in r0])).cuda();y=[dict(boxes=v[:,1:].contiguous(),labels=v[:,0].long()) for v in ts.split([len(u[1]) for u in r0])]
        with torch.autocast('cuda',dtype=torch.bfloat16):out,z=forward(net,x,y)
        det=m.loss(loss,out,y,20+ep-1);aux=auxloss(z,hm);total=(det+.155*aux)*(MICRO/16);total.backward();stats.append([float(det.detach()),float(aux.detach()),len(ts),sum(u[3] for u in r0)]);del out,z,total,x,det,aux,hm,y
    if j==1:
        grad=[float(u.weight.grad.norm()) for u in [net.ir.residuals[0],net.depth.residuals[0],net.focus.heat,net.focus.route]];assert min(grad)>0 and np.isfinite(grad).all();event('grad',branches=grad)
    norm=nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True);opt.step();g.update(ema,net,j);return np.r_[np.mean(stats,0),float(norm),scale]
def start():
    until();lock=acquire();r.environment(SEED);torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True;event('device',name=torch.cuda.get_device_name(),free=space(),torch=torch.__version__);return lock
def smoke():
    global bank
    lock=start();ns,_,path,ema=roster('Distribution');names=ns[::37][:32];bank=a.load(names);model=build(path);g.p.trainmode(model[0]);tic=time.monotonic();
    for j in range(2):
        batch=[sample((n,1,i+j*16)) for i,n in enumerate(names[16*j:16*j+16])];k=update(model,batch,j+1,84,1);event('smoke',values=k.tolist(),sec=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()/2**30)
    with torch.inference_mode():
        p,v=forward(model[1],torch.from_numpy(np.stack([u[0] for u in batch[:4]])).cuda());q=np.array(decode(p));assert q.shape==(4,100,6) and np.isfinite(q).all() and torch.isfinite(v).all();event('smoke_done',shape=list(v.shape))
if __name__=='__main__':smoke()
