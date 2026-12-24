"""A no-reference detector quality head and an additive cross-image quality correction."""
from fitdata71 import *
import torch,torch.nn as nn,torch.nn.functional as F,time
from scipy.special import expit,logit
from local68 import ramp
EPOCHS=13;BS=512;WEIGHT=np.array([.3,.3,.4]);VERS=7101
def tensors(q,i,j,z,route=False,mode='bits'):
    c,x,y,w,h,s=q[i,j].astype('d').T;raw=s.copy();s=np.sqrt(s) if route else s
    ok,scene,cc,center,edge,err,tex,seen,shift,over,score,bit,perm=z[:,:,:13].astype('d').transpose(2,0,1)
    if mode=='mask':bit=0*bit
    if mode=='shuffle':bit=perm
    if mode=='inverted':bit=-bit
    if mode=='wrong':over,score,bit=z[:,:,13:16].transpose(2,0,1)
    if mode=='teacher':bit=ramp(score,.22,.78)-ramp(.27-score,.08,.25)
    duplicate=np.zeros(len(i));crowd=duplicate.copy()
    for k in np.unique(i):
        m=np.flatnonzero(i==k);idx=j[m];a=ov(q[k,idx],q[k]);duplicate[m]=(a*(np.arange(100)<idx[:,None])).max(1);crowd[m]=(a*(np.arange(100)!=idx[:,None])*(q[k,:,5]>.12)).max(1)
    size=np.log(np.maximum(.001,np.sqrt(w*h)*1152)/64);aspect=np.log(w/h);border=np.minimum.reduce([x/w,(1-x)/w,y/h,(1-y)/h]).clip(0,2);prior=logit(s.clip(.018,.98))
    Q=np.c_[prior,prior**2/4,2*s-1,size,aspect,border-1,j/20.,duplicate*2,crowd,np.eye(12)[c.astype(int)]].clip(-4,4)
    geom=ok*ramp(over,.14,.58)*ramp(score,.02,.17)*ramp(scene,.49,.76)
    sim=.37*cc+.26*center+.37*edge;v=ramp(sim,.17,.71)*ramp(center,-.05,.41)*ramp(tex,1,10)*np.exp(-.35*err)
    m=geom*(.25+.75*v);token=np.stack([(scene-.75)*4,cc,center,edge,err,np.log1p(tex)-3,2*shift,2*over-1,2*score-1,bit,bit*score,bit*over,bit*v,sim,geom,v,over-score,m],2).clip(-3,3)
    gain=(duplicate<.55)*~np.isin(c,RARE)*ramp(raw,.008 if route else .05,.033 if route else .10)*ramp(1-raw,.03,.16)
    assert np.isfinite(token).all() and np.isfinite(Q).all();return tuple(torch.as_tensor(a,dtype=torch.float32) for a in [Q,token,m]),gain
class Quality(nn.Module):
    def __init__(self):
        super().__init__();self.query=nn.Sequential(nn.Linear(21,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU());self.base=nn.Linear(24,3)
        self.pair=nn.Sequential(nn.Linear(18+24,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU());self.gate=nn.Linear(16,1);self.residual=nn.Linear(16,3)
    def forward(self,q,t,w):
        x=self.query(q);base=self.base(x);z=self.pair(torch.cat((x.detach()[:,None,:].expand(-1,3,-1),t),-1))
        a=torch.exp(self.gate(z).squeeze(-1).clamp(-2.,2.))*w;att=a/(a.sum(1,keepdim=True)+1.e-6)
        res=(self.residual(z)*att[...,None]).sum(1);d=3.*torch.tanh(res/3.)*w.amax(1,keepdim=True)
        return base,base.detach()+d
@torch.no_grad()
def predict(net,t):
    net.eval();a,b=net(*t);return np.stack([a.sigmoid().numpy(),b.sigmoid().numpy()],1).astype('d')
def fit(tag,p,train,source):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);i,j,z,y,fold=train;t,g=tensors(p,i,j,z);target=torch.tensor(y);nets=[];rows=[];oof=np.zeros((len(i),2,3));when=time.monotonic()
    save=C/(tag+'_heads.pt');note=D/(tag+'_heads.json');key=dict(data=source,policy=sha(D/'frozen.sha256'),train=sha(D/'network71.py'))
    if note.exists():
        r=read(note);assert r['source']==key and sha(save)==r['models'];states=torch.load(save,map_location='cpu',weights_only=True);assert len(states)==5
        for state in states:
            model=Quality();model.load_state_dict(state);nets.append(model)
        return nets,r
    for h in range(5):
        torch.manual_seed(VERS+h);model=Quality();opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.03);idx=torch.tensor(np.flatnonzero(fold!=h));val=np.flatnonzero(fold==h);assert len(val)>0
        for ep in range(EPOCHS):
            if ep in (8,11):opt.param_groups[0]['lr']*=.35
            for keep in idx[torch.randperm(len(idx))].split(BS):
                opt.zero_grad(set_to_none=True);xx=[x[keep] for x in t];a,b=model(*xx);truth=target[keep];w=.5+1.5*xx[-1].amax(1,keepdim=True)
                loss=F.binary_cross_entropy_with_logits(a,truth)+(F.binary_cross_entropy_with_logits(b,truth,reduction='none')*w).mean();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
        oof[val]=predict(model,tuple(x[val] for x in t));nets.append(model);print(tag,h,len(val),round(time.monotonic()-when,1),flush=True)
    assert np.isfinite(oof).all();u=oof@WEIGHT;yy=y@WEIGHT
    for kind,mask in [('all',g>0),('local',(g>0)&(t[2].numpy().max(1)>.15)),('weak',(g>0)&(t[2].numpy().max(1)<=.15))]:
        for k,name in enumerate(['query','memory']):
            v=u[mask,k].clip(1e-6,1.-1.e-6);truth=yy[mask];rows.append(dict(role=kind,arm=name,n=int(mask.sum()),brier=float(np.mean((v-truth)**2)),logloss=float(np.mean(-truth*np.log(v)-(1-truth)*np.log1p(-v)))))
    table(D/(tag+'_oof.csv'),rows);atomic(save,lambda fd:torch.save([m.state_dict() for m in nets],fd));r=dict(source=key,models=sha(save),oof=sha(D/(tag+'_oof.csv')),parameters=sum(p.numel() for p in model.parameters()),heads=5,epochs=EPOCHS,seconds=round(time.monotonic()-when,1));dump(note,r);print(tag,r,flush=True);return nets,r
def apply(nets,q,i,j,z,route,mode):
    t,g=tensors(q,i,j,z,route,mode);v=np.mean([predict(n,t) for n in nets],0)@WEIGHT;est=logit(v.clip(.002,.998));d=(est[:,1]-est[:,0]).clip(-2.25,2.25);delta=np.zeros(q.shape[:2]);delta[i,j]=d*g*(.42 if route else .80);assert (delta[np.isin(q[:,:,0],RARE)]==0).all();return delta,v,t[-1].numpy().max(1)
