# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from scipy.special import expit
from scipy.special import logit
import numpy as np
from .chips80 import size as size
from . import focus86 as f
from .probe55 import ov as ov
from .local68 import ramp as ramp
RARE=[7, 11]
def insert(p,inputs,route,policy):
    if inputs is None:return p,0
    b,raw,hit,lead,quality,multi,match,basic,order,over,i,same=inputs;threshold={'wide':.077,'strict':.225}.get(policy,.135);selected=basic&(quality>threshold)&(hit<(.94 if policy=='wide' else .89))
    if policy=='strict':selected&=(match>.72)&(hit<.86)
    elif policy=='distant':selected&=same<.66
    elif policy=='small':selected&=size(b)<64
    elif policy=='large':selected&=size(b)>=64
    elif policy=='repeat':selected&=multi>.11
    elif policy=='local':selected&=i!=0
    keep=[];used=set()
    for j in order[selected[order]]:
        if lead[j] in used or (keep and over[j,keep].max()>.46):continue
        used.add(lead[j]);keep.append(j)
        if len(keep)>=(2 if policy=='two' else 5):break
    if not keep:return p,0
    y=p.copy();sel=np.asarray(keep);targets=lead[sel];rows=(raw if policy=='single' else b)[sel].copy();conf=quality[sel];prior=p[targets,5];score=.003+.105*conf**1.39 if route else .042+.336*conf**1.27;score*=dict(low=.54,high=1.73).get(policy,1.);rows[:,5]=np.minimum(score,.68*prior)
    if policy=='replace':y[targets,1:5]=.62*y[targets,1:5]+.38*rows[:,1:5];n=len(keep)
    elif policy=='score':y[targets,5]=expit(logit(prior.clip(1.e-9,1-1.e-9))+.56*conf);n=len(keep)
    else:
        available=np.flatnonzero(~np.isin(p[:,0],RARE)&(p[:,5]<(.005 if route else .036)))[::-1];n=min(len(available),len(keep));ok=rows[:n,5]>p[available[:n],5];y[available[:n][ok]]=rows[:n][ok];n=int(ok.sum())
    return y[np.argsort(-y[:,5],kind='stable')],n

def detect(p,v,r,route):
    vis=f.edge(v,r[:,None]);valid=(vis>.115)&(v[:,:,5]>.084)&~np.isin(v[:,:,0],RARE)&(np.arange(len(v))[:,None]%2==0);i,j=np.where(valid)
    if not len(i):return None
    a=v[i,j];q=v[i+1];o=f.pair_ov(a[:,None,:],q);pick=(o**1.75*(.01+q[:,:,5])**.6*(vis[i+1]>.106)).argmax(1);t=np.arange(len(i));b=q[t,pick];match=o[t,pick];good=(match>.51)&(b[:,5]>.067)&(vis[i+1,pick]>.106);a,b,match,i=(x[good] for x in (a,b,match,i))
    if not len(i):return None
    hm=np.sqrt(a[:,6]*b[:,6]);sc=np.sqrt(a[:,5]*b[:,5]);rel=sc*(.71+.29*ramp(hm,.024,.51))*(.53+.47*ramp(match,.55,.89));box=(a[:,:6]+b[:,:6])*.5;unmerged=box.copy();agreement=ov(box,box);peer=(i[:,None]!=i[None])&(agreement>.68);multi=(peer*rel[None,:]).max(1);w=(np.eye(len(i))+peer)*agreement**2.5*rel[None];box[:,1:5]=(w@box[:,1:5])/w.sum(1,keepdims=True).clip(1.e-9);confidence=rel+.38*multi*(1.-rel);cross=ov(box,p);leader=(cross**1.36*(.055+p[:,5])**.79).argmax(1);ix=np.arange(len(box));hit=cross[ix,leader];strongest=p[leader,5];over=cross.max(1);clash=f.iou(box,p)*(p[None,:,0]!=box[:,None,0])*p[None,:,5];novel=(1.-.50*ramp(over,.69,.94));same=(cross*(p[None,:,5]>(.039 if route else .14))).max(1);quality=confidence*novel*(1.-.55*ramp(clash.max(1),.15,.48));basic=(strongest>(.044 if route else .149))&(hit>.28)&(hit<.947)&(over<.961)&(clash.max(1)<.53);order=np.argsort(-quality,kind='stable');return box,unmerged,hit,leader,quality,multi,match,basic,order,ov(box,box),i,same

