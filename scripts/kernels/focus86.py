# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from .candidates45 import iou as iou
import numpy as np
from .probe55 import ov as ov
from .local68 import ramp as ramp
from .chips80 import size as size
from .candidates45 import corners as corners
RARE=[7, 11]
def fresh(p,v,roi,route):
    # Seed from an independent crop. A seed also needs a nontruncated confirmation in the mirrored view.
    vis=edge(v,roi[:,None,:]);mask=(v[:,:,5]>.10)&(vis>.10)&(size(v)<105)&~np.isin(v[:,:,0],RARE);mask[:2]=False;mask[1::2]=False;vi,ji=np.where(mask);empty=np.empty((0,6))
    if not len(vi):return empty
    a=v[vi,ji];b=v[vi+1];geom=pair_ov(a[:,None,:],b);match=(geom**1.4*np.sqrt(b[:,:,5])*(vis[vi+1]>.1)).argmax(1);idx=np.arange(len(a)),match;u=b[idx];h=geom[idx];s=np.sqrt(a[:,5]*u[:,5]);ht=np.sqrt(a[:,6]*u[:,6]);ok=(h>.48)&(u[:,5]>.048)&(vis[vi+1,match]>.10);x=a[:,:6].copy();x[:,1:5]=.5*(a[:,1:5]+u[:,1:5]);q=s*(.69+.31*ramp(ht,.06,.58))*(.75+.25*ramp(h,.46,.80));x=x[ok];q=q[ok];vi=vi[ok]
    if not len(q):return empty
    cover=ov(x,p);known=cover.max(1);conflict=(iou(x,p)*p[:,5]).max(1);cross=ov(x,x);peer=((cross>.43)*(vi[:,None]!=vi[None,:])*q).max(1);quality=q+.44*peer*(1-q);keep=(known<.36)&(conflict<.31)&(quality>.123);order=np.argsort(-quality,kind='stable');ids=[]
    for j in order[keep[order]]:
        if ids and cross[j,ids].max()>.29:continue
        ids.append(j)
        if len(ids)==6:break
    x=x[ids];q=quality[ids];x[:,5]=(.006+.31*q**1.46 if route else .020+.55*q**1.32);return x

def edge(p,roi):
    # Reject crops touching artificial edges, but not the edge of the original image.
    a,b=roi[...,:2],roi[...,:2]+roi[...,2:];x=corners(p);lo=(x[...,:2]-a)/p[...,3:5];hi=(b-x[...,2:])/p[...,3:5];return np.minimum(np.where(a>.0001,lo,3),np.where(b<.9999,hi,3)).min(-1)

def pair_ov(a,b):
    x,y=corners(a),corners(b);u=np.maximum(0,np.minimum(x[...,2:],y[...,2:])-np.maximum(x[...,:2],y[...,:2])).prod(-1);return u/(a[...,3:5].prod(-1)+b[...,3:5].prod(-1)-u).clip(1.e-12)*(a[...,0]==b[...,0])

def matches(a,v,roi):
    n=len(a);s=v[:,:,5];flat=v.reshape(-1,7);view=np.arange(12)[None,:];geom=iou(a,flat).reshape(n,12,100);name=a[:,None,None,0]==v[None,:,:,0];sim=geom*name;cut=ramp(edge(v,roi[:,None,:]),.012,.18);pick=(sim**1.45*(.035+s*cut)**.64).argmax(2);idx=(view,pick);b=v[idx];i=np.take_along_axis(sim,pick[:,:,None],2)[:,:,0];e=cut[idx];sc=b[:,:,5]*e*ramp(i,.25,.57);ht=b[:,:,6]*e*ramp(i,.25,.57);rv=(geom*(~name)*s*cut).max(2);visible=ramp(edge(a[:,None,:],roi[None,:,:]),-.02,.18);u=b[:,::2];w=b[:,1::2];h=pair_ov(u,w);s1,s2=sc[:,::2],sc[:,1::2];q=np.sqrt(s1*s2);peak=np.maximum(s1,s2);heat=np.sqrt(ht[:,::2]*ht[:,1::2]);con=ramp(h,.38,.75);inter=np.minimum(i[:,::2],i[:,1::2]);support=(.77*q+.23*peak)*(.6+.4*con);rival=(rv[:,::2]+rv[:,1::2])*.5;vis=visible[:,::2];
    target=(u[:,:,1:5]*s1[:,:,None]+w[:,:,1:5]*s2[:,:,None])/(s1+s2).clip(1.e-8)[:,:,None];limit=np.tile(a[:,3:5],2)*[.16,.16,.24,.24];d=np.clip(target-a[:,None,1:5],-limit[:,None,:],limit[:,None,:]);prec=ramp(inter,.31,.63)*ramp(h,.48,.78)*ramp(q,.025,.29)*vis
    return support,rival,heat,prec,vis,d,inter,con

def signal(a,obs,route,mode):
    support,rival,heat,prec,vis,d,inter,con=obs;sz=size(a);small=.20+.80*ramp(140.-sz,0.,105.);s=a[:,5];view=np.arange(6);spatial=np.where(view[None,:]==0,.35+.51*(1.-small)[:,None],1.)
    if mode=='local':spatial=spatial*(view>0)
    if mode=='whole':spatial=spatial*(view==0)
    hm=.64+.36*ramp(heat,.06,.55) if mode!='noheat' else np.ones_like(heat);eff=spatial*hm;w=prec*eff;off=(w[:,:,None]*d).sum(1)/w.sum(1).clip(1.)[:,None];gate=ramp(s,.006 if route else .024,.055 if route else .13);gain=.21 if route else .35;shift=off*(gain*gate*small)[:,None]
    # Consensus across orientations counts once, as does the max of overlapping tiles.
    reliability=(support*hm*(.8+.2*con)*np.sqrt(spatial)).max(1);r=(rival*spatial).max(1);agree=ramp(reliability,.025,.46);seen=(vis*spatial).max(1);strength=(1.53*agree-.47*seen-.49*ramp(r,.13,.65)*(1.-agree))
    rank=(1.05 if route else .98)*strength*small*ramp(1.-s,.03,.45)*ramp(s,.0015 if route else .011,.014 if route else .06);return rank,shift

