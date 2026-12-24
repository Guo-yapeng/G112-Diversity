"""Fuse a focused detector selectively and restore supported omissions without displacing primary boxes."""
from guided93 import os,sys,Path,sha,sig,f,read,dump,atomic,np,table,size,sizes,RARE,compare,confirm,ramp,corners,logit,expit,sort
import guided93 as g
from quality82 import apply as move
D=Path(os.environ['G95']);C=Path(os.environ['CACHE95'])
def check():
    g.check()
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,n=row.split('  ');assert sha(D/n)==h,n
    return sha(D/'frozen.sha256')

def new_proposals(p,v,r,route):
    # Require a mirrored response in the same window. Distinct windows may add evidence, not duplicate detections.
    empty=np.empty((0,6));vis=f.edge(v,r[:,None,:]);valid=(vis>.065)&(v[:,:,5]>.048)&(size(v)<145)&~np.isin(v[:,:,0],RARE);valid[1::2]=False;vi,ji=np.where(valid)
    if not len(vi):return empty,np.array([]),np.empty(0,int)
    t=v[vi,ji];u=v[vi+1];o=f.pair_ov(t[:,None,:],u);ix=(o**1.45*(.03+u[:,:,5])**.61*(vis[vi+1]>.065)).argmax(1);m=(np.arange(len(t)),ix);q=u[m];support=o[m];s=np.sqrt(t[:,5]*q[:,5]);h=np.sqrt(t[:,6]*q[:,6]);mask=(support>.39)&(q[:,5]>.026)&(vis[vi+1,ix]>.065);b=t[:,:6].copy();b[:,1:5]=(t[:,1:5]+q[:,1:5])*.5;b=b[mask];vi=vi[mask];weight=(s*(.72+.28*ramp(h,.03,.50))*(.56+.44*ramp(support,.39,.82)))[mask]
    if not len(b):return empty,np.array([]),np.empty(0,int)
    cross=f.ov(b,b);friends=(cross>.44)&(vi[:,None]!=vi[None,:]);agree=(friends*weight[None,:]).max(1);same=(friends|np.eye(len(b),dtype=bool))*weight[None,:]*cross**1.7;box=(same@b[:,1:5])/same.sum(1).clip(1.e-12)[:,None];b[:,1:5]=box;confidence=weight+.47*agree*(1.-weight);confidence*=np.where((vi==0)&(agree<.04),.74,1.)
    cov=f.ov(b,p);top=(cov**1.6*(.1+p[:,5])**.55).argmax(1);high=cov[:,p[:,5]>(.021 if route else .075)].max(1,initial=0.);opp=(f.iou(b,p)*p[None,:,5]*(b[:,None,0]!=p[None,:,0])).max(1);allowed=(opp<.38)&(high<.31)&(confidence>.055);score=.0017+.245*confidence**1.8 if route else .016+.53*confidence**1.55;b[:,5]=score
    at=cov[np.arange(len(b)),top];assigned=np.where(at>.37,top,-1);allowed&=(at<.37)|((p[top,5]<score*1.3)&(p[top,5]<(.02 if route else .07)));quality=confidence*(1.-.41*ramp(opp,.12,.36));ix=np.argsort(-quality,kind='stable');chosen=[];used=set()
    for k in ix[allowed[ix]]:
        if chosen and cross[k,chosen].max()>.27:continue
        if assigned[k]>=0 and assigned[k] in used:continue
        chosen.append(k);used.add(assigned[k]);
        if len(chosen)>=9:break
    return b[chosen],quality[chosen],assigned[chosen]

def augment(p,b,new,route,mode):
    z=b.copy();boxes,rel,slot=new;cut={'strict':.19,'permissive':.060,'paired':.0}.get(mode,.109);ok=(rel>cut);rows=np.flatnonzero(ok&(slot>=0)) if mode not in ('fresh','paired') else np.empty(0,int);dst=slot[rows];override=boxes[rows];
    if len(dst):
        alpha=.46*ramp(rel[rows],.10,.39);z[dst,1:5]+=alpha[:,None]*(override[:,1:5]-z[dst,1:5]);z[dst,5]=np.maximum(z[dst,5],.74*override[:,5])
    extra=boxes[ok&(slot<0)] if mode!='upgrade' else boxes[:0];floor=.005 if route else .026;free=np.flatnonzero((z[:,5]<floor)&~np.isin(z[:,0],RARE)&~np.isin(np.arange(len(z)),dst));available=free[np.argsort(z[free,5],kind='stable')];n=min(len(available),len(extra));z[available[:n]]=extra[:n];return z[np.argsort(-z[:,5],kind='stable')],n,len(rows)

def compose(kind,p,arms,fam,joint,neg,views,roi):
    route=kind in ('TestFull','Route');adapt=arms['geometry'];orig=arms['original'];sc=size(p);fac=ramp(88-sc,0,48);small=sc<64;mix=.76*orig[:,:,1:5]+.24*adapt[:,:,1:5]-p[:,:,1:5];mask=np.isin(p[:,:,0],RARE);mix[mask]=0.;gain=(.69+.69*fac)*(1.-.12*fam);z=np.stack([move(b,d*a[:,None]) for b,d,a in zip(p,mix,gain,strict=True)]);up=joint.clip(0.);dn=joint.clip(max=0.);shift=.94*up+.72*fac*dn+.82*neg;pos=.94*up+.82*neg
    def ranks(q,delta):
        out=q.copy();m=delta!=0;out[:,:,5][m]=expit(logit(q[:,:,5][m].clip(1.e-9,1.-1.e-9))+delta[m]);return out
    common=ranks(z,shift);positive=ranks(z,pos);conservative=ranks(np.where(small[:,:,None],adapt,p),np.where(small,joint,0.));strong=ranks(z,1.27*shift);base=sort(common);variants=dict(base=p,main=base,positive=sort(positive),zoom=z,rank=sort(ranks(p,shift)),small=sort(conservative));stats={};candidates=[];paired=[]
    for b,v,r in zip(p,views,roi,strict=True):
        candidates.append(new_proposals(b,v,r,route));j=f.fresh(b,v,r,route);paired.append((j,np.ones(len(j)),np.full(len(j),-1,int)))
    for k,q in [('rescue',common),('strict',common),('permissive',common),('upgrade',common),('fresh',common),('paired',common),('positive_rec',positive),('small_rec',conservative),('strong',strong),('novel_only',p)]:
        rows=[augment(a,b,m,route,k) for a,b,m in zip(p,q,paired if k=='paired' else candidates,strict=True)];variants[k]=np.stack([x[0] for x in rows]);stats[k]=[sum(int(x[i]) for x in rows) for i in (1,2)]
    for k,q in variants.items():
        assert np.isfinite(q).all() and (q[:,:,3:5]>0).all() and corners(q).min()>=-1.e-9 and corners(q).max()<=1.+1.e-9;np.testing.assert_array_equal(q[np.isin(q[:,:,0],RARE)],p[mask]);assert (np.diff(q[:,:,5],axis=1)<=0).all()
    return variants,stats

def experiment(tag,only=None):
    check();ns,cases=f.sources(tag);views,r,rec=f.load(tag,ns);veto,ng=g.g.bank(tag,ns,cases);test=tag=='TestFull'
    for (kind,p),(ix,e) in zip(cases.items(),veto,strict=True):
        if only and only!=kind:continue
        arms,fam,meta=g.geometry(tag,kind,ns,p,views,r,rec);j,d,rank=g.joint_test(ns,p) if test else g.joint_oof(tag,kind,ns,p);route=kind in ('Route','TestFull');joint=g.ranking(p,j,d,route);neg=g.negative(p,ix,e,route);out,stats=compose(kind,p,arms,fam,joint,neg,views,r);out['plus']=g.combine(kind,p,arms,fam,joint,neg,views,r)[0]['plus'];np.testing.assert_array_equal(g.score(p,joint),rank)
        if not test:confirm(g.D,g.C,kind,ns,{'base':p,'plus':out['plus'],'small':out['small']})
        data=dict(parent=sig(p),views=rec['sha'],evidence=meta['sha'],dual=ng['sha'],meta_oof=not test,query_labels=False,added_upgraded=stats);print(kind,stats,flush=True);yield ns,kind,out,data

def run(tag):
    assert tag!='TestFull'
    for ns,kind,arms,meta in experiment(tag):
        d=D/kind;d.mkdir(exist_ok=True);table(d/'sizes.csv',sizes(ns,arms));compare(D,C,kind,tag,ns,arms,'rescue',meta,['main','paired','zoom','plus','small_rec','novel_only'],False);confirm(D,C,kind,ns,arms)
if __name__=='__main__':run(sys.argv[1])
