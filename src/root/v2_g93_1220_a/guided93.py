"""Reversible integration of independently evaluated geometry, ranking and recovery."""
import vote88 as v,calibrate89 as h,verify90 as g
from vote88 import os,sys,Path,read,dump,sha,f,sig,atomic,np,table,size,sizes,RARE,compare,confirm,ramp,corners
from core49 import sort
from scipy.special import expit,logit
D=Path(os.environ['G93']);C=Path(os.environ['CACHE93'])

def check():
    v.check();h.check();g.check()
    for line in (D/'frozen.sha256').read_text().splitlines():
        s,n=line.split('  ');assert sha(D/n)==s,n
    return sha(D/'frozen.sha256')

def joint_oof(tag,kind,ns,p):
    idx,e,dig=h.data(kind,ns,p);x=h.inputs(p,idx,e,kind=='Route');y=h.label(ns,p,idx);fold=h.groups(tag,ns)[idx[:,0]];offset=np.zeros(len(e))
    for a in range(5):
        train=fold!=a;offset[~train],_=h.prediction(x,y,train,~train,'joint',a)
    rank=h.compose(p,idx,{'joint':offset},kind=='Route')['joint'];r=confirm(h.D,h.C,kind,ns,{'base':p,'joint':rank});assert dig==r['source']['evidence'];return idx,offset,rank

def joint_test(ns,p):
    n,cases=f.sources('Hard');pp=cases['Route'];idx,e,dig=h.data('Route',n,pp);x=h.inputs(pp,idx,e,True);y=h.label(n,pp,idx);b,m,target,c,z,rate=h.params('joint',x,y);allrows=np.ones(len(x[0]),dtype=bool);_,state=h.regressor(b,m,target,c,z,allrows,~allrows,rate);dest=D/'TestFull';dest.mkdir(exist_ok=True);file=dest/'calibrator.npz'
    if not file.exists():atomic(file,lambda fh:np.savez_compressed(fh,**state))
    with np.load(file) as a:
        for k,t in state.items():np.testing.assert_array_equal(t,a[k])
    idx,e,q=h.data('TestFull',ns,p);x=h.inputs(p,idx,e,True);offset=h.apply_state(x[0],x[3],state);rank=h.compose(p,idx,{'joint':offset},True)['joint'];return idx,offset,rank

def ranking(p,idx,off,route):
    y=np.zeros(p.shape[:2]);i,j=idx.T;s=p[i,j,5];gate=ramp(s,.0021 if route else .028,.014 if route else .08)*(1.-.55*ramp(s,.48,.92));y[i,j]=.71*gate*off.clip(-1.55,1.55);return y

def negative(p,idx,e,route):
    i,j=idx.T;s=p[i,j,5];fg,quality,fpd,qd,pr,pq,pf,pos,neg,pi,ni,po,no,con,teacher=e.T;best=np.maximum(pos,neg);margin=pos-neg;rel=ramp(best,.48,.88)*(.56+.44*ramp(con,.035,.54));strength=rel*(.53*np.tanh(6.*margin)+.47*(2.*fg-1.));prior=rel*(fpd*1.65+qd*.76);gate=ramp(s,.003 if route else .032,.018 if route else .072)*(1.-.64*ramp(s,.40,.92));normal=~np.isin(p[i,j,0],RARE);r=(.64*strength+.36*prior).clip(max=0.)*gate*normal;y=np.zeros(p.shape[:2]);y[i,j]=r;return y

def score(p,delta):
    y=p.copy();ok=delta!=0;y[:,:,5][ok]=expit(logit(p[:,:,5][ok].clip(1.e-9,1.-1.e-9))+delta[ok]);return sort(y)

def geometry(tag,kind,ns,p,views,r,rec):
    fam=v.familiar(tag,kind,ns,p);arms,idx,x=v.compose(p,views,r,fam,kind in ('Route','TestFull'),['geometry','original','recover']);e=v.cache(kind,ns,p,idx,x,rec)
    if tag!='TestFull':confirm(v.D,v.C,kind,ns,arms)
    return arms,fam,e

def combine(kind,p,arms,fam,joint,neg,views,r):
    route=kind in ('Route','TestFull');adapt=arms['geometry'];orig=arms['original'];m=size(p)<64;small=np.where(m[:,:,None],adapt,p);novel=np.where(fam[:,:,None],p,orig);blend=.5*(adapt+orig);a={'base':p,'geometry':adapt,'original':orig,'rank':score(p,joint),'veto':score(p,neg),'guided':score(adapt,.75*joint),'coupled':score(orig,joint),'gentle':score(blend,.38*joint),'full':score(blend,joint+neg),'independent':score(orig,neg),'small':score(small,np.where(m,joint,0.)),'unfamiliar':score(novel,np.where(fam,0.,joint)),'recover':arms['recover']};
    # Preserve exact indices until all per-anchor changes have been applied. Only then sort and add distinct detector proposals.
    x=a['guided'].copy();added=0
    for i in range(len(x)):
        ex=f.fresh(p[i],views[i],r[i],route);s=np.flatnonzero((x[i,:,5]<(.005 if route else .026))&~np.isin(x[i,:,0],RARE))[::-1];n=min(len(s),len(ex));added+=n;x[i,s[:n]]=ex[:n]
    a['plus']=sort(x)
    for k,x in a.items():
        np.testing.assert_array_equal(p[np.isin(p[:,:,0],RARE)],x[np.isin(x[:,:,0],RARE)]);assert (x[:,:,3:5]>0).all() and corners(x).min()>=-1.e-9 and corners(x).max()<=1.+1.e-9 and np.isfinite(x).all() and (np.diff(x[:,:,5],axis=1)<=0).all()
    return a,added

def experiment(tag,only=None):
    check();ns,cases=f.sources(tag);views,roi,note=f.load(tag,ns);negatives,ng=g.bank(tag,ns,cases);test=tag=='TestFull'
    for (kind,p),(ix,e) in zip(cases.items(),negatives,strict=True):
        if only is not None and only!=kind:continue
        arms,fam,meta=geometry(tag,kind,ns,p,views,roi,note);idx,off,rank=joint_test(ns,p) if test else joint_oof(tag,kind,ns,p);route=kind in ('Route','TestFull');joint=ranking(p,idx,off,route);neg=negative(p,ix,e,route);variants,added=combine(kind,p,arms,fam,joint,neg,views,roi);np.testing.assert_array_equal(variants['rank'],rank);np.testing.assert_array_equal(variants['veto'],g.compose(kind,p,ix,e)['negative']);
        if not test:confirm(g.D,g.C,kind,ns,{'base':p,'negative':variants['veto']})
        data=dict(parent=sig(p),views=note['sha'],evidence=meta['sha'],dual=ng['sha'],meta_oof=not test,query_labels=False,added=added);print('checked',kind,added,flush=True);yield ns,kind,variants,data

def run(tag):
    assert tag!='TestFull'
    for ns,kind,arms,meta in experiment(tag):
        d=D/kind;d.mkdir(exist_ok=True);table(d/'sizes.csv',sizes(ns,arms));compare(D,C,kind,tag,ns,arms,'guided',meta,['original','geometry','rank','coupled','full','plus'],False);confirm(D,C,kind,ns,arms)
if __name__=='__main__':run(sys.argv[1])
