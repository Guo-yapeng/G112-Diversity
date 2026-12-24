import parent104 as parent,diversity110 as h,modes111 as m
from parent104 import *
D=Path(os.environ['G112']);C=Path(os.environ['CACHE112'])

def check():
    m.check();h.check();parent.verify_parent()
    for row in (D/'frozen.sha256').read_text().splitlines():
        a,b=row.split('  ');assert sha(D/b)==a,b
    return sha(D/'frozen.sha256')

def policy(q,route):
    d=h.evidence(q,route);top,peer,lead=np.stack([h.overlap(v) for v in q]).transpose(2,0,1);s=q[:,:,5];local=ramp(top,.44,.73)*(1.-ramp(top,.74,.90));trust=ramp(lead,.061 if route else .2,.47 if route else .78);high=ramp(s,.016 if route else .092,.065 if route else .24);novel=(1.-ramp(peer,.65,.89));extra=(.39*local*novel*(1.-high)-.45*high*ramp(top,.79,.95))*trust;ok=~np.isin(q[:,:,0],RARE);u=(.94*d['balance']+.69*extra)*ok;return d,u

def apply(p,delta):
    ok=delta!=0;x=p.copy();x[:,:,5][ok]=expit(logit(p[:,:,5][ok].clip(1.e-9,1.-1.e-9))+delta[ok]);return sort(x)

def compose(k,p,arms):
    route=k in ('TestFull','Route');out={'base':p};cnt={}
    for arm,key in (('base','balance'),('single','priors'),('modes','windows'),('high','strong_mode'),('repeat','repeat')):
        q=arms[arm];d,u=policy(q,route);out[key]=apply(q,d['balance']);cnt[key]=int((d['balance']!=0).sum())
        if arm in ('single','modes'):
            suffix='' if arm=='single' else '_win';out['adaptive'+suffix]=apply(q,u);out['more'+suffix]=apply(q,1.54*d['balance']);out['less'+suffix]=apply(q,.53*d['balance'])
            if arm=='modes':np.testing.assert_array_equal(apply(q,d['diverse']),arms['integrated'])
        if arm=='base':np.testing.assert_array_equal(apply(q,d['diverse']),arms['suppression'])
    out.update(paired=arms['single'],integrated=arms['integrated'],modes=arms['modes']);before=np.isin(p[:,:,0],RARE)
    for q in out.values():
        after=np.isin(q[:,:,0],RARE);np.testing.assert_array_equal(before.sum(1),after.sum(1));np.testing.assert_array_equal(q[after],p[before]);assert np.isfinite(q).all() and (np.diff(q[:,:,5],axis=1)<=0).all() and (q[:,:,3:5]>0).all() and corners(q).min()>=-1.e-9 and corners(q).max()<=1.+1.e-9
    return out,cnt

def experiment(tag):
    plan=check()
    for ns,k,values,meta in m.experiment(tag):
        p=values['base'];arms,counts=compose(k,p,values)
        if tag!='TestFull':
            assert confirm(m.D,m.C,k,ns,values)['source']==meta;confirm(h.D,h.C,k,ns,dict(base=p,balance=arms['balance']))
        yield ns,k,arms,dict(parent=hashpred(p),mode=meta,counts=counts,query_labels=False,plan=plan)
if __name__=='__main__':
    tag=sys.argv[1];assert tag!='TestFull'
    for ns,k,arms,note in experiment(tag):
        compare(D,C,k,tag,ns,arms,'priors',note,['windows','balance','paired','integrated','modes'],False);confirm(D,C,k,ns,arms)
