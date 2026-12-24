import parent104 as parent
from parent104 import *
from local68 import ov
D=Path(os.environ['G110']);C=Path(os.environ['CACHE110'])
def check():
    verify_parent()
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,n=row.split('  ');assert sha(D/n)==h,n
    return sha(D/'frozen.sha256')

def overlap(p):
    o=np.tril(ov(p,p),-1);j=o.argmax(1);k=np.arange(len(p));t=o[k,j];s=p[:,5];other=s[j];m=o.copy();m[k,j]=0.;b=m.max(1);return np.c_[t,b,other]

def evidence(p,route):
    xx=np.stack([overlap(x) for x in p]);top,nxt,leader=xx.transpose(2,0,1);s=p[:,:,5];q=ramp(s,.013 if route else .088,.091 if route else .38);valid=ramp(leader,.036 if route else .14,.26 if route else .61);distance=ramp(top,.74,.963);novelty=ramp(top,.47,.75);extra=ramp(nxt,.6,.90);dupe=ramp(top,.93,.992);strength=(.28+.72*q)*(.55+.45*valid);primary=-(.81*distance+.34*dupe+.26*extra+.13*novelty)*strength;hard=-(1.08*distance+.76*dupe+.32*extra)*q;mask=~np.isin(p[:,:,0],RARE);smooth=-(top**2)*1.27;bonus=(ramp(top,.38,.61)*(1.-ramp(top,.74,.86)))*(1-q)*.49*valid;penalty=ramp(top,.50,.92)*(.19+.81*q)*valid;variants=dict(diverse=primary,strong=primary*1.77,mild=primary*.55,strict=hard,reverse=-primary,exact=-dupe*.92,smooth=smooth,excess=primary*extra,soft=-penalty,high=-distance*strength,bonus=bonus,balance=primary+bonus,protect=-(.88*distance+.5*dupe)*q*valid,tail=primary*(1.-q));return {k:x*mask for k,x in variants.items()}

def compose(p,k):
    variants=evidence(p,k in ('Route','TestFull'));a={'base':p};allow=~np.isin(p[:,:,0],RARE)
    for key,delta in variants.items():
        out=p.copy();ok=delta!=0.;assert not np.any(ok&~allow);out[:,:,5][ok]=expit(logit(p[:,:,5][ok].clip(1.e-9,1.-1.e-9))+delta[ok]);out=sort(out);np.testing.assert_array_equal(out[np.isin(out[:,:,0],RARE)],p[~allow]);a[key]=out
    return a

def experiment(tag):
    plan=check();ns,cases=f.sources(tag)
    for k,pre in cases.items():
        p=parent.load(k,ns,pre);arms=compose(p,k);yield ns,k,arms,dict(parent=hashpred(p),query_labels=False,plan=plan)
if __name__=='__main__':
    tag=sys.argv[1];assert tag!='TestFull'
    for ns,k,a,note in experiment(tag):
        compare(D,C,k,tag,ns,a,'diverse',note,['smooth','reverse','balance','exact','protect'],True);confirm(D,C,k,ns,a)
