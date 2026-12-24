import parent104 as parent,diversity110 as suppress
from parent104 import *
from local68 import ov
D=Path(os.environ['G111']);C=Path(os.environ['CACHE111']);KEYS=('modes','strict','wide','low','high','small','large','repeat','local','single','replace','score','two','distant')

def check():
    suppress.check();parent.verify_parent()
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,n=row.split('  ');assert sha(D/n)==h,n
    return sha(D/'frozen.sha256')

def detect(p,v,r,route):
    vis=f.edge(v,r[:,None]);valid=(vis>.115)&(v[:,:,5]>.084)&~np.isin(v[:,:,0],RARE)&(np.arange(len(v))[:,None]%2==0);i,j=np.where(valid)
    if not len(i):return None
    a=v[i,j];q=v[i+1];o=f.pair_ov(a[:,None,:],q);pick=(o**1.75*(.01+q[:,:,5])**.6*(vis[i+1]>.106)).argmax(1);t=np.arange(len(i));b=q[t,pick];match=o[t,pick];good=(match>.51)&(b[:,5]>.067)&(vis[i+1,pick]>.106);a,b,match,i=(x[good] for x in (a,b,match,i))
    if not len(i):return None
    hm=np.sqrt(a[:,6]*b[:,6]);sc=np.sqrt(a[:,5]*b[:,5]);rel=sc*(.71+.29*ramp(hm,.024,.51))*(.53+.47*ramp(match,.55,.89));box=(a[:,:6]+b[:,:6])*.5;unmerged=box.copy();agreement=ov(box,box);peer=(i[:,None]!=i[None])&(agreement>.68);multi=(peer*rel[None,:]).max(1);w=(np.eye(len(i))+peer)*agreement**2.5*rel[None];box[:,1:5]=(w@box[:,1:5])/w.sum(1,keepdims=True).clip(1.e-9);confidence=rel+.38*multi*(1.-rel);cross=ov(box,p);leader=(cross**1.36*(.055+p[:,5])**.79).argmax(1);ix=np.arange(len(box));hit=cross[ix,leader];strongest=p[leader,5];over=cross.max(1);clash=f.iou(box,p)*(p[None,:,0]!=box[:,None,0])*p[None,:,5];novel=(1.-.50*ramp(over,.69,.94));same=(cross*(p[None,:,5]>(.039 if route else .14))).max(1);quality=confidence*novel*(1.-.55*ramp(clash.max(1),.15,.48));basic=(strongest>(.044 if route else .149))&(hit>.28)&(hit<.947)&(over<.961)&(clash.max(1)<.53);order=np.argsort(-quality,kind='stable');return box,unmerged,hit,leader,quality,multi,match,basic,order,ov(box,box),i,same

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

def compose(k,p,views,roi):
    route=k in ('Route','TestFull');items=[detect(a,b,c,route) for a,b,c in zip(p,views,roi,strict=True)];arms={'base':p};stat={}
    for policy in KEYS:
        x=[insert(a,b,route,policy) for a,b in zip(p,items,strict=True)];arms[policy]=np.stack([q for q,n in x]);stat[policy]=sum(n for q,n in x)
    for key,prefix in [('base','suppression'),('modes','integrated')]:
        q=arms[key];d=suppress.evidence(q,route)['diverse'];ok=d!=0;xx=q.copy();xx[:,:,5][ok]=expit(logit(q[:,:,5][ok].clip(1.e-9,1.-1.e-9))+d[ok]);arms[prefix]=sort(xx)
    for q in arms.values():
        before=np.isin(p[:,:,0],RARE);after=np.isin(q[:,:,0],RARE);np.testing.assert_array_equal(before.sum(1),after.sum(1));np.testing.assert_array_equal(p[before],q[after]);assert (np.diff(q[:,:,5],axis=1)<=0).all() and (q[:,:,3:5]>0).all() and np.isfinite(q).all() and corners(q).min()>=-1.e-9 and corners(q).max()<=1.+1.e-9
    return arms,stat

def experiment(tag):
    plan=check();ns,cases=f.sources(tag);v,r,rec=f.load(tag,ns)
    for k,pre in cases.items():
        p=parent.load(k,ns,pre);arms,stat=compose(k,p,v,r);print('counts',k,stat,flush=True)
        if tag!='TestFull':confirm(suppress.D,suppress.C,k,ns,{'base':p,'diverse':arms['suppression']})
        yield ns,k,arms,dict(parent=hashpred(p),views=rec['sha'],counts=stat,query_labels=False,plan=plan)
if __name__=='__main__':
    tag=sys.argv[1];assert tag!='TestFull'
    for ns,k,a,note in experiment(tag):
        compare(D,C,k,tag,ns,a,'modes',note,['replace','score','integrated','suppression','single'],False);confirm(D,C,k,ns,a)
