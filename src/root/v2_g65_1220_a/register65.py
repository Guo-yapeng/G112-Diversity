from mix61 import *
from core49 import sort
import reverse59 as rev
D=Path(os.environ['G65']);C=Path(os.environ['CACHE65'])
def frozen():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    for u in (D/'frozen.sha256').read_text().splitlines():
        h,p=u.split('  ');assert sha(D/p)==h,p
def get(k,name,ns,*fields):
    c=Path(os.environ[f'CACHE{k}'])/(name+'.npz');d=Path(os.environ[f'G{k}']);r=read(d/name/'receipt.json');assert r['arms']==sha(c) and r['plan']==sha(d/'frozen.sha256')
    with np.load(c) as z:assert z['names'].tolist()==ns;return r['arms'],[z[f] for f in fields]
def registered(tag,s,p,lib,ema,route,test=False):
    assert (tag=='TestFull')==test and (tag=='Hard' or test);ns=s['val'];bank=tracks(tag,s,lib,ema);fd=diff(p,forward(ns,p,bank)[0]);rev.init(s,lib);a,b0,z=rev.get(tag,s,p,route);q,_=rev.policy(p,a,b0,z,route,controls=not test);rd=diff(p,restore(p,q['consistent']));factor=.4 if route else 1.;wrong=None
    if not test:
        neg=tracks(tag,s,lib,ema,True);wrong=factor*bi(diff(p,forward(ns,p,neg)[0]),diff(p,restore(p,q['wrong'])))
    return factor*bi(fd,rd),factor*fd,wrong
def compose(p,anchor,appearance,geo,base,uniform,controls=None):
    # Use original floating-point numbers whenever a branch abstains. Keep coordinate frame fixed.
    x=diff(p,restore(p,appearance));h=diff(p,restore(p,uniform));rare=np.isin(p[:,:,0],RARE);assert np.all(geo[rare]==0)
    def put(d,exact,hold):
        q=anchor.copy();s=q[:,:,5];v=~hold;s[v]=expit(logit(p[:,:,5][v].clip(1.e-7,1.-1e-7))+d[v]);s[hold]=restore(anchor,exact)[:,:,5][hold];return sort(q)
    ap=appearance if uniform is p and anchor is p else put(x+h,base,rare);merged=put(union(x,geo)+h,ap,geo==0);arms=dict(base=base,registered=merged,appearance=ap)
    if controls is not None:
        forward,wrong,bank=controls
        def app(y):return put(union(x,y)+h,ap,y==0)
        old=diff(p,restore(p,bank));arms.update(positive=app(np.maximum(geo,0)),consensus=app(np.where(x*geo>0,geo,0)),fixed=app(forward),wrong=app(wrong),add=put(x+geo+h,ap,geo==0),old_geo=put(union(old,geo)+h,bank if anchor is p else base,geo==0))
    for name,v in arms.items():
        assert np.array_equal(v[np.isin(v[:,:,0],RARE)],base[np.isin(base[:,:,0],RARE)]),name
    return arms
def run(kind):
    frozen();route=kind=='Route';tag='Hard' if route else kind;s=split(tag);ns=s['val'];lib,fp,ema,_=read_pair(tag,20);meta=dict(ema=ema,route=route)
    src=kind+('_TF32' if tag=='Hard' else '');meta['appearance'],(p,bank,expert)=get(62,src,ns,'plain','base','expert')
    if route:
        np.testing.assert_array_equal(p,baseline('val',ns)[1]);anchor=p;uniform=p;base=expert
    else:
        meta['voting'],(p0,anchor,uniform,bank0,base)=get(60,kind,ns,'base','spatial','ranking','bank','unified');np.testing.assert_array_equal(p,p0);np.testing.assert_array_equal(bank,bank0)
    if kind=='Hard':
        x,f,w=registered(tag,s,p,lib,ema,False);meta['registration']='replayed native TF32 with fold FP32 gallery'
    else:
        meta['registration'],(p0,a,b0,c)=get(61,kind+'_A',ns,'base','bi','fixed_rank','wrong');np.testing.assert_array_equal(p,p0);x,f,w=[diff(p,restore(p,q)) for q in [a,b0,c]]
        if not route:np.testing.assert_array_equal(p,fp)
    active=b.active(tag,ns);assert np.all(x[~active]==0);out=compose(p,anchor,expert,x,base,uniform,(f,w,bank));assert not route or np.array_equal(out['appearance'],base);assert np.array_equal(out['registered'][~active],out['appearance'][~active]);meta.update(rel=int((x!=0).sum()),negative=int((x<0).sum()),images=int((x!=0).any(1).sum()));print(kind,meta,flush=True)
    compare(D,C,kind,tag,ns,out,'registered',meta,['appearance','fixed','wrong','positive','old_geo'])
if __name__=='__main__':run(sys.argv[1])
