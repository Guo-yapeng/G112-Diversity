from quality62 import *
from mix61 import restore
from core49 import sort
KEY='expert'
def check():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    for u in (D/'frozen.sha256').read_text().splitlines():
        h,p=u.split('  ');assert sha(D/p)==h,p
def selected(arms,route,controls=True):
    p=arms['bank'];rare=np.isin(p[:,:,0],RARE);plain=arms['base']
    def protected(q):
        a=restore(p,q);a[rare]=p[rare];out=sort(a);assert np.array_equal(out[np.isin(out[:,:,0],RARE)],p[rare]);return out
    rep=protected(arms['quality']);comb=protected(arms['joint']);out=dict(base=p,expert=rep if route else comb,replace=rep,combine=comb,plain=plain)
    if controls:out.update(allclass=arms['joint'],multimodal=protected(arms['multimodal']),wrong=protected(arms['wrong']),blend=protected(arms['blend']),positive=protected(arms['positive']),negative=protected(arms['negative']))
    assert all(np.array_equal(np.sort(q[:,:,0],1),np.sort(plain[:,:,0],1)) for q in out.values());return out
def main(tag,dev):
    check();assert tag in ['Hard','Distribution','Random'] and (not dev or tag=='Hard');names,n,z,p,meta=data(tag,dev);t=m.token(z);ns=names[n:];assert set(names[:n])==set(split(tag)['train']) and ns==split(tag)['val']
    g,mu,gs=gallery(names,n,t,z);cases=[(tag,p,False)]
    if dev:cases=[('Route',baseline('val',ns)[1],True)]+cases
    for kind,q,route in cases:
        kind=kind+('_TF32' if dev else '');pred,stats=infer(q,route,t,n,z,g,mu,gs);arms=selected(pred,route);print(kind,stats,flush=True)
        path=Path(os.environ['CACHE58'])/(kind+'.npz');assert sha(path)==read(Path(os.environ['G58'])/kind/'receipt.json')['arms']
        with np.load(path) as f:
            assert f['names'].tolist()==ns;np.testing.assert_array_equal(arms['base'],f['roi_guard']);np.testing.assert_array_equal(arms['plain'],f['base'])
        compare(D,C,kind,tag,ns,arms,KEY,dict(**meta,**gs,**stats,g58=sha(path)),['plain','wrong','blend','combine' if route else 'replace'])
if __name__=='__main__':main(sys.argv[1],'--dev' in sys.argv)
