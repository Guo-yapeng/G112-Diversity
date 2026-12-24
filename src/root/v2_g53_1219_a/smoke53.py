from context53 import *
def check():
    torch.set_num_threads(3);torch.manual_seed(5300);ns=sorted(a.ALL);sel=[]
    for tag in ('Hard','Distribution','Random'):
        v=roster(tag)['val'];q=[next(n for n in v if len(roster(tag)['refs'][n])>=2),next(n for n in v if not roster(tag)['refs'][n])]
        for flip in [False,True]:nominees(tag,ns,q,flip)
        sel+=q
    t=nominees('Distribution',ns,sel);ids=sorted(set(t['src'])|set(t['ref'].flatten()));s=[ns[i] for i in ids]
    for k in ('src','ref'):t[k]=np.searchsorted(ids,t[k])
    n=len(s);z=torch.randn(n,300,12);b=torch.rand(n,300,4);b[...,2:]=b[...,2:]*.15+.01
    raw=dict(l=z,b=b,idx=order(z),q=torch.randn(n,Q,224),roi=torch.randn(n,Q,224),sen=torch.rand(n,Q,36),edge=torch.rand(n,Q,4,3,12))
    f=prepare(s,raw,'cpu');e=objects(f,{k:torch.tensor(v) for k,v in t.items()})
    assert not e['valid'][3].any() and e['geom'].shape==(len(sel),Q,6,20)
    assert all(torch.isfinite(x).all() for x in e.values());print('shapes',{k:list(u.shape) for k,u in e.items()})
    h=torch.eye(3).expand(2,3,3,3);x=b[:6].view(2,3,300,4);torch.testing.assert_close(project(x,h),x,rtol=0,atol=3e-7)
    return f,e,torch.as_tensor(t['src'])
if __name__=='__main__':check()
def modeltest():
    from model53 import Local,Memory,gather,boxes,objective
    f,e,i=check();m=Local();u=Memory();x=m(f);assert torch.equal(boxes(f['b'],x['ds']),f['b']) and not x['dl'].any()
    bank={**f,**x};u.eval();p=u(bank,i,e);base=u(bank,i,e,True)
    for k in p:assert torch.equal(p[k],base[k]) and not p[k][3].any() and torch.isfinite(p[k]).all()
    v=u(bank,i,{**e,'valid':torch.zeros_like(e['valid'])});assert not v['dl'].any() and not v['ds'].any()
    y=dict(iou=torch.ones(6,Q),cls=torch.ones(6,Q,12)*.1,loc=torch.ones(6,Q,4)*.5)
    loss,stats=objective(gather(bank,i),y,p,'memory');loss.backward();assert u.vote[-1].weight.grad.abs().sum()>0
    print('forward, identity, missing-memory, prior, gradient checks OK',stats)
