"""G50-H: freeze the cross-view classification strength; learn the side gains.
Use the very same heads for test, not test-time training. Branch B runs only
one native and one mirror forward, shared by all ablations.
"""
from stem50 import (D,sha,a,torch,np,time,Path,sys,event,start,Trunk,batches,I,nn,os,digest,decode)
from fitpair50 import paired_data,build,ROOT
from paired50 import retrieve,G50B
from model50 import G50
from mirror50 import memory
from predict50 import forward,collect,load_heads,as_rows

class Hybrid(nn.Module):
    def __init__(self,head):
        super().__init__();self.head=head
    def forward(self,d,cls_gain=1.,loc_gain=1.):
        p=self.head(d,cls_gain=0,loc_gain=loc_gain)
        p['delta']=.4*d['dl']
        p['pred_logits']=d['logits']+cls_gain*p['delta']
        return p

def hybrid(heads):return {'hybrid':[Hybrid(h).eval() for h in heads['dual']]}

@torch.no_grad()
def holdout():
    lock=start();d=paired_data('val',a.VAL)
    models=build(ROOT,['dual']);heads=hybrid(models)
    chunks=[]
    for i in range(0,len(a.VAL),32):
        chunks.append(forward({k:v[i:i+32] for k,v in d.items()},heads))
    z=collect(chunks,a.VAL,D/'hybrid_val.npz')
    with np.load(ROOT/'val.npz') as f:
        assert np.array_equal(z['hybrid_c'],f['static_c'])
        assert np.array_equal(z['hybrid_b'],f['dual_b'])
        assert np.array_equal(z['hybrid'][...,0],f['static'][...,0])
        assert np.array_equal(z['hybrid'][...,5],f['static'][...,5])
    event('hybrid_sanity',static_class=True,learned_geometry=True)
    # CPU samples come from the validation split, never included in training.
    net=Trunk();x=next(batches(a.load(a.VAL[:4]),a.VAL[:4]))
    direct=net(x,True)
    actual={**direct,**retrieve(direct,memory(net(x.flip(-1))))}
    for key,t in actual.items():
        torch.testing.assert_close(t.float(),d[key][:4].float(),rtol=1e-4,atol=1e-4,msg=key)
    assembled=G50B(net,heads['hybrid'][0]).eval()
    offline=heads['hybrid'][0]({k:v[:4] for k,v in d.items()})
    live=assembled(x)
    for name in ('pred_boxes','pred_logits'):
        torch.testing.assert_close(live[name],offline[name],rtol=1e-5,atol=1e-5)
    # Query heads also work with both auxiliary sensor masks physically absent.
    x[:,3:]=0
    rgb=assembled(x)
    assert torch.isfinite(rgb['pred_logits']).all() and torch.isfinite(rgb['pred_boxes']).all()
    assert not rgb['gate'][:,:,1:].any() and (rgb['gate'][:,:,0]==1).all()
    event('live_vs_cache',ok=True,missing_both=True)

@torch.no_grad()
def test():
    lock=start();tic=time.time()
    assert sha(a.G29/'B/ema_020.pt')=='9d2726bea20d33dc86adffbb31e58ffb1ac968bf71174a01b8bd3ae646fa112d'
    net=Trunk(True)
    bank=a.load(a.TEST)
    assert len(bank)==1000 and all(v[1] is None for v in bank.values()) and digest(bank,a.TEST)==I.TEST_SHA
    adapt=load_heads(D/'primary',['shared','split'],full=True)
    models=build(ROOT,['dual','paired']);models.update(hybrid(models))
    heads={**adapt,**models}
    chunks=[];n=0
    for x in batches(bank,a.TEST):
        d=net(x,check=n==0);peer=memory(net(x.flip(-1)))
        d.update(retrieve(d,peer))
        chunks.append(forward(d,heads,individual=False));n+=len(x)
        if n%100==0 or n==4:event('test',n=n,sec=round(time.time()-tic,1))
    z=collect(chunks,a.TEST,D/'test.npz')
    assert np.array_equal(z['hybrid_c'],z['static_c']) and np.array_equal(z['hybrid_b'],z['dual_b'])
    with np.load(Path(os.environ['G45'])/'test_views.npz') as f:
        assert a.TEST==f['names'].tolist();hist=f['pred'][:,0]
        event('test_anchor_audit',changed_frames=int((np.abs(hist-z['base']).max((1,2))>1e-5).sum()))
    event('done',test_images=n,score_known=False,sec=round(time.time()-tic,1))

if __name__=='__main__':
    if sys.argv[1]=='val':holdout()
    elif sys.argv[1]=='test':test()
    else:raise ValueError(sys.argv[1])
