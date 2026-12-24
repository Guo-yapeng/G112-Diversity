"""Small secondary memory for a two-stream decoder. No TopK filtering."""
from stem50 import *

def memory(d):
    z=d['box'].clone();z[...,0]=1-z[...,0]
    # Horizontal reflection interchanges left and right FDR uncertainty.
    return dict(peer_box=z,peer_logits=d['logits'],peer_q=d['query'].half(),
                peer_quality=d['quality'],peer_unc=d['prob'][:,:,[2,1,0,3]].float().topk(3,dim=-1).values.half())

@torch.no_grad()
def run():
    lock=start();net=Trunk()
    bank=a.load(a.ALL);assert digest(bank,a.ALL)==I.HOLD_SHA
    assert shutil.disk_usage(OUT).free>3*2**30
    for tag,names in [('train',a.TR),('val',a.VAL)]:
        tick=time.time();buf=[];count=0;rows=[]
        for x in batches(bank,names,flip=True):
            raw=net(x,check=count==0)
            buf.append({k:t.cpu() for k,t in memory(raw).items()});count+=len(x)
            if tag=='val':rows.extend(decode(dict(pred_logits=raw['logits'],pred_boxes=raw['box'])))
            if count%200==0:event('mirror',tag=tag,done=count,sec=round(time.time()-tick,1))
        d={k:torch.cat([row[k] for row in buf]) for k in buf[0]}
        assert all(torch.isfinite(t).all() and t.shape[:2]==(len(names),300) for t in d.values())
        if tag=='val':
            z=np.asarray(rows,dtype=float);z[...,1]=1-z[...,1]
            with np.load(Path(os.environ['G45'])/'val_views.npz') as f:
                assert names==f['names'].tolist()
                old=f['pred'][:,1]
            event('mirror_comparison',exact=bool(np.array_equal(z,old)),max_err=float(np.max(abs(z-old))))
        artifact=dump(OUT/(tag+'_peer.pt'),dict(names=names,data=d,code=sha(__file__)))
        event('saved',artifact=artifact,tag=tag)
        del d,buf
    event('done')
if __name__=='__main__':run()
