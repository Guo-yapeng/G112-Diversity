"""Cross-frame retrieval using predicted query embeddings, not annotations."""
import sys,csv,json,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;G51=HERE.parent/'v2_g51_1219_a';sys.path.insert(0,str(G51))
from audit51 import roster,active,calc,summary,classes,by_scene,contrasts,scenes
from curve51 import a,np,torch,decode,sha,event,met
from stem50 import F
from train50 import cache_read
from concurrent.futures import ThreadPoolExecutor
def table(file,rows):
    with (HERE/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def links(tag,ns):
    t=roster(tag);rng=np.random.default_rng(5201);lib=t['train'];known=set(lib);index={n:i for i,n in enumerate(ns)}
    assert set(ns)==known|set(t['val']) and not known&set(t['val'])
    rows=[];ids=[];real=[];random=[];masks=[]
    for n in t['val']:
        hit=t['refs'][n];refs=[r[0] for r in hit[:3]]
        if not refs:continue
        exclude={r[0] for r in hit};neg=[]
        for r in refs:
            pool=[k for k in lib if k[-3:]==r[-3:] and k not in exclude and k not in neg and a.info[k]['scene_group']!=a.info[n]['scene_group']]
            if not pool:pool=[k for k in lib if k not in exclude and k not in neg and a.info[k]['scene_group']!=a.info[n]['scene_group']]
            assert pool;neg.append(str(rng.choice(pool)))
        assert set(refs+neg)<=known and not set(neg)&exclude and n not in refs+neg
        rows.append(dict(image=n,matched='|'.join(refs),random='|'.join(neg)))
        ids.append(index[n]);masks.append([1]*len(refs)+[0]*(3-len(refs)))
        for arr,items in [(real,refs),(random,neg)]:arr.append([index[x] for x in items+[items[0]]*(3-len(refs))])
    table('links_'+tag+'.csv',rows)
    return [index[n] for n in t['val']],ids,real,random,masks
@torch.no_grad()
def retrieve(tag,ns,q,l,b):
    vi,ii,pos,neg,mask=links(tag,ns);device=q.device
    def idx(x):return torch.as_tensor(x,device=device)
    vi,ii,pos,neg,mask=map(idx,(vi,ii,pos,neg,mask));rank=l.amax(-1).argsort(dim=1,descending=True,stable=True)[:,:64]
    rr=torch.arange(len(ns),device=device)[:,None];key=F.normalize(q[rr,rank].float(),dim=-1);size=b[rr,rank][...,2:].clamp_min(.002).log();val=l[rr,rank]
    def arm(ref):
        z=l.clone()
        if ref is not None:
            for start in range(0,len(ii),24):
                s=slice(start,start+24);i=ii[s];r=ref[s];bs=len(i)
                sim=key[i]@key[r].flatten(1,2).transpose(1,2)
                cost=(size[i,:,None]-size[r].flatten(1,2)[:,None]).abs().sum(-1)
                merit=(sim-.045*cost).view(bs,64,3,64)
                best,j=merit.max(-1);j=j.permute(0,2,1)
                peer=val[r[:,:,None],j].permute(0,2,1,3)
                w=((best-.40)/.50).clamp(0,1).square()*mask[s,None,:]
                base=val[i];diff=(peer-base[:,:,None]).clamp(-2,2)
                change=(w[...,None]*diff).sum(2)/w.sum(-1,keepdim=True).clamp_min(1)
                z[i[:,None],rank[i]]=base+.25*change
        keep=~torch.isin(vi,ii);assert torch.equal(z[vi[keep]],l[vi[keep]])
        return np.asarray(decode(dict(pred_logits=z[vi],pred_boxes=b[vi])))
    return {name:arm(ref) for name,ref in [('none',None),('random',neg),('matched',pos)]}
def score(name,tag,preds):
    ns=roster(tag)['val'];v=active(tag,ns);assert np.array_equal(preds['none'][~v],preds['matched'][~v])
    out=[];per=[]
    for mode,p in preds.items():
        assert p.shape==(667,100,6) and np.isfinite(p).all()
        for lab in ('v2','official'):
            s=calc(ns,p,lab);ctx=dict(model=name,split=tag,arm=mode,labels=lab)
            out.append(dict(**ctx,**summary(s)));per.extend(dict(**ctx,**u) for u in classes(s))
            print(name,tag,mode,lab,round(s['map']*100,5),round(s['ap75']*100,5),flush=True)
    with (HERE/f'{name}_{tag}.npz').open('xb') as f:np.savez_compressed(f,names=ns,**preds)
    table(f'{name}_{tag}.csv',out);table(f'{name}_{tag}_classes.csv',per)
    return out
def main():
    torch.set_num_threads(3);met.self_test();parts=[]
    for tag,n in [('train',a.TR),('val',a.VAL)]:
        d=cache_read(tag,n,300);parts.append([d[k] for k in ('query','logits','box')]);del d
    ns=a.TR+a.VAL;p=retrieve('Hard',ns,*[torch.cat(t) for t in zip(*parts)])
    res=score('G28','Hard',p);assert abs(res[0]['map']-39.52781886664)<1e-6
    with ThreadPoolExecutor(3) as pool:bs=dict(zip(p,pool.map(lambda x:by_scene(a.VAL,x),p.values())))
    table('G28_contrasts.csv',sum([contrasts('matched-'+k,bs['matched'],bs[k]) for k in ('none','random')],[]));event('done')
if __name__=='__main__':main()
