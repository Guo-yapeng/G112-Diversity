"""Train local then memory. Full gallery evaluation goes through G28 heads, not refit on test."""
from fit53 import *
from predict50 import top_indices
from model53 import gather
from score50 import baseline,match,transfer
from concurrent.futures import ThreadPoolExecutor
SPEED=json.loads((D/'speed.json').read_bytes());assert SPEED['source']==sha(D/'fit53.py') and SPEED['batch']==BATCH
MODES_USED=SPEED['selected'];SRC={u:sha(D/u) for u in ('fit53.py','train53.py','context53.py','model53.py','store53.py','speed.json','protocol53.md')}
RUN=D/'models';PRED=D/'outputs'
def epoch_ids(seed,num,epochs):
    rng=np.random.default_rng(seed);return [torch.tensor(rng.permutation(num),device='cuda').split(BATCH) for _ in range(epochs)]
def fit(data,kind,seed,bank=None,mode=None,epochs=None):
    mode=mode or MODES_USED[kind];epochs=epochs or EPOCHS[kind];start=time.perf_counter()
    st=Stage(data,kind,mode,seed,bank);rows=epoch_ids(seed,st.n,epochs);losses=[]
    for j,batches in enumerate(rows):
        lr=LR[kind]*(.15+.85*(1+math.cos(math.pi*j/(epochs-1)))/2);st.lr.fill_(lr)
        losses.append(torch.stack([st.update(ix) for ix in batches]))
    stats=st.audit();losses=torch.stack(losses);assert torch.isfinite(losses).all() and losses[:,:,3].mean()>0
    assert st.steps==epochs*math.ceil(st.n/BATCH)
    sec=time.perf_counter()-start;trace=losses.mean(1).cpu().tolist()
    event('trained',name=data['name'],seed=seed,stage=kind,mode=mode,steps=st.steps,loss0=round(trace[0][0],5),loss1=round(trace[-1][0],5),sec=round(sec,3),ips=round(st.n*epochs/sec,1))
    st.close();return st.model.eval(),dict(stats=stats,mode=mode,seed=seed,n=st.n,epochs=epochs,elapsed=sec,trace=trace)
def compare(d):
    # Full and tail batches, LR mutation, dropout, clipping and optimizer updates in both modes.
    report={};bank=None
    for kind in ('local','memory'):
        eager,r=fit(d,kind,5307,bank,'eager',2);fast,s=fit(d,kind,5307,bank,'graph',2)
        diffs=[(u-v).abs().max().item() for u,v in zip(eager.parameters(),fast.parameters())]
        td=np.max(np.abs(np.array(r['trace'])-np.array(s['trace'])))
        report[kind]=dict(max_param=max(diffs),max_trace=td,eager=r,graph=s)
        event('equivalence',stage=kind,param=max(diffs),trace=float(td))
        assert max(diffs)<.0001 and td<.001
        if kind=='local':bank=embed(fast,d)
    with (D/'equivalence.json').open('x') as f:json.dump(report,f,indent=2)
def reload_head(path,source,seed):
    z=torch.load(path,weights_only=True,map_location='cpu');assert z['source']==source and z['seed']==seed and z['code']==SRC
    assert z['roster']==sha(G51/f'{split(source)}.json') and z['geometry']==PIN
    local=Local();local.load_state_dict(z['local']);memory=Memory();memory.load_state_dict(z['memory'])
    return local.eval().cuda(),memory.eval().cuda()
def learn(data,seed):
    name=data['name'];source='G28' if name=='G29' else name;path=RUN/f'{source}_{seed}.pt'
    if path.is_file():return reload_head(path,source,seed)
    assert name!='G29';local,t1=fit(data,'local',seed);bank=embed(local,data);memory,t2=fit(data,'memory',seed+100,bank)
    assert all(not t.requires_grad for t in bank.values())
    ck=dict(local=local.state_dict(),memory=memory.state_dict(),seed=seed,source=source,code=SRC,roster=sha(G51/(split(source)+'.json')),geometry=PIN,metrics=[t1,t2])
    with path.open('xb') as f:torch.save(ck,f)
    loaded=reload_head(path,source,seed)
    for net,restored in zip((local,memory),loaded):
        for u,v in zip(net.state_dict().values(),restored.state_dict().values()):assert torch.equal(u,v)
    event('restored',model=name,seed=seed,sha=sha(path));return loaded
@torch.no_grad()
def predict(data,pair,graphs):
    local,head=pair;iv=data['iv'];bank=embed(local,data)
    res=dict(local={k:bank[k][iv] for k in ('dl','ds')})
    for mode,g in graphs.items():
        out=[]
        for j in range(0,len(iv),32):
            s=slice(j,j+32);y=head(bank,iv[s],gather(g,s),prior_only=mode=='prior');out.append(y)
        res[mode]=cat(out);none=~g['valid'].any(2)
        for k,v in res[mode].items():assert torch.isfinite(v).all() and (v[none]==0).all()
    assert (res['matched']['ds']-res['prior']['ds']).abs().max()>1e-6
    return res
@torch.no_grad()
def convert(data,res,transfer_arm=False):
    raw=data['raw'];iv=data['iv'];z=data['info']['z'][iv];b=data['info']['b'][iv]
    row=torch.arange(len(z),device='cuda')[:,None];idx=raw['idx'];zz=raw['l'];bb=raw['b'];ori=base(zz,bb)
    pred={'base':ori};changes={};local=res['local'];cross=res['matched']
    def arm(name,dl,ds):
        l=zz.clone();v=bb.clone();l[row,idx]=z+dl;v[row,idx]=boxes(b,ds)
        assert torch.isfinite(l).all() and torch.isfinite(v).all()
        pred[name]=base(l,v)
        if transfer_arm:
            t,q,c=top_indices(dict(box=bb,logits=zz));delta=(l-zz)[t,q,c]
            dif=(corners(v).clamp(0,1)-corners(bb).clamp(0,1))[t,q]
            changes[name]=torch.cat([delta[...,None],dif],-1).cpu().numpy()
    dl,ds=local['dl'],local['ds'];dc,dx=cross['dl'],cross['ds']
    arm('local',dl,ds);arm('matched',dl+dc,ds+dx);arm('cross',dc,dx)
    arm('class',dl+dc,ds);arm('loc',dl,ds+dx);arm('cross_class',dc,0*dx);arm('cross_loc',0*dc,dx)
    for mode in ('prior','random'):
        if mode in res:arm(mode,dl+res[mode]['dl'],ds+res[mode]['ds'])
    mask=active(data['tag'],data['val'])
    for k in ('matched','prior','random','loc','class'):
        if k in pred:assert np.array_equal(pred[k][~mask],pred['local'][~mask])
    for k in ('cross','cross_class','cross_loc'):assert np.array_equal(pred[k][~mask],ori[~mask])
    if transfer_arm:
        which='test' if data['name']=='G29' else 'val';_,ref=baseline(which,data['val']);pred['route']=ref;align=match(ref,ori)
        for k,change in changes.items():
            result=transfer(ref,change,align,loc=0. if k=='cross_class' else 1.,cls=0. if k=='cross_loc' else 1.)
            if k.startswith('cross'):result[~mask]=ref[~mask]
            pred['route_'+k]=result
    assert all(v.shape==(len(iv),100,6) and np.isfinite(v).all() and (np.diff(v[:,:,5],axis=1)<=0).all() for v in pred.values())
    return pred
def write_preds(file,ns,pr):
    with file.open('xb') as f:np.savez(f,names=ns,**pr)
    with np.load(file) as f:assert f['names'].tolist()==ns and all(np.array_equal(f[k],v) for k,v in pr.items())
    event('saved',path=file.name,models=len(pr),n=len(ns),sha=sha(file))
def job(name):
    tic=time.time();torch.cuda.reset_peak_memory_stats();data=load_data(name);ns=data['val'];tag=data['tag']
    if name=='G28' and not (D/'equivalence.json').exists():compare(data)
    assert (D/'equivalence.json').is_file()
    graphs={'matched':edges(tag,data['ns'],ns,data['info'])};graphs['prior']=graphs['matched']
    if name!='G29':graphs['random']=edges(tag,data['ns'],ns,data['info'],True)
    seeds=SEEDS if name in ('G28','G29') else SEEDS[:1];parts=[];single={}
    for seed in seeds:
        models=learn(data,seed);res=predict(data,models,graphs);parts.append(res)
        if name=='G28':
            pr=convert(data,res);single.update({k+'_'+str(seed):pr[k] for k in ('local','matched','cross')})
    avg={k:{u:torch.stack([item[k][u] for item in parts]).double().mean(0).float() for u in part} for k,part in parts[0].items()}
    predictions=convert(data,avg,name in ('G28','G29'));predictions.update(single)
    with (PRED/f'{name}_updates.npz').open('xb') as f:np.savez_compressed(f,names=ns,**{k+'_'+u:v.cpu().numpy() for k,z in avg.items() for u,v in z.items()})
    write_preds(PRED/f'{name}.npz',ns,predictions)
    event('finished',model=name,sec=round(time.time()-tic,2),peak=round(torch.cuda.max_memory_allocated()/2**30,3))
def main():
    lock=start();RUN.mkdir(exist_ok=True);PRED.mkdir(exist_ok=True);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name in sys.argv[1:]:
            assert name in ('G28','G29',*TAGS)
            if not (PRED/f'{name}.npz').exists():job(name)
            torch.cuda.synchronize();gc.collect();torch.cuda.empty_cache()
    event('done')
if __name__=='__main__':main()
