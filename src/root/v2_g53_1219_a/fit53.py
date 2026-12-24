"""G53 training-only inputs; fused AdamW, replayable updates, real-data speed gate."""
from context53 import *
from model53 import Local,Memory,gather,boxes,objective
from train50 import supervision
from curve51 import gt
import gc,copy
BATCH=32;SEEDS=(5301,5302,5303);EPOCHS={'local':8,'memory':10};LR={'local':.0016,'memory':.0016}
MODES=['eager','graph','eager_bf16','graph_bf16']
G28='G28';TAGS=('Hard','Random','Distribution')
def split(name):return 'Hard' if name=='G28' else 'TestFull' if name=='G29' else name
def load_data(name):
    tag=split(name);s=roster(tag);tr=s['train'];va=s['val']
    ns,data=hard() if name=='G28' else (full() if name=='G29' else probe(name))
    ids={n:i for i,n in enumerate(ns)};assert len(ns)==len(ids) and not set(tr)&set(va)
    it=torch.as_tensor([ids[n] for n in tr],device='cuda');iv=torch.as_tensor([ids[n] for n in va],device='cuda')
    info=prepare(ns,data);mini={k:v[iv] for k,v in moved({u:data[u] for u in ('l','b','idx')},'cuda').items()}
    if name=='G29':
        with np.load(G50/'test.npz') as f:assert f['names'].tolist()==va;expected=f['base']
    elif name=='G28':
        with np.load(G50/'primary/val.npz') as f:assert f['names'].tolist()==va;expected=f['base']
        with np.load(G52/'G28_Hard.npz') as f:
            legacy=f['none'];assert np.array_equal(legacy[:,:,:5],expected[:,:,:5]);np.testing.assert_allclose(legacy[:,:,5],expected[:,:,5],rtol=0,atol=1.3e-7)
    else:
        with np.load(G52/f'Probe_{name}.npz') as f:assert f['names'].tolist()==va;expected=f['none']
    old=base(mini['l'],mini['b']);np.testing.assert_allclose(old,expected,atol=1e-7,rtol=0)
    event('baseline_replay',model=name,n=len(va),max_abs=float(abs(old-expected).max()))
    d=dict(name=name,tag=tag,ns=ns,train=tr,val=va,it=it,iv=iv,info=info,raw=mini)
    if name=='G29':return d
    assert len(tr)==1333 and len(va)==667
    y=supervision(dict(logits=info['z'][it].cpu(),box=info['b'][it].cpu()),[gt(n,'v2') for n in tr]);d['y']=moved(y,'cuda')
    active_tr=np.where(active(tag,tr))[0];d['sel']=torch.as_tensor(active_tr,device='cuda')
    e=edges(tag,ns,[tr[i] for i in active_tr],info);d['e']=e
    trainflag=torch.zeros(len(ns),device='cuda',dtype=torch.bool);trainflag[it]=True
    assert trainflag[e['index']//Q].all() and not (e['index']//Q==it[d['sel']][:,None,None]).any()
    return d
@torch.no_grad()
def embed(model,data):
    f=data['info'];model.eval();parts=[]
    for j in range(0,len(f['b']),64):parts.append(model(gather(f,slice(j,j+64))))
    d=cat(parts);d.update(z=f['z'],b=f['b']);return d
class Stage:
    def __init__(self,d,kind,mode,seed,bank=None):
        self.kind=kind;self.mode=mode;self.amp='bf16' in mode;self.graph=mode.startswith('graph');self.bank=bank
        torch.manual_seed(seed);self.model=(Local() if kind=='local' else Memory()).cuda().train()
        self.f=d['info'];self.y=d['y'];self.it=d['it'];self.e=d['e'];self.sel=d['sel']
        self.n=len(self.it) if kind=='local' else len(self.sel)
        self.lr=torch.tensor(LR[kind],device='cuda');self.opt=torch.optim.AdamW(self.model.parameters(),lr=self.lr,weight_decay=.015,capturable=True,fused=True)
        self.steps=0;self.cg=None;self.buf=torch.zeros(BATCH,dtype=torch.long,device='cuda')
    def forward(self,k,amp):
        local=self.kind=='local';j=k if local else self.sel[k];i=self.it[j];target=gather(self.y,j)
        data=gather(self.f,i) if local else {u:self.bank[u][i] for u in ('b','z','dl','ds')}
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp,cache_enabled=False):
            p=self.model(data) if local else self.model(self.bank,i,gather(self.e,k))
        p={u:t.float() for u,t in p.items()};loss,stats=objective(data,target,p,self.kind)
        return loss,stats,p
    def step(self,k):
        self.opt.zero_grad(set_to_none=True);loss,stats,p=self.forward(k,self.amp);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),3.,foreach=True);self.opt.step()
        return torch.cat([loss.detach().view(1),stats,norm.detach().view(1)])
    def update(self,k):
        self.steps+=1
        if self.graph and self.steps>6 and k.numel()==BATCH:
            self.buf.copy_(k)
            if self.cg is None:
                self.cg=torch.cuda.CUDAGraph();stream=torch.cuda.current_stream()
                with torch.cuda.graph(self.cg,stream=stream):self.metrics=self.step(self.buf)
            self.cg.replay();return self.metrics.clone()
        return self.step(k)
    def audit(self):
        step=int(self.opt.state[next(self.model.parameters())]['step'].item());assert step==self.steps,(step,self.steps)
        with torch.no_grad():
            self.model.eval();k=torch.arange(BATCH,device='cuda');a,_,ref=self.forward(k,False);b,_,actual=self.forward(k,self.amp)
            dl,ds=[float((ref[u]-actual[u]).abs().max()) for u in ('dl','ds')]
            assert torch.isfinite(b) and torch.isfinite(a) and all(torch.isfinite(x).all() for x in self.model.parameters())
            assert dl<=.02 and ds<=.002,(dl,ds)
            return dict(steps=step,dlogit=dl,dside=ds,loss_fp32=float(a),loss=float(b))
    def close(self):
        self.cg=None;self.opt.zero_grad(set_to_none=True)
def trial(d,kind,mode,bank):
    torch.cuda.reset_peak_memory_stats();t0=time.perf_counter();s=Stage(d,kind,mode,5391,bank)
    ids=torch.as_tensor(np.random.default_rng(5391).integers(0,s.n,(132,BATCH)),device='cuda').unbind(0)
    logs=[s.update(k) for k in ids[:12]];torch.cuda.synchronize();setup=time.perf_counter()-t0;timings=[]
    for offset in (12,52,92):
        tic=time.perf_counter();logs.extend(s.update(k) for k in ids[offset:offset+40]);torch.cuda.synchronize();timings.append(time.perf_counter()-tic)
    x=torch.stack(logs);assert torch.isfinite(x).all();check=s.audit();assert float(x[:,3].mean())>0
    assert abs(float(x[:6,0].mean()))<100
    ips=float(40*BATCH/np.median(timings));peak=torch.cuda.max_memory_allocated()/2**30
    row=dict(stage=kind,mode=mode,images_sec=ips,ms_step=1000*BATCH/ips,peak_GiB=peak,setup_s=setup,blocks_s=timings,**check)
    s.close();return row,s.model
def benchmark():
    lock=start();d=load_data('G28');bank=None;results=[];selected={}
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for kind in ('local','memory'):
            runs=[]
            for mode in MODES:
                if 'bf16' in mode and not torch.cuda.is_bf16_supported():continue
                try:
                    row,net=trial(d,kind,mode,bank);event('bench',**row);runs.append(row)
                    if kind=='local' and mode=='eager':frozen=embed(net,d)
                    del net
                except Exception as ex:
                    if mode=='eager':raise
                    import traceback;traceback.print_exc();event('rejected',stage=kind,mode=mode,reason=repr(ex))
                gc.collect();torch.cuda.empty_cache()
            results.extend(runs);selected[kind]=max(runs,key=lambda u:u['images_sec'])['mode'];bank=frozen
    torch.cuda.synchronize()
    with (D/'speed.json').open('x') as f:json.dump(dict(selected=selected,runs=results,batch=BATCH,source=sha(__file__)),f,indent=2,allow_nan=False)
    event('done',selected=selected)
if __name__=='__main__':benchmark()
