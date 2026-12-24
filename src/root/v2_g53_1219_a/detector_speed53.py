"""Disposable end-to-end DEIM training-step timing. Never opens a project checkpoint for writing."""
from store53 import *
import copy,gc,statistics
import g28_train as run
from g28_train import p,m,r,v,ViewOrder,TrainingViews,HW,SEED,MICRO,ACC,PEAK
def batches(n=16):
    cfg=json.loads((a.G28/'B/plan.json').read_bytes());assert all(sha(W/k)==h for k,h in cfg['code'].items())
    ds=v.prepared(0,'train');assert ds.names==a.TR
    train=TrainingViews(ds,SEED,HW);order=ViewOrder(ds,SEED,True);assert order.reset(1)==cfg['sampling']['1']
    tic=time.perf_counter();buf=[]
    with ThreadPoolExecutor(7) as pool:
        it=pool.map(lambda k:train[k],order.keys[:n*MICRO]);items=[]
        for item in it:
            items.append(item)
            if len(items)==MICRO:
                x,y,meta=v.collate(items);assert all(t['name'] in ds.info for t in meta)
                buf.append((x.pin_memory(),[{k:z.pin_memory() for k,z in h.items()} for h in y],meta));items=[]
    assert len(buf)==n;event('staged',n=n*MICRO,seconds=time.perf_counter()-tic);return buf
def prefetch(source):
    """Pinned host tensors -> separate CUDA copy stream. Record ownership on compute stream."""
    copy_stream=torch.cuda.Stream();compute=torch.cuda.current_stream();it=iter(source)
    def move(batch):
        with torch.cuda.stream(copy_stream):return p.to_gpu(batch)
    batch=next(it,None);future=move(batch) if batch is not None else None
    while future is not None:
        compute.wait_stream(copy_stream);x,y,meta=future;x.record_stream(compute)
        for target in y:
            for z in target.values():z.record_stream(compute)
        batch=next(it,None);future=move(batch) if batch is not None else None
        yield x,y,meta
def timed(buf,mode):
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();r.seed_all(SEED)
    net,crit,proof=m.build(a.G28/'deimv2',a.G28/'model.safetensors',HW);startsha=r.parameter_digest(net)
    assert startsha==json.loads((a.G28/'B/transfer.json').read_bytes())['initial_parameters']
    net.cuda();crit.cuda().train()
    if mode=='channels_last':net.to(memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval().requires_grad_(False);opt=run.optimizer(net);p.trainmode(net);opt.zero_grad(set_to_none=True)
    sync=torch.cuda.synchronize;sync();tic=time.perf_counter();speed=[];losses=[];norms=[];step=0
    it=map(p.to_gpu,buf) if mode=='baseline' else prefetch(buf)
    for j,(x,y,_) in enumerate(it,1):
        if mode=='channels_last':x=x.contiguous(memory_format=torch.channels_last)
        loss=p.forward(net,crit,x,y,1);(loss/ACC).backward();losses.append(float(loss.detach()) if mode=='baseline' else loss.detach())
        if j%ACC:continue
        step+=1
        for group in opt.param_groups:group['lr']=PEAK[group['label']]*run.lr_scale(step)
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);run.update(ema,net,step)
        norms.append(float(norm) if mode=='baseline' else norm.detach());sync();t=time.perf_counter();speed.append(t-tic);tic=t
    loss=list(map(float,losses));grad=list(map(float,norms));assert np.isfinite(loss+grad).all() and len(speed)==len(buf)//ACC
    out=dict(mode=mode,n=len(buf)*MICRO,timed_images=(step-2)*MICRO*ACC,images_sec=(step-2)*MICRO*ACC/sum(speed[2:]),median_seconds=statistics.median(speed[2:]),times=speed,loss=loss,grad=grad,peak_GiB=torch.cuda.max_memory_allocated()/2**30,state=r.parameter_digest(net),ema=r.parameter_digest(ema))
    event('throughput',mode=mode,ips=round(out['images_sec'],4),peak=round(out['peak_GiB'],3),loss=np.mean(loss),hash=out['state'][:14]);return out
def main():
    lock=start();p.initialize();buf=batches();out=[]
    for mode in ('baseline','overlap','channels_last'):
        try:row=timed(buf,mode)
        except Exception as e:
            if mode!='channels_last':raise
            event('not_supported',mode=mode,error=str(e)[:190]);continue
        if out:
            row['exact']=all(row[k]==out[0][k] for k in ('state','ema','loss','grad'));row['max_loss_difference']=float(abs(np.array(row['loss'])-out[0]['loss']).max())
        out.append(row)
    with (D/'detector_speed.json').open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    event('done',no_checkpoint=True)
if __name__=='__main__':main()
