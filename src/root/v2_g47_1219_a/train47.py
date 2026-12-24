"""G47 Fold 0 pilot / matched control / conditional full-data branch. Standalone entrypoint."""
from core47 import *
import argparse
from s2_views import train_view
from v2_batches import ViewOrder

def roster(full):
    ds=v.prepared(0,'full' if full else 'train')
    assert ds.names==(a.ALL if full else a.TR)
    if full:
        import full_sampler as fs
        order=fs.FullOrder(ds,fs.orders(ds)['F01'])
    else:
        assert not set(ds.names)&set(a.VAL)
        order=ViewOrder(ds,42,True)
    return ds,order

def sample(ds,key,w):
    i,ep,occ=key
    x,t=train_view(ds,i,ep,occ,42,(w*9//16,w))
    assert t['name']==ds.names[i]
    return x,np.column_stack((t['labels'].numpy(),t['boxes'].numpy())).astype('f')

def train_epoch(model,ds,order,ep,w,micro):
    mark=time.time()
    r.seed_all(SEED+ep)
    sampling=order.reset(20+ep)
    keys=order.keys
    steps=len(keys)//16
    assert (len(keys),steps)==((2000,125) if len(ds.names)==2000 else (1344,84))
    event('roster',ep=ep,stats=sampling,hash=r.identity([ds.names[j] for j,_,_ in keys]))
    probe.trainmode(model[0])
    torch.cuda.reset_peak_memory_stats()
    history=[]
    with ThreadPoolExecutor(8) as pool:
        def submit(j):return [pool.submit(sample,ds,k,w) for k in keys[16*j:16*(j+1)]]
        window=[submit(j) for j in range(2)]
        for j in range(steps):
            items=window.pop(0)
            if j+2<steps:window.append(submit(j+2))
            batches=([p.result() for p in items[i:i+micro]] for i in range(0,16,micro))
            history.append(step(*model,batches,w,ep,(ep-1)*steps+j+1,steps))
            if j in (0,1,4,9,19,29,39,49,59,69,79,99,119,steps-1):
                event('train',ep=ep,step=j+1,of=steps,elapsed=round(time.time()-mark,2),loss=round(float(np.mean(history,0)[0]),4),
                      norm=round(history[-1][1],3),peak=round(torch.cuda.max_memory_allocated()/2**30,2))
    event('epoch',ep=ep,loss=float(np.mean(history,0)[0]),boxes=int(np.sum(history,0)[2]),updates=steps,sec=round(time.time()-mark,2))
def write(name,payload):
    path=D/name
    assert shutil.disk_usage(D).free>1.1*2**30
    with path.open('xb') as f:torch.save(payload,f)
    event('save',file=name,sha=sha(path),size=path.stat().st_size)
def checkpoint(model,params,ep):
    net,ema,_,opt=model
    prefix=params.stage+str(params.width)+'_e%02d'%ep
    head=dict(stage=params.stage,width=params.width,epoch=ep,source=sha(__file__),core=sha(D/'core47.py'),micro=params.micro)
    write(prefix+'.pt',dict(**head,ema=ema.state_dict()))
    if ep==2 and params.stage=='val':
        write(prefix+'_state.pt',dict(**head,net=net.state_dict(),opt=opt.state_dict(),ema=ema.state_dict()))
def restore(model,params):
    source=D/(params.stage+str(params.width)+'_e02_state.pt')
    state=torch.load(source,weights_only=True,map_location='cpu')
    assert state['epoch']==2 and state['stage']==params.stage and state['width']==params.width and state['micro']==params.micro
    assert state['core']==sha(D/'core47.py') and state['source']==sha(__file__)
    model[0].load_state_dict(state['net'],strict=True)
    model[1].load_state_dict(state['ema'],strict=True)
    model[3].load_state_dict(state['opt'])
    event('resumed',sha=sha(source),epoch=2)
def train(params):
    w=params.width
    full=params.stage=='full'
    ds,order=roster(full)
    event('inputs',code=sha(__file__),full=full,v2=v.INPUT_HASH,raw=v.SOURCE_HASH,micro=params.micro,
        seed=SEED,sampler_seed=42,budget=16,epochs=params.epochs,shape=[w*9//16,w],scenes=len({a.info[n]['scene_group'] for n in ds.names}))
    model=setup(full,w)
    start=1
    if params.resume:
        restore(model,params)
        start=3
    for ep in range(start,params.epochs+1):
        train_epoch(model,ds,order,ep,w,params.micro)
        if ep%2==0:checkpoint(model,params,ep)
    return model[1]
def infer(net,params):
    w=params.width
    test=params.stage=='full' or params.test
    tag='test' if test else 'val'
    if test:bank=inf.read_verified(True)
    else:
        data=a.load(a.VAL)
        assert len(data)==667 and sum(len(k[1]) for k in data.values())==4588
        bank={n:data[n][0] for n in a.VAL}
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    before=inf.model
    inf.model=lambda full,width:net.eval()
    pred=inf.predict(bank,test,w,bs=2)
    inf.model=before
    name=(params.out or tag+str(w)+'_e%02d'%params.epochs)+'.npz'
    path=D/name
    with path.open('xb') as f:np.savez_compressed(f,names=list(bank),pred=pred)
    event('archive',file=name,shape=pred.shape,sha=sha(path),source=sha(G45/'infer45.py'),test=test)
def main():
    cmd=argparse.ArgumentParser()
    cmd.add_argument('--stage',choices=['val','full','control'],default='val')
    cmd.add_argument('--width',type=int,choices=(1536,2048),default=2048)
    cmd.add_argument('--micro',type=int,choices=(2,4),default=4)
    cmd.add_argument('--epochs',type=int,choices=(2,4),default=2)
    cmd.add_argument('--resume',action='store_true')
    cmd.add_argument('--infer',action='store_true')
    cmd.add_argument('--test',action='store_true')
    cmd.add_argument('--out')
    params=cmd.parse_args()
    assert not params.resume or (params.stage=='val' and params.epochs==4)
    assert not params.test or params.infer
    start=time.time()
    lock=begin()
    if params.infer:
        if not params.test:v.verify_inputs()
        net=setup(params.stage=='full',params.width)[1]
        path=D/(params.stage+str(params.width)+'_e%02d.pt'%params.epochs)
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert state['stage']==params.stage and state['epoch']==params.epochs and state['width']==params.width
        net.load_state_dict(state['ema'],strict=True)
        event('reload',file=path.name,sha=sha(path))
    else:net=train(params)
    gc.collect();torch.cuda.empty_cache()
    infer(net,params)
    event('done',sec=round(time.time()-start,2))
if __name__=='__main__':main()
