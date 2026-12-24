"""Independent split, detector and rolling state. Source trees and historical models stay read-only."""
import math,time,sys,random,subprocess
import torch
from data54 import *
from v2_batches import worker_init
from torch.utils.data import DataLoader,ConcatDataset
from v2_validate import decode
from g28_train import p,m,io,TrainingViews,PEAK,PER,MICRO,ACC,SEED,HW,GIB

def once(path,obj):
    if path.exists():check(r.read(path)==obj,'identity mismatch: '+str(path))
    else:r.dump(path,obj)

def save_state(run,key,net,ema,opt,rec):
    space();e=rec['epoch'];a=np.random.get_state()
    rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=(a[0],a[1].tolist(),*a[2:]))
    data=dict(plan=key,record=rec,net=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),rng=rng)
    path=run/f'rolling_{e%2}.pt';r.write_atomic(path,lambda f:torch.save(data,f))
    row=dict(plan=key,epoch=e,step=rec['step'],path=path.name,sha256=digest(path))
    r.dump(run/f'epoch_{e:03d}.json',dict(**rec,checkpoint=row));r.dump(run/'last.json',row)
    return row

def restore(run,key,net,ema,opt):
    if not (run/'last.json').exists():return 0
    a=r.read(run/'last.json');path=run/a['path']
    check(a['path']==f"rolling_{a['epoch']%2}.pt" and a['plan']==key and a['sha256']==digest(path),'unsafe resume')
    obj=torch.load(path,weights_only=True,map_location='cpu');e=a['epoch'];rec=obj['record']
    check(rec['epoch']==e and rec['step']==a['step']==e*PER and obj['plan']==key,'wrong epoch')
    check([z['names'] for z in opt.param_groups]==[z['names'] for z in obj['optimizer']['param_groups']],'parameter group drift')
    net.load_state_dict(obj['net'],strict=True);ema.load_state_dict(obj['ema'],strict=True);opt.load_state_dict(obj['optimizer'])
    s=obj['rng'];torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state(s['cuda']);random.setstate(s['python']);b,c,*d=s['numpy'];np.random.set_state((b,np.asarray(c,dtype=np.uint32),*d))
    r.event(run,'restored',epoch=e,step=a['step']);return e

def eval_loader(tr,va):
    parts=[];batches=[];k=0
    for raw in (tr,va):
        ds=object.__new__(v.V2Dataset);ds.data=raw;ds.width=HW[1];ds.seed=None;ds.epoch=0;parts.append(ds)
        batches.extend(list(range(j,min(j+2,k+len(ds)))) for j in range(k,k+len(ds),2));k+=len(ds)
    check(k==2000 and len(batches)==1001,'evaluation batches')
    return DataLoader(ConcatDataset(parts),batch_sampler=batches,num_workers=4,worker_init_fn=worker_init,persistent_workers=True,pin_memory=True,multiprocessing_context='spawn',prefetch_factor=2,collate_fn=v.collate,generator=torch.Generator().manual_seed(SEED))

@torch.inference_mode()
def evaluate(tag,key,ema,valid,ep):
    run=D/tag;out=C/tag;done=run/f'eval_{ep:03d}.json';ck=out/f'ema_{ep:03d}.pt';file=out/f'pred_{ep:03d}.npz'
    if done.exists():
        q=r.read(done);check(q['plan']==key and q['ema']==digest(ck) and q['pred']==digest(file),'changed evaluation cache');return
    t=time.monotonic();space();r.event(run,'eval_start',epoch=ep);ema.eval()
    check(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'precision')
    r.write_atomic(ck,lambda f:torch.save(dict(plan=key,epoch=ep,ema=ema.state_dict()),f));sha=digest(ck)
    names=[];pred=[];s=split(tag)
    for inputs,_,meta in valid:
        pred.extend(decode(ema(inputs.cuda(non_blocking=True))));names.extend(z['name'] for z in meta)
        if len(names) in (500,1000,1333,1667,2000):r.event(run,'eval_batch',epoch=ep,n=len(names),sec=round(time.monotonic()-t,2))
    arr=np.asarray(pred,dtype=np.float64)
    check(names==s['train']+s['val'] and arr.shape==(2000,100,6) and np.isfinite(arr).all(),'broken predictions')
    r.write_atomic(file,lambda f:np.savez(f,names=names,pred=arr,ema=sha,plan=key));row=dict(epoch=ep,plan=key,ema=sha,pred=digest(file),seconds=round(time.monotonic()-t,1))
    r.dump(done,row);r.event(run,'eval_cached',**row)

def fit(tag,tr,va,store,order,cfg):
    run=D/tag;key=r.identity(cfg);a,b=store.apply(tr),store.apply(va)
    loader=io.load(TrainingViews(a,SEED,HW),MICRO,6,SEED,order,prefetch=1);valid=eval_loader(a,b)
    r.seed_all(SEED);net,crit,proof=m.build(O/'deimv2',O/'model.safetensors',HW);proof['initial_parameters']=r.parameter_digest(net)
    check(proof==r.read(O/'B/transfer.json') and proof['sha256']==m.COCO_SHA256,'initial parameter drift')
    once(run/'transfer.json',proof);net.cuda();crit.cuda().train();ema=copy.deepcopy(net).eval().requires_grad_(False);opt=g.optimizer(net)
    last=restore(run,key,net,ema,opt);step=last*PER;scoring=[]
    r.event(run,'ready',tag=tag,completed=last,plan=key,init=proof['initial_parameters'],params=proof['trainable_params'],gpu=cfg['device'],free=space())
    def measure(e):
        if not (run/f'score_{e:03d}.json').exists():scoring.append(subprocess.Popen([sys.executable,str(D/'measure54.py'),tag,str(e)],stdin=subprocess.DEVNULL))
    for e in EPOCHS:
        if e<=last:
            if e<last:check((run/f'eval_{e:03d}.json').exists(),'missing earlier evaluation')
            evaluate(tag,key,ema,valid,e);measure(e)
    for e in range(last+1,25):
        wall=time.monotonic();sampling=order.reset(e);check(sampling==cfg['sampling'][str(e)],'order drift')
        p.trainmode(net);torch.cuda.reset_peak_memory_stats();opt.zero_grad(set_to_none=True)
        losses=[];norms=[];boxes=0;names=[];wait=0.;end=time.monotonic()
        for i,batch in enumerate(loader,1):
            wait+=time.monotonic()-end;x,y,meta=p.to_gpu(batch);ids=[j['name'] for j in meta]
            check(len(x)==MICRO and ids==[tr.names[int(j)] for j,_,_ in order.keys[len(names):len(names)+MICRO]],'sampler/worker mismatch');names.extend(ids)
            loss=p.forward(net,crit,x,y,e);(loss/ACC).backward();z=loss.detach().item();check(math.isfinite(z),'loss nonfinite');losses.append(z);boxes+=sum(len(j['labels']) for j in y)
            if i%ACC==0:
                step+=1;factor=g.lr_scale(step)
                for group in opt.param_groups:group['lr']=PEAK[group['label']]*factor
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);g.update(ema,net,step);norms.append(float(norm))
                if len(norms) in (1,5,20,40,60,84):
                    dur=time.monotonic()-wall;r.event(run,'train',epoch=e,step=step,epoch_step=len(norms),n=len(names),seconds=round(dur,2),img_s=round(len(names)/dur,3),input_wait=round(wait,2),loss=round(sum(losses)/len(losses),5),grad=round(norms[-1],3),lr=PEAK['detector']*factor,peak_gib=round(torch.cuda.max_memory_allocated()/GIB,3))
            end=time.monotonic()
        check(step==e*PER and len(names)==1344 and len(norms)==PER and set(names)<=set(tr.names),'invalid epoch')
        secs=time.monotonic()-wall;rec=dict(epoch=e,step=step,seconds=secs,images_sec=len(names)/secs,loss=sum(losses)/len(losses),grad=sum(norms)/len(norms),boxes=boxes,samples=len(names),sampling=sampling,input_wait=wait,lr={k:z*factor for k,z in PEAK.items()},peak=torch.cuda.max_memory_allocated()/GIB)
        row=save_state(run,key,net,ema,opt,rec);r.event(run,'saved',**row,wall=round(time.monotonic()-wall,2),free=space())
        del loss,x,y,batch
        if e in EPOCHS:evaluate(tag,key,ema,valid,e);measure(e)
    rc=[proc.wait() for proc in scoring];check(not any(rc) and all((run/f'score_{e:03d}.json').exists() for e in EPOCHS),'score jobs failed: '+str(rc))
    row=dict(plan=key,epoch=24,step=step,primary=20,scores={str(e):digest(run/f'score_{e:03d}.json') for e in EPOCHS})
    r.dump(run/'complete.json',row);r.event(run,'complete',**row)

def main(tag):
    check(tag in ('Distribution','Random'),'invalid tag');run=D/tag;lock=acquire();(C/tag).mkdir(exist_ok=True)
    if (run/'complete.json').exists():
        row=r.read(run/'complete.json');check(all(digest(run/f'score_{e:03d}.json')==row['scores'][str(e)] for e in EPOCHS),'finished scores changed');return
    r.event(run,'setup',tag=tag,pid=os.getpid(),free=space());p.initialize();tr,va=datasets(tag);cfg,order=plan(tag,tr,va)
    once(run/'roster.json',dict(train=tr.names,val=va.names));r.event(run,'audit_ok',tag=tag,train=len(tr),val=len(va),gt=cfg['counts'],masks=cfg['template_counts'],refs=split(tag)['summary']['supported'])
    store=io.SessionViews(tr,va,threads=7)
    try:
        cfg['ram']=store.digest;once(run/'plan.json',cfg);r.dump(run/'memory.json',store.info)
        check(sum(len(j['labels']) for j in store.items['train'])==COUNTS[tag][0],'actual train label count')
        r.event(run,'ram_ok',**store.info);fit(tag,tr,va,store,order,cfg)
    finally:store.close()

if __name__=='__main__':
    try:main(sys.argv[1])
    except Exception as ex:
        if sys.argv[1] in ('Distribution','Random'):r.event(D/sys.argv[1],'failed',error=repr(ex))
        raise
