"""Full-v2 fork. F01 keeps its original 72-epoch clock, F02 starts a fresh AdamW on the epoch 20 EMA."""
import copy,gc,hashlib,io,json,os,random,shutil,time
from pathlib import Path
import numpy as np
import torch
import s2_fast_core as core
import v2_entry as v
from v2_entry import sha,require
from v2_run import read,dump,identity,now,event,rate,parameter_digest,write_atomic,seed_all,space
from v2_batches import ViewOrder
from pt_train import train_epoch
from full_io import FullViews,load
from full_sampler import FullOrder,SEED,N,CAP

STEPS=125
BRANCH=20
TUNE=8

def fixed(p,d):
    if p.exists(): require(read(p)==d,'Mismatch in '+str(p))
    else: dump(p,d)

def config(root,arm,parent=None):
    inputs=read(root/'inputs.json')
    cf=core.config('S03')
    cf.update(phase='full_v2_72_fork20',exp=arm,fold=None,split='full',val_labels=None,validation_batch=None,
              val_interval=None,metric=None,recheck=None,selection='fixed epochs, no held-out images',
              samples_per_epoch=N,order_offset=0,full_manifest=identity(inputs),
              ram_sha256=read(root/'memory.json')['sha256'],code={**inputs['code'],'full_train.py':sha(v.HERE/'full_train.py')},
              train_labels='v2',input_storage='full-v2-fresh-memory',frames=N)
    if arm=='F02':
        require(parent['epoch']==20 and parent['step']==2500 and parent['arm']=='F01' and parent['kind']=='ema','Parent provenance')
        cf.update(epochs=TUNE,init='F01-epoch020-EMA',weight_sha256=parent['sha256'],source_checkpoint=parent,
                  lr=2e-5,min_lr=1e-6,peaks=dict(backbone=1e-6,encoder=5e-6,decoder=1e-5,head=2e-5,sensor=2e-5),
                  warmup_epochs=1,freeze_epochs=0,order_offset=72,sampling_cap=CAP)
    else:
        require(arm=='F01' and cf['epochs']==72 and cf['weight_sha256']==core.DIGEST,'Original schedule')
    require(cf['seed']==42 and cf['samples_per_epoch']==STEPS*16 and cf['batch']==8 and cf['accumulate']==2
            and cf['mode']=='gated' and cf['balance'] and not cf['degrade'] and cf['input_hw']==[864,1536],'Base plan')
    return cf

def same(a,b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape==b.shape and a.dtype==b.dtype and torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return type(a)==type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

def rng(loader):
    name,nums,pos,has,z=np.random.get_state()
    return dict(python=random.getstate(),numpy=(name,nums.tolist(),pos,has,z),
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),loader=loader.generator.get_state())

def restore_rng(loader,d):
    random.setstate(d['python'])
    name,nums,pos,has,z=d['numpy']
    np.random.set_state((name,np.array(nums,dtype=np.uint32),pos,has,z))
    torch.set_rng_state(d['cpu'])
    torch.cuda.set_rng_state_all(d['cuda'])
    loader.generator.set_state(d['loader'])
    require(same(rng(loader),d),'Random state mismatch')

def schedule(cf,step):
    total=cf['epochs']*(cf['samples_per_epoch']//16)
    return dict(kind='analytic cosine',finished=step,total_steps=total,warmup=cf['warmup_epochs']*(cf['samples_per_epoch']//16),
                current_lr=rate(cf,step),next_lr=rate(cf,step+1) if step<total else None)

def make(run,cf,parent_state=None):
    seed_all(SEED)
    if parent_state is None:
        net,transfer=core.initialize(cf)
        require(transfer['sha256']==core.DIGEST and transfer['parameter_sha256']==core.INIT and
                transfer['loaded_entries']==1156 and transfer['anchors']==27216,'Official initialization')
    else:
        require(cf['exp']=='F02' and parent_state['kind']=='ema' and parent_state['epoch']==20,'Bad branch')
        net=v.make_dfine('l',(864,1536))
        net.load_state_dict(parent_state['ema'],strict=True)
        require(same(net.state_dict(),parent_state['ema']),'F02 EMA transfer')
        transfer=dict(source=cf['source_checkpoint'],parameter_sha256=parameter_digest(net),exact=True)
    fixed(run/'transfer.json',transfer)
    net.cuda()
    crit=core.criterion(cf['input_hw'])
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=core.optimizer(net,cf)
    require(not opt.state,'Nonempty optimizer')
    layout=[dict(family=g['family'],peak=g['peak'],decay=g['weight_decay'],names=g['param_names']) for g in opt.param_groups]
    fixed(run/'layout.json',layout)
    return net,ema,crit,opt

def payload(run,cf,ep,model,loader,rec):
    net,ema,crit,opt=model
    step=rec['step']
    return dict(run=str(run),arm=cf['exp'],signature=identity(cf),kind='resume',epoch=ep,step=step,
                config=cf,net=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                criterion=crit.state_dict(),schedule=schedule(cf,step),rng=rng(loader),record=rec,
                next_epoch=ep+1,precision=cf['precision'],scaler=None,accumulation_pending=0)

def restore(state,run,cf,model,loader):
    net,ema,crit,opt=model
    ep,step=state['epoch'],state['step']
    require(state['run']==str(run) and state['config']==cf and state['signature']==identity(cf) and
            state['arm']==cf['exp'] and state['kind']=='resume' and state['schedule']==schedule(cf,step)
            and step==ep*(cf['samples_per_epoch']//16) and state['accumulation_pending']==0 and
            state['scaler'] is None and state['next_epoch']==ep+1,'Resume state or schedule')
    require([g['param_names'] for g in opt.param_groups]==[g['param_names'] for g in state['optimizer']['param_groups']],'AdamW layout')
    net.load_state_dict(state['net'],strict=True)
    ema.load_state_dict(state['ema'],strict=True)
    crit.load_state_dict(state['criterion'],strict=True)
    opt.load_state_dict(state['optimizer'])
    restore_rng(loader,state['rng'])
    require(same(net.state_dict(),state['net']) and same(ema.state_dict(),state['ema'])
            and same(opt.state_dict(),state['optimizer']) and same(crit.state_dict(),state['criterion']),'Resume roundtrip')
    return ep,step

def header(path,state):
    return dict(file=path.name,sha256=sha(path),size=path.stat().st_size,**{k:state[k] for k in ('run','arm','kind','epoch','step','signature')})

def checkpoint(run,tag,cf):
    path=run/(tag+'.pt')
    meta=read(run/(tag+'.json'))
    require(meta['run']==str(run) and meta['file']==path.name and meta['signature']==identity(cf) and
            meta['arm']==cf['exp'] and sha(path)==meta['sha256'],'Wrong checkpoint or digest')
    obj=torch.load(path,map_location='cpu',weights_only=True)
    require(all(obj[k]==meta[k] for k in ('run','arm','kind','epoch','step','signature')) and
            obj['step']==obj['epoch']*STEPS and (obj['kind']=='ema')==tag.endswith('_ema'),'Wrong step or source')
    return obj

def write_last(run,state):
    space()
    p=run/'last.pt'
    write_atomic(p,lambda f:torch.save(state,f))
    dump(run/'last.json',header(p,state))

def lock_epoch(run,cf,tag,state,from_last=False):
    p=run/(tag+'.pt')
    if not p.exists():
        space()
        if from_last:
            with (run/'last.pt').open('rb') as src:
                write_atomic(p,lambda f:shutil.copyfileobj(src,f,2**20))
            require(sha(p)==read(run/'last.json')['sha256'],'Corrupt preserved checkpoint')
        else: write_atomic(p,lambda f:torch.save(state,f))
    if not p.with_suffix('.json').exists(): dump(p.with_suffix('.json'),header(p,state))
    stored=checkpoint(run,tag,cf)
    require(same(state,stored),'Snapshot mismatch')
    p.chmod(0o400)
    p.with_suffix('.json').chmod(0o400)
    return read(p.with_suffix('.json'))

def snapshot(run,cf,state):
    ep=state['epoch']
    tag=f'epoch_{ep:03d}'
    if cf['exp']=='F01' and ep==20:
        lock_epoch(run,cf,tag,state,True)
    if (cf['exp']=='F01' and ep in (20,60,65,70,72)) or (cf['exp']=='F02' and ep in (2,4,6,8)):
        only={k:state[k] for k in ('run','signature','arm','epoch','step','ema')}
        receipt=lock_epoch(run,cf,tag+'_ema',dict(**only,kind='ema'))
        event(run,'ema_preserved',epoch=ep,step=state['step'],sha256=receipt['sha256'])

def release():
    gc.collect()
    torch.cuda.empty_cache()

def preflight(root,cf,ds,store):
    run=root/'probe'
    run.mkdir(exist_ok=True)
    cfg=dict(cf,probe=True,samples_per_epoch=16)
    model=make(run,cfg)
    order=ViewOrder(ds,42,True)
    loader=load(FullViews(ds,store),8,2,42,order,prefetch=1)
    rec=train_epoch(run,cfg,1,*model,order,loader,0)
    state=payload(run,cfg,1,model,loader,rec)
    with io.BytesIO() as buf:
        torch.save(state,buf)
        buf.seek(0)
        loaded=torch.load(buf,map_location='cpu',weights_only=True)
    require(same(state,loaded),'Probe serialize')
    del state,model
    release()
    model=make(run,cfg)
    restore(loaded,run,cfg,model,loader)
    del loaded
    second=train_epoch(run,cfg,2,*model,order,loader,1)
    third=train_epoch(run,cfg,3,*model,order,loader,2)
    peak=max(r['peak_gib'] for r in (rec,second,third))
    require([r['backbone_frozen'] for r in (rec,second,third)]==[True,True,False] and third['step']==3 and
            peak<torch.cuda.get_device_properties(0).total_memory/2**30*.94,'Probe GPU budget')
    dump(run/'passed.json',dict(passed=True,steps=3,peak=peak,full_roundtrip=True,signature=identity(cf),ram=store.digest))
    event(root,'probe_passed',peak=peak,steps=3)

def fit(root,ds,store,plan,cf,target,continuation=False):
    arm=cf['exp']
    run=root/arm
    run.mkdir(exist_ok=True)
    fixed(run/'config.json',cf)
    parent=None
    if arm=='F02':
        parent=checkpoint(root/'F01','epoch_020_ema',read(root/'F01/config.json'))
        require(parent['epoch']==20 and cf['weight_sha256']==sha(root/'F01/epoch_020_ema.pt'),'Wrong child parent')
    model=make(run,cf,parent)
    del parent
    order=FullOrder(ds,plan[arm])
    loader=load(FullViews(ds,store),8,8,42,order,prefetch=2)
    start=step=0
    origin=cf['init']
    if (run/'last.json').exists():
        tag='last'
        if continuation and read(run/'last.json')['epoch']==20:tag='epoch_020'
        ck=checkpoint(run,tag,cf)
        start,step=restore(ck,run,cf,model,loader)
        origin=tag
        require(start<=target and (not continuation or start>=20),'Wrong resume target')
        fixed(run/f'metrics_{start:03d}.json',ck['record'])
        snapshot(run,cf,ck)
        del ck
    else:
        require(not continuation and not (run/'last.pt').exists() and not model[-1].state,'Non-fresh start')
    event(run,'ready',epoch=start+1,step=step,loaded=origin,optimizer_states=len(model[-1].state),
          source_sha256=cf['weight_sha256'],signature=identity(cf),schedule_epochs=cf['epochs'],target=target,
          init_sha256=parameter_digest(model[0]),frames=N,ram=store.digest)
    for ep in range(start+1,target+1):
        wall=time.monotonic()
        rec=train_epoch(run,cf,ep,*model,order,loader,step)
        step=rec['step']
        require(step==ep*STEPS and rec['sampling']==plan[arm][ep][1] and rec['samples']==N and
                rec['backbone_frozen']==(ep<=cf['freeze_epochs']) and rec['lr']==rate(cf,step),'Training contract drift')
        rec.update(finished=now(),wall_to_save=round(time.monotonic()-wall,3))
        state=payload(run,cf,ep,model,loader,rec)
        write_last(run,state)
        fixed(run/f'metrics_{ep:03d}.json',rec)
        snapshot(run,cf,state)
        del state
        event(run,'epoch_saved',epoch=ep,step=step,seconds=round(time.monotonic()-wall,3),
              loss=rec['loss'],lr=rec['lr'],covered=rec['sampling']['covered'],target=target)
    require(step==target*STEPS and read(run/'last.json')['epoch']==target,'Incomplete run')
    if arm=='F01' and target==20:
        require(not continuation,'Rewind')
        state=checkpoint(run,'epoch_020',cf)
        parent=checkpoint(run,'epoch_020_ema',cf)
        require(same(state['ema'],parent['ema']) and same(state['net'],model[0].state_dict()) and
                same(state['optimizer'],model[-1].state_dict()),'Preserved state mismatch')
        del parent,model
        release()
        restored=make(run,cf)
        ep,step=restore(state,run,cf,restored,loader)
        require(ep==20 and step==2500 and state['schedule']['total_steps']==9000 and
                state['schedule']['next_lr']==rate(cf,2501) and bool(restored[-1].state),'Discontinuous timeline')
        proof=dict(epoch=ep,step=step,next_epoch=21,next_step=2501,schedule=state['schedule'],
                   adamw_entries=len(restored[-1].state),full=read(run/'epoch_020.json'),
                   ema=read(run/'epoch_020_ema.json'),config_sha256=identity(cf),
                   next_sampling=plan[arm][21][1],checks=['net','ema','AdamW','criterion','schedule','rng','loader'])
        fixed(run/'resume_verified.json',proof)
        event(run,'paused_verified',epoch=ep,step=step,next_step=2501,next_lr=rate(cf,2501))
    else:
        last=checkpoint(run,'last',cf)
        require(same(last['net'],model[0].state_dict()) and same(last['ema'],model[1].state_dict())
                and same(last['optimizer'],model[-1].state_dict()),'Last reload failure')
        fixed(run/f'through_{target:03d}.json',dict(steps=step,epochs=target,checkpoint=read(run/'last.json')))
        event(run,'finished',epoch=target,step=step)

def check_sources(root,inputs):
    base=core.code_hashes()
    require(all((base[k] if k in base else sha(v.HERE/k))==h for k,h in inputs['code'].items())
            and read(root/'runner.json')['sha256']==sha(v.HERE/'full_train.py'),'Source drift')
    require(sha(v.PROJECT/'checkpoints/dfine_l_obj2coco.pth')==core.DIGEST,'Official file drift')

def intact(root):
    run=root/'F01'
    proof=read(run/'resume_verified.json')
    for k in ['full','ema']:
        h=proof[k]
        require(sha(run/h['file'])==h['sha256'] and h==read((run/h['file']).with_suffix('.json')),'F01 fork changed')
    return proof

def drive(root,ds,store,plan,inputs,args):
    check_sources(root,inputs)
    src=root/'archived'
    src.mkdir(exist_ok=True)
    cf=config(root,'F01')
    for name,h in cf['code'].items():
        if not name.endswith('.py'):continue
        if not (src/name).exists():shutil.copyfile(v.HERE/name,src/name)
        require(sha(src/name)==h,'Code archive')
    fixed(root/'plan.json',dict(f01=cf,pause_epoch=20,branch='F02 from 20 EMA, no optimizer transfer',
                               e20=schedule(cf,2500),tune_epochs=8,cap=CAP,ema_epochs=[2,4,6,8]))
    if args.mode=='continue-f01':
        intact(root)
        require((root/'complete.json').exists() and read(root/'F01/last.json')['epoch']<args.to,'Unexpected continuation')
        event(root,'continuing_F01',target=args.to)
        fit(root,ds,store,plan,cf,args.to,True)
        intact(root)
        event(root,'continuation_saved',epoch=args.to,step=args.to*STEPS)
        return
    require(not (root/'complete.json').exists(),'Queue already complete')
    if not (root/'probe/passed.json').exists():
        event(root,'gpu_preflight')
        preflight(root,cf,ds,store)
        release()
    probe=read(root/'probe/passed.json')
    require(probe['passed'] and probe['ram']==store.digest and probe['signature']==identity(cf),'Probe state')
    if not (root/'F01/resume_verified.json').exists():
        event(root,'training',arm='F01',target=20)
        fit(root,ds,store,plan,cf,20)
        release()
    parent=intact(root)
    require(parent['config_sha256']==identity(cf) and read(root/'F01/config.json')==cf,'Different parent')
    check_sources(root,inputs)
    child=config(root,'F02',parent['ema'])
    event(root,'training',arm='F02',target=8,parent=parent['ema']['sha256'])
    fit(root,ds,store,plan,child,TUNE)
    release()
    check_sources(root,inputs)
    require(intact(root)==parent and sha(root/'F01/last.pt')==parent['full']['sha256'],'Main training modified by child')
    saved=[]
    for ep in (2,4,6,8):
        tag=f'epoch_{ep:03d}_ema'
        obj=checkpoint(root/'F02',tag,child)
        require(obj['epoch']==ep and obj['step']==ep*STEPS,'Wrong EMA')
        saved.append(read(root/'F02'/(tag+'.json')))
        del obj
    covered={}
    for arm,n in [('F01',20),('F02',8)]:
        used=set()
        for i in range(1,n+1):
            rec=read(root/arm/f'metrics_{i:03d}.json')
            require(rec['step']==i*STEPS and rec['sampling']==plan[arm][i][1],'History drift')
            used.update(k[0] for k in plan[arm][i][0])
        require(len(used)==N,'Missed input')
        covered[arm]=len(used)
    report=dict(job=root.name,finished=now(),source=inputs,code=cf['code'],memory=store.info,coverage=covered,
        F01=parent,F02=dict(epochs=8,steps=1000,init_sha256=child['weight_sha256'],signature=identity(child),
        checkpoints=saved,last=read(root/'F02/last.json')),remaining_gib=space(),held_out=False)
    dump(root/'complete.json',report)
    event(root,'completed',F01=20,F02=8,sha256=sha(root/'complete.json'))
