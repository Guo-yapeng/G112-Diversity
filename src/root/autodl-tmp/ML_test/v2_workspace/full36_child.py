"""Fixed second F02 from the epoch 36 EMA. The epoch 20 child remains read-only."""
import copy,os,time
from pathlib import Path
import torch
import v2_entry as v
import full_train as ft
from v2_entry import require,sha
from v2_run import read,dump,event,identity,now,parameter_digest,rate,seed_all
from full_io import FullViews,load
from full_sampler import FullOrder

def preserve(source,cf,last):
    require(last==read(source/'last.json') and last['step']==4500 and last['epoch']==36,'Wrong parent epoch')
    path=source/'epoch_036.pt'
    original=source/'last.pt'
    require(last['sha256']==sha(original),'Wrong parent digest')
    # last.pt is always replaced with a new inode by write_atomic, never modified in place.
    if not path.exists():os.link(original,path)
    require(os.path.samefile(path,original) and sha(path)==last['sha256'],'Pin failed')
    path.chmod(0o400)
    ft.fixed(source/'epoch_036.json',dict(last,file=path.name))
    (source/'epoch_036.json').chmod(0o400)
    state=ft.checkpoint(source,'epoch_036',cf)
    require(state['next_epoch']==37 and state['schedule']==ft.schedule(cf,4500) and
            state['config']==cf and state['record']==read(source/'metrics_036.json') and
            state['accumulation_pending']==0 and len(state['optimizer']['state'])==776,'Incomplete parent')
    for k in ('net','ema'):
        require(all(torch.isfinite(t).all().item() for n,t in state[k].items() if t.is_floating_point()
                    and not n.endswith('.anchors')),'Nonfinite model state')
    ema={k:state[k] for k in ('run','signature','arm','epoch','step','ema')}
    return ft.lock_epoch(source,cf,'epoch_036_ema',dict(**ema,kind='ema'))

def config(root,meta):
    require(meta['arm']=='F01' and meta['epoch']==36 and meta['step']==4500 and meta['kind']=='ema'
            and meta['run']==str(root/'F01') and meta['file']=='epoch_036_ema.pt','Incorrect EMA')
    ref=read(root/'F02/config.json')
    require(ref==ft.config(root,'F02',ft.intact(root)['ema']),'Earlier hyperparameters changed')
    code=dict(ref['code'],**{n:sha(v.HERE/n) for n in ('full36_child.py','full36_queue.py')})
    cf=dict(ref,phase='full_v2_72_fork36',init='F01-epoch036-EMA',weight_sha256=meta['sha256'],source_checkpoint=meta,code=code)
    require(cf['epochs']==8 and cf['order_offset']==72 and cf['sampling_cap']==107 and cf['freeze_epochs']==0 and
            cf['split']=='full' and cf['train_labels']=='v2' and cf['batch']==8 and cf['accumulate']==2 and
            cf['seed']==42 and cf['input_hw']==[864,1536] and cf['samples_per_epoch']==2000 and
            cf['mode']=='gated' and cf['balance'] and not cf['degrade'] and cf['exp']=='F02','F02 settings')
    return cf

def build(root,run,cf,parent):
    h=cf['source_checkpoint']
    require(all(parent[k]==h[k] for k in ('epoch','arm','kind','step','run','signature')) and parent['epoch']==36
            and parent['kind']=='ema' and not set(parent)&{'net','optimizer','rng'},'Incorrect initialization')
    seed_all(42)
    net=v.make_dfine('l',(864,1536))
    net.load_state_dict(parent['ema'],strict=True)
    require(ft.same(net.state_dict(),parent['ema']),'EMA transfer failed')
    transfer=dict(source=h,parameter_sha256=parameter_digest(net),exact=True)
    ft.fixed(run/'transfer.json',transfer)
    net.cuda()
    crit=ft.core.criterion(cf['input_hw'])
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=ft.core.optimizer(net,cf)
    require(not opt.state,'Inherited optimizer')
    layout=[dict(family=g['family'],peak=g['peak'],decay=g['weight_decay'],names=g['param_names']) for g in opt.param_groups]
    require(layout==read(root/'F02/layout.json'),'Optimizer family or parameter ordering changed')
    ft.fixed(run/'layout.json',layout)
    return net,ema,crit,opt

def train(root,run,cf,ds,mem,plan,base):
    run.mkdir(exist_ok=True)
    ft.fixed(run/'config.json',cf)
    parent=ft.checkpoint(root/'F01','epoch_036_ema',base)
    model=build(root,run,cf,parent)
    del parent
    order=FullOrder(ds,plan['F02'])
    loader=load(FullViews(ds,mem),8,8,42,order,prefetch=2)
    start=step=0
    if (run/'last.json').exists():
        ck=ft.checkpoint(run,'last',cf)
        start,step=ft.restore(ck,run,cf,model,loader)
        require(1<=start<=8,'Invalid F02 resume')
        ft.fixed(run/f'metrics_{start:03d}.json',ck['record'])
        ft.snapshot(run,cf,ck)
        del ck
    else:
        require(not (run/'last.pt').exists() and not model[-1].state,'Not a fresh F02 optimizer')
    event(run,'ready',epoch=start+1,step=step,loaded='same-branch-last' if start else cf['init'],
          source_sha256=cf['weight_sha256'],optimizer_states=len(model[-1].state),signature=identity(cf),target=8,
          init_sha256=parameter_digest(model[0]),frames=2000,ram=mem.digest)
    for ep in range(start+1,9):
        wall=time.monotonic()
        rec=ft.train_epoch(run,cf,ep,*model,order,loader,step)
        step=rec['step']
        previous=read(root/'F02'/f'metrics_{ep:03d}.json')
        require(step==ep*125 and rec['sampling']==plan['F02'][ep][1] and rec['sampling']['target']==107 and
                rec['samples']==2000 and not rec['backbone_frozen'] and rec['lr']==rate(cf,step),'Child schedule')
        require(all(rec[k]==previous[k] for k in ('boxes','sampling','step','samples','lr','lr_by_group','backbone_frozen')),
                'Sampling, geometry or learning rates differ from first F02')
        rec.update(finished=now(),wall_to_save=round(time.monotonic()-wall,3))
        state=ft.payload(run,cf,ep,model,loader,rec)
        ft.write_last(run,state)
        ft.fixed(run/f'metrics_{ep:03d}.json',rec)
        ft.snapshot(run,cf,state)
        del state
        event(run,'epoch_saved',epoch=ep,step=step,seconds=round(time.monotonic()-wall,3),loss=rec['loss'],
              lr=rec['lr'],covered=rec['sampling']['covered'],target=8)
    last=ft.checkpoint(run,'last',cf)
    require(last['step']==1000 and last['epoch']==8 and ft.same(last['net'],model[0].state_dict())
            and ft.same(last['ema'],model[1].state_dict()) and ft.same(last['optimizer'],model[-1].state_dict()),'Final reload')
    ft.fixed(run/'through_008.json',dict(steps=1000,epochs=8,checkpoint=read(run/'last.json')))
    event(run,'finished',epoch=8,step=1000)

def follow(root,folder,ds,mem,plan,h):
    source=root/'F01'
    run=folder/'F02'
    base=read(source/'config.json')
    require(base==ft.config(root,'F01') and read(folder/'plan.json')['memory']==mem.digest,'Changed F01 inputs')
    for i in range(21,37):
        r=read(source/f'metrics_{i:03d}.json')
        require(r['step']==125*i and r['lr']==rate(base,125*i) and r['sampling']==plan['F01'][i][1],'F01 sequence changed')
    meta=preserve(source,base,h)
    cf=config(root,meta)
    event(folder,'training',arm='F02',source=meta['sha256'],target=8,from_epoch=36,cap=107)
    train(root,run,cf,ds,mem,plan,base)
    ft.release()
    saved=[]
    for n in (2,4,6,8):
        tag=f'epoch_{n:03d}_ema'
        obj=ft.checkpoint(run,tag,cf)
        require(obj['epoch']==n and obj['step']==n*125,'Incomplete EMA')
        saved.append(read(run/(tag+'.json')))
        del obj
    coverage={}
    for arm,where,total in [('F01',source,36),('F02',run,8)]:
        ids=set()
        for ep in range(1,total+1):
            rec=read(where/f'metrics_{ep:03d}.json')
            require(rec['step']==125*ep and rec['sampling']==plan[arm][ep][1],'History drift')
            ids.update(k[0] for k in plan[arm][ep][0])
        require(len(ids)==2000,'Incomplete image coverage')
        coverage[arm]=len(ids)
    require(sha(source/meta['file'])==meta['sha256'] and sha(source/'epoch_036.pt')==h['sha256'],'F01 changed')
    dump(folder/'result.json',dict(time=now(),parent=h,full=read(source/'epoch_036.json'),ema=meta,signature=identity(cf),
         child=read(run/'last.json'),child_ema=saved,matched_sampling=True,coverage=coverage,held_out=False,
         F01=[21,36],F02=[1,8],next_F01_step=4501,source_sha256=sha(v.HERE/'full36_child.py')))
