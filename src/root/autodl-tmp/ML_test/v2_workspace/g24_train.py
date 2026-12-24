"""G24 matched model experiment. Preserve G01 files and reference trainer."""
from unittest.mock import patch
import torch
import g01_train as g
import t34_train as base
import pt_transfer
from g24_detail import DetailGatedDFine
from v2_entry import require, sha, HERE, prepared
from v2_run import read, dump, event, now, identity, parameter_digest
from t12_views import build, SOURCE, check_scores

DETAIL={'gated.detail.reduce.weight','gated.detail.project.weight'}
OLD_GROUP=pt_transfer.group_name
OLD_EPOCH=base.train_epoch
OLD_MAKE=base.make_model


def family(name):
    return 'sensor' if name in DETAIL else OLD_GROUP(name)


def extend(net):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        net.gated=DetailGatedDFine(net.gated).cuda()
    return net.eval()


def upgraded(orig):
    return extend(OLD_MAKE(orig))


def rebuilt(ema,width):
    model,proof=build({k:v for k,v in ema.items() if k not in DETAIL},width)
    model=extend(model)
    model.gated.detail.load_state_dict({k.removeprefix('gated.detail.'):ema[k] for k in DETAIL},strict=True)
    require(all(torch.equal(model.state_dict()[k].cpu(),ema[k].cpu()) for k in DETAIL),'Detail restore')
    proof['exact']+=2
    return model,proof


def epoch(run,cfg,ep,net,ema,crit,opt,order,loader,step):
    d=net.gated.detail
    counters=[0]
    moments=[]
    def watch(module,args,out):
        i=counters[0]
        if ep==1 and i in (0,2,98,166):
            moments.append((i//2+1,out.detach().float().square().mean().sqrt()))
        counters[0]+=1
    def grad_check(optimizer,args,kwargs):
        i=counters[0]//2
        if ep==1 and i in (1,2,50,84):
            norms=[float(p.grad.norm()) for p in d.parameters()]
            require(norms[1]>0 and (i==1 or norms[0]>0),'Missing branch gradient')
            event(run,'detail_grad',epoch=ep,step=i,reduce=norms[0],project=norms[1],
                  peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
    forward=d.register_forward_hook(watch)
    gradient=opt.register_step_pre_hook(grad_check)
    try:
        item=OLD_EPOCH(run,cfg,ep,net,ema,crit,opt,order,loader,step)
    finally:
        forward.remove()
        gradient.remove()
    require(counters[0]==168 and float(ema.gated.detail.project.weight.norm())>0,'Branch not updated')
    item['detail']=dict(project_norm=float(d.project.weight.detach().norm()),
                        ema_project_norm=float(ema.gated.detail.project.weight.norm()),
                        rms={str(i):float(x) for i,x in moments})
    return item


def fit(root,control,prior,store,ref,orig,codes,resume):
    event(root,'preflight')
    standard=base.preflight(root,orig,store,ref)
    base.release()
    require(standard==prior['preflight'],'G01 initial parameters drift')
    with patch.object(base,'make_model',upgraded):
        init=base.preflight(root,orig,store,ref)
    base.release()
    require(init['match_t00'] and init['initial']!=standard['initial'],'Preflight error')
    raw=prepared(0,'train')
    ds=store.apply(raw)
    pairs,mapping,coverage=g.pairing(raw,ds,read(g.CONTROL/'plan.json'))
    require(pairs==prior['paired'] and coverage==prior['coverage'],'Tile or order drift')
    for x in pairs.values():
        x['stats']['G24']=x['stats']['G01']
    cfg=dict(prior['config'],exp='G24',phase='g24_p2_detail',code={**prior['config']['code'],**codes},
             detail={'stride':4,'features':[128,24,24],'rank':64,'weights':77824,'family':'sensor',
                     'output_init':'zero','branch_seed':42,'primary_epoch':8})
    require(cfg['train_labels']=='v2' and cfg['fold']==0 and cfg['val_labels']==['official','v2']
            and cfg['tile_policy']==g.data.POLICY and cfg['targeted_crop']==False,'Wrong protocol')
    plan=dict(job=root.name,config=cfg,preflight=init,paired=pairs,ram=store.digest,roster_sha256=prior['roster_sha256'],
              source=ref['checkpoint'],seed=42,control_sha256=sha(control/'plan.json'),control_preflight=standard,
              coverage=coverage,reference=sha(control/'summary.json'))
    if resume:
        require(read(root/'plan.json')==plan and read(root/'roster.json')==read(SOURCE/'roster.json'),'Resume mismatch')
    else:
        dump(root/'roster.json',read(SOURCE/'roster.json'))
        dump(root/'plan.json',plan)
    event(root,'paired_verified',coverage=coverage,tiles=len(mapping),source=ref['checkpoint']['sha256'],
          same_initial_predictions=init['match_t00'])
    run=root/'G24'
    with patch.object(base,'make_model',upgraded),patch.object(pt_transfer,'group_name',family),patch.object(base,'train_epoch',epoch):
        if not (run/'complete.json').is_file():
            torch.cuda.reset_peak_memory_stats()
            smoke=g.smoke(raw,ds,cfg,orig,mapping,init['initial'])
            smoke['peak_gib']=round(torch.cuda.max_memory_allocated()/2**30,3)
            base.release()
            dump(root/'smoke.json',smoke)
            event(root,'smoke_passed',**smoke)
            event(root,'training',arm='G24')
            g.train(run,cfg,orig,store,ref,plan,resume,mapping)
            base.release()
    groups=read(root/'layout.json')
    extra={n for x in groups if x['family']=='sensor' for n in x['names'] if n in DETAIL}
    require(extra==DETAIL and [dict(x,names=[n for n in x['names'] if n not in DETAIL]) for x in groups]
            ==read(control/'layout.json'),'Common optimizer layout changed')
    epochs,snapshots=g.checked_epochs(run,cfg,ref,pairs,8)
    for row in epochs:
        old=read(control/'G01'/('epoch_%03d.json'%row['epoch']))
        require(all(row[k]==old[k] for k in ('epoch','step','samples','boxes','sampling','lr','lr_by_group',
                                              'backbone_frozen')),'Unequal training conditions')
    complete=read(run/'complete.json')
    require(complete['steps']==672 and complete['best_epoch']==max((x for x in epochs if 'validation' in x),
              key=lambda x:x['validation']['map'])['epoch'],'Wrong winner')
    for tag,ep in [('best',complete['best_epoch']),('last',8)]:
        a=base.restore(run,tag,cfg)
        b=base.restore(run,'epoch_%03d_ema'%ep,cfg)
        require(a['ema'].keys()==b['ema'].keys() and all(torch.equal(x,b['ema'][k]) for k,x in a['ema'].items()),'EMA mismatch')
        if tag=='last':
            require(a['step']==672 and set(a['net'])==set(b['ema']) and len(a['optimizer']['state'])>0,'Not resumable')
        del a,b
    event(root,'rechecking')
    with patch.object(base,'build',rebuilt):
        base.recheck(run,cfg,store,ref)
    replay=read(run/'recheck.json')
    check_scores(replay['validation'],ref['scores'])
    require(replay['matches_logged'] and replay['epoch']==complete['best_epoch'],'Best mAP failed replay')
    require(all(sha(HERE/n)==h for n,h in codes.items()) and base.core.code_hashes()==orig['code'],'Changed source')
    return dict(job=root.name,finished=now(),plan_sha256=sha(root/'plan.json'),code=codes,
                complete=complete,ema=snapshots,epochs=epochs,recheck=replay,
                paired_control=True,optimizer_checked=True,primary_epoch=8)
