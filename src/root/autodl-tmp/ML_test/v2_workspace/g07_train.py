"""Full-data counterpart of G01. Same eight epochs and sampler as full F02."""
import time
import torch
import full70_f02 as fork
import full_train as ft
from full_sampler import FullOrder
from full_io import load,FullViews
from v2_entry import require,sha,collate
from v2_run import read,dump,identity,now,event,rate,parameter_digest,space
import g07_data as data


def train(run,ds,mem,series,meta,hashes):
    ref=fork.CHILD
    base=read(fork.SOURCE/'config.json')
    cf=fork.make_config(base,meta)
    require(cf==read(ref/'config.json') and cf['ram_sha256']==mem.digest,'F02 basis')
    cf.update(exp='G07',phase='G01_full_from_f01e70',tile_policy=data.POLICY,code={**cf['code'],**hashes})
    ft.fixed(run/'config.json',cf)
    ram=mem.apply(ds)
    tile_map={}
    audit={}
    for ep in range(1,9):
        keys,order=series[ep]
        tiles,stats=data.plan_epoch(ram,keys)
        require(len(tiles)==1000 and stats['original']==1000 and stats['background_tiles']==48
                and stats['target_views']==107 and stats['boxes']>0
                and len({k[0] for k in tiles})==1000,'Full tile policy')
        tile_map.update(tiles)
        audit[str(ep)]=dict(sampling=order,stats=stats,corners=[int(tiles.get(k,-1)) for k in keys])
    require(len(tile_map)==8000,'Duplicate tile key')
    ft.fixed(run/'tiles.json',audit)
    order=FullOrder(ds,series)
    views=data.TrainingViews(ram,42,(864,1536),False,mapping=tile_map)
    keys=series[1][0]
    i=next(j for j,k in enumerate(keys) if k not in tile_map)
    x,a=views[keys[i]]
    y,b=FullViews(ds,mem)[keys[i]]
    require(torch.equal(x,y) and all(torch.equal(a[k],b[k]) for k in ('boxes','labels')),'F02 view drift')
    idx=next(j for j,k in enumerate(keys) if k in tile_map
             and len(data._clip(ram.items[k[0]]['labels'],tile_map[k]))==0)
    probe=keys[idx//8*8:idx//8*8+8]
    batch,targets,info=collate([views[k] for k in probe])
    counts=[len(t['labels']) for t in targets]
    require(batch.shape==(8,7,864,1536) and bool(torch.isfinite(batch).all()) and counts.count(0)==1
            and counts[idx%8]==0 and [m['name'] for m in info]==[ds.names[k[0]] for k in probe],'Mixed batch')
    del x,y,batch
    event(run,'paired_verified',tiles=len(tile_map),untiled_equal=True,examples=counts,images=len(ds))
    parent=ft.checkpoint(fork.SOURCE,'epoch_070_ema',base)
    model=fork.build(run,cf,parent)
    del parent
    require(read(run/'transfer.json')==read(ref/'transfer.json') and
            ft.same(model[0].state_dict(),model[1].state_dict()) and not model[-1].state,'Fresh G07')
    loader=load(views,8,8,42,order,prefetch=2)
    start=step=0
    if (run/'last.json').exists():
        state=ft.checkpoint(run,'last',cf)
        start,step=ft.restore(state,run,cf,model,loader)
        ft.fixed(run/f'metrics_{start:03d}.json',state['record'])
        del state
    event(run,'ready',epoch=start+1,step=step,source=meta['sha256'],initial=parameter_digest(model[0]),
          optimizer_states=len(model[-1].state),signature=identity(cf),free_gib=space())
    for ep in range(start+1,9):
        t=time.monotonic()
        rec=ft.train_epoch(run,cf,ep,*model,order,loader,step)
        step=rec['step']
        control=read(ref/f'metrics_{ep:03d}.json')
        require(step==ep*125 and rec['sampling']==series[ep][1] and
                rec['boxes']==audit[str(ep)]['stats']['boxes'] and rec['lr']==rate(cf,step)
                and all(rec[k]==control[k] for k in ('sampling','step','samples','lr','lr_by_group','backbone_frozen')),
                'G07 execution drift')
        rec.update(finished=now(),wall_to_save=round(time.monotonic()-t,3))
        state=ft.payload(run,cf,ep,model,loader,rec)
        ft.write_last(run,state)
        ft.fixed(run/f'metrics_{ep:03d}.json',rec)
        del state
        event(run,'saved',epoch=ep,step=step,loss=rec['loss'],free_gib=space())
    state=ft.checkpoint(run,'last',cf)
    require(state['step']==1000 and state['epoch']==8 and ft.same(state['ema'],model[1].state_dict())
            and state['schedule']==ft.schedule(cf,1000),'Incomplete G07')
    ck={k:state[k] for k in ('run','signature','arm','epoch','step','ema')}
    head=ft.lock_epoch(run,cf,'epoch_008_ema',dict(**ck,kind='ema'))
    dump(run/'complete.json',dict(finished=now(),epochs=8,step=1000,source=meta['sha256'],
         ema=head,tiles=sha(run/'tiles.json'),config=sha(run/'config.json'),signature=identity(cf)))
    event(run,'complete',sha256=sha(run/'complete.json'))
