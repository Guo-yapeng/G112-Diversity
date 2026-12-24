"""G24 test-only inference on v2-corrected inputs. No training or submission."""
import argparse
import fcntl
import gc
import os
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np
import g21_ir
import g24_train as train
import g24_combine as mix
import g24_queue as queue
import g19b_curve_c as curve
import g09_infer as o
import earlier_v2_exports as old
import t34_train as base
import t12_views as tv
from v2_entry import HERE, INPUT_HASH, make_dfine, require, sha
from v2_run import read, dump, event, now, identity, environment

X=Path('/root/v2_g20_1218_a/run_b')
X36='b55388f9fd4ee75a0e6d7e5bbc76345d5f30450aaa7570cb5e7032391f441908'
ARCHIVE='800dbee6b1e81649ed89e68a85c899c8b24184195aee7bcbb1fd9631b8da7ad7'
IR=Path(os.environ['IR'])
BASE=curve.ROOT/'export'
FILES=('g24_export.py','g24_combine.py','g21_ir.py','g09_infer.py','final_views70.py',
       'g19b_curve_c.py','g19_quality.py','earlier_v2_exports.py','final_export70.py','t12_views.py')


def verify():
    require(__debug__ and len(old.NAMES)==1000 and all(
            sorted(x.name for x in (o.frames.TEST/k).iterdir())==old.NAMES for k in ('visible','depth','infrared')),
            'Unexpected test roster')
    curve.check_source()
    require(sha(BASE/'summary.json')==ARCHIVE and sha(IR/'summary.json')==curve.G21==read(IR/'status.json')['sha256'],
            'Different G19B or G21 reference')
    reference=read(BASE/'summary.json')
    receipt=read(IR/'summary.json')
    require(sha(IR/'features.json')==receipt['features'] and sha(IR/'views.json')==receipt['views']
            and sha(IR/'plan.json')==receipt['plan'] and read(IR/'plan.json')['G06']==identity(old.HEAD)
            and sha(HERE/'g19b_curve_c.py')==reference['code'],'Revised IR archive or quality model changed')
    require(all(sha(curve.MODEL_DIR/k)==v for k,v in reference['heads'].items()),'Wrong Curve heads')
    require(sha(X/read(X/'best.json')['file'])==X36 and sha(tv.SOURCE/'best.pt')==tv.WEIGHT
            and sha(queue.CONTROL/'summary.json')==queue.SUMMARY,'Invalid control')
    xcfg=read(X/'config.json')
    roster=read(tv.SOURCE/'roster.json')
    xroster=read(X/'roster.json')
    require(xcfg['fold']==0 and xcfg['v2']==INPUT_HASH and xcfg['train_labels']=='v2' and
            xcfg['model']=='D-FINE-X' and all(xroster[k]==v for k,v in roster.items()) and
            read(queue.CONTROL/'roster.json')==roster,'Fold or label drift')
    return reference,read(IR/'features.json')


def deploy(folder,tag,rows,packages):
    formatted,adjusted=o.formatted(rows,old.NAMES)
    old.pack(folder,tag,formatted)
    target=folder/'exports'/tag/'results.zip'
    packages[tag]=dict(sha256=sha(target),size=target.stat().st_size,images=len(rows),
                       border_rounding=adjusted,file=str(target.relative_to(folder)))
    dump(folder/'receipts.json',packages)


def one_model(state,width):
    if state['name']=='X36':
        require(width==1536,'Wrong X size')
        model=make_dfine('x',(864,1536))
        model.load_state_dict(state['ema'],strict=True)
        return model.cuda().eval(),{}
    if state['name']=='G24':
        return train.rebuilt(state['ema'],width)
    return tv.build(state['ema'],width)


def get_weights(root,label):
    if label=='X36':
        meta=read(X/'best.json')
        ck=torch.load(X/meta['file'],weights_only=True,map_location='cpu')
        require(ck['signature']==meta['signature'] and ck['epoch']==meta['epoch']==36,'Wrong X36')
    elif label=='L70':
        ck=train.base.core.read_checkpoint(tv.SOURCE,'best',read(tv.SOURCE/'config.json'))
        require(ck['epoch']==70 and ck['tag']=='best','Wrong L70')
    else:
        parent=queue.CONTROL if label=='G01' else root
        run=parent/label
        ck=base.restore(run,'epoch_008_ema',read(run/'config.json'))
        header=read(run/'epoch_008_ema.json')
        require(ck['epoch']==8 and ck['step']==672 and header==read(parent/'summary.json')['ema'][-1],
                'Wrong G01/G24')
    return dict(name=label,ema=ck['ema'])


def predict(root,folder,memory,packages):
    index={}
    with (HERE/'stage1/single_gpu.lock').open('rb') as lock,patch.object(o.frames,'DEST',folder), \
            patch.object(o.frames.tv,'build',one_model):
        fcntl.flock(lock,fcntl.LOCK_EX)
        for label in ('G24','L70','X36','G01'):
            event(folder,'single_start',model=label)
            weights={label:get_weights(root,label)}
            tasks=[(1536,['native','flip']),(1024,['small']),(2048,['large'])] if label=='G24' else [(1536,['native'])]
            for width,keys in tasks:
                index.update(o.frames.execute(memory,old.NAMES,weights,width,keys))
                dump(folder/'views.json',dict(views=index))
                if width==1536:
                    with patch.object(o.export,'DEST',folder):
                        native=o.export.load(label+'_native',dict(views=index))
                    deploy(folder,'F0-'+label+'-Single',native,packages)
            del weights
            gc.collect()
            torch.cuda.empty_cache()
    return index


def combine(folder,memory,index,source,packages):
    with patch.object(o.export,'DEST',IR):
        heads,views=o.assemble(read(IR/'views.json'))
    prior=dict(zip(mix.VIEWS,views[:4],strict=True))
    tiles={x['name']:o.tile.project(x['tiles']) for x in old.load(IR,'F02_tiles')}
    require(len(tiles)==845 and old.anchor(prior,tiles)==heads[0],'Full anchor replay failed')
    with patch.object(o.export,'DEST',folder):
        fresh={k:o.export.load('G24_'+k,dict(views=index)) for k in mix.VIEWS}
    for name in ('Blend','Large','Replace'):
        event(folder,'combining',arm=name)
        selected=mix.combine(name,prior,fresh)
        raw=old.anchor(selected,tiles)
        arr=o.tables(folder,memory,[raw,*heads[1:]],[*selected.values(),*views[4:]])
        direct,h12=curve.q.pro.predict(arr,old.DS,np.zeros(1000,int),12,[old.HEAD])
        features=curve.q.make_features(dict(arr=arr,outer_model=old.HEAD),direct,h12,False)
        scores,digests=curve.variants(curve.MODEL_DIR,features,direct)
        require(digests==source['heads'],'Different heads')
        rows=curve.q.rerank(direct,scores['Curve125'])
        curve.equal_boxes(direct,rows)
        deploy(folder,'G24-F0-'+name+'-Curve125',rows,packages)
        del arr,raw,selected,features,direct,h12,scores,rows
        gc.collect()


def main(root,folder,reuse):
    os.umask(0o077)
    environment(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    base_meta,inputs=verify()
    summary=read(root/'summary.json')
    require(sha(root/'summary.json')==read(root/'status.json')['sha256'] and summary['primary_epoch']==8
            and summary['paired_control'] and all(sha(HERE/k)==h for k,h in summary['code'].items())
            and read(root/'roster.json')==read(tv.SOURCE/'roster.json'),'Unverified G24')
    views=read(root/'views/summary.json')
    require(sha(root/'views/summary.json')==read(root/'views/status.json')['sha256'] and
            views['plan']['protocol']==mix.POLICY and views['plan']['epoch8']==summary['ema'][-1]['sha256']
            and views['plan']['code']['g24_combine.py']==sha(HERE/'g24_combine.py'),'Views mismatch')
    codes={f:sha(HERE/f) for f in FILES}
    weights=dict(G24=summary['ema'][-1]['sha256'],G01=read(queue.CONTROL/'summary.json')['ema'][-1]['sha256'],
                 X36=X36,L70=tv.WEIGHT)
    if not reuse:
        folder.mkdir(mode=0o700)
        plan=dict(start=now(),code=codes,base=ARCHIVE,ir=curve.G21,weights=weights,policy=mix.POLICY,
                  trained=False,submitted=False,fold=0,train_images=1333,inputs=inputs['input_digest'],
                  training=sha(root/'summary.json'),control=sha(root/'control/summary.json'),
                  single=dict(input_hw=[864,1536],batch=8,tf32=False,precision='fp32',tta=False,queries_kept=100),
                  auxiliary='frozen full-v2 G07, F02, G08, G06 and G19; corrected v2 IR')
        dump(folder/'plan.json',plan)
    else:
        plan=read(folder/'plan.json')
        require(plan['weights']==weights and not (folder/'summary.json').exists(),'Cannot reuse')
    with patch.object(o.frames,'unpack',g21_ir.unpack),patch.object(o.frames,'DEST',folder):
        memory,digest=o.frames.preload(old.NAMES)
    require(digest==inputs['input_digest']==identity(read(IR/'inputs.json')),'Raw test archive drift')
    if not reuse:
        packages={}
        index=predict(root,folder,memory,packages)
    else:
        packages=read(folder/'receipts.json')
        index=read(folder/'views.json')['views']
        require(len(index)==7 and len(packages)==4,'Expected only the four singles')
    combine(folder,memory,index,base_meta,packages)
    require(len(packages)==len({r['sha256'] for r in packages.values()})==7 and
            all(sha(folder/t['file'])==t['sha256'] for t in packages.values()),'Export integrity')
    dump(folder/'summary.json',dict(start=plan['start'],finished=now(),plan=sha(folder/'plan.json'),weights=weights,
        v2=INPUT_HASH,code=codes,packages=packages,views=sha(folder/'views.json'),submitted=False,training=False))
    event(folder,'complete',sha256=sha(folder/'summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--reuse',action='store_true')
    args=p.parse_args()
    try:
        main(args.root,args.folder,args.reuse)
    except BaseException as e:
        if args.folder.is_dir() and not (args.folder/'summary.json').exists():
            event(args.folder,'failed',error=repr(e))
        raise
