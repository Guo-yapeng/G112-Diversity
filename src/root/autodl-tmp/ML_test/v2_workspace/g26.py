"""G26: prespecified 2x2 native/flip factor experiment. Test-only F01 views."""
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import torch
import g25_views as prev
from v2_entry import HERE,require,sha,INPUT_HASH
from v2_run import environment,event,read,dump,identity,now

ROOT=Path(os.environ['G26'])
PREV=prev.ROOT
BASE='G25-A-L70-Large'
WINNER='6bc43cc78242aeca543fe28b0758511982138ee293046aae1804cd83882bb619'
PAIR='6e3e3e2078f2e5b01701ae61b71492cc39563d7f6b3b87cef7e8a7ed8da1c03f'
EXPORT='9eea359fdc2fc24c91360ad2216ffcbc0bb93e8cccc2f5d7865c0ebe72ca4dd8'
F01='ad3fe10494bc66c1741edc6a726de8f6f694b533336e3d1c769596c0bfb1d308'
ARMS={'control':[], 'A':['native'], 'B':['flip'], 'C':['native','flip']}
TAGS={'A':'G26-A-F01-Native','B':'G26-B-F01-Flip','C':'G26-C-F01-Both'}
RULE=dict(arms=ARMS,base=BASE,v2=INPUT_HASH,training=False,precision='FP32',tf32=False,
          seed=42,width=1536,height=864,batch=8,heldout='G01 to S03-70',test='G07 to F01-70',
          large='S03-70',small='unchanged',ranking='Curve125',fold=0,labels=['official','v2'])


def joint(tag,base,new):
    require(list(base)==['native','flip','small','large'] and set(new)=={'native','flip'},'View order')
    out={k:new[k] if k in ARMS[tag] else rows for k,rows in base.items()}
    require([k for k in base if base[k] is not out[k]]==ARMS[tag],'Unexpected view change')
    return out


def checked(folder,sig):
    require(sha(folder/'summary.json')==sig==read(folder/'status.json')['sha256'],'Drift: '+folder.name)
    return read(folder/'summary.json')


def preflight():
    require(__debug__ and ROOT.parent==Path('/root') and ROOT.name.startswith('v2_g26_'),'Bad run root')
    valid=checked(PREV/'paired',PAIR)
    test=checked(PREV/'export',EXPORT)
    checked(PREV/'test',test['test'])
    require(sha(PREV/'export/exports'/BASE/'results.zip')==WINNER==test['packages'][BASE]['sha256'],
            'Wrong reference package')
    info=prev.preflight()
    require(valid['plan']['sources']['weights']==test['plan']['sources']['weights']==info['weights']
            and valid['plan']['sources']['code']==sha(HERE/'g25_views.py')
            and valid['plan']['code']==sha(HERE/'g25_eval.py')
            and test['plan']['code']==sha(HERE/'g25_export.py'),'G25 code drift')
    return dict(start=now(),rule=RULE,code=sha(Path(__file__)),paired=PAIR,export=EXPORT,reference=WINNER,
                previous_weights=info['weights'],f01=F01)


def main(folder):
    os.umask(0o077)
    ROOT.mkdir(mode=0o700,exist_ok=True)
    folder.mkdir(mode=0o700)
    with (HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        environment(42)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        event(folder,'checking',gpu=torch.cuda.get_device_name(0))
        sources=preflight()
        e=prev.e
        o=e.o
        _,inputs=e.verify()
        path,tag,sig=o.frames.MODELS['F01']
        meta=read(path/(tag+'.json'))
        cfg=read(path/'config.json')
        require(sig==meta['sha256']==F01==sha(path/(tag+'.pt')) and cfg['split']=='full' and
                cfg['v2']==INPUT_HASH and cfg['train_labels']=='v2' and cfg['samples_per_epoch']==2000 and
                cfg['exp']=='F01' and cfg['input_hw']==[864,1536] and meta['kind']=='ema','Wrong F01 source')
        ck=o.frames.ft.checkpoint(path,tag,cfg)
        require(ck['epoch']==70 and ck['step']==8750 and ck['kind']=='ema','Wrong full checkpoint')
        plan=dict(**sources,checkpoint=meta,inputs=inputs['input_digest'],reader=sha(HERE/'g21_ir.py'),
                  view_code=sha(HERE/'final_views70.py'),names=identity(e.old.NAMES))
        dump(folder/'plan.json',plan)
        with patch.object(o.frames,'DEST',folder),patch.object(o.frames,'unpack',e.g21_ir.unpack):
            memory,digest=o.frames.preload(e.old.NAMES)
            require(digest==inputs['input_digest']==identity(read(prev.IR/'inputs.json'))==
                    read(PREV/'export/plan.json')['inputs'],'G25 test roster or contents changed')
            views=o.frames.execute(memory,e.old.NAMES,{'F01':ck['ema']},1536,['native','flip'])
        require(set(views)=={'F01_native','F01_flip'} and all(r['images']==1000 and r['width']==1536
                and r['flip']==k.endswith('_flip') for k,r in views.items()),'Incomplete F01 views')
        dump(folder/'summary.json',dict(plan=plan,views=views,finished=now(),training=False,submitted=False))
        event(folder,'complete',sha256=sha(folder/'summary.json'))


if __name__=='__main__':
    folder=ROOT/'test'
    try:
        main(folder)
    except BaseException as exc:
        if folder.is_dir() and not (folder/'summary.json').exists():
            event(folder,'failed',error=repr(exc))
        raise
