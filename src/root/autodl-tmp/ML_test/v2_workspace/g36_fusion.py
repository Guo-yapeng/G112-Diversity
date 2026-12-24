"""G36. CPU replay of G31 each time a complete validation snapshot is ready."""
from pathlib import Path
import time, os, gc
import g31_fusion as f
from v2_run import dump,read,event,now
from v2_entry import sha,require,HERE

ROOT=Path(os.environ['G36'])
PRIOR=Path(os.environ['G31'])/'fusedBC02'
OUT=ROOT/'fusion'
REF='31ef8b7f4d459e9a7009c90deef3fde7e90f749067bfd968154ae2aefd31c5f9'


def wait_for(path):
    deadline=time.monotonic()+5400
    while not path.is_file():
        for sub in ('train',):
            status=ROOT/sub/'status.json'
            if status.exists() and read(status)['event']=='failed':
                raise RuntimeError('Failed arm '+sub)
        require(time.monotonic()<deadline,'Waiting for '+str(path))
        time.sleep(4)


def run():
    assert __debug__ and not f.torch.cuda.is_available()
    f.torch.set_num_threads(1)
    f.cv2.setNumThreads(1)
    f.cv2.ocl.setUseOpenCL(False)
    assert sha(PRIOR/'summary.json')==REF
    prev=read(PRIOR/'summary.json')
    cfg=prev['plan']
    require(all(sha(HERE/k)==z for k,z in cfg['code'].items()),'Fusion code drift')
    fixed,views,peer,_,ref,plan=f.prepare()
    ds=fixed['ds']
    require(peer is not None and all(plan[k]==cfg[k] for k in ('views','heads','labels','fixed','deim')),'Changed G31 inputs')
    plan.update(start=now(),fold=0,images=667,scenes=291,source=REF,v2=cfg['v2'],raw=cfg['raw'],
                train=False,test=False,code=sha(HERE/'g36_fusion.py'),native_only=True)
    dump(OUT/'plan.json',plan)
    arms={}
    for tag in ('control','B02','C02','B04','C04'):
        event(OUT,'waiting',arm=tag)
        if tag=='control':
            folder=Path(os.environ['G34'])/'A/G01'
            info=read(folder/'summary.json')['arms']
            src=folder/(tag+'.json.gz')
            assert sha(src)==info[tag]['snapshot']['sha256']
            assert info['control']['snapshot']['sha256']==cfg['native']['control']
        else:
            name,ep=tag[:-2],tag[-2:]
            folder=ROOT/'train'/('e'+ep)
            wait_for(folder/'summary.json')
            info=read(folder/'summary.json')
            assert info['epoch']==int(ep)
            assert info['arms']['control']['snapshot']['sha256']==cfg['native']['control']
            src=folder/(name+'.json.gz')
            assert sha(src)==info['arms'][name]['snapshot']['sha256']
        event(OUT,'computing',arm=tag)
        native=f.stage.incoming(src,ds.names)
        joint=dict(views,native=native)
        sub=OUT/tag
        sub.mkdir(mode=0o700)
        four,raw=f.f.anchor(joint,fixed['tiles'])
        arr=f.f.extract(sub,ds,[raw,*fixed['peers']],list(joint.values())+fixed['old_views'])
        rows,direct=f.old.scored(arr,ds,fixed['model'],plan['heads'])
        stages={k:f.dv.digest(y) for k,y in [('native',native),('four',four),('tiles',raw),
                                             ('direct',direct),('curve125',rows)]}
        mixed=f.extra.blend(rows,peer,ds.names)[0]['Protect']
        if tag=='control':
            prior=prev['arms']['control']
            require(stages==prior['stages'] and f.dv.digest(mixed)==prior['protect']['scores']['dual']['predictions_sha256'],
                    'Control drift')
        arm=f.old.ref.save_arm(OUT,tag,rows,0)
        f.check(arm['scores'],ref,plan['labels'])
        protect=f.dv.score_predictions(mixed,0)
        f.check(protect,ref,plan['labels'])
        arm.update(stages=stages,protect=protect,native=sha(src))
        arms[tag]=arm
        dump(sub/'summary.json',arm)
        event(OUT,'scored',arm=tag,raw=protect['map'],v2=protect['dual']['v2']['map'])
        del native,raw,mixed,rows,arr,joint,direct,four
        gc.collect()
    for sub in ('train',):
        wait_for(ROOT/sub/'summary.json')
        require(read(ROOT/sub/'summary.json')['control']==cfg['native']['control'],'Wrong original')
    dump(OUT/'summary.json',dict(plan=plan,arms=arms,finished=now()))
    event(OUT,'complete',sha256=sha(OUT/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(mode=0o700)
    try:
        event(OUT,'setup',pid=os.getpid())
        run()
    except BaseException as error:
        event(OUT,'failed',error=repr(error))
        raise
