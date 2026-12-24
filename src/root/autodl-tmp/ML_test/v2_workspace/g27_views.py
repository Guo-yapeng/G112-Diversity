"""G27-B fold-0 specialist. Strict FP32 held-out and offline inference."""
import os,sys,gc,fcntl,gzip,json,time
from pathlib import Path
from unittest.mock import patch
import torch
import v2_entry as v
from v2_entry import HERE,sha
from v2_run import read,dump,event,environment,now,identity
import t12_views as tv
import t09
import t09_tiles as tile
import t34_train as ft
import dual_validate as dv
from t12_eval import load_predictions
O=Path(os.environ['G27'])
B=O/os.environ.get('B27','B')
G01=tv.ROOT/'g01_v2_f0_1218_a/comparison'
RULE=dict(epoch=8,width=1536,height=864,tf32=False,precision='FP32',batch=8,seed=42,views=['native','flip','tiles'],
        windows=tile.OFFSETS,frame=tile.FRAME,crop=tile.CROP,focus=[4,8,9],v2=v.INPUT_HASH)
def checked(path):
    a=sha(path/'summary.json')
    assert read(path/'status.json')['sha256']==a
    return read(path/'summary.json')
def load_rows(path,record):
    assert sha(path/record['file'])==record['sha256']
    with gzip.open(path/record['file'],'rt') as f:return json.load(f)
def val_views(path,names):
    if path==G01:
        assert sha(path/'summary.json')=='064a086633f5b9d5c830893380cf87ab691cfb97b0dddd58bd043653f551529e'
        d=read(path/'summary.json')
    else:
        d=checked(path)
        assert d['plan']['training']==sha(B/'summary.json')
    seq=[load_predictions(path,d['views'][k]) for k in ('native','flip')]
    assert all([r['name'] for r in z]==names for z in seq)
    boxes=t09.replay_tiles(path,d['tiles'])
    return [([seq[0][i]['pred'],seq[1][i]['pred']],boxes.get(n,[])) for i,n in enumerate(names)]
def test_views(path,names):
    d=checked(path)
    assert d['plan']['training']==sha(B/'summary.json')
    seq=[load_rows(path,d['views'][k]['snapshot']) for k in ('native','flip')]
    assert all([r['name'] for r in z]==names for z in seq)
    boxes=t09.projected(load_rows(path,d['views']['tiles']['snapshot']))
    assert len(boxes)==845 and dv.digest(list(boxes.items()))==d['projected']
    return [([seq[0][i]['pred'],seq[1][i]['pred']],boxes.get(n,[])) for i,n in enumerate(names)]
def get():
    t=checked(B)
    assert t['plan']==sha(B/'plan.json')
    assert all(sha(HERE/k)==val for k,val in t['code'].items())
    path=B/'G27B'
    cfg=read(path/'config.json')
    assert cfg==read(B/'plan.json')['config'] and cfg['fold']==0 and cfg['train_labels']=='v2' and cfg['v2']==v.INPUT_HASH
    ck=ft.restore(path,'epoch_008_ema',cfg)
    assert ck['epoch']==RULE['epoch'] and ck['step']==672 and read(path/'epoch_008_ema.json')==t['primary']
    return ck['ema'],dict(start=now(),rule=RULE,training=sha(B/'summary.json'),checkpoint=t['primary'],code=sha(Path(__file__)),
        geometry=sha(HERE/'t09_tiles.py'),training_input=read(B/'plan.json')['ram'])
def validate(dest):
    ema,plan=get()
    ds=v.V2Dataset(0,'val',width=1536)
    names=ds.data.names
    assert len(names)==667 and names==read(B/'roster.json')['val']
    orig=read(B/'G27B/epoch_008.json')['validation']
    plan.update(names=identity(names),test=False,reference=sha(G01/'summary.json'),fold=0)
    dump(dest/'plan.json',plan)
    model,geometry=tv.build(ema,1536)
    views={}
    loader=tv.make_loader(ds,8,8,42)
    with torch.inference_mode():
        for k in ('native','flip'):
            views[k]=tv.infer(dest,'whole' if k=='native' else k,model,loader,k=='flip',orig,geometry)
            if k=='native':
                actual=views[k]['scores']
                assert abs(actual['map']-orig['map'])<.0002 and abs(actual['dual']['v2']['map']-orig['dual']['v2']['map'])<.0002
                event(dest,'native_check',matches_logged=actual==orig,diff_pp=100*(actual['map']-orig['map']))
            assert views[k]['scores']['dual']['fold']==0
    del loader
    info,boxes=t09.archive_tiles(dest,model,t09.TileFrames(ds.data))
    assert info['images']==618 and info['tiles']==2472 and boxes==t09.replay_tiles(dest,info)
    dump(dest/'summary.json',dict(plan=plan,views=views,tiles=info,finished=now()))

def test(dest):
    import g26 as g
    import g21_ir as ir
    import final_views70 as frames
    e=g.prev.e
    ema,plan=get()
    assert checked(O/os.environ.get('V27','val'))['plan']['checkpoint']==plan['checkpoint']
    g.preflight()
    _,inputs=e.verify()
    names=e.old.NAMES
    assert len(names)==1000 and inputs['input_digest']==read(g.PREV/'export/plan.json')['inputs']
    plan.update(names=identity(names),test=True,reader=sha(HERE/'g21_ir.py'),inputs=inputs['input_digest'])
    dump(dest/'plan.json',plan)
    with patch.object(frames,'unpack',ir.unpack),patch.object(frames,'DEST',dest):
        memory,digest=frames.preload(names)
        assert digest==plan['inputs']
        records=frames.execute(memory,names,{'G27B':ema},1536,['native','flip'])
        views={k:records['G27B_'+k] for k in ('native','flip')}
        high=[n for n in names if n.lower().endswith('.png')]
        assert len(high)==845
        model,_=tv.build(ema,1536)
        rows=[]
        t=time.monotonic()
        for batch,pixels in frames.batches(memory,high,1536,True):
            x=pixels.reshape(-1,7,864,1536).contiguous().cuda()
            pred=frames.forward(model,x,False)
            assert len(pred)==len(batch)*4
            rows.extend(dict(name=n,tiles=pred[4*i:4*i+4]) for i,n in enumerate(batch))
            if len(rows)%150==0:event(dest,'tiles',images=len(rows),seconds=round(time.monotonic()-t,2))
        assert [r['name'] for r in rows]==high
        out=tv.save_records(dest,'tiles',rows)
        assert load_rows(dest,out)==rows
        proj=dv.digest(list(t09.projected(rows).items()))
        views['tiles']=dict(images=len(rows),tiles=len(rows)*4,snapshot=out,wall_s=time.monotonic()-t)
        assert all(sha(dest/v['snapshot']['file'])==v['snapshot']['sha256'] for v in views.values())
    dump(dest/'summary.json',dict(plan=plan,views=views,projected=proj,finished=now(),training=False,submitted=False))

def start(key,job):
    dest=O/key
    dest.mkdir(mode=0o700)
    event(dest,'checking',gpu=torch.cuda.get_device_name(0))
    try:
        environment(42)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        tile.self_test()
        job(dest)
        event(dest,'complete',sha256=sha(dest/'summary.json'))
    except BaseException as e:
        event(dest,'failed',error=repr(e))
        raise
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    os.umask(0o077)
    with (HERE/'stage1/single_gpu.lock').open('rb') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        checked(B)
        if sys.argv[1]!='-':start(sys.argv[1],validate)
        if sys.argv[2]!='-':start(sys.argv[2],test)
