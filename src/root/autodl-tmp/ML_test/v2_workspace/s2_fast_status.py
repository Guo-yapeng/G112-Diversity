"""Read the linked S01 and accelerated S02/S03 without importing torch."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def info(path):
    marker=read(path/'pid.json')
    try:
        argv=Path('/proc/'+str(marker['pid'])+'/cmdline').read_bytes().split(b'\x00')
    except (FileNotFoundError,PermissionError):
        argv=[]
    status=read(path/'status.json')
    live=path.name.encode() in argv and any(x.endswith((b's2_queue.py',b's2_fast_queue.py')) for x in argv)
    return dict(id=path.name,pid=marker['pid'],active=live,status=status)


def collect(name):
    root=Path(__file__).resolve().parent/'pretrained2'
    job=root/name
    if job.resolve()!=job or job.parent!=root:
        raise ValueError('Use the accelerated stage ID')
    plan=read(job/'stage.json')
    original=root/plan['source']
    first=info(original)
    fast=info(job)
    source=read(original/'stage.json')
    results={}
    for key in ['S01','S02','S03']:
        cfg=(source if key=='S01' else plan)['configs'][key]
        arm=(original if key=='S01' else job)/key
        row=dict(epochs=cfg['epochs'],state='queued',epoch=0,step=0,input_hw=cfg['input_hw'])
        results[key]=row
        if not (arm/'status.json').is_file():
            continue
        latest=read(arm/'status.json')
        saved=sorted(arm.glob('epoch_*.json'))
        prev=read(saved[-1]) if saved else {}
        row.update(state=latest['event'],epoch=latest.get('epoch',prev.get('epoch',0)),
                   step=latest.get('step',prev.get('step',0)),time=latest['time'],
                   best_map=prev.get('best_map'),saved_epochs=len(saved))
        if latest['event']=='validating':
            row['images']=latest['images']
        if (arm/'recheck.json').exists():
            result=read(arm/'recheck.json')
            row.update(best_epoch=result['epoch'],recheck_map=result['validation']['map'])
        if (arm/'complete.json').exists():
            row['best_epoch']=read(arm/'complete.json')['best_epoch']
    return dict(original=first,accelerated=fast,arms=results)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--id',default='dfinel_v2_s2_fast_f0_1217_a')
    ap.add_argument('--json',action='store_true')
    data=collect((args:=ap.parse_args()).id)
    if args.json:
        print(json.dumps(data,indent=2))
        return
    for t in ('original','accelerated'):
        job=data[t]
        status=job['status']
        print(job['id'],'pid',job['pid'],'active',job['active'],status['event'])
        if status.get('error'):
            print(status['error'])
    print('arm     state          epoch  updates   peak mAP   reloaded mAP')
    for k,x in data['arms'].items():
        f=lambda name:'-' if x.get(name) is None else f"{x[name]*100:.3f}%"
        print(f"{k}  {x['state']:16} {x['epoch']:2}/{x['epochs']}  {x['step']:5}     {f('best_map'):9}  {f('recheck_map')}")
        if 'images' in x:
            print('     validating',x['images'],'/667')


if __name__=='__main__':
    main()
