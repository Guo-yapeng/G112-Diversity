"""Print a compact read-only report for a v2 run. Does not touch CUDA or checkpoints."""
import argparse
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def report(name):
    root=Path(__file__).resolve().parent/'pretrained2'
    folder=root/name
    if folder.resolve()!=folder or folder.parent!=root:
        raise ValueError('Use a stage ID')
    cfg=read(folder/'stage.json')
    pid=read(folder/'pid.json')['pid']
    try:
        args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        live=name.encode() in args and any(p.endswith(b's2_queue.py') for p in args)
    except (FileNotFoundError, PermissionError):
        live=False
    status=read(folder/'status.json')
    print(name,'pid',pid,'active',live,'stage',status['event'],status['time'])
    if status.get('error'):
        print(status['error'])
    print('run  state             epoch    updates   best AP    last event')
    for arm in cfg['experiments']:
        plan=cfg['configs'][arm]
        d=folder/arm
        if not (d/'status.json').is_file():
            print(arm,'queued', plan['epochs'],'epochs',plan['input_hw'][1],'x',plan['input_hw'][0])
            continue
        event=read(d/'status.json')
        saved=sorted(d.glob('epoch_*.json'))
        prev=read(saved[-1]) if saved else {}
        epoch=event.get('epoch',prev.get('epoch',0))
        step=event.get('step',prev.get('step',0))
        ap=prev.get('best_map')
        best='-' if ap is None else f'{ap:.6f}'
        print(f"{arm}  {event['event']:16} {epoch:3}/{plan['epochs']:<3} {step:7}   {best:9}  {event['time']}")
        if (d/'recheck.json').is_file():
            check=read(d/'recheck.json')
            print('     reloaded FP32 mAP %.6f  best epoch %d'%(check['validation']['map'],check['epoch']))
        if event['event']=='train_step':
            print("     train loss %.4f   lr %.7f   peak GPU %.2f GiB"%
                  (event['loss'],event['lr'],event['peak_gib']))
        if event['event']=='validating':
            print('     validation images',event['images'])
    return live


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--id',default='dfinel_v2_s2_f0_1217_a')
    report(p.parse_args().id)
