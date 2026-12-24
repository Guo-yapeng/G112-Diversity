from detector_speed53 import *
if __name__=='__main__':
    lock=start();p.initialize();buf=batches();reference=json.loads((D/'detector_speed.json').read_bytes())[0];repeat=timed(buf,'baseline')
    repeat.update(exact=repeat['state']==reference['state'],max_loss_difference=float(abs(np.array(repeat['loss'])-reference['loss']).max()))
    with (D/'detector_control.json').open('x') as f:json.dump(repeat,f,indent=2)
    event('done',exact=repeat['exact'],max_loss_difference=repeat['max_loss_difference'])
