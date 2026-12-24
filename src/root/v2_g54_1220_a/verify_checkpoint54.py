"""CPU-only structural and digest readback of a committed checkpoint, no GPU step/restart."""
from data54 import *
import torch,sys

def verify(tag):
    run=D/tag;cfg=r.read(run/'plan.json');receipt=r.read(run/'last.json');path=run/receipt['path'];epoch=receipt['epoch']
    check(receipt['plan']==r.identity(cfg) and digest(path)==receipt['sha256'],'wrong checkpoint')
    check(all(digest(D/n)==h for n,h in cfg['files'].items()),'code drift')
    x=torch.load(path,weights_only=True,map_location='cpu',mmap=True);rec=x['record'];check(x['plan']==receipt['plan'] and rec['epoch']==epoch and rec['step']==receipt['step']==epoch*84,'schedule')
    check(rec['sampling']==cfg['sampling'][str(epoch)] and rec['samples']==1344,'sample audit')
    torch.set_num_threads(2);r.random.seed(42);np.random.seed(42);torch.manual_seed(42)
    net=g.m.build(O/'deimv2',O/'model.safetensors',g.HW)[0];init=r.parameter_digest(net);check(init==r.read(run/'transfer.json')['initial_parameters'],'init drift')
    opt=g.optimizer(net);check([j['names'] for j in opt.param_groups]==[j['names'] for j in x['optimizer']['param_groups']],'optimizer')
    dig={}
    for part in ('net','ema'):
        net.load_state_dict(x[part],strict=True);check(all(torch.isfinite(z).all().item() for z in net.parameters()),'non-finite params');dig[part]=r.parameter_digest(net);check(dig[part]!=init,'no parameter updates')
    opts=x['optimizer']['state'];check(len(opts)>0 and max(int(t['step']) for t in opts.values())==rec['step'],'missing optimizer state')
    check(set(x['rng'])=={'cuda','cpu','numpy','python'} and x['rng']['cuda'].numel()>0,'RNG state')
    result=dict(epoch=epoch,step=rec['step'],sha256=receipt['sha256'],net=dig['net'],ema=dig['ema'],optimizer_states=len(opts),init=init,cpu_load=True,actual_restart=False)
    r.dump(run/f'verified_{epoch:03d}.json',result);print(result)

if __name__=='__main__':verify(sys.argv[1])
