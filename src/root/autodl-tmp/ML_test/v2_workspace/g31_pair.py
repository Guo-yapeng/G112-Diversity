"""Repeat FP32 native control and both position tables on the current runtime."""
import fcntl,sys,os
from pathlib import Path
import g31_view as v
from v2_entry import require,sha
from v2_run import read,dump,event,now
from t12_eval import load_predictions

def guard(a,b):
    v.tv.check_scores(a,b)
    delta={}
    for lab,x,y in [('official',a,b),('v2',a['dual']['v2'],b['dual']['v2'])]:
        delta[lab]={k:100*(x[k]-y[k]) for k in ('map','ap50','ap75')}
        require(max(map(abs,delta[lab].values()))<.05,'Control drift above 0.05 pp')
    return delta

def run(out):
    v.initialize()
    require(sha(v.REFERENCE)==v.COMPARISON,'wrong historical reference')
    ref=read(v.REFERENCE)['views']['native']
    require(ref['snapshot']['sha256']==v.NATIVE and ref['batch']==8 and not ref['flip'],'wrong native')
    require(len(load_predictions(v.REFERENCE.parent,ref))==667,'incomplete reference')
    data=v.loader()
    net=v.build()
    path,h=v.checkpoint()
    prior=read(out.parent/'A/control.json')
    plan=dict(start=now(), weights=h, reference=v.COMPARISON, fold=0, seed=42, batch=8, hw=v.HW,
              raw=v.v.SOURCE_HASH, v2=v.v.INPUT_HASH, precision='FP32', tf32=False, training=False,
              submitted=False,test=False,code={q:sha(v.v.HERE/q) for q in ('g31_pair.py','g31_view.py')})
    dump(out/'plan.json',plan)
    arms={}
    for tag in ['control','A']:
        a=arms[tag]=v.evaluate(out,tag,net,data,ref)
        if tag=='control':
            plan['vs_prior']=guard(a['scores'],prior['scores'])
            plan['vs_historical']=guard(a['scores'],ref['scores'])
            plan['repeated_control_equal']=a['snapshot']==prior['snapshot']
            plan['historical_exact']=a['snapshot']['sha256']==v.NATIVE
            event(out,'paired_control',**{k:plan[k] for k in ['repeated_control_equal','historical_exact','vs_historical']})
    require(arms['A']['snapshot']['sha256']!=arms['control']['snapshot']['sha256'] and sha(path)==h,'Bad pair')
    dump(out/'summary.json',dict(arms=arms,plan=plan,finished=now()))
    event(out,'complete',sha256=sha(out/'summary.json'))

if __name__=='__main__':
    os.umask(0o077)
    out=Path(sys.argv[1]).resolve()
    with (v.v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir(mode=0o700)
        try:
            event(out,'setup',pid=os.getpid())
            run(out)
        except BaseException as exc:
            event(out,'failed',error=repr(exc))
            raise
