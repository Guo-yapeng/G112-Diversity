"""Receive a fixed list of G36 files over authenticated OpenSSH and score locally."""
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
R=D/'remote'
ARCHIVE='/root/v2_g36_1219_a'
SECTIONS=('train','fusion','verify')


def layout():
    out={'initial':['check.log','preflight.json','train/plan.json','fusion/plan.json']}
    for ep in range(1,5):
        tag=f'ep{ep}'
        out[tag]=[f'train/ep_{ep:03d}.pt']
        if ep in (2,4):
            out[tag]+=[f'train/e{ep:02d}/'+p for p in ['B.json.gz','C.json.gz','summary.json']]
    for k in SECTIONS:
        out[k]=[f'{k}/'+p for p in ['status.json','events.jsonl','summary.json']]+[k+'.log']
    out['fusion']+=[f'fusion/{t}.json.gz' for t in ('control','B02','C02','B04','C04')]
    out['verify']+=[f'verify/disabled{i}.json.gz' for i in (2,4)]
    return out


def sha(data):
    return hashlib.sha256(data).hexdigest()


def serve():
    """Called on the training host. All paths come from the fixed list above."""
    root=Path(ARCHIVE)
    assert root.resolve()==root
    deadline=time.monotonic()+7200
    for tag,items in layout().items():
        while True:
            status={k:json.loads((root/k/'status.json').read_bytes())['event'] for k in SECTIONS}
            if 'failed' in status.values():
                raise RuntimeError(status)
            if all((root/k).is_file() for k in items):
                if tag not in SECTIONS or status[tag]=='complete':
                    break
            if time.monotonic()>deadline:
                raise TimeoutError(tag)
            time.sleep(5)
        for name in items:
            path=root/name
            assert path.resolve()==path
            data=path.read_bytes()
            print(json.dumps([name,len(data),sha(data)]),flush=True)
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()


def receive(host,port):
    assert __debug__
    remote='cd /root/autodl-tmp/ML_test/v2_workspace && /root/miniconda3/envs/mltest/bin/python -B -u g36_collect.py --serve'
    cmd=['ssh','-T','-o','StrictHostKeyChecking=yes','-o','ServerAliveInterval=30',
         '-o','ConnectTimeout=15','-p',str(port),host,remote]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
        try:
            for tag,items in layout().items():
                for target in items:
                    line=p.stdout.readline(4096)
                    if not line:
                        raise EOFError('No stream for '+target)
                    name,size,digest=json.loads(line)
                    assert name==target and 0<size<150*1024**2
                    content=p.stdout.read(size)
                    assert len(content)==size and sha(content)==digest
                    path=R/target
                    assert path.resolve().is_relative_to(R.resolve())
                    path.parent.mkdir(exist_ok=True,parents=True)
                    if path.exists():
                        assert sha(path.read_bytes())==digest
                    else:
                        with path.open('xb') as out:
                            out.write(content)
                print('Received and checked',tag,flush=True)
            assert p.wait(timeout=30)==0
        except BaseException:
            p.terminate()
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',action='store_true')
    parser.add_argument('--host')
    parser.add_argument('--port',type=int)
    args=parser.parse_args()
    if args.serve:
        serve()
    else:
        if not args.host or not args.port:
            parser.error('Supply SSH --host and --port')
        receive(args.host,args.port)
        for name in ('compare','verify','diagnostic','ablation','report'):
            subprocess.run([sys.executable,'-B','-u',name+'.py'],cwd=D,check=True)
