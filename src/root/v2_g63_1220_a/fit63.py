from edge63 import *
from data54 import PINS
def pinned(file):
    for u in (D/file).read_text().splitlines():
        h,k=u.split('  ');assert sha(D/k)==h,k
    return sha(D/file)
def roster(tag):
    s=b.roster(tag) if tag=='TestFull' else split(tag);tr=s['train'];va=s['val'];assert not set(tr)&set(va) and len(set(tr))==len(tr)==(2000 if tag=='TestFull' else 1333)
    if tag!='TestFull':assert sha(Path(os.environ['G51'])/(tag+'.json'))==PINS[tag]
    return tr,va
def ident(tag):
    tr,va=roster(tag);return dict(fold=tag,fit=pinned('fit.sha256'),train=hashlib.sha256(repr(tr).encode()).hexdigest(),query=hashlib.sha256(repr(va).encode()).hexdigest(),steps=STEPS,seed=SEED)
def load(tag):
    path=D/tag/'border.pt';record=read(path.with_suffix('.json'));assert sha(path)==record['sha'] and record['identity']==ident(tag)
    m=model();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True);return m.requires_grad_(False).eval(),record
def run(tag):
    assert tag in ['Distribution','Hard','Random','TestFull'];assert os.environ['CUDA_VISIBLE_DEVICES']==''
    plan=ident(tag);names,_=roster(tag);dest=D/tag;dest.mkdir(exist_ok=True);out=dest/'border.pt';rec=dest/'border.json'
    if rec.exists():load(tag);print('fit exists',tag);return
    x,z,y,h=stream(names,[None]*len(names),'fit');assert len(x)%REPS==0;print('fit',tag,len(x),h,flush=True)
    if tag!='TestFull':
        entry,=[row for row in csv.DictReader((Path(os.environ['G54'])/'split_audit.csv').open(encoding='utf-8-sig')) if row['split']==tag and row['role']=='train'];assert len(x)==int(entry['v2'])*REPS
    avg,log=fit(x,z,y);table(dest/'curve.csv',log);a=infer(avg,x[:512],z[:512]);atomic(out,lambda f:torch.save(avg.state_dict(),f));dump(rec,dict(identity=plan,raw=h,sha=sha(out),curve=sha(dest/'curve.csv'),n=len(x),parameters=sum(q.numel() for q in avg.parameters()),torch=str(torch.__version__)))
    replay,_=load(tag);np.testing.assert_array_equal(infer(replay,x[:512],z[:512]),a);print(tag,'fit verified',flush=True)
if __name__=='__main__':run(sys.argv[1])
