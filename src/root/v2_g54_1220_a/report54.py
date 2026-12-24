"""P0: comparable, disjoint-image learning curves and endpoint differences, in percentage points."""
import sys,csv,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from data54 import *
from measure54 import read_pair,gt,assess,met
from checks54 import table
import audit51 as b
from core49 import assign

def domains(tag,ns):
    s=split(tag);check(s['val']==ns,'wrong domain');known=set(b.scenes(s['train']));shared=np.asarray([k in known for k in b.scenes(ns)])
    active=b.active(tag,ns);check(int(active.sum())==s['summary']['supported'] and int(shared.sum())==s['summary']['shared_images'],'coverage')
    return dict(matched=active,unmatched=~active,shared_scene=shared,new_scene=~shared)

def grouped(tag,ns,p):
    out=[]
    for key,mask in domains(tag,ns).items():
        if not np.any(mask):continue
        v2=b.calc(ns,p,mask=mask);raw=b.calc(ns,p,'official',mask=mask)
        out.append(dict(group=key,**b.summary(v2),raw_map=100*raw['map'],raw75=100*raw['ap75']))
    return out

def hit_table(tag,ns,ref,cur):
    # Stratified GT recall at a fixed 100 predictions/image. Not area AP.
    vals=[gt(n,'v2') for n in ns];z=np.vstack(vals);nobj=[len(x) for x in vals]
    def hits(p):return np.vstack([assign(a,y,True)[1] for a,y in zip(p,vals,strict=True)])
    a,c=hits(ref),hits(cur);sz=(z[:,3]*1536*z[:,4]*864)**.5
    domains0=domains(tag,ns);conds={'all':np.ones(len(z),bool),'small':sz<32,'medium':(sz>=32)&(sz<96),'large':sz>=96,'ball_tricycle':np.isin(z[:,0],[7,11])}
    for key,mask in domains0.items():conds[key]=np.repeat(mask,nobj)
    for sensor in ('ir','depth'):
        poor=np.repeat([float(b.a.info[n][sensor+'_valid_ratio'])<.5 for n in ns],nobj)
        conds[sensor+'_valid_lt50']=poor;conds[sensor+'_valid_ge50']=~poor
    out=[]
    for key,mask in conds.items():
        n=int(mask.sum())
        if not n:continue
        for j in (0,5,8):
            before,after=a[mask,j],c[mask,j];gain=int((after&~before).sum());loss=int((before&~after).sum())
            out.append(dict(group=key,iou=round(.5+.05*j,2),gt=n,old=int(before.sum()),new=int(after.sum()),gain=gain,loss=loss,net=gain-loss,recall_old=100*before.mean(),recall_new=100*after.mean()))
    return out

def line_data(tags,epochs):
    rows=[];cat=[];endpoints={};files={}
    for tag in tags:
        run=D/tag;scoreplan=r.read(run/'complete.json') if epochs==EPOCHS else None
        for ep in epochs:
            file=run/f'score_{ep:03d}.json';row=r.read(file);files[str(file)]=digest(file)
            if scoreplan:check(scoreplan['scores'][str(ep)]==files[str(file)],'score changed')
            check(row['epoch']==ep and row['split']==tag and row['roster']==PINS[tag] and row['metric_source']==digest(v.HERE/'v2_metrics.py') and row['code']==digest(D/'measure54.py'),'source mismatch')
            for role in ['train','val']:
                for lab in ['v2','official']:
                    m=row['metrics'][role][lab];key=dict(split=tag,epoch=ep,role=role,labels=lab)
                    check(m['images']==(1333 if role=='train' else 667) and all(u['gt'] for u in m['per_class']),'label coverage')
                    cc=b.classes(m);rows.append(dict(**key,loss=row['loss'],**b.summary(m),map_excl_7_11=np.mean([u['ap'] for u in cc if u['cls'] not in (7,11)])))
                    cat.extend(dict(**key,**u) for u in cc)
            if ep in (20,24):
                train,val,ema,loss=read_pair(tag,ep);check(row['ema']==ema and row['loss']==loss,'epoch identity');endpoints[tag,ep,'train']=train;endpoints[tag,ep,'val']=val
    return rows,cat,endpoints,files

def bootstrap(job):
    tag,role,lab,ep=job;ns=split(tag)[role];arr=b.by_scene(ns,ends[tag,ep,role],lab);print('boot',job,len(arr)-1);return arr

def draw(rows,dest):
    os.environ['MPLCONFIGDIR']=str(D/'mplconfig')
    import matplotlib as mpl
    mpl.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,7.8),sharex=True,layout='constrained');colors={'Hard':'#98452d','Distribution':'#056c70','Random':'#6350a4'}
    for ax,(lab,metric) in zip(axes.flat,[('v2','map'),('v2','ap75'),('official','map'),('official','ap75')]):
        for tag,color in colors.items():
            for role,ls in [('train','--'),('val','-')]:
                u=[k for k in rows if (k['split'],k['role'],k['labels'])==(tag,role,lab)]
                if u:ax.plot([k['epoch'] for k in u],[k[metric] for k in u],ls=ls,marker='o',ms=4,c=color,label=tag+' '+role)
        ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False);ax.set_xticks(EPOCHS);ax.set_ylabel(('mAP' if metric=='map' else 'AP75')+' (%)');ax.set_title(('v2' if lab=='v2' else 'Raw')+' labels',loc='left')
    axes[0,0].legend(fontsize=8,ncol=2);fig.suptitle('G54 | No augmentation, EMA, FP32  /  solid = validation, dashed = training',fontsize=14)
    for ax in axes[1]:ax.set_xlabel('Epoch')
    fig.savefig(dest/'learning_curves.png',dpi=155);plt.close(fig)

def main(smoke=False):
    global ends
    tags=['Hard'] if smoke else list(PINS);epochs=(20,24) if smoke else EPOCHS;dest=D/('control' if smoke else 'P0');dest.mkdir(exist_ok=True)
    rows,cat,ends,files=line_data(tags,epochs);table(dest/'curves.csv',rows);table(dest/'categories.csv',cat);draw(rows,dest)
    tasks=[(tag,role,lab,e) for tag in tags for role,lab in [('train','v2'),('val','v2'),('val','official')] for e in (20,24)]
    with ProcessPoolExecutor(4 if smoke else 7,mp_context=mp.get_context('fork')) as pool:boots=dict(zip(tasks,pool.map(bootstrap,tasks)))
    paired=[];grp=[];hits=[]
    for tag in tags:
        ns=split(tag)['val']
        for role,lab in [('train','v2'),('val','v2'),('val','official')]:
            for t in b.contrasts(tag,boots[tag,role,lab,24],boots[tag,role,lab,20]):
                paired.append(dict(role=role,labels=lab,**t))
                if t['metric']=='map':print(tag,role,lab,t,flush=True)
        for ep in (20,24):grp.extend(dict(split=tag,epoch=ep,**m) for m in grouped(tag,ns,ends[tag,ep,'val']))
        hits.extend(dict(split=tag,**m) for m in hit_table(tag,ns,ends[tag,20,'val'],ends[tag,24,'val']))
    with (S/'epoch24_minus20.csv').open(encoding='utf-8-sig') as f:
        for old in csv.DictReader(f):
            item=next(row for row in paired if row['split']=='Hard' and row['role']==('train' if old['split']=='Train' else 'val') and row['labels']=='v2' and row['metric']==old['metric'])
            check(max(abs(float(item[k])-float(old[k])) for k in ['lo','hi','delta','valid'])<1e-8,'bootstrap replay')
    table(dest/'paired_24_minus_20.csv',paired);table(dest/'coverage_groups.csv',grp);table(dest/'hits_24_minus_20.csv',hits)
    r.dump(dest/'receipt.json',dict(smoke=smoke,epochs=list(epochs),tags=tags,scores=files,code=digest(Path(__file__).resolve()),rows=len(rows),paired=len(paired),verified_hard=True))
    print('curves complete',dest)

if __name__=='__main__':main('--smoke' in sys.argv)
