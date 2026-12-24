"""Make an offline private failure-case gallery from the remote validation images only."""
from export49 import *
from collections import defaultdict
import base64,html
from train_prep import modalities as modalities
import g21_ir
LABEL='\u884c\u4eba \u8239 \u52a8\u7269 \u5ea7\u6905 \u6807\u8bc6 \u53cc\u8f6e\u8f66 \u56db\u8f6e\u6c7d\u8f66 \u7403 \u706f \u5783\u573e\u7bb1 \u65e0\u4eba\u673a \u4e09\u8f6e\u8f66'.split()
assert len(LABEL)==len(CATS)==12 and CATS[2]=="animal" and CATS[8]=="light"

def ranks(z):
    score=z[:,:,5].ravel();cls=z[:,:,0].ravel();place=np.empty(len(cls),int)
    for c in range(12):
        ix=np.flatnonzero(cls==c);idx=ix[np.argsort(-score[ix],kind='stable')]
        place[idx]=np.arange(1,len(idx)+1)
    return place.reshape(-1,100)

def summary(z,g,place):
    ids,used,ov=assign(z,g);result=[]
    for j,t in enumerate(g):
        hit=np.flatnonzero(ids[:,0]==j)
        if len(hit):
            i=hit[0];result.append((int(used[j].sum()),int(place[i]),float(ov[i,j]),float(z[i,5]),int(i)))
        else:result.append((int(used[j].sum()),0,0.,0.,-1))
    return result

def gather():
    names,p,_=frozen('val');truth,scenes,folds=validation();y=truth['v2']
    keys=[BASE,RSCORE,EDGE,ROUTE];regions=defaultdict(list);table=[]
    N=np.bincount(np.concatenate(y)[:,0].astype(int),minlength=12)
    with np.load(D/'pred_val.npz') as f:
        boxes={k:readback(D/'validation'/k/'results.zip',names,f[k]) for k in keys}
    places={k:ranks(z) for k,z in boxes.items()}
    for i,g in enumerate(y):
        data={k:summary(boxes[k][i],g,places[k][i]) for k in keys}
        ov=iou(boxes[ROUTE][i],g)
        for j,t in enumerate(g):
            c=int(t[0]);row=dict(image=names[i],scene=scenes[i],fold=folds[i],gt_index=j,cls=c,category=CATS[c],class_gt=N[c])
            for k in keys:
                row.update({k+'_'+col:v for col,v in zip(['hits','rank','iou','score','row'],data[k][j])})
            table.append(row)
            h,r,u,s,k=data[BASE][j]
            def add(family,model,weight):
                e,r2,u2,s2,l=data[model][j]
                regions[family].append((weight,i,j,c,t,boxes[BASE][i,k] if k>=0 else None,boxes[model][i,l] if l>=0 else None,
                    f'{model} · IoU {u:.3f} → {u2:.3f} · 同类排名 {r} → {r2} / 前 {N[c]}'))
            if k>=0:
                e,r2,u2,s2,l=data[EDGE][j]
                if l==k and e!=h and abs(u2-u)>.001:
                    add('边框改进' if e>h else '边框退步',EDGE,abs(u2-u))
                e,r2,u2,s2,l=data[RSCORE][j]
                if r2 and (r<=N[c])!=(r2<=N[c]):
                    add('有效框前移' if r2<r else '有效框后移',RSCORE,abs(r-r2)/N[c])
            if c in (4,8) and k<0 and data[ROUTE][j][4]<0:
                sim=ov[:,j]*(boxes[ROUTE][i,:,0]==c);m=sim.argmax();b=boxes[ROUTE][i,m] if sim[m]>.2 else None
                regions['标识和灯仍漏检'].append((t[3]*t[4],i,j,c,t,None,b,f'Route 最佳同类 IoU {sim[m]:.3f} · 低于 0.20 时不画候选框'))
        for l,b in enumerate(boxes[ROUTE][i]):
            c=int(b[0]);rank=places[ROUTE][i,l]
            if c in (4,8,9) and rank<=N[c] and not (g[:,0]==c).any() and ov[l].max(initial=0)<.1:
                regions['高排位疑似误检'].append((b[5],i,-1,c,None,None,b,f'Route 分数 {b[5]:.3f} · 同类排名 {rank} / 前 {N[c]} · 本图无同类标注'))
    assert len(table)==4588
    save_csv('target_comparison.csv',table)
    return names,scenes,regions

def render(name,t,a,b):
    data,_=g21_ir.unpack(R/'datasets/train',name)
    rgb,ir,dep,im,dm,low,high,jpg=data
    h,w=im.shape;anchor=t if t is not None else b
    cx,cy,r,s=anchor[1:5]*[w,h,w,h]
    side=max(100,2.15*max(r,s))
    left,top=max(0,int(cx-side*.5)),max(0,int(cy-side*.5))
    right,bottom=min(w,int(cx+side*.5)),min(h,int(cy+side*.5))
    crop=np.s_[top:bottom,left:right];ox,oy=right-left,bottom-top
    thermal=mods.ir_values(ir[crop],low,high);depth=mods.depth_values(dep[crop],jpg)
    def mono(v,valid):
        good=valid[crop]==255
        if np.any(good):
            lower,upper=np.quantile(v[good],[.02,.98]);v=np.clip((v-lower)/max(.01,upper-lower),0,1)
        u=np.repeat((v*255).astype('u1')[:,:,None],3,axis=-1);u[~good]=[48,42,41]
        return u
    def encode(m):
        mat=cv2.resize(m,(max(1,int(520*ox/max(ox,oy))),max(1,int(520*oy/max(ox,oy)))),interpolation=cv2.INTER_AREA if max(ox,oy)>520 else cv2.INTER_LINEAR)
        ok,z=cv2.imencode('.jpg',mat,[cv2.IMWRITE_JPEG_QUALITY,88]);assert ok
        return base64.b64encode(z).decode('ascii')
    text=''
    for box,cl in [(t,'gt'),(a,'old'),(b,'new')]:
        if box is None:continue
        x,y,ex,ey=corners(box)*[w,h,w,h]-[left,top,left,top]
        text+=f'<rect class="{cl}" x="{x}" y="{y}" width="{ex-x}" height="{ey-y}"/>'
    images=[rgb[crop][:,:,::-1],mono(thermal,im),mono(depth,dm)]
    return ''.join(f'<figure><svg viewBox="0 0 {ox} {oy}"><image width="{ox}" height="{oy}" preserveAspectRatio="none" href="data:image/jpeg;base64,{encode(m)}"/>{text}</svg><figcaption>{title}</figcaption></figure>' for m,title in zip(images,['RGB','','深度']))

PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>G49 · 逐目标复核</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{margin:auto;max-width:1140px;background:#111820;color:#eaf2fa;font:16px/1.6 system-ui;padding:22px}nav{background:#111820f5;position:sticky;top:0;padding:12px 0;z-index:2}label,select{margin-right:18px}select{padding:7px;border:0;background:#dfebf5;color:#142032;border-radius:5px}p,small,figcaption{color:#acc0d2}section{padding:18px;margin:18px 0;background:#1b2835;border-radius:9px}h1,h2{margin:0}h2{font-size:19px}figure{margin:0;flex:1;text-align:center}svg{display:block;width:100%}div{display:flex;gap:10px;margin-top:12px}rect{fill:none;stroke-width:2.3;vector-effect:non-scaling-stroke}.gt{stroke:#56ff9c;color:#56ff9c;stroke-width:3.1}.old{stroke:#ffb144;color:#ffb144;stroke-dasharray:7 3}.new{stroke:#51d8ff;color:#51d8ff;stroke-dasharray:2 2}input{accent-color:#88d4eb}button{cursor:pointer}@media(max-width:650px){div{flex-direction:column}nav{font-size:13px}body{padding:12px}}
</style><body><h1>G49 · 逐目标复核</h1><p>Fold 0 验证图 · v2 标注。按变化幅度挑选案例，每组每个场景最多一张，不代表错误发生率。前 N 的 N 为该类验证真值总数，排名越小越靠前。未标注不一定等于误检。红外和深度按局部对比度展示，暗灰色表示无效或不确定。</p>
<nav><select onchange="document.querySelectorAll('section').forEach(x=>x.hidden=this.value!==''&&x.dataset.group!==this.value);window.scrollTo(0,0)"><option value="">全部案例</option>CHOICES</select>'''

def build():
    names,scenes,groups=gather();cases=[];cards=[]
    for family,items in groups.items():
        taken=set()
        for weight,i,j,c,t,a,b,detail in sorted(items,key=lambda z:-z[0]):
            if scenes[i] in taken:continue
            taken.add(scenes[i]);name=names[i]
            cases.append(dict(group=family,image=name,scene=scenes[i],gt_index=j,category=LABEL[c],change=detail))
            cards.append(f'<section data-group="{family}"><h2>{family} · {LABEL[c]} &nbsp; <small>{name} / {scenes[i]}</small></h2><small>{detail}</small><div>{render(name,t,a,b)}</div></section>')
            if len(taken)==6:break
        print(family,len(items),len(taken),flush=True)
    save_csv('cases.csv',cases)
    nav=PAGE.replace('CHOICES',''.join('<option>'+k+'</option>' for k in groups))
    for cl,title in [('gt','v2 真值'),('old','G45-Rank'),('new','G49 对照')]:
        nav+=f'''<label class="{cl}"><input type="checkbox" checked onchange="document.querySelectorAll('rect.{cl}').forEach(x=>x.style.display=this.checked?'':'none')">{title}</label>'''
    page=nav+'</nav>'+''.join(cards)+'</body></html>'
    assert page.count('<section ')==len(cases) and page.count('data:image/jpeg;base64,')==3*len(cases)
    (D/'review.html').write_text(page,encoding='utf-8')

if __name__=='__main__':build()
