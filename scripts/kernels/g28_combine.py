# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from .g28_mix import check as check
from . import g28_mix as mix
def serialize(pred):
    """Same decimal precision and border protection as the G25-A exporter."""
    mix.validate(pred)
    scale = 10**12
    lines = []
    adjusted = 0
    for c,x,y,w,h,s in pred:
        bw,bh = min(w,2*x,2*(1-x)),min(h,2*y,2*(1-y))
        check(bw>0 and bh>0 and max(w-bw,h-bh)<=2.01e-7, 'Out-of-frame detection')
        cx,cy,ww,hh = [round(t*scale) for t in (x,y,bw,bh)]
        ww = min(ww,2*cx,2*(scale-cx))
        hh = min(hh,2*cy,2*(scale-cy))
        check(ww>0 and hh>0,'Degenerate after decimal rounding')
        adjusted += int(w!=bw or h!=bh)
        lines.append(f'{int(c)} {cx/scale:.12f} {cy/scale:.12f} {ww/scale:.12f} {hh/scale:.12f} {s:.14f}\n')
    return ''.join(lines).encode('ascii'),adjusted

