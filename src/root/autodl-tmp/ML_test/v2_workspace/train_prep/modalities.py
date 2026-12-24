"""Measure original triplets, keeping masks at native resolution. Runs offline on CPU."""
import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_image(path, a):
    ext = path.suffix
    opt = [cv.IMWRITE_PNG_COMPRESSION, 1] if ext == ".png" else [cv.IMWRITE_JPEG_QUALITY, 86]
    ok, buf = cv.imencode(ext, a, opt)
    if not ok:
        raise IOError(path)
    path.write_bytes(buf.tobytes())


def ir_mask(raw, gray, jpg):
    if jpg:
        # Look for sustained dark columns at both edges. Do not segment dark interiors.
        cols = np.flatnonzero((gray > 8).mean(axis=0) > .01)
        mask = np.zeros_like(gray)
        if cols.size:
            mask[:, cols[0]:cols[-1]+1] = 255
        return mask
    z = cv.inRange(raw, (0, 0, 0), (0, 0, 0))
    # Erode first so a thin bridge cannot link a real shadow to padding.
    k = np.ones((7, 7), np.uint8)
    seed = cv.erode(z, k)
    pad = cv.copyMakeBorder(seed, 1, 1, 1, 1, cv.BORDER_CONSTANT, value=255)
    cv.floodFill(pad, None, (0, 0), 127, flags=4)
    band = cv.dilate(cv.inRange(pad[1:-1, 1:-1], 127, 127), k) & z
    if cv.countNonZero(band) < .005 * band.size:
        band.fill(0)
    return cv.bitwise_not(band)


def depth_mask(d, jpg):
    result = cv.compare(d, 0, cv.CMP_GT)
    if jpg:
        result[(d > 0) & (d <= 8)] = 127
    return result


def limits(ir, mask):
    hist = cv.calcHist([ir], [0], mask, [256], [0, 256]).ravel().cumsum()
    if not hist[-1]:
        return 0, 255
    a, b = np.searchsorted(hist, np.array([.01, .99])*hist[-1], side="left")
    return (int(a), int(b)) if b > a else (0, 255)


def ir_values(gray, low, high):
    return ((gray.astype(np.float32)-low)/(high-low)).clip(0, 1)


def depth_values(d, jpg):
    # Relative signal only. Keep source-specific intensity direction and precision.
    return d.astype(np.float32)/255. if jpg else np.log1p(d.astype(np.float32)/1000)/np.float32(np.log1p(65535/1000))


def thumbnail(rgb, ir, d, dm, im, lo, hi, jpg):
    def small(a):
        return cv.resize(a, (384, 216), interpolation=cv.INTER_AREA)
    def view(a, mask):
        tiny = cv.resize(a, (384, 216), interpolation=cv.INTER_NEAREST)
        tiny = cv.cvtColor(tiny, cv.COLOR_GRAY2BGR)
        m = cv.resize(mask, (384, 216), interpolation=cv.INTER_NEAREST)
        tiny[m == 0] = (46, 29, 21)
        tiny[m == 127] = (43, 118, 186)
        return tiny
    ir8 = (ir_values(ir, lo, hi) * 255).round().astype('uint8')
    d8 = (depth_values(d, jpg) * 255).round().astype('uint8')
    return np.hstack((small(rgb), view(ir8, im), view(d8, dm)))


def roi_edges(xywh, w, h):
    x, y, bw, bh = xywh
    # Stable floor / ceil for boxes whose theoretical edge is an integer.
    rect = np.array([x-bw/2, y-bh/2, x+bw/2, y+bh/2]).clip(0, 1)*[w,h,w,h]
    x0, y0 = np.floor(rect[:2]+1e-8).astype(int)
    x1, y1 = np.ceil(rect[2:]-1e-8).astype(int)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(xywh)
    return (x0, y0, x1, y1), rect


def process(src, out, name):
    stem = Path(name).stem
    jpg = Path(name).suffix.lower() in (".jpg", ".jpeg")
    hashes = {}
    def load(sub, relname=name):
        blob = (src/sub/relname).read_bytes()
        hashes[sub+"/"+relname] = hashlib.sha256(blob).hexdigest()
        if sub == 'labels':
            return blob.decode('utf-8-sig').splitlines()
        a = cv.imdecode(np.frombuffer(blob, np.uint8), cv.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError(sub+'/'+name)
        return a

    rgb, raw, d = (load(s) for s in ('visible', 'infrared', 'depth'))
    h, w = rgb.shape[:2]
    if (raw.shape != rgb.shape or raw.dtype != np.uint8 or rgb.dtype != np.uint8
            or d.shape[:2] != (h,w) or (d.dtype, d.ndim) != ((np.uint8,3) if jpg else (np.uint16,2))):
        raise ValueError('unexpected triplet: '+name)
    gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
    ir = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
    if jpg:
        d = cv.cvtColor(d, cv.COLOR_BGR2GRAY)
    im, dm = ir_mask(raw, ir, jpg), depth_mask(d, jpg)
    lo, hi = limits(ir, im)
    save_image(out/'masks/infrared'/(stem+'.png'), im)
    save_image(out/'masks/depth'/(stem+'.png'), dm)
    save_image(out/'review/triplets'/(stem+'.jpg'), thumbnail(rgb,ir,d,dm,im,lo,hi,jpg))
    good = cv.compare(dm, 255, cv.CMP_EQ)
    invalid = cv.bitwise_not(good)
    areas = cv.connectedComponentsWithStats(invalid, connectivity=8)[2]
    largest = int(areas[1:,cv.CC_STAT_AREA].max(initial=0))
    mu, std = cv.meanStdDev(gray)
    # Make sharpness comparable at the same image size for both source formats.
    small = cv.resize(gray,(640,360),interpolation=cv.INTER_AREA)
    lap = cv.Laplacian(small, cv.CV_32F)
    iv = cv.countNonZero(im)
    dv = cv.countNonZero(good)
    low = cv.countNonZero(dm)-dv
    def pixel_ratio(n):
        return round(n/(h*w),8)
    row = dict(image_id=name, source_format='jpg' if jpg else 'png', width=w, height=h,
               rgb_brightness=round(float(mu.item()),3), rgb_contrast=round(float(std.item()),3),
               rgb_laplacian_var_640=round(float(lap.var()),4),
               rgb_dark_ratio=pixel_ratio(cv.countNonZero(cv.compare(gray,10,cv.CMP_LE))),
               rgb_highlight_ratio=pixel_ratio(cv.countNonZero(cv.compare(gray,245,cv.CMP_GE))),
               ir_valid_ratio=pixel_ratio(iv), ir_border_ratio=pixel_ratio(h*w-iv),
               ir_p01=lo, ir_p99=hi, depth_type=str(d.dtype), depth_max=int(d.max()),
               depth_valid_ratio=pixel_ratio(dv), depth_uncertain_ratio=pixel_ratio(low),
               depth_largest_hole=pixel_ratio(largest), depth_zero=int(d.max()==0))
    boxes = []
    for line, data in enumerate(load('labels',stem+'.txt'), 1):
        if not data.strip():
            continue
        cid, *xywh = map(float,data.split())
        (l,t,r,b),rect = roi_edges(xywh,w,h)
        sl = np.s_[t:b,l:r]
        n = (r-l)*(b-t)
        ivb = cv.countNonZero(im[sl])
        dvb = cv.countNonZero(good[sl])
        weak = cv.countNonZero(dm[sl])-dvb
        boxes.append(dict(image_id=name, source_line=line, class_id=int(cid),
                          x0_px=round(rect[0],6), y0_px=round(rect[1],6),
                          x1_px=round(rect[2],6), y1_px=round(rect[3],6),
                          width_px=round(rect[2]-rect[0],6),height_px=round(rect[3]-rect[1],6),
                          touches_border=int(l==0 or t==0 or r==w or b==h),
                          region_pixels=n, ir_valid_pixels=ivb, depth_valid_pixels=dvb,
                          ir_valid_ratio=round(ivb/n,8), depth_valid_ratio=round(dvb/n,8),
                          depth_uncertain_ratio=round(weak/n,8),
                          neither_valid=int(ivb==dvb==0),both_low=int(max(ivb,dvb)<.2*n)))
    row.update(raw_boxes=len(boxes), no_depth_boxes=sum(b['depth_valid_pixels']==0 for b in boxes),
               no_ir_boxes=sum(b['ir_valid_pixels']==0 for b in boxes),
               neither_valid_boxes=sum(b['neither_valid'] for b in boxes),
               both_low_boxes=sum(b['both_low'] for b in boxes))
    return row, boxes, hashes


def run(src, out, workers):
    start=time.perf_counter()
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    names = sorted(p.name for p in (src/'visible').iterdir() if p.is_file())
    if not names or len({Path(n).stem for n in names})!=len(names):
        raise ValueError("Empty input or duplicate stem")
    for sub in ('infrared','depth','labels'):
        expect = {Path(n).stem+'.txt' if sub=='labels' else n for n in names}
        if expect != {p.name for p in (src/sub).iterdir() if p.is_file()}:
            raise ValueError(f'Unexpected membership in {sub}')
    if src.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("Output must be outside the raw data")
    for sub in ('metadata','masks/infrared','masks/depth','review/triplets'):
        (out/sub).mkdir(exist_ok=True,parents=True)
    rows, boxes, hashes = [], [], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, bb, hh in pool.map(lambda n: process(src,out,n),names):
            rows.append(row)
            boxes.extend(bb)
            hashes.update(hh)
            if len(rows)%250==0:
                print(f"{len(rows)}/{len(names)}  {time.perf_counter()-start:.1f}s",flush=True)
    meta=out/'metadata'
    write_table(meta/'image_quality.csv',rows)
    write_table(meta/'box_quality.csv',boxes)
    (meta/'source_sha256.json').write_text(json.dumps(hashes,sort_keys=True,indent=1)+'\n',encoding='utf-8')
    summary={}
    for fmt in ['all','jpg','png']:
        subset=[r for r in rows if fmt=='all' or r['source_format']==fmt]
        if not subset:
            continue
        summary[fmt]=dict(images=len(subset), ir_padding_candidates=sum(r['ir_border_ratio']>0 for r in subset),
            depth_valid_median=float(np.median([r['depth_valid_ratio'] for r in subset])),
            no_reliable_depth=sum(r['depth_valid_ratio']==0 for r in subset),
            **{k:sum(r[k] for r in subset) for k in ('depth_zero','raw_boxes','no_depth_boxes',
                                                       'no_ir_boxes','neither_valid_boxes','both_low_boxes')})
    print(json.dumps(summary,indent=2))
    (meta/'modality_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=Path('datasets/train'))
    ap.add_argument('--out',type=Path,default=Path('processed_data/v1'))
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    run(args.source,args.out,args.workers)
