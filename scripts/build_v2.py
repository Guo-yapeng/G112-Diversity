"""Construct v2 from separately supplied official training data. Never edit the raw tree."""
import argparse, ast, csv, hashlib, json, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT/'recipe'
CODE = ROOT/'src/root/autodl-tmp/ML_test/v2_workspace'
sys.path.insert(0, str(CODE))
from train_prep import modalities as m
cv.setNumThreads(1)

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(files, pool):
    h = hashlib.sha256()
    keys = sorted(files)
    for key, value in zip(keys, pool.map(lambda n: hashlib.sha256(files[n].read_bytes()).hexdigest(), keys)):
        h.update(f'{value}  {key}\n'.encode())
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', required=True, type=Path, help='Root containing train and test')
    ap.add_argument('--workspace', required=True, type=Path, help='Writable v2_workspace; processed_data/v2 must not exist')
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    raw = args.datasets.resolve(strict=True)/'train'
    out = args.workspace.resolve()/'processed_data/v2'
    check(not out.is_relative_to(args.datasets.resolve()) and not out.exists(), 'Use a fresh output outside datasets')
    pins = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse((CODE/'v2_entry.py').read_text('utf8')).body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('INPUT_HASH','SOURCE_HASH')}
    files = {f'datasets/train/{sub}/{p.name}':p for sub in ('visible','infrared','depth','labels')
             for p in (raw/sub).iterdir() if p.is_file() and p.suffix.lower() in ('.txt','.png','.jpg')}
    def read_json(name):
        return json.loads((RECIPE/name).read_text('utf8'))
    edits = read_json('label_edits.json')
    hashes = read_json('mask_sha256.json')
    with np.load(RECIPE/'ir_rle.npz', allow_pickle=False) as f:
        rle = dict(f)
    with (RECIPE/'metadata/images.csv').open(encoding='utf-8-sig', newline='') as inf:
        names = [r['image_id'] for r in csv.DictReader(inf)]
    check(len(set(names)) == len(names) == 2000 and all(Path(n).name == n for n in names), 'bad roster')
    def build(n):
        stem = Path(n).stem
        txt = stem + '.txt'
        jpg = n.lower().endswith(('.jpg','.jpeg'))
        blob = (raw/'labels'/txt).read_bytes()
        if txt in edits:
            nl, ending, operations = edits[txt]
            lines = blob.decode('utf-8-sig').splitlines()
            for i,j,data in reversed(operations):
                lines[i:j] = data
            blob = (nl.join(lines) + nl * ending).encode('utf8')
        (out/'labels'/txt).write_bytes(blob)
        for sub in ('infrared','depth'):
            x = cv.imdecode(np.frombuffer((raw/sub/n).read_bytes(), np.uint8), cv.IMREAD_UNCHANGED)
            g = cv.cvtColor(x,cv.COLOR_BGR2GRAY) if x.ndim == 3 else x
            mask = m.depth_mask(g,jpg) if sub == 'depth' else m.ir_mask(x,g,jpg)
            if sub == 'infrared' and stem in rle:
                # Delta-coded boundaries of the reviewed v2 mask relative to the baseline mask.
                ix = np.cumsum(rle[stem], dtype=np.int64)
                check(ix[-1] <= mask.size and len(ix) % 2 == 0, n)
                for lo,hi in ix.reshape(-1,2):
                    mask.reshape(-1)[lo:hi] ^= 255
            rel = f'{sub}/{stem}.png'
            dest = out/'masks'/rel
            m.save_image(dest,mask)
            check(hashlib.sha256(dest.read_bytes()).hexdigest() == hashes[rel],
                  rel + ': wrong PNG encoding or pixels (match OpenCV build)')
        return len(blob.splitlines())
    with ThreadPoolExecutor(args.workers) as pool:
        check(len(files) == 8000, 'expected 8000 training files')
        source = digest(files,pool)
        check(source == pins['SOURCE_HASH'], 'wrong raw dataset, including label line endings: ' + source)
        print('Verified 8000 training files:', source, flush=True)
        out.mkdir(parents=True,exist_ok=False)
        for d in ('labels','masks/infrared','masks/depth'):
            (out/d).mkdir(parents=True)
        for d in ('metadata','splits'):
            shutil.copytree(RECIPE/d,out/d)
        boxes = sum(pool.map(build,names))
        files = {'processed_data/v2/'+p.relative_to(out).as_posix():p for p in out.rglob('*') if p.is_file()}
        files.update({'train_prep/'+name:CODE/'train_prep'/name for name in ('modalities.py','dataset.py')})
        check(len(files) == 6009 and boxes == 14498, 'v2 count mismatch')
        value = digest(files,pool)
        check(value == pins['INPUT_HASH'], 'v2 aggregate hash mismatch: '+value)
        print('Verified v2: 6009 inputs, 14498 boxes, 4000 masks:', value)
if __name__ == '__main__':
    main()
