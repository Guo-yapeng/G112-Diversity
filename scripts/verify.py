"""Check the source distribution and optionally verify private replay artifacts."""
import argparse, ast, csv, hashlib, json, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXPECTED='717818abe33142658d03ce678e3a02416cdf2fa82769d7807bf64cc4b527cf8f'

def require(ok, message):
    if not ok: raise ValueError(message)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def verify_zip(path):
    require(sha(path)==EXPECTED,'Unexpected champion hash')
    with zipfile.ZipFile(path) as z:
        files=z.namelist()
        require(z.testzip() is None and len(files)==len(set(files))==1000,'ZIP membership/CRC')
        for name in files:
            lines=z.read(name).decode('ascii').splitlines()
            require(name.endswith('.txt') and Path(name).name==name and len(lines)==100, name)
            last=1.0
            for line in lines:
                c,x,y,w,h,s=map(float,line.split())
                require(c in range(12) and 0<=s<=last and w>0 and h>0 and
                        w/2-1e-11<=x<=1-w/2+1e-11 and h/2-1e-11<=y<=1-h/2+1e-11, name)
                last=s
    print('Champion: 1000 TXT, 100000 predictions, CRC/geometry/order/SHA-256 OK')

def verify_history():
    """Cross-check the release, parent predictions, validation records and source pins."""
    meta = ROOT / 'manifests'
    history = meta / 'history'
    source = ROOT / 'src'
    workspace = source / 'root/autodl-tmp/ML_test/v2_workspace'
    def read(path):
        return json.loads(path.read_bytes())
    release = read(meta / 'G112-Diversity.json')
    with (meta / 'sprint_scores_1220.csv').open(encoding='utf-8-sig', newline='') as f:
        winner, = [r for r in csv.DictReader(f) if r['variant'] == 'G112-Diversity']
    result = release['arms']['TestFull']
    require(release['policy'] == 'priors' and release['test_labels'] is False, 'Release policy')
    require(winner['score'] == '0.598' and winner['total_submissions'] == '226' and
            winner['sha256'] == result['sha256'] == EXPECTED, 'Score-to-file mapping')
    require(result['parent'] == read(history / 'G95/G95-Rescue.json')['arms']['TestFull']['sha256'],
            'Wrong G95 parent')
    pins = {line[66:]: line[:64] for line in (meta/'inputs.sha256').read_text('ascii').splitlines()}
    require(len(pins) == 6 and result['inputs']['mode']['views'] == pins['TestFull_views.npz'], 'G83 views')
    for filename, record in [
            ('TestRoute_features', 'G68/TestRoute_features'),
            ('TestFull_tracks', 'G81/TestFull_tracks'),
            ('TestFull_views', 'G83/TestFull/views'),
            ('TestFull_logits', 'G90/TestFull/verify')]:
        require(pins[filename+'.npz'] == read(history/(record+'.json'))['sha'], filename)
    g62 = read(history / 'G62/exported.json')['paths']
    digest, = [value for key,value in g62.items() if '/submissions/' in key]
    require(pins['G62-Foreground.zip'] == digest, 'G62 base')
    checker = workspace.parent / 'scripts/check_submit.py'
    require(sha(checker) in (workspace/'final_export70.py').read_text('utf8'), 'G07 submission checker')
    require(set(release['receipts']) == {'Route','Hard','Distribution','Random'}, 'Splits')
    for split, digest in release['receipts'].items():
        folder = history / 'G112' / split
        require(sha(folder / 'receipt.json') == digest, split)
        receipt = read(folder / 'receipt.json')
        require(receipt['key'] == 'priors' and receipt['name'] == split, split)
        for name, key in receipt['files'].items():
            require(Path(name).name == name and sha(folder / name) == key, name)
        with (folder / 'scores.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = {r['arm']: float(r['map']) for r in csv.DictReader(f)}
        delta = rows['priors'] - rows['base']
        require(abs(delta-receipt['primary']['delta']) < 1e-10, split + ' delta')
    for stage in ('G28', 'G29'):
        plan = read(history / stage / 'B/plan.json')
        for name, digest in plan['code'].items():
            require(sha(workspace / name) == digest, stage + '/' + name)
        require(sha(source / 'root/v2_g28_1219_a/deimv2.tar.gz') == plan['archive'], 'DEIMv2 source')
    modules = read(meta / 'module_edges.json')
    known = {Path(p).stem for p in modules}
    for path, deps in modules.items():
        require((source / path.lstrip('/')).is_file() and set(deps) <= known, path)
    for pin in (source / 'root').rglob('*.sha256'):
        for row in pin.read_text('utf8').splitlines():
            digest, name = row.split('  ', 1)
            path = source / name.lstrip('/') if name.startswith('/root/') else pin.parent / name
            if path == source / 'root/v2_g55_1220_a/motion.json':
                path = history / 'G55/motion.json'
            require(path.resolve().is_relative_to(ROOT) and sha(path) == digest, str(path))
    print('Release #226, historical score 0.598, four validation receipts, training and source pins OK')

def verify_inputs(directory):
    for line in (ROOT / 'manifests/inputs.sha256').read_text('ascii').splitlines():
        digest, name = line.split('  ', 1)
        path = directory / name
        require(Path(name).name == name and path.is_file() and sha(path) == digest,
                f'Missing or different historical replay input: {name}')
    print('Historical replay inputs: six SHA-256 digests OK')


def verify_sources():
    records = (ROOT / 'manifests/sources.sha256').read_text('utf8').splitlines()
    count = 0
    for line in records:
        digest, name = line.split('  ', 1)
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT) and not path.is_symlink()
                and path.is_file() and sha(path) == digest, name)
        if path.suffix == '.py':
            compile(path.read_bytes(), name, 'exec', dont_inherit=True)
            count += 1
    print('Verified historical files:', len(records), 'Python sources:', count)
    for name,rec in json.loads((ROOT/'manifests/kernels.json').read_text('utf8')).items():
        mod,fn=name.split('.')
        for i,p in enumerate((ROOT/'src'/rec['file'].lstrip('/'),ROOT/'scripts/kernels'/(mod+'.py'))):
            body=p.read_text(encoding='utf8')
            desc,=[node for node in ast.parse(body).body if isinstance(node,ast.FunctionDef) and node.name==fn]
            start=desc.decorator_list[0].lineno if desc.decorator_list else desc.lineno
            source=''.join(body.splitlines(True)[start-1:desc.end_lineno])
            require(hashlib.sha256(source.encode()).hexdigest()==rec['sha256'] or
                    hashlib.sha256((source.rstrip('\n')+'\n').encode()).hexdigest()==rec['sha256'], name+': '+str(p))
    print('Original and portable kernel source digests OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, help='Directory with the six historical replay inputs')
    parser.add_argument('--result', type=Path, help='Original results.zip to verify')
    args = parser.parse_args()
    verify_sources()
    verify_history()
    if args.inputs is not None:
        verify_inputs(args.inputs)
    if args.result is not None:
        verify_zip(args.result)


if __name__ == '__main__':
    main()
