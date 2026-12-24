# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from pathlib import Path as Path
from zipfile import ZipFile as ZipFile
import numpy as np
def zipread(path,names):
    with ZipFile(path) as z:
        ids=[Path(n).stem+'.txt' for n in names]
        assert z.testzip() is None and z.namelist()==ids and len(set(ids))==len(ids)
        p=np.stack([np.fromstring(z.read(f).decode(),sep=' ').reshape(100,6) for f in ids])
        assert np.all(np.diff(p[...,5])<=0) and np.isfinite(p).all()
        return p

