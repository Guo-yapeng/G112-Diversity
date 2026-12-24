# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from _io import BytesIO as BytesIO
from pathlib import Path as Path
from zipfile import ZipFile as ZipFile
from zipfile import ZipInfo as ZipInfo
from . import g28_combine as exporter
from .candidates45 import corners as corners
import numpy as np
ZIP_DEFLATED=8
def make(names,p):
    buf=BytesIO()
    with ZipFile(buf,'w') as z:
        for n,a in zip(names,p,strict=True):
            info=ZipInfo(Path(n).stem+'.txt',(2026,12,19,0,0,0))
            body=exporter.serialize(a.tolist())[0]
            z.writestr(info,body,compress_type=ZIP_DEFLATED,compresslevel=5)
    return buf.getvalue()

def readback(src,names,expect):
    out=[]
    with ZipFile(src) as z:
        files=[Path(n).stem+'.txt' for n in names]
        assert z.testzip() is None and z.namelist()==files and len(set(files))==len(files)
        for f,a in zip(files,expect,strict=True):
            buf=z.read(f);lines=buf.splitlines()
            assert len(lines)==100 and all(len(row.split())==6 for row in lines)
            b=np.fromstring(buf.decode('ascii'),sep=' ').reshape(100,6)
            assert np.isfinite(b).all() and np.all(np.diff(b[:,5])<=0) and np.isin(b[:,0],np.arange(12)).all()
            assert (b[:,3:5]>0).all() and b.min()>=0 and b[:,1:].max()<=1
            assert corners(b).min()>=-1e-11 and corners(b).max()<=1+1e-11
            assert np.array_equal(b[:,0],a[:,0]) and np.max(abs(b[:,1:5]-a[:,1:5]))<2.1e-7
            assert np.max(abs(b[:,5]-a[:,5]))<6e-15
            assert exporter.serialize(a.tolist())[0]==buf
            out.append(b)
    return np.stack(out)

