from pathlib import Path
import numpy as np, io,csv, math,statistics,json
from paths import ARCHIVE, OUTPUT
def raw(i, n):
    return (ARCHIVE / f"exp{i}" / n.removeprefix("runs/")).read_bytes()
def rows(i,n):return list(csv.DictReader(io.StringIO(raw(i,n).decode('utf-8-sig'))))
def field(s):return dict(np.load(io.BytesIO(raw(1,'runs/nemo_%d/fields.npz'%s)),allow_pickle=False))
def arr(tb,k):return np.array([float(x[k]) for x in tb])
seeds=[11,22,33]
a,b=[rows(i,'runs/results.csv') for i in [1,2]]

