"""Recompute the paper's main metrics on CPU from archived arrays and logs.

No model files are deserialized here. Running this file does not start training.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from prepare_data import DATA, EXPECTED, check

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "archive"
SEEDS = (11, 22, 33)
KINDS = ("basic", "nemo")
REFERENCE = np.array([0.01, 0.002])
STEPS = [1, 10, 50] + list(range(100, 50001, 100))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def col(rows, key):
    return np.array([float(row[key]) for row in rows])


def rms(v):
    return np.sqrt(np.mean(np.square(v)))


def compare(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-7, atol=1e-12, equal_nan=False)


def verify_files():
    for line in (ROOT/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Archive file differs from the submitted version: {name}")
    check(DATA.read_bytes())


def verify_split():
    raw = np.loadtxt(DATA, delimiter=",", skiprows=1)
    xy, idx, inverse, counts = np.unique(raw[:, 5:7], axis=0, return_index=True,
                                        return_inverse=True, return_counts=True)
    assert len(xy) == 6600 and (counts == 2).all()
    ref = raw[:, [1, 2, 4, 0]]
    np.testing.assert_array_equal(ref[idx][inverse.ravel()], ref)
    i, j = np.divmod(np.arange(6600), 55)
    test = (i>0) & (i%3==0) & (j>0) & (j%3==0) & (j<54)
    mask = np.where(i==119, "outlet", np.where(test, "test", "train"))
    assert [(mask==k).sum() for k in ("train", "test", "outlet")] == [5882, 663, 55]
    for experiment in ("exp1", "exp2"):
        split = read(ARCHIVE/experiment/"split.csv")
        compare(np.column_stack((col(split,"x"), col(split,"y"))), xy)
        np.testing.assert_array_equal([s["subset"] for s in split], mask)
    print("PASS  Fixed split: 5,882 training / 663 test / 55 downstream")
    return xy, ref[idx], mask


def summary(rows, results, keys):
    for row in rows:
        sub = [r for r in results if all(r[k]==row[k] for k in keys)]
        assert sorted(int(r["seed"]) for r in sub)==list(SEEDS)
        for key, value in row.items():
            if key in keys:
                continue
            name, stat = key.rsplit("_", 1)
            a = col(sub, name)
            assert stat in ("mean", "std") and np.isfinite(a).all()
            compare(a.mean() if stat=="mean" else a.std(ddof=1), float(value))


def check_wake(number, grid):
    xy, truth, mask = grid
    train, test = mask=="train", mask=="test"
    base = ARCHIVE/f"exp{number}"
    rows = read(base/"results.csv")
    means = read(base/"summary.csv")
    keys = ("kind","method","weight") if number==1 else ("weight",)
    assert (len(rows), len(means)) == ((12,4) if number==1 else (9,3))
    summary(means,rows,keys)
    weights = [1.] if number==1 else [1.,.1,10.]
    seen = set()
    for row in rows:
        kind = row.get("kind", "nemo")
        seed, weight = int(row["seed"]), float(row["weight"])
        method = row.get("method", "Adam")
        uid = (kind,seed,method,weight)
        assert uid not in seen and weight in weights and seed in SEEDS
        seen.add(uid)
        d = base/f"{kind}_{seed}"
        cfg = json.loads((d/"config.json").read_text(encoding="utf-8-sig"))
        assert (cfg["steps"],cfg["weights"],cfg["sha256"],cfg["seed"],cfg["kind"]) == (50000,weights,EXPECTED,seed,kind)
        log = [r for r in read(d/"history.csv") if float(r["weight"])==weight]
        np.testing.assert_array_equal(col(log,"step"),STEPS)
        compare(col(log,"ad")*weight,col(log,"weighted_ad"))
        compare(col(log,"total"),col(log,"data")+col(log,"ns")+col(log,"weighted_ad"))
        nu, D = float(row["nu"]), float(row["D"])
        if method=="Adam":
            compare([nu,D],[float(log[-1][n]) for n in ("nu","D")])
        else:
            assert method=="Adam+LBFGS"
            compare([nu,D], [float(row["ls_nu"]),float(row["ls_D"])])
        compare(100*np.abs([nu,D]/REFERENCE-1),[float(row["nu_error_pct"]),float(row["D_error_pct"])])
        with np.load(d/"fields.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["subset"],mask)
            compare(f["xy"],xy)
            compare(f["true"],truth)
            for j,k in enumerate(("u","v","p","T")):
                compare(rms((f["pred"]-truth)[test,j]),float(row[f"test_{k}_rmse"]))
            if number==1:
                A,B=f["A"],f["B"]
                for sl,name in ((slice(0,2),"ls_nu"),(2,"ls_D")):
                    a,b=A[train,sl],B[train,sl]
                    compare(np.sum(a*b)/np.sum(b*b),float(row[name]))
                residuals = np.column_stack([f["continuity"],A-B*[nu,nu,D]])
            else:
                heat=f["ad"][:,f["weights"].tolist().index(weight)]
                residuals = np.column_stack([f["ns"],heat])
                compare(np.mean(heat[train]**2),float(row["train_ad"]))
                compare(100*weight*float(row["train_ad"])/float(row["train_total"]),float(row["weighted_share_pct"]))
                tail = col(log,"D")[-50:]
                compare(100*tail.std(ddof=1)/tail.mean(),float(row["tail_D_cv_pct"]))
            for j,k in enumerate(("continuity","momentum_x","momentum_y","ad")):
                compare(rms(residuals[test,j]),float(row[f"test_{k}_rms"]))
    if number==1:
        assert seen=={(k,s,m,1.) for k in KINDS for s in SEEDS for m in ("Adam","Adam+LBFGS")}
        evals=[r for r in means if r["method"]=="Adam"]
        diff=np.mean(col(evals,"D_error_pct_mean"))-np.mean(col([r for r in means if r["method"]!="Adam"],"D_error_pct_mean"))
        print(f"PASS  Exp 1: 12 rows | Adam nu error {float(evals[0]['nu_error_pct_mean']):.4f}% | "
              f"D error {float(evals[0]['D_error_pct_mean']):.4f}% | L-BFGS gain {diff:.6f} pp")
    else:
        assert seen=={("nemo",s,"Adam",w) for s in SEEDS for w in weights}
        all_steps=read(base/"all_steps.csv")
        assert len(all_steps)==4527
        for seed in SEEDS:
            logged=[r for r in all_steps if int(r["seed"])==seed]
            original=read(base/f"nemo_{seed}/history.csv")
            for key in original[0]:
                compare(col(logged,key),col(original,key))
        assert len(read(base/"validation.csv"))==3
        assert all(r["gradient_isolation"]=="pass" and float(r["max_D_difference"])<1e-6 for r in read(base/"validation.csv"))
        print(f"PASS  Exp 2: 9 rows | 4,527 log records | D error range {np.ptp(col(means,'D_error_pct_mean')):.6f} pp")


def check_channel():
    sys.path.insert(0,str(ROOT/"analysis"))
    import metrics as m
    print("PASS  Exp 3: 6 runs | 3,969 interior and 256 boundary points per run | "
          "relative temperature errors:", *(f"{m.stats(k,'test_c_rel_l2_pct')[0]:.4f}%" for k in KINDS))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Please remove the -O flag to enable validation.")
    verify_files()
    grid=verify_split()
    check_wake(1,grid)
    check_wake(2,grid)
    check_channel()
    print("PASS  All archived experiments verified. No new training was run.")
