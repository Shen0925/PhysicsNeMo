"""Reconstruct the three streamwise regions in Table 8 on the archived fields."""
import csv
import numpy as np
from paths import ARCHIVE, OUTPUT

D0 = 0.002
rows = []
for seed in (11, 22, 33):
    with np.load(ARCHIVE/"exp1"/f"nemo_{seed}"/"fields.npz",allow_pickle=False) as fields:
        x = fields["xy"][:,0]
        idx = np.rint((x-0.12)/0.02).astype(int)
        train = fields["subset"] == "train"
        test = fields["subset"] == "test"
        err = fields["pred"][:,3] - fields["true"][:,3]
        A, B = fields["A"][:,2], fields["B"][:,2]
        denominator = B[train] @ B[train]
        Dstar = (A[train] @ B[train]) / denominator
        for j, zone in enumerate(("upstream", "middle", "downstream")):
            between = (idx // 40) == j
            tr, te = train & between, test & between
            local = B[tr] @ B[tr]
            w = local / denominator
            Dz = (A[tr] @ B[tr]) / local
            rows.append(dict(seed=seed, region=zone, n_train=int(tr.sum()), n_test=int(te.sum()),
                             curvature_pct=100*w, local_D=Dz, signed_bias_pct=100*w*(Dz-D0)/(Dstar-D0),
                             temperature_rmse_K=np.sqrt(np.mean(err[te]**2))))
        np.testing.assert_allclose(sum(r["signed_bias_pct"] for r in rows[-3:]), 100.0)
with (OUTPUT/"regions.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for group in ("upstream","middle","downstream"):
    sub=[r for r in rows if r["region"]==group]
    print(group, " | ".join(f"{k}={np.mean([r[k] for r in sub]):.7g}" for k in list(rows[0])[2:]))
