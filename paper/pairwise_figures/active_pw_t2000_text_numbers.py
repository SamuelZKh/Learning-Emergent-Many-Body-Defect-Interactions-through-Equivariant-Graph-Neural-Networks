#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/active_pw_t2000_text_numbers.py
#
# Pipeline stage : 6 Figures
# Paper use      : Text numbers of the retrained networks
#                  (active_pw_t2000_text_numbers.json)
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Text numbers for the Results paragraph of Fig. mb_active_pairwise_2
(models trained on t <= 2000, g window t150-300, phi at t = 1998).

Reads only finished rollouts (sims_gr_t2000_t2000, pde_gr_t10000). Prints:
  - PDE N and phi at the first frame and at t = 1998, per zeta
  - species counts at t = 1998 (PDE, c, TB-8k), per zeta
  - g(r) peaks at zeta = 30, share of the squared error in 3 <= r < 12
  - per-channel RMSE (median over zeta)
  - per-copy median RMSE and out-aster error (every TB copy vs every c copy)
-> active_pw_t2000_text_numbers.json in this folder.

  srun -p standard -N1 -c 4 --mem=8G -t 00:30:00 python3 paper/pairwise_figures/active_pw_t2000_text_numbers.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_active_pairwise_retrain as RT              # noqa: E402

AP, CM, CELL, phi = RT.AP, RT.CM, RT.CELL, RT.phi
RT.WIN = "t150-300"
del RT.SETS["old"]
T = RT.T_PHI
NAMES = ["out-out", "out-in", "out-sad", "in-in", "in-sad", "sad-sad"]


def counts_at(fs, key, t):
    ds = [np.load(f) for f in fs]
    return np.stack([[np.interp(t, d["t"], d[key][:, j]) for j in range(3)] for d in ds])


def main():
    out = {}
    # ---- counts and phi
    rows = []
    for z in CM.ZETAS:
        fp = sorted(glob.glob(os.path.join(RT.CT, "pde_gr_t10000", f"zeta{z:g}_seed_*.npz")))
        d0 = [np.load(f) for f in fp]
        t0 = float(d0[0]["t"][0])
        c0 = counts_at(fp, "counts_data", t0).mean(0)
        c1 = counts_at(fp, "counts_data", T).mean(0)
        tt = d0[0]["t"]
        sel = tt <= T
        phit = phi(np.mean([d["counts_data"][sel] for d in d0], axis=0))
        row = dict(zeta=z, t0=t0, N0=float(c0.sum()), N1=float(c1.sum()),
                   phi0=float(phi(c0)), phi1=float(phi(c1)),
                   dphi_max=float(phit.max() - phit.min()), pde_counts=c1.tolist())
        for v in RT.ARMS:
            per = []
            for k in range(3):
                fs = sorted(glob.glob(os.path.join(RT.CT, RT.SETS["new"]["gr"], v, f"copy_{k}",
                                                   f"zeta{z:g}_seed_*.npz")))
                per.append(counts_at(fs, "counts_sim", T).mean(0))
            per = np.array(per)
            row[f"{v}_counts"] = per.mean(0).tolist()
            row[f"{v}_copy_out_ratio"] = (per[:, 0] / c1[0]).tolist()
            row[f"{v}_N_ratio"] = float(per.mean(0).sum() / c1.sum())
        rows.append(row)
        print(f"zeta {z:4g}: N {row['N0']:.0f}->{row['N1']:.1f} phi {row['phi0']:.3f}->{row['phi1']:.3f} "
              f"dphi {row['dphi_max']:.3f} | PDE {np.round(c1, 1)} c {np.round(row['c_counts'], 1)} "
              f"TB {np.round(row['TB-8k_counts'], 1)}")
    out["counts"] = rows

    # ---- g(r)
    sims = {v: RT.gr_load("new", v) for v in RT.ARMS}
    g0 = sims["c"][0][30.0]
    rc = 0.5 * (g0["edges"][1:] + g0["edges"][:-1])
    msk = CELL * rc < AP.R_MAX
    r = CELL * rc[msk]
    gr = {}
    for grp, ch in (("opp", CM.CH_OPP), ("like", CM.CH_LIKE)):
        gd = CM.g_of(g0["gd_h"].sum(0), g0["gd_idl"].sum(0), ch)[msk]
        rec = dict(data_peak_r=float(r[np.nanargmax(gd)]), data_peak=float(np.nanmax(gd)))
        for v in RT.ARMS:
            gs = AP.g_pooled(sims[v], 30.0, ch)[msk]
            e2 = (gd - gs) ** 2
            ok = np.isfinite(e2)
            win = ok & (r >= 3) & (r < 12)
            rec[v] = dict(peak_r=float(r[np.nanargmax(gs)]), peak=float(np.nanmax(gs)),
                          share_3_12=float(e2[win].sum() / e2[ok].sum()))
        gr[grp] = rec
    print("g zeta 30:", json.dumps(gr))
    out["gr_zeta30"] = gr

    # ---- per channel, median over zeta
    chan = {}
    for i, nm in enumerate(NAMES):
        vals = {v: [] for v in RT.ARMS}
        for z in CM.ZETAS:
            g = sims["c"][0][z]
            rcz = 0.5 * (g["edges"][1:] + g["edges"][:-1])
            m = CELL * rcz < AP.R_MAX
            gd = CM.g_of(g["gd_h"].sum(0), g["gd_idl"].sum(0), [i])[m]
            for v in RT.ARMS:
                vals[v].append(AP.rmse(gd, AP.g_pooled(sims[v], z, [i])[m]))
        chan[nm] = {v: float(np.median(vals[v])) for v in RT.ARMS}
    print("per channel:", json.dumps(chan))
    out["channel_median_rmse"] = chan

    # ---- per copy
    copy = {}
    for v in RT.ARMS:
        for k in range(3):
            e = {"opp": [], "like": []}
            for z in CM.ZETAS:
                g = sims["c"][0][z]
                rcz = 0.5 * (g["edges"][1:] + g["edges"][:-1])
                m = CELL * rcz < AP.R_MAX
                for grp, ch in (("opp", CM.CH_OPP), ("like", CM.CH_LIKE)):
                    gd = CM.g_of(g["gd_h"].sum(0), g["gd_idl"].sum(0), ch)[m]
                    e[grp].append(AP.rmse(gd, AP.g_pooled([sims[v][k]], z, ch)[m]))
            oe = [abs(rw[f"{v}_copy_out_ratio"][k] - 1) for rw in rows]
            copy[f"{v}_{k}"] = dict(med_opp=float(np.median(e["opp"])), med_like=float(np.median(e["like"])),
                                    med_out_err=float(np.median(oe)))
    print("per copy:", json.dumps(copy))
    out["per_copy"] = copy
    with open(os.path.join(HERE, "active_pw_t2000_text_numbers.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
