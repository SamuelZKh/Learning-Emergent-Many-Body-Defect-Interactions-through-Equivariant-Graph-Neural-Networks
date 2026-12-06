#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_active_pairwise_cd_t2000.py
#
# Pipeline stage : 6 Figures
# Paper use      : g(r) panels (helper of Fig. active fluid)
# Imported by    : paper/pairwise_figures/make_active_pairwise_extrap_t10000.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Panels (c, d) of mb_active_pairwise at late times (extrapolation).

Same models (old c / TB-8k checkpoints, 3 copies, trained on t <= 300),
colours and layout as make_active_pairwise_figure.py (c, d). The rollouts
continue to t = 1999.8 (scripts/capacity_test/resim_gr_t2000.py). PDE g(r):
scratch/conc_dx01_t2000, all 13 zeta, 5 seeds.

  (c), (d)  opposite- and like-charge g(r) at zeta = 30 over the window
            (default t in [1000, 2000), the last factor of 2 in t, as [150, 300)
            for t <= 300); inset RMSE (0 <= r < 20) against zeta, grey = PDE noise.

  -> mb_active_pairwise_cd_t2000.{pdf,png} (or _<win> for another window);
     numbers under "active_pw_cd_<win>" in figure_numbers.json.
  srun -p standard -N1 -c 4 --mem=8G -t 00:30:00 python3 paper/pairwise_figures/make_active_pairwise_cd_t2000.py
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fig_fonts as FF                                   # noqa: E402
import make_active_pairwise_figure as AP                 # noqa: E402

S, plt, Line2D, CM, CELL = AP.S, AP.plt, AP.Line2D, AP.CM, AP.CELL
ARMS, STYLE, nolab = AP.ARMS, AP.STYLE, AP.nolab
SIMS = os.path.join(ROOT, "results", "capacity_test", "sims_gr_t2000")
N_COPIES = 3


def load(vid, win):
    """[copy] -> {zeta: dict(gs_h, gs_idl, gd_h, gd_idl (seeds, 6, nb), edges)}."""
    out = []
    for k in range(N_COPIES):
        g = {}
        for z in CM.ZETAS:
            ds = [np.load(os.path.join(SIMS, vid, f"copy_{k}", f"zeta{z:g}_seed_{s}.npz"))
                  for s in CM.ACTIVE_SEEDS]
            wi = [str(w) for w in ds[0]["win_names"]].index(win)
            e = dict(edges=np.asarray(ds[0]["edges"]))
            for tag in ("d", "s"):
                for key in ("h", "idl"):
                    e[f"g{tag}_{key}"] = np.stack([d[f"g{tag}_{key}"][wi] for d in ds])
            g[z] = e
        out.append(g)
    return out


def draw_cd(axes, win="t1000-2000", z=30.0, labels="cd"):
    """Draw (c, d) into two axes. Returns the numbers dict."""
    sims = {v: load(v, win) for v in ARMS}
    g0 = sims["c"][0][z]
    rc = 0.5 * (g0["edges"][1:] + g0["edges"][:-1])
    msk = CELL * rc < AP.R_MAX
    r = CELL * rc[msk]
    XS = AP.L_BOX
    err = AP.rmse_vs_zeta(sims)
    ymax = max(0.3, 1.1 * max(max(err[g][v]) for g in ("opp", "like") for v in ARMS))
    AP.RMSE_YMAX = float(np.ceil(ymax * 10) / 10)
    num = dict(zeta=z, window=win, rmse_vs_zeta=dict(zeta=list(CM.ZETAS), **err))

    peak = max(np.nanmax(AP.g_pooled(sims[v], z, ch)[msk]) for v in ARMS for ch in (CM.CH_OPP, CM.CH_LIKE))
    peak = max(peak, max(np.nanmax(CM.g_of(g0["gd_h"].sum(0), g0["gd_idl"].sum(0), ch)[msk])
                         for ch in (CM.CH_OPP, CM.CH_LIKE)))
    gr_ymax = max(AP.GR_YMAX, 3.0, float(np.ceil(1.05 * peak * 2) / 2))   # room for the inset
    for k, (ax, ch, lab, grp) in enumerate(((axes[0], CM.CH_OPP, "opposite charge", "opp"),
                                            (axes[1], CM.CH_LIKE, "like charge", "like"))):
        ax.set_box_aspect(1)
        ax.axhline(1.0, color=S.MUTED, lw=0.8)
        gd = CM.g_of(g0["gd_h"].sum(0), g0["gd_idl"].sum(0), ch)[msk]
        for v in ARMS:
            gs = AP.g_pooled(sims[v], z, ch)[msk]
            ax.plot(r / XS, gs, **nolab(STYLE[v]))
            num[f"rmse_{grp}_{v}_zeta{z:g}"] = AP.rmse(gd, gs)
            num[f"shape_{grp}_{v}"] = AP.feat(r, gs)
        num[f"shape_{grp}_data"] = AP.feat(r, gd)
        ax.plot(r / XS, gd, "o", ms=3.0, color=S.INK, zorder=5)
        ax.set_xlim(0, AP.R_MAX / XS)
        ax.set_ylim(0, gr_ymax)
        ax.set_xlabel(r"$r/L$")
        ax.set_xticks([0.0, 0.05, 0.1, 0.15, 0.2])
        ax.set_xticklabels(["0", "0.05", "0.1", "0.15", "0.2"])
        ax.set_ylabel(rf"$g(r)$, {lab}")
        FF.panel_label(ax, f"({labels[k]})")
        AP.rmse_inset(ax, err[grp])
        if AP.RMSE_YMAX > 0.3:                       # rmse_inset sets ticks for 0.3
            ins = ax.child_axes[-1]
            ins.set_ylim(0, AP.RMSE_YMAX)
            tk = np.round(np.arange(0, AP.RMSE_YMAX + 1e-9, 0.3), 2)
            ins.set_yticks(tk)
            ins.set_yticklabels([""] + [f"{x:g}" for x in tk[1:]])
    for grp in ("opp", "like"):
        for v in ARMS:
            num[f"median_rmse_{grp}_{v}"] = float(np.median(err[grp][v]))
        num[f"median_noise_{grp}"] = float(np.median(err[grp]["noise"]))
    return num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=HERE)
    ap.add_argument("--zeta", type=float, default=30.0)
    ap.add_argument("--win", default="t1000-2000", choices=["t1000-2000", "t150-300"])
    a = ap.parse_args()
    S.apply()
    FF.apply()
    fig, axes = plt.subplots(1, 2, figsize=(S.COL2, 3.6))
    num = draw_cd(axes, a.win, a.zeta)
    h = [Line2D([], [], color=S.INK, lw=2.0, marker="o", ms=3.4, label="PDE simulation")]
    h += [Line2D([], [], **STYLE[v]) for v in ARMS]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=FF.LEGEND)
    fig.tight_layout(w_pad=1.2)
    name = "mb_active_pairwise_cd_t2000" if a.win == "t1000-2000" else f"mb_active_pairwise_cd_{a.win}"
    S.save(fig, a.outdir, name)
    fn = os.path.join(a.outdir, "figure_numbers.json")
    allnum = json.load(open(fn)) if os.path.exists(fn) else {}
    allnum[f"active_pw_cd_{a.win}"] = num
    with open(fn, "w") as f:
        json.dump(allnum, f, indent=1)
    print(json.dumps(num, indent=1))


if __name__ == "__main__":
    main()
