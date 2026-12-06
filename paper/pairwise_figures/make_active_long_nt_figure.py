#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_active_long_nt_figure.py
#
# Pipeline stage : 6 Figures
# Paper use      : Long N(t) loaders (helper of Fig. active fluid)
# Imported by    :
#                  paper/pairwise_figures/make_active_pairwise_extrap_t10000.py,
#                  paper/pairwise_figures/make_active_pairwise_long_ab.py,
#                  paper/pairwise_figures/make_active_pairwise_retrain.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""N(t) to t = 10000 of the mb_active_pairwise models (extrapolation test).

The OLD checkpoints (full GNN c and pair law TB-8k, 3 copies each, trained on
t = 35.4-299.7) run from the t = 35.4 PDE frame to t = 10000
(scripts/capacity_test/resim_long.py, results/capacity_test/sims_long). PDE
reference: scratch/conc_dx01_t10000 (zeta 10/30/50, 5 seeds, a frame every 3
time units). Solid = the trained mobility mu_s(t) = (t/100)^-p continued,
dashed = mu_s held at its t = 299.7 value. Grey band = seed range of the PDE;
light box = the training window t <= 300.

  -> mb_active_pairwise_Nt_t10000.{pdf,png}; numbers under "active_pw_long"
     in figure_numbers.json.
  srun -p standard -N1 -c 4 --mem=8G -t 00:30:00 python3 paper/pairwise_figures/make_active_long_nt_figure.py
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fig_fonts as FF                                   # noqa: E402
import make_active_pairwise_figure as AP                 # noqa: E402  (style, band, logt_axis)

S, plt = AP.S, AP.plt
ARMS, STYLE, nolab, band = AP.ARMS, AP.STYLE, AP.nolab, AP.band
ZETAS = (10.0, 30.0, 50.0)
SEEDS = (1, 2, 3, 4, 5)
MU_MODES = {"trained": "-", "clamp300": "--"}
SIMS_LONG = os.path.join(ROOT, "results", "capacity_test", "sims_long")
PDE_ROOT = os.path.join(ROOT, "scratch", "conc_dx01_t10000")
TYPES = {"out_aster": 0, "in_aster": 1, "saddle": 2}
T0, T_TRAIN, T_END = 35.4, 299.7, 9999.0
FIT = (1000.0, 9999.0)


def pde_counts(z):
    """(seeds, frames, 3) species counts and t of the PDE frames with t >= T0."""
    out, t_ref = [], None
    for s in SEEDS:
        f = os.path.join(PDE_ROOT, f"job_{z:.1f}", "workflow_outputs", f"seed_{s}", "defects.csv")
        d = pd.read_csv(f, usecols=["frame", "type"])
        d["sp"] = d["type"].map(TYPES)
        c = d.groupby(["frame", "sp"]).size().unstack(fill_value=0).reindex(columns=[0, 1, 2],
                                                                           fill_value=0)
        c = c[c.index * 1e-3 >= T0 - 1e-9]
        t = c.index.to_numpy() * 1e-3
        if t_ref is None:
            t_ref = t
        elif not np.array_equal(t, t_ref):
            raise ValueError(f"frame grid differs for zeta {z} seed {s}")
        out.append(c.to_numpy(float))
    return t_ref, np.stack(out)


def sim_counts(v, mm, z):
    """(copies*seeds, steps, 3) and t of the long rollouts of one arm."""
    fs = sorted(glob.glob(os.path.join(SIMS_LONG, v, "copy_*", f"noiseon_{mm}",
                                       f"zeta{z:g}_seed_*.npz")))
    if not fs:
        return None, None, 0
    ds = [np.load(f) for f in fs]
    n = min(len(d["t"]) for d in ds)
    return ds[0]["t"][:n], np.stack([d["counts_sim"][:n] for d in ds]), len(fs)


def slope(t, n, lo, hi):
    m = (t >= lo) & (t <= hi) & (n > 0)
    return float(-np.polyfit(np.log(t[m]), np.log(n[m]), 1)[0]) if m.sum() > 3 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=HERE)
    a = ap.parse_args()
    fig, grid = plt.subplots(2, 3, figsize=(S.COL2, 4.3), sharex=True, sharey="row",
                             gridspec_kw=dict(height_ratios=[2.0, 1.0], hspace=0.08, wspace=0.08))
    axes, rax = grid[0], grid[1]
    numbers = {}
    for j, (ax, z) in enumerate(zip(axes, ZETAS)):
        td, cd = pde_counts(z)
        Nd_s = cd.sum(-1)
        Nd = Nd_s.mean(0)
        ax.axvspan(T0, T_TRAIN, color=S.lighten(S.MUTED, 0.15), alpha=0.35, lw=0, zorder=-1)
        band(ax, td, Nd_s)
        idx = AP.log_idx(td, 25)
        ax.plot(td[idx], Nd[idx], "o", ms=3.0, color=S.INK, zorder=5)
        num = dict(zeta=z, N_data={f"{x:g}": float(np.interp(x, td, Nd)) for x in (300, 2000, 9999)},
                   a_data=slope(td, Nd, *FIT), n_seeds_data=len(SEEDS))
        ins = rax[j]
        ins.axhline(1.0, color=S.INK, lw=0.9)
        ins.axvspan(T0, T_TRAIN, color=S.lighten(S.MUTED, 0.15), alpha=0.35, lw=0)
        for v in ARMS:
            for mm, ls in MU_MODES.items():
                ts, cs, nrun = sim_counts(v, mm, z)
                if ts is None:
                    continue
                Ns = cs.sum(-1).mean(0)
                st = nolab(STYLE[v])
                st["ls"] = ls
                ax.plot(ts, Ns, **st)
                r = np.interp(td, ts, Ns) / Nd            # ratio on the PDE frames
                st2 = dict(st)
                st2["lw"] *= 0.8
                ins.plot(td, r, **st2)
                num[f"{v}_{mm}"] = dict(
                    n_runs=int(nrun),
                    ratio={f"{x:g}": float(np.interp(x, td, r)) for x in (300, 2000, 9999)},
                    a=slope(ts, Ns, *FIT))
        AP.logt_axis(ax, np.array([T0, T_END]), [100, 1000, 10000])
        ax.tick_params(labelbottom=False)
        ax.set_yscale("log")
        ax.set_ylim(8, 2e3)
        if j == 0:
            ax.set_ylabel(r"$N$")
        ax.set_title(rf"$\zeta={z:g}$", fontsize=FF.INSET_LABEL + 1)
        FF.panel_label(ax, f"({'abc'[j]})")
        AP.logt_axis(ins, np.array([T0, T_END]), [100, 1000, 10000])
        ins.set_xticklabels(["$10^2$", "$10^3$", "$10^4$"])
        ins.set_xlabel(r"$t$")
        ins.set_yscale("log")
        ins.set_ylim(0.5, 5.0)
        ins.set_yticks([0.5, 1, 2, 4])
        ins.set_yticklabels(["0.5", "1", "2", "4"])
        ins.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        if j == 0:
            ins.set_ylabel(r"$N/N_{\rm data}$")
        numbers[f"zeta{z:g}"] = num
    handles = [plt.Line2D([], [], **{k: STYLE[v][k] for k in ("color", "lw")}, label=STYLE[v]["label"])
               for v in ARMS]
    handles += [plt.Line2D([], [], color=S.INK, ls="-", lw=1.2, label=r"$\mu(t)$ as trained"),
                plt.Line2D([], [], color=S.INK, ls="--", lw=1.2, label=r"$\mu$ held at $t=300$"),
                plt.Line2D([], [], color=S.INK, marker="o", ls="none", ms=3.0, label="PDE")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=FF.INSET_LABEL, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.93, bottom=0.21)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.outdir, f"mb_active_pairwise_Nt_t10000.{ext}"),
                    dpi=300, bbox_inches="tight")
    fn = os.path.join(a.outdir, "figure_numbers.json")
    allnum = json.load(open(fn)) if os.path.exists(fn) else {}
    allnum["active_pw_long"] = dict(fit_window=list(FIT), t_train_end=T_TRAIN, **numbers)
    with open(fn, "w") as f:
        json.dump(allnum, f, indent=1)
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
