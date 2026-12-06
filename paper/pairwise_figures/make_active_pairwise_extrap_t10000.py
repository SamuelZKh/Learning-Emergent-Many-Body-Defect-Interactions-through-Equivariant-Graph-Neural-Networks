#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_active_pairwise_extrap_t10000.py
#
# Pipeline stage : 6 Figures
# Paper use      : Extrapolation figure to t = 10^4 (stage of
#                  submit_gr_t10000_post)
# Run by         : slurm/submit_gr_t10000_post.slurm
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""mb_active_pairwise_extrap with all 13 zeta to t = 10^4 and g(r) at t = 2000/5000/10000.

Same layout and drawing code as make_active_pairwise_extrap.py. Only the data
sources change (2026-11-26 runs, seeds 1-3 at every zeta):
  PDE    results/capacity_test/pde_gr_t10000   (scripts/capacity_test/pde_gr_t10000.py,
         from scratch/conc_dx01_t10000, a frame every 3 time units)
  models results/capacity_test/sims_gr_t10000  (scripts/capacity_test/resim_gr_t10000.py)
  (a, b)  N(t), phi(t) at zeta = 30; inset of (b): phi(t = 10^4) at all 13 zeta
  (c, d)  g(r) at zeta = 30 over the window; insets: RMSE against zeta (13)
          windows t1000-2000 (t = 2000), t2500-5000 (t = 5000), t5000-10000 (t = 10^4)

  -> mb_active_pairwise_extrap_t{2000,5000,10000}.{pdf,png};
     numbers under "active_pw_extrap13_<win>" in figure_numbers.json
  srun -p standard -N1 -c 4 --mem=8G -t 00:30:00 python3 paper/pairwise_figures/make_active_pairwise_extrap_t10000.py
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
import make_active_pairwise_long_ab as AB                # noqa: E402
import make_active_pairwise_cd_t2000 as CD               # noqa: E402
import make_active_long_nt_figure as LF                  # noqa: E402

S, plt, Line2D, ARMS, STYLE = AB.S, AB.plt, AB.Line2D, AB.ARMS, AB.STYLE
CM = CD.CM
PDE = os.path.join(ROOT, "results", "capacity_test", "pde_gr_t10000")
SIMS = os.path.join(ROOT, "results", "capacity_test", "sims_gr_t10000")
SEEDS = (1, 2, 3)
N_COPIES = 3
WINS = {"t1000-2000": "t2000", "t2500-5000": "t5000", "t5000-10000": "t10000"}


def _pde(z, s):
    return np.load(os.path.join(PDE, f"zeta{z:g}_seed_{s}.npz"))


def _sim(v, k, z, s):
    return np.load(os.path.join(SIMS, v, f"copy_{k}", f"zeta{z:g}_seed_{s}.npz"))


def pde_counts(z):
    """(seeds, frames, 3) and t of the PDE frames with t >= T0 (as LF.pde_counts)."""
    ds = [_pde(z, s) for s in SEEDS]
    t = ds[0]["t"]
    for d in ds[1:]:
        if not np.array_equal(d["t"], t):
            raise ValueError(f"frame grid differs for zeta {z}")
    m = t >= LF.T0 - 1e-9
    return t[m], np.stack([d["counts_data"][m] for d in ds])


def sim_counts(v, mm, z):
    """(copies*seeds, steps, 3) and t of one arm (as LF.sim_counts; mm is 'trained')."""
    ds = [_sim(v, k, z, s) for k in range(N_COPIES) for s in SEEDS]
    n = min(len(d["t"]) for d in ds)
    return ds[0]["t"][:n], np.stack([d["counts_sim"][:n] for d in ds]), len(ds)


def load_gr(v, win):
    """As CD.load: [copy] -> {zeta: dict(gs_h, gs_idl, gd_h, gd_idl (seeds, 6, nb), edges)}."""
    out = []
    for k in range(N_COPIES):
        g = {}
        for z in CM.ZETAS:
            ds = [_sim(v, k, z, s) for s in SEEDS]
            pd_ = [_pde(z, s) for s in SEEDS]
            wi = [str(w) for w in ds[0]["win_names"]].index(win)
            wd = [str(w) for w in pd_[0]["win_names"]].index(win)
            if not np.array_equal(ds[0]["edges"], pd_[0]["edges"]):
                raise ValueError("g(r) bins differ between model and PDE files")
            e = dict(edges=np.asarray(ds[0]["edges"]))
            for key in ("h", "idl"):
                e[f"gs_{key}"] = np.stack([d[f"gs_{key}"][wi] for d in ds])
                e[f"gd_{key}"] = np.stack([d[f"gd_{key}"][wd] for d in pd_])
            g[z] = e
        out.append(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=HERE)
    ap.add_argument("--wins", nargs="+", default=list(WINS), choices=list(WINS))
    ap.add_argument("--zeta", type=float, default=30.0)
    a = ap.parse_args()
    LF.ZETAS = tuple(CM.ZETAS)
    LF.pde_counts, LF.sim_counts = pde_counts, sim_counts
    CD.load = load_gr
    S.apply()
    FF.apply()
    fn = os.path.join(a.outdir, "figure_numbers.json")
    allnum = json.load(open(fn)) if os.path.exists(fn) else {}
    for win in a.wins:
        fig, axes = plt.subplots(2, 2, figsize=(S.COL2, 6.6))
        nab = AB.draw_ab(axes[0])
        ncd = CD.draw_cd(axes[1], win, a.zeta)
        for ax in axes[1]:                       # CD sets inset ticks every 0.3: too dense past ~1
            ins = ax.child_axes[-1]
            top = ins.get_ylim()[1]
            step = next(x for x in (0.3, 0.5, 1.0, 2.0) if top / x <= 4)
            tk = np.round(np.arange(0, top + 1e-9, step), 2)
            ins.set_yticks(tk)
            ins.set_yticklabels([""] + [f"{x:g}" for x in tk[1:]])
        h = [Line2D([], [], color=S.INK, lw=2.0, marker="o", ms=3.4, label="PDE simulation")]
        h += [Line2D([], [], **STYLE[v]) for v in ARMS]
        fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=FF.LEGEND)
        fig.tight_layout(h_pad=1.2, w_pad=1.2)
        S.save(fig, a.outdir, f"mb_active_pairwise_extrap_{WINS[win]}")
        plt.close(fig)
        allnum[f"active_pw_extrap13_{win}"] = dict(ab=nab, cd=ncd, seeds=list(SEEDS),
                                                   n_copies=N_COPIES)
        print(f"{win}: median RMSE opp/like "
              + ", ".join(f"{v} {ncd[f'median_rmse_opp_{v}']:.3f}/{ncd[f'median_rmse_like_{v}']:.3f}"
                          for v in ARMS), flush=True)
    with open(fn, "w") as f:
        json.dump(allnum, f, indent=1)


if __name__ == "__main__":
    main()
