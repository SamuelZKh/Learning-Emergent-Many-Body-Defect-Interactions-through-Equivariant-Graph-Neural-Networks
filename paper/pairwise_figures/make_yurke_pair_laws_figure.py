#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_yurke_pair_laws_figure.py
#
# Pipeline stage : 6 Figures
# Paper use      : Fig. mb_yurke_pair_laws (App. XY model controls)
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Yurke XY: the two-body (pair) interaction of the models against the Coulomb law.

  mb_yurke_pair_laws  (a) opposite charges (attraction), |F(r)| log-log;
                      (b) like charges (repulsion), |F(r)| log-log.
  Curves:
    two-body GNN b0       lone-pair table, mean of 2 copies (line with markers)
    pair-kernel fit       one central law per charge pair (pooled over the 6 spacing bands)
                          with frame weights (the weights of the b0 trainer); scatter,
                          40 log-spaced nodes (the SE is in weighting.npz, not drawn)
    Coulomb A / r         A = 0.0537 l.u.^2/iteration, one amplitude fitted to the field data
                          at t = 10^3-10^4 (scratch/xy_yurke/sims/prep.json)
  The charge pairs + <- - and - <- + (and + <- +, - <- -) are averaged (charge symmetry).
  Grey span: the b0 cutoff envelope (360-480 l.u.). Cells with the wrong sign are not drawn.
  b0 is drawn from r = 1 lattice spacing: it fades out below r = 1 (edge_lowr = 1).
  Axis labels: r in lattice spacings; F(r) = |F| in lattice spacings per iteration (the panel
  title gives the sign: attraction or repulsion).

Reads results/tb_fit_gap/yurke/yurke_compare.npz and weighting/weighting.npz
(scripts/tb_fit_gap/yurke_compare.py, yurke_weighting.py). Units: lattice units (l.u.) and
l.u./iteration, mu = 1. Numbers -> figure_numbers.json (keys yurkepair_*).

  srun -p standard -N1 -c 4 --mem=8G -t 00:20:00 python3 paper/pairwise_figures/make_yurke_pair_laws_figure.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import fig_fonts as FF                                   # noqa: E402
import pre_style as S                                    # noqa: E402
import matplotlib                                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402

SRC = os.path.join(ROOT, "results", "tb_fit_gap", "yurke")
SMALL = FF.LEGEND - 2
ENV0, RCUT = 360.0, 480.0
PAIRS = {"opp": ((0, 1), (1, 0)), "like": ((0, 0), (1, 1))}
SIGN = {"opp": -1.0, "like": 1.0}                        # attraction / repulsion plotted > 0


def sym(X):
    return {k: 0.5 * (X[..., a[0], a[1], :] + X[..., b[0], b[1], :]) for k, (a, b) in PAIRS.items()}


def sym_se(X):
    return {k: 0.5 * np.sqrt(X[..., a[0], a[1], :] ** 2 + X[..., b[0], b[1], :] ** 2)
            for k, (a, b) in PAIRS.items()}


def pos(y):
    return np.where(y > 0, y, np.nan)


def main():
    S.apply()
    FF.apply()
    d = np.load(os.path.join(SRC, "yurke_compare.npz"))
    wz = np.load(os.path.join(SRC, "weighting", "weighting.npz"))
    r = d["nodes"]
    Fb = sym(d["F_b0"])                                  # (copies, K)
    Wf, SEf = sym(wz["W_frames"]), sym_se(wz["SE_frames"])
    A = float(d["coulomb_A"])
    ks = np.unique(np.round(np.geomspace(1, len(r) - 1, 40)).astype(int))     # fit scatter points
    km = np.unique(np.round(np.geomspace(1, len(r) - 1, 18)).astype(int))     # b0 markers

    fig, axs = plt.subplots(1, 2, figsize=(S.COL2, S.COL2 * 0.48))
    nums = {}
    for ax, k, title, lab in ((axs[0], "opp", "opposite charges: attraction", "(a)"),
                              (axs[1], "like", "like charges: repulsion", "(b)")):
        s = SIGN[k]
        ax.axvspan(ENV0, RCUT, color=S.MUTED, alpha=0.15, lw=0)
        ax.plot(r, A / r, color=S.MUTED, lw=1.3, ls=":", zorder=2)
        yf = s * Wf[k]
        ax.scatter(r[ks], pos(yf[ks]), s=18, marker="s", color=S.AQUA, edgecolors="none", zorder=4)
        yb = s * Fb[k]
        i0 = int(np.argmax(r >= 1.0))                    # b0 from r = 1 (no edge-floor drop)
        ax.plot(r[i0:], pos(yb.mean(0)[i0:]), color=S.INK, lw=1.6, marker="o", ms=4,
                markevery=[int(j - i0) for j in km if j >= i0], zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.9, RCUT)
        ax.set_ylim(1e-5, 0.5)
        ax.set_xlabel(r"$r$ (lattice spacing)")
        ax.set_ylabel(r"$F(r)$")
        ax.set_title(title)
        FF.panel_label(ax, lab, x=-0.2)
        ref = {}
        for x in (2.0, 8.0, 32.0, 128.0):
            i = int(np.argmin(np.abs(r - x)))
            ref[f"{x:g}"] = dict(b0=float(s * Fb[k].mean(0)[i]), fit_frames=float(s * Wf[k][i]),
                                 fit_frames_se=float(SEf[k][i]), coulomb=float(A / r[i]))
        nums[k] = ref
    handles = [Line2D([], [], color=S.INK, lw=1.6, marker="o", ms=4, label="two-body GNN"),
               Line2D([], [], color=S.AQUA, ls="", marker="s", ms=4.5, label="pair-kernel fit"),
               Line2D([], [], color=S.MUTED, lw=1.3, ls=":", label="Coulomb")]
    fig.legend(handles=handles, ncol=3, frameon=False, fontsize=SMALL, loc="upper center",
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    S.save(fig, HERE, "mb_yurke_pair_laws")
    fn = os.path.join(HERE, "figure_numbers.json")
    allnums = json.load(open(fn)) if os.path.exists(fn) else {}
    for key in [x for x in allnums if x.startswith("yurkepair_")]:
        del allnums[key]
    allnums["yurkepair_F_at_r"] = nums
    allnums["yurkepair_coulomb_A"] = A
    json.dump(allnums, open(fn, "w"), indent=1)
    print("numbers -> figure_numbers.json (yurkepair_*)")


if __name__ == "__main__":
    main()
