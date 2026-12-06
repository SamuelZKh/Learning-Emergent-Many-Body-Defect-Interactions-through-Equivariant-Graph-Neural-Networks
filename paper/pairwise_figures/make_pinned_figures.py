#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_pinned_figures.py
#
# Pipeline stage : 6 Figures
# Paper use      : Fig. mb_pinned (App. Pinned defects)
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Figures for Appendix app:pinned (2026-11-22).

  mb_pinned.pdf  THE APPENDIX FIGURE (one figure, two panels; main() makes only this one)
      (a) isolated pair: F/F(0) of the saddle against zeta * c_local, all converged families (L = 64);
          d = 5 at dx 0.5 / 0.25 / 0.1 highlighted; band = sign change for d <= 5
      (b) real frames: <F(s) - F(1)> / F_C for saddle and in-aster, zeta = 10 / 20 / 50 (514 pairs)

  Older three-panel drafts (fig_pair, fig_cin; not called by main):

  mb_pinned_pair.pdf  isolated pinned in-aster/saddle pair (full PDE, c evolves)
      (a) F/F(0) of the saddle against zeta at d = 5 PDE: dx 0.5 / 0.25 / 0.1, and the other d (dx 0.5)
      (b) the same against zeta * c_local (all converged families, L = 64)
      (c) excess repulsion [F(0) - F(zeta)] over the wall tension 8K/lambda_h (full and frozen c)
  mb_pde_cin.pdf      the c_in test in the PDE on real frames vs the networks (same 514 pairs)
      (a) PDE: <F(s) - F(1)> / F_C for saddle and in-aster, zeta = 10 / 20 / 50
      (b) networks: <u(s) - u(1)> / <v(1)> for saddle and in-aster (six full copies; band = copy range)
      (c) share of the saddle winding in the 90-degree sector that faces away from the aster

Sources: scratch/pinned_pair/analysis/results.csv, scratch/pinned_pair/force_note/analysis/t4_table.csv,
results/mechanism_tests/T1_pde_cin/pairs_summary/t1.npz, results/manybody_physics/E_trend/c_response/local_dense/.
Run on a compute node:  srun -p standard -t 00:10:00 --mem=4G python3 paper/pairwise_figures/make_pinned_figures.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import pre_style as S                                         # noqa: E402
import matplotlib.pyplot as plt                               # noqa: E402

K = 2.5
RES = os.path.join(ROOT, "scratch", "pinned_pair", "analysis", "results.csv")
T4 = os.path.join(ROOT, "scratch", "pinned_pair", "force_note", "analysis", "t4_table.csv")
T1 = os.path.join(ROOT, "results", "mechanism_tests", "T1_pde_cin", "pairs_summary", "t1.npz")
NET = os.path.join(ROOT, "results", "manybody_physics", "E_trend", "c_response", "local_dense",
                   "c_response_local_dense.npz")
ZCOL = None


def pinned_families():
    df = pd.read_csv(RES)
    df = df[(df.status == "converged") & (df.Ta == 0) & (df.protocol == "drained") & (df.pin_mode == "phase")
            & (df.rpin == 0.5) & (np.isclose(df.L, 64.0))]
    df = df[((df.dx == 0.1) & (df.dt == 0.0005)) | ((df.dx > 0.1) & (df.dt == 0.001))]
    return df


def fig_pair():
    df = pinned_families()
    fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.35))
    # (a) zeta axis
    ax = axs[0]
    d5 = df[(df.d_cells == 10) & (df.clocal0 == 5)]
    for dx, mk, col in ((0.5, "o", S.ORANGE), (0.25, "s", S.VIOLET), (0.1, "^", S.INK)):
        g = d5[d5.dx == dx].sort_values("zeta")
        ax.plot(g.zeta, g.r_Fb_s_x, marker=mk, ms=3.6, lw=1.0, color=col, mfc="white" if dx != 0.5 else col,
                label=rf"$d=5$, $\Delta x={dx:g}$")
    dcols = dict(zip((5, 7, 15, 20), S.ramp(S.BLUE_RAMP, 4, 0.1, 0.9)))
    for dc, col in dcols.items():
        g = df[(df.d_cells == dc) & (df.clocal0 == 5) & (df.dx == 0.5)].sort_values("zeta")
        ax.plot(g.zeta, g.r_Fb_s_x, lw=0.9, color=col, marker=".", ms=3, label=rf"$d={dc / 2:g}$")
    ax.axhline(0, color=S.MUTED, lw=0.6)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 55)
    ax.set_xlabel(r"$\zeta$")
    ax.set_ylabel(r"$F_\mathrm{sad}/F_\mathrm{sad}(\zeta{=}0)$")
    ax.legend(fontsize=6.3, frameon=False, loc="lower left", ncol=1, handlelength=1.6)
    S.panel_label(ax, "(a)")
    # (b) collapse on zeta c_local
    ax = axs[1]
    for (dx, N, dc, c0), g in df.groupby(["dx", "N", "d_cells", "clocal0"]):
        g = g[g.zeta > 0].sort_values("zeta")
        col = dcols.get(int(dc), S.ORANGE) if dc != 10 else S.ORANGE
        ax.plot(g.zeta * g.c_local_a, g.r_Fb_s_x, lw=0.8, color=col, marker=".", ms=2.5, alpha=0.85)
    ax.axvspan(3.4, 4.0, color=S.lighten(S.RED, 0.7), lw=0, zorder=0)
    ax.axhline(0, color=S.MUTED, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\zeta\,c_\mathrm{local}$")
    ax.set_ylabel(r"$F_\mathrm{sad}/F_\mathrm{sad}(\zeta{=}0)$")
    ax.text(0.97, 0.95, r"$d=5$: orange" "\n" r"$d=2.5$–$10$: blues", transform=ax.transAxes, ha="right",
            va="top", fontsize=6.5, color=S.INK2)
    S.panel_label(ax, "(b)")
    # (c) wall tension
    ax = axs[2]
    t4 = pd.read_csv(T4)
    t4 = t4[(t4.zeta > 0) & np.isfinite(t4.tension) & (t4.tension > 0)]
    for fam, ls, mk in (("full_up", "-", "o"), ("frozen", "--", "s")):
        for (dc, c0), g in t4[t4.family == fam].groupby(["d_cells", "clocal0"]):
            if (dc, c0) not in ((10.0, 5.0), (20.0, 5.0), (10.0, 12.0)):
                continue
            g = g.sort_values("zeta")
            col = {(10.0, 5.0): S.ORANGE, (20.0, 5.0): S.BLUE, (10.0, 12.0): S.AQUA}[(dc, c0)]
            ax.plot(g.zeta, (g.F_s - g.F_zeta0) / g.tension, ls=ls, marker=mk, ms=3, lw=1.0, color=col,
                    mfc=col if fam == "full_up" else "white",
                    label=(rf"$d={dc / 2:g}$, $c_0={c0:g}$" if fam == "full_up" else None))
    ax.axhline(1, color=S.MUTED, lw=0.6)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.15)
    ax.set_xlabel(r"$\zeta$")
    ax.set_ylabel(r"excess repulsion $/\,(8K/\lambda_h)$")
    ax.legend(fontsize=6.3, frameon=False, loc="lower right", title="solid: full; dashed: frozen $c$",
              title_fontsize=6.3)
    S.panel_label(ax, "(c)")
    fig.tight_layout(w_pad=0.8)
    S.save(fig, HERE, "mb_pinned_pair")


def boot_mean(x, frame, rng, B=1000):
    """Mean over pairs and its 1-sigma frame-bootstrap error (x: pair x s)."""
    uf = np.unique(frame)
    by = {f: np.flatnonzero(frame == f) for f in uf}
    bs = [np.nanmean(x[np.concatenate([by[f] for f in rng.choice(uf, len(uf))])], 0) for _ in range(B)]
    return np.nanmean(x, 0), np.std(bs, 0)


def fig_cin():
    d = np.load(T1)
    net = np.load(NET)
    scl, zetas, pid, fr = d["scl"], d["zetas"], d["pid"], d["frame"]
    sd = net["scl"]
    keep = sd < 1.5
    j1 = int(np.argmin(abs(sd - 1.0)))
    PD = net["PD"][:6][:, pid]                                  # six full copies, the T1 pairs
    cols = S.ramp(S.BLUE_RAMP, 3, 0.25, 0.95)
    rng = np.random.default_rng(20261122)
    fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.35))
    for zi, z in enumerate(zetas):
        c = cols[zi]
        for key, ls, mk in (("F_sad", "--", "X"), ("F_in", "-", "o")):
            D = d[key][:, zi] - d[key][:, zi, 3:4]
            m, e = boot_mean(D, fr, rng)
            axs[0].fill_between(scl, m - e, m + e, color=c, alpha=0.18, lw=0)
            axs[0].plot(scl, m, ls=ls, marker=mk, ms=3.4, color=c, lw=1.1,
                        label=rf"$\zeta={z:g}$" if key == "F_sad" else None)
        v1 = (PD[:, :, zi, j1, 0] + PD[:, :, zi, j1, 1]).mean(1)          # per copy
        for k, ls, mk in ((1, "-", "X"), (0, "--", "o")):
            u = PD[:, :, zi, :, k].mean(1)
            r = (u - u[:, j1:j1 + 1]) / v1[:, None]
            axs[1].fill_between(sd[keep], r.min(0)[keep], r.max(0)[keep], color=c, alpha=0.18, lw=0)
            axs[1].plot(sd[keep], r.mean(0)[keep], ls=ls, marker=mk, ms=3.4, color=c, lw=1.1)
        q = d["q90"][:, zi]
        m, e = boot_mean(q, fr, rng)
        axs[2].fill_between(scl, m - e, m + e, color=c, alpha=0.18, lw=0)
        axs[2].plot(scl, m, marker="o", ms=3.4, color=c, lw=1.1, label=rf"$\zeta={z:g}$")
    axs[2].axhline(0.25, color=S.MUTED, lw=0.6, ls=":")
    axs[2].text(1.4, 0.247, "uniform", fontsize=6.5, color=S.MUTED, va="top", ha="right")
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 0.71, 1, 1.41])
        ax.set_xticklabels(["0.5", "0.71", "1", "1.41"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel(r"$s$")
    for ax in axs[:2]:
        ax.axhline(0, color=S.MUTED, lw=0.6)
    axs[0].set_ylabel(r"$\Delta F/F_C$")
    axs[1].set_ylabel(r"$\Delta u/\langle v(1)\rangle$")
    axs[2].set_ylabel(r"$q_{90}$")
    for ax, t in zip(axs, ("PDE, frozen $c$", "networks", "PDE, winding")):
        ax.text(0.5, 1.025, t, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=S.INK2)
    axs[0].legend(fontsize=6.5, frameon=False, loc="upper right")
    axs[0].text(0.03, 0.04, "solid: in-aster\ndashed: saddle", transform=axs[0].transAxes, fontsize=6.5,
                color=S.INK2)
    for ax, lab in zip(axs, "abc"):
        S.panel_label(ax, f"({lab})")
    fig.tight_layout(w_pad=0.8)
    S.save(fig, HERE, "mb_pde_cin")


def fig_combined():
    """One figure, two panels: (a) isolated pinned pair, (b) the c_in test in the PDE on real frames."""
    df = pinned_families()
    df = df[df.dx == 0.5]                                      # one grid only: no dx comparison
    fig, axs = plt.subplots(1, 2, figsize=(S.COL2, 3.45))
    for a_ in axs:
        a_.set_box_aspect(1)                                   # square panels
    # (a) isolated pair against zeta c_local
    ax = axs[0]
    blues = S.ramp(S.BLUE_RAMP, 4, 0.1, 0.9)
    dcol = dict(zip((5, 7, 15, 20), blues))
    for (dx, N, dc, c0), g in df.groupby(["dx", "N", "d_cells", "clocal0"]):
        if dc == 10 and c0 == 5:
            continue                                           # drawn on top below
        g = g[g.zeta > 0].sort_values("zeta")
        ax.plot(g.zeta * g.c_local_a, g.r_Fb_s_x, lw=0.8, color=dcol.get(int(dc), S.lighten(S.ORANGE, 0.45)),
                marker=".", ms=2.5, alpha=0.9)
    g = df[(df.d_cells == 10) & (df.clocal0 == 5) & (df.zeta > 0)].sort_values("zeta")
    ax.plot(g.zeta * g.c_local_a, g.r_Fb_s_x, lw=1.1, color=S.ORANGE, marker="o", ms=3.4,
            mfc=S.ORANGE, label=r"$d=5$")
    for dc, col in dcol.items():
        ax.plot([], [], lw=0.9, color=col, marker=".", ms=3, label=rf"$d={dc / 2:g}$")
    ax.axvspan(3.4, 4.0, color=S.lighten(S.RED, 0.65), lw=0, zorder=0)
    ax.axhline(0, color=S.MUTED, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\zeta\,c_\mathrm{local}$")
    ax.set_ylabel(r"$F_\mathrm{sad}/F_\mathrm{sad}(\zeta{=}0)$")
    ax.legend(fontsize=9.5, frameon=False, loc="lower left", handlelength=1.6)
    ax.text(0.5, 1.025, "isolated pair", transform=ax.transAxes, ha="center", va="bottom", fontsize=11.5,
            color=S.INK2)
    ax.text(0.0, 1.025, "(a)", transform=ax.transAxes, ha="left", va="bottom", fontsize=14, fontweight="bold")
    # (b) real frames
    ax = axs[1]
    d = np.load(T1)
    scl, zetas, fr = d["scl"], d["zetas"], d["frame"]
    rng = np.random.default_rng(20261122)
    cols = S.ramp(S.BLUE_RAMP, 3, 0.25, 0.95)
    for zi, z in enumerate(zetas):
        for key, ls, mk in (("F_sad", "--", "X"), ("F_in", "-", "o")):
            D = d[key][:, zi] - d[key][:, zi, 3:4]
            m, e = boot_mean(D, fr, rng)
            ax.fill_between(scl, m - e, m + e, color=cols[zi], alpha=0.2, lw=0)
            ax.plot(scl, m, ls=ls, marker=mk, ms=3.6, color=cols[zi], lw=1.1,
                    label=rf"$\zeta={z:g}$" if key == "F_sad" else None)
    ax.axhline(0, color=S.MUTED, lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 0.71, 1, 1.41])
    ax.set_xticklabels(["0.5", "0.71", "1", "1.41"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(r"$s$  ($c_\mathrm{in}\to s\,c_\mathrm{in}$)")
    ax.set_ylabel(r"$\langle F(s)-F(1)\rangle/F_C$")
    ax.legend(fontsize=10, frameon=False, loc="upper right")
    ax.text(0.03, 0.04, "solid: in-aster\ndashed: saddle", transform=ax.transAxes, fontsize=9.5, color=S.INK2)
    ax.text(0.5, 1.025, "real frames, frozen $c$", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=11.5, color=S.INK2)
    ax.text(0.0, 1.025, "(b)", transform=ax.transAxes, ha="left", va="bottom", fontsize=14, fontweight="bold")
    fig.tight_layout(w_pad=2.5)
    S.save(fig, HERE, "mb_pinned")


if __name__ == "__main__":
    S.apply()
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 13, "axes.labelsize": 14.5, "xtick.labelsize": 13,
                         "ytick.labelsize": 13, "legend.fontsize": 10})   # larger text for mb_pinned
    print(S.report_font())
    fig_combined()
    print("written mb_pinned.pdf")
