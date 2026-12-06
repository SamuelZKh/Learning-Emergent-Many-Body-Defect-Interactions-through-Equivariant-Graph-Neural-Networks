#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_yurke_pairwise_figure.py
#
# Pipeline stage : 6 Figures
# Paper use      : Fig. XY control (mb_yurke_pairwise_t2e5_rho)
# Run by         : slurm/submit_ypw_t2e5.slurm
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Report figure of the Yurke pairwise test (passive XY control) for
results/many_body_report/many_body_report.tex, in the PR style of
scripts/pre_style.py. Pair laws are orange and the full GNN is blue, as in the
active-model figures of scripts/capacity_test/make_report_figures.py.

Reads only finished outputs (the noise-on sims of sims_01 and the v1 field
frames), with the loaders of metrics.py; recomputes nothing that enters a verdict.

Copy of scripts/yurke_pairwise/make_report_figures.py for
paper/pairwise_figures. The loaders stay in scripts/yurke_pairwise. The figure
goes to this folder.

  srun -p standard -N1 -c 4 -t 00:30:00 python3 paper/pairwise_figures/make_yurke_pairwise_figure.py
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig_fonts as FF                                 # noqa: E402  (font sizes of this folder)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts", "yurke_pairwise"))
import common as CM                                  # noqa: E402  (yurke_pairwise/common.py)
import metrics as YM                                   # noqa: E402  (loaders, g on x = r sqrt(N)/L)

AY, S, plt = YM.AY, YM.S, YM.plt
from matplotlib.lines import Line2D                    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUTDIR = HERE
# The figure does not show the arm brho (pair law x mu(rho)). Table tab:yurke_pw keeps it.
ARMS = ("c", "b0", "bt")
STYLE = {
    "c": dict(color=S.BLUE, ls="-", lw=1.6, label="full GNN"),
    "b0": dict(color=S.ORANGE, ls="-", lw=1.6, label=r"pair law, $\mu=1$"),
    "bt": dict(color=S.AQUA, ls="--", lw=1.3, label=r"pair law $\times\,\mu(t)$"),
}
# Yurke Eq. 14 in panel (b). The caption gives the expression and the fitted values.
ANALYTIC = dict(color=S.VIOLET, lw=1.8, zorder=6)


def use_physical_r(r_max, r_bin):
    """Panels (c, d): replace the scaled distance x = r sqrt(N)/L of metrics.py
    by the distance r in lattice units (r_max and r_bin are in lattice units).
    The loaders of metrics.py call the
    module globals g_hist and X_EDGES, so this function replaces both.
    Normalisation per frame: ideal gas of the same pair count in the box L^2.
    Only bins with r_hi <= L/2 count."""
    edges = np.arange(0.0, r_max + 0.5 * r_bin, r_bin)
    nb = len(edges) - 1
    shell = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2) / CM.L ** 2
    valid = (edges[1:] <= CM.L / 2.0).astype(float)

    def g_hist_r(pos, q, L=CM.L):
        n = len(q)
        z = np.zeros(nb)
        if n < 2:
            return z, z, z, z
        iu, ju = np.triu_indices(n, 1)
        d = pos[ju] - pos[iu]
        d -= L * np.round(d / L)
        k = np.floor(np.hypot(d[:, 0], d[:, 1]) / r_bin).astype(int)
        m = k < nb
        opp = q[iu] != q[ju]
        h_o = np.bincount(k[m & opp], minlength=nb)[:nb].astype(float)
        h_l = np.bincount(k[m & ~opp], minlength=nb)[:nb].astype(float)
        npl, nmi = int((q == 1).sum()), int((q == -1).sum())
        i_o = npl * nmi * shell
        i_l = (npl * (npl - 1) / 2 + nmi * (nmi - 1) / 2) * shell
        return h_o * valid, i_o * valid, h_l * valid, i_l * valid

    YM.X_EDGES = edges
    YM.g_hist = g_hist_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--name", default="mb_yurke_pairwise")
    ap.add_argument("--tmax", type=float, default=1e5, help="right edge of the t axis (iterations)")
    ap.add_argument("--dt", type=float, default=0.0,
                    help="panel (a): if > 0, show physical time t = iterations x dt "
                         "(XY field dt = 0.05); 0 keeps the axis in iterations")
    ap.add_argument("--nmax_b", type=float, default=5e3,
                    help="panel (b): show only N <= nmax_b. This removes the early "
                         "transient (the sharp rise at large N).")
    ap.add_argument("--pair_name", default="pair law",
                    help='legend name of the arms b0 and bt (for example "two-body network")')
    ap.add_argument("--r_physical", action="store_true",
                    help="panels (c, d): g against r in lattice units, not x = r sqrt(N)/L")
    ap.add_argument("--r_max", type=float, default=300.0, help="with --r_physical: right edge of r")
    ap.add_argument("--r_bin", type=float, default=10.0, help="with --r_physical: bin width of r")
    ap.add_argument("--r_unit", type=float, default=1.0,
                    help="with --r_physical: lattice spacings per length unit of the r axis. "
                         "10 gives the PDE convention (one length unit = 10 grid spacings, dx = 0.1). "
                         "r_max and r_bin are then in these units.")
    ap.add_argument("--density", action="store_true",
                    help="(2026-11-29) panels (a, b): defect density rho = N / L^2 with L = CM.L "
                         "(lattice units) in place of N; (b) shows -drho/dt / rho^2 = L^2 (-dN/dt / N^2)")
    a = ap.parse_args()
    A2 = float(CM.L) ** 2 if a.density else 1.0     # --density: rho = N / A2
    if a.r_physical:
        use_physical_r(a.r_max * a.r_unit, a.r_bin * a.r_unit)
    STYLE["b0"]["label"] = rf"{a.pair_name}, $\mu=1$"
    STYLE["bt"]["label"] = rf"{a.pair_name} $\times\,\mu(t)$"
    S.apply()
    S.report_font()
    FF.apply()
    t = np.load(os.path.join(YM.SIMS, "c_noiseon", f"seed_{CM.TEST_SEEDS[0]}.npz"))["t"]
    cnt_f, g_f = YM.load_field(t)
    arms = {}
    for arm in ARMS:
        r = YM.load_arm(f"{arm}_noiseon")
        if r is None:
            raise SystemExit(f"missing sims {arm}_noiseon")
        arms[arm] = r
    Nf = cnt_f.mean(0)

    fig, axes = plt.subplots(2, 2, figsize=(S.COL2, 6.6))
    for ax in axes.flat:
        ax.set_box_aspect(1)                           # square panels
    # (a) mean count N(t) of each model and of the field. The grey band is the
    # 16-84% range of the field seeds. The field dots are at 30 log-spaced times.
    ax = axes[0, 0]
    lo, hi = np.percentile(cnt_f, [16, 84], axis=0)
    ta = t * a.dt if a.dt > 0 else t                 # panel (a) time axis
    ax.fill_between(ta, lo / A2, hi / A2, color=S.lighten(S.MUTED, 0.3), lw=0, zorder=0)
    for arm in ARMS:
        ax.plot(ta, arms[arm][1].mean(0) / A2, **{k: v for k, v in STYLE[arm].items() if k != "label"})
    tg = np.geomspace(max(t[t > 0].min(), 1e2), t.max(), 30)
    idx = np.unique(np.clip(np.searchsorted(t, tg), 0, len(t) - 1))
    ax.plot(ta[idx], Nf[idx] / A2, "o", ms=3.4, color=S.INK, zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    tsc = a.dt if a.dt > 0 else 1.0
    ax.set_xlim(1e2 * tsc, a.tmax * tsc)
    ax.set_ylim(10 / A2, 1e5 / A2)                     # free space for the inset
    ax.set_xlabel(r"$t$" if a.dt > 0 else r"$t$ (iterations)")
    ax.set_ylabel(r"$\rho$" if a.density else r"$N$")
    FF.panel_label(ax, "(a)")
    # inset of (a): ratio N / N_field. The grey band is the 16-84% range of the
    # field seeds around their mean.
    ins = ax.inset_axes([0.44, 0.60, 0.49, 0.36])
    lo, hi = np.percentile(cnt_f / Nf, [16, 84], axis=0)
    ins.fill_between(ta, lo, hi, color=S.lighten(S.MUTED, 0.3), lw=0, zorder=0)
    ins.axhline(1.0, color=S.INK, lw=1.0)
    for arm in ARMS:
        st = {k: v for k, v in STYLE[arm].items() if k != "label"}
        st["lw"] = 0.8 * st["lw"]
        ins.plot(ta, arms[arm][1].mean(0) / Nf, **st)
    ins.set_xscale("log")
    ins.set_xlim(1e2 * tsc, a.tmax * tsc)
    ins.set_ylim(0.75, 1.3)
    ins.set_yticks([0.8, 1.0, 1.2])
    ins.set_xticks([x for x in 10.0 ** np.arange(0, 7) if 1e2 * tsc <= x <= a.tmax * tsc])
    ins.tick_params(labelsize=FF.INSET_TICK)
    ins.set_ylabel(r"$\rho/\rho_{\rm field}$" if a.density else r"$N/N_{\rm field}$",
                   fontsize=FF.INSET_LABEL, labelpad=1)
    # (b) Yurke Fig. 4 analogue: flat = no log correction
    ax = axes[0, 1]
    # y scale: 1e6 per iteration, or (with --dt) 1e5 per unit of physical time t = iterations x dt
    ysc = 1e5 / a.dt if a.dt > 0 else 1e6
    if a.density:                                      # -drho/dt / rho^2 = A2 (-dN/dt / N^2), per unit of t
        ysc = A2 / a.dt if a.dt > 0 else A2
    rr, yy = AY.eq14_points(t, Nf)
    keep = rr <= a.nmax_b
    ax.plot(rr[keep] / A2, ysc * yy[keep], "o", ms=2.6, color=S.INK, zorder=5)
    for arm in ARMS:
        rr, yy = AY.eq14_points(t, arms[arm][1].mean(0))
        keep = rr <= a.nmax_b
        y_cut = ysc * yy[~keep].max() if (~keep).any() else float("nan")
        print(f"panel b, {arm}: N_max shown {rr[keep].max():.0f}, "
              f"y at N > {a.nmax_b:.0f} (removed): max {y_cut:.2f}")
        ax.plot(rr[keep] / A2, ysc * yy[keep], **{k: v for k, v in STYLE[arm].items() if k != "label"})
    # Yurke Eq. 14, -dN/dt / N^2 = 1 / [K ln(N_c/N)]. K and N_c = L^2/R_c^2 come
    # from the Eq. 13 fit to the mean field count N(t), as in metrics.py. This fit
    # does not use the points of this panel.
    f13 = AY.fit_eq13(t, Nf)
    K, Nc = f13["K"], f13["rho_c"]
    print(f"Eq. 13 fit to field: K = {K:.4g}, N_c = {Nc:.4g}, R_c = {np.sqrt(CM.L ** 2 / Nc):.4g}")
    Ng = np.geomspace(20, a.nmax_b, 200)
    ax.plot(Ng / A2, ysc / (K * np.log(Nc / Ng)), **ANALYTIC)
    ax.set_xscale("log")
    ax.set_xlim(20 / A2, a.nmax_b / A2)
    ax.set_ylim(0, 1.0 * ysc / 1e6)
    ax.set_xlabel(r"$\rho$" if a.density else r"$N$")
    if a.density:
        ax.set_ylabel(r"$-\dot\rho/\rho^2$" if a.dt > 0 else r"$-\dot\rho/\rho^2$ (per iteration)")
    elif a.dt > 0:                                       # unit as a multiplier in the axes, no bracket
        ax.set_ylabel(r"$-\dot N/N^2$")
        ax.text(0.02, 0.98, r"$\times10^{-5}$", transform=ax.transAxes, ha="left", va="top")
    else:
        ax.set_ylabel(r"$-\dot N/N^2$ ($10^{-6}$ per iteration)")
    FF.panel_label(ax, "(b)")
    # (c, d) g(x), late window t = 1e4-1e5
    xc = 0.5 * (YM.X_EDGES[1:] + YM.X_EDGES[:-1])
    if a.r_physical:
        xc = xc / a.r_unit                             # lattice spacings -> r axis units
    gfo, gfl = YM.g_curves(g_f.sum(0))
    for k, (ax, gf, lab) in enumerate(((axes[1, 0], gfo, "opposite charge"),
                                       (axes[1, 1], gfl, "like charge"))):
        ax.axhline(1.0, color=S.MUTED, lw=0.8)
        ax.plot(xc, gf, "o", ms=3.4, color=S.INK, zorder=5)
        for arm in ARMS:
            g = YM.g_curves(arms[arm][2].sum(0))[k]
            ax.plot(xc, g, **{q: v for q, v in STYLE[arm].items() if q != "label"})
        ax.set_ylim(0, None)
        if a.r_physical:
            ax.set_xlim(0, a.r_max)
            ax.set_xlabel(r"$r$")
            ax.set_ylabel(rf"$g(r)$, {lab}")
        else:
            ax.set_xlim(0, 2.5)
            ax.set_xlabel(r"$x = r\sqrt{N}/L$")
            ax.set_ylabel(rf"$g(x)$, {lab}")
        FF.panel_label(ax, f"({'cd'[k]})")
    h = [Line2D([], [], color=S.INK, lw=2.0, marker="o", ms=3.4,
                label="XY simulation")]
    h += [Line2D([], [], **STYLE[arm]) for arm in ARMS]
    h += [Line2D([], [], color=ANALYTIC["color"], lw=ANALYTIC["lw"], label="analytical")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=FF.LEGEND)
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    S.save(fig, a.outdir, a.name)


if __name__ == "__main__":
    main()
