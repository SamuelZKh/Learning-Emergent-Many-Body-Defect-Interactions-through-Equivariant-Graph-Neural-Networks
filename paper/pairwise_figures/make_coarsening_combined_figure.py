#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_coarsening_combined_figure.py
#
# Pipeline stage : 6 Figures
# Paper use      : Fig. coarsening (mb_coarsening_combined)
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""mb_coarsening_combined (2026-11-19): panel (a) of mb_coarsening_alpha and panel (b) of mb_coarsening.
Both source figures stay unchanged.

  (a) N(t), log-log, zeta = 10/30/50: seed mean (line) and seed range (band); dotted = passive law
      N = A ln(t)/t, A fitted to zeta = 10 for t >= 100 (least squares in ln N).
  (b) rho - rho0 against Y^-1 = -rho^2/(drho/dt) (t <= 5000, 10 log bins per decade, rho0 = min rho);
      red dashed = fit proportional to Y, grey dotted = fit B exp(-K/Y), both least squares in log10 y
      over all points.

The loaders and the fits are those of make_coarsening_figure.py. No numbers are written (the values are
in figure_numbers.json keys "coarsening" and "coarsening_alpha").

COMPUTE NODES ONLY:
  srun -p standard -N1 -c 1 -t 00:10:00 python3 paper/pairwise_figures/make_coarsening_combined_figure.py
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_coarsening_figure as MC                      # noqa: E402  (loaders, fits, style)

S, FF, plt = MC.S, MC.FF, MC.plt
from matplotlib.lines import Line2D                      # noqa: E402
import matplotlib.patheffects as pe                      # noqa: E402

ZETAS, ZC, MARK, LEG = MC.ZETAS, MC.ZC, MC.MARK, MC.LEG
T_FIT = 100.0
AREA = 100.0 ** 2                         # box L = 100: defect density rho = N / L^2 (2026-11-27)
GREEN_D, GREEN_L = "#1B7837", "#5AAE61"   # passive laws: (a) dark green, (b) light green
DASHDOT = (0, (3.0, 1.2, 0.8, 1.2))       # short dash-dot: the pattern also shows in the legend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--green_shift", type=float, default=1.0,
                    help="panel (b): move the green exp(-K/Y) curve along the log-log diagonal, "
                         "x -> s x and y -> s y (s < 1 lower-left, s > 1 upper-right). "
                         "With s != 1 the curve is no longer the fit.")
    ap.add_argument("--green_factor", type=float, default=0.7,
                    help="panel (b): multiply the green exp(-K/Y) curve by this factor (vertical shift). "
                         "With a factor != 1 the curve is no longer the fit (2026-11-27).")
    ap.add_argument("--passive_fit", type=float, nargs=2, default=(10.0, 100.0), metavar=("T_LO", "T_HI"),
                    help="panel (a): early-time window of the least-squares fit of A ln t/t")
    ap.add_argument("--passive_anchor", type=float, default=100.0,
                    help="panel (a): match A ln t/t to the data at this single time (no fit); "
                         "give a negative value to use the --passive_fit window instead")
    ap.add_argument("--name", default="mb_coarsening_combined")
    a = ap.parse_args()
    S.apply()
    FF.apply()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.0, 2.75))
    for ax in (ax_a, ax_b):
        ax.set_box_aspect(1)

    # (a) N~(t) = N(t)/N(t0), t0 = first frame (t = 3); N(t0) = seed mean at t0 for each zeta (2026-11-27)
    for z, c in zip(ZETAS, ZC):
        t, N = MC.load_a(z)
        ok = t > 0
        t, N = t[ok], N[ok]
        n0 = N[0].mean()
        ax_a.fill_between(t, N.min(1) / n0, N.max(1) / n0, color=c, alpha=0.25, lw=0)
        ax_a.plot(t, N.mean(1) / n0, color=c, lw=1.6)
    # passive law N~ = A ln t / t, least-squares fit (in ln N~) to the mean collapsed curve over the zeta
    # values at early times t_lo <= t <= t_hi (2026-11-27); drawn from t_lo to the end
    t_lo, t_hi = a.passive_fit
    ys = []
    for z in ZETAS:
        tz, Nz = MC.load_a(z)
        okz = tz > 0
        tz, Nz = tz[okz], Nz[okz]
        ys.append(np.interp(np.log(t), np.log(tz), np.log(Nz.mean(1) / Nz[0].mean())))
    ly = np.mean(ys, axis=0)
    mf = (t >= t_lo) & (t <= t_hi)
    A = float(np.exp(np.mean(ly[mf] - np.log(np.log(t[mf]) / t[mf]))))
    if a.passive_anchor > 0:      # no fit: the line meets the mean collapsed curve at t = t_a
        t_lo = a.passive_anchor
        A = float(np.exp(np.interp(np.log(t_lo), np.log(t), ly))) * t_lo / np.log(t_lo)
        print(f"(a) passive law matched to the data at t = {t_lo:g} (no fit)")
    tp = np.geomspace(t_lo, t.max(), 300)
    ax_a.plot(tp, A * np.log(tp) / tp, ls=DASHDOT, color=GREEN_D, lw=1.9, zorder=5,
              path_effects=[pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()])
    print(f"(a) passive law from t = {t_lo:g}: A = {A:.4g}; "
          f"at t = {t.max():g} it gives {A * np.log(t.max()) / t.max():.4g}, data {np.exp(ly[-1]):.4g}")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(3, t.max())
    ax_a.set_xlabel(r"$t$")
    ax_a.set_ylabel(r"$\rho(t)/\rho(t_0)$")
    FF.panel_label(ax_a, "(a)")

    # (b) as in mb_coarsening
    allx, ally = [], []
    for z, c, mk in zip(ZETAS, ZC, MARK):
        t, N = MC.load(z)
        x, rho = MC.inv_Y(t, N.mean(1) / AREA, MC.NBIN)   # rho = N/L^2 (2026-11-27)
        Z = rho - rho.min()
        i = np.argsort(x)
        ax_b.plot(x[i], Z[i], ls="", marker=mk, ms=2.4, mfc="none", mec=c, mew=0.7)
        g = Z > 0
        allx.append(x[g]); ally.append(Z[g])
    allx, ally = np.concatenate(allx), np.concatenate(ally)
    f = MC.fit_forms(allx, ally)
    print(f"(b) pooled: MSE pow {f['mse_pow']:.4f}, MSE exp {f['mse_exp']:.4f}")
    YY = np.logspace(-np.log10(allx.max()), -np.log10(allx.min()), 200)
    ax_b.plot(1.0 / YY, f["A"] * YY, ls="--", color="#D62728", lw=1.2)
    s = a.green_shift
    if s != 1.0:
        print(f"(b) green curve moved by factor {s:g} in x and y (B -> {s * f['B']:.4g}, K -> {s * f['K']:.4g})")
        ax_b.set_xscale("log")                       # log limits of the unshifted plot
        ax_b.set_yscale("log")
        xl = ax_b.get_xlim()
        YY = np.logspace(-np.log10(allx.max()) - 1, -np.log10(allx.min()) + 1, 400)
    gf = a.green_factor
    if gf != 1.0:
        print(f"(b) green curve multiplied by {gf:g} (B -> {gf * f['B']:.4g}); it is no longer the fit")
    ax_b.plot(s / YY, gf * s * f["B"] * np.exp(-f["K"] / YY), ":", color=GREEN_L, lw=1.6)
    if s != 1.0:
        ax_b.set_xlim(xl)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_ylim(1.0 / AREA, 3e3 / AREA)
    ax_b.set_xlabel(r"$Y^{-1} = -\rho^2/(d\rho/dt)$")
    ax_b.set_ylabel(r"$\rho - \rho_0$")
    FF.panel_label(ax_b, "(b)")

    # 2026-11-19: legends back inside the panels (lower left, free of the data)
    ha = [Line2D([], [], color=c, lw=1.6, label=rf"$\zeta = {z}$") for z, c in zip(ZETAS, ZC)]
    ha += [Line2D([], [], ls=DASHDOT, color=GREEN_D, lw=1.9, label=r"$\propto \ln t/t$")]
    ax_a.legend(handles=ha, loc="lower left", frameon=False, fontsize=LEG - 1, handlelength=1.6,
                labelspacing=0.25, borderaxespad=0.3)
    hb = [Line2D([], [], ls="", marker=mk, ms=3.5, mfc="none", mec=c, mew=0.8, label=rf"$\zeta = {z}$")
          for z, c, mk in zip(ZETAS, ZC, MARK)]
    hb += [Line2D([], [], ls="--", color="#D62728", lw=1.2, label=r"$\propto Y$"),
           Line2D([], [], ls=":", color=GREEN_L, lw=1.6, label=r"$\propto\exp(-K/Y)$")]
    ax_b.legend(handles=hb, loc="lower left", frameon=False, fontsize=LEG - 1, handlelength=1.6,
                labelspacing=0.25, borderaxespad=0.3)
    fig.tight_layout(w_pad=0.6)
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"{a.name}.{ext}")
        fig.savefig(out, dpi=600 if ext == "png" else None)
        print("wrote", out)


if __name__ == "__main__":
    main()
