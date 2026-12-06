#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_coarsening_figure.py
#
# Pipeline stage : 6 Figures
# Paper use      : Loaders of Fig. coarsening (helper)
# Imported by    : paper/pairwise_figures/make_coarsening_combined_figure.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""First figure of the paper: defect coarsening at dx = 0.1 (two panels).

  mb_coarsening  (a) defect number N(t), log scale, against t (linear) to t = 10000,
                     zeta = 10/30/50, mean over 5 seeds (line) and the seed range (band)
                 (b) Fig. 2 test of Mondal et al. (2025): (rho - rho_0)/(rho_max - rho_0)
                     against -rho^2/(drho/dt), 10 log bins in each decade, with the
                     reference lines "proportional to Y" (dashed) and exp(-K/Y) (dotted)

Panel (b) is the same calculation as fig_normalized_vs_invY_logbin10.png of
scripts/fig2_yurke_scaling_basestyle.py (rho_0 = min rho, reference lines through the
median point of the data). The reference lines are different: here they are one-parameter
least-squares fits to all points (in log10 of the y value). The fit numbers and the MSE go to
figure_numbers.json, key "coarsening".

Data: (a) run scratch/conc_dx01_t10000 (dx = 0.1, L = 100, to t = 10000; the same as
          t5000_ci bitwise for t <= 5000). The counts go to data/coarsening_Nt_t10000.csv
          (columns: t, N of seeds 1-5). The script reads that file when it exists.
          Caution: at t > ~5000 the c cores at zeta 30/50 are not dx-converged.
      (b) results/fig2_upsilon_dx01/base_style/average_file_{zeta}.txt
          (columns: t, N of seeds 1-5; run scratch/conc_dx01_t5000_ci, dx = 0.1, L = 100).

COMPUTE NODES ONLY:
  srun -p standard -N1 -c 1 -t 00:10:00 python3 paper/pairwise_figures/make_coarsening_figure.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import pre_style as S                                    # noqa: E402
sys.path.insert(0, HERE)
import fig_fonts as FF                                   # noqa: E402

import matplotlib                                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402

DATA = os.path.join(ROOT, "results", "fig2_upsilon_dx01", "base_style")
ZETAS = (10, 30, 50)
ZC = S.ramp(S.BLUE_RAMP, 3, 0.15, 1.0)
MARK = ("o", "s", "d")
NBIN = 10
LEG = FF.LEGEND - 2 - 0.5     # legend size of Fig. 4 (SMALL - 0.5)


RUN_A = os.path.join(ROOT, "scratch", "conc_dx01_t10000")
CACHE_A = os.path.join(HERE, "data", "coarsening_Nt_t10000_zeta{z}.csv")
SEEDS = (1, 2, 3, 4, 5)
FRAME_DT = 1e-3               # frame ids are in dt = 1e-3 steps
T_PASSIVE = 100.0             # start of the fit of the passive law N = A ln t / t (2026-11-19)


def load_a(zeta):
    """t and N of each seed of the t = 10000 run (cached in data/)."""
    f = CACHE_A.format(z=zeta)
    if not os.path.exists(f):
        import pandas as pd
        cols = []
        for s in SEEDS:
            d = pd.read_csv(f"{RUN_A}/job_{float(zeta):.1f}/workflow_outputs/seed_{s}/defects.csv",
                            usecols=["frame"])
            cols.append(d.groupby("frame").size())
        tab = pd.concat(cols, axis=1).fillna(0)  # a frame with no rows has 0 defects
        np.savetxt(f, np.column_stack([tab.index.values * FRAME_DT, tab.values]), fmt="%g",
                   delimiter=",", header="t," + ",".join(f"N_seed{s}" for s in SEEDS))
    d = np.loadtxt(f, delimiter=",")
    return d[:, 0], d[:, 1:]


def load(zeta):
    d = np.loadtxt(os.path.join(DATA, f"average_file_{zeta}.txt"))
    return d[:, 0], d[:, 1:]


def log_bin(t, rho, nbin):
    """Average t and rho in log-spaced time bins (nbin bins in each decade)."""
    lt = np.log10(t)
    edges = np.arange(lt[0], lt[-1] + 1.0 / nbin, 1.0 / nbin)
    idx = np.digitize(lt, edges)
    keys = np.unique(idx)
    return (np.array([t[idx == k].mean() for k in keys]),
            np.array([rho[idx == k].mean() for k in keys]))


def inv_Y(t, rho, nbin):
    """1/Y = -rho^2/(drho/dt) and rho, only the points with drho/dt < 0."""
    t, rho = log_bin(t, rho, nbin)
    Y = -(np.diff(rho) / np.diff(t)) / rho[:-1] ** 2
    ok = Y > 0
    return 1.0 / Y[ok], rho[:-1][ok]


def fit_forms(x, y):
    """Fit y = A Y (= A / x) and y = exp(-K Y^-1) (= exp(-K x)), x = Y^-1, by least squares in
    log10 y. Each form has one parameter. MSE = mean squared residual of log10 y."""
    ly = np.log10(y)
    lA = np.mean(ly + np.log10(x))
    # 2026-11-19: y = rho - rho0 is not normalized, so the passive form has a free prefactor:
    # y = B exp(-K x), a straight-line fit of ln y on x (two parameters)
    slope, lnB = np.polyfit(x, np.log(y), 1)
    K, B = -float(slope), float(np.exp(lnB))
    return {"n": int(len(x)), "A": float(10 ** lA), "K": K, "B": B,
            "mse_pow": float(np.mean((ly - (lA - np.log10(x))) ** 2)),
            "mse_exp": float(np.mean((ly - np.log10(B) + K * x / np.log(10)) ** 2))}


def save_numbers(fits):
    """Add the key "coarsening" to figure_numbers.json and keep the other keys."""
    import json
    f = os.path.join(HERE, "figure_numbers.json")
    d = json.load(open(f)) if os.path.exists(f) else {}
    d["coarsening"] = {"panel_b_fits": fits,
                       "note": "y = rho-rho0 > 0 only (not normalized, 2026-11-19); passive fit B exp(-K/Y), 2 parameters; fits and MSE in log10 y; "
                               "t <= 5000 data, 10 log bins/decade"}
    json.dump(d, open(f, "w"), indent=1)


def main():
    S.apply()
    FF.apply()
    S.report_font()
    # 2026-11-19: wider figure; one shared legend to the right of (b)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.3, 2.75))
    for ax in (ax_a, ax_b):
        ax.set_box_aspect(1)

    # (a) N(t)
    for z, c in zip(ZETAS, ZC):
        t, N = load_a(z)
        print(f"(a) zeta {z}: t_end {t[-1]:g}, N_end mean {N[-1].mean():.1f}")
        ax_a.fill_between(t, N.min(1), N.max(1), color=c, alpha=0.25, lw=0)
        ax_a.plot(t, N.mean(1), color=c, lw=1.6)
    # 2026-11-19: passive (equilibrium XY) late-time law N = A ln(t)/t (Yurke et al.); one parameter A,
    # least squares in log N on the seed mean for t >= T_PASSIVE. The drawn curve is the zeta = 10 fit;
    # the inset gives the MSE (log10 N) of the separate fit at each zeta.
    passive = {"t_min": T_PASSIVE, "drawn": f"zeta {ZETAS[0]} fit"}
    for z in ZETAS:
        tz, Nz = load_a(z)
        m = tz >= T_PASSIVE
        lN, lf = np.log(Nz[m].mean(1)), np.log(np.log(tz[m]) / tz[m])
        Az = float(np.exp(np.mean(lN - lf)))
        mse = float(np.mean(((lN - lf - np.log(Az)) / np.log(10)) ** 2))
        passive[f"zeta{z}"] = {"A": Az, "mse_log10N": mse}
        print(f"(a) passive law N = A ln t / t, zeta {z}: A = {Az:.4g}, MSE(log10 N) = {mse:.4f}")
    A_pas = passive[f"zeta{ZETAS[0]}"]["A"]
    tp = np.linspace(T_PASSIVE, t.max(), 400)
    ax_a.plot(tp, A_pas * np.log(tp) / tp, ":k", lw=1.4)
    ax_a.set_yscale("log")
    ax_a.set_xlim(0, t.max())
    ax_a.set_xticks([0, 5000, 10000])
    ax_a.set_xlabel(r"$t$")
    ax_a.set_ylabel(r"$N$")
    FF.panel_label(ax_a, "(a)")
    # inset of (a): MSE of the ln t / t fit against zeta (top right, free of the curves)
    ins = ax_a.inset_axes([0.50, 0.60, 0.44, 0.32])
    zz = np.array(ZETAS, float)
    ins.plot(zz, [passive[f"zeta{z}"]["mse_log10N"] for z in ZETAS], ls=":", color="k", lw=1.0,
             marker="o", ms=3, mfc="k", mec="k")
    ins.set_xlim(5, 55)
    ins.set_ylim(0, 0.02)
    ins.set_yticks([0, 0.01, 0.02])
    ins.set_yticklabels(["", "0.01", "0.02"])
    ins.set_xticks([10, 30, 50])
    ins.tick_params(labelsize=FF.INSET_TICK - 3, pad=1, length=2)
    ins.set_xlabel(r"$\zeta$", fontsize=FF.INSET_LABEL - 3, labelpad=0)
    ins.set_ylabel("MSE", fontsize=FF.INSET_LABEL - 3, labelpad=1)
    ins.patch.set_facecolor("white")

    # (b) rho - rho0 against -rho^2/(drho/dt)
    allx, ally, xs, ys = [], [], [], []
    for z, c, mk in zip(ZETAS, ZC, MARK):
        t, N = load(z)
        x, rho = inv_Y(t, N.mean(1), NBIN)
        Z = rho - rho.min()                    # 2026-11-19: rho - rho0, not normalized
        i = np.argsort(x)
        ax_b.plot(x[i], Z[i], ls="", marker=mk, ms=2.4, mfc="none", mec=c, mew=0.7)
        g = Z > 0
        allx.append(x[g]); ally.append(Z[g])
        xs.append(x[g]); ys.append(Z[g])
    allx, ally = np.concatenate(allx), np.concatenate(ally)
    fits = {"pooled": fit_forms(allx, ally)}
    for z, x, y in zip(ZETAS, xs, ys):
        fits[f"zeta{z}"] = fit_forms(x, y)
    for k, v in fits.items():
        print(f"(b) {k}: n {v['n']}, MSE pow {v['mse_pow']:.4f}, MSE exp {v['mse_exp']:.4f}, "
              f"exp/pow {v['mse_exp'] / v['mse_pow']:.2f}")
    A, K, B = fits["pooled"]["A"], fits["pooled"]["K"], fits["pooled"]["B"]
    YY = np.logspace(-np.log10(allx.max()), -np.log10(allx.min()), 200)
    ax_b.plot(1.0 / YY, A * YY, ls="--", color="#D62728", lw=1.2)
    ax_b.plot(1.0 / YY, B * np.exp(-K / YY), ":", color="0.45", lw=1.4)
    fits["panel_a_passive"] = passive
    save_numbers(fits)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_ylim(1.0, 3e3)
    ax_b.set_xlabel(r"$Y^{-1} = -\rho^2/(d\rho/dt)$")
    ax_b.set_ylabel(r"$\rho - \rho_0$")
    FF.panel_label(ax_b, "(b)")

    # one legend for both panels, right of (b)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1.6, marker=mk, ms=3.5, mfc="none", mew=0.8, label=rf"$\zeta = {z}$")
         for z, c, mk in zip(ZETAS, ZC, MARK)]
    h += [Line2D([], [], ls=":", color="k", lw=1.4, label=r"$\propto \ln t/t$"),
          Line2D([], [], ls="--", color="#D62728", lw=1.2, label=r"$\propto Y$"),
          Line2D([], [], ls=":", color="0.45", lw=1.4, label=r"$\propto\exp(-K/Y)$")]
    fig.tight_layout(rect=(0, 0, 0.78, 1), w_pad=0.6)
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.78, 0.5), frameon=False, fontsize=LEG - 1,
               handlelength=1.6, labelspacing=0.5)
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"mb_coarsening.{ext}")
        fig.savefig(out, dpi=600 if ext == "png" else None)
        print("wrote", out)


if __name__ == "__main__":
    main()
