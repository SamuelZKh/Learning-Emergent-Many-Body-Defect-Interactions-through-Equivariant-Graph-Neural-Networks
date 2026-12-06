#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_contractility_figures.py
#
# Pipeline stage : 6 Figures
# Paper use      : Contractility tables
#                  (data/mb_pairforce_contractility_local.csv; input of Fig.
#                  pair laws (d))
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Pair force and screening lengths against the contractility zeta, for
paper/pairwise_figures.

  mb_pairforce_contractility  (a-d) model-free pair kernels -F(r) of the four
                              opposite-charge channels at a fixed mean defect spacing
                              (5-7 PDE units), zeta = 0 ... 50;
                              (e) attraction at r0 = 2 against zeta, data and the
                              effective law of the many-body GNN;
                              (f) in-aster <- saddle attraction at r0 = 2 by in-aster
                              concentration bin, against the local contractility zeta*c_in
  mb_screening_length         (a) screening lengths against zeta; (b) the same lengths
                              relative to zeta = 20, with exponents; (c) twist that the
                              medium keeps against the local contractility zeta*c;
                              (d) defect-charge screening in units of the defect spacing

Reads only finished results; it trains and runs no model. The loaders stay in
scripts/manybody_physics/contractility_figures.py (the origin script); this copy
draws the panels with the font sizes of fig_fonts.py and in PDE units:
length = 0.5 x cells, velocity = (0.5 / 0.3) x cells/frame (one frame = 0.3 time
units). Exponents do not depend on the units. The figures go to this folder, the
numbers to figure_numbers.json (keys contractility_*).

  srun -p standard -N1 -c 4 -t 00:30:00 python3 paper/pairwise_figures/make_contractility_figures.py
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fig_fonts as FF                                   # noqa: E402  (font sizes of this folder)
sys.path.insert(0, os.path.join(ROOT, "scripts", "manybody_physics"))
import contractility_figures as CF                       # noqa: E402  (loaders, paths, sources)

import pandas as pd                                      # noqa: E402
S = CF.PS                                                # scripts/pre_style.py
import matplotlib                                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402
from matplotlib.ticker import NullFormatter              # noqa: E402

L = 0.5                       # PDE length per cell
V = 0.5 / 0.3                 # PDE velocity per cell/frame
R0_CELLS = 4.0                # reference separation: 4 cells = 2 PDE units
SMALL = FF.LEGEND - 2         # direct labels and in-panel text
PLAIN = {"medium": "medium_screening", r"$c$ frozen": "medium_c_frozen", r"$R_{1/2}$": "charge_R_half",
         r"$\ell$": "defect_spacing_ell"}       # plain keys for figure_numbers.json
TINY = FF.INSET_TICK - 0.5    # dense legends inside a panel


def log_ticks(axis, ticks, labels=None):
    axis.set_ticks(ticks)
    axis.set_ticklabels(labels if labels is not None else [f"{t:g}" for t in ticks])
    axis.set_minor_formatter(NullFormatter())


# ----------------------------------------------------------------------------
# mb_pairforce_contractility
# ----------------------------------------------------------------------------
def fig_pairforce(outdir, num):
    k1, k2 = CF.load_p1(), CF.load_p2()
    zs = [z for z in CF.ZETA_CURVES if z in set(k1["zeta"])]
    col = CF.zeta_colors(zs)
    fig, axs = plt.subplots(2, 3, figsize=(S.COL2, 6.4))
    kern_axes = [axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 0]]
    for n, (ax, (ch, title)) in enumerate(zip(kern_axes, CF.CHANNELS)):
        for z in zs:
            d = k1[(k1["zeta"] == z) & (k1["channel"] == ch) & (k1["r"] >= 2) & (k1["r"] <= 20)].sort_values("r")
            y = -V * d["F"].to_numpy()
            y = np.where(y > 0, y, np.nan)              # repulsive / zero points are not drawn
            ax.plot(L * d["r"].to_numpy(), y, color=col[z], lw=1.7 if z in (0.0, 50.0) else 1.1,
                    ls="--" if z == 0 else "-", label=f"{z:g}")
        f0 = -V * CF.p1_value(k1, 0.0, ch, R0_CELLS)[0]
        rg = np.array([1.0, 10.0])
        ax.plot(rg, f0 * 2.0 / rg, ":", color=S.MUTED, lw=1.0)
        ax.text(7.2, f0 * 2.0 / 7.2 * 1.45, r"$1/r$", fontsize=SMALL, color=S.INK2, ha="center")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 10)
        ax.set_ylim(4e-4, 3)
        log_ticks(ax.xaxis, [1, 2, 4, 8])
        ax.set_xlabel(r"$r$")
        if n in (0, 3):
            ax.set_ylabel(r"attraction $-F(r)$")
        else:
            ax.set_yticklabels([])
        ax.text(0.96, 0.96, title, transform=ax.transAxes, ha="right", va="top", fontsize=SMALL)
        FF.panel_label(ax, f"({'abcd'[n]})", x=-0.08 if n in (1, 2) else -0.30)
    # (e) attraction at r0 against zeta
    ax = axs[1, 1]
    num["contractility_F_r0"] = {"r0_pde": L * R0_CELLS, "units": "PDE"}
    for ch, _ in CF.CHANNELS:
        c_, ls, mk, filled = CF.CH_STYLE[ch]
        zz, yy, ee = [], [], []
        for z in sorted(set(k1["zeta"])):
            f, sd = CF.p1_value(k1, z, ch, R0_CELLS)
            if np.isfinite(f) and f < 0:
                zz.append(z); yy.append(-V * f); ee.append(V * sd)
        zz, yy, ee = map(np.array, (zz, yy, ee))
        xx = np.where(zz == 0, CF.ZETA0_X, zz)
        ax.errorbar(xx, yy, yerr=ee, fmt=mk, ms=4.2, color=c_, mfc=c_ if filled else "white", mew=1.0,
                    lw=0.9, capsize=0, zorder=3)
        g = k2[(k2["band"] == CF.BAND) & (k2["cbin"] == -1) & (k2["channel"] == ch) & (k2["r"] == R0_CELLS)
               & (k2["target"].isin(CF.GNN_SETS))]
        gm = g.groupby("zeta")["F"].mean()
        ax.plot(gm.index, -V * gm.values, ls, color=c_, lw=1.3, zorder=2)
        hi = zz >= 10
        num["contractility_F_r0"][ch] = dict(zeta=zz.tolist(), minus_F=yy.tolist(), sd=ee.tolist(),
                                             slope_zeta_10_50=CF.slope(zz[hi], yy[hi]),
                                             ratio_zeta0_to_50=float(yy[zz == 0][0] / yy[zz == 50][0]))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvspan(CF.ZETA0_X * 0.75, CF.ZETA0_X * 1.35, color=S.lighten(S.MUTED, 0.15), lw=0)
    log_ticks(ax.xaxis, [CF.ZETA0_X, 1, 10, 50], ["0", "1", "10", "50"])
    ax.set_ylim(6e-3, 30)
    ax.set_xlabel(r"$\zeta$")
    ax.set_ylabel(r"$-F(r_0{=}2)$", labelpad=1)
    hh = [Line2D([], [], color=S.INK2, ls="none", marker="o", ms=4.2, label="data"),
          Line2D([], [], color=S.INK2, lw=1.3, label="many-body GNN")]
    ax.legend(handles=hh, loc="upper right", fontsize=TINY, handlelength=1.6, labelspacing=0.25,
              borderaxespad=0.3)
    FF.panel_label(ax, "(e)", x=-0.30)
    # (f) local contractility
    ax = axs[1, 2]
    d = k2[(k2["band"] == 5) & (k2["cbin"] >= 0) & (k2["channel"] == "in<-sad") & (k2["r"] == R0_CELLS)
           & (k2["target"] == "data")]
    zs2 = sorted(set(d["zeta"]))
    col2 = CF.zeta_colors(zs2)
    pts = []
    for z in zs2:
        for _, row in d[d["zeta"] == z].sort_values("cbin").iterrows():
            b = int(row["cbin"])
            lo, hi_ = CF.C_EDGES[b], CF.C_EDGES[b + 1]
            cm = 0.5 * (lo + hi_)
            if not (np.isfinite(row["F"]) and row["F"] < 0 and row["sd"] < 0.5 * abs(row["F"])):
                continue
            ax.errorbar(z * cm, -V * row["F"], xerr=[[z * (cm - lo)], [z * (hi_ - cm)]], yerr=V * row["sd"],
                        fmt="o", ms=3.6, color=col2[z], lw=0.7, capsize=0, alpha=0.9)
            pts.append(dict(zeta=z, c_lo=lo, c_hi=hi_, minus_F=float(-V * row["F"]), sd=float(V * row["sd"])))
    zz = np.log([p["zeta"] for p in pts])
    cc = np.log([0.5 * (p["c_lo"] + p["c_hi"]) for p in pts])
    yy = np.log([p["minus_F"] for p in pts])
    ww = np.array([(p["minus_F"] / p["sd"]) ** 2 for p in pts])
    X = np.stack([np.ones_like(zz), zz, cc], 1)
    coef, *_ = np.linalg.lstsq(X * np.sqrt(ww)[:, None], yy * np.sqrt(ww), rcond=None)
    rng = np.random.default_rng(CF.C.RNG_SEED)
    bt = np.array([np.linalg.lstsq(X[i] * np.sqrt(ww[i])[:, None], yy[i] * np.sqrt(ww[i]), rcond=None)[0][1:]
                   for i in (rng.integers(0, len(pts), len(pts)) for _ in range(1000))])
    bci, dci = CF.C.ci(bt[:, 0]), CF.C.ci(bt[:, 1])
    collapse = not (bci[1] < dci[0] or dci[1] < bci[0])
    num["contractility_F_r0_vs_zeta_c"] = dict(points=pts, b_zeta=float(coef[1]), b_ci=bci, d_c=float(coef[2]),
                                               d_ci=dci, collapse_on_zeta_c=bool(collapse))
    ax.text(0.04, 0.05, r"$\propto\zeta^{%.2f}\,c_{\rm in}^{%.2f}$" % (coef[1], coef[2]), transform=ax.transAxes,
            ha="left", va="bottom", fontsize=SMALL)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax.xaxis, [30, 100, 300])
    ax.set_xlabel(r"$\zeta\,c_{\rm in}$")
    ax.set_ylabel(r"$-F(r_0)$, in-aster ← saddle", labelpad=1)
    sm = plt.cm.ScalarMappable(cmap=S.BLUE_RAMP, norm=matplotlib.colors.LogNorm(min(zs2), max(zs2)))
    cb = fig.colorbar(sm, ax=ax, pad=0.03, fraction=0.07)
    cb.set_label(r"$\zeta$", fontsize=FF.TICK, labelpad=1)
    cb.set_ticks([10, 20, 50])
    cb.set_ticklabels(["10", "20", "50"])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=FF.INSET_TICK)
    FF.panel_label(ax, "(f)", x=-0.30)
    # legends above the figure: zeta of (a-d), channels of (e)
    h, l = kern_axes[0].get_legend_handles_labels()
    leg1 = fig.legend(h, l, title=r"$\zeta$ in (a)–(d)", loc="lower center", ncol=10, bbox_to_anchor=(0.5, 1.045),
                      fontsize=FF.INSET_TICK, title_fontsize=FF.INSET_TICK, handlelength=1.3, columnspacing=0.8)
    hc = [Line2D([], [], color=CF.CH_STYLE[ch][0], ls=CF.CH_STYLE[ch][1], marker=CF.CH_STYLE[ch][2], ms=4.2,
                 mfc=CF.CH_STYLE[ch][0] if CF.CH_STYLE[ch][3] else "white", label=t) for ch, t in CF.CHANNELS]
    fig.legend(handles=hc, title="channels in (e)", loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.995),
               fontsize=FF.INSET_TICK, title_fontsize=FF.INSET_TICK, handlelength=2.2, columnspacing=1.0)
    fig.add_artist(leg1)
    fig.tight_layout(w_pad=0.6, h_pad=1.0)
    save(fig, outdir, "mb_pairforce_contractility")


# ----------------------------------------------------------------------------
# mb_screening_length
# ----------------------------------------------------------------------------
def fig_screening(outdir, num):
    lam = pd.read_csv(os.path.join(CF.S1, "lambda_vs_zeta.csv"))
    loc = pd.read_csv(os.path.join(CF.S1, "local_response.csv"))
    rl = pd.read_csv(CF.S2)
    ell20 = pd.read_csv(CF.S3)
    ch = CF.charge_lengths()                               # cells
    zc = sorted({z for z, _ in ch})
    rh = np.array([ch[(z, "t150-300")]["R_half"] for z in zc]) * L
    el = np.array([ch[(z, "t150-300")]["ell"] for z in zc]) * L
    fig, axs = plt.subplots(2, 2, figsize=(S.COL2, 6.6))
    # (a) lengths, PDE units (lambda_vs_zeta is already in PDE units)
    ax = axs[0, 0]
    out = {"units": "PDE"}

    def series(arm, color, mk, dashed=False):
        d = lam[lam["arm"] == arm].sort_values("zeta")
        ok = (d["flag"] == "ok").to_numpy()
        z, y = d["zeta"].to_numpy(), d["lam"].to_numpy()
        lo, hi = d["lam_lo"].to_numpy(), d["lam_hi"].to_numpy()
        ax.errorbar(z[ok], y[ok], yerr=[y[ok] - lo[ok], hi[ok] - y[ok]], fmt=mk + ("--" if dashed else "-"),
                    color=color, ms=4.2, lw=1.3, capsize=0, mfc="white" if dashed else color)
        gt = (~ok) & (z > 0)
        if gt.any():                                      # no crossing inside the box: lower bounds
            ax.plot(z[gt], y[gt], "^", color=color, mfc="white", ms=5.5, mew=1.1)
        out[arm] = dict(zeta=z.tolist(), length=y.tolist(), flag=d["flag"].tolist())
        return z[ok], y[ok]

    series("low", S.ORANGE, "o")
    z10, y10 = series("full_T10", S.ORANGE, "o")
    z3, y3 = series("full", S.YELLOW, "D")
    zf, yf = series("frozen", S.VIOLET, "s", dashed=True)
    for band, mk in ((3, "^"), (4, "v")):
        d = rl[rl["band"] == band].sort_values("zeta")
        y = L * d["lam_fit_A1"]
        ax.errorbar(d["zeta"], y, yerr=[y - L * d["lam_lo"], L * d["lam_hi"] - y], fmt=mk + "-", color=S.AQUA,
                    ms=4.4, lw=1.2, capsize=0)
        out[f"pair_force_band{band}"] = dict(zeta=d["zeta"].tolist(), length=y.tolist())
    ax.plot(zc, rh, "o-", color=S.BLUE, ms=4.2, lw=1.4)
    ax.plot(zc, el, ":", color=S.INK2, lw=1.4)
    out["charge_R_half_t150_300"] = dict(zeta=zc, length=rh.tolist())
    out["ell_t150_300"] = dict(zeta=zc, length=el.tolist())
    num["contractility_lengths"] = out
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.18, 1800)
    ax.set_ylim(0.35, 40)
    log_ticks(ax.xaxis, [0.25, 1, 10, 50])
    log_ticks(ax.yaxis, [0.5, 1, 5, 10, 20], ["0.5", "1", "5", "10", "20"])
    ax.set_xlabel(r"$\zeta$")
    ax.set_ylabel("screening length")
    lab = dict(fontsize=SMALL, va="center")
    ax.text(62, el[-1] * 1.05, r"$\ell$", color=S.INK2, **lab)
    ax.text(62, rh[-1], r"$R_{1/2}$", color=S.BLUE, **lab)
    ax.text(62, y10[-1] * 1.2, r"medium, $t{=}10$", color=S.ORANGE, **lab)
    ax.text(62, y3[-1] * 0.82, r"medium, $t{=}3$", color="#b07a00", **lab)
    ax.text(62, yf[-1] * 0.95, r"$c$ frozen", color=S.VIOLET, **lab)
    ax.text(1.4, 17, "no screening\nin the box", color=S.ORANGE, fontsize=SMALL, va="center")
    ax.text(0.2, 0.62, "pair force\n(data)", color=S.AQUA, fontsize=SMALL, va="center")
    FF.panel_label(ax, "(a)", x=-0.2)
    # (b) relative to zeta = 20, zeta 10-50
    ax = axs[0, 1]
    rows = {}

    def rel(z, y, color, mk, name, dashed=False, dotted=False):
        z, y = np.asarray(z, float), np.asarray(y, float)
        m = (z >= 10) & np.isfinite(y)
        y20 = y[np.isclose(z, 20)][0]
        p = CF.slope(z[m], y[m])
        ax.plot(z[m], y[m] / y20, ":" if dotted else ("--" if dashed else "-"), marker=mk, color=color, ms=4.0,
                lw=1.3, label=fr"{name} $\zeta^{{{p:+.2f}}}$", mfc="white" if dashed else color)
        rows[PLAIN.get(name, name)] = p

    d = lam[lam["arm"] == "full"].sort_values("zeta")
    rel(d["zeta"], d["lam"], S.YELLOW, "D", "medium")
    d = lam[lam["arm"] == "frozen"].sort_values("zeta")
    rel(d["zeta"], d["lam"], S.VIOLET, "s", r"$c$ frozen", dashed=True)
    rel(zc, rh, S.BLUE, "o", r"$R_{1/2}$")
    rel(zc, el, S.INK2, "", r"$\ell$", dotted=True)
    e = ell20[ell20["arm"].isin(CF.V20_ARMS)].groupby("zeta")["ell"]
    em, emin, emax = e.mean(), e.min(), e.max()
    p = CF.slope(em.index, em.values)
    ax.fill_between(em.index, emin.values, emax.values, color=S.lighten(S.AQUA, 0.35), lw=0)
    ax.plot(em.index, em.values, "-", color=S.AQUA, lw=1.6, label=fr"GNN $\zeta^{{{p:+.2f}}}$")
    rows["GNN length collapse"] = p
    num["contractility_exponents_zeta_10_50"] = rows
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax.xaxis, [10, 20, 30, 50])
    log_ticks(ax.yaxis, [0.5, 0.7, 1.0, 1.4])
    ax.axhline(1, color=S.MUTED, lw=0.6)
    ax.set_xlabel(r"$\zeta$")
    ax.set_ylabel(r"length / length at $\zeta{=}20$")
    ax.legend(loc="lower left", fontsize=TINY, labelspacing=0.2, handlelength=1.8, borderaxespad=0.3)
    FF.panel_label(ax, "(b)", x=-0.2)
    # (c) local residual twist against zeta*c (response time 10)
    ax = axs[1, 0]
    d = loc[(loc["m"] == 1) & (loc["arm"].isin(["low", "full_T10"])) & (loc["T"] == 10.0)].copy()
    d["w"] = d["R_loc"] * d["n"]
    g = d.groupby(["zeta", "cbin", "c_lo", "c_hi"], as_index=False)[["w", "n"]].sum()
    g["R"] = g["w"] / g["n"]
    zs = sorted(z for z in set(g["zeta"]) if z > 0)
    colz = CF.zeta_colors(zs)
    pts = []
    for z in zs:
        gz = g[(g["zeta"] == z) & (g["cbin"] >= 1) & (g["cbin"] <= 6)].sort_values("cbin")
        cm = np.sqrt(gz["c_lo"] * gz["c_hi"])
        ax.errorbar(z * cm, gz["R"], xerr=[z * (cm - gz["c_lo"]), z * (gz["c_hi"] - cm)], fmt="o-", ms=3.4,
                    color=colz[z], lw=0.9, capsize=0, label=f"{z:g}")
        pts += [dict(zeta=z, c_lo=r["c_lo"], c_hi=r["c_hi"], R_loc=r["R"]) for _, r in gz.iterrows()]
    r0 = g[(g["zeta"] == 0.0) & (g["cbin"] >= 1) & (g["cbin"] <= 6)]
    r0v = float(r0["w"].sum() / r0["n"].sum())
    ax.axhline(r0v, color=S.INK, lw=1.0, ls="--")
    ax.text(500, r0v * 0.55, r"$\zeta{=}0$", fontsize=SMALL, color=S.INK, ha="right")
    P = pd.DataFrame(pts)
    P["x"] = P["zeta"] * np.sqrt(P["c_lo"] * P["c_hi"])
    sl = {name: CF.slope(P[m & (P["x"] >= 5)]["x"], P[m & (P["x"] >= 5)]["R_loc"])
          for name, m in (("zeta<=2", P["zeta"] <= 2), ("zeta>=10", P["zeta"] >= 10))}
    num["contractility_R_loc"] = dict(points=pts, zeta0=r0v, slope_zeta_c_ge_5=sl)
    ax.text(0.97, 0.80, "slope (ζc ≥ 5):\n%.2f (ζ ≤ 2)\n%.2f (ζ ≥ 10)" % (sl["zeta<=2"], sl["zeta>=10"]),
            transform=ax.transAxes, ha="right", va="top", fontsize=SMALL, color=S.INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax.xaxis, [0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_xlabel(r"$\zeta\,c$")
    ax.set_ylabel(r"twist kept, $R_{\rm loc}$")
    ax.legend(title=r"$\zeta$", loc="lower left", fontsize=TINY - 0.5, title_fontsize=TINY, ncol=3,
              handlelength=1.0, columnspacing=0.5, labelspacing=0.15, borderaxespad=0.3)
    FF.panel_label(ax, "(c)", x=-0.2)
    # (d) charge screening in units of the spacing
    ax = axs[1, 1]
    for key, color, mk, lab_ in (("R_half", S.BLUE, "o", r"$R_{1/2}/\ell$"), ("R_min", S.ORANGE, "s", r"$R_{\min}/\ell$")):
        vals = np.array([[ch[(z, w)][key] / ch[(z, w)]["ell"] for w in ("t35-75", "t75-150", "t150-300")] for z in zc])
        mid = vals.mean(1)
        ax.errorbar(zc, mid, yerr=[mid - vals.min(1), vals.max(1) - mid], fmt=mk + "-", color=color, ms=4.2,
                    lw=1.3, capsize=0, label=lab_)
        num[f"contractility_{key}_over_ell"] = dict(zeta=zc, mean=mid.tolist())
    qmin = [float(np.mean([ch[(z, w)]["Q_min"] for w in ("t35-75", "t75-150", "t150-300")])) for z in zc]
    num["contractility_Q_min"] = dict(zeta=zc, mean=qmin)
    ax.text(0.5, 0.90, r"$Q_{\min}$: %.2f ($\zeta$ 10) → %.2f ($\zeta$ 50)" % (qmin[0], qmin[-1]),
            transform=ax.transAxes, ha="center", fontsize=SMALL, color=S.INK2)
    ax.set_xscale("log")
    log_ticks(ax.xaxis, [10, 20, 30, 50])
    ax.set_ylim(0, 1.75)
    ax.set_xlabel(r"$\zeta$")
    ax.set_ylabel(r"length / $\ell$")
    ax.legend(loc="center right", fontsize=FF.LEGEND - 1, borderaxespad=0.3)
    FF.panel_label(ax, "(d)", x=-0.2)
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    save(fig, outdir, "mb_screening_length")


def save(fig, outdir, name):
    S.save(fig, outdir, name)                            # scripts/pre_style.py: PDF (distilled) + PNG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=HERE)
    a = ap.parse_args()
    S.apply()
    S.report_font()
    FF.apply()
    numbers = {}
    fig_pairforce(a.outdir, numbers)
    fig_screening(a.outdir, numbers)
    path = os.path.join(a.outdir, "figure_numbers.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(numbers)
    with open(path, "w") as f:
        json.dump(old, f, indent=1, default=float)
    print("numbers ->", path)
    print(json.dumps(numbers["contractility_exponents_zeta_10_50"], indent=1))


if __name__ == "__main__":
    main()
