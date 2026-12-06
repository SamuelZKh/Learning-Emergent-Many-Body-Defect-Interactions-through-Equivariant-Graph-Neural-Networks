#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_zeta_story_figures.py
#
# Pipeline stage : 6 Figures
# Paper use      : Fig. pair laws (mb_pairlaws_zeta_c)
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Two figures for the zeta part of the pairwise paper.

  mb_pairlaws_zeta     (Fig. 4) effective pair laws and their zeta dependence; 2 x 2 since 2026-11-11
                       (FIG4_LAYOUT = "2x2": (a), (b), (c) and (d) = old (f); the zeta exponents and the
                       screening lengths (old (d), (e)) go only to figure_numbers.json; "3x2" / "2x3"
                       give the six-panel figure)
                       (a, b) in-aster <- saddle and out-aster <- saddle at zeta = 10/30/50:
                              two-body GNN with range 36 cells (lines) and the network-free
                              pair-kernel fit with range 36 cells (diamonds)
                       (c) attraction at r = 2 against zeta = 0-50 (model-free kernels)
                       (d) zeta exponents at r = 2 (pair-kernel fit)
                       (e) screening length of the two aster-saddle laws (K1 fit, r = 2-8)
                       (f) closing share of the aster (reciprocity)
  mb_pairlaws_zeta_scaled  separate 2-panel figure, the amplitude collapse of the GNN laws of Fig. 4 (a, b):
                       (a) in-aster <- saddle, (b) out-aster <- saddle, F(r; zeta) / A(zeta) for all 12 zeta.
                       A(zeta) is the least-squares factor that maps the zeta law onto the zeta = 10 law
                       in the window SCALE_WIN. The shape error is ||F / A - F_10|| / ||F_10|| in the
                       same window. The panels show no pair-kernel fit; Fig. 4 shows it.
  mb_mediators_arrest  (Fig. 5) what mediates the reduction, and the consequence for coarsening
                       (a) lengths against zeta: c-screening of the pair force at low zeta,
                           medium response length, pair-law screening lengths
                       (b) in-aster pull against zeta * c_in
                       (c) pinned PDE pair: static force against zeta * c_local
                       (d) force balance: sum of the pair pulls / net speed
                       (e) Fig. 2 of Mondal et al. (2025) at dx = 0.1: n against Upsilon
                       (f) grid ladder (L = 256, Ta = 0): N(t) at dx = 1, 0.5 and 0.2

The script reads only stored results. Panels (c)-(f) of Fig. 4 and (b)-(d) of Fig. 5 are
the panel functions of paper/summary_figures/make_summary_figures.py. Units: PDE units
(length = 0.5 x cells, velocity = (0.5 / 0.3) x cells per frame). The numbers go to
figure_numbers.json (keys zetastory_fig4, zetastory_fig4_scaled, zetastory_fig5).

  srun -p standard -N1 -c 2 --mem=8G -t 00:20:00 python3 paper/pairwise_figures/make_zeta_story_figures.py
  ... make_zeta_story_figures.py --only pairlaws_scaled      (the collapse figure only)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "paper", "summary_figures"))
import make_summary_figures as MS                        # noqa: E402  (style, loaders, panels)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import plot_fig2_upsilon_ab50 as AB                      # noqa: E402  (grid-ladder loader)
sys.path.insert(0, HERE)
import make_pull_scaling_figure as PSF                   # noqa: E402  (pull points with measured c, WLS fit)

S, FF, plt = MS.S, MS.FF, MS.plt
from matplotlib.lines import Line2D                      # noqa: E402

L, V, TINY, SMALL = MS.L, MS.V, MS.TINY, MS.SMALL
RC36 = os.path.join(ROOT, "results", "tb_fit_gap", "range_test", "table", "tb_table_TB-8k_rc36.npz")
LADDER = os.path.join(ROOT, "scratch", "ab50_noceiling_gpu")
FIG2 = os.path.join(ROOT, "results", "fig2_upsilon_dx01")
ZSEL = (10.0, 30.0, 50.0)
ZC = S.ramp(S.BLUE_RAMP, 3, 0.15, 1.0)
# (receiver, sender) indices of the effective species of the GNN table: out, in bins 1-5, saddle
TB_IDX = {"in<-sad": (3, 6), "out<-sad": (0, 6)}         # in-aster bin 3 = c_in 4.25-6.5
# amplitude collapse: reference zeta and fit window of A(zeta) (PDE units). in <- sad starts at
# r = 2 because its core (r < 2) has a bump at high zeta; out <- sad has almost all its force at r < 2.
REF_Z = 10.0
SCALE_WIN = {"in<-sad": (2.0, 12.0), "out<-sad": (1.0, 12.0)}


def collapse(F, r, zt, win):
    """A(zeta) and the shape error of the fit F(r; zeta) = A(zeta) F(r; REF_Z) in the window win.
    F: [zeta, r] with r in PDE units."""
    m = (r >= win[0]) & (r <= win[1])
    g = F[int(np.argmin(np.abs(zt - REF_Z))), m]
    A = F[:, m] @ g / (g @ g)
    err = np.linalg.norm(F[:, m] / A[:, None] - g[None, :], axis=1) / np.linalg.norm(g)
    return A, err


# =============================================================================
# Fig. 4
# =============================================================================
def panel_pairlaw_scaled(ax, ch, num):
    """Amplitude collapse of one aster <- saddle channel: GNN range 36, F(r; zeta) / A(zeta), all zeta."""
    G = MS.npload(RC36)
    T, r, zt = G["T"], G["r"].astype(float), G["zetas"].astype(float)
    assert T.shape[1:3] == (7, 7) and T.shape[-1] == r.size, T.shape
    a, b = TB_IDX[ch]
    F = V * T[:, a, b]
    win = SCALE_WIN[ch]
    A, err = collapse(F, L * r, zt, win)
    m = r >= 2.0
    if win[0] > L * 2.0:
        ax.axvspan(0, win[0], color=S.MUTED, alpha=0.15, lw=0)
    cz = S.ramp(S.BLUE_RAMP, len(zt), 0.15, 1.0)
    for zi, z in enumerate(zt):
        if z not in ZSEL:
            ax.plot(L * r[m], F[zi, m] / A[zi], color=cz[zi], lw=0.6, alpha=0.8, zorder=2)
    for k, z in enumerate(ZSEL):
        zi = int(np.argmin(np.abs(zt - z)))
        ax.plot(L * r[m], F[zi, m] / A[zi], color=ZC[k], lw=1.6, zorder=3)
    p = float(np.polyfit(np.log(zt), np.log(A), 1)[0])
    num[f"collapse_{ch}"] = dict(ref_zeta=REF_Z, window_pde=list(win), zeta=zt.tolist(), A=A.tolist(),
                                 shape_error=err.tolist(), max_shape_error=float(err.max()), A_exponent=p)
    ax.axhline(0, color=S.INK2, lw=0.6)
    ax.set_xlim(1, 12)
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(r"$F(r)\,/\,A(\zeta)$")
    ax.set_title(MS.CH_NAME[ch], fontsize=FF.TITLE - 1, loc="right")
    i50 = int(np.argmin(np.abs(zt - 50.0)))
    txt = r"$A$ fit at $r$ = %g–%g" % win + "\n" + r"$A(50)$ = %.2f" % A[i50] + "\n" + \
        "shape error ≤ %.0f%%" % (100 * err.max())
    if ch == "in<-sad":
        txt = r"$c_{\rm in}$ = 4.25–6.5" + "\n" + txt
    MS.note(ax, 0.97, 0.05, txt, ha="right", va="bottom", fontsize=TINY)


def panel_pairlaw(ax, ch, num, cin_note_y=0.05, desert=False):
    """F(r) of one aster <- saddle channel: GNN range 36 (lines) and pair-kernel fit range 36 (diamonds).
    desert=True (mb_pairlaws_zeta_c): do not draw the data desert, i.e. the node bins [k - 0.5, k + 0.5) cells
    with fewer than 0.05 (receiver, saddle) pairs per frame at that zeta (support from
    scripts/tb_fit_gap/pairlaw_forms.py, forms.json key "desert"); the line starts at the first supported bin."""
    sup = None
    if desert:
        R = json.load(open(FORMS_JSON))
        sup = (np.array(R["desert"]["support"][ch]), np.array(R["zeta"], float),
               float(R["desert"]["thresh_pairs_per_frame"]))
        num.setdefault("desert_rmin_pde", {})[ch] = {}
    G = MS.npload(RC36)
    T, r, zt = G["T"], G["r"].astype(float), G["zetas"].astype(float)
    assert T.shape[1:3] == (7, 7) and T.shape[-1] == r.size, T.shape
    a, b = TB_IDX[ch]
    D = MS.npload(MS.DATA, "tb_table.npz")
    ci = [str(c) for c in D["channels"]].index(ch)
    W, se, nodes, zf = D["W"][:, ci], D["se"][:, ci], D["nodes"].astype(float), D["zetas"].astype(float)
    for k, z in enumerate(ZSEL):
        zi, fi = int(np.argmin(np.abs(zt - z))), int(np.argmin(np.abs(zf - z)))
        m = r >= 2.0
        mm = (nodes >= 2) & (nodes <= 24)
        if sup is not None:
            s_ = sup[0][int(np.argmin(np.abs(sup[1] - z)))]          # pairs per frame on nodes 1..36 cells
            good = s_ >= sup[2]
            k0 = int(np.flatnonzero(good)[0])                         # first supported node (desert is at short r)
            m &= r >= nodes[k0] - 0.5
            mm &= np.interp(nodes, np.arange(1.0, len(s_) + 1.0), good.astype(float)) > 0.5
            num["desert_rmin_pde"][ch][f"{z:g}"] = float(L * (nodes[k0] - 0.5))
        ax.plot(L * r[m], V * T[zi, a, b, m], color=ZC[k], lw=1.6, zorder=3)
        ax.errorbar(L * nodes[mm], V * W[fi, mm], yerr=V * se[fi, mm], fmt="D", ms=3.0, color=ZC[k], mfc="white",
                    lw=0.7, capsize=0, zorder=2)
    # GNN / fit over all zeta, r = 3-16 cells, determined nodes
    rat = []
    for fi, z in enumerate(zf):
        zi = int(np.argmin(np.abs(zt - z)))
        g = np.interp(nodes, r, T[zi, a, b])
        m = (nodes >= 3) & (nodes <= 16) & (np.abs(W[fi]) > 3 * se[fi])
        rat += list(g[m] / W[fi, m])
    med = float(np.median(rat))
    num[f"gnn_over_fit_{ch}"] = dict(median=med, n=len(rat))
    ax.axhline(0, color=S.INK2, lw=0.6)
    ax.set_xlim(1, 12)
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(r"$F(r)$")
    ax.set_title(MS.CH_NAME[ch], fontsize=FF.TITLE - 1, loc="right")
    if ch == "in<-sad":                                  # GNN / fit ratio: in num only, not on the panel
        if cin_note_y is not None:                       # None: no note (c_in is given in the text)
            MS.note(ax, 0.97, cin_note_y, r"$c_{\rm in}$ = 4.25–6.5", ha="right", va="bottom", fontsize=TINY)


def fig_pairlaws_scaled(num):
    """Separate figure: amplitude collapse of the two GNN aster <- saddle laws, (a) and (b) only."""
    fig, axs = plt.subplots(1, 2, figsize=(S.COL2 * 2 / 3, 3.15))
    panel_pairlaw_scaled(axs[0], "in<-sad", num)
    MS.label(axs[0], "(a)")
    panel_pairlaw_scaled(axs[1], "out<-sad", num)
    MS.label(axs[1], "(b)")
    hh = [Line2D([], [], color=ZC[k], lw=1.8, label=rf"$\zeta={z:g}$") for k, z in enumerate(ZSEL)]
    hh += [Line2D([], [], color=ZC[1], lw=0.6, alpha=0.8, label=r"other $\zeta$ (15–47)")]
    fig.legend(handles=hh, ncol=len(hh), loc="upper center", fontsize=SMALL - 0.5, frameon=False, handlelength=1.4,
               columnspacing=0.9, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8)
    S.save(fig, HERE, "mb_pairlaws_zeta_scaled")


# "2x2": (a) in <- sad, (b) out <- sad, (c) attraction against zeta, (d) closing share; the zeta
#        exponents and the screening lengths go only to figure_numbers.json (for the text).
# "3x2" / "2x3": the six-panel figure (d = zeta exponents, e = screening lengths, f = closing share).
FIG4_LAYOUT = "2x2"
def panel_pull_zc(ax, num):
    """(d) of mb_pairlaws_zeta_c: in-aster <- saddle -F(r = 2) against zeta * c_in, with the measured mean c
    of each bin (make_pull_scaling_figure.load_points), points coloured by zeta with the blue zeta ramp of
    (a, b), and the joint fit -F = e^a zeta^b c^d drawn at zeta = 10 and 50 over the c range of the points
    at that zeta. Two separate lines: -F does not depend on zeta and c_in only through zeta * c_in."""
    pts, _ = PSF.load_points()
    z = np.array([p["zeta"] for p in pts])
    c = np.array([p["c"] for p in pts])
    f = np.array([p["f"] for p in pts])
    sd = np.array([p["sd"] for p in pts])
    coef, _ = PSF.wls(np.stack([np.ones_like(z), np.log(z), np.log(c)], 1), np.log(f), (f / sd) ** 2)
    a, b, d = (float(v) for v in coef)
    zs = sorted(set(z))
    col = dict(zip(zs, S.ramp(S.BLUE_RAMP, len(zs), 0.15, 1.0)))   # zeta 10 and 50 = the colours of (a, b)
    for zz in zs:
        m = z == zz
        ax.errorbar(zz * c[m], f[m], yerr=sd[m], fmt="o", ms=3.4, color=col[zz], mec="white", mew=0.4, lw=0.7,
                    capsize=0, zorder=3)
    for zz in (10.0, 50.0):
        m = z == zz
        cg = np.geomspace(c[m].min(), c[m].max(), 20)
        ax.plot(zz * cg, np.exp(a) * zz ** b * cg ** d, "-", color=col[zz], lw=1.8, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8 * (z * c).min(), 1.25 * (z * c).max())
    ax.set_ylim(0.012, 0.4)
    MS.log_ticks(ax.xaxis, [30, 100, 300])
    MS.log_ticks(ax.yaxis, [0.02, 0.05, 0.1, 0.2], ["0.02", "0.05", "0.1", "0.2"])
    ax.set_xlabel(r"$\zeta\,c_{\rm in}$")
    ax.set_ylabel(r"$-F(r{=}2)$" if PDE_UNITS else r"$-F(r/L{=}0.02)$")   # 2026-11-18: r/L; 2026-11-23: --pde_units
    ax.set_title(MS.CH_NAME["in<-sad"], fontsize=FF.TITLE - 1, loc="right")
    MS.note(ax, 0.04, 0.04, r"lines: $\zeta^{%.2f}\,c_{\rm in}^{%.2f}$" % (b, d), fontsize=TINY)
    num["pull_zc"] = dict(b_zeta=b, d_c=d, n_points=len(pts), zeta_lines=[10.0, 50.0])


# Insets of (a) and (b) of mb_pairlaws_zeta_c: error of the 1/r, 1/r^p and Yukawa fits of the pair law.
FORMS_JSON = os.path.join(ROOT, "results", "tb_fit_gap", "active", "pairlaw_forms", "forms.json")
INSET_ERR = [0.50, 0.14, 0.47, 0.40]            # axes fraction; the same size in (a) and (b)
CIN_NOTE_Y_WITH_INSET = 0.62                    # (a): the c_in note goes above the inset
# only the two laws with a physical origin (2D elastic 1/r, screened kappa K1); the free power r^-p is
# in forms.json but not in the inset (user request 2026-11-17; old 3-bar version: ("P", r"$1/r^{p}$"))
ERR_FORMS = (("C", r"$1/r$"), ("K", "Yukawa"))
MSE_YLIM = (3e-6, 3e-2)                         # log axis of the MSE insets, the same in (a) and (b)
SYM_RMIN = 0.7                                  # PDE: (a, b) of mb_pairlaws_zeta_c start above this r
BOX_L = 100.0                                   # box size in model lengths: mb_pairlaws_zeta_c draws r / L
PDE_UNITS = False                               # --pde_units (2026-11-23): draw r in PDE units, not r / L
OUTDIR = HERE                                   # --outdir (2026-11-23)


def inset_fit_error(ax, ch, num, legend=False):
    """Inset (mb_pairlaws_zeta_c only): MSE = mean (F - fit)^2 of the forms in ERR_FORMS (1/r and Yukawa = 2D
    screened Coulomb, A kappa K1(kappa r)) fitted to one aster <- saddle law, from scripts/tb_fit_gap/pairlaw_forms.py
    (results/tb_fit_gap/active/pairlaw_forms/forms.json, keys gnn.mse_u and data.mse_u). Filled = two-body GNN
    rc36, open = pair-kernel fit. The fits use uniform weights, so each fit minimizes this MSE (Yukawa contains
    1/r, so its MSE is <= 1/r). Data-desert nodes are left out. Bars = median over the 12 zeta (10-50), whiskers
    = min-max over zeta. Log axis, the same in (a) and (b). F in PDE velocity (mu = 1). Fit window (PDE):
    in <- sad r = 2-12, out <- sad r = 1-6. legend=True: key above the inset."""
    R = json.load(open(FORMS_JSON))
    wn = R["main"][ch]
    rows = R["channels"][ch]["windows"][wn]
    ins = ax.inset_axes(INSET_ERR)
    x = np.arange(len(ERR_FORMS))
    w, dx = 0.36, 0.19
    out = dict(window_pde=wn, forms=[f for f, _ in ERR_FORMS], zeta=[r["zeta"] for r in rows])
    for k, (key, lab, fc) in enumerate((("gnn", "two-body GNN", S.INK2), ("data", "pair-kernel fit", "white"))):
        e = np.array([[r[key]["mse_u"][f] for f, _ in ERR_FORMS] for r in rows])     # (zeta, form)
        med, lo, hi = np.median(e, 0), e.min(0), e.max(0)
        xx = x + (2 * k - 1) * dx
        ins.bar(xx, med - MSE_YLIM[0], width=w, bottom=MSE_YLIM[0], color=fc, edgecolor=S.INK2, lw=0.7, label=lab,
                zorder=2)
        ins.errorbar(xx, med, yerr=[med - lo, hi - med], fmt="none", ecolor=S.INK, lw=0.6, capsize=0, zorder=3)
        out[key] = dict(median=med.tolist(), min=lo.tolist(), max=hi.tolist(), per_zeta=e.tolist())
    num.setdefault("fit_mse_inset", {})[ch] = out
    ins.set_yscale("log")
    ins.set_ylim(*MSE_YLIM)
    ins.set_xlim(-0.6, len(ERR_FORMS) - 0.4)
    ins.set_xticks(x)
    ins.set_yticks([1e-5, 1e-4, 1e-3, 1e-2])
    ins.yaxis.set_minor_locator(MS.NullLocator())
    ins.tick_params(labelsize=FF.INSET_TICK - 1, pad=1.5)
    ins.set_xticklabels([lab for _, lab in ERR_FORMS], fontsize=FF.INSET_TICK - 1.5)
    ins.tick_params(axis="x", length=0)
    ins.set_ylabel("MSE", fontsize=FF.INSET_LABEL - 1, labelpad=1)
    if legend:                                   # above the inset, in the empty part of the panel
        ins.legend(fontsize=FF.INSET_TICK - 1.5, frameon=False, loc="lower right", bbox_to_anchor=(1.02, 1.0),
                   handlelength=0.9, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)


PAIR_ATT = {"in-sad": (("in<-sad", "sad<-in"), S.ORANGE, "o", "in-aster – saddle"),
            "out-sad": (("out<-sad", "sad<-out"), S.AQUA, "s", "out-aster – saddle")}


def panel_pair_attraction(ax, num):
    """(c) of mb_pairlaws_zeta_c (2026-11-19 version). Non-directional attraction
    -F_pair(r = 2) = -(F(aster <- saddle) + F(saddle <- aster)) / 2 against zeta = 10-50, at the in-aster
    c_in bin 4.25-6.5 of (a, b). Filled symbols + line: the sign-law two-body GNN of (a, b)
    (tb_table_TB-8k_rc36_sign.npz). Open symbols: the pair-kernel fit of the same bin (the diamonds of (a, b)),
    error = leave-one-seed-out jackknife of the sum of the two directions.
    The old (c) (model-free kernels over all frames, numbers.json "F4", zeta = 0.25-50, all c_in) is kept in
    figure_numbers.json key "pair_attraction_r2_allframes"; it mixes the zeta effect with the rise of c_in."""
    import make_pairlaw_symmetric_figure as PSYM         # noqa: E402  (sign-law GNN table + kernel fit)
    ctx = PSYM.load_context(sign=True)
    F4 = MS.jload(MS.MBP, "contractility", "numbers.json")["F4"]
    num["pair_attraction_r2_allframes"] = {}
    num["pair_attraction_r2"] = {}
    for pn, ((c1, c2), col, mk, lab) in PAIR_ATT.items():
        d1, d2 = F4[c1], F4[c2]
        zz = np.array(d1["zeta"], float)
        f = 0.5 * V * (np.array(d1["minus_F4"], float) + np.array(d2["minus_F4"], float))
        e = 0.5 * V * np.hypot(np.array(d1["sd"], float), np.array(d2["sd"], float))
        num["pair_attraction_r2_allframes"][pn] = dict(zeta=zz.tolist(), minus_F_pair=f.tolist(), sd=e.tolist())
        ia, ib = PSYM.PAIRS[pn][:2]
        zg, zk = np.asarray(ctx["zt"], float), np.asarray(ctx["zs"], float)
        g = 0.5 * V * (ctx["T"][:, ia[0], ia[1]] + ctx["T"][:, ib[0], ib[1]])            # (zeta, r)
        fg = np.array([-np.interp(2.0, L * ctx["r"], g[k]) for k in range(len(zg))])
        Fk = 0.5 * V * (ctx["Wf"][:, ia[0], ia[1]] + ctx["Wf"][:, ib[0], ib[1]])         # (zeta, node)
        Fl = 0.5 * V * (ctx["Wloo"][:, :, ia[0], ia[1]] + ctx["Wloo"][:, :, ib[0], ib[1]])
        sk = PSYM.jk_se(Fl)
        fk = np.array([-np.interp(2.0, L * ctx["nodes"], Fk[k]) for k in range(len(zk))])
        ek = np.array([np.interp(2.0, L * ctx["nodes"], sk[k]) for k in range(len(zk))])
        okk = fk > 0
        ax.errorbar(zk[okk], fk[okk], yerr=np.minimum(ek[okk], 0.9 * fk[okk]), fmt=mk, ls="none", color=col,
                    ms=3.8, mfc="white", mec=col, mew=0.8, lw=0.8, capsize=0, zorder=2)
        okg = fg > 0
        ax.plot(zg[okg], fg[okg], marker=mk, ls="-", color=col, ms=3.4, mfc=col, mec=col, lw=1.2, zorder=3,
                label=lab)
        sg = float(np.polyfit(np.log(zg[okg]), np.log(fg[okg]), 1)[0])
        sf = float(np.polyfit(np.log(zk[okk]), np.log(fk[okk]), 1, w=fk[okk] / ek[okk])[0])
        num["pair_attraction_r2"][pn] = dict(c_in_bin=[4.25, 6.5], zeta=zg.tolist(), minus_F_gnn=fg.tolist(),
                                             zeta_kernel=zk.tolist(), minus_F_kernel=fk.tolist(),
                                             sd_kernel=ek.tolist(), gnn_exponent_ols=sg,
                                             kernel_exponent_wls=sf,
                                             gnn_ratio_10_over_50=float(fg[0] / fg[-1]),
                                             kernel_ratio_10_over_50=float(fk[0] / fk[-1]))
        print(f"(c) {pn}: GNN exp {sg:.3f} (10/50 ratio {fg[0] / fg[-1]:.2f}); kernel exp {sf:.3f} "
              f"(ratio {fk[0] / fk[-1]:.2f})", flush=True)
    h = [Line2D([], [], color=PAIR_ATT[k][1], marker=PAIR_ATT[k][2], ms=3.4, lw=1.2, label=PAIR_ATT[k][3])
         for k in PAIR_ATT]
    h += [Line2D([], [], color=S.INK2, marker="o", ms=3.4, lw=1.2, label="two-body GNN"),
          Line2D([], [], color=S.INK2, marker="o", ms=3.8, ls="none", mfc="white", mew=0.8, label="pair-kernel fit")]
    ax.set_xscale("log")
    ax.set_xlim(8.5, 58)
    MS.log_ticks(ax.xaxis, [10, 20, 50], ["10", "20", "50"])
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 6.0)                               # room for the key above the data
    MS.log_ticks(ax.yaxis, [0.01, 0.1], ["0.01", "0.1"])
    ax.set_xlabel(r"$\zeta$")
    ax.set_ylabel(r"$-F_{\rm pair}(r{=}2)$" if PDE_UNITS else r"$-F_{\rm pair}(r/L{=}0.02)$")
    ax.legend(handles=h, fontsize=TINY, frameon=False, loc="upper right", handlelength=1.6, borderaxespad=0.3,
              labelspacing=0.25)


def fig_pairlaws(num, d_panel="Q", name="mb_pairlaws_zeta"):
    """d_panel (2x2 layout only): "Q" = closing share of the aster (Fig. 4); "zetac" = in-aster pull
    against zeta * c_in (mb_pairlaws_zeta_c), with the fit-error insets in (a) and (b)."""
    six = FIG4_LAYOUT in ("3x2", "2x3")
    narrow = FIG4_LAYOUT in ("3x2", "2x2")               # 5 in wide: legends in short rows
    if FIG4_LAYOUT == "2x2":
        fig, axs = plt.subplots(2, 2, figsize=(5.0, 6.4))
    elif FIG4_LAYOUT == "3x2":
        fig, axs = plt.subplots(3, 2, figsize=(5.0, 9.3))
    else:
        fig, axs = plt.subplots(2, 3, figsize=(S.COL2, 5.9))
    A = list(axs.flat)                                   # the panels in reading order for every layout
    err_insets = d_panel == "zetac" and not six
    if err_insets and FIG4_LAYOUT == "2x2":
        fig.set_size_inches(5.0, 5.2)                    # square panels (set_box_aspect below): less height
    if err_insets:
        # 2026-11-18 (user request): (a, b) of mb_pairlaws_zeta_c = the symmetric pair laws of the SIGN-LAW
        # two-body GNN with the symmetric pair-kernel fit, r > SYM_RMIN, desert faint, 1/r and Yukawa fits to
        # the GNN lines and their MSE insets (make_pairlaw_symmetric_figure.draw_panel). The fit curves are
        # not drawn (2026-11-18 user request), only the MSE insets. The old panels
        # (one-way laws, free GNN) are panel_pairlaw + inset_fit_error; Fig. 4 still uses panel_pairlaw.
        import make_pairlaw_symmetric_figure as PSYM     # noqa: E402  (loads the pair-kernel fit)
        ctx = PSYM.load_context(sign=True)
        for ax, pn in zip(A[:2], ("in-sad", "out-sad")):
            e, fe = PSYM.draw_panel(ax, pn, ctx, allr=True, rmin=SYM_RMIN, fits=True, fit_lines=False,
                                    xs=1.0 if PDE_UNITS else BOX_L)   # x = r / L (2026-11-18); r (--pde_units)
            num.setdefault("sym_sign_panels", {})[pn] = dict(laws=e, fits=fe)
    else:
        panel_pairlaw(A[0], "in<-sad", num)
        panel_pairlaw(A[1], "out<-sad", num)
    if err_insets:
        panel_pair_attraction(A[2], num)                 # mb_pairlaws_zeta_c: combined (non-directional) law
    else:
        MS.panel_attraction_vs_zeta(A[2], num, ratio_note=False, zeta0=False)
        A[2].set_ylabel(r"$-F(r{=}2)$")                   # no word "attraction"; -F > 0 on the log axis
    if six:
        MS.panel_zeta_exponents(A[3], num, gnn_note=False)
        MS.note(A[3], 0.97, 0.86, r"lines: $\zeta^{p}$", ha="right", va="top", fontsize=TINY)
        MS.panel_screening_length(A[4], num, unresolved=False)
        close_ax = A[5]
    else:
        # no panel: the panel functions only put the zeta exponents and the screening lengths into num
        fx, ax2 = plt.subplots(1, 2)
        MS.panel_zeta_exponents(ax2[0], num, gnn_note=False)
        MS.panel_screening_length(ax2[1], num, unresolved=False)
        plt.close(fx)
        close_ax = A[3]
    if d_panel == "zetac" and not six:
        panel_pull_zc(A[3], num)                         # no Q (non-reciprocity) in this figure
    else:
        MS.panel_closing_share(close_ax, num, kernels=False)   # only the pair-kernel fit over all frames
        # y label: Q = F_{a<-s} / (F_{a<-s} + F_{s<-a}), the closing share of the aster (defined in the caption)
        close_ax.set_ylabel(r"$Q$")
    for ax, s in zip(A, ("(a)", "(b)", "(c)", "(d)", "(e)", "(f)")):
        MS.label(ax, s)
    if err_insets:                                       # 2026-11-18: square panels in mb_pairlaws_zeta_c
        for ax in A:
            ax.set_box_aspect(1)
    hh = [Line2D([], [], color=ZC[k], lw=1.8, label=rf"$\zeta={z:g}$") for k, z in enumerate(ZSEL)]
    hh += [Line2D([], [], color=S.INK2, lw=1.4,
                  label="two-body GNN (sign law)" if err_insets else "two-body GNN"),
           Line2D([], [], color=S.INK2, ls="none", marker="D", mfc="white", ms=4, label="pair-kernel fit")]
    # 2026-11-18: no fit curves (MSE insets only); mb_pairlaws_zeta_c has no "(c):" legend (key inside (c))
    leg2, top = (0.44, 0.50) if err_insets else (0.44, 1.05)
    # (c) and the filled symbols of (d) are also pair-kernel fits (at fixed mean defect spacing); their
    # symbols are the channel symbols of the second legend, so no own entry (caption explains filled/open)
    hc = [Line2D([], [], color=MS.CH_STYLE[c][0], ls=MS.CH_STYLE[c][1], marker=MS.CH_STYLE[c][2], ms=4.5,
                 mfc=MS.CH_STYLE[c][0] if MS.CH_STYLE[c][3] else "white", label=MS.CH_NAME[c])
          for c in ("in<-sad", "sad<-in", "out<-sad", "sad<-out")]
    if narrow:
        H = fig.get_figheight()                          # keep the legends at a fixed distance in inches
        fig.legend(handles=hh, ncol=3, loc="upper center", fontsize=SMALL - 0.5, frameon=False, handlelength=1.4,
                   columnspacing=0.9, handletextpad=0.4, labelspacing=0.3, bbox_to_anchor=(0.5, 1.0))
        if not err_insets:
            fig.legend(handles=hc, ncol=2, loc="upper center", fontsize=SMALL - 0.5, frameon=False,
                       handlelength=1.8, columnspacing=0.9, labelspacing=0.3,
                       title="(c), (d):" if six else "(c):", title_fontsize=SMALL - 0.5,
                       bbox_to_anchor=(0.5, 1 - leg2 / H))
        fig.tight_layout(rect=(0, 0, 1, 1 - top / H), w_pad=0.8, h_pad=0.6 if err_insets else 1.6)
    else:
        fig.legend(handles=hh, ncol=6, loc="upper center", fontsize=SMALL - 0.5, frameon=False, handlelength=1.4,
                   columnspacing=0.9, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
        fig.legend(handles=[Line2D([], [], ls="none", label="(c), (d):")] + hc, ncol=5, loc="upper center",
                   fontsize=SMALL - 0.5, frameon=False, handlelength=1.8, columnspacing=0.9,
                   bbox_to_anchor=(0.5, 0.962))
        fig.tight_layout(rect=(0, 0, 1, 0.915), w_pad=0.8, h_pad=1.0)
    S.save(fig, OUTDIR, name)


# =============================================================================
# Fig. 5
# =============================================================================
def panel_lengths(ax, num):
    """Screening lengths against zeta: pair force at low zeta (data), medium response, pair laws."""
    ceil = 16.0
    ax.axhspan(ceil * 0.88, 60, color=S.MUTED, alpha=0.15, lw=0)
    # c-screening of the in-aster <- saddle pair force at low zeta (model-free kernels, bands 3 and 4)
    rows = MS.read_csv(ROOT, "scratch", "conc_dx01_lowzeta", "analysis", "screening_test", "followup",
                       "ratio_lengths.csv")
    th, rat = {}, []
    for band, mk in (("3", "o"), ("4", "s")):
        rr = [q for q in rows if q["band"] == band]
        z = np.array([float(q["zeta"]) for q in rr])
        lam = L * np.array([float(q["lam_fit_A1"]) for q in rr])
        lo = L * np.array([float(q["lam_lo"]) for q in rr])
        hi = L * np.array([float(q["lam_hi"]) for q in rr])
        for q in rr:
            th[float(q["zeta"])] = L * float(q["lam_th"])
        rat += list(lam / np.array([th[v] for v in z]))
        ax.errorbar(z, lam, yerr=[lam - lo, hi - lam], fmt=mk, ms=4.5, color=S.AQUA,
                    mfc=S.AQUA if band == "3" else "white", lw=0.9, capsize=0)
    zt = np.array(sorted(th))
    ax.plot(zt, [th[v] for v in zt], "--", color=S.INK2, lw=1.1)
    num["lowzeta_lambda_over_theory"] = [float(min(rat)), float(max(rat))]
    # medium response length (phase-field probe, t = 3)
    med = MS.read_csv(MS.DATA, "mb_screening_length_medium.csv")
    for arm in ("low", "full"):
        rr = [q for q in med if q["arm"] == arm and q["flag"] == "ok"]
        ax.plot([float(q["zeta"]) for q in rr], [float(q["lam"]) for q in rr], "-", marker="D", ms=3.8,
                color=S.YELLOW, lw=1.3)
    gt = [float(q["zeta"]) for q in med if q["arm"] == "low" and q["flag"] == "gt" and float(q["zeta"]) > 0]
    ax.plot(gt, np.full(len(gt), ceil), "^", ms=6, mfc="white", mec=S.YELLOW, mew=1.1)
    num["medium_length_t3"] = [[float(q["zeta"]), float(q["lam"])] for q in med if q["arm"] in ("low", "full")]
    # range of the in-aster <- saddle pair law (K1 fit at r = 2-8)
    SC = MS.npload(MS.TBG, "screening", "screening.npz")
    zl = SC["zeta"].astype(float)
    lt, okt = SC["matched__in<-sad__2-8__tb"], SC["matched__in<-sad__2-8__tb_ok"].astype(bool)
    ax.plot(zl[okt], lt[okt], "o-", ms=4, color=S.ORANGE, mec="white", mew=0.4, lw=1.2)
    ax.plot(zl[~okt], np.full((~okt).sum(), ceil), "^", ms=6, mfc="white", mec=S.ORANGE, mew=1.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.18, 60)
    ax.set_ylim(0.3, 30)
    MS.log_ticks(ax.xaxis, [0.25, 1, 10, 50])
    MS.log_ticks(ax.yaxis, [0.5, 1, 2, 4, 8, 16])
    ax.set_xlabel(r"$\zeta$")
    ax.set_ylabel("length")
    MS.note(ax, 0.03, 0.97, "not resolved", va="top", fontsize=TINY)
    ax.text(0.2, 0.42, "pair force,\nc-screened", fontsize=TINY - 0.5, color="#0f7a55", va="bottom")
    ax.text(0.2, 7.6, r"theory $\lambda_c$", fontsize=TINY - 0.5, color=S.INK2, va="bottom")
    ax.text(6.0, 0.62, "medium\nresponse", fontsize=TINY - 0.5, color="#a86f00", va="top")
    ax.text(2.2, 9.5, "pair law,\nin ← sad", fontsize=TINY - 0.5, color=S.ORANGE, va="center")


def panel_upsilon(ax, num):
    """Fig. 2 of Mondal et al. (2025) at dx = 0.1: n against Upsilon with n0 = 0."""
    rows = MS.read_csv(FIG2, "fig2_upsilon.csv")
    fits = MS.read_csv(FIG2, "fig2_n0_fits.csv")
    num["upsilon_dx01"] = {}
    for k, z in enumerate(ZSEL):
        rr = [q for q in rows if float(q["zeta"]) == z and float(q["t"]) >= 30]
        y = np.array([float(q["upsilon"]) for q in rr])
        n = np.array([float(q["n"]) for q in rr])
        t = np.array([float(q["t"]) for q in rr])
        ax.plot(y, n, "o", ms=3.2, color=ZC[k], mfc="white", mew=0.9, label=rf"$\zeta={z:g}$")
        m = t >= 100
        s = float(np.polyfit(np.log(y[m]), np.log(n[m]), 1)[0])
        f = [q for q in fits if float(q["zeta"]) == z and float(q["t_lo"]) == 100][0]
        num["upsilon_dx01"][f"{z:g}"] = dict(slope_n0_0=s, n0=float(f["n0"]), n0_p16=float(f["n0_p16"]),
                                             n0_p84=float(f["n0_p84"]), n_end=float(f["n_end"]))
    yg = np.geomspace(2e4, 6e5, 10)
    ax.plot(yg, 2.2e7 / yg, "--", color=S.INK2, lw=1.0, label=r"$\propto\Upsilon^{-1}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8e3, 1.2e6)
    ax.set_ylim(8, 1500)
    ax.set_xlabel(r"$\Upsilon=[\mathrm{d}(1/n)/\mathrm{d}t]^{-1}$")
    ax.set_ylabel(r"defect number $n$")
    ax.legend(loc="upper right", fontsize=TINY - 0.5, handlelength=1.2, labelspacing=0.15, borderaxespad=0.3)
    v = num["upsilon_dx01"]
    txt = "dx = 0.1, L = 100, " + r"$t\leq5000$" + "\nfitted " + r"$n_0$" + " = " + \
        ", ".join("%.0f" % v[f"{z:g}"]["n0"] for z in ZSEL) + r" ($\approx 0$)"
    MS.note(ax, 0.04, 0.04, txt, fontsize=TINY - 0.5)


def panel_ladder(ax, num):
    """Grid ladder (alpha = beta = 50, L = 256, Ta = 0): N(t) at dx = 1, 0.5 and 0.2."""
    runs = AB.load_runs(LADDER)
    sty = {1.0: (S.MUTED, "-"), 0.5: (S.MUTED, "--"), 0.2: (S.INK, "-")}
    num["ladder"] = []
    for r in runs:
        tb, nb = AB.log_bins(r["t"], r["n"][None, :])
        cur = AB.upsilon_curve(tb, nb[0])
        n0, _ = AB.fit_n0(cur, 1000)
        col, ls = sty[r["dx"]]
        ax.plot(r["t"], r["n"], ls, color=col, lw=1.4 if r["dx"] == 0.2 else 1.1)
        num["ladder"].append(dict(dx=r["dx"], zeta=r["zeta"], n_end=float(r["n"][-1]),
                                  n0_tlo1000=float(n0), n0_over_n_end=float(n0 / r["n"][-1]),
                                  a_late=float(AB.late_slope(r["t"], r["n"], 1000, 1e4))))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1.2e4)
    ax.set_ylim(50, 8000)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"defect number $n$")
    q = num["ladder"]
    coarse = [d["n0_over_n_end"] for d in q if d["dx"] >= 0.5]
    fine = [d["n0_over_n_end"] for d in q if d["dx"] == 0.2]
    a_c = [d["a_late"] for d in q if d["dx"] >= 0.5]
    a_f = [d["a_late"] for d in q if d["dx"] == 0.2]
    MS.note(ax, 0.97, 0.97, "L = 256, Ta = 0\n" + r"$\zeta$" + " = 10, 20, 30", ha="right", va="top",
            fontsize=TINY - 0.5)
    MS.note(ax, 0.04, 0.21, "dx = 1, 0.5 (grey):\n" + r"$n_0/n_{\rm end}$ = %.2f–%.2f" % (min(coarse), max(coarse)),
            fontsize=TINY - 0.5)
    MS.note(ax, 0.04, 0.04, "dx = 0.2 (black):\n" + r"$n_0/n_{\rm end}$ = %.2f to %.2f" % (min(fine), max(fine)),
            fontsize=TINY - 0.5, color=S.INK)
    num["ladder_summary"] = dict(coarse_n0_over_n_end=[min(coarse), max(coarse)],
                                 fine_n0_over_n_end=[min(fine), max(fine)],
                                 coarse_a_late=[min(a_c), max(a_c)], fine_a_late=[min(a_f), max(a_f)])


def fig_mediators(num):
    fig, axs = plt.subplots(2, 3, figsize=(S.COL2, 5.9))
    panel_lengths(axs[0, 0], num)
    MS.label(axs[0, 0], "(a)")
    MS.panel_pull_vs_zc(axs[0, 1], num, compact=True)
    MS.label(axs[0, 1], "(b)")
    MS.panel_pinned(axs[0, 2], num, compact=True)
    MS.label(axs[0, 2], "(c)")
    MS.panel_force_balance(axs[1, 0], num, compact=True)
    hh = [Line2D([], [], color=MS.MANY_C, ls="-", marker="o", ms=4, label="many-body"),
          Line2D([], [], color=MS.PAIR_C, ls=":", marker="s", ms=4, label="two-body")]
    axs[1, 0].legend(handles=hh, loc="lower right", fontsize=TINY - 0.5, handlelength=1.6, labelspacing=0.2,
                     borderaxespad=0.3)
    MS.label(axs[1, 0], "(d)")
    panel_upsilon(axs[1, 1], num)
    MS.label(axs[1, 1], "(e)")
    panel_ladder(axs[1, 2], num)
    MS.label(axs[1, 2], "(f)")
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    S.save(fig, HERE, "mb_mediators_arrest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="pairlaws pairlaws_c pairlaws_scaled mediators")
    ap.add_argument("--pde_units", action="store_true", help="lengths in PDE units, not r/L")
    ap.add_argument("--outdir", default=HERE)
    a = ap.parse_args()
    global PDE_UNITS, OUTDIR
    PDE_UNITS, OUTDIR = a.pde_units, a.outdir
    S.apply()
    FF.apply()
    fn = os.path.join(OUTDIR, "figure_numbers.json")
    allnums = json.load(open(fn)) if os.path.exists(fn) else {}
    for name, key, f in (("pairlaws", "zetastory_fig4", fig_pairlaws),
                         ("pairlaws_c", "zetastory_fig4_c",
                          lambda n: fig_pairlaws(n, d_panel="zetac", name="mb_pairlaws_zeta_c")),
                         ("pairlaws_scaled", "zetastory_fig4_scaled", fig_pairlaws_scaled),
                         ("mediators", "zetastory_fig5", fig_mediators)):
        if a.only and name not in a.only:
            continue
        num = {}
        f(num)
        allnums[key] = num
        print(f"[fig] {name} done", flush=True)
        for k in ("collapse_in<-sad", "collapse_out<-sad"):
            if k in num:
                c = num[k]
                print(k, "A_exponent %.3f max_shape_error %.3f" % (c["A_exponent"], c["max_shape_error"]),
                      " ".join("%g:%.3f/%.3f" % t for t in zip(c["zeta"], c["A"], c["shape_error"])))
        print(json.dumps({k: v for k, v in num.items() if k in ("gnn_over_fit_in<-sad", "gnn_over_fit_out<-sad",
                                                                 "ladder_summary", "upsilon_dx01",
                                                                 "lowzeta_lambda_over_theory")}, indent=1))
    json.dump(allnums, open(fn, "w"), indent=1,
              default=lambda o: None if not isinstance(o, np.generic) else o.item())
    print("numbers ->", fn)


if __name__ == "__main__":
    main()
