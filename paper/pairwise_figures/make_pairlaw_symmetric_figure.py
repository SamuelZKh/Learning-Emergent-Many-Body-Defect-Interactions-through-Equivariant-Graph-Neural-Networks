#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_pairlaw_symmetric_figure.py
#
# Pipeline stage : 6 Figures
# Paper use      : Pair-law panels (helper of Fig. pair laws)
# Imported by    : paper/pairwise_figures/make_zeta_story_figures.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""mb_pairlaws_symmetric: the aster-saddle pair laws without the direction (2026-11-17 user request).

F_pair(r) = (F(aster <- saddle) + F(saddle <- aster)) / 2, the reciprocal (central) part of the two
one-way laws of mb_pairlaws_zeta_c (a, b). The closing speed of the pair is 2 F_pair (mu = 1).
F < 0 = attraction. PDE units (r = 0.5 x cells, F = (0.5 / 0.3) x cells per frame).

  (a) in-aster - saddle  (in-aster c 4.25-6.5, the bin of mb_pairlaws_zeta_c (a))
  (b) out-aster - saddle
Lines: two-body GNN, range 36 cells (tb_table_TB-8k_rc36.npz). Diamonds: pair-kernel fit, seeds 1-4
(full solve of the per-seed normal equations, scripts/tb_fit_gap/pairlaw_forms.load_data); error bar =
leave-one-seed-out jackknife of the SUM of the two channels (keeps their correlation). The data desert
(< 0.05 aster-saddle pairs per frame at that zeta, forms.json key "desert", the in-aster / out-aster
receiver count) is not drawn, as in mb_pairlaws_zeta_c.
The script reads stored results only. Numbers go to figure_numbers.json, key "pairlaws_symmetric".

  srun -p standard -N1 -c 2 --mem=8G -t 00:20:00 python3 paper/pairwise_figures/make_pairlaw_symmetric_figure.py [--sign]
  --sign: GNN lines from the sign-law two-body GNN (results/tb_fit_gap/sign_test) -> mb_pairlaws_symmetric_sign
  --allr: whole range r = 0.25-18 PDE, desert nodes faint -> file name + "_allr"
  --rmin X (with --allr): only r > X PDE -> file name + "_rmin<X>"
  --fits: 1/r and Yukawa fits to the GNN lines (r > rmin, to 18) + MSE bar insets -> file name + "_fits"
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "paper", "summary_figures"))
import make_summary_figures as MS                        # noqa: E402  (style)
sys.path.insert(0, os.path.join(ROOT, "scripts", "tb_fit_gap"))
import pairlaw_forms as PF                               # noqa: E402  (data fit + LOO, paths)

S, FF, plt = MS.S, MS.FF, MS.plt
from matplotlib.lines import Line2D                      # noqa: E402

L, V, SMALL = MS.L, MS.V, MS.SMALL
ZSEL = (10.0, 30.0, 50.0)
ZC = S.ramp(S.BLUE_RAMP, 3, 0.15, 1.0)
# pair -> ((aster, saddle) index of aster <- saddle, (saddle, aster) index of saddle <- aster, support key, title)
PAIRS = {"in-sad": ((3, 6), (6, 3), "in<-sad", "in-aster – saddle"),
         "out-sad": ((0, 6), (6, 0), "out<-sad", "out-aster – saddle")}


def jk_se(loo):
    n = loo.shape[0]
    return np.sqrt((n - 1) / n * np.sum((loo - loo.mean(0, keepdims=True)) ** 2, axis=0))


SIGN_TABLE = os.path.join(ROOT, "results", "tb_fit_gap", "sign_test", "table", "tb_table_TB-8k_rc36_sign.npz")


FIT_RMAX = 18.0                     # PDE, the table range
INSET_FIT = [0.42, 0.13, 0.54, 0.42]


def add_fits(ax, T, r, zt, ia, ib, rlo, lines=True, xs=1.0):
    """--fits (2026-11-18): least-squares fits of 1/r and Yukawa (A kappa K1(kappa r), pairlaw_forms.fit 'C'
    and 'K', uniform weights, so each fit minimizes the MSE) to the GNN pair law on r in (rlo, FIT_RMAX] PDE,
    for every zeta of the table. Thin lines at ZSEL (dotted 1/r, dashed Yukawa). Inset: MSE bars, median over
    zeta, whiskers min-max, log axis. Returns the numbers."""
    rr = L * r
    m = (rr > rlo) & (rr <= FIT_RMAX)
    x, u = rr[m], np.ones(int(m.sum()))
    mse, lam = {"C": [], "K": []}, []
    for ti, z in enumerate(zt):
        y = (0.5 * V * (T[ti, ia[0], ia[1]] + T[ti, ib[0], ib[1]]))[m]
        fc, fk = PF.fit("C", x, y, u), PF.fit("K", x, y, u)
        mse["C"].append(float(np.mean((y - fc[2]) ** 2)))
        mse["K"].append(float(np.mean((y - fk[2]) ** 2)))
        lam.append(float(fk[0]["lambda"]))
        if lines and any(abs(z - zz) < 1e-6 for zz in ZSEL):          # lines=False: inset only
            k = [abs(z - zz) < 1e-6 for zz in ZSEL].index(True)
            ax.plot(x / xs, fc[2], color=ZC[k], lw=0.9, ls=":", zorder=4)
            ax.plot(x / xs, fk[2], color=ZC[k], lw=0.9, ls="--", zorder=4)
    e = np.array([mse["C"], mse["K"]]).T                     # (zeta, form)
    med, lo, hi = np.median(e, 0), e.min(0), e.max(0)
    ins = ax.inset_axes(INSET_FIT)
    xb = np.arange(2)
    ins.bar(xb, med, width=0.55, color=S.INK2, edgecolor=S.INK2, lw=0.7, zorder=2)
    ins.errorbar(xb, med, yerr=[med - lo, hi - med], fmt="none", ecolor=S.INK, lw=0.6, capsize=0, zorder=3)
    ins.set_yscale("log")
    ins.set_ylim(10 ** np.floor(np.log10(lo.min())), 10 ** np.ceil(np.log10(hi.max())))
    ins.set_xlim(-0.6, 1.6)
    ins.set_xticks(xb)
    ins.set_xticklabels([r"$1/r$", "Yukawa"], fontsize=FF.INSET_TICK - 1.5)
    ins.tick_params(labelsize=FF.INSET_TICK - 1, pad=1.5)
    ins.tick_params(axis="x", length=0)
    ins.set_ylabel("MSE", fontsize=FF.INSET_LABEL - 1, labelpad=1)
    return dict(window_pde=[rlo, FIT_RMAX], zeta=zt.tolist(), mse_1_over_r=mse["C"], mse_yukawa=mse["K"],
                yukawa_lambda=lam, median=med.tolist(), min=lo.tolist(), max=hi.tolist())


def load_context(sign=False):
    """Inputs of draw_panel: the pair-kernel fit (full + leave-one-seed-out), the GNN lone-pair table
    (sign-law or free rc36) and the desert support (forms.json)."""
    zs, Wf, Wloo, _, _ = PF.load_data()
    G = np.load(SIGN_TABLE if sign else PF.RC36)
    R = json.load(open(os.path.join(PF.OD, "forms.json")))
    return dict(zs=zs, Wf=Wf, Wloo=Wloo, T=G["T"], r=G["r"].astype(float), zt=G["zetas"].astype(float), R=R,
                thr=float(R["desert"]["thresh_pairs_per_frame"]), nodes=PF.G.NODES)


def draw_panel(ax, pn, ctx, allr=False, rmin=None, fits=False, title_size=None, fit_lines=True, xs=1.0):
    """xs (2026-11-18): the drawn x is r / xs (xs = 100: r in units of the box size L); rmin and the fit
    window stay in model lengths, and the returned numbers stay in model lengths.
    One panel (pair pn of PAIRS): symmetric GNN law (lines) and symmetric pair-kernel fit (diamonds);
    options as in main(). Returns (numbers per zeta, fit numbers or None). Also used by
    make_zeta_story_figures.py for (a, b) of mb_pairlaws_zeta_c (2026-11-18)."""
    zs, Wf, Wloo, T, r, zt, R, thr, nodes = (ctx[k] for k in ("zs", "Wf", "Wloo", "T", "r", "zt", "R", "thr",
                                                              "nodes"))
    ia, ib, sk, title = PAIRS[pn]
    sup = np.array(R["desert"]["support"][sk])
    F = 0.5 * V * (Wf[:, ia[0], ia[1]] + Wf[:, ib[0], ib[1]])                # (zeta, node)
    Floo = 0.5 * V * (Wloo[:, :, ia[0], ia[1]] + Wloo[:, :, ib[0], ib[1]])    # (seed, zeta, node)
    se = jk_se(Floo)
    entry = {}
    for k, z in enumerate(ZSEL):
        zi, ti = int(np.argmin(np.abs(zs - z))), int(np.argmin(np.abs(zt - z)))
        good = sup[zi] >= thr
        k0 = int(np.flatnonzero(good)[0])
        m = np.ones_like(r, bool) if allr else (r >= 2.0) & (r >= nodes[k0] - 0.5)
        nk = (L * nodes > rmin) if (allr and rmin is not None) else np.ones_like(nodes, bool)
        if allr and rmin is not None:
            m &= L * r > rmin
        g = 0.5 * V * (T[ti, ia[0], ia[1]] + T[ti, ib[0], ib[1]])
        ax.plot(L * r[m] / xs, g[m], color=ZC[k], lw=1.6, zorder=3)
        mm = (good & nk) if allr else (nodes >= 2) & (nodes <= 24) & good
        ax.errorbar(L * nodes[mm] / xs, F[zi, mm], yerr=se[zi, mm], fmt="D", ms=3.0, color=ZC[k], mfc="white",
                    lw=0.7, capsize=0, zorder=2)
        dd = ~good & nk
        if allr and dd.any():                        # data desert: faint
            ax.errorbar(L * nodes[dd] / xs, F[zi, dd], yerr=se[zi, dd], fmt="D", ms=3.0, color=ZC[k],
                        mfc="white", lw=0.7, capsize=0, zorder=1, alpha=0.3)
        entry[f"{z:g}"] = dict(r_pde=(L * nodes[mm]).tolist(), F_fit=F[zi, mm].tolist(),
                               F_fit_se=se[zi, mm].tolist(), F_gnn_at_nodes=np.interp(nodes[mm], r, g).tolist(),
                               r_start_pde=float(L * (nodes[k0] - 0.5)))
    ax.axhline(0, color=S.INK2, lw=0.6)
    ax.set_xlim(*(np.array(((rmin or 0.0), 18.5) if allr else (1, 12)) / xs))
    ax.set_xlabel(r"$r$" if xs == 1.0 else r"$r/L$")
    ax.set_ylabel(r"$F_{\rm pair}(r)$")
    ax.set_title(title, fontsize=title_size or FF.TITLE - 1, loc="right")
    fit_entry = (add_fits(ax, T, r, zt, ia, ib, rmin if rmin is not None else 0.0, lines=fit_lines, xs=xs)
                 if fits else None)
    return entry, fit_entry


def main(sign=False, allr=False, rmin=None, fits=False):
    """sign=False: free GNN rc36 -> mb_pairlaws_symmetric (default, unchanged). sign=True (2026-11-18):
    the GNN lines from the sign-law two-body GNN (charge_sign_beta 100) -> mb_pairlaws_symmetric_sign.
    allr=True (2026-11-18): the whole table range r = 0.25-18 PDE (0.5-36 cells) and all fit nodes; the
    data-desert nodes are drawn faint instead of left out; file name gets "_allr"; no numbers written.
    rmin (with allr, 2026-11-18): draw only r > rmin (PDE); file name gets "_rmin<rmin>" (". " -> "p")."""
    S.apply()
    FF.apply()
    ctx = load_context(sign)
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.75))
    num, fit_num = {}, {}
    for ax, pn in zip(axs, PAIRS):
        num[pn], fe = draw_panel(ax, pn, ctx, allr=allr, rmin=rmin, fits=fits)
        if fits:
            fit_num[pn] = fe
    MS.label(axs[0], "(a)")
    MS.label(axs[1], "(b)")
    hh = [Line2D([], [], color=ZC[k], lw=1.8, label=rf"$\zeta={z:g}$") for k, z in enumerate(ZSEL)]
    hh += [Line2D([], [], color=S.INK2, lw=1.4, label="two-body GNN, sign law" if sign else "two-body GNN"),
           Line2D([], [], color=S.INK2, ls="none", marker="D", mfc="white", ms=4, label="pair-kernel fit")]
    if fits:
        hh += [Line2D([], [], color=S.INK2, lw=0.9, ls=":", label=r"$1/r$ fit"),
               Line2D([], [], color=S.INK2, lw=0.9, ls="--", label="Yukawa fit")]
    fig.legend(handles=hh, ncol=3, loc="upper center", fontsize=SMALL - 0.5, frameon=False, handlelength=1.4,
               columnspacing=0.9, handletextpad=0.4, labelspacing=0.3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.83), w_pad=0.8)
    name = ((("mb_pairlaws_symmetric_sign" if sign else "mb_pairlaws_symmetric") + ("_allr" if allr else ""))
            + (f"_rmin{rmin:g}".replace(".", "p") if allr and rmin is not None else "")) + ("_fits" if fits else "")
    S.save(fig, HERE, name)
    if fits:
        fn = os.path.join(HERE, "figure_numbers.json")
        allnums = json.load(open(fn)) if os.path.exists(fn) else {}
        allnums[name] = fit_num
        json.dump(allnums, open(fn, "w"), indent=1,
                  default=lambda o: None if not isinstance(o, np.generic) else o.item())
        print("fit numbers ->", fn, "key", name)
    if allr:
        return
    fn = os.path.join(HERE, "figure_numbers.json")
    allnums = json.load(open(fn)) if os.path.exists(fn) else {}
    allnums["pairlaws_symmetric_sign" if sign else "pairlaws_symmetric"] = num
    json.dump(allnums, open(fn, "w"), indent=1, default=lambda o: None if not isinstance(o, np.generic) else o.item())
    print("numbers ->", fn)


if __name__ == "__main__":
    av = sys.argv[1:]
    rm = float(av[av.index("--rmin") + 1]) if "--rmin" in av else None
    main(sign="--sign" in av, allr="--allr" in av, rmin=rm, fits="--fits" in av)
