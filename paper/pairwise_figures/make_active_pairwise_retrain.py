#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_active_pairwise_retrain.py
#
# Pipeline stage : 6 Figures
# Paper use      : Fig. active fluid (mb_active_pairwise_2_rho)
# Imported by    : paper/pairwise_figures/active_pw_t2000_text_numbers.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""mb_active_pairwise: old models (trained on t <= 300) against the models
retrained on t <= 2000 (2026-11-26, runs_t2000, 6 epochs = equal steps).

Both sets: full GNN c and pair law TB-8k, 3 copies each, the same start frame
(t = 35.4), noise label and c rule. Each set uses its own shared mobility
(old p_bar 0.18/0.07/0.26, new -0.05/0.06/0.04). Dashed = old, solid = new.

  (a) N(t) at zeta = 30 to t = 10^4; inset N/N_data
  (b) phi(t) at zeta = 30; inset phi(t = 10^4) against zeta
  (c), (d) opposite- and like-charge g(r) at zeta = 30, t in [1000, 2000);
      inset RMSE against zeta (all 13 zeta)
  Light boxes: old training window (t <= 300) and new one (t <= 2000).

  -> mb_active_pairwise_retrain.{pdf,png}; numbers under "active_pw_retrain"
     in figure_numbers.json.
  srun -p standard -N1 -c 4 --mem=8G -t 00:30:00 python3 paper/pairwise_figures/make_active_pairwise_retrain.py
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fig_fonts as FF                                   # noqa: E402
import make_active_pairwise_figure as AP                 # noqa: E402
import make_active_long_nt_figure as LF                  # noqa: E402

S, plt, Line2D, CM, CELL = AP.S, AP.plt, AP.Line2D, AP.CM, AP.CELL
ARMS, STYLE, nolab, band, phi = AP.ARMS, AP.STYLE, AP.nolab, AP.band, AP.phi
CT = os.path.join(ROOT, "results", "capacity_test")
SETS = {"old": dict(long="sims_long", gr="sims_gr_t2000", ls="--", lw=1.2, alpha=0.75),
        "new": dict(long="sims_long_t2000", gr="sims_gr_t2000_t2000", ls="-", lw=1.7, alpha=1.0)}
Z_MAIN = 30.0
WIN = "t1000-2000"
T0, T_END = LF.T0, LF.T_END
TICKS = [100, 1000, 10000]
# --scaled (2026-11-26): g against x = r / ell, ell = BOX / sqrt(N) of each frame, so a
# mismatch in defect number does not shift the peaks. RMSE over 0 <= x < X_MAX.
SCALED = False
X_MAX = 2.0
# --phi_all_zeta: inset of (b) at all 13 zeta at t = T_PHI (see phi_inset_all_zeta)
PHI_ALL_ZETA = False
T_PHI = 1998.0                                  # last PDE frame (step 3) before t = 2000
# --density (2026-11-29): (a) shows the defect density rho = N / L^2 (L = AP.L_BOX = 100),
# the labels of (a, b) use rho; name suffix _rho. The curves and numbers do not change.
DENSITY = False


def st(v, s, scale=1.0):
    d = nolab(STYLE[v])
    d.update(ls=SETS[s]["ls"], lw=SETS[s]["lw"] * scale, alpha=SETS[s]["alpha"])
    return d


def long_counts(s, v, z):
    fs = sorted(glob.glob(os.path.join(CT, SETS[s]["long"], v, "copy_*", "noiseon_trained",
                                       f"zeta{z:g}_seed_*.npz")))
    if len(fs) != 15:
        raise SystemExit(f"{s} {v} zeta {z}: {len(fs)} long runs, expected 15")
    ds = [np.load(f) for f in fs]
    n = min(len(d["t"]) for d in ds)
    return ds[0]["t"][:n], np.stack([d["counts_sim"][:n] for d in ds])


def gr_load(s, v):
    out = []
    for k in range(3):
        g = {}
        for z in CM.ZETAS:
            ds = [np.load(os.path.join(CT, SETS[s]["gr"], v, f"copy_{k}", f"zeta{z:g}_seed_{q}.npz"))
                  for q in CM.ACTIVE_SEEDS]
            wi = [str(w) for w in ds[0]["win_names"]].index(WIN)
            if SCALED:
                # x bins mapped onto the r helpers of AP: CELL * edge < R_MAX <=> x < X_MAX
                e = dict(edges=np.asarray(ds[0]["xedges"]) * AP.R_MAX / (CELL * X_MAX))
                src = {"h": "hx", "idl": "idlx"}
            else:
                e = dict(edges=np.asarray(ds[0]["edges"]))
                src = {"h": "h", "idl": "idl"}
            for tag in ("d", "s"):
                for key in ("h", "idl"):
                    e[f"g{tag}_{key}"] = np.stack([d[f"g{tag}_{src[key]}"][wi] for d in ds])
            g[z] = e
        out.append(g)
    return out


def shade(ax):
    if "old" not in SETS:                       # one window: the t <= 2000 training range
        ax.axvspan(T0, 1999.8, color=S.lighten(S.MUTED, 0.15), alpha=0.35, lw=0, zorder=-1)
        return
    ax.axvspan(T0, 299.7, color=S.lighten(S.MUTED, 0.15), alpha=0.35, lw=0, zorder=-1)
    ax.axvspan(299.7, 1999.8, color=S.lighten(S.MUTED, 0.15), alpha=0.15, lw=0, zorder=-1)


def draw_ab(axes, num):
    data = {z: LF.pde_counts(z) for z in LF.ZETAS}
    sims = {(s, v, z): long_counts(s, v, z) for s in SETS for v in ARMS for z in LF.ZETAS}
    td, cd = data[Z_MAIN]
    Nd_s = cd.sum(-1)
    Nd = Nd_s.mean(0)
    idx = AP.log_idx(td, 25)
    for ax in axes:
        ax.set_box_aspect(1)
    ax = axes[0]
    shade(ax)
    area = AP.L_BOX ** 2 if DENSITY else 1.0         # --density: rho = N / L^2
    band(ax, td, Nd_s / area)
    for s in SETS:
        for v in ARMS:
            ts, cs = sims[(s, v, Z_MAIN)]
            ax.plot(ts, cs.sum(-1).mean(0) / area, **st(v, s))
    ax.plot(td[idx], Nd[idx] / area, "o", ms=3.4, color=S.INK, zorder=5)
    AP.logt_axis(ax, np.array([T0, T_END]), TICKS)
    ax.set_xticklabels(["$10^2$", "$10^3$", "$10^4$"])
    ax.set_yscale("log")
    ax.set_ylim(10 / area, 3e3 / area)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\rho$" if DENSITY else r"$N$")
    FF.panel_label(ax, "(a)")
    ins = ax.inset_axes([0.44, 0.60, 0.49, 0.36])
    shade(ins)
    band(ins, td, Nd_s / Nd)
    ins.axhline(1.0, color=S.INK, lw=1.0)
    for s in SETS:
        for v in ARMS:
            ts, cs = sims[(s, v, Z_MAIN)]
            ins.plot(td, np.interp(td, ts, cs.sum(-1).mean(0)) / Nd, **st(v, s, 0.8))
    AP.logt_axis(ins, np.array([T0, T_END]), TICKS)
    ins.set_xticklabels(["$10^2$", "$10^3$", "$10^4$"])
    ins.set_yscale("log")
    ins.set_ylim(0.7, 4.5)
    ins.set_yticks([1, 2, 4])
    ins.set_yticklabels(["1", "2", "4"])
    ins.yaxis.set_minor_formatter(AP.NullFormatter())
    ins.tick_params(labelsize=FF.INSET_TICK)
    ins.set_ylabel(r"$\rho/\rho_{\rm data}$" if DENSITY else r"$N/N_{\rm data}$",
                   fontsize=FF.INSET_LABEL, labelpad=1)

    # numbers at all three zeta: N ratio, late exponent, phi
    for z in LF.ZETAS:
        tz, cz = data[z]
        nz = cz.sum(-1).mean(0)
        rec = dict(a_data=LF.slope(tz, nz, *LF.FIT),
                   phi_data={f"{x:g}": float(np.interp(x, tz, phi(cz.mean(0)))) for x in (300, 2000, 9999)})
        for s in SETS:
            for v in ARMS:
                ts, cs = sims[(s, v, z)]
                n = cs.sum(-1).mean(0)
                key = f"{s}_{v}"
                rec[f"Nratio_{key}"] = {f"{x:g}": float(np.interp(x, ts, n) / np.interp(x, tz, nz))
                                        for x in (300, 1000, 2000, 9999)}
                rec[f"a_{key}"] = LF.slope(ts, n, *LF.FIT)
                rec[f"phi_{key}"] = {f"{x:g}": float(np.interp(x, ts, phi(cs.mean(0))))
                                     for x in (300, 2000, 9999)}
        num[f"zeta{z:g}"] = rec

    ax = axes[1]
    shade(ax)
    band(ax, td, phi(cd))
    for s in SETS:
        for v in ARMS:
            ts, cs = sims[(s, v, Z_MAIN)]
            ax.plot(ts, phi(cs.mean(0)), **st(v, s))
    phd = phi(cd.mean(0))
    ax.plot(td[idx], phd[idx], "o", ms=3.4, color=S.INK, zorder=5)
    AP.logt_axis(ax, np.array([T0, T_END]), TICKS)
    ax.set_xticklabels(["$10^2$", "$10^3$", "$10^4$"])
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\phi=\rho_{\rm out}/(\rho_{\rm out}+\rho_{\rm in})$" if DENSITY
                  else r"$\phi=N_{\rm out}/(N_{\rm out}+N_{\rm in})$")
    FF.panel_label(ax, "(b)")
    ins = ax.inset_axes([0.36, 0.66, 0.58, 0.27])
    if PHI_ALL_ZETA:
        phi_inset_all_zeta(ins, num)
        return
    zs = np.array(LF.ZETAS)
    pd_rng = np.array([[phi(data[q][1][:, -1]).min(), phi(data[q][1][:, -1]).max()] for q in LF.ZETAS])
    ins.fill_between(zs, pd_rng[:, 0], pd_rng[:, 1], color=S.lighten(S.MUTED, 0.3), lw=0, zorder=0)
    for s in SETS:
        for v in ARMS:
            pz = [phi(sims[(s, v, q)][1][:, -1].mean(0)) for q in LF.ZETAS]
            ins.plot(zs, pz, marker="o", ms=2.4, **st(v, s, 0.8))
    ins.plot(zs, [phi(data[q][1][:, -1].mean(0)) for q in LF.ZETAS], "o", ms=2.6, color=S.INK, zorder=5)
    ins.set_xlim(5, 55)
    ins.set_ylim(0.0, 0.7)
    ins.set_xticks([10, 30, 50])
    ins.set_yticks([0.0, 0.3, 0.6])
    ins.tick_params(labelsize=FF.INSET_TICK)
    ins.set_xlabel(r"$\zeta$", fontsize=FF.INSET_LABEL, labelpad=0)
    ins.set_ylabel(r"$\phi(t{=}10^4)$", fontsize=FF.INSET_LABEL, labelpad=1)


def phi_at(fs, key, t_phi):
    """phi of the mean species counts over the files fs at t = t_phi."""
    ds = [np.load(f) for f in fs]
    c = np.stack([[np.interp(t_phi, d["t"], d[key][:, j]) for j in range(3)] for d in ds])
    return c, float(phi(c.mean(0)))


def phi_inset_all_zeta(ins, num):
    """--phi_all_zeta (2026-11-26): inset of (b) = phi(t = 2000) at all 13 zeta.
    PDE: pde_gr_t10000 (5 seeds at zeta 10/30/50, 3 at the others). Models: the
    g(r) rollouts of each set (3 copies x 3 seeds, to t = 2000). The long model
    rollouts to t = 10^4 exist only at zeta 10/30/50, so t = 2000 is the latest
    time with all 13 zeta."""
    zs = np.array(CM.ZETAS)
    pde, pd_rng = [], []
    for q in CM.ZETAS:
        fs = sorted(glob.glob(os.path.join(CT, "pde_gr_t10000", f"zeta{q:g}_seed_*.npz")))
        c, p = phi_at(fs, "counts_data", T_PHI)
        pde.append(p)
        ps = [phi(x) for x in c]
        pd_rng.append([min(ps), max(ps)])
    pd_rng = np.array(pd_rng)
    ins.fill_between(zs, pd_rng[:, 0], pd_rng[:, 1], color=S.lighten(S.MUTED, 0.3), lw=0, zorder=0)
    rec = dict(t=T_PHI, zeta=list(map(float, zs)), pde=pde)
    for s in SETS:
        for v in ARMS:
            pz = []
            for q in CM.ZETAS:
                fs = sorted(glob.glob(os.path.join(CT, SETS[s]["gr"], v, "copy_*", f"zeta{q:g}_seed_*.npz")))
                if len(fs) not in (9, 15):               # 3 copies x 3 seeds (5 at zeta 10/30/50)
                    raise SystemExit(f"{s} {v} zeta {q}: {len(fs)} g(r) runs, expected 9 or 15")
                pz.append(phi_at(fs, "counts_sim", T_PHI)[1])
            rec[f"{s}_{v}"] = pz
            ins.plot(zs, pz, marker="o", ms=2.0, **st(v, s, 0.8))
    ins.plot(zs, pde, "o", ms=2.2, color=S.INK, zorder=5)
    num["phi_all_zeta"] = rec
    ins.set_xlim(7, 53)
    ins.set_ylim(0.0, 0.7)
    ins.set_xticks([10, 20, 30, 40, 50])
    ins.set_yticks([0.0, 0.3, 0.6])
    ins.tick_params(labelsize=FF.INSET_TICK)
    ins.set_xlabel(r"$\zeta$", fontsize=FF.INSET_LABEL, labelpad=0)
    ins.set_ylabel(r"$\phi(t{=}2000)$", fontsize=FF.INSET_LABEL, labelpad=1)


def draw_cd(axes, num):
    sims = {s: {v: gr_load(s, v) for v in ARMS} for s in SETS}
    err = {s: AP.rmse_vs_zeta(sims[s]) for s in SETS}
    g0 = sims["new"]["c"][0][Z_MAIN]
    rc = 0.5 * (g0["edges"][1:] + g0["edges"][:-1])
    msk = CELL * rc < AP.R_MAX
    r = CELL * rc[msk]
    XS = AP.R_MAX / X_MAX if SCALED else 1.0            # plotted x = r / XS (r in PDE units)
    ymax = max(0.3, 1.1 * max(max(err[s][g][v]) for s in SETS for g in ("opp", "like") for v in ARMS))
    rymax = float(np.ceil(ymax * 10) / 10)
    num["rmse_vs_zeta"] = {s: err[s] for s in SETS}
    for grp in ("opp", "like"):
        for s in SETS:
            for v in ARMS:
                num[f"median_rmse_{grp}_{s}_{v}"] = float(np.median(err[s][grp][v]))
        num[f"median_noise_{grp}"] = float(np.median(err["new"][grp]["noise"]))
    peak = max(np.nanmax(AP.g_pooled(sims[s][v], Z_MAIN, ch)[msk])
               for s in SETS for v in ARMS for ch in (CM.CH_OPP, CM.CH_LIKE))
    gr_ymax = max(AP.GR_YMAX, 3.5, float(np.ceil(1.05 * peak * 2) / 2))   # inset clear of the PDE like peak
    zs = np.array(CM.ZETAS)
    for k, (ax, ch, lab, grp) in enumerate(((axes[0], CM.CH_OPP, "opposite charge", "opp"),
                                            (axes[1], CM.CH_LIKE, "like charge", "like"))):
        ax.set_box_aspect(1)
        ax.axhline(1.0, color=S.MUTED, lw=0.8)
        gd = CM.g_of(g0["gd_h"].sum(0), g0["gd_idl"].sum(0), ch)[msk]
        for s in SETS:
            for v in ARMS:
                gs = AP.g_pooled(sims[s][v], Z_MAIN, ch)[msk]
                ax.plot(r / XS, gs, **st(v, s))
                num[f"rmse_{grp}_{s}_{v}_zeta{Z_MAIN:g}"] = AP.rmse(gd, gs)
        ax.plot(r / XS, gd, "o", ms=3.0, color=S.INK, zorder=5)
        ax.set_xlim(0, AP.R_MAX / XS)
        ax.set_ylim(0, gr_ymax)
        if SCALED:
            ax.set_xlabel(r"$r/\ell$, $\ell = L/\sqrt{N}$")
            ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
            ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
        else:
            ax.set_xlabel(r"$r$")
            ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_ylabel((r"$g(r/\ell)$" if SCALED else r"$g(r)$") + f", {lab}")
        FF.panel_label(ax, f"({'cd'[k]})")
        ins = ax.inset_axes(AP.INSET_GR)
        ins.fill_between(zs, 0.0, err["new"][grp]["noise"], color=S.lighten(S.MUTED, 0.3), lw=0, zorder=0)
        for s in SETS:
            for v in ARMS:
                ins.plot(zs, err[s][grp][v], marker="o", ms=2.4, **st(v, s, 0.8))
        ins.set_ylim(0, rymax)
        tk = np.round(np.arange(0, rymax + 1e-9, 0.1 if rymax <= 0.4 else 0.3), 2)
        ins.set_yticks(tk)
        ins.set_yticklabels([""] + [f"{x:g}" for x in tk[1:]])
        ins.set_xlim(8, 52)
        ins.set_xticks([10, 30, 50])
        ins.tick_params(labelsize=FF.INSET_TICK)
        ins.set_xlabel(r"$\zeta$", fontsize=FF.INSET_LABEL, labelpad=0)
        ins.set_ylabel("RMSE", fontsize=FF.INSET_LABEL, labelpad=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=HERE)
    ap.add_argument("--new_only", action="store_true",
                    help="only the models trained on t <= 2000 -> mb_active_pairwise_t2000")
    ap.add_argument("--win", default="t1000-2000", choices=["t150-300", "t500-1000", "t1000-2000"],
                    help="g window of (c, d); not t1000-2000 -> name suffix _<win>")
    ap.add_argument("--scaled", action="store_true",
                    help="(c, d) against r / ell, ell = L / sqrt(N) per frame -> name suffix _scaled")
    ap.add_argument("--phi_all_zeta", action="store_true",
                    help="inset of (b): phi(t = 2000) at all 13 zeta (default: phi(t = 10^4) at 10/30/50)")
    ap.add_argument("--density", action="store_true",
                    help="(a): defect density rho = N / L^2 in place of N -> name suffix _rho")
    a = ap.parse_args()
    global SCALED, WIN, PHI_ALL_ZETA, DENSITY
    DENSITY = a.density
    SCALED = a.scaled
    PHI_ALL_ZETA = a.phi_all_zeta
    WIN = a.win
    if a.new_only:
        del SETS["old"]
    S.apply()
    FF.apply()
    fig, axes = plt.subplots(2, 2, figsize=(S.COL2, 6.9))
    num = dict(nt={}, gr=dict(zeta=Z_MAIN, window=a.win))
    draw_ab(axes[0], num["nt"])
    draw_cd(axes[1], num["gr"])
    h = [Line2D([], [], color=S.INK, lw=2.0, marker="o", ms=3.4, label="PDE simulation")]
    if a.new_only:
        h += [Line2D([], [], label=STYLE[v]["label"], **st(v, "new")) for v in ARMS]
        fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=FF.LEGEND)
    else:
        for s, name in (("new", r"trained on $t\leq2000$"), ("old", r"trained on $t\leq300$")):
            for v in ARMS:
                h.append(Line2D([], [], label=f"{STYLE[v]['label']}, {name}", **st(v, s)))
        fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=FF.LEGEND - 1)
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    name = ("mb_active_pairwise_t2000" if a.new_only else "mb_active_pairwise_retrain") + ("_scaled" if a.scaled else "") \
        + ("" if a.win == "t1000-2000" else f"_{a.win}") + ("_rho" if a.density else "")
    S.save(fig, a.outdir, name)
    fn = os.path.join(a.outdir, "figure_numbers.json")
    allnum = json.load(open(fn)) if os.path.exists(fn) else {}
    allnum[("active_pw_t2000" if a.new_only else "active_pw_retrain") + ("_scaled" if a.scaled else "")
           + ("" if a.win == "t1000-2000" else f"_{a.win}")] = num
    with open(fn, "w") as f:
        json.dump(allnum, f, indent=1)
    out = {k: v for k, v in num["gr"].items() if k != "rmse_vs_zeta"}
    print(json.dumps(dict(nt=num["nt"], gr=out), indent=1))


if __name__ == "__main__":
    main()
