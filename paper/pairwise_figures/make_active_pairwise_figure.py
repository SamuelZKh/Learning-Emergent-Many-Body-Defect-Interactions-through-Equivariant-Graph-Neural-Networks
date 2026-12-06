#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_active_pairwise_figure.py
#
# Pipeline stage : 6 Figures
# Paper use      : Fig. mb_active_channels and Table tab:si_phi (App.
#                  Species-resolved structure)
# Imported by    : paper/pairwise_figures/make_active_long_nt_figure.py,
#                  paper/pairwise_figures/make_active_pairwise_cd_t2000.py,
#                  paper/pairwise_figures/make_active_pairwise_long_ab.py,
#                  paper/pairwise_figures/make_active_pairwise_retrain.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Active-model figures of results/many_body_report/many_body_report.tex in the
format of the Yurke pairwise figure (scripts/yurke_pairwise/make_report_figures.py):
PDE data (black), full GNN c (blue) and the two-body GNN TB-8k (orange), noise on,
3 copies each, from the capacity-test rollouts.

  mb_active_pairwise   (a) N(t), inset N/N_data; (b) out-aster share of the
                       asters phi(t), inset phi(t_end) against zeta;
                       (c, d) opposite- and like-charge g(r) over t in [150, 300),
                       inset RMSE = sqrt(mean over 0 <= r < 20 of [g_data - g_model]^2)
                       against zeta
  mb_active_channels   g(r) of the six species pairs at the same zeta

Reads only finished outputs (results/capacity_test/sims). It recomputes nothing
that enters a verdict. Lengths are in PDE units (r = 0.5 r_cell).

Copy of scripts/capacity_test/make_active_pairwise_figure.py for
paper/pairwise_figures. The loaders and the style stay in
scripts/capacity_test/make_report_figures.py. The figures and
figure_numbers.json go to this folder.

  srun -p standard -N1 -c 4 -t 00:30:00 python3 paper/pairwise_figures/make_active_pairwise_figure.py
"""
import argparse
import json
import os
import sys

import numpy as np
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fig_fonts as FF                                   # noqa: E402  (font sizes of this folder)
sys.path.insert(0, os.path.join(ROOT, "scripts", "capacity_test"))
import make_report_figures as RF                         # noqa: E402  (loaders, paths, style)

CM, PM, S, plt, Line2D = RF.CM, RF.PM, RF.S, RF.plt, RF.Line2D
CELL = RF.CELL
ARMS = ("c", "TB-8k")
# the tables in the text also use the second size of each family
TABLE_ARMS = ("c-small", "c", "TB-8k", "TB-16k")
STYLE = {
    "c": dict(color=S.BLUE, ls="-", lw=1.6, label="full GNN"),
    "TB-8k": dict(color=S.ORANGE, ls="-", lw=1.6, label="two-body GNN"),
}
CH_NAMES = ["out-aster–out-aster", "out-aster–in-aster", "out-aster–saddle",
            "in-aster–in-aster", "in-aster–saddle", "saddle–saddle"]
CH_ORDER = [2, 4, 5, 1, 0, 3]          # opposite charges first, then like charges
R_MAX = 20.0                           # PDE units (40 cells), as in E_g
L_BOX = 100.0                          # box side in PDE units (200 cells); x axis of (c, d) is r / L_BOX
PDE_UNITS = False                      # --pde_units (2026-11-23): x axis of (c, d) is r in PDE units
# RMSE insets of (c, d). The seed resamples and the seed of the generator are
# the same as in scripts/capacity_test/gr_chi2.py. With bins of equal width,
# RMSE = sqrt(chi^2 / R_MAX) for the chi^2 of that script.
NBOOT, BOOT_SEED = 1000, 20261104
RMSE_YMAX = 0.3
GR_YMAX = 2.6                          # free space above the g(r) curves
INSET_GR = [0.53, 0.65, 0.44, 0.31]    # inset of (c, d), axes fraction


def nolab(st):
    return {k: v for k, v in st.items() if k != "label"}


def band(ax, x, y, **kw):
    """Grey band: range (min to max) of the data seeds."""
    ax.fill_between(x, y.min(0), y.max(0), color=S.lighten(S.MUTED, 0.3), lw=0, zorder=0, **kw)


def phi(counts):
    """Out-aster share of the asters, N_out / (N_out + N_in), along the last axes."""
    return counts[..., 0] / np.maximum(counts[..., 0] + counts[..., 1], 1e-12)


def logt_axis(ax, t, ticks):
    """Log t axis from t[0] to t[-1] with plain labels and no minor labels."""
    ax.set_xscale("log")
    ax.set_xlim(t[0], t[-1])
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{x:g}" for x in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def feat(r, g):
    """Shape numbers of one g(r) curve for the text: the maximum in r in [2, 14]
    and the minimum after it, out to r = 14."""
    g = np.where(np.isfinite(g), g, np.nan)
    m = (r >= 2) & (r <= 14)
    i = int(np.nanargmax(np.where(m, g, np.nan)))
    m2 = (r > r[i]) & (r <= 14) & np.isfinite(g)
    out = dict(r_max=float(r[i]), g_max=float(g[i]), r_min=np.nan, g_min=np.nan,
               g_r_lt3=float(np.nanmean(g[r < 3])),
               g_r_3_5=float(np.nanmean(g[(r >= 3) & (r < 5)])),
               g_r_6p5_8p5=float(np.nanmean(g[(r >= 6.5) & (r < 8.5)])))
    if m2.any():                       # no minimum if g still rises at r = 14
        j = int(np.nanargmin(np.where(m2, g, np.nan)))
        out.update(r_min=float(r[j]), g_min=float(g[j]))
    return out


def log_idx(t, n=30):
    tg = np.geomspace(t[0], t[-1], n)
    return np.unique(np.clip(np.searchsorted(t, tg), 0, len(t) - 1))


def g_pooled(copies, z, chans):
    h = sum(g[z]["gs_h"].sum(0) for g in copies)
    i = sum(g[z]["gs_idl"].sum(0) for g in copies)
    return CM.g_of(h, i, chans)


def rmse(ga, gb):
    """Root-mean-square difference of two g(r) curves over their finite bins.
    All bins have the same width."""
    ok = np.isfinite(ga) & np.isfinite(gb)
    return float(np.sqrt(np.mean((ga[ok] - gb[ok]) ** 2)))


def rmse_vs_zeta(sims):
    """Per zeta, for opposite ("opp") and like ("like") charges: RMSE between
    the PDE g(r) and the g(r) of each model in ARMS, for 0 <= r < R_MAX. The
    key "noise" gives the noise level of the PDE g(r): the median RMSE between
    g_data and g_data of the 5 seeds resampled with replacement."""
    rng = np.random.default_rng(BOOT_SEED)
    out = {grp: {k: [] for k in ARMS + ("noise",)} for grp in ("opp", "like")}
    for q in CM.ZETAS:
        g0 = sims["c"][0][q]
        rc = 0.5 * (g0["edges"][1:] + g0["edges"][:-1])
        msk = CELL * rc < R_MAX
        h, i = g0["gd_h"][..., msk], g0["gd_idl"][..., msk]      # (seeds, 6, nb)
        ns = h.shape[0]
        boot = rng.integers(0, ns, size=(NBOOT, ns))
        for grp, ch in (("opp", CM.CH_OPP), ("like", CM.CH_LIKE)):
            gd = CM.g_of(h.sum(0), i.sum(0), ch)
            for v in ARMS:
                out[grp][v].append(rmse(gd, g_pooled(sims[v], q, ch)[msk]))
            out[grp]["noise"].append(float(np.median(
                [rmse(gd, CM.g_of(h[b].sum(0), i[b].sum(0), ch)) for b in boot])))
    return out


def rmse_inset(ax, err):
    """Inset: RMSE against zeta for each model. The grey band goes up to the
    noise level of the PDE g(r)."""
    zs = np.array(CM.ZETAS)
    ins = ax.inset_axes(INSET_GR)
    ins.fill_between(zs, 0.0, err["noise"], color=S.lighten(S.MUTED, 0.3), lw=0, zorder=0)
    for v in ARMS:
        st = nolab(STYLE[v])
        st["lw"] *= 0.8
        ins.plot(zs, err[v], marker="o", ms=2.8, **st)
    ins.set_ylim(0.0, RMSE_YMAX)
    ins.set_yticks([0.0, 0.1, 0.2, 0.3])
    ins.set_yticklabels(["", "0.1", "0.2", "0.3"])   # no "0": clear of the g(r) peak
    ins.set_xlim(8, 52)
    ins.set_xticks([10, 30, 50])
    ins.tick_params(labelsize=FF.INSET_TICK)
    ins.set_xlabel(r"$\zeta$", fontsize=FF.INSET_LABEL, labelpad=0)
    ins.set_ylabel("RMSE", fontsize=FF.INSET_LABEL, labelpad=1)


def fig_main(sims, z, outdir, name, numbers):
    g0 = sims["c"][0][z]
    t = g0["t"]
    cd = g0["counts_data"]                                   # (seeds, T, 3)
    Nd_s = cd.sum(-1)                                        # (seeds, T)
    Nd = Nd_s.mean(0)
    sim_counts = {v: np.concatenate([g[z]["counts_sim"] for g in sims[v]]) for v in ARMS}
    idx = log_idx(t)
    num = dict(zeta=z, t0=float(t[0]), t1=float(t[-1]), N_data_t0=float(Nd[0]),
               N_data_t1=float(Nd[-1]))

    fig, axes = plt.subplots(2, 2, figsize=(S.COL2, 6.6))
    for ax in axes.flat:
        ax.set_box_aspect(1)
    # (a) N(t); inset N / N_data
    ax = axes[0, 0]
    band(ax, t, Nd_s)
    for v in ARMS:
        ax.plot(t, sim_counts[v].sum(-1).mean(0), **nolab(STYLE[v]))
        num[f"Nratio_t1_{v}"] = float(sim_counts[v][:, -1].sum(-1).mean() / Nd[-1])
    ax.plot(t[idx], Nd[idx], "o", ms=3.4, color=S.INK, zorder=5)
    logt_axis(ax, t, [40, 100, 200, 300])
    ax.set_yscale("log")
    ax.set_ylim(60, 3e3)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$N$")
    FF.panel_label(ax, "(a)")
    ins = ax.inset_axes([0.44, 0.60, 0.49, 0.36])
    band(ins, t, Nd_s / Nd)
    ins.axhline(1.0, color=S.INK, lw=1.0)
    for v in ARMS:
        st = nolab(STYLE[v])
        st["lw"] *= 0.8
        ins.plot(t, sim_counts[v].sum(-1).mean(0) / Nd, **st)
    logt_axis(ins, t, [40, 100, 300])
    ins.set_ylim(0.75, 1.3)
    ins.tick_params(labelsize=FF.INSET_TICK)
    ins.set_ylabel(r"$N/N_{\rm data}$", fontsize=FF.INSET_LABEL, labelpad=1)

    # (b) out-aster share phi(t); inset phi(t_end) against zeta
    ax = axes[0, 1]
    ph_s = phi(cd)                                           # (seeds, T)
    band(ax, t, ph_s)
    for v in ARMS:
        ax.plot(t, phi(sim_counts[v].mean(0)), **nolab(STYLE[v]))
        num[f"phi_t1_{v}"] = float(phi(sim_counts[v][:, -1].mean(0)))
    phd = phi(cd.mean(0))
    ax.plot(t[idx], phd[idx], "o", ms=3.4, color=S.INK, zorder=5)
    num.update(phi_data_t0=float(phd[0]), phi_data_t1=float(phd[-1]))
    logt_axis(ax, t, [40, 100, 200, 300])
    ax.set_ylim(0.0, 0.7)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\phi=N_{\rm out}/(N_{\rm out}+N_{\rm in})$")
    FF.panel_label(ax, "(b)")
    ins = ax.inset_axes([0.30, 0.20, 0.48, 0.28])     # clear of the main tick labels
    zs = np.array(CM.ZETAS)
    pd_z = np.array([phi(sims["c"][0][q]["counts_data"][:, -1].mean(0)) for q in CM.ZETAS])
    pd_rng = np.array([[phi(sims["c"][0][q]["counts_data"][:, -1]).min(),
                        phi(sims["c"][0][q]["counts_data"][:, -1]).max()] for q in CM.ZETAS])
    ins.fill_between(zs, pd_rng[:, 0], pd_rng[:, 1], color=S.lighten(S.MUTED, 0.3), lw=0, zorder=0)
    numbers_z = dict(zeta=zs.tolist(), phi_data=pd_z.tolist())
    for v in ARMS:
        pz = np.array([phi(np.concatenate([g[q]["counts_sim"] for g in sims[v]])[:, -1].mean(0))
                       for q in CM.ZETAS])
        st = nolab(STYLE[v])
        st["lw"] *= 0.8
        ins.plot(zs, pz, **st)
        numbers_z[f"phi_{v}"] = pz.tolist()
    ins.plot(zs, pd_z, "o", ms=2.6, color=S.INK, zorder=5)
    ins.set_xlim(8, 52)
    ins.set_ylim(0.15, 0.6)
    ins.set_xticks([10, 30, 50])
    ins.set_yticks([0.2, 0.4, 0.6])
    ins.tick_params(labelsize=FF.INSET_TICK)
    ins.set_xlabel(r"$\zeta$", fontsize=FF.INSET_LABEL, labelpad=0)
    ins.set_ylabel(r"$\phi(t{=}300)$", fontsize=FF.INSET_LABEL, labelpad=1)

    # (c, d) g(r), opposite and like charges, t in [150, 300); inset RMSE(zeta)
    rc = 0.5 * (g0["edges"][1:] + g0["edges"][:-1])
    msk = CELL * rc < R_MAX
    r = CELL * rc[msk]
    XS = 1.0 if PDE_UNITS else L_BOX                     # drawn x = r / XS
    err = rmse_vs_zeta(sims)
    numbers["active_pw_rmse_vs_zeta"] = dict(zeta=list(CM.ZETAS), r_max=R_MAX, **err)
    for k, (ax, ch, lab, grp) in enumerate(((axes[1, 0], CM.CH_OPP, "opposite charge", "opp"),
                                            (axes[1, 1], CM.CH_LIKE, "like charge", "like"))):
        ax.axhline(1.0, color=S.MUTED, lw=0.8)
        gd = CM.g_of(g0["gd_h"].sum(0), g0["gd_idl"].sum(0), ch)[msk]
        for v in ARMS:
            gs = g_pooled(sims[v], z, ch)[msk]
            ax.plot(r / XS, gs, **nolab(STYLE[v]))
            ok = np.isfinite(gs) & np.isfinite(gd)
            num[f"L1_{lab.split()[0]}_{v}"] = float(np.mean(np.abs(gs[ok] - gd[ok])))
            num[f"shape_{lab.split()[0]}_{v}"] = feat(r, gs)
        num[f"shape_{lab.split()[0]}_data"] = feat(r, gd)
        ax.plot(r / XS, gd, "o", ms=3.0, color=S.INK, zorder=5)
        ax.set_xlim(0, R_MAX / XS)
        ax.set_ylim(0, GR_YMAX)
        if PDE_UNITS:
            ax.set_xlabel(r"$r$")
            ax.set_xticks([0, 5, 10, 15, 20])
        else:
            ax.set_xlabel(r"$r/L$")
            ax.set_xticks([0.0, 0.05, 0.1, 0.15, 0.2])
            ax.set_xticklabels(["0", "0.05", "0.1", "0.15", "0.2"])
        ax.set_ylabel(rf"$g(r)$, {lab}")
        FF.panel_label(ax, f"({'cd'[k]})")
        rmse_inset(ax, err[grp])

    h = [Line2D([], [], color=S.INK, lw=2.0, marker="o", ms=3.4, label="PDE simulation")]
    h += [Line2D([], [], **STYLE[v]) for v in ARMS]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=FF.LEGEND)
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    S.save(fig, outdir, name)
    numbers[f"active_pw_zeta{z:g}"] = num
    numbers["active_pw_phi_vs_zeta"] = numbers_z


def fig_channels(sims, z, outdir, name, numbers):
    g0 = sims["c"][0][z]
    rc = 0.5 * (g0["edges"][1:] + g0["edges"][:-1])
    msk = CELL * rc < R_MAX
    r = CELL * rc[msk]
    gd_h, gd_i = g0["gd_h"].sum(0), g0["gd_idl"].sum(0)
    fig, axes = plt.subplots(2, 3, figsize=(S.COL2, 5.0))
    num = {}
    for n, (ax, k) in enumerate(zip(axes.flat, CH_ORDER)):
        ax.set_box_aspect(1)
        ax.axhline(1.0, color=S.MUTED, lw=0.8)
        gd = CM.g_of(gd_h, gd_i, [k])[msk]
        for v in ARMS:
            gs = g_pooled(sims[v], z, [k])[msk]
            ax.plot(r, gs, **nolab(STYLE[v]))
            ok = np.isfinite(gs) & np.isfinite(gd)
            num[f"L1_{CH_NAMES[k]}_{v}"] = float(np.mean(np.abs(gs[ok] - gd[ok])))
            num[f"shape_{CH_NAMES[k]}_{v}"] = feat(r, gs)
        num[f"shape_{CH_NAMES[k]}_data"] = feat(r, gd)
        ax.plot(r, gd, "o", ms=2.4, color=S.INK, zorder=5)
        ax.set_xlim(0, R_MAX)
        ax.set_ylim(0, None)
        ax.set_title(CH_NAMES[k], fontsize=FF.TITLE, pad=4)
        if n >= 3:
            ax.set_xlabel(r"$r$")
        if n % 3 == 0:
            ax.set_ylabel(r"$g(r)$")
        FF.panel_label(ax, f"({'abcdef'[n]})", x=-0.24)   # left of the title
    h = [Line2D([], [], color=S.INK, lw=2.0, marker="o", ms=3.4, label="PDE simulation")]
    h += [Line2D([], [], **STYLE[v]) for v in ARMS]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=FF.LEGEND)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    S.save(fig, outdir, name)
    numbers[f"active_channels_zeta{z:g}"] = num


def channel_table(sims, numbers):
    """Median over zeta of the per-channel L1 distance, for the table in the text."""
    out = {}
    for v in TABLE_ARMS:
        for k in range(6):
            vals = []
            for z in CM.ZETAS:
                g0 = sims["c"][0][z]
                rc = 0.5 * (g0["edges"][1:] + g0["edges"][:-1])
                msk = CELL * rc < R_MAX
                gd = CM.g_of(g0["gd_h"].sum(0), g0["gd_idl"].sum(0), [k])[msk]
                gs = g_pooled(sims[v], z, [k])[msk]
                ok = np.isfinite(gs) & np.isfinite(gd)
                vals.append(float(np.mean(np.abs(gs[ok] - gd[ok]))))
            out[f"{CH_NAMES[k]}_{v}"] = dict(median=float(np.median(vals)), per_zeta=vals)
    numbers["active_channels_L1_median_over_zeta"] = out
    for k in CH_ORDER:
        print(f"  {CH_NAMES[k]:22s} " + "  ".join(
            f"{v} {out[f'{CH_NAMES[k]}_{v}']['median']:.3f}" for v in TABLE_ARMS))


def phi_table(sims, numbers):
    """Per zeta: out-aster share at the first and the last frame, and the
    end-count ratio N_sim/N_data, for the data and each model."""
    rows = []
    for z in CM.ZETAS:
        cd = sims["c"][0][z]["counts_data"]
        row = dict(zeta=z, phi_data_t0=float(phi(cd[:, 0].mean(0))),
                   phi_data_t1=float(phi(cd[:, -1].mean(0))))
        for v in TABLE_ARMS:
            cs = np.concatenate([g[z]["counts_sim"] for g in sims[v]])
            row[f"phi_{v}_t1"] = float(phi(cs[:, -1].mean(0)))
            row[f"Nratio_{v}_t1"] = float(cs[:, -1].sum(-1).mean() / cd[:, -1].sum(-1).mean())
            for s, sn in enumerate(("out", "in", "sad")):
                row[f"ratio_{sn}_{v}_t1"] = float((cs[:, -1, s].mean() + 1) / (cd[:, -1, s].mean() + 1))
        rows.append(row)
        print(f"  zeta {z:4g}: phi data {row['phi_data_t0']:.3f} -> {row['phi_data_t1']:.3f} | " +
              " ".join(f"{v} {row[f'phi_{v}_t1']:.3f}" for v in TABLE_ARMS) + " | N ratio " +
              " ".join(f"{v} {row[f'Nratio_{v}_t1']:.2f}" for v in TABLE_ARMS))
    med = {k: float(np.median([r[k] for r in rows])) for k in rows[0] if k != "zeta"}
    print("  median over zeta: " + json.dumps({k: round(v, 3) for k, v in med.items()}))
    numbers["active_phi_table"] = dict(rows=rows, median_over_zeta=med)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=HERE)
    ap.add_argument("--zeta", type=float, default=30.0)
    ap.add_argument("--pde_units", action="store_true", help="x axis of (c, d) in PDE units, not r/L")
    a = ap.parse_args()
    global PDE_UNITS
    PDE_UNITS = a.pde_units
    S.apply()
    S.report_font()
    FF.apply()
    runs = PM.Runs("active", root=RF.SIMS)
    sims = {v: RF.load_copies(runs, v) for v in TABLE_ARMS}
    numbers = {}
    fig_main(sims, a.zeta, a.outdir, "mb_active_pairwise", numbers)
    fig_channels(sims, a.zeta, a.outdir, "mb_active_channels", numbers)
    print("median over zeta of the per-channel L1:")
    channel_table(sims, numbers)
    print("out-aster share and end-count ratio:")
    phi_table(sims, numbers)
    print(json.dumps(numbers[f"active_pw_zeta{a.zeta:g}"], indent=1))
    print(json.dumps(numbers[f"active_channels_zeta{a.zeta:g}"], indent=1))
    path = os.path.join(a.outdir, "figure_numbers.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(numbers)
    with open(path, "w") as f:
        json.dump(old, f, indent=1)
    print("numbers ->", path)


if __name__ == "__main__":
    main()
