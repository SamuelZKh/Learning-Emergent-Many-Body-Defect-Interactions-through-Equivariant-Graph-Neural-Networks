#!/usr/bin/env python3
# =============================================================================
# paper/pairwise_figures/make_c_response_figure.py
#
# Pipeline stage : 6 Figures
# Paper use      : c-response helpers (imported by the mechanism figure)
# Imported by    : paper/pairwise_figures/make_mechanism_figure.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""GNN check of the panel (c) picture of mb_mechanism: the response of the motion to the in-aster c.

  mb_c_response  (a) local swap: closing speed of in-aster/saddle mutual-nearest pairs (r_1 = 1-4)
                     against the c scale s of the pair's own in-aster, v(s) / v(1), zeta_in 10/20/50
                 (b) who slows: linear response of the in-aster speed and of the saddle speed
                     (per ln s, relative to the closing speed), zeta_in 10/20/50
                 (c) global swap (c of all in-asters times s): linear response d of the approach
                     speed per receiver class at r_1 = 1-2, zeta_in 20 and 50 (pair channels and
                     the out-aster controls)
                 (d) lone pair (no other defect) at r = 2: F_in<-sad and F_sad<-in against c_in,
                     zeta 10/20/50 (> 0 = away from the partner)
  Full GNN (c + c-small, 6 copies): plain line + copy band (or dots); two-body GNN (TB-8k, 3 copies):
  -o- with copy min-max bars (style of mb_zeta_swap).

Data: results/manybody_physics/E_trend/c_response/{c_response.npz, summary.json}
(scripts/manybody_physics/c_response.py; predictions fixed in PREDICTIONS.md before the run).
Linear response d = [v(1.41) - v(0.71)] / ln 2 / |v(1)|. PDE units for (d): F = (0.5/0.3) x cells/frame.
Numbers go to figure_numbers.json (key "c_response").

  srun -p standard -N1 -c 1 --mem=4G -t 00:10:00 python3 paper/pairwise_figures/make_c_response_figure.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "paper", "summary_figures"))
import make_summary_figures as MS                        # noqa: E402

S, FF, plt = MS.S, MS.FF, MS.plt
from matplotlib.lines import Line2D                      # noqa: E402

TINY, SMALL = MS.TINY, MS.SMALL
V = 0.5 / 0.3
SRC = os.path.join(ROOT, "results", "manybody_physics", "E_trend", "c_response")
FULL = ["c_copy0", "c_copy1", "c_copy2", "c-small_copy0", "c-small_copy1", "c-small_copy2"]
PAIR = ["TB-8k_copy0", "TB-8k_copy1", "TB-8k_copy2"]
ZC = dict(zip((10.0, 20.0, 50.0), S.ramp(S.BLUE_RAMP, 3, 0.15, 1.0)))
LAB = {"full": "full GNN (6 copies)", "pair": "two-body GNN (3 copies)"}


def fam_idx(cop):
    return {"full": [cop.index(c) for c in FULL], "pair": [cop.index(c) for c in PAIR]}


def draw(ax, x, y, col, fam, lo=None, hi=None, ms=3.4):
    """Full GNN: plain line + band (y = mean, lo/hi = range); two-body: -o- with bars."""
    if fam == "full":
        if lo is not None:
            ax.fill_between(x, lo, hi, color=col, alpha=0.22, lw=0)
        ax.plot(x, y, "-", color=col, lw=1.6)
    else:
        yerr = None if lo is None else [y - lo, hi - y]
        ax.errorbar(x, y, yerr=yerr, fmt="-o", color=col, lw=0.9, ms=ms, mfc="white", mec=col, mew=0.9, capsize=0)


def panel_local(ax, d, I, num):
    PL, scl2, zin2 = d["PL"], d["scl2"], d["zin2"]
    out = {}
    for zi, z in enumerate(zin2):
        for fam in ("full", "pair"):
            close = PL[I[fam], :, zi, :, :].sum(-1).mean(1)                 # (copy, s)
            rel = close / close[:, [1]]
            draw(ax, scl2, rel.mean(0), ZC[float(z)], fam, rel.min(0), rel.max(0))
            out[f"{fam}|{z:g}"] = dict(mean=rel.mean(0).tolist(), min=rel.min(0).tolist(), max=rel.max(0).tolist())
    ax.axhline(1.0, color=S.MUTED, lw=0.6, zorder=0)
    ax.set_xscale("log")
    MS.log_ticks(ax.xaxis, [0.71, 1.0, 1.41], ["0.71", "1", "1.41"])
    ax.set_xlim(0.66, 1.52)
    ax.set_xlabel(r"own $c_{\rm in}$ scale $s$")
    ax.set_ylabel(r"closing speed, $v(s)/v(1)$")
    MS.note(ax, 0.96, 0.96, "own in-aster only\n" + r"$r_1=1$–$4$", ha="right", va="top", fontsize=TINY)
    num["local_close_rel"] = out


def panel_split(ax, d, I, S2, num):
    zin2 = d["zin2"]
    out = {}
    for k, (part, col, mk) in enumerate((("lin_in", S.SPECIES_COLOR["in_aster"], "o"),
                                         ("lin_sad", S.SPECIES_COLOR["saddle"], "X"))):
        for fam in ("full", "pair"):
            vals = np.array([S2["G2"][f"{z:g}"][part] for z in zin2])        # (zeta, copy)
            v = vals[:, I[fam]]
            x = np.arange(len(zin2)) + (k - 0.5) * 0.36 + (0.09 if fam == "pair" else -0.09)
            if fam == "full":
                for j in range(v.shape[1]):
                    ax.plot(x + (j - 2.5) * 0.012, v[:, j], mk, ls="none", ms=3.6 if mk == "o" else 4.0, color=col,
                            mec="white", mew=0.3, zorder=3)
            else:
                m = v.mean(1)
                ax.errorbar(x, m, yerr=[m - v.min(1), v.max(1) - m], fmt=mk, ls="none", ms=3.6 if mk == "o" else 4.0,
                            color=col, mfc="white", mec=col, mew=0.9, capsize=0, zorder=3)
            out[f"{fam}|{part}"] = v.tolist()
    ax.axhline(0.0, color=S.INK2, lw=0.6)
    ax.set_xticks(range(len(zin2)))
    ax.set_xticklabels([f"{z:g}" for z in zin2])
    ax.set_xlim(-0.6, len(zin2) - 0.4)
    ax.set_xlabel(r"$\zeta_{\rm in}$")
    ax.set_ylabel(r"response per $\ln s$")
    hs = [Line2D([], [], color=S.SPECIES_COLOR["in_aster"], ls="none", marker="o", ms=4, label="in-aster speed"),
          Line2D([], [], color=S.SPECIES_COLOR["saddle"], ls="none", marker="X", ms=4.5, label="saddle speed")]
    ax.legend(handles=hs, loc="lower left", fontsize=TINY - 0.5, handletextpad=0.3, borderaxespad=0.3, frameon=False)
    num["local_split"] = out


def panel_classes(ax, d, I, S2, num):
    """Global swap: absolute change of the approach speed per ln s (PDE units), r_1 = 1-2.
    Absolute, not relative: the relative response blows up where v(1) ~ 0 (sad<-in at zeta 50)."""
    zin, scl = d["zin"], d["scl"]
    S1, N1 = d["S1"], d["N1"]
    names = [("in<-sad", "in\n←sad"), ("sad<-in", "sad\n←in"), ("out<-sad", "out\n←sad"), ("sad<-out", "sad\n←out")]
    cls = [str(c) for c in d["classes"]]
    zs = (20.0, 50.0)
    out = {}
    for k, (cname, _) in enumerate(names):
        kk = cls.index(cname)
        n = max(N1[:, kk, 1].sum(), 1)
        v = S1[:, :, :, :, kk, 1].sum(1) / n * V                              # (copy, zeta, s)
        dv = (v[:, :, 3] - v[:, :, 1]) / np.log(scl[3] / scl[1])               # (copy, zeta)
        for j, z in enumerate(zs):
            zi = int(np.argmin(abs(zin - z)))
            col = ZC[z]
            for fam, off in (("full", -0.1), ("pair", 0.1)):
                vv = dv[I[fam], zi]
                x = k + (j - 0.5) * 0.42 + off
                if fam == "full":
                    ax.plot(x + np.linspace(-0.04, 0.04, len(vv)), vv, "o", ms=3.2, color=col, mec="white", mew=0.3)
                else:
                    m = vv.mean()
                    ax.errorbar([x], [m], yerr=[[m - vv.min()], [vv.max() - m]], fmt="o", ms=3.4, color=col,
                                mfc="white", mec=col, mew=0.9, capsize=0)
                out[f"{fam}|{cname}|{z:g}"] = vv.tolist()
    ax.axhline(0.0, color=S.INK2, lw=0.6)
    ax.axvline(1.5, color=S.MUTED, lw=0.6, ls=":")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n for _, n in names], fontsize=FF.TICK - 3)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel(r"$\Delta v_1$ per $\ln s$")
    MS.note(ax, 0.03, 0.04, r"all in-asters, $r_1=1$–$2$", va="bottom", fontsize=TINY)
    ax.text(0.75, 1.01, "controls", transform=ax.transAxes, ha="center", va="bottom", fontsize=TINY, color=S.INK2)
    num["global_classes_dv_PDE"] = out


def panel_lone(ax, d, I, num):
    K3, c3, r3, zin = d["K3"], d["c3"], d["r3_cells"], d["zin"]
    ri = int(np.argmin(abs(r3 - 4.0)))
    keep = np.isin(np.round(c3, 2), [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])
    out = {}
    for kk, (name, ls) in enumerate((("in<-sad", "-"), ("sad<-in", "--"))):
        for z in (10.0, 50.0):
            zi = int(np.argmin(abs(zin - z)))
            for fam in ("full", "pair"):
                F = V * K3[I[fam], zi][:, keep, ri, kk]                         # (copy, c)
                m = F.mean(0)
                if fam == "full":
                    ax.fill_between(c3[keep], F.min(0), F.max(0), color=ZC[z], alpha=0.18, lw=0)
                    ax.plot(c3[keep], m, ls, color=ZC[z], lw=1.5)
                else:
                    ax.errorbar(c3[keep], m, yerr=[m - F.min(0), F.max(0) - m], fmt="o", ls=ls, color=ZC[z], lw=0.8,
                                ms=3.0, mfc="white", mec=ZC[z], mew=0.8, capsize=0)
                out[f"{fam}|{name}|{z:g}"] = dict(c=c3[keep].tolist(), mean=m.tolist())
    ax.axhline(0.0, color=S.INK2, lw=0.6)
    ax.set_xscale("log")
    MS.log_ticks(ax.xaxis, [1.5, 3, 6, 12], ["1.5", "3", "6", "12"])
    ax.set_xlabel(r"$c_{\rm in}$")
    ax.set_ylabel(r"lone pair $F(r{=}2)$")
    ax.set_ylim(-0.27, 0.19)
    hs = [Line2D([], [], color=S.INK2, lw=1.4, ls="-", label="in-aster ← saddle"),
          Line2D([], [], color=S.INK2, lw=1.4, ls="--", label="saddle ← in-aster")]
    ax.legend(handles=hs, loc="lower right", fontsize=TINY - 0.5, handlelength=1.8, borderaxespad=0.3, frameon=False)
    MS.note(ax, 0.03, 0.96, r"$>0$: away from partner", va="top", fontsize=TINY)
    # sign change of the force on the saddle (copy mean): c* and zeta c* at each zeta
    cross = {}
    for fam in ("full", "pair"):
        for zi, z in enumerate(zin):
            F = K3[I[fam], zi][:, :, ri, 1].mean(0)                          # over all c3
            sgn = np.sign(F)
            k = np.flatnonzero(np.diff(sgn) != 0)
            if len(k):
                j = k[0]
                lc = np.interp(0.0, [F[j], F[j + 1]] if F[j] < F[j + 1] else [F[j + 1], F[j]],
                               [np.log(c3[j]), np.log(c3[j + 1])] if F[j] < F[j + 1] else
                               [np.log(c3[j + 1]), np.log(c3[j])])
                cross[f"{fam}|{z:g}"] = dict(c_star=float(np.exp(lc)), zeta_c_star=float(z * np.exp(lc)),
                                             sign_low_c=int(sgn[0]), sign_high_c=int(sgn[-1]))
            else:
                cross[f"{fam}|{z:g}"] = dict(c_star=None, sign_all=int(sgn[0]))
    num["lone_pair_F_r2"] = out
    num["lone_pair_saddle_sign_change"] = cross


def main():
    S.apply()
    FF.apply()
    d = np.load(os.path.join(SRC, "c_response.npz"))
    S2 = json.load(open(os.path.join(SRC, "summary.json")))
    I = fam_idx([str(c) for c in d["copies"]])
    num = {"source": os.path.relpath(SRC, ROOT), "outcomes": {p: S2[p]["outcome"] for p in ("P1", "P2", "P3", "P4")}}
    fig, axs = plt.subplots(2, 2, figsize=(5.2, 5.0))
    panel_local(axs[0, 0], d, I, num)
    panel_split(axs[0, 1], d, I, S2, num)
    panel_classes(axs[1, 0], d, I, S2, num)
    panel_lone(axs[1, 1], d, I, num)
    for ax, s in zip(axs.flat, ("(a)", "(b)", "(c)", "(d)")):
        FF.panel_label(ax, s, x=-0.02, y=1.04)
    hz = [Line2D([], [], color=ZC[z], lw=2.0, label=rf"$\zeta_{{\rm in}}={z:g}$") for z in (10.0, 20.0, 50.0)]
    hf = [Line2D([], [], color=S.INK2, lw=1.6, label=LAB["full"]),
          Line2D([], [], color=S.INK2, lw=0.9, marker="o", ms=3.4, mfc="white", mew=0.9, label=LAB["pair"])]
    fig.legend(handles=hz, loc="upper center", ncol=3, fontsize=TINY, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.6, columnspacing=1.2)
    fig.legend(handles=hf, loc="upper center", ncol=2, fontsize=TINY, frameon=False, bbox_to_anchor=(0.5, 0.962),
               handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.0, h_pad=1.6)
    S.save(fig, HERE, "mb_c_response")
    fn = os.path.join(HERE, "figure_numbers.json")
    allnums = json.load(open(fn)) if os.path.exists(fn) else {}
    allnums["c_response"] = num
    json.dump(allnums, open(fn, "w"), indent=1)
    print(json.dumps(num["outcomes"]))
    print(json.dumps(num["lone_pair_saddle_sign_change"], indent=0))


if __name__ == "__main__":
    main()
