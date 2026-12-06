# =============================================================================
# paper/pairwise_figures/fig1_pipeline.py
#
# Pipeline stage : 6 Figures
# Paper use      : Fig. pipeline (fig1_pipeline_rho)
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""
Fig. 1 -- pipeline schematic (v2).
(a) simulation data -> (b) graph network, many-body vs two-body
-> (c) comparison flow: passive XY control vs active polar fluid.

Physical Review style: two-column width 7.0 in, Helvetica, thin lines,
Okabe-Ito colours, vector PDF with embedded fonts.
Panel (a) is a real snapshot of the active polar fluid: conc_dx01 (dx = 0.1),
zeta = 30, seed 1, t = 100.2, the same frame and 24 x 24 window as Fig. 3 of
the paper. The graph in (b) is built on the defects of that window, with the
GNN cutoff of 20 cells (10 PDE units).
Outcomes in (c) follow the 29 Oct report (two-body network vs data).

Copy of scripts/fig1_pipeline.py for paper/pairwise_figures. The style
helper stays in scripts/pre_style.py. The figure goes to this folder.

    python3 paper/pairwise_figures/fig1_pipeline.py   (compute node)
    -> paper/pairwise_figures/fig1_pipeline.{pdf,png}
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from pre_style import distill  # noqa: E402
sys.path.insert(0, HERE)
import fig_fonts as FF  # noqa: E402  (font sizes of this folder)


def fs(size):
    """Font size of the original schematic, scaled for this folder."""
    return FF.SCHEMATIC_SCALE * size


OUT = HERE
# FIG1_DENSITY=1 (2026-11-29): spanner "Defect density", output fig1_pipeline_rho.{pdf,png}
DENSITY = os.environ.get("FIG1_DENSITY", "0") == "1"
NAME = "fig1_pipeline_rho" if DENSITY else "fig1_pipeline"

# ---------------------------------------------------------------- fonts
for p in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-*.otf") + \
        glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyreheros-*.otf"):
    try:
        fm.fontManager.addfont(p)
    except Exception:
        pass
_avail = {f.name for f in fm.fontManager.ttflist}
FONT = next((f for f in ["Helvetica", "Helvetica Neue", "Nimbus Sans", "TeX Gyre Heros",
                         "Arial", "Liberation Sans"] if f in _avail), "DejaVu Sans")
if FONT == "Nimbus Sans":
    print("Helvetica proper is not installed; using Nimbus Sans, URW's "
          "metric-identical Helvetica clone.")
elif not FONT.startswith("Helvetica"):
    print(f"WARNING: Helvetica not installed; using {FONT}. Install Helvetica "
          "(default on macOS) or point fm.fontManager.addfont() at its file.")
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": fs(7),
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.sf": FONT,
    "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
    "mathtext.default": "regular",
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})

# ---------------------------------------------------------------- colours
C_IN, C_OUT, C_SAD = "#D55E00", "#0072B2", "#CC79A7"   # Okabe-Ito
GREEN_D, GREEN_L = "#1b7837", "#dcefe2"                # pass
RED_D, RED_L = "#D55E00", "#fbe3d6"                    # fail
AMBER_D, AMBER_L = "#8c6d00", "#fbf0c9"                # pass only in a time range
BOX_BG, BOX_EC, TXT2 = "#f3f3f3", "0.55", "0.35"
SPECIES = {"in": (C_IN, "o", C_IN), "out": (C_OUT, "o", "white"),
           "sad": (C_SAD, "^", C_SAD)}


def defect(ax, x, y, kind, ms=5.0, z=5):
    col, mk, fc = SPECIES[kind]
    ax.plot(x, y, ls="none", marker=mk, ms=ms, mfc=fc, mec=col, mew=1.0, zorder=z)


def blank(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.patch.set_alpha(0)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- canvas (inches)
W, H = 7.0, 2.9
fig = plt.figure(figsize=(W, H))
cv = fig.add_axes([0, 0, 1, 1]); cv.set_xlim(0, W); cv.set_ylim(0, H)
cv.axis("off"); cv.set_zorder(-1)


def box(x0, y0, w, h, fc=BOX_BG, ec="none", lw=0.6, r=0.05, z=0):
    cv.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(p0, p1, lw=1.0, ms=8, col="0.3"):
    cv.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms,
                                 lw=lw, color=col, shrinkA=0, shrinkB=0, zorder=3))


def title(x, s):
    cv.text(x, 2.72, s, ha="center", va="center", fontsize=fs(8))


def label(x, s):
    cv.text(x, 2.86, s, ha="left", va="top", fontsize=fs(9), fontweight="bold")


def inch_axes(x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


# ================================================================ (a) data
# Fields are stored [x, y] on the dx = 0.1 grid; defects.csv x, y are in cells
# (0.5 PDE units). Everything below is shifted to window coordinates 0..L.
DATA = f"{ROOT}/scratch/conc_dx01/job_30.0"
SEED, FID = "seed_1", 100200                  # frame id x 1e-3 = t
X0, Y0, L = 34.0, 36.0, 24.0                  # window, PDE units
DX, CELL = 0.1, 0.5
RC = 20 * CELL                                # GNN cutoff
KIND = {"in_aster": "in", "out_aster": "out", "saddle": "sad"}

nx, ny, c = (np.load(f"{DATA}/data1/{SEED}/{f}_{FID}.npy").astype(np.float64)
             for f in ("nx", "ny", "c"))
ngrid = c.shape[0]
g0, h0, m = int(round(X0 / DX)), int(round(Y0 / DX)), int(round(L / DX))
cw_ = slice(g0, g0 + m), slice(h0, h0 + m)
c_win, px, py = (a[cw_].T for a in (c, nx, ny))          # rows = y
g = np.arange(m) * DX
X, Y = np.meshgrid(g, g)

dfa = pd.read_csv(f"{DATA}/workflow_outputs/{SEED}/defects.csv")
df = dfa[dfa.frame == FID]
# guard against the x/y transpose trap: in-asters must sit on c peaks
ins = df.type.values == "in_aster"
ii = np.rint(df.x.values[ins] * CELL / DX).astype(int) % ngrid
jj = np.rint(df.y.values[ins] * CELL / DX).astype(int) % ngrid
ratio, ratio_T = np.median(c[ii, jj]) / c.mean(), np.median(c[jj, ii]) / c.mean()
print(f"in-aster c/cbar = {ratio:.2f} (transposed {ratio_T:.2f})")
assert ratio > 2.0 and ratio > 2 * ratio_T, "defect/field orientation mismatch"

xd, yd = df.x.values * CELL - X0, df.y.values * CELL - Y0
inside = (xd >= 0) & (xd < L) & (yd >= 0) & (yd < L)
DEFECTS = [(x, y, KIND[k]) for x, y, k in zip(xd[inside], yd[inside], df.type.values[inside])]
print(f"zeta=30 t={FID * 1e-3:.1f}: {len(DEFECTS)} defects in window",
      {k: sum(d[2] == k for d in DEFECTS) for k in ("in", "out", "sad")})

amp = np.hypot(px, py)
p_ref = np.percentile(amp, 95)                # bulk |p| -> unit arrows
print(f"|p| percentiles 5/50/95: {np.percentile(amp, [5, 50, 95]).round(3)}; "
      f"c window min/median/max: {c_win.min():.2f}/{np.median(c_win):.2f}/{c_win.max():.2f}")

label(0.03, "(a)")
title(0.86, "Simulation data")
ax_a = inch_axes(0.10, 0.80, 1.55, 1.55)
ax_a.imshow(c_win, extent=(0, L, 0, L), origin="lower", cmap="Greens",
            vmin=0.2, vmax=4.2, interpolation="bilinear")
st = m // 15
s = slice(st // 2, None, st)
ax_a.quiver(X[s, s], Y[s, s], px[s, s] / p_ref, py[s, s] / p_ref, color="0.12",
            pivot="mid", scale=26, width=0.006, headwidth=3.2, headlength=3.5,
            headaxislength=3.2)
for x0, y0, k in DEFECTS:
    defect(ax_a, x0, y0, k, ms=5.2)
ax_a.set_xlim(0, L); ax_a.set_ylim(0, L); ax_a.set_xticks([]); ax_a.set_yticks([])

# legend
for i, (k, lab) in enumerate([("in", "in-aster"), ("out", "out-aster"), ("sad", "saddle")]):
    xx = 0.16 + i * 0.58                   # wider gaps for the larger text
    defect(cv, xx, 0.52, k, ms=4.5)
    cv.text(xx + 0.07, 0.52, lab, va="center", fontsize=fs(6.3))

# ================================================================ (b) networks
bx0, bx1 = 1.88, 4.02
label(bx0, "(b)")
title((bx0 + bx1) / 2, "Graph network")
box(bx0, 0.10, bx1 - bx0, 2.50, fc=BOX_BG, z=-2)

ax_g = inch_axes(2.40, 1.43, 1.10, 1.10)
pos = np.array([(d[0], d[1]) for d in DEFECTS]); rc = RC
# focal node: the in-aster closest to the window centre
foc = min((i for i, d in enumerate(DEFECTS) if d[2] == "in"),
          key=lambda i: np.hypot(*(pos[i] - L / 2)))
for i in range(len(pos)):
    for j in range(i + 1, len(pos)):
        if np.hypot(*(pos[i] - pos[j])) < rc:
            hi = foc in (i, j)
            ax_g.plot(*zip(pos[i], pos[j]), color="0.25" if hi else "0.6",
                      lw=0.9 if hi else 0.5, zorder=1)
ax_g.add_patch(Circle(pos[foc], rc, fc="none", ec="0.4", lw=0.5, ls=(0, (2, 1.5))))
for x0, y0, k in DEFECTS:
    defect(ax_g, x0, y0, k, ms=5.0)
pad = 0.04 * L                               # keep markers of edge defects whole
ax_g.set_xlim(-pad, L + pad); ax_g.set_ylim(-pad, L + pad); ax_g.set_aspect("equal")
blank(ax_g)

# split into the two variants
vb = [(bx0 + 0.07, "Many-body", "full network"),
      (bx0 + 1.10, "Two-body", "pairs only")]
VW, VY0, VH = 0.97, 0.18, 1.08
for x0, t1, t2 in vb:
    box(x0, VY0, VW, VH, fc="white", ec=BOX_EC, lw=0.6, r=0.05)
    cv.text(x0 + VW / 2, VY0 + VH - 0.13, t1, ha="center", va="center",
            fontsize=fs(7.5), fontweight="bold")
    cv.text(x0 + VW / 2, VY0 + VH - 0.28, t2, ha="center", va="center",
            fontsize=fs(6.3), color=TXT2)
    arrow(((bx0 + bx1) / 2, 1.40), (x0 + VW / 2, VY0 + VH + 0.02), lw=0.8, ms=6)

# --- many-body pictogram: whole neighbourhood acts on i at once
ax_m = inch_axes(vb[0][0] + 0.06, VY0 + 0.05, VW - 0.12, 0.68)
P = {"i": (0, 0), "j": (1.0, 0.35), "k": (-0.2, 1.0), "l": (-0.95, -0.35)}
from matplotlib.patches import Ellipse  # noqa: E402
ax_m.add_patch(Ellipse((0.0, 0.25), 2.75, 2.1, fc="#e3e3e3", ec="0.55",
                       lw=0.5, zorder=0))
for a, b in (("i", "j"), ("i", "k"), ("i", "l"), ("j", "k"), ("k", "l"), ("j", "l")):
    ls = "-" if "i" in (a, b) else (0, (1.5, 1.2))
    ax_m.plot(*zip(P[a], P[b]), color="0.3", lw=0.7, ls=ls, zorder=1)
for nm, kind in (("i", "in"), ("j", "sad"), ("k", "out"), ("l", "sad")):
    defect(ax_m, *P[nm], kind, ms=5.0)
ax_m.set_xlim(-1.5, 1.5); ax_m.set_ylim(-0.9, 1.4); ax_m.set_aspect("equal")
blank(ax_m)

# --- two-body pictogram: i with each neighbour separately, summed
ax_t = inch_axes(vb[1][0] + 0.04, VY0 + 0.05, VW - 0.08, 0.68)
partners = ["sad", "out", "sad"]
for n_, kind in enumerate(partners):
    cx = n_ * 1.45
    ax_t.add_patch(FancyBboxPatch((cx - 0.22, -0.28), 0.44, 1.56,
                   boxstyle="round,pad=0,rounding_size=0.22",
                   fc="#e3e3e3", ec="0.55", lw=0.5, zorder=0))
    ax_t.plot([cx, cx], [0, 1.0], color="0.3", lw=0.7, zorder=1)
    defect(ax_t, cx, 0.0, "in", ms=5.0)
    defect(ax_t, cx, 1.0, kind, ms=5.0)
    if n_ < 2:
        ax_t.text(cx + 0.725, 0.5, "+", ha="center", va="center", fontsize=fs(9),
                  color="0.3")
ax_t.set_xlim(-0.45, 3.35); ax_t.set_ylim(-0.6, 1.6); ax_t.set_aspect("equal")
blank(ax_t)

# ================================================================ (c) comparison
cx0 = 4.28                    # table left edge (inches)
COLW = [0.66, 0.72, 0.40, 0.42, 0.46]   # network | system | number | species | arrangement
cw = sum(COLW)
label(4.22, "(c)")
title(cx0 + cw / 2, "Test for many-body effects")
arrow((bx1 + 0.03, 2.50), (cx0 - 0.03, 2.50))
arrow((1.70, 1.57), (bx0 - 0.03, 1.57))

flow = [(2.32, "Simulate coarsening with each network"),
        (1.92, "Compare with simulation data")]
for y0, txt in flow:
    box(cx0, y0, cw, 0.26, fc="white", ec=BOX_EC, lw=0.6, r=0.05)
    cv.text(cx0 + cw / 2, y0 + 0.13, txt, ha="center", va="center", fontsize=fs(6.8))
arrow((cx0 + cw / 2, 2.32), (cx0 + cw / 2, 2.19), lw=0.8, ms=6)
arrow((cx0 + cw / 2, 1.92), (cx0 + cw / 2, 1.76), lw=0.8, ms=6)


def mark(x, y, ok, s=0.06):
    if ok:
        cv.plot([x - s, x - 0.25 * s, x + 1.1 * s], [y, y - 0.8 * s, y + 0.9 * s],
                color=GREEN_D, lw=1.2, solid_capstyle="round", zorder=5)
    else:
        for sx in (1, -1):
            cv.plot([x - 0.85 * s, x + 0.85 * s], [y - sx * 0.85 * s, y + sx * 0.85 * s],
                    color=RED_D, lw=1.2, solid_capstyle="round", zorder=5)


xs = np.concatenate([[cx0], cx0 + np.cumsum(COLW)])      # column edges
header = ["Network", "System", "total", "each\nspecies", "Arrange-\nment"]
rows = [  # network, system, (number, species, arrangement); many-body last
    ("Two-body", "Passive XY", (1, 1, 1)),
    # total number: correct only up to the end of the training range (t = 2000);
    # 74% too high at t = 1e4 (zeta = 30) -> fails over long times (cross)
    ("Two-body", "Active polar", (0, 0, 0)),
    ("Many-body", "Both", (1, 1, 1)),
]
y_top, hh, rh = 1.72, 0.40, 0.30          # top rule, header height, row height
y_mid = y_top - hh
y_bot = y_mid - len(rows) * rh
y_sub = y_top - 0.135                     # rule under the "Defect number" spanner

for n_, t in enumerate(header):
    xc = 0.5 * (xs[n_] + xs[n_ + 1])
    left = n_ < 2
    yc = 0.5 * (y_sub + y_mid) if n_ in (2, 3) else y_top - hh / 2
    cv.text(xs[n_] + 0.04 if left else xc, yc, t,
            ha="left" if left else "center", va="center", fontsize=fs(6.4),
            fontweight="bold", linespacing=1.05)
cv.text(0.5 * (xs[2] + xs[4]), 0.5 * (y_top + y_sub), "Defect density" if DENSITY else "Defect number", ha="center",
        va="center", fontsize=fs(6.4), fontweight="bold")
cv.plot([xs[2] + 0.03, xs[4] - 0.03], [y_sub, y_sub], color="0.1", lw=0.4, zorder=3)

for r_, (net, sysname, outs) in enumerate(rows):
    yb = y_mid - (r_ + 1) * rh
    cv.text(xs[0] + 0.04, yb + rh / 2, net, ha="left", va="center", fontsize=fs(6.8))
    cv.text(xs[1] + 0.04, yb + rh / 2, sysname, ha="left", va="center", fontsize=fs(6.8))
    for n_, ok in enumerate(outs):
        x0 = xs[n_ + 2]
        partial = ok == 0.5
        fc = AMBER_L if partial else (GREEN_L if ok else RED_L)
        cv.add_patch(mpl.patches.Rectangle((x0 + 0.02, yb + 0.025), COLW[n_ + 2] - 0.04,
                     rh - 0.05, fc=fc, ec="none", zorder=2))
        if partial:   # correct only at early times: the time range in place of a mark
            cv.text(x0 + COLW[n_ + 2] / 2, yb + rh / 2, r"$t\leq2000$", ha="center",
                    va="center", fontsize=fs(5.6), color=AMBER_D, zorder=5)
        else:
            mark(x0 + COLW[n_ + 2] / 2, yb + rh / 2, ok)
    if r_ == len(rows) - 2:   # thin rule separating the reference row
        cv.plot([cx0, cx0 + cw], [yb, yb], color="0.6", lw=0.4, zorder=3)

for y, lw in ((y_top, 0.8), (y_mid, 0.5), (y_bot, 0.8)):   # booktabs rules
    cv.plot([cx0, cx0 + cw], [y, y], color="0.1", lw=lw, zorder=3)

os.makedirs(OUT, exist_ok=True)
fig.savefig(f"{OUT}/{NAME}.pdf")
distill(f"{OUT}/{NAME}.pdf")           # re-embed fonts as Type 1C
fig.savefig(f"{OUT}/{NAME}.png", dpi=300)
print("font used:", FONT)
print("wrote", f"{OUT}/fig1_pipeline.pdf")
