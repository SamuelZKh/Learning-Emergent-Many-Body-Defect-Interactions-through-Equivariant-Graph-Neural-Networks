# =============================================================================
# paper/pairwise_figures/fig_mace2d_schematic.py
#
# Pipeline stage : 6 Figures
# Paper use      : Fig. fig_mace2d_schematic (App. Network)
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""
Schematic of the MACE-2D network (appendix, subsection MACE-2D).

Panels, left to right:
  (a) input graph: defects are nodes, directed edges j -> i inside r_c
  (b) node and edge embeddings
  (c) one interaction layer (the model applies it two times)
  (d) readout and mobility

The blocks follow src/mace2d.py:
  node_embed  = Linear([one-hot(s_i), c_i, zeta/20]) -> l=0 features
  edge basis  = Bessel(n_r) x quintic envelope, Y(theta) up to l=2
  interaction = radial MLP R_l(r, c_i, c_j) -> A_i,l -> B_i (nu=1,2)
                -> species gain -> residual W_res h
  readout     = l=1 features of each layer; the last layer is gated by an
                MLP of the scalar features; the layer outputs are added.

Physical Review style: two-column width 7.0 in, Nimbus Sans (Helvetica
clone), vector PDF with embedded fonts. No data is read.

    srun --partition=standard --time=00:10:00 \
        python3 paper/pairwise_figures/fig_mace2d_schematic.py
    -> paper/pairwise_figures/fig_mace2d_schematic.{pdf,png}
"""
import glob
import os
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import (FancyArrowPatch, FancyBboxPatch, Circle,  # noqa: E402
                                Arc, Rectangle)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from pre_style import distill  # noqa: E402
sys.path.insert(0, HERE)
import fig_fonts as FF  # noqa: E402


def fs(size):
    return FF.SCHEMATIC_SCALE * size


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
print("font:", FONT)
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": fs(7),
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.sf": FONT,
    "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
    "mathtext.default": "regular",
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})

# ---------------------------------------------------------------- colours
C_IN, C_OUT, C_SAD = "#D55E00", "#0072B2", "#CC79A7"   # Okabe-Ito, as Fig. 1
BOX_BG, TXT2 = "#f3f3f3", "0.35"
C_L0, C_L1, C_L2 = "#bdbdbd", "#0072B2", "#009E73"     # irreps l = 0, 1, 2
SUB_BG = "white"
SPECIES = {"in": (C_IN, "o", C_IN), "out": (C_OUT, "o", "white"),
           "sad": (C_SAD, "^", C_SAD)}

W, H = 7.0, 3.45
fig = plt.figure(figsize=(W, H))
cv = fig.add_axes([0, 0, 1, 1]); cv.set_xlim(0, W); cv.set_ylim(0, H)
cv.axis("off")


def box(x0, y0, w, h, fc=BOX_BG, ec="none", lw=0.6, r=0.05, z=0, ls="-"):
    cv.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def arrow(p0, p1, lw=0.9, ms=7, col="0.3", cs="arc3", z=4):
    cv.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms,
                                 lw=lw, color=col, shrinkA=0, shrinkB=0, zorder=z,
                                 connectionstyle=cs))


def text(x, y, s, size=6.3, ha="center", va="center", col="k", **kw):
    # All text is black; the col argument is kept for old calls only.
    cv.text(x, y, s, ha=ha, va=va, fontsize=fs(size), color="k", zorder=6, **kw)


def label(x, s):
    cv.text(x, H - 0.04, s, ha="left", va="top", fontsize=fs(9), fontweight="bold")


def title(x, s):
    cv.text(x, H - 0.13, s, ha="center", va="center", fontsize=fs(7.6))


def defect(x, y, kind, ms=6.0, z=5):
    col, mk, fc = SPECIES[kind]
    cv.plot(x, y, ls="none", marker=mk, ms=ms, mfc=fc, mec=col, mew=1.0, zorder=z)


def feature_stack(x0, y0, w, h, active=(0, 1, 2), n_ch=4):
    """Feature array h_i: rows = channels, column blocks = l=0 | l=1 | l=2.
    Inactive irreps are drawn empty."""
    cols = [(0, C_L0), (1, C_L1), (1, C_L1), (2, C_L2), (2, C_L2)]
    cw, rh = w / 5, h / n_ch
    for k, (l, c) in enumerate(cols):
        for r in range(n_ch):
            cv.add_patch(Rectangle((x0 + k * cw, y0 + r * rh), cw, rh,
                                   fc=c if l in active else "white",
                                   ec="white" if l in active else "0.7",
                                   lw=0.4, zorder=5))


TOP = H - 0.27          # top of the panel boxes
BOT = 0.50              # bottom of the panel boxes

# ================================================================ (a) graph
ax0, ax1 = 0.04, 1.62
label(ax0, "(a)")
title((ax0 + ax1) / 2, "Defect graph")
box(ax0, BOT, ax1 - ax0, TOP - BOT, z=-2)

ci = np.array([0.83, 1.78])           # receiver i (in-aster)
rc = 0.66
cv.add_patch(Circle(ci, rc, fc="white", ec="0.4", lw=0.6, ls=(0, (2.5, 1.5)), zorder=1))
nbrs = [((0.36, 0.33), "sad"), ((-0.28, 0.42), "out"), ((-0.44, -0.18), "sad"),
        ((0.12, -0.50), "out"), ((0.50, -0.22), "in")]
far = [((0.62, 0.86), "out"), ((-0.65, 0.84), "in"), ((0.62, -0.74), "sad")]
for (dx, dy), k in far:
    defect(ci[0] + dx, ci[1] + dy, k, ms=5.0)
for idx, ((dx, dy), k) in enumerate(nbrs):
    pj = ci + np.array([dx, dy])
    d = np.hypot(dx, dy)
    u = np.array([dx, dy]) / d
    hl = idx == 0
    arrow(pj - 0.07 * u, ci + 0.07 * u, lw=0.9 if hl else 0.55, ms=5,
          col="0.15" if hl else "0.55", z=2)
    defect(*pj, k, ms=5.5)
defect(*ci, "in", ms=7.0)
text(ci[0] - 0.13, ci[1] + 0.05, "$i$", size=6.8, ha="center")
pj0 = ci + np.array(nbrs[0][0])
text(pj0[0] + 0.07, pj0[1] + 0.06, "$j$", size=6.8, ha="left")
# r_ij and theta_ij
mid = (ci + pj0) / 2
text(mid[0] - 0.05, mid[1] + 0.09, "$r_{ij}$", size=6.3, ha="right")
cv.plot([ci[0], ci[0] + 0.30], [ci[1], ci[1]], color="0.4", lw=0.5, ls=":", zorder=2)
ang = np.degrees(np.arctan2(nbrs[0][0][1], nbrs[0][0][0]))
cv.add_patch(Arc(ci, 0.36, 0.36, theta1=0, theta2=ang, color="0.3", lw=0.6, zorder=3))
text(ci[0] + 0.24, ci[1] + 0.07, r"$\theta_{ij}$", size=5.8, ha="left")
# r_c
a = np.radians(-128)
cv.annotate("", xy=ci + rc * np.array([np.cos(a), np.sin(a)]), xytext=ci,
            arrowprops=dict(arrowstyle="-|>", lw=0.5, color="0.4", mutation_scale=5),
            zorder=3)
text(ci[0] - 0.42, ci[1] - 0.40, "$r_c$", size=6.3, col="0.25")

# node inputs and graph rules
yy = 0.96
text(ax0 + 0.08, yy, "node $i$:", size=6.0, ha="left", col=TXT2)
text(ax0 + 0.08, yy - 0.17, r"species $s_i$, $\tilde c_i$, $\zeta$", size=6.0, ha="left")
text(ax0 + 0.08, yy - 0.36, r"edges: $k$ nearest, $r<r_c$", size=6.0, ha="left", col=TXT2)
# species legend
for n, (k, lab) in enumerate([("in", "in"), ("out", "out"), ("sad", "saddle")]):
    xx = ax0 + 0.12 + n * 0.42
    defect(xx, BOT - 0.17, k, ms=4.8)
    text(xx + 0.06, BOT - 0.17, lab, size=5.8, ha="left")

# ================================================================ (b) embedding
bx0, bx1 = 1.76, 3.02
bxc = (bx0 + bx1) / 2
label(bx0, "(b)")
title(bxc, "Embedding")
box(bx0, BOT, bx1 - bx0, TOP - BOT, z=-2)

# edge embedding (top)
ey0, ey1 = 1.69, TOP - 0.10
box(bx0 + 0.07, ey0, bx1 - bx0 - 0.14, ey1 - ey0, fc=SUB_BG, ec="0.6", lw=0.5)
text(bxc, ey1 - 0.12, "Edges", size=6.4, fontweight="bold")
gx0, gy0, gw, gh = bx0 + 0.16, ey1 - 0.62, bx1 - bx0 - 0.32, 0.36
r = np.linspace(1e-3, 1, 200)
env = 1 - 21 * r**5 + 35 * r**6 - 15 * r**7       # polynomial envelope, p=5
for n, c in zip(range(1, 4), ["0.15", "0.45", "0.7"]):
    b = np.sin(n * np.pi * r) / r * env
    b = b / np.abs(b).max()
    cv.plot(gx0 + gw * r, gy0 + gh * (0.5 + 0.45 * b), color=c, lw=0.7, zorder=5)
cv.plot([gx0, gx0 + gw], [gy0 + gh * 0.5] * 2, color="0.75", lw=0.4, zorder=4)
text(gx0 + gw, gy0 + gh * 0.95, "$r$", size=5.6, ha="right", col=TXT2)
text(bxc, gy0 - 0.10, r"Bessel $\times$ envelope, $n_r=8$", size=5.6)
text(bxc, gy0 - 0.32, r"$Y_l(\theta)$, $l\leq 2$:", size=5.8)
text(bxc, gy0 - 0.50, r"$1,\ \cos\theta,\ \sin\theta,$", size=5.8)
text(bxc, gy0 - 0.67, r"$\cos2\theta,\ \sin2\theta$", size=5.8)

# node embedding (bottom)
ny0, ny1 = BOT + 0.08, 1.59
box(bx0 + 0.07, ny0, bx1 - bx0 - 0.14, ny1 - ny0, fc=SUB_BG, ec="0.6", lw=0.5)
text(bxc, ny1 - 0.12, "Nodes", size=6.4, fontweight="bold")
text(bxc, ny1 - 0.33, r"$[\,\mathrm{onehot}(s_i),\,\tilde c_i,\,\zeta\,]$", size=5.8)
text(bxc, ny1 - 0.50, r"$\downarrow$ linear", size=5.8, col=TXT2)
feature_stack(bxc - 0.30, ny0 + 0.08, 0.30 * 2, 0.26, active=(0,))
text(bxc + 0.36, ny0 + 0.21, r"$h_i^{(0)}$", size=6.3, ha="left")

# irreps legend under (b)
for n, (c, lab) in enumerate([(C_L0, "$l=0$"), (C_L1, "$l=1$"), (C_L2, "$l=2$")]):
    xx = bx0 + 0.04 + n * 0.43
    cv.add_patch(Rectangle((xx, BOT - 0.22), 0.09, 0.09, fc=c, ec="none", zorder=5))
    text(xx + 0.12, BOT - 0.17, lab, size=5.8, ha="left")

arrow((ax1 + 0.01, 2.30), (bx0 + 0.06, 2.30))
arrow((ax1 + 0.01, 1.05), (bx0 + 0.06, 1.05))

# ================================================================ (c) interaction
cx0, cx1 = 3.18, 5.62
cxc = (cx0 + cx1) / 2
label(cx0, "(c)")
title(cxc, r"Interaction layer ($\times 2$)")
# shadow box: second layer
box(cx0 + 0.05, BOT - 0.05, cx1 - cx0, TOP - BOT, fc="#e4e4e4", z=-3)
box(cx0, BOT, cx1 - cx0, TOP - BOT, z=-2)

steps = [
    ("Radial MLP", r"$R_l(r_{ij},\tilde c_i,\tilde c_j)$, 2 layers, SiLU, width 16"),
    ("Message", r"$A_{i,l}=\Sigma_j\, R_l\,[\,Y(\theta_{ij})\otimes W_l h_j\,]_l$"),
    ("Body order 2", r"$B_i=\Sigma_l\, w^{(1)}_l A_{i,l}+\Sigma_l\, w^{(2)}_l (A_i\otimes A_i)_l$"),
    ("Species gain", r"$B_{i,l}\ \rightarrow\ g_{s_i,l}\,B_{i,l}$"),
    ("Residual update", r"$h_i\ \leftarrow\ B_i+W^{\mathrm{res}}_l h_i$,  LayerNorm ($l=0$)"),
]
sx0, sx1 = cx0 + 0.08, cx1 - 0.24
sh, gap = 0.37, 0.115
s_top = TOP - 0.10
ys = []
for n, (head, eq) in enumerate(steps):
    y1 = s_top - n * (sh + gap)
    y0 = y1 - sh
    ys.append((y0, y1))
    box(sx0, y0, sx1 - sx0, sh, fc=SUB_BG, ec="0.6", lw=0.5)
    text(sx0 + 0.07, y1 - 0.10, head, size=6.0, ha="left", fontweight="bold")
    text((sx0 + sx1) / 2, y0 + 0.12, eq, size=5.9)
    if n > 0:
        arrow(((sx0 + sx1) / 2, ys[n - 1][0]), ((sx0 + sx1) / 2, y1), lw=0.7, ms=5)
# inputs into the layer: edges -> radial MLP, nodes -> message
arrow((bx1 + 0.01, (ys[0][0] + ys[0][1]) / 2), (sx0, (ys[0][0] + ys[0][1]) / 2), lw=0.9)
text((bx1 + sx0) / 2, (ys[0][0] + ys[0][1]) / 2 + 0.10, r"$r,\theta$", size=6.0, col=TXT2)
xm = (bx1 + sx0) / 2
yn, ymsg = (ny0 + ny1) / 2, (ys[1][0] + ys[1][1]) / 2
cv.plot([bx1 + 0.01, xm, xm], [yn, yn, ymsg], color="0.3", lw=0.9, zorder=4)
arrow((xm, ymsg), (sx0, ymsg), lw=0.9)
text(xm - 0.04, (yn + ymsg) / 2, "$h_j$", size=6.0, ha="right", col=TXT2)
# loop: output of layer 1 is the input of layer 2
xl = sx1 + 0.09
yr, ym = (ys[-1][0] + ys[-1][1]) / 2, (ys[1][0] + ys[1][1]) / 2
cv.plot([sx1, xl, xl], [yr, yr, ym], color=C_L1, lw=0.7, zorder=4)
arrow((xl, ym), (sx1, ym), lw=0.7, ms=5, col=C_L1)
text(xl + 0.06, (yr + ym) / 2, "to layer 2", size=5.4, col=C_L1, rotation=90)
text(cxc, BOT + 0.04, r"$C=16$ channels, receptive field $2r_c$", size=5.6,
     col=TXT2, va="bottom")

# ================================================================ (d) readout
dx0, dx1 = 5.80, 6.96
dxc = (dx0 + dx1) / 2
label(dx0, "(d)")
title(dxc, "Readout")
box(dx0, BOT, dx1 - dx0, TOP - BOT, z=-2)

ry1 = TOP - 0.10
box(dx0 + 0.07, ry1 - 1.02, dx1 - dx0 - 0.14, 1.02, fc=SUB_BG, ec="0.6", lw=0.5)
text(dxc, ry1 - 0.12, r"$l=1$ features", size=6.0, fontweight="bold")
feature_stack(dxc - 0.30, ry1 - 0.56, 0.60, 0.30, active=(1,))
text(dxc, ry1 - 0.72, r"scalar gate", size=5.8, col=TXT2)
text(dxc, ry1 - 0.89, r"$\mathrm{MLP}(h_i^{l=0})$", size=5.8)

fy1 = ry1 - 1.18
box(dx0 + 0.07, fy1 - 0.44, dx1 - dx0 - 0.14, 0.44, fc=SUB_BG, ec="0.6", lw=0.5)
text(dxc, fy1 - 0.13, "Vector output", size=6.0, fontweight="bold")
text(dxc, fy1 - 0.32, r"$\mathbf{F}_i\in\mathbb{R}^2$", size=6.4)
arrow((dxc, ry1 - 1.02), (dxc, fy1), lw=0.7, ms=5)

my1 = fy1 - 0.60
box(dx0 + 0.07, my1 - 0.66, dx1 - dx0 - 0.14, 0.66, fc=SUB_BG, ec="0.6", lw=0.5)
text(dxc, my1 - 0.13, "Mobility", size=6.0, fontweight="bold")
text(dxc, my1 - 0.33, r"$\dot{\mathbf{x}}_i=\mu_{s_i}(t)\,\mathbf{F}_i$", size=6.2)
text(dxc, my1 - 0.53, r"$\mu_s=(t/100)^{-\bar p_s}$", size=5.8)
arrow((dxc, fy1 - 0.44), (dxc, my1), lw=0.7, ms=5)

arrow((cx1 + 0.06, (ys[-1][0] + ys[-1][1]) / 2), (dx0 + 0.06, ry1 - 0.55), lw=0.9,
      cs="arc3,rad=0.12")

# ================================================================ crop
# No footer: remove the empty strip below the panel boxes.
Y_CUT = BOT - 0.06
cv.set_ylim(Y_CUT, H)
fig.set_size_inches(W, H - Y_CUT)

for ext in ("pdf", "png"):
    out = os.path.join(HERE, f"fig_mace2d_schematic.{ext}")
    fig.savefig(out, dpi=600 if ext == "png" else None)
    print("wrote", out)
distill(os.path.join(HERE, "fig_mace2d_schematic.pdf"))
