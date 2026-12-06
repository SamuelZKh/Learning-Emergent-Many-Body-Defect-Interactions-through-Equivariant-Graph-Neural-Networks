# =============================================================================
# paper/pairwise_figures/fig_fonts.py
#
# Pipeline stage : 6 Figures
# Paper use      : Font sizes of all paper figures
# Imported by    : paper/pairwise_figures/fig1_pipeline.py,
#                  paper/pairwise_figures/fig_mace2d_schematic.py,
#                  paper/pairwise_figures/make_active_long_nt_figure.py,
#                  paper/pairwise_figures/make_active_pairwise_cd_t2000.py,
#                  paper/pairwise_figures/make_active_pairwise_extrap_t10000.py,
#                  paper/pairwise_figures/make_active_pairwise_figure.py,
#                  paper/pairwise_figures/make_active_pairwise_long_ab.py,
#                  paper/pairwise_figures/make_active_pairwise_retrain.py,
#                  paper/pairwise_figures/make_coarsening_figure.py,
#                  paper/pairwise_figures/make_contractility_figures.py,
#                  paper/pairwise_figures/make_yurke_pair_laws_figure.py,
#                  paper/pairwise_figures/make_yurke_pairwise_figure.py,
#                  paper/summary_figures/make_summary_figures.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Font sizes for the figures in paper/pairwise_figures.

The sizes are larger than the sizes in scripts/pre_style.py. Call apply()
after pre_style.apply(). This module changes only the figures of this folder.
All sizes are in points.
"""
import matplotlib.pyplot as plt

LABEL = 14          # axis labels
TICK = 12           # tick labels
LEGEND = 12         # figure legends
PANEL = 14          # panel labels (a), (b), ...
TITLE = 12          # panel titles
INSET_TICK = 10     # tick labels of insets
INSET_LABEL = 11.5  # axis labels of insets

# fig1_pipeline.py draws its text with fixed sizes in a fixed canvas. It
# multiplies each of those sizes by this factor.
SCHEMATIC_SCALE = 1.25


def apply():
    plt.rcParams.update({
        "font.size": TICK, "axes.labelsize": LABEL, "axes.titlesize": TITLE,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "legend.fontsize": LEGEND,
    })


def panel_label(ax, s, x=0.0, y=1.025):
    """Bold (a), (b) label above the top-left corner of the frame."""
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=PANEL, fontweight="bold")
