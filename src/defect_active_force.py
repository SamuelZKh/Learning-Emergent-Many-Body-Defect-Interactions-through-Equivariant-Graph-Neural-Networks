# =============================================================================
# src/defect_active_force.py
#
# Pipeline stage : 0 Library
# Paper use      : Analytic active force between an aster and a saddle
#                  (helper)
# Imported by    : scripts/active_force_theory_dx01.py,
#                  scripts/analyse_force_note_pinned.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""
defect_active_force.py
======================

Numerical evaluation of the lowest-order active force on topological defects,
Eq. (2.28)/(2.40) of "Concentration Response and Effective Defect Motion in a
Two-Dimensional Polar Active Fluid" (see also claude/aster-saddle-force.tex):

    F_{i,alpha} = zeta * Int d^2r  dp0/dR_{i,alpha} . grad(delta c)

with the quasi-static, linearised concentration

    Laplace kernel   (Eq. 2.32):  D lap(dc)                       = v0 cbar div(p0)
    adv-diff kernel  (optional):  D lap(dc) - v0 p_inf . grad(dc) = v0 cbar div(p0)

Both are solved as dc = -(v0 cbar / D) * (G * S),  S = div(p0),  L G = -delta.

The passive texture is the one-constant multi-defect field
    theta0(r) = sum_i q_i arg(r - R_i) + theta_c,    p0 = P(r) (cos theta0, sin theta0)
with an optional core profile P = prod_i rho_i / sqrt(rho_i^2 + xi^2).

Everything (fields, S, dp0/dR_i) is evaluated analytically on the grid; only the
convolution G * S is done numerically, by zero-padded FFT (Hockney's method), so
there are no periodic images. The force on EACH defect is computed separately;
no symmetry (F1 = -F2) is assumed.

Units: all inputs and outputs are PHYSICAL (lengths in units where dx = 0.1 for the
dx01 run). Force-vs-r tables use TABLE units: 1 table unit = 0.5 physical = 5 dx01
grid points; use table_to_phys() to convert.

Validity of the Laplace kernel (see the note): R << l_c = D/v0 AND R << lambda0bar =
sqrt(K D / (zeta v0 cbar)). The script prints both ratios. The adv-diff kernel removes
the first restriction only approximately (it linearises the drift about the uniform
far field p_inf, which is wrong near the cores), and it is still first order in zeta.

Usage
-----
    python defect_active_force.py                     # aster-saddle sweep, dx01 parameters
    python defect_active_force.py --zeta 0.05 --kernel advdiff --xi 0.16
    python defect_active_force.py --plot total_force_vs_r.png --xi 0.16 --zetas 0.05 0.5 10

or from Python:
    from defect_active_force import Params, Grid, active_forces, aster_saddle
    prm = Params(zeta=0.05)
    grid = Grid(N=1000, dx=0.1)
    defs, thc = aster_saddle(R=1.0, delta=0.0)
    out = active_forces(defs, thc, prm, grid, kernel="laplace")
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from numpy.fft import irfft2, rfft2
from scipy.special import k0e, k1e


# ----------------------------------------------------------------------------
# parameters and grid
# ----------------------------------------------------------------------------
@dataclass
class Params:
    K: float = 2.5        # elastic constant (k1)
    D: float = 2.5        # concentration diffusivity
    v0: float = 1.0       # self-advection speed
    cbar: float = 3.0     # mean concentration
    zeta: float = 10.0    # polarisation-concentration coupling
    xi: float = 0.0       # core radius for P = rho/sqrt(rho^2+xi^2); 0 = point cores

    @property
    def kappa(self):      # zeta v0 cbar / D
        return self.zeta * self.v0 * self.cbar / self.D

    @property
    def l_c(self):        # advection length D / v0
        return self.D / self.v0

    @property
    def lam0(self):       # perturbative screening length sqrt(K / kappa)
        return np.sqrt(self.K / self.kappa)


@dataclass
class Grid:
    N: int = 1000         # cells per side
    dx: float = 0.1       # cell size (physical)
    mask: str = "disk"    # "disk": integrate over |r| < N dx / 2 ; "box": whole square

    def __post_init__(self):
        x = (np.arange(self.N) + 0.5 - self.N / 2) * self.dx      # cell centres
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")
        Lh = self.N * self.dx / 2
        self.W = ((self.X**2 + self.Y**2) < Lh**2).astype(float) if self.mask == "disk" \
            else np.ones_like(self.X)
        # separations on the zero-padded (2N x 2N) grid, wrapped: index k -> k or k-2N
        M = 2 * self.N
        k = np.arange(M)
        k = np.where(k < self.N, k, k - M) * self.dx
        self.KX, self.KY = np.meshgrid(k, k, indexing="ij")
        self._kernels = {}

    # ---- kernels for grad G -------------------------------------------------
    def grad_kernel(self, kind: str, prm: Params, thc: float):
        """FFT of (dG/dx, dG/dy) on the padded grid, times cell area dx^2."""
        key = (kind, round(prm.D / prm.v0, 12), round(thc, 12))
        if key in self._kernels:
            return self._kernels[key]
        KX, KY = self.KX, self.KY
        r2 = KX**2 + KY**2
        r = np.sqrt(r2)
        with np.errstate(divide="ignore", invalid="ignore"):
            if kind == "laplace":
                # G0 = -(1/2pi) ln r   ->  grad G0 = -r_vec / (2 pi r^2)
                gx = np.where(r2 > 0, -KX / (2 * np.pi * r2), 0.0)
                gy = np.where(r2 > 0, -KY / (2 * np.pi * r2), 0.0)
            elif kind == "advdiff":
                # (lap - 2k phat.grad) G = -delta,  k = v0/(2D),  phat = p_inf
                # G = exp(k phat.r) K0(k r) / (2 pi)
                # grad G = exp(k phat.r)/(2pi) [ k phat K0(kr) - k K1(kr) rhat ]
                kk = prm.v0 / (2 * prm.D)
                px, py = np.cos(thc), np.sin(thc)
                z = kk * r
                expo = np.exp(kk * (px * KX + py * KY) - z)       # combined with k0e/k1e scaling
                K0s, K1s = k0e(z), k1e(z)                          # e^z K0(z), e^z K1(z)
                gx = np.where(r2 > 0, expo / (2 * np.pi) * (kk * px * K0s - kk * K1s * KX / r), 0.0)
                gy = np.where(r2 > 0, expo / (2 * np.pi) * (kk * py * K0s - kk * K1s * KY / r), 0.0)
            else:
                raise ValueError("kernel must be 'laplace' or 'advdiff'")
        out = (rfft2(gx * self.dx**2), rfft2(gy * self.dx**2))
        self._kernels[key] = out
        return out

    def convolve(self, Fk, S):
        M = 2 * self.N
        P = np.zeros((M, M))
        P[: self.N, : self.N] = S
        return irfft2(rfft2(P) * Fk, s=(M, M))[: self.N, : self.N]


# ----------------------------------------------------------------------------
# texture and its derivatives (analytic)
# ----------------------------------------------------------------------------
def texture(defects, thc, prm: Params, grid: Grid):
    """
    defects: list of (x, y, q).  Returns dict with
      n      = (cos th0, sin th0), e = (-sin th0, cos th0), P = core profile
      S      = div(P n)
      dp[i]  = (d(Pn)/dX_i, d(Pn)/dY_i), each a pair of (x, y) component arrays
    Per defect j:  A_j = P_j grad(phi_j) = zhat x rho / (rho sqrt(rho^2+xi^2))
                   B_j = P_j grad(ln P_j) = rho xi^2 / (rho (rho^2+xi^2)^{3/2})
    (both finite at the core when xi > 0; for xi = 0, A_j = zhat x rho / rho^2, B_j = 0).
    """
    X, Y = grid.X, grid.Y
    xi2 = prm.xi**2
    th = np.full_like(X, thc)
    A, B, Pj = [], [], []
    for (x0, y0, q) in defects:
        dx_, dy_ = X - x0, Y - y0
        rho2 = dx_**2 + dy_**2
        rho = np.sqrt(rho2)
        th += q * np.arctan2(dy_, dx_)
        with np.errstate(divide="ignore", invalid="ignore"):
            if xi2 > 0:
                s = np.sqrt(rho2 + xi2)
                A.append((np.where(rho > 0, -dy_ / (rho * s), 0.0), np.where(rho > 0, dx_ / (rho * s), 0.0)))
                c = np.where(rho > 0, xi2 / (rho * s**3), 0.0)
                B.append((c * dx_, c * dy_))
                Pj.append(rho / s)
            else:
                A.append((np.where(rho2 > 0, -dy_ / rho2, 0.0), np.where(rho2 > 0, dx_ / rho2, 0.0)))
                B.append((np.zeros_like(X), np.zeros_like(X)))
                Pj.append(np.ones_like(X))
    nx, ny = np.cos(th), np.sin(th)
    ex, ey = -ny, nx
    m = len(defects)
    Pothers = []
    for j in range(m):
        po = np.ones_like(X)
        for k in range(m):
            if k != j:
                po = po * Pj[k]
        Pothers.append(po)
    P = Pothers[0] * Pj[0] if m else np.ones_like(X)

    # S = div(P n) = sum_j Pothers_j [ q_j A_j . e + B_j . n ]
    S = np.zeros_like(X)
    for j, (_, _, q) in enumerate(defects):
        S += Pothers[j] * (q * (A[j][0] * ex + A[j][1] * ey) + (B[j][0] * nx + B[j][1] * ny))

    # d(P n)/dR_i,alpha = -Pothers_i [ B_i,alpha n + q_i A_i,alpha e ]
    dp = []
    for i, (_, _, q) in enumerate(defects):
        comp = []
        for a in range(2):
            fac_n = -Pothers[i] * B[i][a]
            fac_e = -Pothers[i] * q * A[i][a]
            comp.append((fac_n * nx + fac_e * ex, fac_n * ny + fac_e * ey))
        dp.append(comp)
    return dict(n=(nx, ny), e=(ex, ey), P=P, S=S, dp=dp)


# ----------------------------------------------------------------------------
# forces
# ----------------------------------------------------------------------------
def active_forces(defects, thc, prm: Params, grid: Grid, kernel: str = "laplace"):
    """
    Returns dict:
      F      : (m, 2) active force on each defect, physical units
      F_kappa: (m, 2) the same divided by kappa (depends only on geometry, D/v0 for advdiff)
      F_pass : (m, 2) passive Coulomb force 2 pi K q_i sum_j q_j (R_i-R_j)/|R_i-R_j|^2
      net_splay_over_pi : int S d^2r / pi (dipole pair: -> -R cos delta)
    """
    tex = texture(defects, thc, prm, grid)
    W = grid.W
    S = tex["S"] * W
    GXk, GYk = grid.grad_kernel(kernel, prm, thc)
    ux, uy = grid.convolve(GXk, S), grid.convolve(GYk, S)       # grad u,  u = G * S
    # grad(dc) = -(v0 cbar / D) grad u   ->   F = zeta int dp . grad dc = -kappa int dp . grad u
    area = grid.dx**2
    Fk = np.zeros((len(defects), 2))
    for i in range(len(defects)):
        for a in range(2):
            dpx, dpy = tex["dp"][i][a]
            Fk[i, a] = -np.sum(W * (dpx * ux + dpy * uy)) * area
    Fp = np.zeros_like(Fk)
    for i, (xi_, yi, qi) in enumerate(defects):
        for j, (xj, yj, qj) in enumerate(defects):
            if i != j:
                d = np.array([xi_ - xj, yi - yj])
                Fp[i] += 2 * np.pi * prm.K * qi * qj * d / (d @ d)
    return dict(F=prm.kappa * Fk, F_kappa=Fk, F_pass=Fp,
                net_splay_over_pi=S.sum() * area / np.pi)


def aster_saddle(R: float, delta: float = 0.0, chi: float = 0.0):
    """+1 aster at -R/2, -1 saddle at +R/2 along direction chi; theta_c = chi + delta.
    delta = 0 inward aster, pi outward aster, pi/2 spiral."""
    ex, ey = np.cos(chi), np.sin(chi)
    defs = [(-R / 2 * ex, -R / 2 * ey, +1), (R / 2 * ex, R / 2 * ey, -1)]
    return defs, chi + delta


def table_to_phys(r_table):
    """force-vs-r tables: 1 table unit = 0.5 physical = 5 dx01 grid points."""
    return 0.5 * np.asarray(r_table, dtype=float)


# ----------------------------------------------------------------------------
# total force vs r (passive + active) for the aster-saddle pair
# ----------------------------------------------------------------------------
def force_curve(rtable, prm: Params, grid: Grid, kernel="laplace", delta=0.0):
    """
    Axial forces for the aster-saddle pair at table separations rtable.
    Returns dict of arrays (physical units, >0 = repulsive, i.e. pushing the pair apart):
      R        : physical separation
      act_ast  : active force on the aster  per kappa (depends on geometry, D/v0, xi only)
      act_sad  : active force on the saddle per kappa (equals act_ast only if reciprocal)
      pas      : passive force (same on both), = -2 pi K / R
    The active force is linear in kappa = zeta v0 cbar / D, so one sweep serves every zeta.
    """
    R = table_to_phys(rtable)
    act_ast, act_sad, pas = [], [], []
    for Ri in R:
        defs, thc = aster_saddle(float(Ri), delta)
        out = active_forces(defs, thc, prm, grid, kernel)
        e21 = np.array([-1.0, 0.0])                       # saddle -> aster (chi = 0)
        act_ast.append(out["F_kappa"][0] @ e21)
        act_sad.append(out["F_kappa"][1] @ (-e21))
        pas.append(out["F_pass"][0] @ e21)
    return dict(R=R, act_ast=np.array(act_ast), act_sad=np.array(act_sad), pas=np.array(pas))


def plot_total_force(rtable, zetas, prm: Params, grid: Grid, fname="total_force_vs_r.png",
                     delta=0.0, force_unit="phys"):
    """
    Total force F = F_pass + kappa(zeta) * F_act/kappa along the pair axis, vs table r,
    for each zeta, with the Laplace kernel (Eq. 2.40, left) and the adv-diff kernel (right).
    Solid: force on the aster; dashed: force on the saddle (differs only if non-reciprocal).
    Open markers: R > lambda0bar (first order in zeta not valid). Shaded: R > l_c
    (Laplace kernel not valid). force_unit="table" multiplies forces by 0.5
    (force per table unit of length, if the simulation tables are defined that way).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fu = 0.5 if force_unit == "table" else 1.0
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]           # fixed categorical order
    ink, ink2 = "#0b0b0b", "#52514e"
    curves = {k: force_curve(rtable, prm, grid, k, delta) for k in ("laplace", "advdiff")}
    rt = np.asarray(rtable, float)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, constrained_layout=True)
    for ax, (kern, c) in zip(axs, curves.items()):
        ax.axvspan(prm.l_c / 0.5, rt.max() + 1, color="#e4e3df", alpha=0.6, lw=0)
        ax.plot(rt, fu * c["pas"], color=ink2, lw=1.6, label="passive only, $-2\\pi K/R$")
        for z, col in zip(zetas, cols):
            p = Params(K=prm.K, D=prm.D, v0=prm.v0, cbar=prm.cbar, zeta=z, xi=prm.xi)
            Fa = fu * (c["pas"] + p.kappa * c["act_ast"])
            Fs = fu * (c["pas"] + p.kappa * c["act_sad"])
            ok = c["R"] <= p.lam0
            ax.plot(rt, Fa, color=col, lw=2, label=f"$\\zeta={z:g}$ (aster)")
            if kern == "advdiff":
                ax.plot(rt, Fs, color=col, lw=1.6, ls=(0, (4, 3)), label=f"$\\zeta={z:g}$ (saddle)")
            ax.plot(rt[ok], Fa[ok], "o", ms=5, mfc=col, mec="white", mew=1.1)
            ax.plot(rt[~ok], Fa[~ok], "o", ms=5, mfc="white", mec=col, mew=1.3)
        ax.axhline(0, color=ink2, lw=0.6)
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_xlabel("table $r$  (1 unit = 0.5 physical = 5 dx01 grid points)")
        ax.set_title({"laplace": "Laplace kernel, Eq. (2.40)  (aster = saddle)",
                      "advdiff": "advection-diffusion kernel (uniform drift)"}[kern],
                     fontsize=10, loc="left", color=ink)
        ax.text(prm.l_c / 0.5 + 0.2, 0.03, "$R>\\ell_c$", transform=ax.get_xaxis_transform(),
                fontsize=8, color=ink2)
        ax.grid(color="#e4e3df", lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    axs[0].set_ylabel("total axial force (>0 repulsive)" + ("  [per table unit]" if fu != 1 else ""))
    fig.suptitle(f"aster-saddle, $\\delta$={np.rad2deg(delta):g}$^\\circ$, $\\bar c$={prm.cbar:g}, "
                 f"D=K={prm.D:g}/{prm.K:g}, $v_0$={prm.v0:g}, $\\xi$={prm.xi:g}, "
                 f"dx={grid.dx:g}, N={grid.N}.  Open markers: $R>\\bar\\lambda_0$",
                 fontsize=9, color=ink2)
    fig.savefig(fname, dpi=160)
    plt.close(fig)
    # also print the numbers
    print(f"# saved {fname}")
    print("# r_tab  R  F_pass | per zeta: F_tot(aster, laplace)  F_tot(aster, advdiff)  F_tot(saddle, advdiff)")
    for i, r in enumerate(rt):
        row = [r, curves["laplace"]["R"][i], fu * curves["laplace"]["pas"][i]]
        for z in zetas:
            kap = z * prm.v0 * prm.cbar / prm.D
            row += [fu * (curves[k]["pas"][i] + kap * curves[k][a][i])
                    for k, a in (("laplace", "act_ast"), ("advdiff", "act_ast"), ("advdiff", "act_sad"))]
        print(" ".join(f"{v:10.4g}" for v in row))
    return curves


# ----------------------------------------------------------------------------
# command line: aster-saddle sweep over the table window
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zeta", type=float, default=10.0)
    ap.add_argument("--cbar", type=float, default=3.0)
    ap.add_argument("--K", type=float, default=2.5)
    ap.add_argument("--D", type=float, default=2.5)
    ap.add_argument("--v0", type=float, default=1.0)
    ap.add_argument("--xi", type=float, default=0.0, help="core radius (physical); dx01 run: 0.16")
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--dx", type=float, default=0.1)
    ap.add_argument("--kernel", choices=["laplace", "advdiff"], default="laplace")
    ap.add_argument("--delta", type=float, default=0.0, help="relative phase in degrees")
    ap.add_argument("--rtable", type=float, nargs="+", default=[2, 4, 6, 8, 10, 12, 14, 16])
    ap.add_argument("--plot", metavar="FILE", help="plot total force vs r (both kernels) to FILE and exit")
    ap.add_argument("--zetas", type=float, nargs="+", default=[0.05, 0.5, 10], help="zeta values for --plot")
    ap.add_argument("--force-unit", choices=["phys", "table"], default="phys",
                    help="'table' multiplies forces by 0.5 (force per table unit of length)")
    a = ap.parse_args()

    prm = Params(K=a.K, D=a.D, v0=a.v0, cbar=a.cbar, zeta=a.zeta, xi=a.xi)
    grid = Grid(N=a.N, dx=a.dx)
    d = np.deg2rad(a.delta)
    if a.plot:
        plot_total_force(a.rtable, a.zetas, prm, grid, a.plot, d, a.force_unit)
        return
    print(f"# kernel={a.kernel}  zeta={prm.zeta}  kappa={prm.kappa:.4g}  l_c={prm.l_c:.4g}  "
          f"lambda0bar={prm.lam0:.4g}  xi={prm.xi}  N={grid.N}  dx={grid.dx}  delta={a.delta} deg")
    print("# F_par, F_perp: force on the aster along e21 (saddle->aster, >0 repulsive) and zhat x e_chi;")
    print("# Fsad: force on the saddle along -e21 (>0 repulsive). Fsad = F_par only if the force is reciprocal.")
    hdr = ("r_tab", "R_phys", "R/l_c", "R/lam0", "F_par/kap", "F_perp/kap", "Fsad/kap", "F_par", "|F_pass|",
           "ratio", "recip%", "Q/(piR)")
    print(("{:>11}" * len(hdr)).format(*hdr))
    for rt in a.rtable:
        R = float(table_to_phys(rt))
        defs, thc = aster_saddle(R, d)
        out = active_forces(defs, thc, prm, grid, a.kernel)
        e21 = np.array([-1.0, 0.0])                     # chi = 0: saddle -> aster is -x
        eperp = np.array([0.0, 1.0])
        Fpar_k = out["F_kappa"][0] @ e21
        Fperp_k = out["F_kappa"][0] @ eperp
        Fsad_k = out["F_kappa"][1] @ (-e21)             # saddle, along saddle-away-from-aster (>0 repulsive)
        Fpar = prm.kappa * Fpar_k
        Fpass = np.linalg.norm(out["F_pass"][0])
        recip = 100 * np.linalg.norm(out["F_kappa"][0] + out["F_kappa"][1]) / np.linalg.norm(out["F_kappa"][0])
        print(("{:11.4g}" * len(hdr)).format(rt, R, R / prm.l_c, R / prm.lam0, Fpar_k, Fperp_k, Fsad_k, Fpar,
                                              Fpass, Fpar / Fpass, recip, out["net_splay_over_pi"] / R))


if __name__ == "__main__":
    main()
