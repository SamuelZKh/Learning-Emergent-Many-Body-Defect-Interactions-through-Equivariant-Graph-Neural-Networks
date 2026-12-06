# =============================================================================
# src/mace2d.py
#
# Pipeline stage : 0 Library
# Paper use      : MACE-2D network: O(2)-equivariant many-body and two-body
#                  GNN, charge-sign law (Sec. Methods, App. Network)
# Run by         : slurm/submit_tb_sign_train.slurm
# Imported by    : scripts/compare_v19_sign_tables.py,
#                  scripts/pairwise_test/common.py,
#                  scripts/train_GNN2_conc.py, src/model_io.py,
#                  xy_test/train_xy_gnn.py,
#                  xy_test/yurke/simulate_yurke_particles.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""MACE-2D: Equivariant many-body GNN for 2D particle interactions.

Adapts MACE (Batatia et al., arXiv:2206.07697) for 2D using O(2)
equivariance with circular harmonics instead of spherical harmonics.

In 2D the CG coupling simplifies to trig product-to-sum identities:
  cos(l1*t)*cos(l2*t) = 0.5*[cos((l1-l2)*t) + cos((l1+l2)*t)]
  sin(l1*t)*sin(l2*t) = 0.5*[cos((l1-l2)*t) - cos((l1+l2)*t)]
  cos(l1*t)*sin(l2*t) = 0.5*[sin((l1+l2)*t) - sin((l1-l2)*t)]
  sin(l1*t)*cos(l2*t) = 0.5*[sin((l1+l2)*t) + sin((l1-l2)*t)]
"""

import math

import jax
import jax.numpy as jnp
import haiku as hk
from typing import Optional, NamedTuple


# ── Graph ────────────────────────────────────────────────────────────────────

class Graph2D(NamedTuple):
    """Directed edge list of one frame: edge e goes from senders[e] to receivers[e].

    rel_pos = r_receiver - r_sender (minimum image). edge_mask holds the edge weights.
    """
    senders: jnp.ndarray
    receivers: jnp.ndarray
    rel_pos: jnp.ndarray
    distances: jnp.ndarray
    edge_mask: jnp.ndarray
    # (N,) distance from each receiver to its k-th nearest live sender (k-NN
    # path only; inf when fewer than k live senders exist). None on the full
    # O(N^2) path. Read only by MACE2D(knn_soft_start=...).
    kth_dist: Optional[jnp.ndarray] = None


def build_graph_2d(positions, num_nodes, cutoff, box_size=None, max_neighbors=None,
                   node_mask=None):
    """Build the interaction graph.

    By default this is the full O(N^2) directed graph (every ordered pair,
    no self-loops).  When ``max_neighbors`` (k) is given and smaller than
    N-1, each receiver instead connects only to its k nearest senders, giving
    an O(N*k) edge set — a large speed/memory win for big N.  Shapes stay
    static (compatible with jax.jit / jax.vmap) either way.

    ``node_mask`` (v15/dx01, 2026-09-28) only affects the k-NN path: invalid
    senders are excluded from the k-nearest selection. Without it, padded and
    never-alive slots (all forward-filled to (0, 0)) and dead defects at stale
    positions compete for the k slots and push real neighbours out of the
    graph. The caller still applies the mask to edge_mask afterwards.
    """
    idx = jnp.arange(num_nodes)
    kth_dist = None
    if max_neighbors is None or max_neighbors >= num_nodes - 1:
        senders = jnp.repeat(idx, num_nodes - 1)
        offsets = jnp.arange(1, num_nodes)
        receivers = jnp.ravel((idx[:, None] + offsets[None, :]) % num_nodes)
    else:
        k = int(max_neighbors)
        # Full pairwise (minimum-image) distances to pick k nearest per node.
        rel_all = positions[None, :, :] - positions[:, None, :]  # (N, N, 2): sender j for receiver i
        if box_size is not None:
            rel_all = rel_all - jnp.round(rel_all / box_size) * box_size
        d_all = jnp.sqrt(jnp.sum(rel_all ** 2, axis=-1) + 1e-10)  # (N, N)
        d_all = d_all.at[idx, idx].set(jnp.inf)  # exclude self
        if node_mask is not None:
            live = jnp.asarray(node_mask) > 0
            d_all = jnp.where(live[None, :], d_all, jnp.inf)  # dead senders last
        neg_d, nbr = jax.lax.top_k(-d_all, k)    # (N, k) indices of nearest senders
        kth_dist = -neg_d[:, -1]                 # sorted, so column k-1 is the k-th
        receivers = jnp.repeat(idx, k)
        senders = jnp.ravel(nbr)
    rel_pos = positions[receivers] - positions[senders]
    if box_size is not None:
        rel_pos = rel_pos - jnp.round(rel_pos / box_size) * box_size
    distances = jnp.sqrt(jnp.sum(rel_pos**2, axis=-1) + 1e-10)  # safe norm for autograd
    edge_mask = (distances < cutoff).astype(jnp.float32)
    return Graph2D(senders=senders, receivers=receivers,
                   rel_pos=rel_pos, distances=distances, edge_mask=edge_mask,
                   kth_dist=kth_dist)


# ── Circular harmonics ──────────────────────────────────────────────────────

def circular_harmonics(rel_pos, l_max):
    """[1, cos θ, sin θ, cos 2θ, sin 2θ, ...] shape (E, 1+2*l_max)."""
    r = jnp.sqrt(jnp.sum(rel_pos**2, axis=-1, keepdims=True) + 1e-10)
    u = rel_pos / r
    ct, st = u[:, 0:1], u[:, 1:2]
    Y = [jnp.ones((rel_pos.shape[0], 1))]
    if l_max >= 1:
        Y.extend([ct, st])
    cp, sp = ct, st
    cpp, spp = jnp.ones_like(ct), jnp.zeros_like(st)
    for _ in range(2, l_max + 1):
        cn = 2 * ct * cp - cpp
        sn = 2 * ct * sp - spp
        Y.extend([cn, sn])
        cpp, spp = cp, sp
        cp, sp = cn, sn
    return jnp.concatenate(Y, axis=-1)


# ── Radial basis ────────────────────────────────────────────────────────────

def bessel_k1(x):
    """Modified Bessel function of the second kind, order 1.

    Abramowitz & Stegun 9.8.7 (0 < x <= 2) and 9.8.8 (x >= 2); max relative
    error 1.7e-7 over x in [1e-4, 60], verified against scipy.special.k1.
    jax.scipy.special has no K_nu, and K1 is what the 2D screened-Coulomb
    force law needs: K1(x) -> 1/x as x -> 0 (2D Coulomb) and
    -> sqrt(pi/2x) e^-x at large x (Yukawa tail).

    x is clamped away from 0 so the x*log(x) term stays differentiable.
    """
    x = jnp.maximum(x, 1e-12)
    # Small branch: x <= 2.
    t2 = (x / 3.75) ** 2
    i1 = x * (0.5 + t2 * (0.87890594 + t2 * (0.51498869 + t2 * (0.15084934
              + t2 * (0.02658733 + t2 * (0.00301532 + t2 * 0.00032411))))))
    h2 = (x / 2.0) ** 2
    xk1 = (x * jnp.log(x / 2.0) * i1 + 1.0
           + h2 * (0.15443144 + h2 * (-0.67278579 + h2 * (-0.18156897
             + h2 * (-0.01919402 + h2 * (-0.00110404 + h2 * (-0.00004686)))))))
    k1_small = xk1 / x
    # Large branch: x >= 2.
    u = 2.0 / x
    poly = (1.25331414 + u * (0.23498619 + u * (-0.03655620 + u * (0.01504268
            + u * (-0.00780353 + u * (0.00325614 + u * (-0.00068245)))))))
    k1_large = poly * jnp.exp(-x) / jnp.sqrt(x)
    return jnp.where(x <= 2.0, k1_small, k1_large)


def quintic_envelope(r, cutoff, start=None):
    """1 - 6u^5 + 15u^4 - 10u^3, exactly 0 at and beyond the cutoff.

    start=None: u = r / cutoff over the whole range [0, cutoff] (legacy).
    start=r_e:  u = (r - r_e) / (cutoff - r_e) clipped to [0, 1], so the
                envelope is exactly 1 below r_e and only acts on [r_e, cutoff].
    """
    if start is None:
        u = r / cutoff
    else:
        u = jnp.clip((r - start) / (cutoff - start), 0.0, 1.0)
    return jnp.where(r < cutoff, 1.0 - 6 * u**5 + 15 * u**4 - 10 * u**3, 0.0)


def bessel_basis(r, n_basis, cutoff, softening=0.01):
    """Bessel radial basis functions with a polynomial envelope.
    Added 'softening' to smooth out short-range oscillations.
    """
    n = jnp.arange(1, n_basis + 1, dtype=jnp.float32)
    # Apply softening to r to avoid sharp spikes at r -> 0
    r_soft = jnp.sqrt(r**2 + softening**2)
    r_safe = r_soft[:, None]
    
    basis = jnp.sqrt(2.0 / cutoff) * jnp.sin(n * jnp.pi * r_safe / cutoff) / r_safe
    u = r[:, None] / cutoff
    env = 1.0 - 6 * u**5 + 15 * u**4 - 10 * u**3
    env = jnp.where(r[:, None] < cutoff, env, 0.0)
    return basis * env


def log_rbf_basis(log_s, n_basis, lo, hi):
    """Gaussians uniform in ln s on [lo, hi], width = their spacing (v20).

    No envelope of its own: with s = r / ell a rescaling of ell is a pure
    shift in ln r, and the cutoff stays in physical r (gnn_env_start on the
    radial weights, the graph cutoff, the edge_lowr floor), so ell cannot act
    as a per-zeta cutoff.
    """
    c = jnp.linspace(lo, hi, n_basis)
    w = (hi - lo) / max(n_basis - 1, 1)
    return jnp.exp(-0.5 * jnp.square((log_s[:, None] - c[None, :]) / w))


# ── 2D Tensor Product (all CG couplings for l_max) ─────────────────────────

def _get_lm(f, l):
    """Extract (cos, sin) pair for angular order l from flat layout."""
    if l == 0:
        return f[..., 0:1], jnp.zeros_like(f[..., 0:1])
    i = 1 + 2 * (l - 1)
    return f[..., i:i+1], f[..., i+1:i+2]


def tensor_product_2d(f1, f2, l_max):
    """CG tensor product of two equivariant 2D features.

    f1, f2: (..., C, 1+2*l_max)
    Returns: (..., C, 1+2*l_max)
    """
    n_irreps = 1 + 2 * l_max
    out = jnp.zeros(f1.shape[:-1] + (n_irreps,))

    for l1 in range(l_max + 1):
        c1, s1 = _get_lm(f1, l1)
        for l2 in range(l_max + 1):
            c2, s2 = _get_lm(f2, l2)

            # path → l1 + l2
            ls = l1 + l2
            if ls <= l_max:
                if l1 == 0:
                    cc, ss = c1 * c2, c1 * s2
                elif l2 == 0:
                    cc, ss = c1 * c2, s1 * c2
                else:
                    cc = 0.5 * (c1 * c2 - s1 * s2)
                    ss = 0.5 * (c1 * s2 + s1 * c2)
                if ls == 0:
                    out = out.at[..., 0:1].add(cc)
                else:
                    i = 1 + 2 * (ls - 1)
                    out = out.at[..., i:i+1].add(cc)
                    out = out.at[..., i+1:i+2].add(ss)

            # path → |l1 - l2|
            ld = abs(l1 - l2)
            if ld != ls and l1 > 0 and l2 > 0 and ld <= l_max:
                cc = 0.5 * (c1 * c2 + s1 * s2)
                if l1 >= l2:
                    ss = 0.5 * (s1 * c2 - c1 * s2)
                else:
                    ss = 0.5 * (c1 * s2 - s1 * c2)
                if ld == 0:
                    out = out.at[..., 0:1].add(cc)
                else:
                    i = 1 + 2 * (ld - 1)
                    out = out.at[..., i:i+1].add(cc)
                    out = out.at[..., i+1:i+2].add(ss)

    return out


# ── Interaction Block ───────────────────────────────────────────────────────

class MACEInteraction(hk.Module):
    """One MACE interaction layer: A-features → B-features → message → update."""

    def __init__(self, hidden_c, l_max, n_radial, n_species, correlation,
                 cutoff=None, env_start=None, radial_hidden=None, name=None):
        super().__init__(name=name)
        self.C = hidden_c
        # Hidden width of the radial MLP (results/capacity_test); None = C,
        # the original architecture, bit-identical.
        self.H = hidden_c if radial_hidden is None else int(radial_hidden)
        self.l_max = l_max
        self.n_radial = n_radial
        self.n_species = n_species
        self.correlation = correlation
        self.n_irreps = 1 + 2 * l_max
        # v18: multiply the learned radial weights by the quintic envelope on
        # [env_start, cutoff]. None = legacy (no envelope on R_w).
        self.cutoff = cutoff
        self.env_start = env_start

    def __call__(self, h, R_basis, Y, graph, types, edge_scalars=None, return_edge_l1=False):
        """
        return_edge_l1 (2026-11-17, charge sign law): also return the per-edge l=1 message
            m_ij = gain_l1(type_i) * (w_nu1_l1 . edge_l1_ij), shape (E, C, 2). With
            correlation 1 and l=1 node features that are zero on input (the two-body
            model), segment_sum_j m_ij is exactly the l=1 part of the returned features.
        h: (N, C, n_irreps) node features
        R_basis: (E, n_radial) radial basis
        Y: (E, n_irreps) circular harmonics
        graph: Graph2D
        types: (N,) species labels
        edge_scalars: (E, k) optional per-edge scalar conditioning features
            (e.g. sender/receiver concentration). Concatenated to the radial
            basis so the learned radial profile can change *shape* with them
            (FiLM-style modulation of the per-channel radial weights).
        """
        N = h.shape[0]
        C = self.C
        n_edges = graph.senders.shape[0]
        mask = graph.edge_mask  # (n_edges,)

        # ── Step 1: A-features (2-body equivariant) ──────────────────────
        # Radial MLP: (E, n_radial [+ k]) → (E, C)
        R_in = R_basis
        if edge_scalars is not None:
            R_in = jnp.concatenate([R_basis, edge_scalars], axis=-1)
        R_w = hk.Linear(self.H, name="radial_mlp1")(R_in)
        R_w = jax.nn.silu(R_w)
        R_w = hk.Linear(C, name="radial_mlp2")(R_w)
        if self.env_start is not None:
            # v18 (2026-10-09): the radial MLP has biases and takes the edge
            # concentrations as extra inputs, so R_w does NOT vanish at the
            # cutoff even though the Bessel basis does; with the hard edge
            # mask every neighbour crossing r = cutoff kicked the receiver
            # (joint_v17: 7-13x a same-size move at r 12-18). The envelope
            # makes every message, hence every 1- and 2-hop path, C^2 at r=cutoff.
            R_w = R_w * quintic_envelope(graph.distances, self.cutoff,
                                         self.env_start)[:, None]
        R_w = R_w * mask[:, None]  # (E, C)

        # Linear mix of neighbor features per angular order
        h_j = h[graph.senders]  # (E, C, n_irreps)
        mixed = jnp.zeros_like(h_j)
        for l in range(self.l_max + 1):
            if l == 0:
                sl = slice(0, 1)
            else:
                sl = slice(1 + 2*(l-1), 1 + 2*l)
            # Equivariant linear: mix channels, keep m-components
            w = hk.get_parameter(f"W_l{l}", [C, C],
                                 init=hk.initializers.VarianceScaling(1.0))
            mixed = mixed.at[:, :, sl].set(jnp.einsum("ij,ejd->eid", w, h_j[:, :, sl]))

        # A_i = Σ_j R(r_ij) * (Y(θ_ij) ⊗ W·h_j)
        Y_C = jnp.repeat(Y[:, None, :], C, axis=1) # (E, C, n_irreps)
        edge_feat_tp = tensor_product_2d(Y_C, mixed, self.l_max)
        edge_feat = R_w[:, :, None] * edge_feat_tp
        edge_feat = edge_feat * mask[:, None, None]
        A = jax.ops.segment_sum(edge_feat, graph.receivers, num_segments=N)

        # ── Step 2: B-features (many-body via symmetric contraction) ─────
        B_total = jnp.zeros((N, C, self.n_irreps))

        # ν=1 contribution (2-body): linear mix of A
        for l in range(self.l_max + 1):
            sl = slice(0, 1) if l == 0 else slice(1 + 2*(l-1), 1 + 2*l)
            w = hk.get_parameter(f"w_nu1_l{l}", [C, C],
                                 init=hk.initializers.VarianceScaling(0.5))
            B_total = B_total.at[:, :, sl].add(
                jnp.einsum("ij,njd->nid", w, A[:, :, sl]))

        # ν=2 contribution (3-body): tensor product A⊗A
        if self.correlation >= 2:
            AA = tensor_product_2d(A, A, self.l_max)
            for l in range(self.l_max + 1):
                sl = slice(0, 1) if l == 0 else slice(1 + 2*(l-1), 1 + 2*l)
                w = hk.get_parameter(f"w_nu2_l{l}", [C, C],
                                     init=hk.initializers.VarianceScaling(0.25))
                B_total = B_total.at[:, :, sl].add(
                    jnp.einsum("ij,njd->nid", w, AA[:, :, sl]))

        # ν=3 contribution (4-body): A⊗A⊗A
        if self.correlation >= 3:
            AAA = tensor_product_2d(AA, A, self.l_max)
            for l in range(self.l_max + 1):
                sl = slice(0, 1) if l == 0 else slice(1 + 2*(l-1), 1 + 2*l)
                w = hk.get_parameter(f"w_nu3_l{l}", [C, C],
                                     init=hk.initializers.VarianceScaling(0.1))
                B_total = B_total.at[:, :, sl].add(
                    jnp.einsum("ij,njd->nid", w, AAA[:, :, sl]))

        # ── Step 3: Message — species-dependent linear ───────────────────
        # One gain per (channel, l), shared across the two m-components of
        # each l. A per-component gain (the previous C * n_irreps layout)
        # scales cos(lθ) and sin(lθ) coefficients differently and thereby
        # breaks O(2) equivariance.
        type_oh = jax.nn.one_hot(types, self.n_species)  # (N, S)
        n_l = self.l_max + 1
        gains = hk.Linear(C * n_l, with_bias=False, name="msg_linear")(type_oh)
        gains = gains.reshape(N, C, n_l)
        # Expand to the irrep layout [l0, l1c, l1s, l2c, l2s, ...]
        irrep_l = jnp.array([0] + [l for l in range(1, n_l) for _ in (0, 1)])
        msg = B_total * gains[:, :, irrep_l]

        # ── Step 4: Update with residual ─────────────────────────────────
        h_res = jnp.zeros_like(h)
        for l in range(self.l_max + 1):
            sl = slice(0, 1) if l == 0 else slice(1 + 2*(l-1), 1 + 2*l)
            w_res = hk.get_parameter(f"w_res_l{l}", [C, C],
                                     init=hk.initializers.VarianceScaling(0.5))
            h_res = h_res.at[:, :, sl].set(
                jnp.einsum("ij,njd->nid", w_res, h[:, :, sl]))

        if return_edge_l1:
            # same parameters as above (haiku returns the existing w_nu1_l1)
            w1 = hk.get_parameter("w_nu1_l1", [C, C], init=hk.initializers.VarianceScaling(0.5))
            m_edge = jnp.einsum("ij,ejd->eid", w1, edge_feat[:, :, 1:3])
            m_edge = m_edge * gains[graph.receivers][:, :, 1][:, :, None]
            return msg + h_res, m_edge
        return msg + h_res


# ── Full MACE-2D Model ─────────────────────────────────────────────────────

class MACE2D(hk.Module):
    """MACE-2D: equivariant many-body GNN for 2D defect interactions.

    Directly regresses per-node force vectors from the l=1 (vector) irreps
    (NOT an energy gradient — forces are non-conservative by construction,
    which is intentional for non-reciprocal active-matter interactions).

    Per-node ``density`` (local concentration) conditions the model in two
    places: as a scalar input to the node embedding, and — per edge — as
    (c_sender, c_receiver) appended to the radial-MLP input of every
    interaction layer, so F(r | c_i, c_j) can change shape with c.
    """

    # -------------------------------------------------------------------------
    # Class constants
    # Charge signs, parameter bounds and the names of the options. The comments
    # give the reason and the version of each option.
    # -------------------------------------------------------------------------
    # All zeta inputs are divided by this before entering the network so the
    # feature is O(1) across the physically explored range (zeta ~ 10-30).
    # Applied inside the model so every consumer that rebuilds MACE2D from a
    # checkpoint's hyperparameters dict stays consistent automatically.
    ZETA_SCALE = 20.0

    # Interaction sign per (species_a, species_b) for the physics baseline:
    # +1 = repulsive, -1 = attractive. Species 0 (+1 outward) and 1 (+1
    # inward) carry topological charge +1, species 2 (saddle) carries -1.
    # Signs follow the charge product exactly: like charges repel (out-out,
    # out-in, in-in, sad-sad), opposite charges attract and annihilate
    # (out-sad, in-sad). 2026-07-16: in-in flipped from attractive (old
    # PDE-merging exception) to repulsive to match the charge product.
    _BASE_SIGNS_3SPECIES = ((1.0, 1.0, -1.0),
                            (1.0, 1.0, -1.0),
                            (-1.0, -1.0, 1.0))

    # Two-species charge system (species 0 = charge +1, species 1 = charge -1),
    # used by the XY-model test bed in xy_test/. Pure charge product, same
    # convention as above. Only consulted when n_species == 2, so no existing
    # 3-species run changes behaviour.
    _BASE_SIGNS_2SPECIES = ((1.0, -1.0),
                            (-1.0, 1.0))

    # bounded_baseline windows (2026-07-15, v5): with unbounded softplus the
    # fitted kappa fled to 0.001 (unscreened) or 1.5 (dead by r=4) and
    # zeta_exp to -4, leaving the net force an unanchored baseline-residual
    # cancellation. Sigmoid-bounded parameters keep the baseline a physical
    # Yukawa: kappa in [0.05, 1.0] (screening length 1..20 grid units,
    # analytic anchor kappa_c ~ 0.21), zeta exponent in [0, 2] (amplitude
    # grows with activity; anchor predicts A ~ zeta^1).
    KAPPA_BOUNDS = (0.05, 1.0)
    KAPPA_ANCHOR = 0.21
    ZEXP_BOUNDS = (0.0, 2.0)

    # zeta-dependent screening (2026-07-24, v9). Through v8 the baseline
    # kappa was a per-pair constant with NO zeta dependence: activity could
    # only scale the amplitude, never the range, so "screens faster with
    # zeta" was not representable and the fitted kappa(zeta) trend came
    # entirely from the noisy GNN residual (it came out backwards). With
    # zeta_kappa=True the baseline screening becomes
    #     kappa_ab(zeta) = kappa0_ab * (zeta/ZETA_SCALE)^q_ab
    # with q_ab in [0, 1] anchored at the analytic far-field k* ~ sqrt(zeta)
    # exponent q = 1/2. Note (zeta/ZETA_SCALE)^q = 1 at zeta = ZETA_SCALE,
    # so kappa0 keeps its KAPPA_ANCHOR = 0.21 meaning and the existing
    # kappa prior stays consistent.
    KZEXP_BOUNDS = (0.0, 1.0)
    KZEXP_ANCHOR = 0.5

    # Concentration-dependent screening (2026-08-20, v12). Through v11 the
    # screening kappa depended only on zeta (via kzexp), not on concentration.
    # The theory predicts kappa ~ sqrt(zeta * c), i.e. a power-law c^0.5.
    # The existing exp(gain * dc) amplitude factor is exponential in c and
    # cannot represent c^0.5 over a wide range. With conc_kappa=True the
    # screening becomes
    #     kappa_ab(zeta, c) = kappa0_ab * (zeta/Z)^q * (c_eff/CONC_KAPPA_REF)^p_c
    # with p_c in [0, 1] initialized at the analytic anchor 1/2.
    #
    # c_eff is a PHYSICAL concentration, not the model's normalized input.
    # The node feature carries log1p + z-score of c, so raising IT to p_c gives
    #     kappa ~ [1 + (log1p(c) - log1p(1)) / (2 sigma)]^p_c
    # — a power of a log, whose effective d ln kappa / d ln c over the probed
    # c range is ~0.18 at p_c = 1/2 and only ~0.35 at the p_c = 1 bound. The
    # predicted exponent 1/2 is then not representable at all, which defeats
    # the entire point of the flag (2026-08-21). We therefore invert the
    # training transform inside the module (see conc_log_mean / conc_log_std)
    # and apply the exponent to c in physical units.
    #
    # c_eff is the MAXIMUM over the pair's two members, not their mean. Under
    # conc_inward_only the out/saddle partner is pinned to the placeholder
    # c = 1, which means "this node carries no concentration measurement", not
    # "the density here is 1". Averaging a real halo value with that
    # placeholder halves the response for every in-sad / out-in pair, so the
    # max — i.e. the inward member's own c — is what the exponent must see.
    KCEXP_BOUNDS = (0.0, 1.0)
    KCEXP_ANCHOR = 0.5
    # Physical reference concentration at which the c factor is exactly 1.
    # Equals the placeholder c = 1 fed to nodes with no concentration input,
    # so pairs without an inward member are untouched by conc_kappa.
    CONC_KAPPA_REF = 1.0

    # Charge-class parameter tying (2026-07-29, v10). The in-in channel is
    # structurally unidentifiable: 93-99% of in-in pairs at every r carry a
    # saddle on the segment between them, at the midpoint (median
    # |s/r - 0.5| = 0.04-0.10), so the data only constrains the combination
    # F_inin(r) + F_insad(r/2) and the split between the two channels is set
    # by whatever prior the fit happens to carry.  Tying the baseline
    # parameters across pairs with the same charge product makes that prior
    # explicit and physical: in-in then inherits its radial law from the
    # well-determined out-out / out-in channels instead of floating free.
    #
    #   "none"   per-pair tables (v5-v9 behaviour, exact reproduction)
    #   "aster"  tie {out-out, out-in, in-in} — the three charge-(+1)(+1)
    #            aster pairs; out-sad, in-sad and sad-sad stay free
    #   "like"   tie all like-charge pairs (aster class + sad-sad) and,
    #            separately, all opposite-charge pairs
    #   "charge" one parameter set for every pair; the only pair dependence
    #            left is the charge-product sign (strict Yukawa/Coulomb)
    #
    # Tying is applied to the RAW parameters after symmetrization, so a
    # pretrained checkpoint warm-starts unchanged and the parameter tree
    # keeps its [S, S] shape (only its effective rank drops).
    TIE_MODES = ("none", "aster", "like", "charge")

    # Radial form of the physics baseline (2026-08-03, v11).
    #
    #   "yukawa3d"          F ~ e^{-kr}(1+kr)/r^2  — the v5-v10 kernel. This is
    #                       the THREE-dimensional Yukawa force; at short range
    #                       it goes as 1/r^2.
    #   "elastic_screened"  F ~ B/r + A(zeta,c) k K1(k r) — the two channels the
    #                       linearized theory actually predicts
    #                       (paper/analytic_anchor.tex, Eq. force-channels):
    #                       a zeta- and c-INDEPENDENT elastic 2D-Coulomb term
    #                       2*pi*K1*n0^2*s1*s2/r, plus a concentration-mediated
    #                       term that is the gradient of a 2D screened field
    #                       (prediction P3), carrying all the zeta and c
    #                       dependence (prediction P1, A ~ zeta).
    #
    # WHY (2026-08-03). In joint_v9 the 3D kernel was too steep for the force
    # the network actually learned: over r in [2,12] the anchored baseline
    # carried only 28% of the pair force for out-out and 0-20% for the other
    # five pairs, the amplitude collapsing rather than fitting a ~1/r law, so
    # the GNN residual — the part deliberately suppressed below residual_lowr
    # for want of data — ended up carrying the physics. Refitting the learned
    # v9 total force confirms the diagnosis: B/r + A K1(kr) beats the 3D form
    # on RMS residual for all six pairs (5x better for out-out), and the 3D
    # form is the worst of every candidate tried.
    #
    # Splitting the elastic channel out also makes the appendix's two headline
    # predictions separately testable: with the unscreened zeta-independent
    # piece given a home of its own, the fitted A(zeta) is no longer forced to
    # absorb it, so "A ~ zeta" (P1) becomes a measurement rather than a
    # confound.
    #   "screened"          F ~ A(zeta,c) k K1(k r) only (v15, 2026-09-23).
    #                       joint_v14 showed the whole elastic_screened
    #                       baseline tracking its init: B/r is the k->0 limit
    #                       of k K1(k r), so a free B absorbs any k to ~1% over
    #                       r in [2,4]. Dropping B/r (or pinning it with
    #                       elastic_fixed) removes that degeneracy.
    #   "sign"              F = s_ab * sign_amp / r (v19 test, 2026-10-13): NO
    #                       learnable parameter. The baseline carries only the
    #                       expected charge-product sign with a fixed, weak 1/r
    #                       shape (sign_amp = 0 removes it entirely), so the GNN
    #                       has to learn the force law itself. Tests whether the
    #                       v18 pair law is the data's or the screened baseline's.
    #   "expdamp"           F ~ A(zeta,c) e^{-k r}/r (v18 extra test T4, 2026-10-21):
    #                       exponentially damped 1/r, same 1/r small-r limit
    #                       and the same kappa machinery as "screened", but the
    #                       2D Yukawa-potential tail e^{-kr}/r instead of K1.
    #   "power"             F ~ A(zeta,c) (R0/r)^n / R0, R0 = POWER_R0 cells (T4):
    #                       no length scale. The exponent n REUSES the kappa
    #                       parameter (base_log_kappa: log n, tie_kappa, the
    #                       zeta exponent q via zeta_kappa, soft walls, the
    #                       --kappa_init / --freeze_kappa flags and the
    #                       _baseline_kappa.csv dump, whose "kappa0" is n).
    #                       Normalized to 1/r at r = R0 so the amplitude means
    #                       the same thing as in the other forms there.
    BASELINE_FORMS = ("yukawa3d", "elastic_screened", "screened", "sign", "expdamp", "power")
    POWER_R0 = 4.0

    # v15 log-parametrised kappa: kappa0 = exp(base_log_kappa), soft walls on
    # the effective kappa at these bounds instead of a hard clip. The sigmoid
    # KAPPA_BOUNDS ceiling of 1.0 excluded the theoretical kappa_th ~ 0.9-5,
    # and the hard KAPPA_EFF clip at 4 made the loss identically flat in
    # 2-24% of rows per v14 replica.
    KAPPA_LOG_BOUNDS = (0.02, 6.0)
    KAPPA_SOFT_WIDTH = 0.1   # corner width of the soft walls, in log(kappa)
    KAPPA_PARAMS = ("sigmoid", "log")
    TIE_KAPPA_MODES = ("none", "all")

    # Short-distance regularizer for the 1/r and K1(kr) kernels, in grid units.
    # Well below edge_lowr (1.0), which already fades every edge out under it.
    BASELINE_SOFT_R = 0.1
    # v17 time-mobility exponent bound: p_s = MOB_EXP_BOUND tanh(raw / bound)
    MOB_EXP_BOUND = 2.0
    # v18 per-species mobility level a_s and zeta power m_s, both gauge-fixed
    # against the per-pair amplitudes / zeta exponents by centring the raw
    # parameters over species BEFORE bounding: a = B tanh((raw - mean raw)/B).
    # Adding a constant to the raw vector is then an exact null direction.
    MOB_LVL_BOUND = 3.0
    MOB_ZEXP_BOUND = 2.0

    # v20 length rescaling (2026-10-26, joint_v20_lscale). zeta reaches the
    # GNN only through one length, s = r / ell(zeta), and an amplitude
    # A_s(zeta); Phi is shared by every activity. ell(zeta) / ell(zeta_ref) is
    # then the length by which the learned dynamics rescales with activity,
    # with no form assumed for the shape (a scaling collapse).
    #   "table"  free ln ell per training zeta, interpolated linearly in zeta,
    #            ln ell = B tanh(raw / B) with the zeta_ref entry fixed at 0
    #   "power"  ln ell = -q ln(zeta / zeta_ref), q = 2 tanh(raw / 2)
    # lscale_density adds sigma ln(a / a_ref), a = box / sqrt(N_alive), so a
    # length that is just the defect spacing shows up as sigma ~ 1, not in ell.
    LSCALE_MODES = (None, "table", "power")
    LSCALE_Q_BOUND = 2.0
    LSCALE_SIGMA_BOUNDS = (-1.0, 1.5)
    AMP_ZETA_BOUND = 3.0
    RADIAL_BASES = ("bessel", "logrbf")

    # -------------------------------------------------------------------------
    # Decoders of the learned parameters
    # Static functions that change raw parameters into physical values. The
    # model and the host-side reports (NumPy) use the same functions.
    # -------------------------------------------------------------------------
    @staticmethod
    def centred_bound(raw, bound, xp=jnp):
        """B tanh((raw - mean(raw)) / B), shared by the model and every decoder."""
        return bound * xp.tanh((raw - xp.mean(raw)) / bound)

    # ζ gauge of the ell / amplitude tables (2026-10-27, v20b).
    #   "ref"   the zeta_ref entry is pinned at 0 (v20). joint_v20 Gate 1 showed
    #           the trap: Phi drifts in ln s during training, the free entries
    #           follow it, the pinned one cannot -- the theory-init run ended
    #           as the init-1 run with every free entry x0.57, and 92% of its
    #           extra held-out loss sat at zeta_ref and the pegged zeta = 0.
    #   "mean"  no pinned entry: the mean over zeta > 0 is 0 (zeta = 0, the
    #           passive limit, stays out of the mean). ell is reported
    #           relative to zeta_ref either way.
    LSCALE_GAUGES = ("ref", "mean")

    @staticmethod
    def lscale_tab_from_raw(raw, gauge, bound, xp=jnp):
        """ln ell on the zeta grid: B tanh(raw / B), gauge entry exactly 0."""
        return bound * xp.tanh(raw / bound) * gauge

    @staticmethod
    def gauge_table(raw, grid, ref, bound, mode, xp=jnp):
        """B tanh(raw / B) on the zeta grid (rows), then the zeta gauge."""
        tab = bound * xp.tanh(raw / bound)
        grid = xp.asarray(grid, dtype=tab.dtype)
        if mode == "mean":
            w = (grid > 0).astype(tab.dtype)
            w = w / xp.maximum(w.sum(), 1.0)
            return tab - xp.tensordot(w, tab, axes=(0, 0))
        keep = (xp.abs(grid - ref) > 1e-6).astype(tab.dtype)
        return tab * (keep if tab.ndim == 1 else keep[:, None])

    @staticmethod
    def lscale_q_from_raw(raw, xp=jnp):
        """Length exponent q_ell = 2 tanh(raw / 2) of lscale='power'."""
        return MACE2D.LSCALE_Q_BOUND * xp.tanh(raw / MACE2D.LSCALE_Q_BOUND)

    @staticmethod
    def lscale_q_raw_for(q):
        """Raw value that decodes to q (a concrete float, for --freeze_lscale_q)."""
        b = MACE2D.LSCALE_Q_BOUND
        if not -b < float(q) < b:
            raise ValueError(f"q_ell = {q} must lie strictly inside (-{b}, {b})")
        return b * math.atanh(float(q) / b)

    @staticmethod
    def lscale_sigma_from_raw(raw, xp=jnp):
        """Defect-spacing exponent sigma, a sigmoid inside LSCALE_SIGMA_BOUNDS."""
        lo, hi = MACE2D.LSCALE_SIGMA_BOUNDS
        return lo + (hi - lo) / (1.0 + xp.exp(-raw))

    @staticmethod
    def decode_lscale(params, hp):
        """ell(zeta), q, sigma and A_s(zeta) of a checkpoint (host side, NumPy).

        Single source of truth for the per-epoch log, <pkl>_lscale.json and
        the v20 report. Uses the same decoders as the model.
        """
        import numpy as _np

        def find(name):
            for mod in params.values():
                if name in mod:
                    return _np.asarray(mod[name], dtype=float)
            return None

        hp = hp or {}
        grid = hp.get("lscale_zetas")
        mode = hp.get("lscale_gauge") or "ref"
        out = {"lscale": hp.get("lscale"), "zeta_ref": hp.get("lscale_ref"),
               "gauge": mode,
               "zetas": None if grid is None else [float(z) for z in grid]}
        if grid is not None:
            grid = _np.asarray(grid, dtype=float)
            i_ref = int(_np.argmin(_np.abs(grid - float(hp["lscale_ref"]))))
        raw_t = find("base_lscale_tab")
        raw_q = find("base_lscale_q")
        if raw_t is not None:
            B = float(hp["lscale_logbound"])
            ln_m = MACE2D.gauge_table(raw_t, grid, float(hp["lscale_ref"]), B, mode, _np)
            # "ln_ell" is ALWAYS relative to zeta_ref (what every report uses);
            # "ln_ell_model" is the table the model applies (differs under "mean")
            out["ln_ell"] = (ln_m - ln_m[i_ref]).tolist()
            out["ln_ell_model"] = ln_m.tolist()
            hit = _np.abs(_np.tanh(raw_t / B)) > 0.95
            if mode == "ref":
                hit[i_ref] = False          # pinned: its raw value does nothing
            out["bound_hit"] = hit.tolist()
        elif raw_q is not None:
            q = float(MACE2D.lscale_q_from_raw(raw_q, _np))
            out["q_ell"] = q
            if grid is not None:
                out["ln_ell"] = (-q * _np.log(_np.maximum(grid, 1e-6)
                                              / float(hp["lscale_ref"]))).tolist()
        if "ln_ell" in out:
            out["ell"] = _np.exp(out["ln_ell"]).tolist()
        raw_s = find("base_lscale_sigma")
        out["sigma"] = None if raw_s is None else float(
            MACE2D.lscale_sigma_from_raw(raw_s, _np))
        raw_a = find("base_amp_zeta")
        if raw_a is not None and grid is not None:
            ln_a = MACE2D.gauge_table(raw_a, grid, float(hp["lscale_ref"]),
                                      MACE2D.AMP_ZETA_BOUND, mode, _np)
            out["ln_amp"] = (ln_a - ln_a[i_ref][None, :]).tolist()
        return out

    @staticmethod
    def zexp_from_raw(raw, bounds=None):
        """Amplitude zeta exponent from its raw logit (NumPy, host side)."""
        import numpy as _np
        lo, hi = MACE2D.ZEXP_BOUNDS if bounds is None else (float(bounds[0]),
                                                           float(bounds[1]))
        return lo + (hi - lo) / (1.0 + _np.exp(-_np.asarray(raw, dtype=float)))

    @staticmethod
    def decode_mobility(params):
        """{p, a, m} per species from a parameter tree (host side, NumPy).

        mu_s(t, zeta) = exp(a_s + m_s ln(zeta / ZETA_SCALE) - p_s ln(t / t_ref)).
        Missing parameters decode to zeros (mu factor 1). Single source of
        truth for the training log, the per-run mobility.json, the post
        writer and the particle sim.
        """
        import numpy as _np

        def find(name):
            for mod in params.values():
                if name in mod:
                    return _np.asarray(mod[name], dtype=float)
            return None

        raw_p = find("base_mob_exp")
        raw_a = find("base_mob_lvl")
        raw_m = find("base_mob_zexp")
        S = next((len(x) for x in (raw_p, raw_a, raw_m) if x is not None), 3)
        p = (_np.zeros(S) if raw_p is None
             else MACE2D.MOB_EXP_BOUND * _np.tanh(raw_p / MACE2D.MOB_EXP_BOUND))
        a = (_np.zeros(S) if raw_a is None
             else MACE2D.centred_bound(raw_a, MACE2D.MOB_LVL_BOUND, _np))
        m = (_np.zeros(S) if raw_m is None
             else MACE2D.centred_bound(raw_m, MACE2D.MOB_ZEXP_BOUND, _np))
        return {"p": p.tolist(), "a": a.tolist(), "m": m.tolist(),
                "has": {"p": raw_p is not None, "a": raw_a is not None,
                        "m": raw_m is not None}}

    @staticmethod
    def tie_class_ids(n_species, mode):
        """(S, S) integer class map; equal ids share baseline parameters.

        Returns None for the untied case so callers can skip the projection
        entirely and keep old runs bit-for-bit identical.
        """
        import numpy as _np
        if mode is None or mode == "none":
            return None
        S = int(n_species)
        if S == 3:
            charge = _np.array([1, 1, -1])       # out, in, saddle
            aster = _np.array([True, True, False])
        elif S == 2:
            charge = _np.array([1, -1])          # XY test bed
            aster = _np.array([True, False])
        else:
            return None
        prod = charge[:, None] * charge[None, :]
        ids = _np.full((S, S), -1, dtype=int)
        if mode == "charge":
            ids[:] = 0
        elif mode == "like":
            ids[prod > 0] = 0
            ids[prod < 0] = 1
        elif mode == "aster":
            both_aster = aster[:, None] & aster[None, :]
            ids[both_aster] = 0                  # out-out, out-in, in-in
        else:
            raise ValueError(f"Unknown tie_baseline mode {mode!r}; "
                             f"expected one of {MACE2D.TIE_MODES}")
        # Everything not assigned to a shared class keeps its own id, so the
        # class-mean projection is the identity there.
        free = _np.argwhere(ids < 0)
        nxt = int(ids.max()) + 1 if (ids >= 0).any() else 0
        seen = {}
        for i, j in free:
            key = (min(i, j), max(i, j))         # tables are symmetric
            if key not in seen:
                seen[key] = nxt
                nxt += 1
            ids[i, j] = seen[key]
        return ids

    # -------------------------------------------------------------------------
    # Bounded maps of the baseline parameters
    # Sigmoid maps keep kappa and the zeta and c exponents inside their windows.
    # -------------------------------------------------------------------------
    # Effective kappa is clipped to a wide physical window so the zeta and
    # concentration factors cannot drive the screening length to 0 or
    # infinity at the edges of the explored parameter range.
    #
    # Raised 2.0 -> 4.0 (2026-08-21, v12). The old ceiling was chosen when
    # zeta ran to 35 with no c factor, where it was slack. v12 extends zeta
    # to 50 and multiplies by (c/1)^p_c, worth up to sqrt(12) = 3.46 at the
    # top of the probe grid, so at a kappa0 anywhere near its own upper bound
    # the clip would bite and silently flatten kappa(c) exactly where the
    # measurement is being made.
    KAPPA_EFF_BOUNDS = (0.02, 4.0)

    @staticmethod
    def bounded_kappa(raw):
        """kappa0 inside KAPPA_BOUNDS (sigmoid parametrisation)."""
        lo, hi = MACE2D.KAPPA_BOUNDS
        return lo + (hi - lo) * jax.nn.sigmoid(raw)

    @staticmethod
    def bounded_zexp(raw):
        """Amplitude zeta exponent p inside the default ZEXP_BOUNDS."""
        lo, hi = MACE2D.ZEXP_BOUNDS
        return lo + (hi - lo) * jax.nn.sigmoid(raw)

    def _zexp(self, raw):
        """bounded_zexp with this instance's (possibly widened) window."""
        lo, hi = self.zexp_bounds
        return lo + (hi - lo) * jax.nn.sigmoid(raw)

    @staticmethod
    def bounded_kzexp(raw):
        """Screening zeta exponent q inside the default KZEXP_BOUNDS."""
        lo, hi = MACE2D.KZEXP_BOUNDS
        return lo + (hi - lo) * jax.nn.sigmoid(raw)

    def _kzexp(self, raw):
        """bounded_kzexp with this instance's (possibly widened) window."""
        lo, hi = self.kzexp_bounds
        return lo + (hi - lo) * jax.nn.sigmoid(raw)

    @staticmethod
    def kzexp_from_raw(raw, bounds=None):
        """Screening zeta exponent q from its raw logit (NumPy, host side)."""
        import numpy as _np
        lo, hi = MACE2D.KZEXP_BOUNDS if bounds is None else (float(bounds[0]),
                                                            float(bounds[1]))
        return lo + (hi - lo) / (1.0 + _np.exp(-_np.asarray(raw, dtype=float)))

    @staticmethod
    def kzexp_raw_for(q, bounds=None):
        """Raw logit that decodes to q inside bounds (a concrete float)."""
        lo, hi = MACE2D.KZEXP_BOUNDS if bounds is None else (float(bounds[0]),
                                                            float(bounds[1]))
        if not lo < float(q) < hi:
            raise ValueError(f"q = {q} must lie strictly inside kzexp_bounds "
                             f"({lo}, {hi})")
        u = (float(q) - lo) / (hi - lo)
        return math.log(u / (1.0 - u))

    @staticmethod
    def bounded_kcexp(raw):
        """Screening concentration exponent p_c inside KCEXP_BOUNDS."""
        lo, hi = MACE2D.KCEXP_BOUNDS
        return lo + (hi - lo) * jax.nn.sigmoid(raw)

    # -------------------------------------------------------------------------
    # Constructor
    # Store the architecture options and stop with an error if two options
    # do not agree. All new options are off by default.
    # -------------------------------------------------------------------------
    def __init__(self, l_max=2, hidden_channels=16, n_radial=8,
                 correlation=2, n_interactions=2, n_species=3,
                 cutoff=16.0, box_size=64.0, max_neighbors=None,
                 physics_baseline=False, residual_lowr=0.0,
                 edge_lowr=0.0, bounded_baseline=False, zeta_kappa=False,
                 tie_baseline="none", baseline_form="yukawa3d",
                 conc_ref=0.0, kzexp_init=None, kappa_init=None,
                 conc_kappa=False,
                 kcexp_init=None, conc_log_mean=0.0, conc_log_std=1.0,
                 kappa_param="sigmoid", tie_kappa="none",
                 elastic_fixed=None, no_conc_gain=False,
                 residual_lowr_start=0.0, residual_scale=1.0,
                 baseline_env_start=None, mobility_time=False,
                 gnn_env_start=None, zexp_bounds=None,
                 mobility_level=False, mobility_zeta=False,
                 sign_amp=None, kzexp_bounds=None,
                 radial_basis="bessel", logrbf_range=None,
                 zeta_node_input=True, lscale=None, lscale_zetas=None,
                 lscale_ref=20.0, lscale_logbound=math.log(4.0),
                 lscale_init_q=0.0, lscale_density=False, lscale_a_ref=10.0,
                 amp_zeta=False, lscale_gauge="ref",
                 knn_soft_start=None, two_body=False, radial_hidden=None,
                 charge_sign_beta=None, name=None):
        """Store the options. Build the module with src.model_io.mace2d_from_hp
        to get the options of a saved checkpoint."""
        super().__init__(name=name)
        self.l_max = l_max
        self.C = hidden_channels
        self.n_radial = n_radial
        self.correlation = correlation
        self.n_interactions = n_interactions
        self.n_species = n_species
        self.cutoff = cutoff
        self.box_size = box_size
        self.max_neighbors = max_neighbors
        self.n_irreps = 1 + 2 * l_max
        self.physics_baseline = bool(physics_baseline)
        self.residual_lowr = float(residual_lowr)
        self.edge_lowr = float(edge_lowr)
        self.bounded_baseline = bool(bounded_baseline)
        # Off by default: v5-v8 checkpoints have no base_kzexp_logit
        # parameter and must keep reproducing bit-for-bit.
        self.zeta_kappa = bool(zeta_kappa)
        # Off by default: "none" makes the class projection the identity, so
        # v5-v9 runs are unaffected.
        self.tie_baseline = tie_baseline or "none"
        self._tie_ids = self.tie_class_ids(n_species, self.tie_baseline)
        # "yukawa3d" is the v5-v10 kernel, so existing checkpoints reproduce.
        self.baseline_form = baseline_form or "yukawa3d"
        if self.baseline_form not in self.BASELINE_FORMS:
            raise ValueError(f"Unknown baseline_form {self.baseline_form!r}; "
                             f"expected one of {self.BASELINE_FORMS}")
        # v19: fixed amplitude of the parameter-free sign baseline, in
        # normalized force units. Required for "sign" (no silent default: a
        # consumer that dropped it from the hp dict must fail, not rebuild a
        # different model), ignored by every other form.
        self.sign_amp = None if sign_amp is None else float(sign_amp)
        if self.baseline_form == "sign":
            if self.sign_amp is None or self.sign_amp < 0.0:
                raise ValueError("baseline_form='sign' needs sign_amp >= 0 "
                                 f"(got {sign_amp!r})")
        # Normalized concentration of a node carrying no varying c. Subtracted
        # inside the baseline's exp(gain * sum_c) factor so that factor is
        # EXACTLY 1 for pairs whose members are both pinned to the placeholder.
        # Default 0.0 reproduces the v5-v10 behaviour (see _baseline_force).
        self.conc_ref = float(conc_ref)
        # Initial value of the screening zeta-exponent q. None keeps the
        # KZEXP_ANCHOR = 1/2 default, i.e. every v9-v11 run. Set it to run the
        # identifiability ablation: if q lands back on whatever it started
        # from, the data carries no information about it and the sqrt(zeta)
        # slope is an assumption, not a measurement. Clamped away from the
        # sigmoid's saturated ends so the parameter can still move.
        # kzexp_bounds (2026-10-23): window of q. The legacy (0, 1) puts the
        # theory value q = 1/2 (lambda ~ zeta^-1/2) in the middle, but every
        # v18 Stage A start ended on the q = 0 wall, so whether the data want
        # q < 0 (lambda growing with zeta) was invisible. Widen it to profile q.
        if kzexp_bounds is None:
            self.kzexp_bounds = tuple(self.KZEXP_BOUNDS)
        else:
            lo_q, hi_q = (float(x) for x in kzexp_bounds)
            if not lo_q < hi_q:
                raise ValueError(f"kzexp_bounds {kzexp_bounds} must have lo < hi")
            self.kzexp_bounds = (lo_q, hi_q)
        lo_q, hi_q = self.kzexp_bounds
        span_q = hi_q - lo_q
        self.kzexp_init = None if kzexp_init is None else float(
            min(max(float(kzexp_init), lo_q + 0.02 * span_q), lo_q + 0.98 * span_q))
        # Starting value for kappa0 itself, in cells^-1 (v13). Every joint run
        # up to v12 started every channel at KAPPA_ANCHOR = 0.21 AND sprang it
        # back there with --kappa_prior_weight, and unsurprisingly every channel
        # in every replica finished at 0.187-0.233. Varying this across replicas
        # with the prior off is the ablation that says whether the force data
        # constrains the absolute screening length at all -- exactly what
        # --kzexp_init + --q_prior_weight 0 did for the exponent q in v12.
        # Clamped inside KAPPA_BOUNDS so the sigmoid is not initialised in a
        # saturated region it cannot climb out of.
        # kappa_param="log" (v15) clamps its init inside the much wider
        # KAPPA_LOG_BOUNDS instead, so a start above the old 1.0 ceiling is
        # honoured rather than silently moved to 0.98.
        self.kappa_init_log = None
        if kappa_init is not None:
            lo_l, hi_l = self.KAPPA_LOG_BOUNDS
            self.kappa_init_log = float(min(max(float(kappa_init), 1.05 * lo_l),
                                            0.95 * hi_l))
        if kappa_init is None:
            self.kappa_init = None
        else:
            lo_k, hi_k = self.KAPPA_BOUNDS
            span = hi_k - lo_k
            self.kappa_init = float(min(max(float(kappa_init),
                                            lo_k + 0.02 * span),
                                        lo_k + 0.98 * span))
        # Off by default: v5-v11 checkpoints have no base_kcexp_logit
        # parameter and must keep reproducing bit-for-bit.
        self.conc_kappa = bool(conc_kappa)
        self.kcexp_init = None if kcexp_init is None else float(
            min(max(float(kcexp_init), 0.02), 0.98))
        # Statistics of the log1p + z-score transform the training run applied
        # to the concentration node feature, so conc_kappa can invert it and
        # work in physical units. Defaults (0, 1) are the identity on the
        # log1p scale, reproducing any checkpoint saved before v12.
        self.conc_log_mean = float(conc_log_mean)
        self.conc_log_std = float(conc_log_std)
        # ── v15 identifiability options (all default to v14 behaviour) ──
        if kappa_param not in self.KAPPA_PARAMS:
            raise ValueError(f"kappa_param {kappa_param!r} not in {self.KAPPA_PARAMS}")
        self.kappa_param = kappa_param
        if kappa_param == "log" and not self.bounded_baseline:
            raise ValueError("kappa_param='log' requires bounded_baseline=True")
        if self.baseline_form == "power" and kappa_param != "log":
            # the exponent rides on base_log_kappa; the sigmoid kappa window
            # (0.05, 1) would cap n at 1
            raise ValueError("baseline_form='power' needs kappa_param='log'")
        if tie_kappa not in self.TIE_KAPPA_MODES:
            raise ValueError(f"tie_kappa {tie_kappa!r} not in {self.TIE_KAPPA_MODES}")
        # "all": ONE kappa0, q and p_c for every channel. The screening
        # length is a property of the concentration field, not of the pair;
        # amplitudes stay per pair.
        self.tie_kappa = tie_kappa
        # Pin the elastic B/r coefficient to a constant (same for every pair,
        # the charge-product sign supplies s_ab) instead of learning it.
        self.elastic_fixed = None if elastic_fixed is None else float(elastic_fixed)
        if self.elastic_fixed is not None and self.baseline_form != "elastic_screened":
            raise ValueError("elastic_fixed needs baseline_form='elastic_screened'")
        # Freeze the exp(g * dc) amplitude c-factor at 1 so concentration can
        # only act through kappa(c) (removes the double c pathway).
        self.no_conc_gain = bool(no_conc_gain)
        # Two-sided residual ramp: 0 below residual_lowr_start, 1 above
        # residual_lowr. 0.0 reproduces the one-sided smoothstep of r/residual_lowr.
        self.residual_lowr_start = float(residual_lowr_start)
        if self.residual_lowr_start > 0.0 and self.residual_lowr_start >= self.residual_lowr:
            raise ValueError("residual_lowr_start must be < residual_lowr")
        # Multiplies the GNN residual; 0.0 = baseline-only model (Stage A).
        self.residual_scale = float(residual_scale)
        # Start of the baseline's cutoff envelope. None = legacy envelope over
        # [0, cutoff], which at cutoff 50 is already 0.81 at r = 16 and so
        # mimics screening. A value r_e applies the envelope only on [r_e, cutoff].
        self.baseline_env_start = (None if baseline_env_start is None
                                   else float(baseline_env_start))
        # v17: per-species mobility that drifts with the run's age,
        # v = mu_s(t) F with mu_s(t) = (t / t_ref)^(-p_s), applied only when
        # the caller passes log_t = ln(t / t_ref). Without log_t (pair probes,
        # force tables, particle sims) the model returns F at t = t_ref.
        # WHY (2026-10-05, density_mobility_dx01.py): under v16 the measured
        # one-step mobility falls as t^-p (p 0.22 / 0.34 / 0.63 for in /
        # out / sad) at every zeta, and it is neither local nor global defect
        # density. A stationary force law fitted across that drift is too
        # strong late, which is the zeta-growing over-coarsening of the sim.
        # Off by default: earlier checkpoints have no base_mob_exp.
        self.mobility_time = bool(mobility_time)
        if (self.baseline_env_start is not None
                and not 0.0 <= self.baseline_env_start < self.cutoff):
            raise ValueError("baseline_env_start must lie in [0, cutoff)")
        # v18 (2026-10-09), all off by default (v17 reproduces bit-for-bit).
        # gnn_env_start: envelope on the GNN radial weights over
        # [gnn_env_start, cutoff] so the residual is continuous at the cutoff.
        self.gnn_env_start = (None if gnn_env_start is None
                              else float(gnn_env_start))
        if (self.gnn_env_start is not None
                and not 0.0 <= self.gnn_env_start < self.cutoff):
            raise ValueError("gnn_env_start must lie in [0, cutoff)")
        # zexp_bounds: window of the amplitude zeta exponent p_ab. The v5
        # window (0, 2) binds in joint_v17 Stage A (out-sad, in-sad at 0,
        # in-in at 2), so v18 widens it. Initialised at p = 1 either way:
        # logit((1 - lo)/(hi - lo)) is exactly 0.0 for the legacy window.
        if zexp_bounds is None:
            self.zexp_bounds = tuple(self.ZEXP_BOUNDS)
        else:
            lo_z, hi_z = (float(x) for x in zexp_bounds)
            if not lo_z < 1.0 < hi_z:
                raise ValueError(f"zexp_bounds {zexp_bounds} must bracket the p=1 init")
            self.zexp_bounds = (lo_z, hi_z)
        u_z = (1.0 - self.zexp_bounds[0]) / (self.zexp_bounds[1] - self.zexp_bounds[0])
        # math, not jnp: an initializer value must be a concrete float.
        self._zexp_raw0 = math.log(u_z / (1.0 - u_z))
        # mobility_level / mobility_zeta: per-species level a_s and zeta power
        # m_s of the mobility, mu_s = exp(a_s + m_s ln(zeta/Z) - p_s ln(t/t_ref)).
        # The symmetric baseline forces every species to the same mobility at
        # t_ref; the v17 data want saddles at ~0.4x and in-asters at ~1.6x.
        self.mobility_level = bool(mobility_level)
        self.mobility_zeta = bool(mobility_zeta)
        if (self.mobility_level or self.mobility_zeta) and not self.mobility_time:
            raise ValueError("mobility_level / mobility_zeta need mobility_time=True "
                             "(they are applied together with mu_s(t) via log_t)")
        # conc_kappa reads the placeholder through conc_ref: a node with no
        # concentration input must map to CONC_KAPPA_REF so its c factor is
        # exactly 1. With conc_ref = 0 (the v5-v10 default) the placeholder
        # instead sits ~2.3 sigma low and every c-less pair picks up a
        # constant, zero-gradient rescaling of kappa. Refuse the combination
        # rather than silently mis-screen half the channels.
        if self.conc_kappa and self.conc_ref == 0.0:
            raise ValueError(
                "conc_kappa=True requires a centered concentration reference "
                "(conc_ref != 0, i.e. --conc_ref_center). With conc_ref=0 the "
                "placeholder c=1 does not map to CONC_KAPPA_REF and pairs "
                "with no concentration input get a spurious constant "
                "screening factor.")
        # conc_kappa inverts the training transform to recover physical c, so
        # it is only correct with that run's real (mean, std). The pre-v12
        # defaults (0, 1) are the identity on the log1p scale and are not a
        # value any real run produces (no_conc gives mean=log1p(1)=0.693; conc
        # runs give ~1.55 / ~0.37), so seeing them here means a consumer
        # rebuilt the module without reading them off the checkpoint. That is
        # exactly how zeta_kappa was once silently dropped -- fail loudly
        # instead of screening on the wrong concentration.
        if (self.conc_kappa
                and self.conc_log_mean == 0.0 and self.conc_log_std == 1.0):
            raise ValueError(
                "conc_kappa=True with default conc_log_mean=0, conc_log_std=1: "
                "the concentration transform statistics were not supplied, so "
                "the physical c recovered inside the baseline would be wrong. "
                "Build the module via src.model_io.mace2d_from_hp(hp, ...), "
                "which reads them from the checkpoint's hyperparameters.")
        # ── v20 length rescaling (all off by default: v19 reproduces) ──
        if radial_basis not in self.RADIAL_BASES:
            raise ValueError(f"radial_basis {radial_basis!r} not in {self.RADIAL_BASES}")
        self.radial_basis = radial_basis
        self.logrbf_range = (None if logrbf_range is None
                             else tuple(float(x) for x in logrbf_range))
        if radial_basis == "logrbf":
            if self.logrbf_range is None or not self.logrbf_range[0] < self.logrbf_range[1]:
                raise ValueError("radial_basis='logrbf' needs logrbf_range (lo < hi, in ln r)")
            if self.gnn_env_start is None:
                # Without it nothing truncates the radial weights smoothly in
                # physical r: the log-RBFs have no envelope of their own.
                raise ValueError("radial_basis='logrbf' needs gnn_env_start")
        self.zeta_node_input = bool(zeta_node_input)
        if lscale not in self.LSCALE_MODES:
            raise ValueError(f"lscale {lscale!r} not in {self.LSCALE_MODES}")
        self.lscale = lscale
        self.amp_zeta = bool(amp_zeta)
        self.lscale_density = bool(lscale_density)
        self.lscale_ref = float(lscale_ref)
        self.lscale_logbound = float(lscale_logbound)
        self.lscale_init_q = float(lscale_init_q)
        self.lscale_a_ref = float(lscale_a_ref)
        self.lscale_zetas = (None if lscale_zetas is None
                             else tuple(sorted(float(z) for z in lscale_zetas)))
        if lscale_gauge not in self.LSCALE_GAUGES:
            raise ValueError(f"lscale_gauge {lscale_gauge!r} not in {self.LSCALE_GAUGES}")
        self.lscale_gauge = lscale_gauge
        if (lscale is not None or self.lscale_density) and radial_basis != "logrbf":
            # Bessel's own envelope sits on [0, cutoff] of its argument, so
            # rescaling it would also rescale the truncation.
            raise ValueError("lscale / lscale_density need radial_basis='logrbf'")
        if self.lscale_density and lscale is None:
            raise ValueError("lscale_density needs lscale")
        if lscale == "table" or self.amp_zeta:
            if not self.lscale_zetas:
                raise ValueError("lscale='table' / amp_zeta need lscale_zetas")
            if not any(abs(z - self.lscale_ref) < 1e-9 for z in self.lscale_zetas):
                raise ValueError(f"lscale_ref {self.lscale_ref} must be one of "
                                 f"lscale_zetas {self.lscale_zetas} (the gauge)")
        if lscale == "power":
            if self.lscale_ref <= 0.0 or (self.lscale_zetas is not None
                                          and min(self.lscale_zetas) <= 0.0):
                raise ValueError("lscale='power' needs zeta > 0 (ln zeta); use 'table'")
            self.lscale_q_raw0 = self.lscale_q_raw_for(self.lscale_init_q)
        # knn_soft_start s (2026-10-28, xy_test/yurke): when the k-NN graph
        # binds, fade every edge out over [s d_k(i), d_k(i)], d_k(i) = the
        # receiver's k-th neighbour distance. d_k is a continuous function of
        # the positions and the rank-k edge has weight 0, so neighbours
        # swapping across rank k no longer make the model jump, and the graph
        # range follows the local defect spacing. None = off (bit-identical).
        self.knn_soft_start = (None if knn_soft_start is None
                               else float(knn_soft_start))
        if self.knn_soft_start is not None:
            if not 0.0 <= self.knn_soft_start < 1.0:
                raise ValueError("knn_soft_start must lie in [0, 1)")
            if max_neighbors is None:
                raise ValueError("knn_soft_start needs max_neighbors (a k-NN graph)")
        # two_body (2026-10-29, results/pairwise_test): a strictly two-body
        # model, F_i = sum_j g(r_ij, s_i, s_j, c_i, c_j, zeta) rhat_ij. One
        # interaction layer with correlation 1 is linear in sum_j, but the
        # standard final readout gates it with an MLP of the LayerNorm'd
        # neighbour sum, which is many-body; here the gate sees only the
        # receiver's own embedding (species, c_i, zeta) and there is no
        # LayerNorm. New parameter names, so a consumer that drops the flag
        # fails instead of rebuilding the gated readout. False = bit-identical.
        self.two_body = bool(two_body)
        if self.two_body and (self.n_interactions != 1 or self.correlation != 1):
            raise ValueError("two_body needs n_interactions=1 and correlation=1 "
                             f"(got {self.n_interactions}, {self.correlation})")
        if self.two_body and self.knn_soft_start is not None:
            raise ValueError("two_body excludes knn_soft_start (rank-dependent edges)")
        # radial_hidden (2026-10-29, results/capacity_test): hidden width of
        # every layer's radial MLP. None = hidden_channels (bit-identical).
        self.radial_hidden = None if radial_hidden is None else int(radial_hidden)
        # charge_sign_beta (2026-11-17, results/tb_fit_gap/sign_test): two-body only. The
        # radial pair term g_ij of every edge (F_i = sum_j g_ij u_ij, u_ij = (r_i - r_j)/|.|,
        # g > 0 = repulsion) is replaced by s softplus(beta s g_ij) / beta, s = q_i q_j, times
        # the GNN envelope: like charges can only repel, opposite charges only attract.
        # Charges: active (3 species out, in, sad) +1, +1, -1; XY (2 species) +1, -1.
        # beta (1 / force units of the output) sets the softplus floor ln2 / beta. No new
        # parameters. 0.0 = the same per-edge path WITHOUT the sign law and without the
        # extra envelope (a test that the edge decomposition equals the two-body sum).
        # None = off, bit-identical.
        self.charge_sign_beta = None if charge_sign_beta is None else float(charge_sign_beta)
        if self.charge_sign_beta is not None:
            if not self.two_body:
                raise ValueError("charge_sign_beta needs two_body")
            if self.charge_sign_beta < 0.0:
                raise ValueError("charge_sign_beta must be >= 0")
            if self.n_species not in (2, 3):
                raise ValueError(f"charge_sign_beta: no charge table for {self.n_species} species")
            if self.charge_sign_beta > 0.0 and self.gnn_env_start is None:
                raise ValueError("charge_sign_beta > 0 needs gnn_env_start (the softplus floor "
                                 "must vanish at the cutoff)")

    # -------------------------------------------------------------------------
    # Two-body force with the charge-sign law
    # Used only when two_body=True and charge_sign_beta is set.
    # -------------------------------------------------------------------------
    # topological charges per species index for charge_sign_beta
    CHARGES = {3: (1.0, 1.0, -1.0),        # active: out-aster, in-aster, saddle
               2: (1.0, -1.0)}             # XY: plus, minus

    def _two_body_sign_force(self, m_edge, s, w, graph, types, N):
        """Two-body force with the charge sign law (see charge_sign_beta in __init__).
        m_edge: (E, C, 2) per-edge l=1 messages; s: (N, C) receiver gate; w: (C,) readout."""
        f_edge = jnp.sum(m_edge * s[graph.receivers][:, :, None] * w[None, :, None], axis=1)  # (E, 2)
        u = graph.rel_pos / graph.distances[:, None]            # receiver - sender: g > 0 = repulsion
        g = jnp.sum(f_edge * u, axis=-1)                        # radial pair term (the edge is || u)
        mask = graph.edge_mask
        if self.charge_sign_beta > 0.0:
            q = jnp.asarray(self.CHARGES[self.n_species])
            qq = q[types[graph.receivers]] * q[types[graph.senders]]
            b = self.charge_sign_beta
            g = qq * jax.nn.softplus(b * qq * g) / b
            g = g * quintic_envelope(graph.distances, self.cutoff, self.gnn_env_start)
        g = g * mask
        return jax.ops.segment_sum(g[:, None] * u, graph.receivers, num_segments=N)

    # -------------------------------------------------------------------------
    # Physics baseline pair force
    # An analytic pair law with fixed charge-product signs. The GNN output adds
    # to it as a residual (physics_baseline=True).
    # -------------------------------------------------------------------------
    def _baseline_force(self, graph, base_mask, types, conc, zeta, N):
        """Learnable Yukawa pair-force baseline with fixed interaction signs.

        Per edge (sender j → receiver i, unit vector û pointing j→i):

            F = s_ab · softplus(A_ab) · (ζ/ZETA_SCALE)^p_ab
                · exp(g_ab (c_i + c_j)) · e^{-κ r}(1 + κ r)/r² · û

        so positive s_ab pushes the receiver away from the sender
        (repulsion), matching the F>0 = repulsion table convention.
        Guarantees Coulomb/Yukawa asymptotics at short range, where the
        low-r-suppressed GNN residual has no data support. Initialization:
        κ = 0.21 (analytic anchor κ_c) and amplitude exponent p = 1
        (analytic anchor A ∝ ζ); both learnable per pair. The output lives
        in the same normalized force units as the network readout.

        With zeta_kappa=True the screening itself becomes activity
        dependent, κ = κ0_ab · (ζ/ZETA_SCALE)^q_ab with q_ab ∈ [0, 1]
        initialized at the analytic k★ ∝ √ζ exponent 1/2, so "the force
        screens faster at higher activity" is representable in the
        physics baseline instead of being left to the GNN residual.

        With baseline_form="elastic_screened" (v11) the single 3D kernel is
        replaced by the two channels the linearized theory predicts,

            F = s_ab · [ B_ab / r                       (elastic, ζ- and
                                                         c-independent)
                       + A_ab (ζ/Z)^p e^{g Δc} κ K₁(κr) ]  (mediated)

        so the unscreened 2D-Coulomb piece no longer has to be absorbed by
        the screened amplitude. See BASELINE_FORMS.
        """
        S = self.n_species
        if S == 3:
            signs = jnp.asarray(self._BASE_SIGNS_3SPECIES)
        elif S == 2:
            signs = jnp.asarray(self._BASE_SIGNS_2SPECIES)
        else:
            signs = jnp.ones((S, S))

        if self.baseline_form == "sign":
            # v19: parameter-free s_ab * sign_amp / r. Returns before any
            # hk.get_parameter below, so the checkpoint carries no base_amp /
            # kappa / zeta / conc-gain tables at all.
            r = graph.distances
            r_s = jnp.sqrt(r ** 2 + self.BASELINE_SOFT_R ** 2)
            env = quintic_envelope(r, self.cutoff, self.baseline_env_start)
            sgn = signs[types[graph.senders], types[graph.receivers]]
            f_mag = sgn * self.sign_amp / r_s * env * base_mask
            unit = graph.rel_pos / (r[:, None] + 1e-10)
            return jax.ops.segment_sum(f_mag[:, None] * unit, graph.receivers,
                                       num_segments=N)

        def tie(m):
            """Project an (S, S) parameter table onto its charge-class means.

            Identity when tie_baseline == "none".  Applied to the raw
            (pre-softplus / pre-sigmoid) parameters so the bounds and the
            kappa/q priors keep their meaning.
            """
            if self._tie_ids is None:
                return m
            ids = jnp.asarray(self._tie_ids.reshape(-1))
            K = int(self._tie_ids.max()) + 1
            flat = m.reshape(-1)
            sums = jax.ops.segment_sum(flat, ids, num_segments=K)
            cnts = jax.ops.segment_sum(jnp.ones_like(flat), ids, num_segments=K)
            return sums[ids].reshape(m.shape) / cnts[ids].reshape(m.shape)

        def sym(m):
            """Make an (S, S) table symmetric, then apply the charge-class tie."""
            return tie(0.5 * (m + m.T))

        def sym_k(m):
            """Symmetrize a SCREENING table (kappa0, q, p_c). With
            tie_kappa='all' every channel shares one value (the mean)."""
            if self.tie_kappa == "all":
                return jnp.full_like(m, jnp.mean(m))
            return sym(m)

        # softplus(0.5413) ≈ 1.0, softplus(-1.4537) ≈ 0.21
        amp_raw = hk.get_parameter("base_amp_raw", [S, S],
                                   init=hk.initializers.Constant(0.5413))
        conc_gain = hk.get_parameter("base_conc_gain", [S, S],
                                     init=hk.initializers.Constant(0.0))
        if self.bounded_baseline and self.kappa_param == "log":
            k_init = (self.KAPPA_ANCHOR if self.kappa_init is None
                      else self.kappa_init_log)
            kappa_raw = hk.get_parameter(
                "base_log_kappa", [S, S],
                init=hk.initializers.Constant(math.log(k_init)))
            zeta_exp_tab = self._zexp(
                sym(hk.get_parameter("base_zeta_logit", [S, S],
                                     init=hk.initializers.Constant(self._zexp_raw0))))
            kappa_tab = jnp.exp(sym_k(kappa_raw))
        elif self.bounded_baseline:
            # Sigmoid-bounded kappa / zeta-exponent (see class constants).
            # Fresh parameter names so a legacy pretrained pkl warm-starts
            # everything else and these keep their anchored inits:
            # logit((0.21-0.05)/0.95) = -1.5976 -> kappa = 0.21;
            # logit(0.5) = 0 -> zeta_exp = 1.0.
            if self.kappa_init is None:
                k0_raw = -1.5976          # -> kappa = KAPPA_ANCHOR = 0.21
            else:
                lo_k, hi_k = self.KAPPA_BOUNDS
                u = (self.kappa_init - lo_k) / (hi_k - lo_k)
                # math, not jnp: an INITIALIZER needs a concrete Python float.
                # jnp.log stages the op out under jit, which is what made every
                # --kzexp_init run die at the first train_step with a
                # ConcretizationTypeError. kappa_init is already clamped inside
                # KAPPA_BOUNDS in __init__, so u is safely inside (0, 1).
                k0_raw = math.log(u / (1.0 - u))
            kappa_raw = hk.get_parameter("base_kappa_logit", [S, S],
                                         init=hk.initializers.Constant(k0_raw))
            zeta_exp_tab = self._zexp(
                sym(hk.get_parameter("base_zeta_logit", [S, S],
                                     init=hk.initializers.Constant(self._zexp_raw0))))
            kappa_tab = self.bounded_kappa(sym_k(kappa_raw))
        else:
            kappa_raw = hk.get_parameter("base_kappa_raw", [S, S],
                                         init=hk.initializers.Constant(-1.4537))
            zeta_exp_tab = sym(hk.get_parameter(
                "base_zeta_exp", [S, S], init=hk.initializers.Constant(1.0)))
            kappa_tab = jax.nn.softplus(sym(kappa_raw))

        if self.zeta_kappa:
            # logit(0.5) = 0 -> q = 0.5, the sqrt(zeta) far-field anchor.
            lo_q, hi_q = self.kzexp_bounds
            if self.kzexp_init is None and (lo_q, hi_q) == tuple(self.KZEXP_BOUNDS):
                q0_raw = 0.0
            elif self.kzexp_init is None:
                # the anchor q = 1/2 when the window contains it, else the
                # window's midpoint (logit 0)
                q0_raw = (self.kzexp_raw_for(self.KZEXP_ANCHOR, self.kzexp_bounds)
                          if lo_q < self.KZEXP_ANCHOR < hi_q else 0.0)
            else:
                u = (self.kzexp_init - lo_q) / (hi_q - lo_q)
                # math, not jnp: this is an INITIALIZER value and must be a
                # concrete Python float. jnp.log stages the op out under jit,
                # so float() on it raised ConcretizationTypeError and killed
                # every --kzexp_init run at the first train_step. kzexp_init is
                # already clamped to 2-98% of the window in __init__, so u is a
                # plain float safely inside (0, 1) and no JAX is needed here.
                q0_raw = math.log(u / (1.0 - u))
            kzexp_tab = self._kzexp(
                sym_k(hk.get_parameter("base_kzexp_logit", [S, S],
                                     init=hk.initializers.Constant(q0_raw))))
        else:
            kzexp_tab = None

        if self.baseline_form == "elastic_screened" and self.elastic_fixed is not None:
            elastic_tab = jnp.full((S, S), self.elastic_fixed, dtype=jnp.float32)
        elif self.baseline_form == "elastic_screened":
            # Unscreened elastic channel B_ab/r. No zeta or c factor: the
            # appendix's F_el = 2*pi*K1*n0^2*s1*s2/r is activity independent,
            # which is exactly the statement that makes A ~ zeta (P1)
            # separately testable. softplus(0.5413) = 1.0, matching the
            # screened amplitude's init so neither channel starts dominant.
            elastic_tab = jax.nn.softplus(
                sym(hk.get_parameter("base_elastic_raw", [S, S],
                                     init=hk.initializers.Constant(0.5413))))
        else:
            elastic_tab = None

        a = types[graph.senders]
        b = types[graph.receivers]
        amp = jax.nn.softplus(sym(amp_raw))[a, b]
        gain = sym(conc_gain)[a, b]
        sgn = signs[a, b]

        # Per-edge normalized activity, taken at the receiver (same
        # convention as the amplitude factor below). Defaults to 1.0 when
        # the model is run without a zeta input, which makes both the
        # screening and amplitude zeta factors identities.
        if zeta is not None:
            zn = jnp.broadcast_to(
                jnp.asarray(zeta, dtype=jnp.float32) / self.ZETA_SCALE, (N,))
            zn_e = jnp.maximum(zn[graph.receivers], 1e-3)
        else:
            zn_e = jnp.ones((graph.senders.shape[0],), dtype=jnp.float32)

        # Screening:
        #   kappa_ab(zeta, c) = kappa0_ab * (zeta/Z)^q * (c_eff/C_REF)^p_c.
        kappa = kappa_tab[a, b]
        if kzexp_tab is not None:
            kappa = kappa * jnp.power(zn_e, kzexp_tab[a, b])

        # Concentration-dependent screening (v12): kappa *= (c_eff/C_REF)^p_c,
        # in PHYSICAL concentration units. See the KCEXP_BOUNDS block for why
        # this must not use the normalized node feature directly.
        if self.conc_kappa:
            if self.kcexp_init is None:
                pc0_raw = 0.0   # logit(0.5) = 0 -> p_c = 0.5
            else:
                lo_pc, hi_pc = self.KCEXP_BOUNDS
                u = (self.kcexp_init - lo_pc) / (hi_pc - lo_pc)
                pc0_raw = math.log(u / (1.0 - u))
            kcexp_tab = self.bounded_kcexp(
                sym_k(hk.get_parameter("base_kcexp_logit", [S, S],
                                     init=hk.initializers.Constant(pc0_raw))))
            # Invert the training transform: the node feature is
            # (log1p(c) - mean) / std, so c = expm1(feature * std + mean).
            c_phys = jnp.expm1(conc * self.conc_log_std + self.conc_log_mean)
            # Inward member's concentration, not the pair mean: the partner
            # may be pinned to the placeholder, which is an absence of data
            # rather than a measured density of 1.
            c_eff = jnp.maximum(c_phys[graph.senders], c_phys[graph.receivers])
            # Floor well below the placeholder so a pair whose c underflows
            # cannot send kappa to zero, while leaving the physical range
            # (c >~ 1) entirely untouched.
            c_ratio = jnp.maximum(c_eff / self.CONC_KAPPA_REF, 1e-3)
            kappa = kappa * jnp.power(c_ratio, kcexp_tab[a, b])

        if self.kappa_param == "log":
            # Smooth walls in log space: ~identity inside, gradient decays
            # smoothly (never a hard zero-gradient plateau at the boundary).
            lo, hi = self.KAPPA_LOG_BOUNDS
            w = self.KAPPA_SOFT_WIDTH
            lk = jnp.log(jnp.maximum(kappa, 1e-12))
            llo, lhi = math.log(lo), math.log(hi)
            lk = llo + w * jax.nn.softplus((lk - llo) / w)
            lk = lhi - w * jax.nn.softplus((lhi - lk) / w)
            kappa = jnp.exp(lk)
        elif kzexp_tab is not None or self.conc_kappa:
            lo, hi = self.KAPPA_EFF_BOUNDS
            kappa = jnp.clip(kappa, lo, hi)

        r = graph.distances
        # Same polynomial cutoff envelope as the radial basis, so the
        # baseline vanishes smoothly at the graph cutoff.
        env = quintic_envelope(r, self.cutoff, self.baseline_env_start)

        # Concentration factor. ``conc_ref`` is the normalized value of a node
        # pinned to the placeholder c=1; subtracting it makes the factor
        # exactly 1 (and its gradient exactly 0) for pairs where neither
        # member carries a varying concentration.
        #
        # WHY (2026-08-03). Under --conc_inward_only the c transform is fitted
        # on inward nodes only, so the placeholder normalizes to -2.27, NOT 0.
        # With conc_ref=0 the factor exp(gain*(c_i+c_j)) therefore became a
        # constant exp(-4.55*gain) for out-out / out-sad / sad-sad — a free
        # amplitude knob exactly degenerate with base_amp_raw for pairs that
        # have no concentration input at all. In joint_v9 it walked into the
        # +-3 clip in every replica (gain = -0.660 for out-out and +0.660 for
        # sad-sad to three decimals), freezing at zero gradient and rescaling
        # those baselines by 20x / (1/20)x. That is why joint_v9's sad-sad
        # baseline amplitude is ~1e-3 and its kappa0 sits at exactly the prior
        # anchor 0.21 in all six replicas: the channel was switched off.
        dc = ((conc[graph.senders] - self.conc_ref)
              + (conc[graph.receivers] - self.conc_ref))
        if self.no_conc_gain:
            c_factor = jnp.ones_like(dc)
        else:
            c_factor = jnp.exp(jnp.clip(gain * dc, -3.0, 3.0))

        # Amplitude: A_ab(zeta) = softplus(A_ab) * (zeta/ZETA_SCALE)^p_ab.
        z_factor = jnp.power(zn_e, zeta_exp_tab[a, b])

        if elastic_tab is not None:
            r_s = jnp.sqrt(r ** 2 + self.BASELINE_SOFT_R ** 2)
            # Elastic 2D Coulomb: no zeta factor, no c factor (by construction).
            f_el = elastic_tab[a, b] / r_s
            # Concentration-mediated: gradient of a 2D screened field.
            f_sc = amp * z_factor * c_factor * kappa * bessel_k1(kappa * r_s)
            f_mag = sgn * (f_el + f_sc) * env * base_mask
        elif self.baseline_form == "screened":
            r_s = jnp.sqrt(r ** 2 + self.BASELINE_SOFT_R ** 2)
            f_sc = amp * z_factor * c_factor * kappa * bessel_k1(kappa * r_s)
            f_mag = sgn * f_sc * env * base_mask
        elif self.baseline_form == "expdamp":
            r_s = jnp.sqrt(r ** 2 + self.BASELINE_SOFT_R ** 2)
            f_sc = amp * z_factor * c_factor * jnp.exp(-kappa * r_s) / r_s
            f_mag = sgn * f_sc * env * base_mask
        elif self.baseline_form == "power":
            # kappa carries the exponent n here (see BASELINE_FORMS)
            r_s = jnp.sqrt(r ** 2 + self.BASELINE_SOFT_R ** 2)
            f_sc = (amp * z_factor * c_factor
                    * jnp.power(self.POWER_R0 / r_s, kappa) / self.POWER_R0)
            f_mag = sgn * f_sc * env * base_mask
        else:
            radial = jnp.exp(-kappa * r) * (1.0 + kappa * r) / (r ** 2 + 0.01)
            f_mag = sgn * amp * z_factor * c_factor * radial * env * base_mask
        unit = graph.rel_pos / (r[:, None] + 1e-10)
        return jax.ops.segment_sum(f_mag[:, None] * unit, graph.receivers,
                                   num_segments=N)

    # -------------------------------------------------------------------------
    # Length rescaling and zeta amplitude (v20)
    # zeta changes the GNN only through a length ell(zeta) and an amplitude
    # A_s(zeta). The GNN sees r as s = r / ell.
    # -------------------------------------------------------------------------
    def _gauge(self):
        """Return the zeta grid and a 0/1 mask that is 0 at zeta_ref."""
        g = jnp.asarray(self.lscale_zetas, dtype=jnp.float32)
        return g, (jnp.abs(g - self.lscale_ref) > 1e-6).astype(jnp.float32)

    def _lscale_nodes(self, zeta, N, log_a):
        """(N,) ln ell_eff per node; 0 (= zeta_ref, a = a_ref) without zeta."""
        ln_ell = jnp.zeros((N,))
        if self.lscale == "table":
            grid, _ = self._gauge()
            q0 = self.lscale_init_q
            B = self.lscale_logbound
            # zeta = 0 has no ln zeta. v20 ("ref") started it at the bound on
            # the side the init law points to, where tanh is saturated and it
            # never moved (joint_v20 ls_ith: ell(0) 7.9, a third of that run's
            # extra loss). "mean" starts it beside the smallest zeta > 0.
            z_pos = min((z for z in self.lscale_zetas if z > 0), default=self.lscale_ref)
            ln_zero = (-q0 * math.log(z_pos / self.lscale_ref)
                       if self.lscale_gauge == "mean"
                       else (math.copysign(0.95 * B, q0) if q0 else 0.0))
            ln0 = [(-q0 * math.log(z / self.lscale_ref)) if z > 0 else ln_zero
                   for z in self.lscale_zetas]
            raw0 = [B * math.atanh(min(max(v / B, -0.95), 0.95)) for v in ln0]
            raw = hk.get_parameter("base_lscale_tab", [len(self.lscale_zetas)],
                                   init=hk.initializers.Constant(
                                       jnp.asarray(raw0, dtype=jnp.float32)))
            tab = self.gauge_table(raw, grid, self.lscale_ref, B, self.lscale_gauge)
            if zeta is not None:
                zn = jnp.broadcast_to(jnp.asarray(zeta, dtype=jnp.float32), (N,))
                ln_ell = jnp.interp(zn, grid, tab)
        elif self.lscale == "power":
            raw = hk.get_parameter("base_lscale_q", [],
                                   init=hk.initializers.Constant(self.lscale_q_raw0))
            q = self.lscale_q_from_raw(raw)
            if zeta is not None:
                zn = jnp.broadcast_to(jnp.asarray(zeta, dtype=jnp.float32), (N,))
                ln_ell = -q * jnp.log(jnp.maximum(zn, 1e-6) / self.lscale_ref)
        if self.lscale_density:
            lo, hi = self.LSCALE_SIGMA_BOUNDS
            u0 = (0.0 - lo) / (hi - lo)          # init sigma = 0
            raw_s = hk.get_parameter("base_lscale_sigma", [],
                                     init=hk.initializers.Constant(
                                         math.log(u0 / (1.0 - u0))))
            if log_a is not None:
                # None = the force-table convention (a = a_ref), like log_t.
                ln_ell = ln_ell + self.lscale_sigma_from_raw(raw_s) * jnp.asarray(
                    log_a, dtype=jnp.float32)
        return ln_ell

    def _amp_nodes(self, zeta, types, N):
        """(N,) ln A_s(zeta) per node under the zeta gauge; 0 without zeta."""
        grid, _ = self._gauge()
        S = self.n_species
        raw = hk.get_parameter("base_amp_zeta", [len(self.lscale_zetas), S],
                               init=hk.initializers.Constant(0.0))
        tab = self.gauge_table(raw, grid, self.lscale_ref, self.AMP_ZETA_BOUND,
                               self.lscale_gauge)
        if zeta is None:
            return jnp.zeros((N,))
        zn = jnp.broadcast_to(jnp.asarray(zeta, dtype=jnp.float32), (N,))
        per_s = jnp.stack([jnp.interp(zn, grid, tab[:, s]) for s in range(S)], axis=-1)
        return jnp.take_along_axis(per_s, types[:, None], axis=1)[:, 0]

    # -------------------------------------------------------------------------
    # Forward pass
    # Graph and edge weights, node embedding, interaction layers, l=1 readout,
    # then the baseline, the zeta amplitude and the mobility factors.
    # -------------------------------------------------------------------------
    def __call__(self, positions, types, density=None, zeta=None,
                 node_mask=None, return_parts=False, log_t=None,
                 log_a=None, log_ell=None):
        """
        positions: (N, 2)
        types: (N,) integer species labels
        density: (N,) optional scalar density feature
        zeta: optional activity parameter — scalar or (N,) array
        node_mask: (N,) optional validity mask (float or bool). Edges touching
            a masked-out node are removed, so annihilated defects sitting at
            stale forward-filled positions (or padding slots) exert no force
            on live particles.
        log_t: optional scalar ln(t / t_ref) of the frame (mobility_time only):
            the output is multiplied by mu_s = exp(a_s + m_s ln(zeta/Z)
            - p_s log_t) (a, m only with mobility_level / mobility_zeta).
            None = mu = 1: the pair-law convention of the force tables.
        log_a: optional scalar ln(a / a_ref) of the frame's defect spacing
            (lscale_density only). None = a_ref, the force-table convention.
        log_ell: optional ln ell (scalar or (N,)) that REPLACES the learned
            one (synthetic-teacher override; needs radial_basis='logrbf').

        Returns: (N, 2) per-atom forces
        """
        N = positions.shape[0]

        # ── Build graph ──────────────────────────────────────────────────
        graph = build_graph_2d(positions, N, self.cutoff, self.box_size,
                               max_neighbors=self.max_neighbors,
                               node_mask=node_mask)
        if node_mask is not None:
            nm = node_mask.astype(jnp.float32)
            edge_valid = nm[graph.senders] * nm[graph.receivers]
            graph = graph._replace(edge_mask=graph.edge_mask * edge_valid)

        if self.knn_soft_start is not None and graph.kth_dist is not None:
            # Fewer than k live senders (d_k = inf): nothing binds, weight 1.
            dk = jnp.where(jnp.isfinite(graph.kth_dist), graph.kth_dist, 1e30)
            s0 = self.knn_soft_start
            u = jnp.clip((graph.distances / dk[graph.receivers] - s0) / (1.0 - s0),
                         0.0, 1.0)
            knn_env = 1.0 - 6 * u**5 + 15 * u**4 - 10 * u**3
            graph = graph._replace(edge_mask=graph.edge_mask * knn_env)

        # Edge floor (v5): fade out ALL edges below edge_lowr — baseline
        # included. Two defect cores within ~1 grid unit are unresolvable as
        # distinct point particles (duplicate detections or an annihilation
        # already in progress), and the baseline kernel ~1/(r^2+0.01) would
        # otherwise let such edges dominate the loss and crush the fitted
        # amplitudes. Zero below edge_lowr/2, one above edge_lowr.
        if self.edge_lowr > 0.0:
            half = 0.5 * self.edge_lowr
            x = jnp.clip((graph.distances - half) / half, 0.0, 1.0)
            floor_ramp = x * x * (3.0 - 2.0 * x)
            graph = graph._replace(edge_mask=graph.edge_mask * floor_ramp)

        # Full-support mask for the physics baseline; the message-passing
        # mask additionally fades out below residual_lowr so the GNN
        # residual cannot express (unsupported) sub-annihilation-radius pair
        # forces — there the analytic baseline dominates by construction.
        base_edge_mask = graph.edge_mask
        if self.residual_lowr > 0.0:
            r0 = self.residual_lowr_start
            x = jnp.clip((graph.distances - r0) / (self.residual_lowr - r0),
                         0.0, 1.0)
            lowr_ramp = x * x * (3.0 - 2.0 * x)
            graph = graph._replace(edge_mask=graph.edge_mask * lowr_ramp)

        # ── Edge features ────────────────────────────────────────────────
        if self.radial_basis == "logrbf":
            # v20: the GNN sees r only as s = r / ell(zeta); the truncation
            # (edge mask, gnn_env_start, edge_lowr) stays in physical r.
            ln_ell = self._lscale_nodes(zeta, N, log_a)
            if log_ell is not None:
                ln_ell = jnp.broadcast_to(jnp.asarray(log_ell, dtype=jnp.float32), (N,))
            log_s = (jnp.log(jnp.maximum(graph.distances, 1e-6))
                     - ln_ell[graph.receivers])
            R_basis = log_rbf_basis(log_s, self.n_radial, *self.logrbf_range)
        else:
            if log_ell is not None:
                raise ValueError("log_ell needs radial_basis='logrbf'")
            R_basis = bessel_basis(graph.distances, self.n_radial, self.cutoff)
        Y = circular_harmonics(graph.rel_pos, self.l_max)

        # ── Initial node embedding (scalar only) ─────────────────────────
        type_oh = jax.nn.one_hot(types, self.n_species)  # (N, S)
        scalar_parts = [type_oh]
        if density is not None:
            scalar_parts.append(density[:, None])
        if zeta is not None and self.zeta_node_input:
            # Broadcast zeta to all nodes (scalar or (N,) array both work),
            # rescaled to O(1)
            zeta_val = jnp.broadcast_to(
                jnp.asarray(zeta, dtype=jnp.float32) / self.ZETA_SCALE, (N,))
            scalar_parts.append(zeta_val[:, None])
        scalar_features = jnp.concatenate(scalar_parts, axis=-1)
            
        h_scalar = hk.Linear(self.C, name="node_embed")(scalar_features)  # (N, C)
        h_scalar0 = h_scalar                 # receiver-only gate input (two_body)
        # Pad to equivariant shape: only l=0 is nonzero
        h = jnp.zeros((N, self.C, self.n_irreps))
        h = h.at[:, :, 0].set(h_scalar)

        # ── Per-edge concentration conditioning ──────────────────────────
        # Always two columns (zeros when no density) so parameter shapes do
        # not depend on whether density is supplied.
        conc = density if density is not None else jnp.zeros((N,))
        edge_scalars = jnp.stack(
            [conc[graph.senders], conc[graph.receivers]], axis=-1)  # (E, 2)

        # ── Interaction layers ───────────────────────────────────────────
        if self.physics_baseline:
            baseline_force = self._baseline_force(
                graph, base_edge_mask, types, conc, zeta, N)
        else:
            baseline_force = jnp.zeros((N, 2))
        resid_sum = jnp.zeros((N, 2))
        # Baseline-only model (Stage A): skip the message passing entirely —
        # it would be multiplied by 0 anyway, and it is ~all of the cost. The
        # Stage-A pkl then carries only base_* (and node_embed) parameters,
        # which is all that --init_baseline_from reads.
        n_blocks = self.n_interactions if self.residual_scale != 0.0 else 0
        for t in range(n_blocks):
            block = MACEInteraction(
                self.C, self.l_max, self.n_radial,
                self.n_species, self.correlation,
                cutoff=self.cutoff, env_start=self.gnn_env_start,
                radial_hidden=self.radial_hidden,
                name=f"interaction_{t}")
            if self.charge_sign_beta is not None:
                h, m_edge = block(h, R_basis, Y, graph, types, edge_scalars=edge_scalars,
                                  return_edge_l1=True)
            else:
                h = block(h, R_basis, Y, graph, types, edge_scalars=edge_scalars)

            if self.two_body:
                # Gate from the receiver's own embedding only (no LayerNorm):
                # F_i = sum_c w_c s_c(h0_i) v_ic stays linear in sum_j.
                s = hk.Linear(self.C, name="readout_2body_s1")(h_scalar0)
                s = jax.nn.silu(s)
                s = hk.Linear(self.C, name="readout_2body_s2")(s)
                w = hk.get_parameter("w_readout_2body", [self.C],
                                     init=hk.initializers.VarianceScaling())
                if self.charge_sign_beta is not None:
                    f_t = self._two_body_sign_force(m_edge, s, w, graph, types, N)
                else:
                    f_t = jnp.sum(h[:, :, 1:3] * s[:, :, None] * w[None, :, None], axis=1)
                resid_sum = resid_sum + f_t
                continue

            # Layer normalization on scalar features
            h_scalar = h[:, :, 0]
            h_scalar = hk.LayerNorm(axis=-1, create_scale=True,
                                    create_offset=True,
                                    name=f"ln_{t}")(h_scalar)
            h = h.at[:, :, 0].set(h_scalar)

            # ── Step 5: Readout from l=1 (vector) features ───────────────
            # Extract l=1 vectors: shape (N, C, 2)
            v = h[:, :, 1:3]

            if t < self.n_interactions - 1:
                # Intermediate: simple linear readout over channels
                w = hk.get_parameter(f"w_readout_{t}", [self.C], init=hk.initializers.VarianceScaling())
                f_t = jnp.sum(v * w[None, :, None], axis=1) # (N, 2)
            else:
                # Final layer: Gated readout using scalar features
                s = h[:, :, 0]
                s = hk.Linear(self.C, name="readout_final_s1")(s)
                s = jax.nn.silu(s)
                s = hk.Linear(self.C, name="readout_final_s2")(s)
                
                v_gated = v * s[:, :, None] # (N, C, 2)
                
                w = hk.get_parameter("w_readout_final", [self.C], init=hk.initializers.VarianceScaling())
                f_t = jnp.sum(v_gated * w[None, :, None], axis=1) # (N, 2)

            resid_sum = resid_sum + f_t

        # residual_scale = 0 gives an exactly baseline-only model (Stage A);
        # the GNN parameters still exist, so the tree matches later stages.
        resid_sum = self.residual_scale * resid_sum
        force_sum = baseline_force + resid_sum

        if self.amp_zeta:
            # v20: zeta's amplitude channel, A_s(zeta) on the whole output.
            amp = jnp.exp(self._amp_nodes(zeta, types, N))
            force_sum = force_sum * amp[:, None]
            baseline_force = baseline_force * amp[:, None]

        if self.mobility_time:
            # base_ prefix: trained with the baseline (Stage A), frozen in a
            # --trainable gnn stage. Bounded exponent, p = 2 tanh(raw / 2).
            mob_raw = hk.get_parameter("base_mob_exp", [self.n_species],
                                       init=hk.initializers.Constant(0.0))
            # v18: created whenever the flags are on (init runs without log_t).
            lvl_raw = (hk.get_parameter("base_mob_lvl", [self.n_species],
                                        init=hk.initializers.Constant(0.0))
                       if self.mobility_level else None)
            zx_raw = (hk.get_parameter("base_mob_zexp", [self.n_species],
                                       init=hk.initializers.Constant(0.0))
                      if self.mobility_zeta else None)
            if log_t is not None:
                p = self.MOB_EXP_BOUND * jnp.tanh(mob_raw / self.MOB_EXP_BOUND)
                ln_mu = -p[types] * jnp.asarray(log_t, dtype=jnp.float32)
                if lvl_raw is not None:
                    a = self.centred_bound(lvl_raw, self.MOB_LVL_BOUND)
                    ln_mu = ln_mu + a[types]
                if zx_raw is not None and zeta is not None:
                    m = self.centred_bound(zx_raw, self.MOB_ZEXP_BOUND)
                    zn = jnp.broadcast_to(
                        jnp.asarray(zeta, dtype=jnp.float32) / self.ZETA_SCALE, (N,))
                    ln_mu = ln_mu + m[types] * jnp.log(jnp.maximum(zn, 1e-3))
                mu = jnp.exp(ln_mu)
                force_sum = force_sum * mu[:, None]
                baseline_force = baseline_force * mu[:, None]

        if return_parts:
            # (total, GNN residual) — the residual-L2 regularizer needs the
            # split so training can prefer decompositions where the physics
            # baseline carries the load.
            return force_sum, force_sum - baseline_force
        return force_sum  # (N, 2) per-atom forces
