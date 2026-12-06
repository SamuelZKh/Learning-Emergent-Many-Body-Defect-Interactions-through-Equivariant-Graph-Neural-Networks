# =============================================================================
# xy_test/yurke/simulate_yurke_particles.py
#
# Pipeline stage : 9 XY model
# Paper use      : Particle re-simulation of the XY vortices with a trained
#                  network
# Run by         : slurm/submit_job_yurke_sim.slurm
# Imported by    : scripts/yurke_pairwise/fit_kernels.py,
#                  scripts/yurke_pairwise/sim.py,
#                  xy_test/yurke/diag_close_pairs.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Particle simulations driven by the trained GNN (and controls), Yurke XY test.

Overdamped point defects, x += h v(config) + sqrt(2 D_d h) xi, +- pairs
annihilate below r_a. Time in iterations, lengths in lattice units.

Subcommands (run on a GPU compute node; submit_job_yurke_sim.slurm):

  prep     everything the arms need, from the trained replicas and the
           validation seeds (never the held-out test seeds):
             * D_d: residual variance of (v_target - v_GNN) vs frame interval,
               var = 2 D_d delta + c  (detector noise in c)
             * r_a: median last-seen separation of annihilating pairs
             * isolated-pair tables of the GNN (+-, ++, --), v_r > 0 = repulsion
             * A of the Coulomb control v = A q_i q_j rhat / r (least squares
               on validation targets, t in [1e3, 1e4])
           -> <sim_dir>/prep.json, pair_tables.npz
  coarsen  from the detected defects of held-out seeds at --t_start to --t_end
           -> <sim_dir>/<arm>/seed_<s>.npz (t, n_plus, n_minus, snapshots)
  pair     lone +- pair at separation --D0 in an L=512 box, --n_runs noisy runs
           -> <sim_dir>/pair_<arm>/run_<i>.npz (t, D, N0)

Arms:
  gnn            replica-mean GNN + noise D_d                   (the test)
  gnn_nonoise    replica-mean GNN, no noise
  gnn_pairtable  isolated-pair GNN tables superposed on the same soft k-NN
                 graph + noise                                   (many-body share)
  coulomb_const  A q_i q_j rhat / r on the same graph + noise    (power control:
                 no friction log, should give nu -> 1)
"""

import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _ROOT)
import jax_env                                          # noqa: E402

jax_env.configure()
import jax                                              # noqa: E402
import jax.numpy as jnp                                 # noqa: E402
import haiku as hk                                      # noqa: E402

from src.model_io import mace2d_from_hp                 # noqa: E402
from src.mace2d import build_graph_2d, quintic_envelope  # noqa: E402

jax_env.report()

SIM_BUCKETS = (64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072,
               4096, 6144, 8192, 12288, 16384, 24576)
VMAP_MAX = 1024          # loop over replicas above this bucket (GPU memory)
TILE_N = 4096            # evaluate larger configurations in exact spatial tiles


def bucket(n):
    for b in SIM_BUCKETS:
        if b >= n:
            return b
    raise ValueError(f"{n} defects > largest bucket {SIM_BUCKETS[-1]}")


def wrap(p, L):
    p = np.mod(p, L)
    p[p >= L] -= L
    return p


def min_image(d, L):
    return d - L * np.round(d / L)


def _interval_dist(x, lo, hi, L):
    """Periodic distance from x to the interval [lo, hi)."""
    inside = (x >= lo) & (x < hi)
    return np.where(inside, 0.0, np.minimum(np.mod(lo - x, L), np.mod(x - hi, L)))


def tiled_eval(fn, pos, types, L, k, tile_n=None):
    """fn on spatial tiles with a buffer; exact for the 2-hop soft-k-NN model.

    A defect's output depends on its neighbours j within d_k(i) and, through
    their layer-1 features and their own soft-k-NN envelope, on everything
    within d_k(j) of j: all within 2 max(d_k) of i. Each tile is evaluated on
    its defects plus a buffer of 2.1 max(d_k) + 1 and only the tile's own
    defects keep their output. Above ~11k defects one full graph does not fit
    a 10 GB GPU (OOM at the 12288 bucket, 2026-10-28).
    """
    tile_n = TILE_N if tile_n is None else tile_n
    n = len(pos)
    if n <= tile_n:
        return fn(pos, types)
    p = wrap(pos.copy(), L)
    dk = cKDTree(p, boxsize=L).query(p, k=min(k + 1, n))[0][:, -1]
    buf = 2.1 * float(dk.max()) + 1.0
    g = 2
    while g < 64 and ((L / g + 2 * buf) / L) ** 2 * n > 0.9 * tile_n:
        g += 1
    w = L / g
    out = np.zeros((n, 2))
    done = np.zeros(n, bool)
    for a in range(g):
        dx = _interval_dist(p[:, 0], a * w, (a + 1) * w, L)
        for b in range(g):
            dy = _interval_dist(p[:, 1], b * w, (b + 1) * w, L)
            inside = (dx == 0) & (dy == 0)
            if not inside.any():
                continue
            idx = np.where((dx <= buf) & (dy <= buf))[0]
            o = fn(pos[idx], types[idx])
            keep = inside[idx]
            out[idx[keep]] = o[keep]
            done[idx[keep]] = True
    assert done.all(), "tiling missed defects"
    return out


# ── velocity laws ───────────────────────────────────────────────────────────

class GNNVel:
    """Replica-mean trained model: v (l.u./iteration) on every live defect."""

    def __init__(self, train_root, box, replica=None):
        paths = sorted(glob.glob(os.path.join(train_root, "replica_*", "yurke_gnn.pkl")))
        if not paths:
            raise FileNotFoundError(f"no replica_*/yurke_gnn.pkl under {train_root}")
        if replica is not None:            # one replica only (spread checks)
            paths = [paths[int(replica)]]
        ds = [pickle.load(open(p, "rb")) for p in paths]
        hp = ds[0]["hyperparameters"]
        for p, d in zip(paths[1:], ds[1:]):
            if d["hyperparameters"] != hp:
                raise ValueError(f"{p}: hyperparameters differ from {paths[0]}")
        self.hp, self.paths, self.box = hp, paths, float(box)
        if hp["cutoff"] > box / 2 and box < ds[0]["box_size"]:
            print(f"note: cutoff {hp['cutoff']} > L/2 = {box / 2}: minimum image "
                  "only (fine for an isolated pair)")
        self.f_std = np.array([float(d["f_std"]) for d in ds], np.float32)
        self.R = len(ds)

        def fwd(pos, ty, vm):
            return mace2d_from_hp(hp, float(box))(pos, ty, density=None, zeta=None,
                                                  node_mask=vm)

        T = hk.transform_with_state(fwd)
        self.params = [d["params"] for d in ds]
        self.states = [d["state"] for d in ds]
        self._one = jax.jit(lambda p, s, pos, ty, vm: T.apply(p, s, None, pos, ty, vm)[0])
        self._pst = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *self.params)
        self._sst = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *self.states)
        self._many = jax.jit(jax.vmap(
            lambda p, s, pos, ty, vm: T.apply(p, s, None, pos, ty, vm)[0],
            in_axes=(0, 0, None, None, None)))
        print(f"GNN: {self.R} replicas from {train_root}; hp {json.dumps(hp)}", flush=True)

    def per_replica(self, pos, types):
        """(R, n, 2) velocities of each replica (small n only)."""
        n = len(pos)
        B = bucket(n)
        P = np.zeros((B, 2), np.float32)
        P[:n] = pos
        T = np.zeros(B, np.int32)
        T[:n] = types
        VM = np.zeros(B, np.float32)
        VM[:n] = 1.0
        out = np.asarray(self._many(self._pst, self._sst, P, T, VM))
        return (out * self.f_std[:, None, None])[:, :n].astype(np.float64)

    def __call__(self, pos, types, tile_n=None):
        return tiled_eval(self._raw, pos, types, self.box, int(self.hp["max_neighbors"]),
                          tile_n)

    def _raw(self, pos, types):
        n = len(pos)
        B = bucket(n)
        P = np.zeros((B, 2), np.float32)
        P[:n] = pos
        T = np.zeros(B, np.int32)
        T[:n] = types
        VM = np.zeros(B, np.float32)
        VM[:n] = 1.0
        if B <= VMAP_MAX:
            out = np.asarray(self._many(self._pst, self._sst, P, T, VM))
            return (out * self.f_std[:, None, None]).mean(0)[:n].astype(np.float64)
        acc = np.zeros((n, 2))
        for r in range(self.R):
            acc += np.asarray(self._one(self.params[r], self.states[r], P, T, VM))[:n] * self.f_std[r]
        return acc / self.R


class TableVel:
    """Pair-additive law v_i = sum_j T_{q_i q_j}(r_ij) rhat_ij on the GNN's own
    graph (k nearest, soft k-NN envelope, minimum image). Tables are given on
    a log-r grid for the classes (++, +-, --) with v_r > 0 = repulsion and
    already contain any physical-cutoff envelope."""

    def __init__(self, r_grid, tables, hp, box):
        lr = jnp.asarray(np.log(r_grid), jnp.float32)
        tab = jnp.asarray(tables, jnp.float32)          # (3, R): ++, +-, --
        cutoff, k = float(hp["cutoff"]), int(hp["max_neighbors"])
        s0 = hp.get("knn_soft_start")

        def f(pos, ty, vm):
            N = pos.shape[0]
            g = build_graph_2d(pos, N, cutoff, box, max_neighbors=k, node_mask=vm)
            m = g.edge_mask * vm[g.senders] * vm[g.receivers]
            if s0 is not None and g.kth_dist is not None:
                dk = jnp.where(jnp.isfinite(g.kth_dist), g.kth_dist, 1e30)
                u = jnp.clip((g.distances / dk[g.receivers] - s0) / (1.0 - s0), 0.0, 1.0)
                m = m * (1.0 - 6 * u**5 + 15 * u**4 - 10 * u**3)
            cls = ty[g.receivers] + ty[g.senders]       # 0 ++, 1 +-, 2 --
            lrd = jnp.log(jnp.maximum(g.distances, 1e-6))
            vals = jnp.stack([jnp.interp(lrd, lr, tab[c], left=0.0, right=0.0)
                              for c in range(3)], axis=-1)
            vr = jnp.take_along_axis(vals, cls[:, None], axis=1)[:, 0]
            unit = g.rel_pos / g.distances[:, None]     # sender -> receiver
            return jax.ops.segment_sum((vr * m)[:, None] * unit, g.receivers,
                                       num_segments=N)

        self._f = jax.jit(f)
        self.box, self.k = float(box), k

    def __call__(self, pos, types, tile_n=None):
        return tiled_eval(self._raw, pos, types, self.box, self.k, tile_n)

    def _raw(self, pos, types):
        n = len(pos)
        B = bucket(n)
        P = np.zeros((B, 2), np.float32)
        P[:n] = pos
        T = np.zeros(B, np.int32)
        T[:n] = types
        VM = np.zeros(B, np.float32)
        VM[:n] = 1.0
        return np.asarray(self._f(P, T, VM))[:n].astype(np.float64)


def coulomb_tables(r_grid, hp, A=1.0):
    """A q_i q_j / r (repulsive for like charges) with the GNN's physical
    envelope on [gnn_env_start, cutoff] and edge floor, so the control has
    exactly the GNN's range."""
    r = np.asarray(r_grid, float)
    env = np.asarray(quintic_envelope(jnp.asarray(r), hp["cutoff"], hp["gnn_env_start"]))
    half = 0.5 * hp.get("edge_lowr", 0.0)
    if half > 0:
        x = np.clip((r - half) / half, 0, 1)
        env = env * x * x * (3 - 2 * x)
    base = A * env / r
    return np.stack([base, -base, base])


# ── data helpers ────────────────────────────────────────────────────────────

def load_seed(data_dir, s):
    return np.load(os.path.join(data_dir, f"seed_{s}", "frames.npz"))


def frame(d, k):
    a, b = d["off"][k], d["off"][k + 1]
    return d["pos"][a:b].astype(np.float64), d["q"][a:b], d["vel"][a:b], d["w"][a:b]


# ── simulation core ─────────────────────────────────────────────────────────

def annihilate(pos, q, L, r_a):
    """Indices removed: opposite-charge pairs below r_a, closest first."""
    if len(pos) < 2:
        return np.zeros(0, int)
    tr = cKDTree(wrap(pos.copy(), L), boxsize=L)
    pairs = tr.query_pairs(r_a, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(0, int)
    pairs = pairs[q[pairs[:, 0]] != q[pairs[:, 1]]]
    if len(pairs) == 0:
        return np.zeros(0, int)
    d = np.linalg.norm(min_image(pos[pairs[:, 0]] - pos[pairs[:, 1]], L), axis=1)
    used = set()
    out = []
    for i in np.argsort(d):
        a, b = int(pairs[i, 0]), int(pairs[i, 1])
        if a in used or b in used:
            continue
        used.update((a, b))
        out += [a, b]
    return np.asarray(out, int)


def nn_dist(pos, L):
    if len(pos) < 2:
        return np.full(len(pos), np.inf)
    p = wrap(pos.copy(), L)
    d, _ = cKDTree(p, boxsize=L).query(p, k=2)
    return d[:, 1]


def run_coarsen(vel, pos0, q0, L, t_start, t_out, D_d, r_a, rng, h_frac=0.01,
                cfl=0.1, h_min=0.25, snap_times=(), log_every=2000, tag=""):
    pos, q = pos0.copy(), q0.copy()
    types = (q == -1).astype(np.int32)
    t = float(t_start)
    counts = np.zeros((len(t_out), 2), np.int64)
    snaps = {}
    j = 0
    steps, wall = 0, time.time()
    snap_times = list(snap_times)
    while j < len(t_out):
        while j < len(t_out) and t_out[j] <= t + 1e-9:
            counts[j] = ((q == 1).sum(), (q == -1).sum())
            j += 1
        while snap_times and snap_times[0] <= t + 1e-9:
            snaps[f"snap_{int(snap_times.pop(0))}"] = np.concatenate(
                [pos, q[:, None].astype(np.float64)], axis=1)
        if j >= len(t_out):
            break
        if len(q) < 2:
            counts[j:] = ((q == 1).sum(), (q == -1).sum())
            break
        v = vel(pos, types)
        speed = np.linalg.norm(v, axis=1)
        h_cfl = cfl * np.min(nn_dist(pos, L) / np.maximum(speed, 1e-12))
        h = max(h_min, min(h_frac * t, h_cfl))
        h = min(h, max(h_min, t_out[j] - t))
        step = v * h
        if D_d > 0:
            step = step + np.sqrt(2.0 * D_d * h) * rng.standard_normal(pos.shape)
        pos = wrap(pos + step, L)
        dead = annihilate(pos, q, L, r_a)
        if len(dead):
            keep = np.ones(len(q), bool)
            keep[dead] = False
            pos, q, types = pos[keep], q[keep], types[keep]
        t += h
        steps += 1
        if steps % log_every == 0:
            print(f"    {tag} t={t:9.1f} N={len(q):6d} h={h:.2f} "
                  f"[{time.time() - wall:.0f}s, {steps} steps]", flush=True)
    return counts, snaps, steps


def run_pair(vel, L, D0, t_max, D_d, r_a, rng, cfl=0.1, h_min=0.05, h_max=50.0):
    pos = np.array([[L / 2 + D0 / 2, L / 2], [L / 2 - D0 / 2, L / 2]])
    types = np.array([0, 1], np.int32)
    t, rec = 0.0, []
    while t < t_max:
        D = float(np.linalg.norm(min_image(pos[0] - pos[1], L)))
        rec.append((t, D))
        if D < r_a:
            break
        v = vel(pos, types)
        speed = np.linalg.norm(v, axis=1).max()
        h = float(np.clip(cfl * D / max(speed, 1e-12), h_min, h_max))
        step = v * h
        if D_d > 0:
            step = step + np.sqrt(2.0 * D_d * h) * rng.standard_normal(pos.shape)
        pos = wrap(pos + step, L)
        t += h
    rec = np.asarray(rec)
    N0 = float(rec[-1, 0]) if rec[-1, 1] < r_a else np.nan
    return rec, N0


# ── subcommands ─────────────────────────────────────────────────────────────

def cmd_prep(args):
    data = args.data_dir
    gv = GNNVel(args.train_root, args.L)
    hp = gv.hp
    out = dict(train_root=args.train_root, replicas=gv.paths, val_seeds=args.val_seeds)

    # 1. r_a from the validation (and training-time) annihilation statistics
    seps = np.concatenate([load_seed(data, s)["last_sep"] for s in args.val_seeds])
    out["r_a"] = float(np.median(seps)) if len(seps) else 1.0
    out["r_a_n"] = int(len(seps))

    # 2. residual variance vs delta -> D_d; Coulomb design for A
    res_by_delta, num_A, den_A = {}, 0.0, 0.0
    r_grid = np.exp(np.linspace(np.log(0.5), np.log(hp["cutoff"]), 400))
    unit_c = TableVel(r_grid, coulomb_tables(r_grid, hp, 1.0), hp, args.L)
    for s in args.val_seeds:
        d = load_seed(data, s)
        t, delta = d["t"], d["delta"]
        for k in range(len(t) - 1):
            if t[k] < 250 or t[k] > 1e5:
                continue
            pos, q, v_t, w = frame(d, k)
            if "lag" in d.files:          # v2 data: fits use the delta_k targets only
                w = w * (d["lag"][d["off"][k]:d["off"][k + 1]] == delta[k])
            if not (w > 0).any() or len(pos) > SIM_BUCKETS[-1]:
                continue
            types = (q == -1).astype(np.int32)
            v_p = gv(pos, types)
            r = (v_t - v_p)[w > 0] * delta[k]
            res_by_delta.setdefault(int(delta[k]), []).append(r)
            if 1e3 <= t[k] <= 1e4:
                u = unit_c(pos, types)[w > 0]
                ww = delta[k]
                num_A += ww * float((v_t[w > 0] * u).sum())
                den_A += ww * float((u * u).sum())
    dl, var = [], []
    for dk in sorted(res_by_delta):
        r = np.concatenate(res_by_delta[dk])
        if len(r) >= 50:
            dl.append(dk)
            var.append(float(np.mean(r ** 2) / 2.0))     # per axis
    dl, var = np.asarray(dl, float), np.asarray(var)
    slope, icpt = np.polyfit(dl, var, 1)
    out["D_d"] = float(slope / 2.0)
    out["sigma_det_eff"] = float(np.sqrt(max(icpt, 0.0) / 2.0))
    out["resid_var_vs_delta"] = dict(delta=dl.tolist(), var_per_axis=var.tolist())
    out["coulomb_A"] = float(num_A / den_A)

    # 3. isolated-pair tables of the GNN (box L, pair at the centre)
    raw = np.zeros((4, len(r_grid)))
    trans = np.zeros((4, len(r_grid)))
    per_rep = np.zeros((gv.R, 4, len(r_grid)))
    c = args.L / 2
    for ci, (ti, tj) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        for ir, r in enumerate(r_grid):
            pos = np.array([[c, c], [c + r, c]])
            v = gv.per_replica(pos, np.array([ti, tj], np.int32))
            per_rep[:, ci, ir] = -v[:, 0, 0]  # receiver 0, partner on +x: -v_x = repulsion
            raw[ci, ir] = -v[:, 0, 0].mean()
            trans[ci, ir] = v[:, 0, 1].mean()
    # +- and -+ are one class in the table law (charge-flip symmetric)
    tabs = np.stack([raw[0], 0.5 * (raw[1] + raw[2]), raw[3]])
    np.savez(os.path.join(args.sim_dir, "pair_tables.npz"), r=r_grid, gnn=tabs,
             gnn_raw=raw, gnn_transverse=trans, gnn_per_replica=per_rep,
             coulomb=coulomb_tables(r_grid, hp, out["coulomb_A"]))
    out["pair_table_classes"] = ["++", "+-", "--"]
    out["pair_table_raw_classes"] = ["++", "+-", "-+", "--"]
    with open(os.path.join(args.sim_dir, "prep.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "resid_var_vs_delta"}, indent=2))


def make_vel(arm, args, box):
    if arm in ("gnn", "gnn_nonoise"):
        return GNNVel(args.train_root, box, replica=args.replica)
    tb = np.load(os.path.join(args.sim_dir, "pair_tables.npz"))
    hp = pickle.load(open(sorted(glob.glob(os.path.join(
        args.train_root, "replica_*", "yurke_gnn.pkl")))[0], "rb"))["hyperparameters"]
    if arm == "gnn_pairtable":
        return TableVel(tb["r"], tb["gnn"], hp, box)
    if arm == "coulomb_const":
        return TableVel(tb["r"], tb["coulomb"], hp, box)
    raise ValueError(arm)


def cmd_coarsen(args):
    prep = json.load(open(os.path.join(args.sim_dir, "prep.json")))
    r_a = prep["r_a"] * args.r_a_scale
    D_d = 0.0 if args.arm == "gnn_nonoise" else prep["D_d"]
    vel = make_vel(args.arm, args, args.L)
    name = args.arm + (f"_ra{args.r_a_scale:g}" if args.r_a_scale != 1.0 else "")
    if args.replica is not None:
        name += f"_rep{args.replica}"
    out_dir = os.path.join(args.sim_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    for s in args.seeds:
        d = load_seed(args.data_dir, s)
        t = d["t"]
        k0 = int(np.argmin(np.abs(t - args.t_start)))
        pos0, q0, _, _ = frame(d, k0)
        t_out = t[k0:][t[k0:] <= args.t_end].astype(float)
        rng = np.random.default_rng(1000 + s)
        wall = time.time()
        counts, snaps, steps = run_coarsen(
            vel, pos0, q0, args.L, float(t[k0]), t_out, D_d, r_a, rng,
            snap_times=args.snap_times, tag=f"{name} seed {s}")
        np.savez(os.path.join(out_dir, f"seed_{s}.npz"), t=t_out,
                 n_plus=counts[:, 0], n_minus=counts[:, 1], t_start=float(t[k0]),
                 D_d=D_d, r_a=r_a, steps=steps, **snaps)
        print(f"  {name} seed {s}: N {len(q0)} -> {counts[-1].sum()} at t={t_out[-1]:.0f} "
              f"({steps} steps, {time.time() - wall:.0f}s)", flush=True)


def cmd_pair(args):
    prep = json.load(open(os.path.join(args.sim_dir, "prep.json")))
    r_a = prep["r_a"] * args.r_a_scale
    D_d = 0.0 if args.arm == "gnn_nonoise" else prep["D_d"]
    vel = make_vel(args.arm, args, args.L)
    out_dir = os.path.join(args.sim_dir, f"pair_{args.arm}"
                           + (f"_rep{args.replica}" if args.replica is not None else ""))
    os.makedirs(out_dir, exist_ok=True)
    n_runs = 1 if D_d == 0 else args.n_runs
    for i in range(n_runs):
        rng = np.random.default_rng(5000 + i)
        rec, N0 = run_pair(vel, args.L, args.D0, args.t_max, D_d, r_a, rng)
        np.savez(os.path.join(out_dir, f"run_{i}.npz"), t=rec[:, 0], D=rec[:, 1],
                 N0=N0, D0=args.D0, L=args.L, r_a=r_a, D_d=D_d)
        print(f"  pair {args.arm} run {i}: D0={args.D0} annihilated at N0={N0:.0f} "
              f"({len(rec)} steps)", flush=True)


def cmd_selftest(args):
    """Tiled vs single-graph evaluation on a real frame (forced small tiles)."""
    gv = GNNVel(args.train_root, args.L)
    d = load_seed(args.data_dir, args.val_seeds[0])
    k0 = int(np.argmin(np.abs(np.diff(d["off"]) - 3000)))
    pos, q, _, _ = frame(d, k0)
    ty = (q == -1).astype(np.int32)
    full = gv(pos, ty)
    for tn in (1500, 800):
        til = gv(pos, ty, tile_n=tn)
        rel = np.abs(til - full).max() / np.abs(full).max()
        print(f"selftest: t={d['t'][k0]} N={len(pos)} tile_n={tn}: max|tiled-full|/max|full| "
              f"= {rel:.2e}", flush=True)
        if rel > 1e-3:
            raise SystemExit("tiled evaluation is not exact")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["prep", "coarsen", "pair", "selftest"])
    p.add_argument("--arm", default="gnn",
                   choices=["gnn", "gnn_nonoise", "gnn_pairtable", "coulomb_const"])
    p.add_argument("--train_root", default="scratch/xy_yurke/train")
    p.add_argument("--data_dir", default="scratch/xy_yurke/data/coarsen_L1024")
    p.add_argument("--sim_dir", default="scratch/xy_yurke/sims")
    p.add_argument("--val_seeds", type=int, nargs="+", default=[32, 33, 34, 35])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)))
    p.add_argument("--L", type=int, default=1024)
    p.add_argument("--t_start", type=float, default=100.0)
    p.add_argument("--t_end", type=float, default=1.0e5)
    p.add_argument("--r_a_scale", type=float, default=1.0)
    p.add_argument("--replica", type=int, default=None,
                   help="gnn arms: use this replica only (spread checks)")
    p.add_argument("--snap_times", type=float, nargs="*", default=[1e3, 1e4, 1e5])
    p.add_argument("--D0", type=float, default=100.0)
    p.add_argument("--n_runs", type=int, default=20)
    p.add_argument("--t_max", type=float, default=2.0e6)
    args = p.parse_args()
    os.makedirs(args.sim_dir, exist_ok=True)
    dict(prep=cmd_prep, coarsen=cmd_coarsen, pair=cmd_pair,
         selftest=cmd_selftest)[args.cmd](args)


if __name__ == "__main__":
    main()
