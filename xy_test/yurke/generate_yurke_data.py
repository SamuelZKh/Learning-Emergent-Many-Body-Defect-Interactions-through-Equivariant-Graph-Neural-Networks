# =============================================================================
# xy_test/yurke/generate_yurke_data.py
#
# Pipeline stage : 9 XY model
# Paper use      : XY data: quenches on the 1024^2 lattice and isolated pairs
# Run by         : slurm/submit_job_yurke_datagen.slurm,
#                  slurm/submit_job_yurke_sim.slurm,
#                  slurm/submit_ypw_datagen.slurm, slurm/submit_ypw_t2e5.slurm
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Ground-truth field runs of the Yurke et al. (1993) XY model.

Modes (run on a compute node; see submit_job_yurke_datagen.slurm):

  coarsen  random-phase quench, L x L, frames log-spaced to --t_max
           -> <out>/seed_<s>/frames.npz + meta.json
           frames.npz: t, delta (iterations), counts (cooled winding / raw
           charged plaquettes / paper Eq. 18), long-format detections
           (off, pos, q, tid) and velocity targets (vel, w), plus the
           last-seen separation of annihilating pairs (last_sep).
           --lag_ladder (v2): vel/w are the lagged targets, with the
           per-defect lag (lag) and the v1 targets kept as vel_main/w_main.
  pair     isolated +1/-1 pair at separation 2a, run to annihilation
           -> <out>/seed_<s>/pair.npz (t, D, n_plus, n_minus, N0)
  qc       detection checks for the smoke run: count vs cooling steps,
           sub-pixel fractional positions, displacement variance vs lag
           (detector noise and defect diffusivity) -> <out>/qc_seed_<s>.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))            # xy_test/ (jax_env, xy_sim)
import jax_env                                          # noqa: E402

jax_env.configure()
import jax                                              # noqa: E402

import yurke_field as F                                 # noqa: E402
import yurke_tracks as TR                               # noqa: E402

jax_env.report()


def detect_at(theta, cool, t, args):
    th_c = cool(theta, F.n_cool_for(int(t), args.n_cool))
    det = F.detect(theta, th_c)
    det["n_energy"] = int(F.energy_count(theta))
    return det


def run_coarsen(seed, args, advance, cool):
    L = args.L
    theta = F.random_theta(L, seed)
    key = jax.random.PRNGKey(seed + 100_003)
    ts = F.frame_schedule(args.t0, args.t_max, args.frac, args.d_min)
    track_from = int(np.searchsorted(ts, args.track_from_t))
    frames, counts, comps, lags = [], [], [], []
    n_comp = 0
    t_cur, t_wall = 0, time.time()
    for k, tk in enumerate(ts):
        theta, key = advance(theta, key, int(tk - t_cur))
        t_cur = int(tk)
        det = detect_at(theta, cool, tk, args)
        frames.append(dict(pos=det["pos"], q=det["q"]))
        counts.append((len(det["q"]), det["n_raw"], det["n_energy"],
                       int((det["q"] == 1).sum()), int((det["q"] == -1).sum()),
                       det["n_multi"]))
        dk = int(ts[k + 1] - tk) if k < len(ts) - 1 else 0
        comp, lag_k = {}, np.full(len(det["q"]), dk, np.int64)
        if args.lag_ladder and track_from <= k < len(ts) - 1 and len(det["q"]):
            # v2: short-lag detections for the defects whose lag (chosen from
            # this configuration only) is below delta_k
            lag_k = TR.choose_lags(det["pos"], L, dk, args.lag_a, args.lag_min)
            for lg in sorted(set(lag_k[lag_k < dk].tolist())):
                theta, key = advance(theta, key, int(tk + lg - t_cur))
                t_cur = int(tk + lg)
                c = detect_at(theta, cool, t_cur, args)
                comp[int(lg)] = dict(pos=c["pos"], q=c["q"])
                n_comp += 1
        comps.append(comp)
        lags.append(lag_k)
        if k % 40 == 0 or k == len(ts) - 1:
            print(f"    seed {seed} t={tk:7d} ({k + 1}/{len(ts)}): "
                  f"{len(det['q'])} defects (raw plaq {det['n_raw']}, "
                  f"Eq.18 {det['n_energy']}), {n_comp} short-lag detections  "
                  f"[{time.time() - t_wall:.0f}s]", flush=True)
    counts = np.asarray(counts, np.int64)
    tids, tstats = TR.track(frames, L, track_from=track_from)
    vel, w, last_sep = TR.targets(frames, tids, ts, L, track_from=track_from)
    extra = {}
    if args.lag_ladder:
        vel_l, w_l, kind, lstats = TR.targets_lagged(frames, comps, lags, tids, ts, L,
                                               track_from=track_from)
        tstats.update(lstats, n_short_lag_detections=int(n_comp))
        main = TR.pack(frames, tids, vel, w)
        extra = dict(vel_main=main["vel"], w_main=main["w"],
                     lag=np.concatenate(lags).astype(np.int32),
                     kind=np.concatenate(kind).astype(np.int8))
        vel, w = vel_l, w_l
    packed = TR.pack(frames, tids, vel, w)
    packed.update(extra)
    delta = np.zeros(len(ts), np.int64)
    delta[:-1] = np.diff(ts)
    out = os.path.join(args.out_dir, f"seed_{seed}")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(
        os.path.join(out, "frames.npz"), t=ts, delta=delta,
        count_cool=counts[:, 0], count_raw=counts[:, 1], count_energy=counts[:, 2],
        n_plus=counts[:, 3], n_minus=counts[:, 4], n_multi=counts[:, 5],
        track_from=track_from, last_sep=last_sep, **packed)
    meta = dict(seed=int(seed), L=int(L), dt=args.dt, c_L=args.c_L,
                n_cool=args.n_cool, t0=args.t0, t_max=args.t_max, frac=args.frac,
                d_min=args.d_min, track_from_t=args.track_from_t,
                lag_ladder=bool(args.lag_ladder), lag_a=args.lag_a, lag_min=args.lag_min,
                n_frames=int(len(ts)), n_detections=int(packed["off"][-1]),
                n_targets=int((packed["w"] > 0).sum()),
                last_sep_median=(float(np.median(last_sep)) if len(last_sep) else None),
                last_sep_n=int(len(last_sep)),
                count_first=int(counts[0, 0]), count_last=int(counts[-1, 0]),
                max_charge_imbalance=int(np.abs(counts[:, 3] - counts[:, 4]).max()),
                wall_s=float(time.time() - t_wall), **tstats)
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"  seed {seed}: {meta['count_first']} -> {meta['count_last']} defects, "
          f"{meta['n_targets']} targets, ambiguous links {tstats['ambiguous_frac']:.2e}, "
          f"median last-seen annihilation separation {meta['last_sep_median']}, "
          f"{meta['wall_s']:.0f}s", flush=True)
    return meta


def run_pair(seed, args, advance, cool):
    L, a = args.L, args.a
    theta = F.pair_theta(L, a)
    key = jax.random.PRNGKey(seed + 200_003)
    t_cur = 0
    rec = []
    p_prev = m_prev = None
    zero_run = 0
    t_wall = time.time()
    D = 2.0 * a
    while t_cur < args.t_max:
        step = 50 if D > 20 else (10 if D > 8 else 2)
        theta, key = advance(theta, key, step)
        t_cur += step
        det = detect_at(theta, cool, max(t_cur, 1000), args)   # full n_cool
        pos, q = det["pos"], det["q"]
        P, M = pos[q == 1], pos[q == -1]
        if len(P) == 0 and len(M) == 0:
            zero_run += 1
            rec.append((t_cur, np.nan, 0, 0))
            if zero_run >= 3:
                break
            continue
        zero_run = 0
        if len(P) and len(M):
            ref_p = p_prev if p_prev is not None else np.array([L / 2 + a, L / 2])
            ref_m = m_prev if m_prev is not None else np.array([L / 2 - a, L / 2])
            ip = np.argmin(np.linalg.norm(TR.min_image(P - ref_p, L), axis=1))
            im = np.argmin(np.linalg.norm(TR.min_image(M - ref_m, L), axis=1))
            p_prev, m_prev = P[ip], M[im]
            D = float(np.linalg.norm(TR.min_image(p_prev - m_prev, L)))
            rec.append((t_cur, D, len(P), len(M)))
        else:
            rec.append((t_cur, np.nan, len(P), len(M)))
    rec = np.asarray(rec, dtype=np.float64)
    gone = np.where((rec[:, 2] == 0) & (rec[:, 3] == 0))[0]
    N0 = float(rec[gone[0], 0]) if len(gone) else np.nan
    out = os.path.join(args.out_dir, f"seed_{seed}")
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "pair.npz"), t=rec[:, 0], D=rec[:, 1],
             n_plus=rec[:, 2], n_minus=rec[:, 3], N0=N0, a=a, L=L)
    print(f"  pair seed {seed}: 2a={2 * a}, annihilated at N0={N0:.0f} "
          f"({len(rec)} frames, {time.time() - t_wall:.0f}s)", flush=True)
    return dict(seed=int(seed), N0=N0, n_frames=int(len(rec)))


def run_qc(seed, args, advance, cool):
    """Detection checks at a few times of one quench."""
    L = args.L
    theta = F.random_theta(L, seed)
    key = jax.random.PRNGKey(seed + 100_003)
    t_cur = 0
    out = dict(seed=int(seed), L=int(L), times={})
    for tq in args.qc_times:
        theta, key = advance(theta, key, int(tq - t_cur))
        t_cur = int(tq)
        res = {}
        # count vs cooling steps (plateau = thermal pairs removed, real kept)
        res["count_vs_ncool"] = {}
        for nc in (0, 2, 5, 10, 20, 50):
            det = F.detect(theta, cool(theta, nc) if nc else theta, subpixel=False)
            res["count_vs_ncool"][str(nc)] = int(len(det["q"]))
        res["count_energy"] = int(F.energy_count(theta))
        # sub-pixel fractional positions: raw-field refinement vs cooled-field
        det_raw = F.detect(theta, cool(theta, args.n_cool))
        th_c = cool(theta, args.n_cool)
        det_cool = F.detect(th_c, th_c)
        hist = {}
        for name, d in (("raw_refined", det_raw), ("cooled_refined", det_cool)):
            frac = np.mod(d["pos"], 1.0).ravel()
            h, _ = np.histogram(frac, bins=10, range=(0, 1))
            hist[name] = dict(hist=h.tolist(),
                              peak_over_mean=float(h.max() / max(h.mean(), 1e-9)))
        res["subpixel_frac_hist"] = hist
        # displacement variance vs lag (no drift subtraction: lags are short)
        lags = [1, 2, 4, 8, 16, 32, 64]
        th0, key0 = theta, key
        base = det_raw
        var = {}
        t_l = 0
        th_l, key_l = th0, key0
        for lag in lags:
            th_l, key_l = advance(th_l, key_l, lag - t_l)
            t_l = lag
            d1 = F.detect(th_l, cool(th_l, args.n_cool))
            disps = []
            for q in (1, -1):
                ip = np.where(base["q"] == q)[0]
                ic = np.where(d1["q"] == q)[0]
                a, b, _ = TR.link(base["pos"][ip], d1["pos"][ic], L, 2.0)
                disps.append(TR.min_image(d1["pos"][ic[b]] - base["pos"][ip[a]], L))
            dd = np.concatenate(disps)
            var[str(lag)] = float(np.mean(dd ** 2) / 2.0) if len(dd) else None
        res["disp_var_per_axis_vs_lag"] = var
        lv = np.array([lag for lag in lags if var[str(lag)] is not None], float)
        vv = np.array([var[str(int(lag))] for lag in lv])
        if len(lv) >= 3:
            slope, icpt = np.polyfit(lv, vv, 1)
            res["D_d_per_iter"] = float(slope / 2.0)
            res["sigma_det"] = float(np.sqrt(max(icpt, 0.0) / 2.0))
        out["times"][str(tq)] = res
        print(f"  qc t={tq}: {json.dumps(res)}", flush=True)
    with open(os.path.join(args.out_dir, f"qc_seed_{seed}.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["coarsen", "pair", "qc"], default="coarsen")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--L", type=int, default=1024)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--c_L", type=float, default=2.0)
    p.add_argument("--n_cool", type=int, default=2,
                   help="noiseless steps on the detection copy (capped at t/10)")
    p.add_argument("--t0", type=int, default=10)
    p.add_argument("--t_max", type=int, default=100_000)
    p.add_argument("--frac", type=float, default=0.02,
                   help="frame interval = max(d_min, frac * t)")
    p.add_argument("--d_min", type=int, default=2)
    p.add_argument("--track_from_t", type=int, default=80)
    p.add_argument("--lag_ladder", action="store_true",
                   help="v2 targets: per-defect lag chosen from the configuration, "
                        "short-lag detections, contact targets (yurke_tracks.targets_lagged)")
    p.add_argument("--lag_a", type=float, default=0.25, help="lag <= max(lag_min, a d_nn^2)")
    p.add_argument("--lag_min", type=int, default=2)
    p.add_argument("--a", type=float, default=100.0, help="pair mode: half separation")
    p.add_argument("--qc_times", type=int, nargs="+", default=[100, 1000, 10000])
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    advance = F.make_advance(dt=args.dt, c_L=args.c_L)
    cool = F.make_cool(dt=args.dt)
    fn = dict(coarsen=run_coarsen, pair=run_pair, qc=run_qc)[args.mode]
    print(f"Yurke XY datagen: mode={args.mode} L={args.L} dt={args.dt} c_L={args.c_L} "
          f"seeds={args.seeds} -> {args.out_dir}", flush=True)
    for s in args.seeds:
        fn(s, args, advance, cool)


if __name__ == "__main__":
    main()
