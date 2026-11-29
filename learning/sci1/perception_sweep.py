"""
SCI-1 perception-quality sweep (uniform worker arrival): how does degrading the robot's
perception change (a) the true close-call rate and (b) the close-call rate in the
onboard log, for the same speed policy, and when does the log pass a uniform route
that the independent check fails?

Perception knobs (all act on online control AND on what the log records):
  recog_latency    s from image to usable detection
  confirm_frames   consecutive hits before a track is confirmed
  rate_hz          detector rate
  area_scale       multiplies the YOLO-on-Gazebo visibility ramps (lo, hi): a larger
                   part of the body must be visible before detection
  turn_blur        detection prob x (1 - blur * min(1, |omega| / 2))
Configurations: base (gz+extrap), one-at-a-time steps, and a severity ladder L1..L4.

Per (camera, config, policy): per-encounter true rate p, logged rate pL, detection
d = P(logged | true), false logs f = P(logged | not true); for the uniform route with
that policy at every corner (World2 exposure): annual true and logged risk, and at
N test encounters the probabilities that the verified test passes, the log test
passes, and the log passes while the verified test fails (multinomial over the
paired (true, log) labels of the same encounters).

    PYTHONPATH=learning python -m sci1.perception_sweep --jobs 6
"""

import argparse
import dataclasses
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .certify_route import single_route_threshold
from .corner_pass import CAMERA_CONFIGS, CornerScenario, simulate
from .corner_patrol import GZ_RAMPS
from .corner_route import A_FACTORS, B_TRUTH, TYPES
from .two_stage import F, STEPS, World2, build_actions, free_seconds, sim_action

BEH = {'A': A_FACTORS['late'], 'B': B_TRUTH}
POLICIES = ('crawl', 'crawl>go@0', 'slow>go@0', 'go')
BASE = dict(recog_latency=0.0, confirm_frames=1, rate_hz=5.0, area_scale=1.0, turn_blur=0.0)
CONFIGS = {
    'base': {},
    'lat0.1': dict(recog_latency=0.1), 'lat0.2': dict(recog_latency=0.2), 'lat0.3': dict(recog_latency=0.3),
    'conf2': dict(confirm_frames=2), 'conf3': dict(confirm_frames=3),
    'hz2.5': dict(rate_hz=2.5), 'hz10': dict(rate_hz=10.0),
    'area1.3': dict(area_scale=1.3), 'area1.6': dict(area_scale=1.6),
    'blur0.5': dict(turn_blur=0.5),
    'L1': dict(recog_latency=0.1, area_scale=1.15),
    'L2': dict(recog_latency=0.15, area_scale=1.3),
    'L3': dict(recog_latency=0.2, area_scale=1.3, confirm_frames=2, turn_blur=0.25),
    'L4': dict(recog_latency=0.3, area_scale=1.6, confirm_frames=3, turn_blur=0.5),
}
CAMERAS = ('front_120_h0.5', 'front_87_h0.5')
OUT = os.path.expanduser('~/sci1_runs/perception_sweep')


def scenario(camera, cfg, t):
    k = {**BASE, **CONFIGS[cfg]}
    ramps = tuple((h, min(lo * k['area_scale'], 0.95), min(hi * k['area_scale'], 1.0)) for h, lo, hi in GZ_RAMPS)
    return CornerScenario(cameras=CAMERA_CONFIGS[camera], steps=STEPS, cam_ramps=ramps, extrapolate=True,
                          recog_latency=k['recog_latency'], confirm_frames=k['confirm_frames'],
                          rate_hz=k['rate_hz'], turn_blur=k['turn_blur'], **BEH[t])


def run_task(args):
    camera, cfg, n, seed = args
    path = f'{OUT}/raw/{camera}_{cfg}_{n}_{seed}.npz'
    if os.path.exists(path):
        return path
    acts = {x[0]: x for x in build_actions(pause=False)}
    accel = CornerScenario().robot_accel
    T_go = free_seconds(acts['go'], accel)
    Y = np.zeros((len(TYPES), len(POLICIES), n), bool)
    L = np.zeros_like(Y)
    for i, t in enumerate(TYPES):
        base = scenario(camera, cfg, t)
        for j, pol in enumerate(POLICIES):
            act = acts[pol]
            scn = dataclasses.replace(base, person_lag=(0.0, max(0.0, free_seconds(act, accel) - T_go)))
            o = simulate(scn, sim_action(scn, act), n, seed + 7919 * i)   # same seed: CRN across configs
            e = o['encounter']
            Y[i, j] = o['near_moving'] & e
            L[i, j] = o['near_moving_logged'] & e
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, Y=Y, L=L)
    return path


def decision(w, j, cells, Ns, reps, rng):
    """cells[t] = (p11, p10, p01, p00) per encounter for type t; uniform route with action j."""
    plan = np.full(w.K, j)
    W = w.W(plan).reshape(len(TYPES), w.A)[:, j]
    wn = W / W.sum()
    c = np.einsum('t,tk->k', wn, cells)                        # (true&log, true only, log only, none)
    out = dict(risk_true=float(W @ (cells[:, 0] + cells[:, 1])), risk_log=float(W @ (cells[:, 0] + cells[:, 2])))
    for N in Ns:
        thr = single_route_threshold(N, W.sum(), F, 0.05)
        x = rng.multinomial(N, c / c.sum(), reps)
        yt, yl = x[:, 0] + x[:, 1], x[:, 0] + x[:, 2]
        pt, pl = (yt <= thr), (yl <= thr)
        out[f'N{N}'] = dict(threshold=int(thr), pass_true=float(pt.mean()), pass_log=float(pl.mean()),
                            log_pass_true_fail=float((pl & ~pt).mean()), true_pass_log_fail=float((pt & ~pl).mean()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=8100011)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--N', type=int, nargs='*', default=[1000, 3000])
    ap.add_argument('--reps', type=int, default=20000)
    ap.add_argument('--cameras', nargs='*', default=list(CAMERAS))
    ap.add_argument('--configs', nargs='*', default=list(CONFIGS))
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tasks = [(cam, cfg, a.n, a.seed) for cam in a.cameras for cfg in a.configs]
    with Pool(a.jobs) as p:
        paths = p.map(run_task, tasks, chunksize=1)
    print(f'simulated {len(tasks)} configurations ({time.time() - t0:.0f}s)', flush=True)
    acts = build_actions(pause=False)
    names = [x[0] for x in acts]
    accel = CornerScenario().robot_accel
    w = World2(acts, np.array([free_seconds(x, accel) for x in acts]), 7)
    rng = np.random.default_rng(a.seed + 1)
    res = []
    for (cam, cfg, _, _), path in zip(tasks, paths):
        z = np.load(path)
        Y, L = z['Y'], z['L']
        print(f'\n== {cam} {cfg} {CONFIGS[cfg]}')
        for j, pol in enumerate(POLICIES):
            y, l = Y[:, j], L[:, j]
            cells = np.stack([(y & l).mean(1), (y & ~l).mean(1), (~y & l).mean(1), (~y & ~l).mean(1)], 1)
            row = dict(camera=cam, config=cfg, knobs={**BASE, **CONFIGS[cfg]}, policy=pol,
                       p={t: float(y[i].mean()) for i, t in enumerate(TYPES)},
                       pL={t: float(l[i].mean()) for i, t in enumerate(TYPES)},
                       d={t: float((y[i] & l[i]).sum() / max(y[i].sum(), 1)) for i, t in enumerate(TYPES)},
                       f={t: float((~y[i] & l[i]).sum() / max((~y[i]).sum(), 1)) for i, t in enumerate(TYPES)},
                       n_true={t: int(y[i].sum()) for i, t in enumerate(TYPES)},
                       **decision(w, names.index(pol), cells, a.N, a.reps, rng))
            res.append(row)
            dec = '  '.join(f"N{N}: pass V {row[f'N{N}']['pass_true']:.2f} L {row[f'N{N}']['pass_log']:.2f} "
                            f"L-only {row[f'N{N}']['log_pass_true_fail']:.2f}" for N in a.N)
            print(f"  {pol:11s} A p {100 * row['p']['A']:5.2f} pL {100 * row['pL']['A']:5.2f} d {row['d']['A']:.2f} | "
                  f"B p {100 * row['p']['B']:5.2f} pL {100 * row['pL']['B']:5.2f} d {row['d']['B']:.2f} | "
                  f"risk V {row['risk_true']:6.1f} L {row['risk_log']:6.1f} | {dec}", flush=True)
    path = f'{OUT}/sweep.json'
    json.dump(res, open(path, 'w'), indent=1)
    print(f'wrote {path} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
