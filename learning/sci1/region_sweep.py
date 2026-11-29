"""
SCI-1 v9 step 1.2/1.3: where does the onboard log lead the deployment decision astray?

Simulation (corrected model, step 1.1): collisions stop both parties; workers emerge from
the side leg with arrival lag U(0, L) the same for every action (per-pass Poisson
arrivals, L = 16 s covers every arrival that can meet the robot in the corner zone);
only close calls with the robot in the corner zone (arc -3 m ... +1.5 m from the start
of the turn) count, so head-on meetings on straight legs are excluded.

Grid: corridor width x worker reaction distance (multiplier on the inattentive range;
A corners 0.45-0.9 m, B corners 0.6-1.2 m at x1) x camera (horizontal FOV 87/120,
vertical FOV 58/90, height 0.5 m; recognition ramps measured in Gazebo for 87/120).
Per configuration and corner type: per-arrival close-call rate h (true) and h_L (log)
for all 16 actions (4 single + 12 two-stage).

Decision (population level, uniform routes = one action at every corner, 160 corners,
World2 exposure): annual risk R(a) = c * sum_k E0_k h_type(k)(a), c = L / (6 + T_go)
(same arrival intensity as the old exposure model). For N test encounters the verified
test passes with pi_V(a), the log test with pi_L(a). The verified decision picks the
action with the least expected time incl. fallback under pi_V; the log decision the one
under pi_L (what a log-only engineer would pick). Reported: whether any uniform route
meets the budget, the log pick, its true risk, the log pipeline's false-certification
probability (pi_L if R > F), expected daily times and their difference.

    PYTHONPATH=learning python -m sci1.region_sweep --jobs 6
"""

import argparse
import dataclasses
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .certify_route import binom_cdf, single_route_threshold
from .corner_pass import CornerScenario, simulate
from .corner_patrol import GZ_RAMPS, VARIANTS, platform
from .corner_route import A_FACTORS, B_TRUTH, STOP_SECONDS, TYPES
from .two_stage import F, STEPS, WINDOW, build_actions, free_seconds, sim_action

OUT = os.path.expanduser('~/sci1_runs/region_sweep')
LAG = 16.0
ZONE = (-3.0, 1.5)
WIDTHS = (1.0, 1.34)
REACT = (1.0, 1.5, 2.0, 2.8)
CAMS = ((87.0, 58.0), (87.0, 90.0), (120.0, 58.0), (120.0, 90.0))
BEH = {'A': A_FACTORS['late'], 'B': B_TRUTH}


def scenario(width, react, cam, t):
    beh = dict(BEH[t])
    lo, hi = beh.get('react_range_inattentive', CornerScenario().react_range_inattentive)
    beh['react_range_inattentive'] = (lo * react, hi * react)
    hfov, vfov = cam
    return CornerScenario(cameras=((0.0, hfov, vfov, 0.5),), steps=STEPS, width=width, collide=True,
                          person_lag=(0.0, LAG), **beh, **VARIANTS['gz+extrap'])


def run_task(args):
    width, react, cam, n, seed = args
    path = f'{OUT}/raw/w{width}_r{react}_h{cam[0]:g}v{cam[1]:g}_{n}_{seed}.npz'
    if os.path.exists(path):
        return path
    acts = build_actions(pause=False)
    Y = np.zeros((len(TYPES), len(acts)), int)
    L = np.zeros_like(Y)
    Lfalse = np.zeros_like(Y)
    for i, t in enumerate(TYPES):
        scn = scenario(width, react, cam, t)
        for j, act in enumerate(acts):
            o = simulate(scn, sim_action(scn, act), n, seed + 7919 * i)   # same seed for all actions
            arc = o['near_moving_arc']
            z = np.isfinite(arc) & (arc >= ZONE[0]) & (arc <= ZONE[1])
            Y[i, j] = z.sum()
            L[i, j] = (z & o['near_moving_logged']).sum()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, Y=Y, L=L, n=n)
    return path


def decide(h, hL, T, E0, ctype, N, fb_t):
    """Uniform routes: h, hL (types x actions) per-arrival rates; returns the decision summary."""
    A = h.shape[1]
    c = LAG / (WINDOW + T[0])
    Wt = np.array([E0[ctype == i].sum() for i in range(len(TYPES))]) * c   # arrivals / year per type
    R = Wt @ h
    RL = Wt @ hL
    thr = single_route_threshold(N, Wt.sum(), F, 0.05)
    piV = np.array([binom_cdf(thr, N, R[a] / Wt.sum()) if thr >= 0 else 0.0 for a in range(A)])
    piL = np.array([binom_cdf(thr, N, RL[a] / Wt.sum()) if thr >= 0 else 0.0 for a in range(A)])
    Tday = T * len(ctype)
    etV = piV * Tday + (1 - piV) * fb_t
    etL_belief = piL * Tday + (1 - piL) * fb_t
    aV, aL = int(np.argmin(etV)), int(np.argmin(etL_belief))
    false_cert = float(piL[aL]) if R[aL] > F else 0.0
    return dict(threshold=int(thr), min_risk=float(R.min()), feasible=bool(R.min() <= F),
                verified_action=aV, verified_risk=float(R[aV]), verified_pass=float(piV[aV]),
                verified_time=float(etV[aV]),
                log_action=aL, log_risk=float(R[aL]), log_risk_seen=float(RL[aL]), log_pass=float(piL[aL]),
                log_time=float(piL[aL] * Tday[aL] + (1 - piL[aL]) * fb_t),
                log_false_cert=false_cert,
                log_only_given_route=float(max(piL[aL] - piV[aL], 0.0)),
                delta_T=float(etV[aV] - (piL[aL] * Tday[aL] + (1 - piL[aL]) * fb_t)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=8200011)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--N', type=int, nargs='*', default=[1000, 3000])
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    grid = list(itertools.product(WIDTHS, REACT, CAMS))
    tasks = [(w, r, c, a.n, a.seed) for w, r, c in grid]
    with Pool(a.jobs) as p:
        paths = p.map(run_task, tasks, chunksize=1)
    print(f'simulated {len(tasks)} configurations ({time.time() - t0:.0f}s)', flush=True)
    acts = build_actions(pause=False)
    names = [x[0] for x in acts]
    T = np.array([free_seconds(x, CornerScenario().robot_accel) for x in acts])
    E0 = platform(160, 0.006, 0.8, 7)
    ctype = (np.random.default_rng(8).random(160) >= 0.35).astype(int)
    fb_t = 160 * STOP_SECONDS
    rows = []
    for (w, r, c), path in zip(grid, paths):
        z = np.load(path)
        h, hL, n = z['Y'] / z['n'], z['L'] / z['n'], int(z['n'])
        row = dict(width=w, react=r, hfov=c[0], vfov=c[1], n=n,
                   hazards={t: z['Y'][i].tolist() for i, t in enumerate(TYPES)},
                   logged={t: z['L'][i].tolist() for i, t in enumerate(TYPES)},
                   d_crawl_go={t: float(z['L'][i, names.index('crawl>go@0')] / max(z['Y'][i, names.index('crawl>go@0')], 1))
                               for i, t in enumerate(TYPES)})
        for N in a.N:
            dec = decide(h, hL, T, E0, ctype, N, fb_t)
            dec['verified_action'] = names[dec['verified_action']]
            dec['log_action'] = names[dec['log_action']]
            row[f'N{N}'] = dec
        rows.append(row)
        d3 = row['N3000']
        print(f"w {w:.2f} react x{r:<3g} cam {c[0]:g}/{c[1]:g}: d(crawl>go) A {row['d_crawl_go']['A']:.2f} B {row['d_crawl_go']['B']:.2f} | "
              f"min risk {d3['min_risk']:6.2f} | verified {d3['verified_action']:13s} (R {d3['verified_risk']:5.2f}, pass {d3['verified_pass']:.2f}) | "
              f"log {d3['log_action']:13s} (R {d3['log_risk']:5.2f} seen {d3['log_risk_seen']:5.2f}, pass {d3['log_pass']:.2f}) "
              f"FALSE CERT {d3['log_false_cert']:.2f} | dT {d3['delta_T']:+5.0f}s", flush=True)
    json.dump(dict(lag=LAG, zone=ZONE, rows=rows), open(f'{OUT}/region.json', 'w'), indent=1)
    print(f'wrote {OUT}/region.json ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
