"""
SCI-1 v9: why is the onboard log's detection rate low for 87-degree cameras (front or ring)?

Same encounters (A corners, uniform worker arrival, measured recognition ramps), only the
camera set changes: horizontal FOV, vertical FOV, mounting height, number of cameras.
Per configuration: true close-call rate p, detection rate d = P(logged | close call), and
at the first close-call step the centre distance and bearing of the worker.

Finding (2026-11-28): close calls happen ~0.54 m ahead (bearing median 21-27 deg), where
a 0.5 m high camera with a 58-degree vertical FOV sees only ~35% of a 1.7 m body;
with a 90-degree vertical FOV d rises from 0.49 to 0.85 for the ring of four 87-degree
cameras. Mounting the ring at 1.0 m does not help. Side cameras lower p, not d.

    PYTHONPATH=learning python -m sci1.fov_check --n 20000
"""

import argparse
import dataclasses

import numpy as np

from .corner_pass import CAMERA_CONFIGS, CornerScenario, simulate
from .corner_patrol import VARIANTS
from .corner_route import A_FACTORS
from .two_stage import STEPS, build_actions, free_seconds, sim_action

CAMS = {
    'front87 (v58)': CAMERA_CONFIGS['front_87_h0.5'],
    'front120 (v90)': CAMERA_CONFIGS['front_120_h0.5'],
    'ring4 87 (v58)': CAMERA_CONFIGS['ring4_87_h0.5'],
    'ring4 87 v90': tuple((h, 87.0, 90.0, 0.5) for h in (0.0, 90.0, 180.0, 270.0)),
    'ring4 87 h1.0': CAMERA_CONFIGS['ring4_87_h1.0'],
}


def check(cam, policy, n, seed, collide=False):
    acts = {x[0]: x for x in build_actions(pause=False)}
    accel = CornerScenario().robot_accel
    act = acts[policy]
    scn = CornerScenario(cameras=cam, steps=STEPS, collide=collide, **A_FACTORS['late'], **VARIANTS['gz+extrap'])
    scn = dataclasses.replace(scn, person_lag=(0.0, max(0.0, free_seconds(act, accel) - free_seconds(acts['go'], accel))))
    o = simulate(scn, sim_action(scn, act), n, seed, trajectories=True)
    e = o['encounter']
    y, lg = o['near_moving'] & e, o['near_moving_logged'] & e
    haz = (o['gap'] <= scn.near_gap) & (o['speed'] > 0.05)
    idx = np.flatnonzero(y)
    k = haz[idx].argmax(1)
    rel = o['person'][idx, k] - o['robot'][idx, k]
    brg = np.degrees(np.abs((np.arctan2(rel[:, 1], rel[:, 0]) - o['heading'][idx, k] + np.pi) % (2 * np.pi) - np.pi))
    return dict(p=float(y.mean()), d=float(lg.sum() / max(y.sum(), 1)),
                dist_median=float(np.median(np.linalg.norm(rel, axis=1))) if len(idx) else float('nan'),
                bearing_median=float(np.median(brg)) if len(idx) else float('nan'),
                share_outside_front=float(np.mean(brg > 43.5)) if len(idx) else float('nan'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=8100011)
    a = ap.parse_args(argv)
    for pol in ('crawl>go@0', 'go'):
        for name, cam in CAMS.items():
            r = check(cam, pol, a.n, a.seed)
            print(f"{pol:11s} {name:15s} p {100 * r['p']:5.2f}%  d {r['d']:.2f} | at close call: distance {r['dist_median']:.2f} m, "
                  f"bearing {r['bearing_median']:3.0f} deg, outside +-43.5 deg {r['share_outside_front']:.2f}")


if __name__ == '__main__':
    main()
