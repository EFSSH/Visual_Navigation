"""
SCI-1 v9 pilot (step 2 of the speed review): late-deceleration speed schedules.

The robot keeps 'go' until it has to brake for the corner, is down to the corner speed v2 by
d metres before the turn (braking at robot_accel), keeps v2 until c2 metres after the turn
start, then accelerates to the exit speed v3. Same zone16 truth model, same seeds as the
truth pool (common random numbers with the existing actions), same safety layer.

Reports per schedule the true close-call rate, free seconds over the timed zone, and per
configuration the best per-corner / uniform routes and the certified expected daily time
(exact test, true preselection) with the old action set and with the schedules added.

    PYTHONPATH=learning python -m sci1.speed_profile --camera front_120_h0.5
"""

import argparse
import dataclasses
import json
import os
from multiprocessing import Pool

import numpy as np

from .corner_pass import ACTION_SPEEDS, CAMERA_CONFIGS, CornerScenario, simulate
from .two_stage import F, MODES, TYPES, Eval2, World2, ZONE_AFTER, ZONE_BEFORE, build_actions, free_seconds
from .two_stage_select import BEH, CHUNK, STEPS, VARIANTS, ZONE16, candidate_set, exp_time, load_pool, rates

OUT = os.path.expanduser('~/sci1_runs/speed_profile')
DELTA = 0.05
ACC = CornerScenario().robot_accel


def schedule(d, m2, m3, c2):
    v1, v2 = ACTION_SPEEDS['go'], ACTION_SPEEDS[m2]
    c1 = d - (v1 ** 2 - v2 ** 2) / (2 * ACC)      # start braking so that v2 is reached at d
    bp = [(-np.inf, v1), (c1, v2)]
    if m3 is not None:
        bp.append((c2, ACTION_SPEEDS[m3]))
    name = f'go>{m2}@{d:g}' + (f'>{m3}@{c2:g}' if m3 else '')
    return name, {'sched': tuple(bp)}


def free_time(sched, dt=0.002):
    """Seconds over the timed zone [-ZONE_BEFORE, ZONE_AFTER] without a worker."""
    pos = np.array([b[0] for b in sched['sched'][1:]])
    caps = np.array([b[1] for b in sched['sched']])
    x, v, t = -ZONE_BEFORE - 5.0, caps[0], 0.0
    while x < ZONE_AFTER:
        tgt = caps[np.searchsorted(pos, x, side='right')]
        v += np.clip(tgt - v, -ACC * dt, ACC * dt)
        x += v * dt
        if x >= -ZONE_BEFORE:
            t += dt
    return t


def planned_accel_loss(sched):
    caps = [b[1] for b in sched['sched']]
    if len(caps) < 3:
        return 0.0
    v2, v3 = caps[1], caps[2]
    return (v3 - v2) ** 2 / (2 * ACC * v3)


def _chunk(args):
    camera, variant, seed, scheds = args
    key = json.dumps([camera, variant, seed, [n for n, _ in scheds], STEPS, CHUNK, 'zone16', 'sched-v1'])
    import hashlib
    path = os.path.join(OUT, 'cache', hashlib.sha1(key.encode()).hexdigest()[:16] + '.npz')
    if os.path.exists(path):
        return path
    nA = len(scheds)
    near = np.zeros((len(TYPES), nA, CHUNK), bool)
    near_log = np.zeros_like(near)
    lost = np.zeros((len(TYPES), nA, CHUNK), np.float32)
    for i, t in enumerate(TYPES):
        base = CornerScenario(cameras=CAMERA_CONFIGS[camera], steps=STEPS, **BEH[t], **VARIANTS[variant])
        scn = dataclasses.replace(base, person_lag=(0.0, ZONE16['lag']), collide=True)
        for j, (_, sc) in enumerate(scheds):
            o = simulate(scn, sc, CHUNK, seed + 7919 * i, trajectories=True)
            cap, spd = o['cap'][:, :-1], o['speed'][:, :-1]
            behind = (np.clip(np.where(cap > 0, 1.0 - spd / np.maximum(cap, 1e-9), 0.0), 0, None) * scn.dt).sum(1)
            arc = o['near_moving_arc']
            z = np.isfinite(arc) & (arc >= ZONE16['zone'][0]) & (arc <= ZONE16['zone'][1])
            near[i, j], near_log[i, j] = o['near_moving'] & z, o['near_moving_logged'] & z
            lost[i, j] = np.where(o['encounter'], behind - planned_accel_loss(sc), 0.0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, near=near, near_log=near_log, enc=np.ones_like(near), lost=lost)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='front_120_h0.5')
    ap.add_argument('--variant', default='gz+extrap')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    acts = [x for x in build_actions() if x[4] == 0]
    T_old = np.array([free_seconds(x, ACC) for x in acts])
    scheds = []
    for d in (-2.0, -1.5, -1.0, -0.5):
        for m2 in ('crawl', 'slow'):
            for m3, c2 in ((None, 0.0), ('go', 0.0), ('go', 0.5), ('medium', 0.0)):
                scheds.append(schedule(d, m2, m3, c2))
    T_new = np.array([free_time(sc) for _, sc in scheds])
    seeds = [a.seed * 100000 + 90001 + k for k in range(4)]
    old = load_pool(a.camera, a.variant, seeds, acts, T_old, True, a.jobs, 'zone16')
    with Pool(a.jobs) as p:
        paths = p.map(_chunk, [(a.camera, a.variant, s, scheds) for s in seeds])
    zs = [np.load(x) for x in paths]
    new = {k: np.concatenate([z[k] for z in zs], axis=2) for k in ('near', 'near_log', 'enc', 'lost')}
    pool = {k: np.concatenate([old[k], new[k]], axis=1) for k in old}
    names = [x[0] for x in acts] + [n for n, _ in scheds]
    T = np.concatenate([T_old, T_new])
    q, D = rates(pool)
    ql, _ = rates(dict(pool, near=pool['near_log']))
    w = World2(names, T, a.seed, ZONE16['lag'])
    ev = Eval2(w, q, D)
    fb_t, fb_r = ev.fallback()
    nO, nA = len(acts), len(names)
    Qt = q.reshape(len(TYPES), nA)
    Ql = ql.reshape(len(TYPES), nA)
    print(f'== {a.camera}  close-call rate per pass (type A / B), log detection, zone seconds, uniform risk')
    rows = []
    for j, n in enumerate(names):
        r = ev.risk(np.full(w.K, j))
        rows.append(dict(name=n, T=float(T[j]), qA=float(Qt[0, j]), qB=float(Qt[1, j]),
                         d=float(Ql[:, j].sum() / max(Qt[:, j].sum(), 1e-12)), risk=r))
        print(f"  {n:28s} T {T[j]:5.2f}s  q {Qt[0, j]:.4f}/{Qt[1, j]:.4f}  d {rows[-1]['d']:.2f}  risk {r:6.2f}"
              f"{'  *' if r <= F else ''}")
    res = dict(camera=a.camera, rows=rows, fallback=dict(time=fb_t, risk=fb_r), sets={})
    for tag, sub in (('old', list(range(nO))), ('old+sched', list(range(nA)))):
        po = w.plan_for(q, F, sub)
        unif = [j for j in sub if ev.risk(np.full(w.K, j)) <= F]
        ju = min(unif, key=lambda j: T[j]) if unif else None
        out = dict(oracle=None, uniform=None, cert={})
        if po is not None:
            out['oracle'] = dict(time=ev.time(po), risk=ev.risk(po),
                                 mix={names[j]: int((po == j).sum()) for j in np.unique(po)})
        if ju is not None:
            out['uniform'] = dict(name=names[ju], time=ev.time(np.full(w.K, ju)), risk=ev.risk(np.full(w.K, ju)))
        for N in (1000, 3000):
            cs = [p for _, p in candidate_set(w, q, 1.0, sub, True)]
            et = [exp_time(w, p, q, D, N, DELTA, fb_t, 1.0) for p in cs]
            b = int(np.argmin(et))
            out['cert'][N] = dict(exp_time=float(et[b]), route_time=ev.time(cs[b]), risk=ev.risk(cs[b]),
                                  mix={names[j]: int((cs[b] == j).sum()) for j in np.unique(cs[b])})
        res['sets'][tag] = out
        print(f'-- action set {tag}')
        if out['oracle']:
            print(f"  oracle per-corner  {out['oracle']['time']:7.0f} s/day  risk {out['oracle']['risk']:.2f}  {out['oracle']['mix']}")
        if out['uniform']:
            print(f"  best uniform       {out['uniform']['time']:7.0f} s/day  risk {out['uniform']['risk']:.2f}  {out['uniform']['name']}")
        for N, c in out['cert'].items():
            print(f"  certified N={N:<5d} expected {c['exp_time']:7.0f} s/day (route {c['route_time']:.0f}, risk {c['risk']:.2f})  {c['mix']}")
    print(f'  fallback {fb_t:.0f} s/day risk {fb_r:.2f}')
    json.dump(res, open(f'{OUT}/profile_{a.camera}.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
