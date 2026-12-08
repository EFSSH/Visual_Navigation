"""
SCI-1 v9 speed review, steps 2-3: late-deceleration schedules and observation-based speed choice.

Step 2 (geometry): schedules go -> v2 by d m before the turn -> exit speed (speed_profile).
Step 3: one shared decision point per pass. Before it, both options drive the same; at it the
robot keeps the fast option or switches to the slow one, by
  (3) observation: slow if the onboard tracker detected the worker within the last MEM s;
  (4) control: slow at random with the same per-corner-type probability as (3) (own random
      stream; same episodes otherwise).
At equal fast share, risk(3) - risk(4) = sum_k W_k Cov(g(X), dq(X) | k): negative means the
observation picks the passes where going fast costs little.

Pools for every action (zone16 truth model, common random numbers with the existing actions)
are cached like two_stage_select's and can be joined to the old pools (``extended_pool``).

    PYTHONPATH=learning python -m sci1.speed_select --camera front_120_h0.5
"""

import argparse
import dataclasses
import hashlib
import json
import os
from multiprocessing import Pool

import numpy as np

from .corner_pass import ACTION_SPEEDS, CAMERA_CONFIGS, CornerScenario, simulate
from .speed_profile import free_time, planned_accel_loss, schedule
from .two_stage import F, TYPES, Eval2, World2, ZONE_AFTER, ZONE_BEFORE, build_actions, free_seconds
from .two_stage_select import BEH, CHUNK, STEPS, VARIANTS, ZONE16, load_pool, rates

OUT = os.path.expanduser('~/sci1_runs/speed_select')
ACC = CornerScenario().robot_accel
MEM = 1.0

SCHED_ARGS = [(d, m2, m3, c2) for d in (-1.0, -0.5) for m2 in ('crawl', 'slow')
              for m3, c2 in ((None, 0.0), ('go', 0.0), ('go', 0.5), ('medium', 0.0))]
# (fast schedule args, slow schedule args, decision point m from the turn start)
PAIRS = [
    ((-0.5, 'slow', None, 0.0), (-0.5, 'crawl', None, 0.0), -1.45),
    ((-0.5, 'slow', 'go', 0.5), (-0.5, 'crawl', 'go', 0.5), -1.45),
    ((-0.5, 'slow', 'go', 0.0), (-0.5, 'crawl', 'go', 0.5), -1.45),
    ((-0.5, 'crawl', 'go', 0.0), (-0.5, 'crawl', None, 0.0), 0.0),
    ((-0.5, 'crawl', 'go', 0.0), (-0.5, 'crawl', 'go', 0.5), 0.0),
    ((-0.5, 'crawl', 'medium', 0.0), (-0.5, 'crawl', None, 0.0), 0.0),
]


def schedules():
    return [schedule(*x) for x in SCHED_ARGS]


def conditional(pair, rule):
    (fn, fs), (sn, ss) = schedule(*pair[0]), schedule(*pair[1])
    tag = f'det{MEM:g}' if rule[0] == 'det' else 'rand'
    return f'[{fn}|{sn}@{pair[2]:g}:{tag}]', {'sched': fs['sched'], 'alt': ss['sched'], 'decide_at': pair[2],
                                              'rule': rule}


def stage_times(sc, dt=0.002):
    """(pre-turn, post-turn) seconds over the timed zone without a worker; for a conditional
    action, of its fast option (the observed mix is applied by the caller)."""
    pos = np.array([b[0] for b in sc['sched'][1:]])
    caps = np.array([b[1] for b in sc['sched']])
    x, v, pre, post = -ZONE_BEFORE - 5.0, caps[0], 0.0, 0.0
    while x < ZONE_AFTER:
        v += np.clip(caps[np.searchsorted(pos, x, side='right')] - v, -ACC * dt, ACC * dt)
        x += v * dt
        if -ZONE_BEFORE <= x < 0:
            pre += dt
        elif x >= 0:
            post += dt
    return pre, post


def _scn(camera, variant, t):
    vname, *mods = variant.split('|')
    beh = dict(BEH[t])
    for m in mods:
        if m.startswith('react'):
            x = float(m[5:])
            lo, hi = beh.get('react_range_inattentive', CornerScenario.react_range_inattentive)
            beh['react_range_inattentive'] = (lo * x, hi * x)
            beh['react_range_attentive'] = CornerScenario.react_range_attentive * x
        else:
            raise ValueError(m)
    base = CornerScenario(cameras=CAMERA_CONFIGS[camera], steps=STEPS, **beh, **VARIANTS[vname])
    return dataclasses.replace(base, person_lag=(0.0, ZONE16['lag']), collide=True)


def _chunk(args):
    camera, variant, seed, named = args
    key = json.dumps([camera, variant, seed, [n for n, _ in named], repr([a for _, a in named]), STEPS, CHUNK,
                      'zone16', 'sel-v1'])
    path = os.path.join(OUT, 'cache', hashlib.sha1(key.encode()).hexdigest()[:16] + '.npz')
    if os.path.exists(path):
        return path
    nA = len(named)
    near = np.zeros((len(TYPES), nA, CHUNK), bool)
    near_log = np.zeros_like(near)
    alt = np.zeros_like(near)
    lost = np.zeros((len(TYPES), nA, CHUNK), np.float32)
    for i, t in enumerate(TYPES):
        scn = _scn(camera, variant, t)
        for j, (_, a) in enumerate(named):
            if 'rule' in a and a['rule'][0] == 'rand' and isinstance(a['rule'][1], dict):
                a = dict(a, rule=('rand', a['rule'][1][t]))
            o = simulate(scn, a, CHUNK, seed + 7919 * i, trajectories=True)
            cap, spd = o['cap'][:, :-1], o['speed'][:, :-1]
            behind = (np.clip(np.where(cap > 0, 1.0 - spd / np.maximum(cap, 1e-9), 0.0), 0, None) * scn.dt).sum(1)
            arc = o['near_moving_arc']
            z = np.isfinite(arc) & (arc >= ZONE16['zone'][0]) & (arc <= ZONE16['zone'][1])
            near[i, j], near_log[i, j] = o['near_moving'] & z, o['near_moving_logged'] & z
            alt[i, j] = o['chose_alt']
            # Free time is the no-worker pass. For the observation rule that is always the fast
            # option (nothing to detect), so choosing the slow option when a worker is seen is a
            # worker delay: its extra planned seconds go to the delay. The random control mixes
            # the options on every pass, so its mix is in the free time instead.
            pal = planned_accel_loss(a)
            extra = 0.0
            if 'alt' in a:
                pal = np.where(o['chose_alt'], planned_accel_loss({'sched': a['alt']}), pal)
                if a['rule'][0] == 'det':
                    extra = np.where(o['chose_alt'], sum(stage_times({'sched': a['alt']})) - sum(stage_times(a)), 0.0)
            lost[i, j] = np.where(o['encounter'], behind - pal + extra, 0.0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, near=near, near_log=near_log, enc=np.ones_like(near), lost=lost, alt=alt)
    return path


def sim_pool(camera, variant, seeds, named, jobs):
    """Each action is simulated on its own (same seeds), so tasks split by action and seed."""
    tasks = [(camera, variant, s, [na]) for s in seeds for na in named]
    with Pool(jobs) as p:
        paths = p.map(_chunk, tasks, chunksize=1)
    keys = ('near', 'near_log', 'enc', 'lost', 'alt')
    zs = [np.load(x) for x in paths]
    by_seed = [[zs[i * len(named) + j] for j in range(len(named))] for i in range(len(seeds))]
    per_seed = [{k: np.concatenate([z[k] for z in row], axis=1) for k in keys} for row in by_seed]
    return {k: np.concatenate([d[k] for d in per_seed], axis=2) for k in keys}


def action_set(camera, variant, seed, jobs):
    """Named new actions: schedules, (3) observation choices, (4) random controls at the (3)
    fast share measured on the truth seeds of this camera."""
    sch = schedules()
    obs = [conditional(p, ('det', MEM)) for p in PAIRS]
    truth_seeds = [seed * 100000 + 90001 + k for k in range(4)]
    po = sim_pool(camera, variant, truth_seeds, obs, jobs)
    share = 1.0 - po['alt'].mean(-1)                       # fast share per (type, pair)
    rnd = []
    for j, p in enumerate(PAIRS):
        nm, a = conditional(p, ('rand', {t: float(share[i, j]) for i, t in enumerate(TYPES)}))
        rnd.append((nm, a))
    return sch, obs, rnd, share


def times_of(named, w_type=None):
    """(pre, post) free seconds per action. Observation rule: the fast option (no worker, nothing
    detected). Random control: its mix on every pass (per-type fast share, weighted by w_type)."""
    pre, post = [], []
    for _, a in named:
        f = stage_times(a)
        if 'alt' in a and a['rule'][0] == 'rand':
            s_ = stage_times({'sched': a['alt']})
            ps = a['rule'][1]
            pf = float(np.average([ps[t] for t in TYPES], weights=w_type)) if isinstance(ps, dict) else ps
            f = tuple(pf * x + (1 - pf) * y for x, y in zip(f, s_))
        pre.append(f[0]); post.append(f[1])
    return np.array(pre), np.array(post)


def extended_pool(camera, variant, seeds, named, jobs):
    """Old zone16 actions joined with the named new ones (same episodes)."""
    acts = [x for x in build_actions() if x[4] == 0]
    T_old = np.array([free_seconds(x, ACC) for x in acts])
    old = load_pool(camera, variant, seeds, acts, T_old, True, jobs, 'zone16')
    new = sim_pool(camera, variant, seeds, named, jobs)
    return {k: np.concatenate([old[k], new[k]], axis=1) for k in old}, new['alt']


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='front_120_h0.5')
    ap.add_argument('--variant', default='gz+extrap')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    sch, obs, rnd, share = action_set(a.camera, a.variant, a.seed, a.jobs)
    named = sch + obs + rnd
    seeds = [a.seed * 100000 + 90001 + k for k in range(4)]
    acts = [x for x in build_actions() if x[4] == 0]
    pool, alt = extended_pool(a.camera, a.variant, seeds, named, a.jobs)
    names = [x[0] for x in acts] + [n for n, _ in named]
    w0 = World2(names, np.ones(len(names)), a.seed, ZONE16['lag'])
    Wt = np.array([w0.E[w0.ctype == i, 0].sum() for i in range(len(TYPES))])
    pre, post = times_of(named, Wt)
    T = np.concatenate([[free_seconds(x, ACC) for x in acts], pre + post])
    q, D = rates(pool)
    ql, _ = rates(dict(pool, near=pool['near_log']))
    w = World2(names, T, a.seed, ZONE16['lag'])
    ev = Eval2(w, q, D)
    nO, nA = len(acts), len(names)
    Q = q.reshape(len(TYPES), nA)
    QL = ql.reshape(len(TYPES), nA)
    Wt = np.array([w.E[w.ctype == i, 0].sum() for i in range(len(TYPES))])
    idx = {n: j for j, n in enumerate(names)}
    rows = []
    print(f'== {a.camera}: observation-based choice (3) vs random choice at the same fast share (4)')
    for j, p in enumerate(PAIRS):
        (fn, _), (sn, _) = schedule(*p[0]), schedule(*p[1])
        jo, jr = idx[obs[j][0]], idx[rnd[j][0]]
        jf, js = idx.get(fn), idx.get(sn)
        n_ep = pool['near'].shape[-1]
        y = pool['near']
        # paired per-episode difference (same episodes) for a standard error of risk(3) - risk(4)
        diff = (y[:, jo].astype(float) - y[:, jr].astype(float))       # (type, episode)
        se = float(np.sqrt(((Wt[:, None] ** 2) * diff.var(-1) / n_ep).sum()))
        r_o, r_r = float(Wt @ Q[:, jo]), float(Wt @ Q[:, jr])
        row = dict(pair=[fn, sn, p[2]], fast_share=share[:, j].tolist(), risk_obs=r_o, risk_rand=r_r,
                   diff=r_o - r_r, se=se, risk_fast=float(Wt @ Q[:, jf]) if jf is not None else None,
                   risk_slow=float(Wt @ Q[:, js]) if js is not None else None, T_obs=float(T[jo]), T_rand=float(T[jr]),
                   T_fast=float(T[jf]) if jf is not None else None, T_slow=float(T[js]) if js is not None else None,
                   d_obs=float(QL[:, jo].sum() / max(Q[:, jo].sum(), 1e-12)))
        rows.append(row)
        print(f"  fast {fn:24s} slow {sn:24s} decide @{p[2]:g}: fast share A {share[0, j]:.2f} B {share[1, j]:.2f}"
              f"\n     risk fast {row['risk_fast']:.2f} | slow {row['risk_slow']:.2f} | (3) observed {r_o:.2f} | (4) random {r_r:.2f}"
              f"  -> (3)-(4) = {r_o - r_r:+.2f} +- {1.96 * se:.2f}   time (3) {T[jo]:.2f}s (4) {T[jr]:.2f}s")
    res = dict(camera=a.camera, pairs=rows, names=names, T=T.tolist(), q=q.tolist(), ql=ql.tolist())
    for tag, sub in (('old', list(range(nO))), ('old+sched', list(range(nO + len(sch)))),
                     ('old+sched+obs', list(range(nO + len(sch) + len(obs))))):
        po = w.plan_for(q, F, sub)
        res[tag] = None if po is None else dict(time=ev.time(po), risk=ev.risk(po))
        print(f"  oracle per-corner, actions {tag:14s}: " + ('none feasible' if po is None else
              f"{ev.time(po):.0f} s/day (risk {ev.risk(po):.2f})"))
    json.dump(res, open(f'{OUT}/select_{a.camera}.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
