"""
SCI-1-RL P1-P3 (2D): two-stage speed caps at blind corners.

Question: if the robot may change its speed cap once inside the corner zone (slow
while the side leg is hidden, faster once the turn has started), how much patrol
time does that save at the same annual budget F = 10, and how much of it does the
certified route (prior x M, one exact binomial test) realise?

Actions (same for every method)
  single  go / medium / slow / crawl for the whole 4 m zone (as in route_value)
  two-stage (entry, exit, switch): entry cap until the arc length passes ``switch``
          metres relative to the start of the turn, then the faster exit cap;
          switch in SWITCHES. Only entry slower than exit.
Free passing time over the zone (3 m before the turn start + 1 m after, the same
4 m as corner_patrol.APPROACH_M) includes the acceleration after the switch.

P1 simulator changes (corner_pass): two-stage caps; longer window (STEPS) so slow
passes finish; ``person_lag``: the worker's arrival is delayed by U(0, T_a - T_go),
T_a the action's free time, so that slower actions also meet workers who appear
late in the pass. The single-speed rates are recomputed in the same setting, so
all rows below are comparable with each other but not with route_value.json.

Exposure E_k(a) = E_k * (window + T_a) / (window + T_go), as in corner_route.

Action sets: 1 = single speeds, 2 = + two-stage, 3 = + pause-and-look (stop PAUSE_S
seconds PAUSE_AT metres before the turn, then continue at the exit cap).
log{1,2,3}: the same route choice and test with onboard-log labels (prior from the
simulator's log rates, test counts logged close calls); judged on true risk.

Rows (same F, same time definition = free time + expected encounter delay;
suffix 1 / 2 / 3 = action set)
  uniform*1 / uniform*2   fastest single action everywhere with true risk <= F
                          (single speeds only / any action)
  mix*@10                 per-patrol mix of two adjacent single speeds, risk = F
  oracle1 / oracle2       fastest per-corner route with true risk <= F
                          (single speeds only / any action)
  uniform-cert1/2 N       one action everywhere, chosen and certified with the same test
  ours1 / ours2 N M prior preselected route (prior x M) + one exact test, fallback =
                          stop-and-confirm; ours1 = current method, ours2 = with
                          two-stage actions
  oracle2 shuffle         permute oracle2's actions over corners: is the saving from
                          putting the right action at the right corner?

    PYTHONPATH=learning python -m sci1.two_stage --out ~/sci1_runs/two_stage
"""

import argparse
import dataclasses
import json
import os
import time

import numpy as np

from .certify_route import allocate_general, binom_cdf, route_weights, single_route_threshold
from .corner_pass import ACTION_SPEEDS, CAMERA_CONFIGS, CornerScenario, simulate
from .corner_patrol import MODES, VARIANTS, platform
from .corner_route import A_FACTORS, B_TRUTH, STOP_SECONDS, TYPES

F = 10.0
DAYS = 365.0
ZONE_BEFORE, ZONE_AFTER = 3.0, 1.0        # metres before / after the start of the turn
SWITCHES = (-0.5, 0.0)
STEPS = 500                               # 25 s window
WINDOW = 6.0                              # encounter window in the exposure model, s
SCALES = (2.0, 1.6, 1.3, 1.1, 1.0, 0.9, 0.8)


PAUSE_AT, PAUSE_S = -0.5, 1.5            # pause-and-look: stop 1.5 s, 0.5 m before the turn


def build_actions(switches=SWITCHES, pause=True):
    """(name, entry, exit, switch, pause seconds)."""
    acts = [(m, m, m, np.inf, 0.0) for m in MODES]
    for a1 in MODES:
        for a2 in MODES:
            if ACTION_SPEEDS[a2] > ACTION_SPEEDS[a1]:
                for sw in switches:
                    acts.append((f'{a1}>{a2}@{sw:g}', a1, a2, sw, 0.0))
    if pause:
        for a1 in ('medium', 'slow', 'crawl'):
            for a2 in ('slow', 'medium', 'go'):
                if ACTION_SPEEDS[a2] >= ACTION_SPEEDS[a1]:
                    acts.append((f'{a1}|stop{PAUSE_S:g}|{a2}', a1, a2, PAUSE_AT, PAUSE_S))
    return acts


def free_seconds(act, accel):
    _, a1, a2, sw, pause = act
    v1, v2 = ACTION_SPEEDS[a1], ACTION_SPEEDS[a2]
    if pause > 0:   # stop and restart at the robot's acceleration (it also decelerates at accel)
        d1, d2 = ZONE_BEFORE + sw, ZONE_AFTER - sw
        return d1 / v1 + d2 / v2 + pause + v1 / (2 * accel) + v2 / (2 * accel)
    if a1 == a2:
        return (ZONE_BEFORE + ZONE_AFTER) / v1
    d1, d2 = ZONE_BEFORE + sw, ZONE_AFTER - sw
    return d1 / v1 + d2 / v2 + (v2 - v1) ** 2 / (2 * accel * v2)


def restart_loss(act, accel):
    """Seconds behind the cap from the planned acceleration, already counted in free_seconds."""
    _, a1, a2, _, pause = act
    v1, v2 = ACTION_SPEEDS[a1], ACTION_SPEEDS[a2]
    v0 = 0.0 if pause > 0 else v1
    return (v2 - v0) ** 2 / (2 * accel * v2)


def sim_action(scn, act):
    name, a1, a2, sw, pause = act
    if pause > 0:
        return (a1, a2, sw, pause)
    return a1 if a1 == a2 else (a1, a2, sw)


CACHE = os.path.expanduser('~/sci1_runs/two_stage_cache')


def pools(camera, variant, n, seed, acts, T, width, behaviours, lag=True):
    """Per (type, action): true / logged close-call rate, encounter delay, share stuck at the end.

    Cached on disk by all inputs (delete CACHE after changing the simulator)."""
    key = json.dumps([camera, variant, n, seed, [a[0] for a in acts], width,
                      {t: sorted(b.items()) for t, b in behaviours.items()}, lag, STEPS], default=str)
    import hashlib
    path = os.path.join(CACHE, hashlib.sha1(key.encode()).hexdigest()[:16] + '.npz')
    if os.path.exists(path):
        z = np.load(path)
        return z['q'], z['q_log'], z['D'], z['stuck']
    out = _pools(camera, variant, n, seed, acts, T, width, behaviours, lag)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, q=out[0], q_log=out[1], D=out[2], stuck=out[3])
    with open(path[:-4] + '.json', 'w') as f:
        f.write(key)
    return out


def _pools(camera, variant, n, seed, acts, T, width, behaviours, lag):
    G = len(TYPES) * len(acts)
    q, q_log, D, stuck = (np.zeros(G) for _ in range(4))
    for i, t in enumerate(TYPES):
        base = CornerScenario(cameras=CAMERA_CONFIGS[camera], steps=STEPS, width=width,
                              **behaviours[t], **VARIANTS[variant])
        for j, act in enumerate(acts):
            scn = dataclasses.replace(base, person_lag=(0.0, max(0.0, T[j] - T[0])) if lag else (0.0, 0.0))
            o = simulate(scn, sim_action(scn, act), n, seed + 1000 * j, trajectories=True)
            e = o['encounter']
            g = i * len(acts) + j
            q[g] = o['near_moving'][e].mean()
            q_log[g] = o['near_moving_logged'][e].mean()
            cap, spd = o['cap'][:, :-1], o['speed'][:, :-1]
            on = cap > 0                                                   # planned stops excluded
            behind = (np.where(on, 1.0 - spd / np.maximum(cap, 1e-9), 0.0) * scn.dt).sum(1)
            D[g] = max(0.0, float(behind[e].mean()) - restart_loss(act, scn.robot_accel))
            stuck[g] = (o['speed'][e, -1] < 0.05).mean()
    return q, q_log, D, stuck


class World2:
    """160 corners, types A/B and per-corner exposure as in corner_route6.World."""

    def __init__(self, acts, T, seed, arrival_lag=None, total=None):
        """arrival_lag None: v8 exposure (encounters grow with the pass time). arrival_lag L
        (v9 model 'zone16'): per-pass arrivals in a window L the same for every action, so
        exposure E0 * L / (WINDOW + T_0) does not depend on the action."""
        self.acts, self.T = acts, np.asarray(T)
        self.A = len(acts)
        E0 = platform(160, 0.006, 0.8, seed)
        if arrival_lag is None:
            self.E = E0[:, None] * ((WINDOW + self.T) / (WINDOW + self.T[0]))[None, :]
        else:
            self.E = np.repeat(E0[:, None] * arrival_lag / (WINDOW + self.T[0]), self.A, axis=1)
        if total is not None:
            # platform calibration: annual encounters in scope summed over corners (per-corner shares
            # keep the lognormal spread)
            self.E = self.E * (total / self.E[:, 0].sum())
        self.ctype = (np.random.default_rng(seed + 1).random(160) >= 0.35).astype(int)
        self.K = 160

    def W(self, plan):
        return route_weights(plan, self.E, self.ctype, len(TYPES), self.A)

    def risk(self, plan, q):
        return float(self.W(plan) @ q)

    def free(self, plan):
        return float(self.T[plan].sum())

    def enc_time(self, plan, D):
        k = np.arange(self.K)
        return float((self.E[k, plan] / DAYS * D.reshape(len(TYPES), self.A)[self.ctype, plan]).sum())

    def plan_for(self, q, budget, subset):
        sub = np.asarray(subset)
        risk = self.E[:, sub] * q.reshape(len(TYPES), self.A)[self.ctype][:, sub]
        p, _ = allocate_general(risk, self.T[sub], budget)
        return None if p is None else sub[p]


class Eval2:
    def __init__(self, w, q, D):
        self.w, self.q, self.D = w, q, D

    def time(self, plan):
        return self.w.free(plan) + self.w.enc_time(plan, self.D)

    def risk(self, plan):
        return self.w.risk(plan, self.q)

    def fallback(self):
        crawl = np.full(self.w.K, MODES.index('crawl'))
        return self.w.K * STOP_SECONDS + self.w.enc_time(crawl, self.D), self.risk(crawl)


def candidates(w, qm, subset):
    out, seen = [], set()
    for s in SCALES:
        p = w.plan_for(np.minimum(qm * s, 1.0), F, subset)
        if p is not None and p.tobytes() not in seen:
            seen.add(p.tobytes())
            out.append(p)
    return out


def choose(ev, cands, qm, N, delta, fb_t, prior_D):
    """Expected time incl. fallback under the (inflated) prior; time also from the prior's delays."""
    w, best = ev.w, None
    for p in cands:
        W = w.W(p)
        c = single_route_threshold(N, W.sum(), F, delta)
        pr = binom_cdf(c, N, float(W @ qm / W.sum())) if c >= 0 else 0.0
        t = w.free(p) + w.enc_time(p, prior_D)
        exp_t = pr * t + (1 - pr) * fb_t
        if best is None or exp_t < best[0]:
            best = (exp_t, p, c, W)
    return best


def certified(ev, prior, prior_D, N, M, subset, reps, rng, delta=0.05, test_rate=None):
    """test_rate: per-group rate of the labels used in the test (default: true labels)."""
    w = ev.w
    qm = np.minimum(prior * M, 1.0)
    fb_t, fb_r = ev.fallback()
    cands = candidates(w, qm, subset)
    if not cands:
        return None
    _, plan, c, W = choose(ev, cands, qm, N, delta, fb_t, prior_D)
    rate = float(W @ (ev.q if test_rate is None else test_rate) / W.sum())
    passed = rng.binomial(N, rate, reps) <= c if c >= 0 else np.zeros(reps, bool)
    t, r = ev.time(plan), ev.risk(plan)
    return dict(route_time=t, route_risk=r, pass_rate=float(passed.mean()),
                time=float(np.where(passed, t, fb_t).mean()),
                violation=float((passed & (r > F)).mean()),
                deployed_risk=float(np.where(passed, r, fb_r).mean()), threshold=int(c),
                actions=usage(w, plan))


def uniform_cert(ev, prior, prior_D, N, subset, delta=0.05):
    w = ev.w
    fb_t, _ = ev.fallback()
    best = None
    for j in subset:
        plan = np.full(w.K, j)
        W = w.W(plan)
        c = single_route_threshold(N, W.sum(), F, delta)
        p_prior = binom_cdf(c, N, float(W @ prior / W.sum())) if c >= 0 else 0.0
        exp_t = p_prior * (w.free(plan) + w.enc_time(plan, prior_D)) + (1 - p_prior) * fb_t
        if best is None or exp_t < best[0]:
            best = (exp_t, j, c, W)
    _, j, c, W = best
    plan = np.full(w.K, j)
    p_true = binom_cdf(c, N, float(W @ ev.q / W.sum())) if c >= 0 else 0.0
    t, r = ev.time(plan), ev.risk(plan)
    return dict(action=w.acts[j][0], pass_rate=p_true, time=p_true * t + (1 - p_true) * fb_t,
                violation=p_true if r > F else 0.0, route_risk=r, route_time=t)


def usage(w, plan):
    names, counts = np.unique([w.acts[j][0] for j in plan], return_counts=True)
    return {str(a): int(c) for a, c in zip(names, counts)}


def shuffle(ev, plan, n, rng):
    risks = np.array([ev.risk(rng.permutation(plan)) for _ in range(n)])
    r0 = ev.risk(plan)
    return dict(route_risk=r0, shuffle_risk_median=float(np.median(risks)),
                share_shuffles_within_F=float((risks <= F).mean()),
                share_shuffles_safer=float((risks <= r0).mean()))


def table_rows(acts, T, q, q_log, D, stuck):
    rows = []
    for i, t in enumerate(TYPES):
        for j, a in enumerate(acts):
            g = i * len(acts) + j
            rows.append(dict(type=t, action=a[0], free_s=float(T[j]), q=float(q[g]),
                             q_log=float(q_log[g]), delay_s=float(D[g]), stuck=float(stuck[g])))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='front_87_h0.5')
    ap.add_argument('--variant', default='gz+confirm3+extrap')
    ap.add_argument('--width', type=float, default=1.0)
    ap.add_argument('--N', type=int, nargs='*', default=[1000, 3000])
    ap.add_argument('--M', type=float, nargs='*', default=[2.0, 1.5, 1.2, 1.0])
    ap.add_argument('--pool', type=int, default=10000)
    ap.add_argument('--reps', type=int, default=4000)
    ap.add_argument('--shuffles', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--no-lag', action='store_true', help='original worker timing (no arrival lag)')
    ap.add_argument('--table-only', action='store_true', help='P2 action table only (no route level)')
    ap.add_argument('--out', default=os.path.expanduser('~/sci1_runs/two_stage'))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    acts = build_actions()
    accel = CornerScenario().robot_accel
    T = np.array([free_seconds(x, accel) for x in acts])
    beh = {'A': A_FACTORS['late'], 'B': B_TRUTH}
    q, q_log, D, stuck = pools(a.camera, a.variant, a.pool, a.seed, acts, T, a.width, beh, not a.no_lag)
    tag = f'{a.camera}_{a.variant}_w{a.width:g}' + ('_nolag' if a.no_lag else '_lag')
    R = dict(variant=a.variant, width=a.width, lag=not a.no_lag, camera=a.camera, pool=a.pool,
             table=table_rows(acts, T, q, q_log, D, stuck), rows={})
    print(f'===== {tag}  (pool {a.pool}, {time.time() - t0:.0f}s)')
    for r in R['table']:
        print(f"  {r['type']} {r['action']:18s} T={r['free_s']:5.2f}s q={100 * r['q']:6.2f}% "
              f"log={100 * r['q_log']:5.2f}% delay={r['delay_s']:4.2f}s stuck={100 * r['stuck']:4.1f}%")
    if a.table_only:
        json.dump(R, open(f'{a.out}/two_stage_{tag}.json', 'w'), indent=1)
        return
    # Prior pools: an independent simulator run; biased = type-B behaviour at every corner.
    prior, prior_log, prior_D, _ = pools(a.camera, a.variant, a.pool, a.seed + 50000, acts, T, a.width, beh, not a.no_lag)
    nomB, _, nomB_D, _ = pools(a.camera, a.variant, a.pool, a.seed + 90000, acts, T, a.width,
                               {'A': B_TRUTH, 'B': B_TRUTH}, not a.no_lag)
    w = World2(acts, T, a.seed)
    ev = Eval2(w, q, D)
    rng = np.random.default_rng(a.seed + 999)
    single = list(range(len(MODES)))
    two = [j for j, x in enumerate(acts) if x[4] == 0]
    every = list(range(len(acts)))
    SUBS = (('1', single), ('2', two), ('3', every))
    rows = R['rows']
    for name, sub in SUBS:
        uni = [(j, ev.time(np.full(w.K, j)), ev.risk(np.full(w.K, j))) for j in sub]
        R[f'uniform_all{name}'] = [dict(action=acts[j][0], time=t, risk=r) for j, t, r in uni]
        ok = [u for u in uni if u[2] <= F]
        if ok:
            j, t, r = min(ok, key=lambda u: u[1])
            rows[f'uniform*{name}'] = dict(action=acts[j][0], time=t, risk=r)
        else:
            rows[f'uniform*{name}'] = dict(infeasible=True, min_risk=min(u[2] for u in uni))
        orc = w.plan_for(q, F, sub)
        if orc is None:
            safest = np.argmin(w.E[:, sub] * q.reshape(len(TYPES), w.A)[w.ctype][:, sub], axis=1)
            rows[f'oracle{name}'] = dict(infeasible=True, min_risk=ev.risk(np.asarray(sub)[safest]))
            continue
        rows[f'oracle{name}'] = dict(time=ev.time(orc), free=w.free(orc), risk=ev.risk(orc),
                                     actions=usage(w, orc))
        if name == '3':
            rows['oracle3 shuffle'] = shuffle(ev, orc, a.shuffles, rng)
    uni1 = [(ev.time(np.full(w.K, j)), ev.risk(np.full(w.K, j))) for j in single]
    for (t1, r1), (t2, r2) in zip(uni1[:-1], uni1[1:]):
        if r2 <= F < r1:
            f = (F - r2) / (r1 - r2)
            rows['mix*@10'] = dict(share_fast=f, time=f * t1 + (1 - f) * t2, risk=F)
    for N in a.N:
        for name, sub in SUBS:
            rows[f'uniform-cert{name} N{N}'] = uniform_cert(ev, prior, prior_D, N, sub)
            for M in a.M:
                for pname, pr, pD in (('correct', prior, prior_D), ('biased', nomB, nomB_D)):
                    c = certified(ev, pr, pD, N, M, sub, a.reps, rng)
                    if c is not None:
                        rows[f'ours{name} N{N} M{M:g} {pname}'] = c
                # Log only: the same route choice and test, with onboard-log labels throughout.
                c = certified(ev, prior_log, prior_D, N, M, sub, a.reps, rng, test_rate=q_log)
                if c is not None:
                    rows[f'log{name} N{N} M{M:g}'] = c
    for k, v in rows.items():
        short = {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}
        print(f'  {k:30s} {json.dumps(short, ensure_ascii=False)}')
    json.dump(R, open(f'{a.out}/two_stage_{tag}.json', 'w'), indent=1, ensure_ascii=False,
              default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'wrote {a.out}/two_stage_{tag}.json  ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
