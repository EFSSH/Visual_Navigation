"""
SCI-1 v10 simulation model: the assumptions fixed on 2026-12-01.

Changes against zone16 (v9), all switched on here and nowhere else:
  1. contact: robot and worker stop for CONTACT_RESUME s, then the worker steps aside and walks on
     and the robot's safety layer decides when it moves (was: both stopped for good);
  2. every action is a speed schedule and the robot starts ROBOT_START m before the turn at the
     cap of its start position, i.e. the deceleration from cruise speed is simulated where it
     falls inside the window (was: start already at the entry speed, 2-4 m before the turn);
  3. fallback is a simulated action (no 2 s stop): go, down to 0.1 m/s by 0.5 m before the turn,
     back to go at the turn start (fallback-a) or 0.5 m after it (fallback-b);
  4. log rule: main = log must record the close call while the robot is moving (as v9); the
     relaxed rule (close approach in the log at any step) is stored for a sensitivity check;
  5. corner zone: close calls count from 3 m before to ZONE_END m after the turn start; both the
     v9 end (1.5 m) and the wider one (3 m, main) are stored.

Pools are per (corner type, action, episode) with common random numbers (same seed for every
action): near / near_log (main zone, main log rule), near15 / near_log15 (1.5 m zone), near_logrx
(relaxed log rule), lost (seconds behind the planned speed, encounter delay), alt (conditional
choice), and per episode lag (worker arrival delay) and attentive.

    PYTHONPATH=. python -m sci1.v10 --camera front_120_h0.5     # build / check the pools
"""

import argparse
import dataclasses
import hashlib
import json
import os
from multiprocessing import Pool

import numpy as np

from .corner_pass import ACTION_SPEEDS, CAMERA_CONFIGS, CornerScenario, simulate
from .corner_patrol import MODES, VARIANTS
from .speed_profile import schedule
from .speed_select import MEM, PAIRS, SCHED_ARGS
from .two_stage import TYPES, ZONE_AFTER, ZONE_BEFORE
from .two_stage_select import BEH, CHUNK

OUT = os.path.expanduser('~/sci1_runs/v10')
STEPS = 600                       # 30 s window: a crawl pass from 4 m before to 3 m after fits
LAG = 16.0                        # worker arrival window per pass, s (as zone16)
ROBOT_START = (3.0, 4.0)
CONTACT_RESUME = 2.5
ZONE_START, ZONE_END, ZONE_END_V9 = -3.0, 3.0, 1.5
ACC = CornerScenario().robot_accel
# Unitree B2-W (standing 1098 x 550 mm, official spec): rectangular body, camera on the front
# face. Turn radius 0.2 m: with 5 cm to the inner wall on the straights the body clears every
# wall by >= 7.5 cm through the turn for corridor widths 1.0-1.4 m (scratch check b2w_turn.py).
B2W = dict(robot_length=1.098, robot_width=0.55, cam_forward=0.549, turn_radius=0.2)
# B2-W main setting (2026-12-02): platform blind L-corner width, turn radius 0.6, resume guard,
# yielding workers (decel 3 m/s^2), hazard = gap < 10 cm moving or not. Run with variant '...|ireact2'.
B2W_MAIN = {**B2W, 'closing_tracked': True, 'width': 1.2, 'turn_radius': 0.6, 'resume_guard': 1.0, 'worker_wait_gap': 0.5,
            'person_decel': 3.0, 'hazard': 'any'}
# 2026-12-04 encounter model: spatial (worker within +-3 m of the corner mouth when the robot reaches
# it, see MEET) and hazard = gap < 10 cm while the robot moves
# certificate scope (2026-12-04): worker within 0.5 m of the mouth or up to 1.5 m up the side leg when
# the robot reaches the mouth. Excluded: already out in the robot's leg beyond 0.5 m (straight, in
# view: ~1 hazard/yr even for go) and 1.5-3 m up the side leg (left to the safety layer; go ~20/yr).
MEET = (-0.5, 1.5)
# platform calibration: ~250 encounters/yr per metre of s summed over the 160 corners (250/yr within
# +-0.5 m of the mouth; ~1500/yr within +-3 m), so 500/yr in scope
MOUTH_RATE = 250.0
B2W_MAIN = {**B2W_MAIN, 'meet_window': MEET, 'hazard': 'moving'}
KEYS = ('near', 'near_log', 'near15', 'near_log15', 'near_logrx', 'lost', 'alt')
EP_KEYS = ('lag', 'attentive', 'meet')


def exposure_total(camera, variant, extra):
    """Annual in-scope encounters for World2 (None: keep the lognormal platform's own total).
    The count is the calibrated quantity (CCTV), so it stays fixed when worker parameters vary."""
    scn = scenario(camera, variant, 'A', **{k: v for k, v in extra.items() if k != 'hazard'})
    return None if np.isnan(scn.meet_window[0]) else MOUTH_RATE * (scn.meet_window[1] - scn.meet_window[0])


def exposure_seconds(camera, variant, extra):
    """Arrival window (s) for World2's exposure: the spatial meet window's equivalent, else LAG."""
    scn = scenario(camera, variant, 'A', **{k: v for k, v in extra.items() if k != 'hazard'})
    return LAG if np.isnan(scn.meet_window[0]) else meet_equiv_seconds(scn)


def meet_equiv_seconds(scn):
    """Arrival-window length (s) equivalent to the spatial window: width * E[1 / walking speed]
    (Poisson walkers: spatial density = flow / speed)."""
    z = np.random.default_rng(0).standard_normal(200000)
    v = np.clip(scn.person_speed_median * np.exp(scn.person_speed_sigma * z), scn.person_speed_min, scn.person_speed_max)
    return float((scn.meet_window[1] - scn.meet_window[0]) * np.mean(1.0 / v))


def _uniform(m):
    return m, {'sched': ((-np.inf, ACTION_SPEEDS[m]),)}


def _two_stage(a1, a2, sw):
    return f'{a1}>{a2}@{sw:g}', {'sched': ((-np.inf, ACTION_SPEEDS[a1]), (sw, ACTION_SPEEDS[a2]))}


def _conditional(pair):
    (fn, fs), (sn, ss) = schedule(*pair[0]), schedule(*pair[1])
    return f'[{fn}|{sn}@{pair[2]:g}:det{MEM:g}]', {'sched': fs['sched'], 'alt': ss['sched'],
                                                  'decide_at': pair[2], 'rule': ('det', MEM)}


FALLBACKS = {'fallback-a': (-0.5, 'creep', 'go', 0.0), 'fallback-b': (-0.5, 'creep', 'go', 0.5)}
BASELINE = 'go>crawl@-0.5'        # late-deceleration uniform route used as the ladder's middle rung


def actions():
    """(name, schedule dict) for every v10 action; the order is fixed (pool columns)."""
    out = [_uniform(m) for m in MODES]
    for a1 in MODES:
        for a2 in MODES:
            if ACTION_SPEEDS[a2] > ACTION_SPEEDS[a1]:
                for sw in (-0.5, 0.0):
                    out.append(_two_stage(a1, a2, sw))
    out += [schedule(*x) for x in SCHED_ARGS]
    out += [_conditional(p) for p in PAIRS]
    for name, args in FALLBACKS.items():
        out.append((name, schedule(*args)[1]))
    return out


def stage_times(sc, dt=0.002):
    """(pre-turn, post-turn) seconds over the timed zone [-ZONE_BEFORE, ZONE_AFTER] without a
    worker (conditional action: its fast option)."""
    pos = np.array([b[0] for b in sc['sched'][1:]])
    caps = np.array([b[1] for b in sc['sched']])
    x = -ZONE_BEFORE - 5.0
    v = caps[np.searchsorted(pos, x, side='right')]
    pre = post = 0.0
    while x < ZONE_AFTER:
        v += np.clip(caps[np.searchsorted(pos, x, side='right')] - v, -ACC * dt, ACC * dt)
        x += v * dt
        if -ZONE_BEFORE <= x < 0:
            pre += dt
        elif x >= 0:
            post += dt
    return pre, post


def planned_accel_loss(sc):
    """Seconds behind the cap that the planned speed-ups cost (counted in the free time)."""
    caps = [b[1] for b in sc['sched']]
    return float(sum((b - a) ** 2 / (2 * ACC * b) for a, b in zip(caps[:-1], caps[1:]) if b > a))


def times(named):
    st = np.array([stage_times(a) for _, a in named])
    return st[:, 0], st[:, 1]


def scenario(camera, variant, t, lag=(0.0, LAG), **extra):
    vname, *mods = variant.split('|')
    beh = dict(BEH[t])
    perc = dict(VARIANTS[vname])
    late = {}
    for m in mods:
        if m.startswith('ireact'):                # inattentive workers react from x times farther (region map)
            x = float(m[6:])
            lo, hi = beh.get('react_range_inattentive', CornerScenario.react_range_inattentive)
            beh['react_range_inattentive'] = (lo * x, hi * x)
        elif m.startswith('att'):                 # attentive share x k per corner type (clipped to [0, 1])
            beh['attentive_share'] = min(1.0, max(0.0, beh.get('attentive_share', CornerScenario.attentive_share)
                                                  * float(m[3:])))
        elif m.startswith('spd'):                 # worker walking speed median x k
            perc['person_speed_median'] = CornerScenario.person_speed_median * float(m[3:])
        elif m.startswith('react'):               # simulator whose workers react from x times farther
            x = float(m[5:])
            lo, hi = beh.get('react_range_inattentive', CornerScenario.react_range_inattentive)
            beh['react_range_inattentive'] = (lo * x, hi * x)
            beh['react_range_attentive'] = CornerScenario.react_range_attentive * x
        elif m.startswith('area'):                # recognition threshold x k (perception degradation)
            k = float(m[4:])
            perc['cam_ramps'] = tuple((h, min(lo * k, 0.95), min(hi * k, 1.0)) for h, lo, hi in perc['cam_ramps'])
        elif m.startswith('lat'):                 # recognition latency, s
            perc['recog_latency'] = float(m[3:])
        elif m.startswith('blur'):
            perc['turn_blur'] = float(m[4:])
        elif m.startswith('hz'):
            perc['rate_hz'] = float(m[2:])
        elif m.startswith('rq'):                  # deterministic cart: inattentive notice distance fixed at the
            q = float(m[2:])                      # q-quantile of the current worker distribution (uniform range,
            lo, hi = beh.get('react_range_inattentive', CornerScenario.react_range_inattentive)  # plus tail mix)
            f, mt = beh.get('react_tail', (0.0, 1.0))
            g = np.linspace(min(lo * mt, lo), hi, 20001)
            cdf = (1 - f) * np.clip((g - lo) / (hi - lo), 0, 1) + f * np.clip((g - lo * mt) / (hi * mt - lo * mt), 0, 1)
            d = float(g[np.searchsorted(cdf, q)])
            beh['react_range_inattentive'] = (d, d)
            beh['react_tail'] = (0.0, 1.0)
        elif m.startswith('rdm'):                 # deterministic cart: inattentive notice distance fixed at m x the
            x = float(m[3:])                      # current lower end of the range (uniform part: m in [1, 2])
            lo, hi = beh.get('react_range_inattentive', CornerScenario.react_range_inattentive)
            beh['react_range_inattentive'] = (lo * x, lo * x)
            beh['react_tail'] = (0.0, 1.0)
        elif m.startswith('xatt'):                # attentive workers notice from x times farther (cautious actors)
            beh['react_range_attentive'] = beh.get('react_range_attentive',
                                                   CornerScenario.react_range_attentive) * float(m[4:])
        elif m.startswith('ngap'):                # hazard threshold (measured gap <= x counts), m
            late['near_gap'] = float(m[4:])
        elif m.startswith('itail'):               # long lower tail: share f of inattentive workers notice m x later
            f, mt = m[5:].split('x')
            beh['react_tail'] = (float(f), float(mt))
        elif m.startswith('rdu'):                 # per-worker reaction delay ~ U(lo, hi), s
            lo, hi = m[3:].split('-')
            late['react_delay_range'] = (float(lo), float(hi))
        elif m.startswith('rdelay'):              # worker reaction delay after noticing, s (cart variants; fixed)
            late['react_delay'] = float(m[6:])
            late['react_delay_range'] = (float('nan'), float('nan'))
        elif m.startswith('pdec'):                # worker deceleration limit, m/s^2 (cart variants)
            late['person_decel'] = float(m[4:])
        else:
            raise ValueError(f'unknown variant modifier {m}')
    perc.update(extra)
    perc.update(late)                             # cart modifiers override the shared extra settings
    beh.update({k: perc.pop(k) for k in list(perc) if k in ('attentive_share', 'react_range_inattentive',
                                                             'react_range_attentive')})
    cams = perc.pop('cameras', None) or CAMERA_CONFIGS[camera]
    return CornerScenario(cameras=cams, steps=STEPS, robot_start=ROBOT_START,
                          person_lag=lag, collide=True, collide_resume=CONTACT_RESUME, init_at_pos=True,
                          **beh, **perc)


def _chunk(args):
    camera, variant, seed, name, act, lag, extra = args
    key = json.dumps([camera, variant, seed, name, repr(act), lag, sorted(extra.items()), STEPS, CHUNK,
                      ROBOT_START, CONTACT_RESUME, ZONE_START, ZONE_END, 'v10-1'])
    path = os.path.join(OUT, 'cache', hashlib.sha1(key.encode()).hexdigest()[:16] + '.npz')
    if os.path.exists(path):
        return path
    res = {k: np.zeros((len(TYPES), CHUNK), np.float32 if k == 'lost' else bool) for k in KEYS}
    ep = {'lag': np.zeros((len(TYPES), CHUNK), np.float32), 'attentive': np.zeros((len(TYPES), CHUNK), bool),
          'meet': np.full((len(TYPES), CHUNK), np.nan, np.float32)}
    extra = dict(extra)
    rule = extra.pop('hazard', 'moving')          # 'any': gap <= near_gap whether the robot moves or not
    for i, t in enumerate(TYPES):
        scn = scenario(camera, variant, t, lag, **extra)
        o = simulate(scn, act, CHUNK, seed + 7919 * i, trajectories=True)
        cap, spd = o['cap'][:, :-1], o['speed'][:, :-1]
        behind = (np.clip(np.where(cap > 0, 1.0 - spd / np.maximum(cap, 1e-9), 0.0), 0, None) * scn.dt).sum(1)
        if rule == 'any':
            arc, nr, nl, nrx = o['near_arc'], o['near'], o['near_logged'], o['near_logged']
        else:
            arc, nr, nl, nrx = o['near_moving_arc'], o['near_moving'], o['near_moving_logged'], o['near_moving_anylog']
        z = np.isfinite(arc) & (arc >= ZONE_START) & (arc <= ZONE_END)
        if not np.isnan(scn.meet_window[0]):
            z = np.isfinite(arc)                  # spatial model: the scope is set by the meet window
        z15 = np.isfinite(arc) & (arc >= ZONE_START) & (arc <= ZONE_END_V9)
        res['near'][i], res['near_log'][i] = nr & z, nl & z
        res['near15'][i], res['near_log15'][i] = nr & z15, nl & z15
        res['near_logrx'][i] = nrx & z
        res['alt'][i] = o['chose_alt']
        pal = planned_accel_loss(act)
        extra_t = 0.0
        if 'alt' in act:
            pal = np.where(o['chose_alt'], planned_accel_loss({'sched': act['alt']}), pal)
            # observation rule: the free time is the fast option (nothing to detect without a worker);
            # the slow option's extra planned seconds are a worker delay
            extra_t = np.where(o['chose_alt'], sum(stage_times({'sched': act['alt']})) - sum(stage_times(act)), 0.0)
        res['lost'][i] = np.where(o['encounter'], behind - pal + extra_t, 0.0)
        ep['lag'][i], ep['attentive'][i], ep['meet'][i] = o['lag'], o['attentive'], o['meet_s']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **res, **ep)
    return path


def pool(camera, variant, seeds, named, jobs, lag=(0.0, LAG), extra=None):
    """Arrays (type, action, episode) for KEYS, (type, episode) for EP_KEYS; enc is all True
    (every arrival is a trial)."""
    extra = extra or {}
    tasks = [(camera, variant, s, n, a, lag, extra) for s in seeds for n, a in named]
    with Pool(jobs) as p:
        paths = p.map(_chunk, tasks, chunksize=1)
    zs = [np.load(x) for x in paths]
    A = len(named)
    out = {}
    for k in KEYS:
        per_seed = [np.stack([zs[i * A + j][k] for j in range(A)], axis=1) for i in range(len(seeds))]
        out[k] = np.concatenate(per_seed, axis=2)
    for k in EP_KEYS:
        out[k] = np.concatenate([zs[i * A][k] if k in zs[i * A].files else
                                 np.full(zs[i * A]['attentive'].shape, np.nan, np.float32)
                                 for i in range(len(seeds))], axis=1)
    out['enc'] = np.ones_like(out['near'])
    return out


def truth_seeds(seed, n=4):
    return [seed * 100000 + 90001 + k for k in range(n)]


def prior_seeds(seed, n=6):
    return [seed * 100000 + 11 + k for k in range(n)]


def main(argv=None):
    """Build pools (cached): --which truth / prior / sim; --lag for the arrival window."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='front_120_h0.5')
    ap.add_argument('--variant', default='gz+extrap')
    ap.add_argument('--which', default='truth', choices=('truth', 'prior'))
    ap.add_argument('--chunks', type=int, default=None)
    ap.add_argument('--lag', type=float, nargs=2, default=(0.0, LAG))
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--jobs', type=int, default=7)
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args(argv)
    named = actions()
    seeds = truth_seeds(a.seed, a.chunks or 4) if a.which == 'truth' else prior_seeds(a.seed, a.chunks or 6)
    P = pool(a.camera, a.variant, seeds, named, a.jobs, lag=tuple(a.lag))
    if a.quiet:
        return
    pre, post = times(named)
    for j, (n, _) in enumerate(named):
        y, l = P['near'][:, j], P['near_log'][:, j]
        print(f'{n:52s} T {pre[j] + post[j]:5.2f}s  q A/B {100 * y[0].mean():5.2f}/{100 * y[1].mean():5.2f}%  '
              f'd {(l & y).sum() / max(y.sum(), 1):.2f}  delay {P["lost"][:, j].mean():.2f}s', flush=True)


if __name__ == '__main__':
    main()
