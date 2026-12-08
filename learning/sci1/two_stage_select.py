"""
SCI-1-RL: does the route preselection reliably notice that a simple route is the better buy?

Setting: one sensing configuration (default 120 deg front camera, 1-frame confirmation,
uniform worker arrival), actions = single speeds + two-stage caps, fixed M and N.

Episode pools with common random numbers: within a chunk, every action of a corner
type runs on the same scenarios (same seed: robot start, worker start, speed,
attention, reaction range, detection noise, arrival lag quantile). Outcomes are
kept per episode, so two routes can be compared on the same scenarios.
  prior pool  PRIOR_CHUNKS chunks -> REPS disjoint simulator priors of PER_REP episodes
              per group (split A / B = first / second half, whole scenarios per side)
  truth pool  TRUTH_CHUNKS chunks, separate seeds -> "true" rates, delays

Methods (same prior budget PER_REP per group, same N, M, F, fallback)
  same    candidates (generator + every uniform action + budget sweeps) from all of the
          prior, ranked on the same data (minimum predicted expected time incl. fallback)
  split   candidates from A, all of them ranked on B
  paired  from A: nominate the best uniform route and the best per-corner route; on B,
          paired comparison of the predicted expected daily time incl. fallback; take the
          per-corner route only if the predicted saving >= THRESH_S seconds AND the
          one-sided 95% bootstrap lower bound of the saving (B scenarios resampled) > 0;
          otherwise the uniform route.
Recorded per prior batch: chosen route, its true deployed time (exact pass probability
under the true rates), actual saving vs. the reference uniform crawl>go@0 route
(certified the same way), predicted saving (on the data used for the decision) minus
actual saving.

    PYTHONPATH=learning python -m sci1.two_stage_select --jobs 6
"""

import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .certify_route import binom_cdf, single_route_threshold
from .corner_pass import CAMERA_CONFIGS, CornerScenario, simulate
from .corner_patrol import VARIANTS
from .corner_route import A_FACTORS, B_TRUTH, TYPES
from .two_stage import (F, STEPS, Eval2, World2, build_actions, candidates, free_seconds,
                        restart_loss, sim_action)

CHUNK = 10000
PER_REP = 10000
THRESH_S = 60.0
CACHE = os.path.expanduser('~/sci1_runs/two_stage_cache/episodes')
BEH = {'A': A_FACTORS['late'], 'B': B_TRUTH}


ZONE16 = dict(lag=16.0, zone=(-3.0, 1.5))   # v9 corrected model (region_sweep): side-leg arrivals, corner zone


def _chunk(args):
    camera, variant, seed, acts, T, lag = args[:6]
    model = args[6] if len(args) > 6 else 'v8'
    key = [camera, variant, seed, [x[0] for x in acts], lag, STEPS, CHUNK] + ([model] if model != 'v8' else [])
    key = json.dumps(key)
    path = os.path.join(CACHE, hashlib.sha1(key.encode()).hexdigest()[:16] + '.npz')
    if os.path.exists(path):
        return path
    import dataclasses
    nA = len(acts)
    near = np.zeros((len(TYPES), nA, CHUNK), bool)
    near_log = np.zeros_like(near)
    enc = np.zeros_like(near)
    lost = np.zeros((len(TYPES), nA, CHUNK), np.float32)
    vname, *mods = variant.split('|')       # e.g. 'ideal+extrap|react1.5': simulator with mismatched workers
    for i, t in enumerate(TYPES):
        beh = dict(BEH[t])
        for m in mods:
            if m.startswith('react'):        # workers react from x times farther (same random draws)
                x = float(m[5:])
                lo, hi = beh.get('react_range_inattentive', CornerScenario.react_range_inattentive)
                beh['react_range_inattentive'] = (lo * x, hi * x)
                beh['react_range_attentive'] = CornerScenario.react_range_attentive * x
            else:
                raise ValueError(f'unknown variant modifier {m}')
        base = CornerScenario(cameras=CAMERA_CONFIGS[camera], steps=STEPS, **beh, **VARIANTS[vname])
        for j, act in enumerate(acts):
            if model == 'zone16':
                scn = dataclasses.replace(base, person_lag=(0.0, ZONE16['lag']), collide=True)
            else:
                scn = dataclasses.replace(base, person_lag=(0.0, max(0.0, T[j] - T[0])) if lag else (0.0, 0.0))
            o = simulate(scn, sim_action(scn, act), CHUNK, seed + 7919 * i, trajectories=True)  # same seed for all actions
            cap, spd = o['cap'][:, :-1], o['speed'][:, :-1]
            behind = (np.where(cap > 0, 1.0 - spd / np.maximum(cap, 1e-9), 0.0) * scn.dt).sum(1)
            lost[i, j] = behind - restart_loss(act, scn.robot_accel)
            if model == 'zone16':          # every arrival is a trial; only corner-zone close calls count
                arc = o['near_moving_arc']
                z = np.isfinite(arc) & (arc >= ZONE16['zone'][0]) & (arc <= ZONE16['zone'][1])
                near[i, j], near_log[i, j] = o['near_moving'] & z, o['near_moving_logged'] & z
                enc[i, j] = True
                lost[i, j] = np.where(o['encounter'], lost[i, j], 0.0)
            else:
                near[i, j], near_log[i, j], enc[i, j] = o['near_moving'], o['near_moving_logged'], o['encounter']
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(path, near=near, near_log=near_log, enc=enc, lost=lost)
    return path


def load_pool(camera, variant, seeds, acts, T, lag, jobs, model='v8'):
    with Pool(jobs) as p:
        paths = p.map(_chunk, [(camera, variant, s, acts, T, lag, model) for s in seeds])
    zs = [np.load(pth) for pth in paths]
    return {k: np.concatenate([z[k] for z in zs], axis=2) for k in ('near', 'near_log', 'enc', 'lost')}


def rates(pool, idx=None):
    """Flattened per-group (type-major) close-call rate and mean delay over encounters."""
    near, enc, lost = pool['near'], pool['enc'], pool['lost']
    if idx is not None:
        near, enc, lost = near[..., idx], enc[..., idx], lost[..., idx]
    n_e = np.maximum(enc.sum(-1), 1)
    q = (near & enc).sum(-1) / n_e
    D = np.maximum(0.0, (np.where(enc, lost, 0.0)).sum(-1) / n_e)
    return q.reshape(-1), D.reshape(-1)


def exp_time(w, plan, q_rate, D, N, delta, fb_t, M):
    """Predicted (or, with true inputs and M = 1, actual) expected daily time incl. fallback."""
    W = w.W(plan)
    c = single_route_threshold(N, W.sum(), F, delta)
    qm = np.minimum(q_rate * M, 1.0)
    p = binom_cdf(c, N, float(W @ qm / W.sum())) if c >= 0 else 0.0
    t = w.free(plan) + w.enc_time(plan, D)
    return p * t + (1 - p) * fb_t


def deployed_true(w, ev, plan, N, delta, fb_t):
    W = w.W(plan)
    c = single_route_threshold(N, W.sum(), F, delta)
    p = binom_cdf(c, N, float(W @ ev.q / W.sum())) if c >= 0 else 0.0
    return p * ev.time(plan) + (1 - p) * fb_t, p, ev.risk(plan)


def candidate_set(w, q_rate, M, sub, uniform):
    """Generator + budget sweeps (+ every uniform action if ``uniform``); deduplicated."""
    qm = np.minimum(q_rate * M, 1.0)
    out, seen = [], set()

    def add(tag, p):
        if p is not None and p.tobytes() not in seen:
            seen.add(p.tobytes())
            out.append((tag, p))
    for p in candidates(w, qm, sub):
        add('gen', p)
    for qq, tag in ((qm, 'sweep'), (q_rate, 'sweep1')):
        lo = min(float(w.W(np.full(w.K, j)) @ qq) for j in sub)
        for b in np.linspace(lo, F, 12):
            add(tag, w.plan_for(qq, b * 1.0001, sub))
    if uniform:
        for j in sub:
            add('uni', np.full(w.K, j))
    return out


def is_uniform(p):
    return bool((p == p[0]).all())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='front_120_h0.5')
    ap.add_argument('--variant', default='gz+extrap')
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--truth-chunks', type=int, default=6)
    ap.add_argument('--M', type=float, default=1.0)
    ap.add_argument('--N', type=int, nargs='*', default=[3000, 1000])
    ap.add_argument('--boot', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', default=os.path.expanduser('~/sci1_runs/two_stage_select'))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    acts = [x for x in build_actions() if x[4] == 0]           # singles + two-stage
    T = np.array([free_seconds(x, CornerScenario().robot_accel) for x in acts])
    reps_chunks = PER_REP // CHUNK
    prior_seeds = [a.seed * 100000 + 11 + k for k in range(a.reps * reps_chunks)]
    truth_seeds = [a.seed * 100000 + 90001 + k for k in range(a.truth_chunks)]
    truth = load_pool(a.camera, a.variant, truth_seeds, acts, T, True, a.jobs)
    prior = load_pool(a.camera, a.variant, prior_seeds, acts, T, True, a.jobs)
    print(f'pools ready ({time.time() - t0:.0f}s): truth {truth["near"].shape[2]}, prior {prior["near"].shape[2]} per group')
    q_true, D_true = rates(truth)
    w = World2(acts, T, a.seed)
    ev = Eval2(w, q_true, D_true)
    fb_t, _ = ev.fallback()
    sub = list(range(len(acts)))
    names = [x[0] for x in acts]
    ref = np.full(w.K, names.index('crawl>go@0'))
    rng = np.random.default_rng(a.seed + 4242)
    results = dict(camera=a.camera, variant=a.variant, M=a.M, thresh_s=THRESH_S, per_rep=PER_REP,
                   truth_per_group=int(truth['near'].shape[2]), fallback=fb_t, by_N={})
    for N in a.N:
        ref_true, ref_p, ref_r = deployed_true(w, ev, ref, N, 0.05, fb_t)
        print(f'\n== N = {N}: reference uniform crawl>go@0 true deployed {ref_true:.0f}s (pass {ref_p:.2f}, risk {ref_r:.2f})')
        recs = {m: [] for m in ('same', 'split', 'paired')}
        for r in range(a.reps):
            blk = np.arange(r * PER_REP, (r + 1) * PER_REP)
            A_idx, B_idx = blk[:PER_REP // 2], blk[PER_REP // 2:]
            q_all, D_all = rates(prior, blk)
            q_A, D_A = rates(prior, A_idx)
            q_B, D_B = rates(prior, B_idx)

            def record(method, plan, pred_t, pred_ref, extra=None):
                t_true, p, risk = deployed_true(w, ev, plan, N, 0.05, fb_t)
                rec = dict(rep=r, uniform=is_uniform(plan), route=names[plan[0]] if is_uniform(plan) else 'per-corner',
                           true_time=t_true, true_pass=p, true_risk=risk,
                           saving_true=ref_true - t_true, saving_pred=pred_ref - pred_t,
                           optimism=(pred_ref - pred_t) - (ref_true - t_true), **(extra or {}))
                recs[method].append(rec)
            # same: everything on all of the prior batch
            cs = candidate_set(w, q_all, a.M, sub, True)
            et = [exp_time(w, p, q_all, D_all, N, 0.05, fb_t, a.M) for _, p in cs]
            k = int(np.argmin(et))
            record('same', cs[k][1], et[k], exp_time(w, ref, q_all, D_all, N, 0.05, fb_t, a.M))
            # split: candidates from A, ranked on B
            cs = candidate_set(w, q_A, a.M, sub, True)
            et = [exp_time(w, p, q_B, D_B, N, 0.05, fb_t, a.M) for _, p in cs]
            k = int(np.argmin(et))
            record('split', cs[k][1], et[k], exp_time(w, ref, q_B, D_B, N, 0.05, fb_t, a.M))
            # paired: A nominates one uniform and one per-corner route; B decides
            etA = [(exp_time(w, p, q_A, D_A, N, 0.05, fb_t, a.M), tag, p) for tag, p in cs]
            uni = min((x for x in etA if is_uniform(x[2])), key=lambda x: x[0])[2]
            pc = [x for x in etA if not is_uniform(x[2])]
            cplx = min(pc, key=lambda x: x[0])[2] if pc else None
            t_uni = exp_time(w, uni, q_B, D_B, N, 0.05, fb_t, a.M)
            if cplx is None:
                record('paired', uni, t_uni, exp_time(w, ref, q_B, D_B, N, 0.05, fb_t, a.M), dict(switched=False))
                continue
            t_cx = exp_time(w, cplx, q_B, D_B, N, 0.05, fb_t, a.M)
            save = t_uni - t_cx
            boots = np.empty(a.boot)
            for b in range(a.boot):
                bi = rng.choice(B_idx, size=len(B_idx), replace=True)      # whole scenarios, all actions
                qb, Db = rates(prior, bi)
                boots[b] = (exp_time(w, uni, qb, Db, N, 0.05, fb_t, a.M)
                            - exp_time(w, cplx, qb, Db, N, 0.05, fb_t, a.M))
            lo = float(np.quantile(boots, 0.05))
            switch = save >= THRESH_S and lo > 0
            chosen, t_c = (cplx, t_cx) if switch else (uni, t_uni)
            u_true = deployed_true(w, ev, uni, N, 0.05, fb_t)[0]
            c_true = deployed_true(w, ev, cplx, N, 0.05, fb_t)[0]
            record('paired', chosen, t_c, exp_time(w, ref, q_B, D_B, N, 0.05, fb_t, a.M),
                   dict(switched=bool(switch), nominee_uniform=names[uni[0]], pred_saving_B=save, lower95=lo,
                        true_saving_complex=u_true - c_true))
            print(f'  rep {r:2d}: same {recs["same"][-1]["route"]:12s} {recs["same"][-1]["true_time"]:5.0f}s | '
                  f'split {recs["split"][-1]["route"]:12s} {recs["split"][-1]["true_time"]:5.0f}s | '
                  f'paired {"switch" if switch else "keep  "} (pred {save:6.0f}s, lo {lo:6.0f}s, true {u_true - c_true:6.0f}s) '
                  f'{recs["paired"][-1]["true_time"]:5.0f}s', flush=True)
        summ = {}
        for m, rs in recs.items():
            tt = np.array([x['true_time'] for x in rs])
            st = np.array([x['saving_true'] for x in rs])
            op = np.array([x['optimism'] for x in rs])
            summ[m] = dict(mean_true_time=float(tt.mean()), worst_true_time=float(tt.max()),
                           mean_saving_vs_ref=float(st.mean()), share_uniform=float(np.mean([x['uniform'] for x in rs])),
                           mean_optimism=float(op.mean()), max_optimism=float(op.max()),
                           max_true_risk=float(max(x['true_risk'] for x in rs)))
            print(f'  {m:7s}: mean true {tt.mean():6.0f}s (worst {tt.max():5.0f}), saving vs ref {st.mean():6.0f}s, '
                  f'uniform chosen {100 * summ[m]["share_uniform"]:3.0f}%, optimism mean {op.mean():5.0f}s max {op.max():5.0f}s')
        results['by_N'][str(N)] = dict(reference=dict(true_time=ref_true, pass_rate=ref_p, risk=ref_r),
                                       summary=summ, records=recs)
    path = f'{a.out}/select_{a.camera}_{a.variant}_M{a.M:g}.json'
    json.dump(results, open(path, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'wrote {path} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
