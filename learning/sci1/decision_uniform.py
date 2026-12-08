"""
SCI-1 main decision results recomputed under uniform worker arrival (two-stage actions).

Part 1, frozen routes (metric 2 next to metric 3). Routes fixed in advance at a range of
reference annual risks (greedy allocation on the reference rates at budgets b, plus
uniform routes). The same N test encounters, drawn by the route's exposure weights,
carry both labels (independent check = true close call, onboard log). 2x2 table of
the final test decisions; routes with reference risk > F (a log-only approval is a
false approval the check blocks) vs <= F (the check's rejection is the cost of
conservatism with limited evidence).

Part 2, whole pipelines (metrics 2-4). A development batch of simulated scenarios
(dev_n per group, rates x M) nominates and preselects a route (generator + budget
sweeps + uniform routes, minimum predicted expected time incl. fallback); all N lab
encounters, drawn by that route's exposure, form one exact binomial test. Run once
with log labels throughout (development rates and test) and once with verified labels
throughout, on the same encounters. Per repetition: approved or not, reference risk of
the approved route, daily time incl. fallback.
Also: the log pipeline's route tested with both labels (paired decision), and the
verified uniform crawl>go@0 with the whole budget as its test (strong baseline).

    PYTHONPATH=learning python -m sci1.decision_uniform --camera front_120_h0.5 --variant gz+extrap
"""

import argparse
import json
import os
import time

import numpy as np

from .certify import ppi_pp_upper
from .certify_route import binom_cdf, single_route_threshold
from .corner_pass import CornerScenario
from .two_stage import F, Eval2, World2, build_actions, free_seconds
from .two_stage_select import ZONE16, candidate_set, exp_time, load_pool, rates

OUT = os.path.expanduser('~/sci1_runs/decision_uniform')


def cells(pool):
    """Per group (type-major): P(true&log), P(true only), P(log only), P(neither) over encounters."""
    y, l, e = pool['near'], pool['near_log'], pool['enc']
    n = np.maximum(e.sum(-1), 1)
    c = np.stack([(y & l & e).sum(-1), (y & ~l & e).sum(-1), (~y & l & e).sum(-1), (~y & ~l & e).sum(-1)], -1) / n[..., None]
    return c.reshape(-1, 4)


def frozen(w, ev, plan, cell, N, reps, rng):
    W = w.W(plan)
    thr = single_route_threshold(N, W.sum(), F, 0.05)
    c = (W / W.sum()) @ cell
    x = rng.multinomial(N, c / c.sum(), reps)
    pt, pl = (x[:, 0] + x[:, 1]) <= thr, (x[:, 0] + x[:, 2]) <= thr
    return dict(risk_ref=ev.risk(plan), risk_log=float(W @ (cell[:, 0] + cell[:, 2])), route_s=ev.time(plan),
                threshold=int(thr), both_pass=float((pt & pl).mean()), log_only=float((pl & ~pt).mean()),
                verified_only=float((pt & ~pl).mean()), both_fail=float((~pt & ~pl).mean()))


class Sampler:
    def __init__(self, pool, rng, false_log=0.0):
        self.y = pool['near'] & pool['enc']
        self.l = pool['near_log'] & pool['enc']
        if false_log > 0:     # step 2.5: spurious log entries on encounters without a close call
            self.l = self.l | (pool['enc'] & ~self.y & (rng.random(self.y.shape) < false_log))
        self.lost = np.where(pool['enc'], pool['lost'], 0.0)
        self.nT, self.nA, self.P = self.y.shape
        self.rng = rng

    def counts(self, n_per_group, lo=0):
        """n_per_group (G,): true counts, log counts, mean delay per group (scenarios lo..P)."""
        G = self.nT * self.nA
        xt, xl, D = np.zeros(G, int), np.zeros(G, int), np.zeros(G)
        for g in np.flatnonzero(n_per_group):
            t, a = divmod(g, self.nA)
            i = self.rng.integers(lo, self.P, n_per_group[g])
            xt[g], xl[g] = self.y[t, a, i].sum(), self.l[t, a, i].sum()
            D[g] = max(0.0, self.lost[t, a, i].mean())
        return xt, xl, D

    def draw(self, g, lo=0):
        """Per-encounter (true, log) labels for encounter groups g (scenarios lo..P)."""
        t, a = np.divmod(g, self.nA)
        i = self.rng.integers(lo, self.P, len(g))
        return self.y[t, a, i], self.l[t, a, i]


LABS = ('verified', 'log', 'log_corrected', 'ppi++', 'point')


def pipeline(w, ev, smp, N, sub, fb_t, rng, dev_n, M, d_cal=None, ppi_ratio=5):
    """Development batch (dev_n simulated scenarios, every group) preselects the route per label;
    all N lab encounters are the final test.

    verified / log: exact binomial test on the verified or the logged count (v9 main pair).
    Evaluation-side baselines (phase 2.3):
      log_corrected  logged rate divided by a fixed detection rate d_cal calibrated once under
                     normal perception (route and test use log / d_cal);
      ppi++          the verified route, tested with PPI++ (CLT): N verified encounters plus
                     ppi_ratio * N extra log-only encounters of the same route;
      point          the verified route, approved if the verified point estimate is within F.
    """
    G = smp.nT * smp.nA
    half = smp.P // 2
    idx = rng.choice(half, dev_n, replace=False)          # development scenarios: first half of the pool
    yd, ld = smp.y[..., idx], smp.l[..., idx]
    d_hat = float(ld.sum() / max(yd.sum(), 1))
    dc = d_hat if d_cal is None else d_cal
    q_dev = {'verified': yd.mean(-1).reshape(-1), 'log': ld.mean(-1).reshape(-1)}
    q_dev['log_corrected'] = np.minimum(q_dev['log'] / max(dc, 1e-6), 1.0)
    D = np.maximum(0.0, smp.lost[..., idx].mean(-1)).reshape(-1)
    routes, res, tests = {}, {}, {}
    for lab in ('verified', 'log', 'log_corrected'):
        cs = [p for _, p in candidate_set(w, q_dev[lab], M, sub, True)]
        et = [exp_time(w, p, q_dev[lab], D, N, 0.05, fb_t, M) for p in cs]
        routes[lab] = cs[int(np.argmin(et))]
    routes['ppi++'] = routes['point'] = routes['verified']
    draws = {}
    for lab in ('verified', 'log', 'log_corrected'):
        plan = routes[lab]
        key = plan.tobytes()
        if key not in draws:
            W = w.W(plan)
            g = rng.choice(G, (1 + ppi_ratio) * N, p=W / W.sum())
            draws[key] = smp.draw(g, lo=half)                      # lab encounters: second half
    for lab, plan in routes.items():
        W = w.W(plan)
        thr = single_route_threshold(N, W.sum(), F, 0.05)
        y, l = draws[plan.tobytes()]
        yt, lt = y[:N], l[:N]
        if lab == 'verified':
            ok = thr >= 0 and yt.sum() <= thr
        elif lab == 'log':
            ok = thr >= 0 and lt.sum() <= thr
        elif lab == 'log_corrected':
            ok = thr >= 0 and lt.sum() / max(dc, 1e-6) <= thr
        elif lab == 'ppi++':
            ok = ppi_pp_upper(l, yt, lt, 0.05) * W.sum() <= F
        else:
            ok = yt.mean() * W.sum() <= F
        res[lab] = dict(nominated=True, approved=bool(ok), time=ev.time(plan) if ok else fb_t,
                        risk_ref=ev.risk(plan), route_s=ev.time(plan),
                        uniform=bool((plan == plan[0]).all()), first=w.acts[plan[0]][0])
        if lab == 'log':
            tests['log'] = dict(thr=thr, true=int(yt.sum()), log=int(lt.sum()))
    tt = tests['log']
    res['log_route_paired'] = dict(log_pass=bool(tt['thr'] >= 0 and tt['log'] <= tt['thr']),
                                   verified_pass=bool(tt['thr'] >= 0 and tt['true'] <= tt['thr']),
                                   risk_ref=ev.risk(routes['log']))
    res['d_cal'], res['d_dev'] = dc, d_hat
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='front_120_h0.5')
    ap.add_argument('--variant', default='gz+extrap')
    ap.add_argument('--prior-chunks', type=int, default=20)
    ap.add_argument('--truth-chunks', type=int, default=6)
    ap.add_argument('--N', type=int, nargs='*', default=[1000, 3000])
    ap.add_argument('--reps', type=int, default=400)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--dev-n', type=int, default=10000)
    ap.add_argument('--M', type=float, default=1.0)
    ap.add_argument('--d-cal', type=float, default=None,
                    help='fixed detection rate for the log_corrected baseline (default: this pool, in-distribution)')
    ap.add_argument('--ppi-ratio', type=int, default=5)
    ap.add_argument('--false-log', type=float, default=0.0, help='false-log rate f per encounter (step 2.5)')
    ap.add_argument('--tag', default='', help='suffix for the output file')
    ap.add_argument('--model', default='v8', choices=['v8', 'zone16'],
                    help='zone16: v9 corrected simulation (collisions, side-leg arrivals U(0,16 s), corner zone)')
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    acts = [x for x in build_actions() if x[4] == 0]
    names = [x[0] for x in acts]
    T = np.array([free_seconds(x, CornerScenario().robot_accel) for x in acts])
    truth = load_pool(a.camera, a.variant, [a.seed * 100000 + 90001 + k for k in range(a.truth_chunks)], acts, T, True, a.jobs, a.model)
    prior = load_pool(a.camera, a.variant, [a.seed * 100000 + 11 + k for k in range(a.prior_chunks)], acts, T, True, a.jobs, a.model)
    print(f'pools ready ({time.time() - t0:.0f}s): truth {truth["near"].shape[2]}, lab pool {prior["near"].shape[2]} per group', flush=True)
    q, D = rates(truth)
    cell = cells(truth)
    w = World2(acts, T, a.seed, ZONE16['lag'] if a.model == 'zone16' else None)
    ev = Eval2(w, q, D)
    fb_t, fb_r = ev.fallback()
    sub = list(range(len(acts)))
    rng = np.random.default_rng(a.seed + 515)
    result = dict(camera=a.camera, variant=a.variant, model=a.model, false_log=a.false_log, d_cal_arg=a.d_cal, M=a.M, dev_n=a.dev_n, fallback_s=fb_t, fallback_risk=fb_r, F=F,
                  q_true=q.tolist(), q_log=(cell[:, 0] + cell[:, 2]).tolist(), frozen={}, pipeline={})
    # oracle ("god's view", route_value): fastest per-corner route whose TRUE risk <= F; no data, no test
    po = w.plan_for(q, F, sub)
    unif = [j for j in sub if ev.risk(np.full(w.K, j)) <= F]
    ju = min(unif, key=lambda j: ev.time(np.full(w.K, j))) if unif else None
    result['oracle'] = dict(time=ev.time(po) if po is not None else None, risk=ev.risk(po) if po is not None else None,
                            uniform_best=names[ju] if ju is not None else None,
                            uniform_best_time=ev.time(np.full(w.K, ju)) if ju is not None else None)
    print(f'== {a.camera} {a.variant}: fallback {fb_t:.0f}s; oracle per-corner {result["oracle"]["time"]} s/day, '
          f'best true-feasible uniform {result["oracle"]["uniform_best"]} {result["oracle"]["uniform_best_time"]}')
    # ---------------- part 1: frozen routes
    routes = []
    for b in (4, 6, 8, 9, 10, 11, 12, 14, 18):
        p = w.plan_for(q, b * 1.0001, sub)
        if p is not None:
            routes.append((f'alloc@{b}', p))
    for nm in ('crawl', 'crawl>go@0', 'crawl>slow@0', 'crawl>medium@0', 'slow>go@0', 'slow'):
        routes.append((f'uniform {nm}', np.full(w.K, names.index(nm))))
    for N in a.N:
        rows = []
        print(f'-- frozen routes, N = {N} test encounters (2x2 shares of 20000 repetitions)')
        for tag, p in routes:
            r = dict(route=tag, **frozen(w, ev, p, cell, N, 20000, rng))
            rows.append(r)
            print(f"  {tag:22s} risk ref {r['risk_ref']:6.2f} log {r['risk_log']:6.2f}  route {r['route_s']:5.0f}s  c {r['threshold']:4d}  "
                  f"both pass {r['both_pass']:.3f}  LOG ONLY {r['log_only']:.3f}  verified only {r['verified_only']:.3f}  "
                  f"both fail {r['both_fail']:.3f}", flush=True)
        result['frozen'][str(N)] = rows
    # ---------------- part 2: pipelines
    smp = Sampler(prior, rng, a.false_log)
    ref = np.full(w.K, names.index('crawl>go@0'))
    for N in a.N:
        Wr = w.W(ref)
        c_ref = single_route_threshold(N, Wr.sum(), F, 0.05)
        p_ref = binom_cdf(c_ref, N, float(Wr @ q / Wr.sum())) if c_ref >= 0 else 0.0
        t_ref = p_ref * ev.time(ref) + (1 - p_ref) * fb_t
        recs = [pipeline(w, ev, smp, N, sub, fb_t, rng, a.dev_n, a.M, a.d_cal, a.ppi_ratio) for _ in range(a.reps)]
        summ = {}
        for lab in LABS:
            rs = [x[lab] for x in recs]
            appr = np.array([x['approved'] for x in rs])
            viol = np.array([x['approved'] and x['risk_ref'] > F for x in rs])
            tt = np.array([x['time'] for x in rs])
            summ[lab] = dict(nominated=float(np.mean([x['nominated'] for x in rs])), approved=float(appr.mean()),
                             false_cert=float(viol.mean()), mean_time=float(tt.mean()),
                             mean_risk_approved=float(np.mean([x['risk_ref'] for x in rs if x['approved']])) if appr.any() else None,
                             uniform_share=float(np.mean([x.get('uniform', False) for x in rs if x['approved']])) if appr.any() else None)
        dT = np.array([x['verified']['time'] - x['log']['time'] for x in recs])
        pr = [x['log_route_paired'] for x in recs if 'log_route_paired' in x]
        tab = dict(n=len(pr),
                   both_pass=sum(x['log_pass'] and x['verified_pass'] for x in pr),
                   log_only=sum(x['log_pass'] and not x['verified_pass'] for x in pr),
                   log_only_over_F=sum(x['log_pass'] and not x['verified_pass'] and x['risk_ref'] > F for x in pr),
                   verified_only=sum(x['verified_pass'] and not x['log_pass'] for x in pr),
                   both_fail=sum(not x['log_pass'] and not x['verified_pass'] for x in pr))
        summ['delta_T'] = dict(mean=float(dT.mean()), lo95=float(np.quantile(dT, 0.025)), hi95=float(np.quantile(dT, 0.975)),
                               se=float(dT.std(ddof=1) / np.sqrt(len(dT))))
        summ['log_route_paired'] = tab
        summ['baseline_verified_uniform_crawl>go@0'] = dict(risk_ref=ev.risk(ref), pass_prob=float(p_ref), expected_time=float(t_ref))
        summ['verified_minus_baseline'] = summ['verified']['mean_time'] - t_ref
        result['pipeline'][str(N)] = dict(summary=summ, records=recs)
        print(f'-- pipelines, lab budget N = {N} ({a.reps} repetitions), d_cal {recs[0]["d_cal"]:.3f} (dev d {np.mean([x["d_dev"] for x in recs]):.3f})')
        for lab in LABS:
            s = summ[lab]
            print(f"  {lab:8s} nominated {100 * s['nominated']:5.1f}%  approved {100 * s['approved']:5.1f}%  "
                  f"FALSE CERT {100 * s['false_cert']:5.1f}%  time {s['mean_time']:6.0f}s/day  "
                  f"mean ref risk of approved {s['mean_risk_approved']}")
        print(f"  delta T (verified - log) {summ['delta_T']['mean']:+.0f}s/day (se {summ['delta_T']['se']:.0f})")
        print(f"  log route, paired decision: {tab}")
        print(f"  baseline verified uniform crawl>go@0: risk {ev.risk(ref):.2f} pass {p_ref:.2f} time {t_ref:.0f}s; "
              f"verified pipeline - baseline {summ['verified_minus_baseline']:+.0f}s/day", flush=True)
    path = f'{OUT}/decision_{a.camera}_{a.variant}_M{a.M:g}' + ('' if a.model == 'v8' else f'_{a.model}') + (f'_f{a.false_log:g}' if a.false_log else '') + a.tag + '.json'
    json.dump(result, open(path, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'wrote {path} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
