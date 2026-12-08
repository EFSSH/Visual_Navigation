"""
SCI-1 v9: where the ~1 min/day gap between the exact test and PPI++ comes from.

Same frozen route per repetition (the verified pipeline's preselected route), same N verified
lab encounters for every variant:
  A   exact one-sided binomial test on the N verified labels (main method);
  B   normal (Wald) upper bound on the same N verified labels (PPI++ with lambda = 0);
  C   PPI++: the N verified encounters plus ratio*N extra log-only encounters (onboard log);
  C'  PPI++ with simulator predictions instead of the log: every verified encounter is replayed
      in the simulator (same worker draw, same perception noise, same seed; perception variant
      `--sim-variant`, by default ideal perception, i.e. a simulator that is optimistic about
      perception) and ratio*N (and sim_ratio2*N) extra simulator-only encounters;
  D   resource control: exact test on (1 + ratio)*N verified encounters.
Per repetition: point estimate, one-sided upper bound (per-encounter rate), approval, daily
time incl. fallback. Paired differences T_A-T_B, T_B-T_C, T_C-T_C' with 95% intervals.

Part 2 (statistical behaviour at the budget line): fixed routes with true annual risk slightly
below / at / above F; label resampling only (no robot motion simulation), `--cov-reps`
repetitions; coverage of the upper bound, approval of within-budget routes, false approval of
over-budget routes.

    PYTHONPATH=learning python -m sci1.abc_compare --camera ring4_87_h0.5
"""

import argparse
import json
import os
import time
from statistics import NormalDist

import numpy as np
from scipy.stats import beta

from .certify import _normal_upper, ppi_pp_upper
from .corner_pass import CornerScenario
from .decision_uniform import Sampler
from .two_stage import F, Eval2, World2, build_actions, free_seconds
from .two_stage_select import ZONE16, candidate_set, exp_time, load_pool, rates

OUT = os.path.expanduser('~/sci1_runs/abc_compare')
DELTA = 0.05
VARS = ('A', 'B', 'C', "C'", "C'x", 'D')


def exact_upper(x, n, delta=DELTA):
    """Clopper-Pearson one-sided upper bound (approve iff upper * W <= F matches the exact test)."""
    return 1.0 if x >= n else float(beta.ppf(1 - delta, x + 1, n - x))


def bounds(y, l, s_pair, s_extra, l_extra, ratio, ratio2):
    """All variants' (point, upper) per-encounter rates. y, l, s_pair: N verified encounters
    (true label, log, simulator replay); l_extra / s_extra: extra unverified encounters."""
    N = len(y)
    yf = y.astype(float)
    out = {}
    out['A'] = (yf.mean(), exact_upper(int(y.sum()), N))
    out['B'] = (yf.mean(), _normal_upper(yf.mean(), yf.var(ddof=1) / N, DELTA))
    lall = np.concatenate([l, l_extra[:ratio * N]])
    out['C'] = (_ppi_point(lall, yf, l), ppi_pp_upper(lall, yf, l, DELTA))
    sall = np.concatenate([s_pair, s_extra[:ratio * N]])
    out["C'"] = (_ppi_point(sall, yf, s_pair), ppi_pp_upper(sall, yf, s_pair, DELTA))
    sall2 = np.concatenate([s_pair, s_extra[:ratio2 * N]])
    out["C'x"] = (_ppi_point(sall2, yf, s_pair), ppi_pp_upper(sall2, yf, s_pair, DELTA))
    return out


def _ppi_point(f_all, L, fv):
    f_all, fv = np.asarray(f_all, float), np.asarray(fv, float)
    N, n = len(f_all), len(L)
    vf = fv.var(ddof=1)
    lam = 0.0 if vf == 0 else float(np.clip(np.cov(L, fv)[0, 1] / ((1 + n / N) * vf), 0, 1))
    return float(lam * f_all.mean() + (L - lam * fv).mean())


class Joint:
    """Real pool (true label, log) and simulator pool (same seeds, other perception) by index."""

    def __init__(self, real, sim, rng):
        self.y = real['near'] & real['enc']
        self.l = real['near_log'] & real['enc']
        self.s = sim['near'] & sim['enc']
        self.nT, self.nA, self.P = self.y.shape
        self.rng = rng

    def draw(self, g, lo):
        t, a = np.divmod(g, self.nA)
        i = self.rng.integers(lo, self.P, len(g))
        return self.y[t, a, i], self.l[t, a, i], self.s[t, a, i]

    def theta(self, w_norm, lo):
        """Per-encounter close-call rate of a route under the resampling distribution."""
        return float(w_norm @ self.y[..., lo:].mean(-1).reshape(-1))


def one_rep(w, ev, J, smp, plan, N, ratio, ratio2, fb_t, rng):
    W = w.W(plan)
    Ws = W.sum()
    G = len(W)
    half = J.P // 2
    gv = rng.choice(G, (1 + ratio) * N, p=W / Ws)            # verified (first N) + D's extra verified
    y, l, s = J.draw(gv, half)
    ge = rng.choice(G, ratio2 * N, p=W / Ws)                  # unverified extra encounters
    _, le, se = J.draw(ge, half)
    b = bounds(y[:N], l[:N], s[:N], se, le, ratio, ratio2)
    yD = y.astype(float)
    b['D'] = (yD.mean(), exact_upper(int(y.sum()), len(y)))
    t_route = ev.time(plan)
    rec = dict(risk_ref=ev.risk(plan), route_s=t_route, theta=J.theta(W / Ws, half))
    for k, (pt, up) in b.items():
        ok = up * Ws <= F
        rec[k] = dict(point=pt * Ws, upper=up * Ws, approved=bool(ok), time=t_route if ok else fb_t)
    return rec


def pick_route(w, smp, N, sub, fb_t, rng, dev_n, M):
    """The verified pipeline's preselection (development batch, verified labels)."""
    half = smp.P // 2
    idx = rng.choice(half, dev_n, replace=False)
    q = smp.y[..., idx].mean(-1).reshape(-1)
    D = np.maximum(0.0, smp.lost[..., idx].mean(-1)).reshape(-1)
    cs = [p for _, p in candidate_set(w, q, M, sub, True)]
    et = [exp_time(w, p, q, D, N, DELTA, fb_t, M) for p in cs]
    return cs[int(np.argmin(et))]


def paired(recs, a, b):
    d = np.array([r[a]['time'] - r[b]['time'] for r in recs])
    se = d.std(ddof=1) / np.sqrt(len(d))
    z = NormalDist().inv_cdf(0.975)
    return dict(mean=float(d.mean()), lo=float(d.mean() - z * se), hi=float(d.mean() + z * se), se=float(se),
                changed=int((d != 0).sum()))


def flips(recs, a, b):
    """Repetitions where a rejects and b approves: did the point estimate move or the margin shrink?"""
    out = []
    for r in recs:
        if (not r[a]['approved']) and r[b]['approved']:
            out.append(dict(point_a=r[a]['point'], point_b=r[b]['point'],
                            margin_a=r[a]['upper'] - r[a]['point'], margin_b=r[b]['upper'] - r[b]['point']))
    if not out:
        return dict(n=0)
    arr = {k: np.array([o[k] for o in out]) for k in out[0]}
    return dict(n=len(out), mean_point_shift=float((arr['point_b'] - arr['point_a']).mean()),
                mean_margin_a=float(arr['margin_a'].mean()), mean_margin_b=float(arr['margin_b'].mean()),
                mean_margin_shrink=float((arr['margin_a'] - arr['margin_b']).mean()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='ring4_87_h0.5')
    ap.add_argument('--variant', default='gz+extrap')
    ap.add_argument('--sim-variant', default='ideal+extrap')
    ap.add_argument('--prior-chunks', type=int, default=6)
    ap.add_argument('--truth-chunks', type=int, default=4)
    ap.add_argument('--N', type=int, nargs='*', default=[1000, 3000])
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--cov-reps', type=int, default=5000)
    ap.add_argument('--ratio', type=int, default=5)
    ap.add_argument('--sim-ratio2', type=int, default=20)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--dev-n', type=int, default=10000)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    acts = [x for x in build_actions() if x[4] == 0]
    names = [x[0] for x in acts]
    T = np.array([free_seconds(x, CornerScenario().robot_accel) for x in acts])
    seeds_p = [a.seed * 100000 + 11 + k for k in range(a.prior_chunks)]
    truth = load_pool(a.camera, a.variant, [a.seed * 100000 + 90001 + k for k in range(a.truth_chunks)], acts, T, True, a.jobs, 'zone16')
    prior = load_pool(a.camera, a.variant, seeds_p, acts, T, True, a.jobs, 'zone16')
    simp = load_pool(a.camera, a.sim_variant, seeds_p, acts, T, True, a.jobs, 'zone16')
    rng = np.random.default_rng(a.seed + 919)
    J = Joint(prior, simp, rng)
    smp = Sampler(prior, rng)
    y, s = J.y.reshape(-1), J.s.reshape(-1)
    agree = dict(real_rate=float(y.mean()), sim_rate=float(s.mean()), corr=float(np.corrcoef(y, s)[0, 1]),
                 sim_given_real=float(s[y].mean()), sim_given_not=float(s[~y].mean()))
    print(f'pools ready ({time.time() - t0:.0f}s); simulator {a.sim_variant} vs real {a.variant}: {agree}', flush=True)
    q, D = rates(truth)
    w = World2(acts, T, a.seed, ZONE16['lag'])
    ev = Eval2(w, q, D)
    fb_t, _ = ev.fallback()
    sub = list(range(len(acts)))
    result = dict(camera=a.camera, variant=a.variant, sim_variant=a.sim_variant, ratio=a.ratio, sim_ratio2=a.sim_ratio2,
                  fallback_s=fb_t, F=F, sim_agreement=agree, pipeline={}, coverage={})
    # ---------------- part 1: pipeline, paired variants on the same frozen route and encounters
    for N in a.N:
        recs = []
        for _ in range(a.reps):
            plan = pick_route(w, smp, N, sub, fb_t, rng, a.dev_n, 1.0)
            recs.append(one_rep(w, ev, J, smp, plan, N, a.ratio, a.sim_ratio2, fb_t, rng))
        summ = {}
        for k in VARS:
            appr = np.array([r[k]['approved'] for r in recs])
            summ[k] = dict(approved=float(appr.mean()),
                           false_cert=float(np.mean([r[k]['approved'] and r['risk_ref'] > F for r in recs])),
                           mean_time=float(np.mean([r[k]['time'] for r in recs])),
                           mean_margin=float(np.mean([r[k]['upper'] - r[k]['point'] for r in recs])))
        pairs = {f'{x}-{y_}': paired(recs, x, y_) for x, y_ in (('A', 'B'), ('B', 'C'), ('A', 'C'), ('B', "C'"), ('A', "C'"),
                                                               ("C'", "C'x"), ('A', 'D'), ('D', 'C'))}
        fl = {f'{x}->{y_}': flips(recs, x, y_) for x, y_ in (('A', 'B'), ('B', 'C'), ('B', "C'"))}
        result['pipeline'][str(N)] = dict(summary=summ, paired=pairs, flips=fl, records=recs)
        print(f'-- pipeline N = {N} ({a.reps} reps), mean route ref risk {np.mean([r["risk_ref"] for r in recs]):.2f}')
        for k in VARS:
            s_ = summ[k]
            print(f"  {k:4s} approved {100 * s_['approved']:5.1f}%  FALSE CERT {100 * s_['false_cert']:4.1f}%  "
                  f"time {s_['mean_time']:6.0f}s  mean margin (upper-point) {s_['mean_margin']:.2f}/yr")
        for kk, p in pairs.items():
            print(f"  T_{kk}: {p['mean']:+6.1f} s/day [{p['lo']:+.1f}, {p['hi']:+.1f}]  changed {p['changed']}")
        for kk, f_ in fl.items():
            print(f'  flips {kk}: {f_}', flush=True)
    # ---------------- part 2: coverage at the budget line (fixed routes, label resampling)
    half = J.P // 2
    for N in a.N:
        rows = []
        for b in (8, 9, 9.5, 10, 10.5, 11, 12):
            plan = w.plan_for(q, b * 1.0001, sub)
            if plan is None:
                continue
            W = w.W(plan)
            Ws = W.sum()
            th = J.theta(W / Ws, half) * Ws
            hit = {k: 0 for k in VARS}
            ok = {k: 0 for k in VARS}
            for _ in range(a.cov_reps):
                gv = rng.choice(len(W), (1 + a.ratio) * N, p=W / Ws)
                yy, ll, ss = J.draw(gv, half)
                ge = rng.choice(len(W), a.sim_ratio2 * N, p=W / Ws)
                _, le, se = J.draw(ge, half)
                bb = bounds(yy[:N], ll[:N], ss[:N], se, le, a.ratio, a.sim_ratio2)
                bb['D'] = (yy.mean(), exact_upper(int(yy.sum()), len(yy)))
                for k, (_, up) in bb.items():
                    hit[k] += th <= up * Ws
                    ok[k] += up * Ws <= F
            row = dict(budget=b, risk_resample=th, risk_ref=ev.risk(plan), expected_close_calls=th / Ws * N,
                       coverage={k: hit[k] / a.cov_reps for k in VARS}, approval={k: ok[k] / a.cov_reps for k in VARS})
            rows.append(row)
            print(f"-- coverage N={N} route alloc@{b}: risk {th:.2f} (E close calls {row['expected_close_calls']:.0f})  " +
                  '  '.join(f"{k}: cov {row['coverage'][k]:.3f} appr {row['approval'][k]:.3f}" for k in VARS), flush=True)
        result['coverage'][str(N)] = rows
    path = f'{OUT}/abc_{a.camera}_{a.variant}_sim-' + a.sim_variant.replace('|', '_') + '.json'
    json.dump(result, open(path, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'wrote {path} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
