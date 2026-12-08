"""
SCI-1 v10 main comparison (replaces time_breakdown for the v10 model, see sci1/v10.py).

Same structure as time_breakdown: per repetition one development batch preselects the route,
one set of encounters (common random numbers) serves every method and route. Daily time per
stage (pre-turn, post-turn, encounter delay; rejected days run the fallback) and false
certification (approved and true annual risk > F).

Fallback (rejected days): a simulated uniform action (fallback-a / fallback-b, v10) or 'stop'
(v9: crawl + 2 s per corner) or 'phantom' (time / risk given on the command line).

Same route (the verified preselection; only data and test differ):
  A    N verified labels, exact one-sided binomial test (main method)
  B    N verified, normal upper bound
  L    N log labels of the same encounters, exact test;  Lrx: relaxed log rule
  Lc   L / d_cal (d_cal from this configuration's development batch)
  P    point estimate (no interval)
  C    PPI++ with 5N extra log-only encounters
  C'   PPI++ with simulator replays (paired) + 5N simulator-only encounters
  E    finite-sample prediction-powered bound: Clopper-Pearson on the 6N simulator labels
       (delta/2) + Clopper-Pearson on the paired misses y = 1, s = 0 (delta/2); exact, no CLT
  D    6N verified, exact
  Aseq two looks: N, then up to 3N verified if not yet approved; exact group-sequential
       thresholds at the budget boundary (delta/2 spent at the first look)
  A@M  A with the preselection margin M (route chosen with the development rates x M)
  *+lad  ladder: a rejected route falls back to the late-deceleration baseline route if that
       baseline passed its own one-off campaign (N verified labels, exact test, independent
       encounters), else to the fallback. Shown for A, Aseq, C, D.
Own route (end to end): log, log_corrected, logrx (relaxed log rule), each preselecting and
testing with its own labels.

    PYTHONPATH=. python -m sci1.v10_main --camera front_120_h0.5 --fallback fallback-b
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import beta, binom

from .abc_compare import exact_upper
from .certify import _normal_upper, ppi_pp_upper
from .corner_route import STOP_SECONDS
from .two_stage import F, Eval2, World2
from .two_stage_select import candidate_set, exp_time
from . import v10

OUT = os.path.expanduser('~/sci1_runs/v10')
DELTA = 0.05
STAGES = ('pre', 'post', 'delay', 'stop')
SAME = ('A', 'B', 'L', 'Lrx', 'Lc', 'P', 'C', "C'", 'E', 'D', 'Aseq')
LADDER = ('A', 'Aseq', 'C', 'D')
OWN = ('log', 'log_corrected', 'logrx')
LABELS = {'main': ('near', 'near_log', 'near_logrx'), 'z15': ('near15', 'near_log15', 'near_logrx')}


def plan_stages(w, D, ST, plan):
    k = np.arange(w.K)
    delay = float((w.E[k, plan] / 365.0 * D.reshape(2, w.A)[w.ctype, plan]).sum())
    return dict(pre=float(ST[plan, 0].sum()), post=float(ST[plan, 1].sum()), delay=delay, stop=0.0)


def wsr_upper(z, alpha, grid=400):
    """Upper confidence bound for the mean of z in [0, 1] (betting, predictable plug-in bets)."""
    n = len(z)
    if n == 0:
        return 1.0
    i = np.arange(1, n + 1)
    mu = (0.5 + np.cumsum(z)) / (i + 1)
    s2 = (0.25 + np.cumsum((z - mu) ** 2)) / (i + 1)
    s2p = np.concatenate([[0.25], s2[:-1]])
    lam = np.sqrt(2 * np.log(1 / alpha) / (n * s2p))
    lo = float(z.mean())
    ms = np.linspace(lo, 1.0, grid)[1:-1]
    cap = 0.75 / (1 - ms)
    L = np.minimum(lam[:, None], cap[None, :])
    logk = np.log1p(L * (ms[None, :] - z[:, None])).sum(0)
    hit = np.flatnonzero(logk >= np.log(1 / alpha))
    return float(ms[hit[0]]) if len(hit) else 1.0


def e_upper(y, s_pair, s_extra, delta):
    """Exact two-term bound: P(y=1) = P(s=1) + P(y=1, s=0) - P(y=0, s=1) <= P(s=1) + P(y=1, s=0);
    Clopper-Pearson on the simulator labels (paired + extra) and on the paired misses, delta/2 each."""
    s_all = np.concatenate([s_pair, s_extra]).astype(int)
    miss = int((y.astype(bool) & ~s_pair.astype(bool)).sum())
    return float(min(1.0, exact_upper(int(s_all.sum()), len(s_all), delta / 2) + exact_upper(miss, len(y), delta / 2)))


_SEQ = {}


def seq_thresholds(n1, n2, p0, delta, d1):
    """(c1, c2): approve at look 1 if X1 <= c1, else at look 2 if X1 + X2 <= c2; the approval
    probability at p0 is <= delta (and smaller for p > p0)."""
    key = (n1, n2, round(p0, 12), delta, d1)
    if key in _SEQ:
        return _SEQ[key]
    cdf1 = binom.cdf(np.arange(n1 + 1), n1, p0)
    c1 = int(np.searchsorted(cdf1, d1, side='right')) - 1
    a1 = cdf1[c1] if c1 >= 0 else 0.0
    pmf1 = binom.pmf(np.arange(n1 + 1), n1, p0)
    cdf2 = binom.cdf(np.arange(n2 + 1), n2, p0)
    c2 = c1
    while True:
        c = c2 + 1
        x1 = np.arange(max(c1 + 1, 0), min(c, n1) + 1)
        tot = a1 + float((pmf1[x1] * cdf2[np.clip(c - x1, 0, n2)]).sum())
        if tot > delta or c > n1 + n2:
            break
        c2 = c
    _SEQ[key] = (c1, c2)
    return c1, c2


G = {}


def one_rep(r):
    g = G
    a, w, ev, D, ST, sub, fb, half = g['a'], g['w'], g['ev'], g['D'], g['ST'], g['sub'], g['fb'], g['half']
    Y, Lg, Lrx, S, LOST = g['Y'], g['L'], g['Lrx'], g['S'], g['LOST']
    rng = np.random.default_rng(a.seed * 7777 + r * 101 + g['N'])
    N = g['N']
    idx = rng.choice(half, a.dev_n, replace=False)
    yd, ld, lrd = Y[..., idx], Lg[..., idx], Lrx[..., idx]
    d_cal = float(ld.sum() / max(yd.sum(), 1))
    Dd = np.maximum(0.0, LOST[..., idx].mean(-1)).reshape(-1)
    qd = {'verified': yd.mean(-1).reshape(-1), 'log': ld.mean(-1).reshape(-1), 'logrx': lrd.mean(-1).reshape(-1)}
    qd['log_corrected'] = np.minimum(qd['log'] / max(d_cal, 1e-6), 1.0)
    routes = {}
    for lab in ('verified', 'log', 'log_corrected', 'logrx'):
        cs = [p for _, p in candidate_set(w, qd[lab], 1.0, sub, True)]
        et = [exp_time(w, p, qd[lab], Dd, N, DELTA, fb['time'], 1.0) for p in cs]
        routes[lab] = cs[int(np.argmin(et))]
    for M in a.M:
        if M != 1.0:
            cs = [p for _, p in candidate_set(w, qd['verified'], M, sub, True)]
            et = [exp_time(w, p, qd['verified'], Dd, N, DELTA, fb['time'], M) for p in cs]
            routes[f'M{M:g}'] = cs[int(np.argmin(et))]
    pk = w.E[:, 0] / w.E[:, 0].sum()
    kv = rng.choice(w.K, 6 * N, p=pk)
    iv = rng.integers(half, Y.shape[2], 6 * N)
    ke = rng.choice(w.K, 5 * N, p=pk)
    ie = rng.integers(half, Y.shape[2], 5 * N)

    def lab_of(plan, kk, ii, arr):
        return arr[w.ctype[kk], plan[kk], ii]

    rec = {}
    fbst = fb['stages']

    def put(name, ok, plan, nver=None):
        st = plan_stages(w, D, ST, plan) if ok else fbst
        rec[name] = dict(approved=bool(ok), risk=ev.risk(plan) if ok else fb['risk'],
                         route_risk=ev.risk(plan), nver=nver, **st)

    plan = routes['verified']
    Ws = w.W(plan).sum()
    y = lab_of(plan, kv, iv, Y)
    l = lab_of(plan, kv, iv, Lg)
    lrx = lab_of(plan, kv, iv, Lrx)
    le = lab_of(plan, ke, ie, Lg)
    yN, lN = y[:N], l[:N]
    ups = {'A': exact_upper(int(yN.sum()), N),
           'B': _normal_upper(yN.mean(), yN.astype(float).var(ddof=1) / N, DELTA),
           'L': exact_upper(int(lN.sum()), N),
           'Lrx': exact_upper(int(lrx[:N].sum()), N),
           'Lc': exact_upper(int(lN.sum()), N) / max(d_cal, 1e-6),
           'P': yN.mean(),
           'C': ppi_pp_upper(np.concatenate([lN, le]), yN.astype(float), lN, DELTA),
           'D': exact_upper(int(y.sum()), len(y))}
    if S is not None:
        s = lab_of(plan, kv, iv, S)[:N]
        se = lab_of(plan, ke, ie, S)
        ups["C'"] = ppi_pp_upper(np.concatenate([s, se]), yN.astype(float), s, DELTA)
        ups['E'] = e_upper(yN, s, se, DELTA)
    for k, up in ups.items():
        put(k, up * Ws <= F, plan, nver=N if k not in ('D',) else 6 * N)
    # two-look sequential exact test
    c1, c2 = seq_thresholds(N, 2 * N, min(F / Ws, 1.0), DELTA, DELTA / 2)
    x1 = int(yN.sum())
    if x1 <= c1:
        put('Aseq', True, plan, nver=N)
    else:
        put('Aseq', int(y[:3 * N].sum()) <= c2, plan, nver=3 * N)
    # ladder: baseline rung with its own one-off campaign (independent encounters)
    base = np.full(w.K, g['base'])
    Wb = w.W(base).sum()
    yb = lab_of(base, ke[:N], ie[:N], Y)
    base_ok = exact_upper(int(yb.sum()), N) * Wb <= F
    rec['base_ok'] = bool(base_ok)
    for k in LADDER:
        if k not in rec:
            continue
        r0 = rec[k]
        if r0['approved'] or not base_ok:
            rec[k + '+lad'] = dict(r0, rung='route' if r0['approved'] else 'fallback')
        else:
            st = plan_stages(w, D, ST, base)
            rec[k + '+lad'] = dict(approved=True, risk=ev.risk(base), route_risk=r0['route_risk'], nver=r0['nver'],
                                   rung='baseline', **st)
    # margin sweep (A only)
    for M in a.M:
        if M != 1.0:
            pm = routes[f'M{M:g}']
            ym = lab_of(pm, kv[:N], iv[:N], Y)
            put(f'A@M{M:g}', exact_upper(int(ym.sum()), N) * w.W(pm).sum() <= F, pm, nver=N)
    # own route, own labels
    for lab, arr in (('log', Lg), ('log_corrected', Lg), ('logrx', Lrx)):
        pl = routes[lab]
        x = int(lab_of(pl, kv[:N], iv[:N], arr).sum())
        up = exact_upper(x, N) / (max(d_cal, 1e-6) if lab == 'log_corrected' else 1.0)
        put(lab, up * w.W(pl).sum() <= F, pl, nver=N)
    rec['d_cal'] = d_cal
    return rec


def summarise(recs, keys):
    out = {}
    for k in keys:
        rs = [r[k] for r in recs if k in r]
        if not rs:
            continue
        appr = np.array([x['approved'] for x in rs])
        tot = np.array([sum(x[s] for s in STAGES) for x in rs])
        out[k] = dict(approved=float(appr.mean()),
                      false_cert=float(np.mean([x['approved'] and x['risk'] > F for x in rs])),
                      total=float(tot.mean()), total_se=float(tot.std(ddof=1) / np.sqrt(len(tot))),
                      route_risk=float(np.median([x['route_risk'] for x in rs])),
                      nver=float(np.mean([x['nver'] or 0 for x in rs])),
                      **{s: float(np.mean([x[s] for x in rs])) for s in STAGES})
        if k.endswith('+lad'):
            out[k]['rung_baseline'] = float(np.mean([x.get('rung') == 'baseline' for x in rs]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='front_120_h0.5')
    ap.add_argument('--variant', default='gz+extrap')
    ap.add_argument('--sim-variant', default='ideal+extrap|react1.5')
    ap.add_argument('--no-sim', action='store_true')
    ap.add_argument('--labels', default='main', choices=tuple(LABELS))
    ap.add_argument('--lag', type=float, nargs=2, default=(0.0, v10.LAG))
    ap.add_argument('--fallback', default='fallback-b')
    ap.add_argument('--fb-time', type=float, default=None)
    ap.add_argument('--fb-risk', type=float, default=None)
    ap.add_argument('--N', type=int, nargs='*', default=[1000, 3000])
    ap.add_argument('--M', type=float, nargs='*', default=[1.0, 1.2, 1.5, 2.0])
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--jobs', type=int, default=7)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--dev-n', type=int, default=10000)
    ap.add_argument('--tag', default='')
    ap.add_argument('--extra', default='{}', help='JSON overrides for the scenario (e.g. B2-W), all pools')
    ap.add_argument('--b2w', action='store_true', help='start from v10.B2W_MAIN, then --extra')
    a = ap.parse_args(argv)
    t0 = time.time()
    named = v10.actions()
    names = [n for n, _ in named]
    pre, post = v10.times(named)
    T, ST = pre + post, np.stack([pre, post], 1)
    lag = tuple(a.lag)
    extra = {**(v10.B2W_MAIN if a.b2w else {}), **json.loads(a.extra)}
    truth = v10.pool(a.camera, a.variant, v10.truth_seeds(a.seed), named, a.jobs, lag=lag, extra=extra)
    prior = v10.pool(a.camera, a.variant, v10.prior_seeds(a.seed), named, a.jobs, lag=lag, extra=extra)
    sim = None if a.no_sim else v10.pool(a.camera, a.sim_variant, v10.prior_seeds(a.seed), named, a.jobs, lag=lag,
                                         extra=extra)
    yk, lk, rk = LABELS[a.labels]
    q = truth[yk].mean(-1).reshape(-1)
    D = np.maximum(0.0, truth['lost'].mean(-1)).reshape(-1)
    w = World2(names, T, a.seed, lag[1] - lag[0])
    ev = Eval2(w, q, D)
    sub = list(range(len(names)))
    refs = {}
    for fn in ('fallback-a', 'fallback-b', v10.BASELINE, 'crawl'):
        p = np.full(w.K, names.index(fn))
        refs[fn] = dict(plan_stages(w, D, ST, p), risk=ev.risk(p))
    crawl = np.full(w.K, names.index('crawl'))
    st = plan_stages(w, D, ST, crawl)
    st['stop'] = w.K * STOP_SECONDS - st['pre'] - st['post']     # STOP_SECONDS = crawl pass + 2 s per corner
    refs['stop-confirm (v9)'] = dict(st, risk=ev.risk(crawl))
    if a.fallback == 'auto':   # fastest of these with true annual risk <= F, else the safest
        cand = [c for c in ('fallback-b', 'fallback-a', 'crawl', 'creep') if c in names]
        ok = [c for c in cand if ev.risk(np.full(w.K, names.index(c))) <= F]
        a.fallback = min(ok, key=lambda c: ev.time(np.full(w.K, names.index(c)))) if ok else \
            min(cand, key=lambda c: ev.risk(np.full(w.K, names.index(c))))
        print('fallback (auto):', a.fallback, flush=True)
    if a.fallback in names:
        fbp = np.full(w.K, names.index(a.fallback))
        fb = dict(stages=plan_stages(w, D, ST, fbp), risk=ev.risk(fbp))
    elif a.fallback == 'stop':
        fb = dict(stages={k: refs['stop-confirm (v9)'][k] for k in STAGES}, risk=refs['stop-confirm (v9)']['risk'])
    else:   # phantom or other: time and risk given
        fb = dict(stages=dict(pre=a.fb_time, post=0.0, delay=0.0, stop=0.0), risk=a.fb_risk)
    fb['time'] = sum(fb['stages'][s] for s in STAGES)
    po = w.plan_for(q, F, sub)
    if po is not None:
        refs['oracle per-corner'] = dict(plan_stages(w, D, ST, po), risk=ev.risk(po))
    unif = [j for j in sub if ev.risk(np.full(w.K, j)) <= F]
    if unif:
        ju = min(unif, key=lambda j: ev.time(np.full(w.K, j)))
        refs['oracle uniform'] = dict(plan_stages(w, D, ST, np.full(w.K, ju)), risk=ev.risk(np.full(w.K, ju)),
                                      action=names[ju])
    G.update(a=a, w=w, ev=ev, D=D, ST=ST, sub=sub, fb=fb, half=prior['near'].shape[2] // 2,
             Y=prior[yk], L=prior[lk], Lrx=prior[rk], S=None if sim is None else sim[yk], LOST=prior['lost'],
             base=names.index(v10.BASELINE))
    tag = f'{a.camera}_{a.variant}_{a.labels}_lag{lag[0]:g}-{lag[1]:g}_{a.fallback}{a.tag}'
    result = dict(extra=extra, camera=a.camera, variant=a.variant, labels=a.labels, lag=lag, fallback=a.fallback,
                  fallback_time=fb['time'], fallback_risk=fb['risk'], refs=refs, names=names, T=T.tolist(), runs={})
    keys = list(SAME) + [k + '+lad' for k in LADDER] + [f'A@M{m:g}' for m in a.M if m != 1.0] + list(OWN)
    for N in a.N:
        G['N'] = N
        with Pool(a.jobs) as p:
            recs = p.map(one_rep, range(a.reps), chunksize=1)
        summ = summarise(recs, keys)
        result['runs'][str(N)] = dict(summary=summ, base_ok=float(np.mean([r['base_ok'] for r in recs])),
                                      d_cal=float(np.mean([r['d_cal'] for r in recs])), records=recs)
        print(f'-- {tag} N = {N} ({a.reps} reps; fallback {fb["time"]:.0f}s risk {fb["risk"]:.2f}; '
              f'baseline campaign passes {100 * result["runs"][str(N)]["base_ok"]:.0f}%)  [s/day]')
        print(f"  {'method':14s} {'appr':>6s} {'false':>6s} {'nver':>6s} {'pre':>6s} {'post':>6s} {'delay':>6s} "
              f"{'stop':>5s} {'total':>6s}")
        for k, s_ in summ.items():
            print(f"  {k:14s} {100 * s_['approved']:5.1f}% {100 * s_['false_cert']:5.1f}% {s_['nver']:6.0f} "
                  f"{s_['pre']:6.0f} {s_['post']:6.0f} {s_['delay']:6.1f} {s_['stop']:5.0f} {s_['total']:6.0f}", flush=True)
    for k, r in refs.items():
        print(f"  ref {k:22s} {sum(r[s] for s in STAGES):6.0f}s  risk {r['risk']:.2f}")
    path = f'{OUT}/main_{tag}.json'
    json.dump(result, open(path, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'wrote {path} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
