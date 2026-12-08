"""
SCI-1 v11: certify on staged conflicts instead of random encounters (direction A), and the
certifiability frontier (direction B).

Decomposition (per corner k with action a_k, corner type t_k):
    q_k = P(C_k) * P(H | C_k) + P(H and not C_k)
    C_k = the worker's position s at the robot's mouth time lies in the route's conflict window
          (inattentive stratum and attentive stratum, each its own window inside the +-3 m scope)
P(C_k) = sum_strata P(stratum | t) * |window| / 6 m comes from worker-only data (CCTV positions and
attention, large and free); the windows are design inputs from the dev half of the prior pool
(hazardous meeting positions +- margin). The certificate assumes P(H and not C) = 0; its leakage
is measured on the truth pool and enters the true risk, so any leakage shows up as false approval.

Staged trials: corner k is drawn with probability prop. to E_k P(C_k), the worker is inattentive and
arrives uniformly in the window (an episode from the C subset of the verification half). With x
hazards in n trials, annual risk <= Z * CP_upper(x, n), Z = sum_k E_k P(C_k): exact, finite sample.

Methods per repetition (common random numbers): encounter-based A, Aseq, B, P, C (PPI++), and
conflict-based SC (exact) and SCseq (two looks, n then 3n). Proposals: test-aware for the
encounter test (A power) and for the conflict test (SC power), plus the budget-edge proposal (same
route for every method). Tier 'exact' is the world model without error (frontier, direction B).

    PYTHONPATH=. python -m sci1.v11_conflict --camera ring4_87_h0.5
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import binom

from .abc_compare import exact_upper
from .certify import _normal_upper, ppi_pp_upper
from .two_stage import F, Eval2, World2
from .two_stage_select import candidate_set, exp_time
from .v10_main import seq_thresholds
from . import v10
from . import two_stage

OUT = os.path.expanduser('~/sci1_runs/b2w_run/conflict')
DELTA = 0.05
SIGMA = 0.3
MARGIN = 0.5                       # m, around the hazardous meeting positions of the dev half
TIERS = ('exact', 'b1.0', 'b0.5')
MODES = ('aware', 'edge', 'pc')
OUT_RATIO = 0.75          # side-leg 1.5-3 m encounters per in-scope encounter (375 / 500)
LAMBDAS = np.geomspace(1e-1, 1e5, 60)
METHODS = ('A', 'Aseq', 'B', 'P', 'C', 'SC', 'SCseq', 'SCseq_lad')
LADDER = ('fallback-b', 'go>crawl@-0.5')   # v13.3 fixed-sequence ladder: stop-and-confirm, then late-decel baseline
G = {}


def sc_threshold(n, Z):
    """Largest x with Z * CP_upper(x, n) <= F (-1 if none)."""
    c = -1
    for x in range(n + 1):
        if Z * exact_upper(x, n, DELTA) <= F:
            c = x
        else:
            break
    return c


def Zof(plan):
    g = G
    w = g['w']
    k = np.arange(w.K)
    return float((w.E[k, plan] * g['PC'][w.ctype, plan]).sum())


def _thr_normal(n, thr):
    """Largest x whose normal upper bound passes (proxy for B and the CLT methods)."""
    from scipy.stats import norm
    z, c = norm.ppf(1 - DELTA), -1
    for x in range(n + 1):
        ph = x / n
        if ph + z * np.sqrt(max(ph * (1 - ph), 1e-12) / n) <= thr:
            c = x
        else:
            break
    return c


def pass_prob(kind, plan, q_hat, n):
    """Pass probability of test ``kind`` on ``plan`` if the rates were q_hat."""
    g = G
    w = g['w']
    Ws = w.W(plan).sum()
    pred = float(w.W(plan) @ q_hat)
    if kind in ('SC', 'SCseq'):
        Z = Zof(plan)
        pr = min(pred / Z, 1.0)
        if kind == 'SC':
            c = sc_threshold(n, Z)
            return binom.cdf(c, n, pr) if c >= 0 else 0.0
        c1, c2 = seq_thresholds(n, 2 * n, min(F / Z, 1.0), DELTA, DELTA / 2)
        return _seq_pass(c1, c2, n, pr)
    pr = pred / Ws
    if kind == 'A':
        c = max([x for x in range(n + 1) if exact_upper(x, n) * Ws <= F] or [-1])
        return binom.cdf(c, n, pr) if c >= 0 else 0.0
    if kind == 'Aseq':
        c1, c2 = seq_thresholds(n, 2 * n, min(F / Ws, 1.0), DELTA, DELTA / 2)
        return _seq_pass(c1, c2, n, pr)
    if kind == 'B':
        c = _thr_normal(n, F / Ws)
        return binom.cdf(c, n, pr) if c >= 0 else 0.0
    if kind == 'P':
        return binom.cdf(int(np.floor(F / Ws * n + 1e-9)), n, pr)
    raise ValueError(kind)


def percorner_plans(q_hat):
    """Per-corner combinations proposed from q_hat (the world model's rates): for each Lagrange
    multiplier every corner takes the action minimising daily seconds + lambda * annual hazards."""
    g = G
    w = g['w']
    nT = len(v10.TYPES)
    qm = q_hat.reshape(nT, -1)
    Dm = g['D'].reshape(nT, -1)
    R = w.E * qm[w.ctype]
    T = w.T[None, :] + w.E / two_stage.DAYS * Dm[w.ctype]
    out = {}
    for lam in LAMBDAS:
        p = np.argmin(T + lam * R, axis=1)
        if len(set(p.tolist())) > 1:
            out[p.tobytes()] = p
    return list(out.values())


def propose(q_hat, N, kind, extra_plans=()):
    """kind 'edge': the fastest uniform route predicted within F (same for every method); otherwise
    test-aware for test ``kind``: the smallest predicted expected time; if no candidate can pass,
    the fallback (no arbitrary pick)."""
    g = G
    w, sub = g['w'], g['sub']
    if kind == 'edge':
        ok = [j for j in sub if float(w.W(np.full(w.K, j)) @ q_hat) <= F]
        return np.full(w.K, min(ok, key=lambda j: w.free(np.full(w.K, j)))) if ok else g['fb_plan']
    best, bt = g['fb_plan'], g['fb_time']
    for p in list(g['uni_plans']) + list(extra_plans):
        if float(w.W(p) @ q_hat) > 2 * F:
            continue
        pp = pass_prob(kind, p, q_hat, N)
        et = pp * (w.free(p) + w.enc_time(p, g['D'])) + (1 - pp) * g['fb_time']
        if et < bt - 1e-9:
            best, bt = p, et
    return best


def one_rep(args):
    r, tier, N = args
    g = G
    w, ev, Y, Lg = g['w'], g['ev'], g['Y'], g['L']
    half, npool = g['half'], Y.shape[2]
    rng = np.random.default_rng([g['seed'], r, N, TIERS.index(tier), 11])
    if tier == 'exact':
        q_hat = g['q']
    else:
        q_hat = np.minimum(g['q'] * float(tier[1:]) * rng.lognormal(0.0, SIGMA, g['q'].shape), 1.0)
    pk = w.E[:, 0] / w.E[:, 0].sum()
    kv, iv = rng.choice(w.K, 3 * N, p=pk), rng.integers(half, npool, 3 * N)
    ke, ie = rng.choice(w.K, 5 * N, p=pk), rng.integers(half, npool, 5 * N)
    u_corner, u_ep = rng.random(3 * N), rng.random(3 * N)

    def put(rec, name, plan, approved, nv, nlog=0):
        ex = plan if approved else g['fb_plan']
        rec[name] = dict(approved=bool(approved), false=bool(approved and ev.risk(plan) > F),
                         route_risk=ev.risk(plan), risk=ev.risk(ex), time=ev.time(ex), nver=nv, nlog=nlog,
                         risk_out=(OUT_RATIO * float(w.W(ex) @ g['q_out'])) if g.get('q_out') is not None else float('nan'),
                         ncorner_acts=len(set(ex.tolist())))

    def enc_tests(rec, plan, which):
        Ws = w.W(plan).sum()
        y = Y[w.ctype[kv], plan[kv], iv]
        yN = y[:N]
        if 'A' in which:
            put(rec, 'A', plan, exact_upper(int(yN.sum()), N) * Ws <= F, N)
            c1, c2 = seq_thresholds(N, 2 * N, min(F / Ws, 1.0), DELTA, DELTA / 2)
            x1 = int(yN.sum())
            put(rec, 'Aseq', plan, x1 <= c1 or int(y.sum()) <= c2, N if (x1 <= c1 or x1 > c2) else 3 * N)
        if 'C' in which:
            l = Lg[w.ctype[kv], plan[kv], iv][:N]
            le = Lg[w.ctype[ke], plan[ke], ie]
            put(rec, 'B', plan, _normal_upper(yN.mean(), yN.astype(float).var(ddof=1) / N, DELTA) * Ws <= F, N)
            put(rec, 'P', plan, float(yN.mean()) * Ws <= F, N)
            put(rec, 'C', plan, ppi_pp_upper(np.concatenate([l, le]), yN.astype(float), l, DELTA) * Ws <= F,
                N, 6 * N)

    def sc_tests(rec, plan):
        k = np.arange(w.K)
        rk = w.E[k, plan] * g['PC'][w.ctype, plan]
        Z = rk.sum()
        cdf = np.cumsum(rk / Z)
        kk = np.minimum(np.searchsorted(cdf, u_corner), w.K - 1)
        y = np.empty(3 * N, bool)
        for i, kc in enumerate(kk):
            t, a = w.ctype[kc], plan[kc]
            y[i] = g['Ysc'][t, a, _cpick(g, t, a, u_ep[i])]
        x1 = int(y[:N].sum())
        put(rec, 'SC', plan, Z * exact_upper(x1, N) <= F, N)
        c1, c2 = seq_thresholds(N, 2 * N, min(F / Z, 1.0), DELTA, DELTA / 2)
        put(rec, 'SCseq', plan, x1 <= c1 or int(y.sum()) <= c2, N if (x1 <= c1 or x1 > c2) else 3 * N)

    def sc_pass(plan, uc, ue):
        k = np.arange(w.K)
        rk = w.E[k, plan] * g['PC'][w.ctype, plan]
        Z = rk.sum()
        kk = np.minimum(np.searchsorted(np.cumsum(rk / Z), uc), w.K - 1)
        y = np.array([g['Ysc'][w.ctype[kc], plan[kc], _cpick(g, w.ctype[kc], plan[kc], ue[i])] for i, kc in enumerate(kk)])
        c1, c2 = seq_thresholds(N, 2 * N, min(F / Z, 1.0), DELTA, DELTA / 2)
        x1 = int(y[:N].sum())
        return (x1 <= c1 or int(y.sum()) <= c2), (N if (x1 <= c1 or x1 > c2) else 3 * N)

    # fixed-sequence ladder (v13.3): LADDER levels from safest to fastest, then the proposed route, each tested
    # at DELTA on its own staged trials; stop at the first failure and deploy the last passed (FWER <= DELTA).
    # Nothing passes -> LADDER[0] runs uncertified. No truth is used to pick the baseline.
    names = g['names']
    rl = np.random.default_rng([g['seed'], r, N, TIERS.index(tier), 29])
    lv = [np.full(w.K, names.index(c)) for c in LADDER if c in names]
    lv_res = []
    for p_ in lv:
        if lv_res and not lv_res[-1][0]:
            break
        lv_res.append(sc_pass(p_, rl.random(3 * N), rl.random(3 * N)))

    def ladder(rec, plan, approved_route, nv_route):
        nv = sum(x[1] for x in lv_res)
        npass = 0
        for ok, _ in lv_res:
            if not ok:
                break
            npass += 1
        top = npass == len(lv)
        dup = any(np.array_equal(plan, p_) for p_ in lv)
        if top and not dup:
            nv += nv_route
        route_ok = top and not dup and approved_route
        ex = plan if route_ok else (lv[npass - 1] if npass else lv[0])
        rec['SCseq_lad'] = dict(approved=bool(route_ok), base_ok=bool(top), uncert=bool(npass == 0),
                                false=bool((route_ok or npass > 0) and ev.risk(ex) > F), route_risk=ev.risk(plan),
                                risk=ev.risk(ex), time=ev.time(ex), nver=nv, nlog=0, risk_out=float('nan'),
                                ncorner_acts=len(set(ex.tolist())))

    out = {}
    for mode, extra_plans in (('aware', ()),) + ((('pc', percorner_plans(q_hat)),) if g.get('pc') else ()):
        out[mode] = run_mode(extra_plans, enc_tests, sc_tests, q_hat, N)
        ladder(out[mode], propose(q_hat, N, 'SCseq', extra_plans), out[mode]['SCseq']['approved'],
               out[mode]['SCseq']['nver'])
    pl = propose(q_hat, N, 'edge')
    rec = {}
    enc_tests(rec, pl, 'AC')
    sc_tests(rec, pl)
    rec['prop'] = {k: ev.risk(pl) for k in ('A', 'Aseq', 'B', 'P', 'SC', 'SCseq')}
    ladder(rec, pl, rec['SCseq']['approved'], rec['SCseq']['nver'])
    out['edge'] = rec
    return out


def run_mode(extra_plans, enc_tests, sc_tests, q_hat, N):
    ev = G['ev']
    rec = {}
    plans = {k: propose(q_hat, N, k, extra_plans) for k in ('A', 'Aseq', 'B', 'P', 'SC', 'SCseq')}
    tmp = {}
    enc_tests(tmp, plans['A'], 'A')
    rec['A'] = tmp['A']
    tmp = {}
    enc_tests(tmp, plans['Aseq'], 'A')
    rec['Aseq'] = tmp['Aseq']
    tmp = {}
    enc_tests(tmp, plans['B'], 'C')
    rec['B'], rec['C'] = tmp['B'], tmp['C']
    tmp = {}
    enc_tests(tmp, plans['P'], 'C')
    rec['P'] = tmp['P']
    tmp = {}
    sc_tests(tmp, plans['SC'])
    rec['SC'] = tmp['SC']
    tmp = {}
    sc_tests(tmp, plans['SCseq'])
    rec['SCseq'] = tmp['SCseq']
    rec['prop'] = {k: ev.risk(v) for k, v in plans.items()}
    return rec


def summarise(recs, mode):
    rows = {}
    for m in METHODS:
        rs = [r[mode][m] for r in recs]
        rows[m] = {k: float(np.mean([x[k] for x in rs])) for k in ('approved', 'false', 'time', 'risk', 'nver', 'nlog',
                                                                     'risk_out', 'ncorner_acts')}
        for k in ('base_ok', 'uncert'):
            if k in rs[0]:
                rows[m][k] = float(np.mean([x[k] for x in rs]))
        rows[m]['deployed_over'] = float(np.mean([x['risk'] > F for x in rs]))
        tt = np.array([x['time'] for x in rs])
        rows[m]['time_se'] = float(tt.std(ddof=1) / np.sqrt(len(tt)))
    over = {k: float(np.mean([r[mode]['prop'][k] > F for r in recs])) for k in recs[0][mode]['prop']}
    return rows, over


def frontier(q, ev, w, Ns):
    """Direction B: with the true rates known, the best expected daily time each exact test allows
    at each N (uniform routes; pass probability exact), and the largest annual risk passing with
    probability >= 0.5 / 0.8 under the encounter test."""
    g = G
    res = {}
    for N in Ns:
        best = {}
        for j in g['sub']:
            plan = np.full(w.K, j)
            Ws = w.W(plan).sum()
            p_enc = q_rate = float(w.W(plan) @ q) / Ws
            cA = max([x for x in range(N + 1) if exact_upper(x, N) * Ws <= F] or [-1])
            pA = binom.cdf(cA, N, p_enc) if cA >= 0 else 0.0
            Z = Zof(plan)
            cS = sc_threshold(N, Z)
            pS = binom.cdf(cS, N, min(float(w.W(plan) @ q) / Z, 1.0)) if cS >= 0 else 0.0
            c1, c2 = seq_thresholds(N, 2 * N, min(F / Ws, 1.0), DELTA, DELTA / 2)
            pAs = _seq_pass(c1, c2, N, q_rate)
            d1, d2 = seq_thresholds(N, 2 * N, min(F / Z, 1.0), DELTA, DELTA / 2)
            pSs = _seq_pass(d1, d2, N, min(float(w.W(plan) @ q) / Z, 1.0))
            t, fb = ev.time(plan), g['fb_time']
            if ev.risk(plan) > F:
                continue
            for m, p in (('A', pA), ('Aseq', pAs), ('SC', pS), ('SCseq', pSs)):
                et = p * t + (1 - p) * fb
                if m not in best or et < best[m][0]:
                    best[m] = (et, g['names'][j], p, ev.risk(plan))
        res[N] = best
    return res


def _seq_pass(c1, c2, n, p):
    s = binom.cdf(c1, n, p) if c1 >= 0 else 0.0
    for x1 in range(max(c1 + 1, 0), c2 + 1):
        s += binom.pmf(x1, n, p) * binom.cdf(c2 - x1, 2 * n, p)
    return float(s)


def _cpick(g, t, a, u):
    """One staged-conflict episode: stratum (inattentive / attentive) with probability proportional
    to its share of P(C), then uniform within the stratum, from one uniform u."""
    fin = g['Cfin'][t, a]
    if u < fin or len(g['Catt'][t][a]) == 0:
        idx, v = g['Cin'][t][a], min(u / max(fin, 1e-12), 1 - 1e-12)
    else:
        idx, v = g['Catt'][t][a], (u - fin) / (1 - fin)
    return idx[int(v * len(idx))]


def size_test(a, tag):
    """Gate 1: fixed uniform routes; the budget is set to (true annual risk) / r, so r > 1 means the
    route is over budget (approval = false approval, must be <= delta for the exact methods)."""
    g = G
    w, ev, Y, Lg = g['w'], g['ev'], g['Y'], g['L']
    half, npool = g['half'], Y.shape[2]
    names = g['names']
    order = sorted(range(len(names)), key=lambda j: ev.time(np.full(w.K, j)))
    routes = [j for j in order if 4.0 <= ev.risk(np.full(w.K, j)) <= 14.0][:4]
    rs = (0.7, 1.0, 1.1, 1.25, 1.5)
    pk = w.E[:, 0] / w.E[:, 0].sum()
    out = {}
    for j in routes:
        plan = np.full(w.K, j)
        Ws, Z, risk = w.W(plan).sum(), Zof(plan), ev.risk(plan)
        k = np.arange(w.K)
        rk = w.E[k, plan] * g['PC'][w.ctype, plan]
        for N in a.N:
            rng = np.random.default_rng([a.seed, j, N, 99])
            R = a.size_reps
            kv, iv = rng.choice(w.K, (R, 3 * N), p=pk), rng.integers(half, npool, (R, 3 * N))
            ke, ie = rng.choice(w.K, (R, 5 * N), p=pk), rng.integers(half, npool, (R, 5 * N))
            y = Y[w.ctype[kv], j, iv]
            l, le = Lg[w.ctype[kv], j, iv][:, :N], Lg[w.ctype[ke], j, ie]
            kc = rng.choice(w.K, (R, 3 * N), p=rk / Z)
            ys = np.empty((R, 3 * N), bool)
            for t in range(len(v10.TYPES)):
                m = w.ctype[kc] == t
                ys[m] = g['Ysc'][t, j, [_cpick(g, t, j, u) for u in rng.random(m.sum())]]
            xA, xA3, xS, xS3 = y[:, :N].sum(1), y.sum(1), ys[:, :N].sum(1), ys.sum(1)
            ppi = np.array([ppi_pp_upper(np.concatenate([l[i], le[i]]), y[i, :N].astype(float), l[i], DELTA)
                            for i in range(R)])
            nrm = np.array([_normal_upper(y[i, :N].mean(), y[i, :N].astype(float).var(ddof=1) / N, DELTA)
                            for i in range(R)])
            cpA = np.array([exact_upper(x, N) for x in range(N + 1)])
            p_hat = float(ys.mean())
            print(f'   [diag] {names[j][:30]:30s} N={N:4d} p_conflict_hat {p_hat:.5f} risk/Z {risk / Z:.5f} '
                  f'ratio {p_hat * Z / risk:.4f}', flush=True)
            for r in rs:
                B = risk / r
                c1, c2 = seq_thresholds(N, 2 * N, min(B / Ws, 1.0), DELTA, DELTA / 2)
                d1, d2 = seq_thresholds(N, 2 * N, min(B / Z, 1.0), DELTA, DELTA / 2)
                res = dict(A=float((cpA[xA] * Ws <= B).mean()),
                           Aseq=float(((xA <= c1) | (xA3 <= c2)).mean()),
                           B=float((nrm * Ws <= B).mean()), P=float((y[:, :N].mean(1) * Ws <= B).mean()),
                           C=float((ppi * Ws <= B).mean()),
                           SC=float((Z * cpA[xS] <= B).mean()),
                           SCseq=float(((xS <= d1) | (xS3 <= d2)).mean()))
                res['SCseq_exact_at_p_hat'] = _seq_pass(d1, d2, N, p_hat)
                # anchored at the conflict pool's own rate (removes the truth-pool / conflict-pool
                # finite-sample mismatch): exact size of SC / SCseq exactly at r x the boundary
                Ba = p_hat * Z / r
                e1, e2 = seq_thresholds(N, 2 * N, min(Ba / Z, 1.0), DELTA, DELTA / 2)
                res['SCseq_exact_anchored'] = _seq_pass(e1, e2, N, p_hat)
                cA = int((Z * cpA <= Ba).sum()) - 1
                res['SC_exact_anchored'] = float(binom.cdf(cA, N, p_hat)) if cA >= 0 else 0.0
                cS = int((Z * cpA <= B).sum()) - 1
                res['SC_exact_at_p_hat'] = float(binom.cdf(cS, N, p_hat)) if cS >= 0 else 0.0
                out[f'{names[j]}|{N}|{r}'] = res
                print(f'   {names[j][:30]:30s} risk {risk:5.2f} N={N:4d} r={r:4.2f}  ' +
                      ' '.join(f'{m} {100 * v:5.1f}' for m, v in res.items()), flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f'size_{tag}.json')
    json.dump(out, open(path, 'w'), indent=1)
    print(f'wrote {path}')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='ring4_87_h0.5')
    ap.add_argument('--variant', default='gz+extrap|ireact2')
    ap.add_argument('--extra', default='{}')
    ap.add_argument('--tiers', nargs='*', default=list(TIERS))
    ap.add_argument('--N', type=int, nargs='*', default=[50, 75, 100, 150, 200, 300])
    ap.add_argument('--reps', type=int, default=400)
    ap.add_argument('--jobs', type=int, default=11)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--tag', default='')
    ap.add_argument('--truth-n', type=int, default=4)
    ap.add_argument('--prior-n', type=int, default=6)
    ap.add_argument('--lab-variant', default=None,
                    help='variant of the staged-conflict worker (e.g. a dummy cart: ...|att0|ireact0); '
                         'the certificate is then computed from lab trials, the true risk from the field')
    ap.add_argument('--window', default='dev', choices=('dev', 'full'),
                    help="conflict windows: 'dev' = hazardous positions of the dev half +- margin; 'full' = the "
                         "whole certificate scope (no leakage inside the scope by construction)")
    ap.add_argument('--size-test', action='store_true', help='fixed routes, budget = risk / r: approval rates')
    ap.add_argument('--size-reps', type=int, default=2000)
    ap.add_argument('--percorner', action='store_true',
                    help="add mode 'pc': proposals also from per-corner combinations built from the world model's rates")
    ap.add_argument('--out-scope', action='store_true',
                    help='also simulate the side-leg 1.5-3 m segment (outside the certificate) and record the '
                         'executed plan\'s out-of-scope annual hazards')
    a = ap.parse_args(argv)
    t0 = time.time()
    named = v10.actions()
    names = [n for n, _ in named]
    pre, post = v10.times(named)
    extra = {**v10.B2W_MAIN, **json.loads(a.extra)}
    truth = v10.pool(a.camera, a.variant, v10.truth_seeds(a.seed, a.truth_n), named, a.jobs, extra=extra)
    prior = v10.pool(a.camera, a.variant, v10.prior_seeds(a.seed, a.prior_n), named, a.jobs, extra=extra)
    lab = None if a.lab_variant is None else \
        v10.pool(a.camera, a.lab_variant, v10.prior_seeds(a.seed, a.prior_n), named, a.jobs, extra=extra)
    q = truth['near'].mean(-1).reshape(-1)
    D = np.maximum(0.0, truth['lost'].mean(-1)).reshape(-1)
    w = World2(names, pre + post, a.seed, v10.exposure_seconds(a.camera, a.variant, extra),
               total=v10.exposure_total(a.camera, a.variant, extra))
    ev = Eval2(w, q, D)
    cand = [c for c in ('fallback-b', 'fallback-a', 'crawl') if c in names]
    okf = [c for c in cand if ev.risk(np.full(w.K, names.index(c))) <= F]
    fbn = min(okf, key=lambda c: ev.time(np.full(w.K, names.index(c)))) if okf else \
        min(cand, key=lambda c: ev.risk(np.full(w.K, names.index(c))))
    fb_plan = np.full(w.K, names.index(fbn))

    # conflict design from the dev half of the prior pool; P(inattentive | type) from all its episodes
    half = prior['near'].shape[2] // 2
    nT, nA = len(v10.TYPES), len(names)
    inatt = ~prior['attentive']
    p_in = inatt.mean(1)
    M0, M1 = extra['meet_window']
    wid = M1 - M0

    def window(h, pos):
        if a.window == 'full':
            return (M0, M1)
        if not h.any():
            return (-MARGIN, MARGIN)
        return (max(M0, pos[h].min() - MARGIN), min(M1, pos[h].max() + MARGIN))
    # inattentive stratum and attentive stratum, each its own window of meeting positions
    Win = [[window(prior['near'][t, j, :half] & inatt[t, :half], prior['meet'][t, :half]) for j in range(nA)]
           for t in range(nT)]
    Wat = [[window(prior['near'][t, j, :half] & ~inatt[t, :half], prior['meet'][t, :half]) for j in range(nA)]
           for t in range(nT)]
    Lw = np.array([[Win[t][j][1] - Win[t][j][0] for j in range(nA)] for t in range(nT)])
    Lwa = np.array([[Wat[t][j][1] - Wat[t][j][0] for j in range(nA)] for t in range(nT)])
    inw = lambda pos, wnd: (pos >= wnd[0]) & (pos <= wnd[1])
    PCin = p_in[:, None] * Lw / wid
    PC = PCin + (1 - p_in)[:, None] * Lwa / wid
    Cfin = PCin / PC
    # inattentive trials come from src (the lab worker, e.g. a dummy cart, if given); attentive trials
    # always from a human actor (prior pool), appended after src's episodes
    src = prior if lab is None else lab
    ns = src['near'].shape[2]
    s_inatt = ~src['attentive']
    Cin = [[np.nonzero(s_inatt[t, half:] & inw(src['meet'][t, half:], Win[t][j]))[0] + half for j in range(nA)]
           for t in range(nT)]
    Catt = [[np.nonzero(~inatt[t, half:] & inw(prior['meet'][t, half:], Wat[t][j]))[0] + half + ns
             for j in range(nA)] for t in range(nT)]
    Ysc = np.concatenate([src['near'], prior['near']], axis=2)
    # leakage on the truth pool: hazard mass outside C, per (type, action)
    Ht = truth['near']
    inC_t = np.stack([np.stack([np.where(~truth['attentive'][t], inw(truth['meet'][t], Win[t][j]),
                                         inw(truth['meet'][t], Wat[t][j])) for j in range(nA)])
                      for t in range(nT)])
    leak = (Ht & ~inC_t).mean(-1)                       # (type, action) absolute rate outside C
    qC = np.where(inC_t.sum(-1) > 0, (Ht & inC_t).sum(-1) / np.maximum(inC_t.sum(-1), 1), 0.0)

    q_out = None
    if a.out_scope:
        lo = extra['meet_window'][1]
        tout = v10.pool(a.camera, a.variant, v10.truth_seeds(a.seed, a.truth_n), named, a.jobs,
                        extra={**extra, 'meet_window': (lo, lo + 1.5)})
        q_out = tout['near'].mean(-1).reshape(-1)
    G.update(q_out=q_out, pc=a.percorner)
    G.update(w=w, ev=ev, D=D, q=q, Y=prior['near'], L=prior['near_log'], half=half, sub=list(range(nA)),
             fb_plan=fb_plan, fb_time=ev.time(fb_plan), seed=a.seed, PC=PC, Cin=Cin, Catt=Catt, Cfin=Cfin, names=names,
             Ysc=Ysc,
             uni_plans=[np.full(w.K, j) for j in range(nA)])
    tag = f'{a.camera}_{a.variant}{a.tag}'.replace('|', '+')
    if a.size_test:
        size_test(a, tag)
        return
    design = {}
    for j, n in enumerate(names):
        plan = np.full(w.K, j)
        design[n] = dict(risk=ev.risk(plan), time=ev.time(plan), Z_over_W=Zof(plan) / w.W(plan).sum(),
                         leak_annual=float(w.W(plan) @ leak.reshape(-1)), window=[Win[t][j] for t in range(nT)], window_att=[Wat[t][j] for t in range(nT)],
                         p_H_given_C=qC[:, j].tolist(),
                         p_H_given_C_trials=[float(Cfin[t, j] * Ysc[t, j, Cin[t][j]].mean() +
                                                   (1 - Cfin[t, j]) * Ysc[t, j, Catt[t][j]].mean())
                                             for t in range(nT)])
    print(f'== {tag}  fallback {fbn} {ev.time(fb_plan):.0f}s risk {ev.risk(fb_plan):.2f}; P(inatt) {p_in}', flush=True)
    for n in sorted(names, key=lambda n: design[n]['time'])[:12]:
        d = design[n]
        print(f'   {n[:44]:44s} risk {d["risk"]:5.2f} time {d["time"]:5.0f}  P(C) {d["Z_over_W"]:.3f}  '
              f'leak {d["leak_annual"]:.3f}/yr  P(H|C) field {np.round(d["p_H_given_C"], 3)} '
              f'trials {np.round(d["p_H_given_C_trials"], 3)}',
              flush=True)
    fr = frontier(q, ev, w, a.N)
    for N, b in fr.items():
        print(f'-- frontier N={N}: ' + '  '.join(f'{m} {v[0]:.0f}s ({v[1][:20]}, pass {v[2]:.2f})' for m, v in b.items()),
              flush=True)
    result = dict(camera=a.camera, variant=a.variant, lab_variant=a.lab_variant, extra=extra, fallback=dict(action=fbn, time=ev.time(fb_plan),
                  risk=ev.risk(fb_plan)), p_inatt=p_in.tolist(), design=design,
                  frontier={str(N): b for N, b in fr.items()}, runs={})
    with Pool(a.jobs) as p:
        for tier in a.tiers:
            for N in a.N:
                recs = p.map(one_rep, [(r, tier, N) for r in range(a.reps)], chunksize=4)
                for mode in [md for md in MODES if md in recs[0]]:
                    rows, over = summarise(recs, mode)
                    result['runs'][f'{tier}|{N}|{mode}'] = dict(rows=rows, over_budget=over)
                    print(f'-- {tier} N={N} {mode}: proposal over budget ' +
                          ' '.join(f'{k} {100 * v:.0f}%' for k, v in over.items()), flush=True)
                    for m, s in rows.items():
                        print(f'   {m:6s} appr {100 * s["approved"]:5.1f}%  false {100 * s["false"]:5.1f}%  '
                              f'time {s["time"]:6.0f}s  risk {s["risk"]:5.2f}  nver {s["nver"]:6.0f}', flush=True)
                # paired (common random numbers): per-corner proposals minus uniform proposals
                if 'pc' not in recs[0]:
                    continue
                pair = {}
                for m_ in METHODS:
                    dt = np.array([r['pc'][m_]['time'] - r['aware'][m_]['time'] for r in recs])
                    pair[m_] = dict(mean=float(dt.mean()), se=float(dt.std(ddof=1) / np.sqrt(len(dt))),
                                    pc_better=float((dt < -1e-6).mean()), pc_worse=float((dt > 1e-6).mean()))
                result['runs'][f'{tier}|{N}|paired'] = pair
                print(f'-- {tier} N={N} paired pc-aware: ' +
                      ' '.join(f'{k} {v["mean"]:+.0f}+-{1.96 * v["se"]:.0f}s' for k, v in pair.items()), flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f'cf_{tag}.json')
    json.dump(result, open(path, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'wrote {path} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
