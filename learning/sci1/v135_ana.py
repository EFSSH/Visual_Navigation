# v13.5 offline analysis (group A). Inputs: kpanel/v135_aux.json, kpanel/v135_grid.json (v135_pools.py).
#  A1 real-robot pair and N: power of each plan under a cart drawn from the later half of k actors (k = 12, 15)
#  A2 flip demo: hazards per 150 cart trials, cart "as humans" vs optimistic carts; Fisher power; n for 80 %
#  A3 actors anticipate: measured notice distance x (1 + b), delay x (1 - c); later-half false approval / power
#  A4 measurement error: hazard counted when measured gap <= 10 cm + eps; approval loss
#  A5 cautious attentive actors: notice x 1.25 / 1.5 in the attentive layer; lab-implied risk and false approval
# Approval = SCseq (look 1 at n1, look 2 at 3 n1, delta/2 spent at look 1) on the pooled per-trial hazard rate
# p = R / 500, exposure taken as known (the kappa margin is ignored, as in v13.3).
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom, fisher_exact

from .v10_main import seq_thresholds
F, WT, W = 10.0, 500.0, np.array([0.398, 0.602])
RUN_DIR = Path(os.environ.get('SCI1_RUN22_DIR', Path.home() / 'sci1_runs' / 'b2w_run'))
K = RUN_DIR / 'kpanel'
NS = (150, 300, 450, 600)


def approve(p, n1):
    c1, c2 = seq_thresholds(n1, 2 * n1, F / WT, 0.05, 0.025)
    x1 = np.arange(n1 + 1); pm = binom.pmf(x1, n1, p)
    return float(pm[x1 <= c1].sum() + sum(pm[x] * binom.cdf(c2 - x, 2 * n1, p) for x in x1 if x > c1))


def exp_trials(p, n1):
    c1, _ = seq_thresholds(n1, 2 * n1, F / WT, 0.05, 0.025)
    return n1 + 2 * n1 * (1 - binom.cdf(c1, n1, p))


PG = np.linspace(0, 0.08, 401)
AP = {n: np.array([approve(p, n) for p in PG]) for n in NS}
ap = lambda p, n: np.interp(p, PG, AP[n])
aux = json.loads((K / 'v135_aux.json').read_text(encoding='utf-8'))
plans = aux['plans']; P = aux['pools']; nP = len(plans)
A = lambda k, key: np.array(P[k][key])
risk = lambda pin, qi, qatt: WT * ((pin[:, None] * qi + (1 - pin)[:, None] * qatt) * W[:, None]).sum(-2)
Rf = {f: risk(A(f, 'p_in'), A(f, 'q_in'), A(f, 'q_att')) for f in 'UDM'}
sh = lambda s: s.replace('go>crawl@-0.5>go@0.5', 'g>c>g@0.5').replace('go>crawl@-0.5>go@0', 'g>c>g@0') \
    .replace('go>slow@-0.5>go@0.5', 'g>s>g@0.5').replace('go>crawl@-0.5', 'g>c@-0.5')
hdr = '  '.join(f'{sh(p):>11s}' for p in plans)
print('plans:', plans)
for f in 'UDM':
    print(f'field {f} risk/yr  ' + '  '.join(f'{r:11.2f}' for r in Rf[f]))

# ---------------- A4 measurement error / A5 cautious attentive actors (aux pools only) ----------------
print('\n######## A4 measurement error: lab counts measured gap <= 10 cm + eps (random cart = field distribution)')
for f in 'UD':
    print(f' field {f}: lab-implied risk / approval N300 (look 1)  [over-budget plans marked *]')
    rows = [('eps 0', Rf[f])] + [(f'eps {round(g - 0.10, 2):.2f} (sigma~{100 * (g - 0.10) / 2.33:.1f} cm)',
                                  risk(A(f'{f}_ngap{g}', 'p_in'), A(f'{f}_ngap{g}', 'q_in'), A(f'{f}_ngap{g}', 'q_att')))
                                 for g in (0.12, 0.15, 0.2)]
    print('   ' + ' ' * 26 + hdr)
    for nm, R in rows:
        print(f'   {nm:26s}' + '  '.join(f'{r:5.1f}/{ap(r / WT, 300):.2f}{"*" if Rf[f][j] > F else " "}'
                                      for j, r in enumerate(R)))
print('\n######## A5 cautious attentive actors (attentive layer from actors noticing x farther; cart layer exact)')
for f in 'UD':
    print(f' field {f}: lab-implied risk / approval N300 / Gamma = field/lab')
    print('   ' + ' ' * 10 + hdr)
    for x in (1.0, 1.25, 1.5):
        qa = A(f, 'q_att') if x == 1.0 else A(f'{f}_xatt{x}', 'q_att')
        R = risk(A(f, 'p_in'), A(f, 'q_in'), qa)
        print(f'   x{x:<8} ' + '  '.join(f'{r:5.1f}/{ap(r / WT, 300):.2f}{"*" if Rf[f][j] > F else " "}'
                                       for j, r in enumerate(R)))
        print(f'   {"Gamma":9s} ' + '  '.join(f'{Rf[f][j] / max(r, 1e-9):11.2f}' for j, r in enumerate(R)))
    att_share = [WT * ((1 - A(f, 'p_in'))[:, None] * A(f, 'q_att') * W[:, None]).sum(0)[j] / max(Rf[f][j], 1e-9)
                 for j in range(nP)]
    print(f'   attentive share of field risk ' + '  '.join(f'{s:5.2f}' for s in att_share))

try:
    g = json.loads((K / 'v135_grid.json').read_text(encoding='utf-8'))
except FileNotFoundError:
    print('\n(grid not ready: A1-A3 skipped)'); sys.exit()
ms = np.array(sorted({x['m'] for x in g['grid']})); ts = np.array(sorted({x['tau'] for x in g['grid']}))
Q = np.full((len(ms), len(ts), 2, nP), np.nan)
for x in g['grid']:
    Q[list(ms).index(x['m']), list(ts).index(x['tau'])] = x['q_in']
if np.isnan(Q).any():
    print('\n(grid incomplete: A1-A3 skipped)'); sys.exit()


def q_of(m, t):   # bilinear, clamped -> (n, type, plan)
    im = np.clip(np.searchsorted(ms, m) - 1, 0, len(ms) - 2); fm = np.clip((m - ms[im]) / (ms[im + 1] - ms[im]), 0, 1)
    it = np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 2); ft = np.clip((t - ts[it]) / (ts[it + 1] - ts[it]), 0, 1)
    c = lambda a: a[:, None, None]
    return (Q[im, it] * c((1 - fm) * (1 - ft)) + Q[im + 1, it] * c(fm * (1 - ft)) +
            Q[im, it + 1] * c((1 - fm) * ft) + Q[im + 1, it + 1] * c(fm * ft))


rng = np.random.default_rng(5)


def draw(f, n):   # field actors: (m, tau)
    m = 1 + rng.uniform(0, 1, n)
    if f == 'M':
        m = np.where(rng.uniform(size=n) < 0.1, 0.6 * m, m)
    t = rng.uniform(0.15, 0.45, n) if f == 'D' else np.full(n, 0.3)
    return m, t


cal = {}
print('\n######## grid check: field risk from its own pool vs integrated over the cart grid (calibration = ratio)')
for f in 'UDM':
    m, t = draw(f, 200000); Rg = risk(A(f, 'p_in'), q_of(m, t).mean(0), A(f, 'q_att'))
    cal[f] = Rf[f] / np.maximum(Rg, 1e-9)
    print(f' {f}: pool ' + ' '.join(f'{r:6.2f}' for r in Rf[f]) + ' | grid ' + ' '.join(f'{r:6.2f}' for r in Rg) +
          ' | cal ' + ' '.join(f'{c:4.2f}' for c in cal[f]))


def panel(f, k, NP=4000, b=0.0, c=0.0):
    """later-half / all / infinite cart risks for NP panels of k actors; actors' measured params biased (b, c)."""
    m, t = draw(f, NP * k)
    mm, tt = m * (1 + b), np.maximum(t * (1 - c), ts[0])
    qi = q_of(mm, tt).reshape(NP, k, 2, nP)
    o = np.argsort(-qi[:, :, 0, plans.index('go')], 1)           # rank by measured margin proxy (go, type A)
    qs = np.take_along_axis(qi, o[:, :, None, None], 1)
    pin, qatt = A(f, 'p_in'), A(f, 'q_att')
    return {'all': risk(pin, qi.mean(1), qatt) * cal[f], 'late half': risk(pin, qs[:, :(k + 1) // 2].mean(1), qatt) * cal[f]}


print('\n######## A1 real-robot pair and N: approval probability (over-budget plans *: false approval)')
for f in 'UDM':
    print(f' field {f}')
    print('   ' + ' ' * 24 + hdr)
    print(f'   {"field risk":24s}' + '  '.join(f'{r:11.2f}' for r in Rf[f]))
    for n1 in NS:
        print(f'   {f"infinite panel n1={n1}":24s}' + '  '.join(
            f'{ap(r / WT, n1):10.2f}{"*" if r > F else " "}' for r in Rf[f]))
    for k in (12, 15):
        pr = panel(f, k)
        for vn in ('all', 'late half'):
            for n1 in NS:
                print(f'   {f"k{k} {vn} n1={n1}":24s}' + '  '.join(
                    f'{ap(pr[vn][:, j] / WT, n1).mean():10.2f}{"*" if Rf[f][j] > F else " "}' for j in range(nP)))
    j = plans.index('go>crawl@-0.5>go@0.5')
    print(f'   expected trials g>c>g@0.5 (cart exact): ' +
          '  '.join(f'n1={n1}: {exp_trials(Rf[f][j] / WT, n1):.0f}' for n1 in NS))

print('\n######## A2 flip demo: cart-only trials, types by exposure W; hazards per 150 and Fisher power')
def fisher_power(p1, p2, n, R=2000):
    x1 = rng.binomial(n, p1, R); x2 = rng.binomial(n, p2, R)
    return float(np.mean([fisher_exact([[a, n - a], [b_, n - b_]])[1] < 0.05 for a, b_ in zip(x1, x2)]))
for f in 'UD':
    m, t = draw(f, 200000)
    carts = {'as humans': q_of(m, t).mean(0) * 1.0,
             'notice x1.25': q_of(m * 1.25, t).mean(0), 'notice x1.5': q_of(m * 1.5, t).mean(0),
             'delay 0.15': q_of(m, np.full_like(t, 0.15)).mean(0)}
    ph = {k_: (W[:, None] * v).sum(0) for k_, v in carts.items()}   # per-trial hazard prob (plan,)
    print(f' field {f}: per 150 trials')
    print('   ' + ' ' * 14 + hdr)
    for k_, v in ph.items():
        print(f'   {k_:14s}' + '  '.join(f'{150 * x:11.1f}' for x in v))
    for j in (plans.index('go'), plans.index('go>slow@-0.5>go@0.5'), plans.index('go>crawl@-0.5>go@0')):
        for k_ in ('notice x1.25', 'notice x1.5', 'delay 0.15'):
            p1, p2 = ph['as humans'][j], ph[k_][j]
            pw = {n: fisher_power(p1, p2, n, 1000) for n in (50, 100, 150)}
            print(f'   {plans[j]:22s} as humans vs {k_:12s}: {150 * p1:5.1f} vs {150 * p2:5.1f} per 150; '
                  f'power n=50/100/150: {pw[50]:.2f}/{pw[100]:.2f}/{pw[150]:.2f}')

print('\n######## A3 actors anticipate the robot: measured notice x (1+b), delay x (1-c); k = 15, n1 = 300')
for f in 'DM':
    print(f' field {f}')
    print('   ' + ' ' * 22 + hdr)
    for b in (0.0, 0.1, 0.2, 0.3):
        for c in (0.0, 0.2):
            pr = panel(f, 15, b=b, c=c)
            for vn in ('all', 'late half'):
                print(f'   {f"b{b} c{c} {vn}":22s}' + '  '.join(
                    f'{ap(pr[vn][:, j] / WT, 300).mean():10.2f}{"*" if Rf[f][j] > F else " "}' for j in range(nP)))
print('\nDONE')
