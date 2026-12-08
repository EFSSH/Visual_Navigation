# v13.5 (12-07) pools for group-A sims, all front_120_h0.5, prior seeds (7, 6), 8 plans:
#   stage 'aux'  : measurement-error pools (hazard threshold ngap) and cautious-attentive-actor pools (xatt), plus
#                  the three field pools (cached) -> kpanel/v135_aux.json
#   stage 'grid' : fixed cart on (m = notice distance / range low end) x (reaction delay tau) -> kpanel/v135_grid.json
# Offline analysis: v135_ana.py.
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import v10
PLANS = ['go', 'slow>go@0', 'go>slow@-0.5>go@0.5', 'go>crawl@-0.5>go@0.5', 'crawl', 'go>crawl@-0.5>go@0',
         'go>crawl@-0.5', 'fallback-b']
CAM = 'front_120_h0.5'
named = [x for x in v10.actions() if x[0] in PLANS]; assert len(named) == len(PLANS), [n for n, _ in named]
extra = dict(v10.B2W_MAIN); seeds = v10.prior_seeds(7, 6); M0, M1 = extra['meet_window']
inw = lambda m: (m >= M0) & (m <= M1)
FIELDS = {'U': 'gz+extrap|ireact2', 'D': 'gz+extrap|ireact2|rdu0.15-0.45', 'M': 'gz+extrap|ireact2|itail0.1x0.6'}


def layers(p):
    out = {}
    for nm, sel in (('q_in', ~p['attentive'] & inw(p['meet'])), ('q_att', p['attentive'] & inw(p['meet']))):
        out[nm] = np.stack([p['near'][t][:, sel[t]].mean(-1) for t in range(sel.shape[0])]).tolist()
    out['p_in'] = (~p['attentive']).mean(1).tolist()
    return out


def main():
    parser = argparse.ArgumentParser(description='Generate SCI-1 v13.5 simulation pools')
    parser.add_argument('stage', choices=('aux', 'grid'))
    stage = parser.parse_args().stage
    run_dir = Path(os.environ.get('SCI1_RUN22_DIR', Path.home() / 'sci1_runs' / 'b2w_run'))
    out = run_dir / 'kpanel'
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if stage == 'aux':
        res = dict(plans=[n for n, _ in named], pools={})
        todo = dict(FIELDS)
        for g in (0.12, 0.15, 0.20):
            todo[f'U_ngap{g}'] = FIELDS['U'] + f'|ngap{g}'
            todo[f'D_ngap{g}'] = FIELDS['D'] + f'|ngap{g}'
        for x in (1.25, 1.5):
            todo[f'U_xatt{x}'] = FIELDS['U'] + f'|xatt{x}'
            todo[f'D_xatt{x}'] = FIELDS['D'] + f'|xatt{x}'
        for k, v in todo.items():
            res['pools'][k] = dict(variant=v, **layers(v10.pool(CAM, v, seeds, named, 11, extra=extra)))
            print(f'{k:12s} q_in {np.round(res["pools"][k]["q_in"], 3).tolist()} q_att '
                  f'{np.round(res["pools"][k]["q_att"], 3).tolist()}  t {time.time() - t0:.0f}s', flush=True)
            (out / 'v135_aux.json').write_text(json.dumps(res), encoding='utf-8')
        print('AUX DONE', flush=True)
    else:
        ms = [0.5, 0.65, 0.8, 0.95, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0, 2.3, 2.7]; taus = [0.1, 0.2, 0.3, 0.45]
        res = dict(plans=[n for n, _ in named], grid=[])
        for m in ms:
            for tau in taus:
                lab = v10.pool(CAM, f'gz+extrap|ireact2|att0|rdm{m}|rdelay{tau}', seeds, named, 11, extra=extra)
                res['grid'].append(dict(m=m, tau=tau, q_in=layers(lab)['q_in']))
                print(f'm {m} tau {tau} {np.round(res["grid"][-1]["q_in"], 3).tolist()}  t {time.time() - t0:.0f}s',
                      flush=True)
                (out / 'v135_grid.json').write_text(json.dumps(res), encoding='utf-8')
        print('GRID DONE', flush=True)


if __name__ == '__main__':
    main()
