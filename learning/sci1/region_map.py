"""
SCI-1 v9 step 1.3: region map from region_sweep's region.json.

Rows: corridor width x worker reaction multiplier; columns: camera (hFOV/vFOV).
Cell colour: probability that the log-only pipeline certifies a uniform route whose true
annual risk exceeds F (sequential, one hue). Hatched: no uniform route meets the budget
(verified pipeline falls back). Cell text: log pick / verified pick and daily time gain
of the log pipeline over the verified one.

    PYTHONPATH=learning python -m sci1.region_map --N 3000
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

SRC = os.path.expanduser('~/sci1_runs/region_sweep/region.json')
CMAP = LinearSegmentedColormap.from_list('fc', ['#f4f4f4', '#f9c9a8', '#f47230', '#a83a08'])
SHORT = {'crawl': 'C', 'slow': 'S', 'medium': 'M', 'go': 'G'}


def short(a):
    return '>'.join(SHORT[s] for s in a.replace('@0', '').split('>'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, default=3000)
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    rows = json.load(open(a.src))['rows']
    cams = sorted({(r['hfov'], r['vfov']) for r in rows}, key=lambda c: (c[1], c[0]))
    keys = sorted({(r['width'], r['react']) for r in rows})
    cell = {(r['width'], r['react'], r['hfov'], r['vfov']): r for r in rows}
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for i, (w, re) in enumerate(keys):
        for j, c in enumerate(cams):
            d = cell[(w, re, *c)][f'N{a.N}']
            fc = d['log_false_cert']
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=CMAP(fc), edgecolor='none'))
            if d['verified_pass'] < 0.5:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor='none', edgecolor='#8a8a8a', lw=0, hatch='//'))
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor='none', edgecolor='white', lw=2))
            ink = 'white' if fc > 0.6 else '#191919'
            ax.text(j + 0.5, i + 0.38, f"{fc:.2f}", ha='center', va='center', fontsize=11, color=ink, weight='bold')
            ax.text(j + 0.5, i + 0.68, f"log {short(d['log_action'])} / ver {short(d['verified_action'])}\n"
                    f"dT {d['delta_T']:+.0f} s/day", ha='center', va='center', fontsize=7, color=ink)
    ax.set_xlim(0, len(cams)); ax.set_ylim(len(keys), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cams))], [f'{h:g}° / {v:g}°' for h, v in cams])
    ax.set_yticks([i + 0.5 for i in range(len(keys))], [f'{w:g} m, x{r:g}' for w, r in keys])
    ax.set_xlabel('camera horizontal / vertical FOV')
    ax.set_ylabel('corridor width, worker reaction distance')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, label='log-only false certification probability')
    ax.set_title(f'Where the onboard log certifies an over-budget route (uniform routes, N = {a.N})\n'
                 'hatched: verified test fails, robot falls back; dT: time the log pipeline appears to save',
                 fontsize=9, loc='left')
    fig.tight_layout()
    out = a.out or os.path.join(os.path.dirname(a.src), f'region_map_N{a.N}.png')
    fig.savefig(out, dpi=200)
    print('wrote', out)


if __name__ == '__main__':
    main()
