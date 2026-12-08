"""Figure for Sec. 2 of the final report: validation AUROC of each model before and after leak removal.

The numbers are the bottom half of Table 1 (tab:leak) of the report: validation AUROC, mean of 5 seeds, best
configuration per family chosen on validation.  No model is run here and no test row is read.
Sources: results/leakfree_rerun_note.md (original and leak-free inputs, per family) and
results/final_test/final_test_gate.csv (the same validation values re-computed before the test read-out).  The script
checks every value against the gate file where the gate has it (all leak-free values; original inputs for the RF and
the grand ensemble) and stops if one differs at three decimals.  Code by Claude (on request).

usage: python scripts/plot_leak_drop.py [ko]
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import report_fig as R

# name, Korean name, original inputs, leak-free inputs, row of the gate file for the leak-free value
ROWS = [
    ('Baseline (zero-fill MLP)', '기준선 (0 채움 MLP)', .638, .564, 'L1 baseline (zero fill + MLP)'),
    ('Final RF', '최종 RF', .680, .659, 'L2 (b) final-RF recipe'),
    ('CatBoost', 'CatBoost', .687, .654, 'C6 CatBoost, chosen on validation'),
    ('TabM', 'TabM', .692, .653, 'C12 TabM (pytabkit TabM_D), chosen on validation'),
    ('FT-Transformer', 'FT-Transformer', .678, .648, 'L11b FT-Transformer (pytabkit), chosen on validation'),
    ('TabPFN v2', 'TabPFN v2', .669, .643, 'L11c TabPFN v2, chosen on validation'),
    ('GRAPE', 'GRAPE', .680, .626, 'L11d GRAPE (g3), chosen on validation'),
    ('HGNN', 'HGNN', .661, .614, 'C18 HGNN, inductive (own lite implementation), chosen on validation'),
    ('Grand ensemble', '전체 앙상블', .685, .640, 'L13 stage-3 grand ensemble (2,109 configs)'),
    ('Quadratic GLM (single)', '2차식 GLM (단일)', .679, .675, 'L5 quadratic GLM (7 coefficients)'),
    ('S+T+R+H', 'S+T+R+H', .694, .685, 'L4 (c) S+T+H, team rank average'),
]
ORIGINAL_IN_GATE = {'Final RF': 'O12 final RF (saved models)', 'Grand ensemble': 'O13 stage-3 grand ensemble (2,109 configs)'}

gate = pd.read_csv(os.path.join(R.ROOT, 'results', 'final_test', 'final_test_gate.csv')).drop_duplicates('model')
gate = gate.set_index('model').val_auc
for en, ko, orig, free, key in ROWS:
    assert abs(round(gate[key], 3) - free) < 1e-9, (en, free, gate[key])
    if en in ORIGINAL_IN_GATE:
        assert abs(round(gate[ORIGINAL_IN_GATE[en]], 3) - orig) < 1e-9, (en, orig, gate[ORIGINAL_IN_GATE[en]])
print('all 11 leak-free values and 2 original values match final_test_gate.csv at three decimals')

R.setup()
rows = sorted(ROWS, key=lambda r: round(r[3] - r[2], 3))          # largest loss first
fig, ax = plt.subplots(figsize=(R.W, 1.95))
fig.subplots_adjust(left=.335, right=.865, top=.88, bottom=.165)
X0, X1 = .55, .705
for i, (en, ko, orig, free, key) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot([free, orig], [y, y], color=R.BLUE, lw=1.3, alpha=.35, solid_capstyle='butt', zorder=2)
    ax.plot(orig, y, 'o', ms=4.3, mfc='white', mec=R.BLUE, mew=1.1, zorder=3)
    ax.plot(free, y, 'o', ms=4.6, mfc=R.BLUE, mec='white', mew=.6, zorder=4)
    ax.text(1.035, y, ('%+.3f' % (free - orig)).replace('0.', '.').replace('-', '−'), transform=ax.get_yaxis_transform(),
            ha='left', va='center', fontsize=6.5, color=R.INK)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([(r[1] if R.KO else r[0]) for r in rows][::-1], fontsize=6.5, color=R.INK)
ax.set_ylim(-.6, len(rows) - .4)
ax.set_xlim(X0, X1)
ax.set_xticks([.55, .60, .65, .70])
ax.set_xticklabels(['.55', '.60', '.65', '.70'])
ax.set_xlabel('validation AUROC (평균, seed 5개)' if R.KO else 'validation AUROC (mean of 5 seeds)')
ax.grid(axis='x')
ax.tick_params(axis='y', length=0)
ax.spines['left'].set_visible(False)
ax.text(1.035, len(rows) - .25, 'Δ', transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=6.5, color=R.MUTED)
handles = [Line2D([], [], marker='o', ls='', ms=4.3, mfc='white', mec=R.BLUE, mew=1.1),
           Line2D([], [], marker='o', ls='', ms=4.6, mfc=R.BLUE, mec='white', mew=.6)]
fig.legend(handles, ['원래 입력', '누수 제거 입력'] if R.KO else ['original inputs', 'leak-free inputs'], loc='upper center',
           bbox_to_anchor=(.6, 1.005), ncol=2, handletextpad=.2, columnspacing=1.4, borderpad=0)
R.save(fig, 'fig_leak_drop')
