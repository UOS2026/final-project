"""Shared look of the report figures (plot_nm_learning_curve.py, plot_leak_drop.py, plot_iq_spread.py).

Every figure is drawn at its printed size (one CVPR column, 3.3 in wide), so the font sizes below are the sizes on
paper.  With the argument "ko" the labels are Korean and the file name gets the suffix _ko (for the Korean report).

Colours: blue / orange / aqua for series, grey for a reference series.  Checked with the dataviz validator
(validate_palette.js "#257de0,#f47230,#00b894" --mode light: all checks pass; orange and aqua are below 3:1 against
white, so every series also has its own marker shape and a legend entry).  Code by Claude (on request).
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')

KO = len(sys.argv) > 1 and sys.argv[1] == 'ko'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = 3.3
INK, MUTED, GRID, AXIS = '#191919', '#666666', '#e6e6e6', '#b3b3b3'
BLUE, ORANGE, AQUA, GREY = '#257de0', '#f47230', '#00b894', '#8c8c8c'


def setup():
    matplotlib.rcParams.update({
        'font.family': ['Malgun Gothic', 'Arial'] if KO else ['Arial'], 'axes.unicode_minus': False, 'pdf.fonttype': 42,
        'font.size': 6.5, 'axes.titlesize': 7, 'axes.labelsize': 6.5, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
        'legend.fontsize': 6.5, 'axes.linewidth': .5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK,
        'axes.titlecolor': INK, 'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2, 'ytick.major.size': 2,
        'xtick.minor.size': 0, 'ytick.minor.size': 0, 'grid.color': GRID, 'grid.linewidth': .5,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'axes.axisbelow': True,
    })


def save(fig, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(ROOT, 'figures', stem + ('_ko' if KO else '') + '.' + ext), dpi=300)
