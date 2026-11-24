"""Shared matplotlib style (reference dataviz palette: TC = slot 1 blue, ASD = slot 2 orange)."""
import os

import matplotlib.pyplot as plt

TC = '#2a78d6'
ASD = '#eb6834'
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK = '#0b0b0b'
INK2 = '#52514e'
GRID = '#e4e3df'
SURF = '#ffffff'
SEQ = ['#f4f8fd', '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']


def setup():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
        'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
        'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
        'legend.fontsize': 8, 'figure.dpi': 110,
    })


def save(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name + '.png'), dpi=200, bbox_inches='tight')
    fig.savefig(os.path.join(outdir, name + '.pdf'), bbox_inches='tight')
    plt.close(fig)
