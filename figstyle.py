"""Shared style for the result figures."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch

INK = '#0F172A'; SUB = '#3F4B5E'; GRID = '#E4E7EC'; SPINE = '#8A94A6'
BAND = '#F0EFF5'      # light, low-saturation background band
OURS = '#6D28D9'; OURS2 = '#A78BFA'
ORACLE = '#94A3B8'
PAL = {'HERALD': '#6D28D9', 'ARF': '#0EA5A4', 'ARF-oracle': '#94A3B8', 'ARF-esdfm': '#F97316', 'ARF-defer': '#FB923C',
       'ARF-st': '#EAB308', 'ARF-dfm': '#F43F5E', 'ARF-fnw': '#E11D48', 'ARF-fn': '#BE123C', 'ARF-fnc': '#9F1239',
       'ARF-MLLS': '#84CC16', 'KNN': '#0284C7', 'SAMkNN': '#38BDF8', 'AMF': '#059669', 'LB': '#14B8A6',
       'SRP': '#2DD4BF', 'HT': '#64748B', 'NB': '#A3A3A3', 'HAT': '#78716C', 'EFDT': '#A8A29E', 'DWM': '#D6D3D1',
       'Pool{ARF,KNN}': '#1E3A8A', 'Pool{ARF,SAMkNN,AMF}': '#3B82F6'}
NICE = {'HERALD': 'HERALD', 'ARF': 'ARF', 'ARF-oracle': 'ARF, immediate labels', 'ARF-esdfm': 'ES-DFM',
        'ARF-defer': 'DEFER', 'ARF-st': 'Self-training', 'ARF-dfm': 'DFM', 'ARF-fnw': 'FNW', 'ARF-fn': 'FN',
        'ARF-fnc': 'FNC', 'ARF-MLLS': 'MLLS', 'KNN': 'kNN', 'SAMkNN': 'SAM-kNN', 'AMF': 'AMF', 'LB': 'LevBag',
        'SRP': 'SRP', 'HT': 'HT', 'NB': 'NB', 'HAT': 'HAT', 'EFDT': 'EFDT', 'DWM': 'DWM',
        'Pool{ARF,KNN}': 'Pool(ARF, kNN)', 'Pool{ARF,SAMkNN,AMF}': 'Pool(ARF, SAM-kNN, AMF)'}
DSN = {'elec2': 'Elec2', 'weather': 'Weather', 'outdoor': 'Outdoor', 'rialto': 'Rialto', 'covtype': 'Covtype',
       'airlines': 'Airlines', 'insects_abrupt': 'INS-abr', 'insects_incremental': 'INS-inc',
       'insects_gradual': 'INS-grd'}
REGN = {'R0': 'R0 control', 'R1': 'R1 class-specific', 'R2': 'R2 horizon'}


def setup(base=15):
    plt.rcParams.update({
        'font.family': 'Inter', 'font.size': base, 'axes.titlesize': base + 2, 'axes.labelsize': base + 1,
        'xtick.labelsize': base, 'ytick.labelsize': base, 'legend.fontsize': base - 0.5,
        'axes.edgecolor': SPINE, 'axes.linewidth': 1.6, 'axes.labelcolor': INK, 'xtick.color': SUB,
        'xtick.major.width': 1.5, 'ytick.major.width': 1.5, 'axes.labelpad': 5,
        'legend.handlelength': 1.6, 'legend.handletextpad': 0.5, 'legend.borderaxespad': 0.3,
        'ytick.color': SUB, 'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'pdf.fonttype': 42,
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter', 'mathtext.it': 'Inter:italic',
        'mathtext.bf': 'Inter:bold', 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.major.size': 5, 'ytick.major.size': 5, 'legend.frameon': False, 'figure.facecolor': 'white',
        'savefig.facecolor': 'white'})


def clean(ax, grid='y'):
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=1.3)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(SPINE)


def label(ax, s, x=-0.02, y=1.02, fig=None):
    ax.text(x, y, f'({s})', transform=ax.transAxes, fontsize=plt.rcParams['font.size'] + 4, fontweight='bold',
            color=INK, ha='right', va='bottom')


def grad_bar(ax, x, h, w, c1, c2, bottom=0.0, z=3, horizontal=False, alpha=1.0):
    """bar with a vertical (or horizontal) colour gradient, clipped to a rounded rectangle"""
    cm = LinearSegmentedColormap.from_list('g', [c1, c2])
    if not horizontal:
        ext = (x - w / 2, x + w / 2, bottom, bottom + h)
        arr = np.linspace(1, 0, 128)[:, None]
    else:
        ext = (bottom, bottom + h, x - w / 2, x + w / 2)
        arr = np.linspace(0, 1, 128)[None, :]
    im = ax.imshow(arr, cmap=cm, extent=ext, aspect='auto', zorder=z, alpha=alpha, interpolation='bicubic')
    if not horizontal:
        p = FancyBboxPatch((x - w / 2, bottom), w, h, boxstyle='square,pad=0', fc='none', ec='none', zorder=z)
    else:
        p = FancyBboxPatch((bottom, x - w / 2), h, w, boxstyle='square,pad=0', fc='none', ec='none', zorder=z)
    ax.add_patch(p); im.set_clip_path(p)
    return im


def lighten(c, f=0.45):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def save(fig, path):
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=220)


def flabel(fig, ax, s, y, dx=0.006):
    """panel label placed in figure coordinates: left of the axes box (incl. tick labels) at a common height y"""
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(max(bb.x0 - dx, 0.002), y, f'({s})', fontsize=plt.rcParams['font.size'] + 4, fontweight='bold', color=INK,
             ha='left', va='bottom')
