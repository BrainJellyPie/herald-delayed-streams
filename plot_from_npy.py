"""Result figures from experiment_data.npy (no recomputation). Usage: python plot_from_npy.py <results_dir> <fig_dir>"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as F
from figstyle import plt, INK, SUB, GRID, PAL, NICE, DSN
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D

RD = sys.argv[1] if len(sys.argv) > 1 else 'results/test'
FD = sys.argv[2] if len(sys.argv) > 2 else 'figs'
os.makedirs(FD, exist_ok=True)
DATA = np.load(os.path.join(RD, 'experiment_data.npy'), allow_pickle=True).item()
F.setup(18)
PAL = dict(PAL, **{'HERALD-3': '#4C1D95'})
NICE = dict(NICE, **{'HERALD-3': 'HERALD-3', 'HERALD': 'HERALD'})
GOLD = ('#7C3AED', '#C084FC')     # gradient for ours
GOLD3 = ('#4C1D95', '#7C3AED')
CAPS = {}


def cap(name, text):
    CAPS[name] = text
    with open(os.path.join(FD, name + '_caption.txt'), 'w') as f:
        f.write(text.strip() + '\n')


def per_cell():
    pc = DATA['per_cell']
    return pc['cells'], pc['methods'], pc['M']


def mean_by(regs, names):
    cells, meths, M = per_cell()
    m = np.array([c[1] in regs for c in cells])
    ok = m & ~np.isnan(M[:, [meths.index(n) for n in names]]).any(1)
    return {n: 100 * np.nanmean(M[ok, meths.index(n)]) for n in names}, ok.sum()


# =====================================================================================================  Fig. 2
def fig_main():
    fig = plt.figure(figsize=(17.5, 11.6))
    gt = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.17, left=0.062, right=0.918, top=0.885,
                          bottom=0.6)
    gb = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.15, left=0.178, right=0.99, top=0.462,
                          bottom=0.083)
    axes = {}
    # (a) grouped bars by regime
    ax = fig.add_subplot(gt[0, 0]); axes['a'] = ax
    names = ['HERALD', 'ARF', 'ARF-esdfm', 'ARF-defer', 'ARF-dfm', 'ARF-st', 'SRP', 'Pool{ARF,KNN}',
             'Pool{ARF,SAMkNN,AMF}']
    groups = [(['R0'], 'R0\ncontrol'), (['R1'], 'R1\nclass-specific'), (['R2'], 'R2\nhorizon'),
              (['R0', 'R1', 'R2'], 'all\nregimes')]
    nb = len(names); bw = 0.9 / nb
    ymin = 1e9; ymax = -1e9
    vals = []
    for gi, (regs, lab) in enumerate(groups):
        mv, n = mean_by(regs, names)
        vals.append(mv)
        ymin = min(ymin, min(mv.values())); ymax = max(ymax, max(mv.values()))
    lo = np.floor(ymin - 2); hi = np.ceil(ymax + 0.6)
    for gi, mv in enumerate(vals):
        for j, n in enumerate(names):
            x = gi + (j - (nb - 1) / 2) * bw
            v = mv[n]
            if n.startswith('HERALD'):
                F.grad_bar(ax, x, v - lo, bw * 0.94, GOLD[0], GOLD[1], bottom=lo, z=3)
            else:
                ax.bar(x, v - lo, bw * 0.94, bottom=lo, color=F.lighten(PAL.get(n, '#888'), 0.12), zorder=3,
                       edgecolor='white', lw=0.6)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[1] for g in groups])
    ax.set_ylim(lo, hi); ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylabel('mean accuracy (%)')
    F.clean(ax)
    hs = [Patch(fc=GOLD[0] if n.startswith('HERALD') else F.lighten(PAL[n], 0.12), label=NICE.get(n, n))
          for n in names]
    ax.legend(handles=hs, ncol=5, loc='lower left', fontsize=14.5, handlelength=0.9, columnspacing=0.55,
              borderaxespad=0.0, bbox_to_anchor=(-0.01, 1.01), handletextpad=0.3, labelspacing=0.3)
    # (b) heatmap of HERALD gains
    ax = fig.add_subplot(gt[0, 1]); axes['b'] = ax
    cells, meths, M = per_cell()
    dsl = ['elec2', 'weather', 'outdoor', 'rialto', 'covtype', 'airlines', 'insects_abrupt', 'insects_incremental',
           'insects_gradual']
    G = np.full((len(dsl), 9), np.nan)
    for i, ds in enumerate(dsl):
        for j, reg in enumerate(['R0', 'R1', 'R2']):
            r = cells.index((ds, reg))
            h = M[r, meths.index('HERALD')]
            arf = M[r, meths.index('ARF')]
            best = np.nanmax([M[r, meths.index(n)] for n in STRAT])
            pool2 = M[r, meths.index('Pool{ARF,KNN}')]
            G[i, j] = 100 * (h - arf); G[i, 3 + j] = 100 * (h - best); G[i, 6 + j] = 100 * (h - pool2)
    vmax = 8.0                                     # colour saturates beyond +-8 pp; numbers stay exact
    cm = LinearSegmentedColormap.from_list('d', ['#BE123C', '#FDA4AF', '#FFFFFF', '#C4B5FD', '#5B21B6'])
    im = ax.imshow(G, cmap=cm, norm=TwoSlopeNorm(0, -vmax, vmax), aspect='auto')
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            v = G[i, j]
            ax.text(j, i, ('0.0' if abs(v) < 0.05 else f'{v:+.1f}'.replace('-', '\u2212')), ha='center', va='center', fontsize=14,
                    color='white' if abs(v) > 0.55 * vmax else INK, fontweight='semibold')
    ax.set_xticks(range(9)); ax.set_xticklabels(['R0', 'R1', 'R2'] * 3, fontsize=16)
    ax.set_yticks(range(len(dsl))); ax.set_yticklabels([DSN[d] for d in dsl])
    ax.axvline(2.5, color='white', lw=6); ax.axvline(5.5, color='white', lw=6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for xc, t in [(1, 'vs ARF'), (4, 'vs best\ndelay strategy'), (7, 'vs Pool(ARF, kNN)')]:
        ax.text(xc, -0.62, t, ha='center', va='bottom', fontsize=15.5, color=INK, fontweight='semibold',
                linespacing=1.0)
    cax = fig.add_axes([0.928, 0.6, 0.012, 0.285])
    cb = fig.colorbar(im, cax=cax, extend='both', ticks=[-8, -4, 0, 4, 8])
    cb.set_label('accuracy gain (points)', fontsize=16); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=15)
    # (c) critical-difference style rank plot
    ax = fig.add_subplot(gb[0, 0]); axes['c'] = ax
    d = DATA['main_acc']
    ranks = d['ranks']; meths_r = d['methods']; cd = d['cd']
    order = np.argsort(ranks)
    show = [j for j in order]
    ys = np.arange(len(show))[::-1]
    best = ranks[order[0]]
    ax.axvspan(best, best + cd, color=F.BAND, zorder=0)
    ax.axvline(best, color=F.lighten(GOLD[0], 0.4), lw=1.6, zorder=1)
    ax.axvline(best + cd, color=F.lighten(GOLD[0], 0.4), lw=1.6, ls=(0, (4, 3)), zorder=1)
    for y_, j in zip(ys, show):
        n = meths_r[j]
        col = GOLD[0] if n.startswith('HERALD') else PAL.get(n, '#64748B')
        ax.plot([1, ranks[j]], [y_, y_], color=F.lighten(col, 0.5), lw=4.0, zorder=2, solid_capstyle='round')
        ax.scatter([ranks[j]], [y_], s=170, color=col, zorder=4, edgecolor='white', lw=1.5)
        ax.text(ranks[j] + 0.38, y_, f'{ranks[j]:.2f}', va='center', fontsize=14.5, color=SUB)
    ax.text(best + cd / 2, ys[0] + 0.75, f'critical difference = {cd:.2f}', ha='center', va='bottom', fontsize=15,
            color=GOLD3[0], fontweight='bold')
    ax.set_yticks(ys); ax.set_yticklabels([NICE.get(meths_r[j], meths_r[j]) for j in show], fontsize=15.5)
    ax.set_xlabel('average rank over 27 tasks (lower is better)')
    ax.set_ylim(-0.6, len(show) + 0.35)
    ax.set_xlim(0.6, max(ranks[show]) + 1.75); ax.set_xticks(range(2, int(max(ranks[show])) + 2, 2))
    F.clean(ax, grid='x')
    # (d) rolling accuracy
    ax = fig.add_subplot(gb[0, 1]); axes['d'] = ax
    cv = DATA['curves']
    key = None
    for k in [('insects_abrupt', 'R1'), ('insects_incremental', 'R2'), ('elec2', 'R1')]:
        if (k[0], k[1], 'HERALD') in cv:
            key = k; break
    lines = [('ARF-oracle', ORACLE_LS), ('KNN', '-'), ('ARF-st', '-'), ('ARF-esdfm', '-'), ('ARF', '-'),
             ('HERALD', '-')]
    for n, ls in lines:
        if (key[0], key[1], n) not in cv:
            continue
        idx, acc = cv[(key[0], key[1], n)]
        col = PAL.get(n, '#888'); lw = 2.6
        if n == 'HERALD':
            col, lw = GOLD[0], 4.0
        if n == 'ARF-oracle':
            col, lw = '#8A94A6', 2.8
        ax.plot(idx / 1000, 100 * acc, color=col, lw=lw, ls=ls, label=NICE.get(n, n), zorder=5 if 'HER' in n else 3)
    ax.set_xlabel(f'instances (x1000), {DSN[key[0]]}, {key[1]}')
    ax.set_ylabel('accuracy, last 1,000 (%)')
    ax.set_xlim(0.5, 30.2)
    F.clean(ax)
    hd, lb = ax.get_legend_handles_labels()
    ordr = [lb.index(x) for x in ['HERALD', 'ARF', 'ES-DFM', 'Self-training', 'kNN', 'ARF, immediate labels'] if x in lb]
    ax.legend([hd[i] for i in ordr], [lb[i] for i in ordr], ncol=3, loc='lower center', fontsize=15.5,
              bbox_to_anchor=(0.5, 0.99), columnspacing=1.1, borderaxespad=0.1, handlelength=1.8)
    for k, yy in [('a', 0.958), ('b', 0.958), ('c', 0.505), ('d', 0.505)]:
        F.flabel(fig, axes[k], k, yy)
    F.save(fig, os.path.join(FD, 'fig2_benchmark'))
    plt.close(fig)


ORACLE_LS = (0, (5, 2.5))
STRAT = ['ARF-st', 'ARF-fn', 'ARF-fnc', 'ARF-fnw', 'ARF-esdfm', 'ARF-defer', 'ARF-dfm', 'ARF-MLLS']   # max over all


# =====================================================================================================  Fig. 3
def fig_mechanism():
    fig = plt.figure(figsize=(17.5, 10.0))
    gs = fig.add_gridspec(2, 2, wspace=0.18, hspace=0.36, left=0.068, right=0.995, top=0.935, bottom=0.088)
    ex = DATA['surv_examples']
    axes = {}
    key = ('insects_abrupt', 'R1') if ('insects_abrupt', 'R1') in ex else list(ex)[0]
    e = ex[key]
    # (a) estimated vs true class-conditional survival
    ax = fig.add_subplot(gs[0, 0]); axes['a'] = ax
    edges = e['edges'][1:].astype(float); M = e['M']
    mu = e['mu']; order = np.argsort(mu)
    cmap = plt.get_cmap('viridis')
    m = edges <= 2.2 * M
    for r, k in enumerate(order):
        col = cmap(0.08 + 0.84 * r / max(len(order) - 1, 1))
        ax.plot(edges[m] / M, e['S_true'][k, m], color=col, lw=9, alpha=0.25, solid_capstyle='round')
        ax.plot(edges[m] / M, e['S_est'][k, m], color=col, lw=2.6, marker='o', ms=7, markeredgecolor='white',
                markeredgewidth=1.0)
    ax.set_xlabel('age $a$ / delay scale $M$'); ax.set_ylabel('$S_k(a)=\\Pr(D>a\\,|\\,y=k)$')
    ax.set_xlim(0, 2.1); ax.set_ylim(-0.02, 1.03)
    F.clean(ax)
    ax.legend(handles=[Line2D([], [], color=INK, lw=9, alpha=0.25, label='true law'),
                       Line2D([], [], color=INK, lw=2.6, marker='o', ms=7, label='online estimate')],
              loc='upper right', fontsize=16)
    ax.text(0.98, 0.64, f'{DSN[key[0]]}, {key[1]}\ncolor = class, fast to slow', transform=ax.transAxes,
            ha='right', va='top', fontsize=15.5, color=SUB, linespacing=1.3)
    # (b) effective delay ratio by class speed
    ax = fig.add_subplot(gs[0, 1]); axes['b'] = ax
    mech = DATA['mechanism']
    regs = ['R0', 'R1', 'R2']; spd = ['fastest third', 'middle third', 'slowest third']
    cols = ['#5EEAD4', '#A78BFA', '#6D28D9']
    for ri, reg in enumerate(regs):
        rows = mech.get(reg, [])
        if not rows:
            continue
        E = np.array([r['eff_by_speed'] for r in rows], dtype=float)
        for si in range(3):
            v = np.nanmean(E[:, si])
            x = ri + (si - 1) * 0.29
            F.grad_bar(ax, x, v, 0.27, cols[si], F.lighten(cols[si], 0.35), z=3)
            ax.text(x, v + 0.02, f'{v:.2f}', ha='center', va='bottom', fontsize=15, color=INK, zorder=6,
                    bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
    ax.set_xticks(range(3)); ax.set_xticklabels([F.REGN[r] for r in regs])
    ax.set_ylim(0, 1.5); ax.set_xlim(-0.5, 2.5); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('effective / label delay')
    ax.axhline(1, color='#8A94A6', lw=1.6, ls=(0, (4, 3)), zorder=2)
    F.clean(ax)
    ax.legend(handles=[Patch(fc=c, label=s) for c, s in zip(cols, spd)], ncol=3, loc='upper center',
              fontsize=15.5, title='classes ordered by mean label delay', title_fontsize=15.5, borderaxespad=0.15,
              columnspacing=1.2)
    # (c) release precision vs release rate
    ax = fig.add_subplot(gs[1, 0]); axes['c'] = ax
    mk = {'R1': 'o', 'R2': 'D', 'R0': 's'}
    cc = {'R1': '#7C3AED', 'R2': '#0EA5A4', 'R0': '#94A3B8'}
    for reg in ['R1', 'R2']:
        rows = mech.get(reg, [])
        xs = [100 * r['rel'] for r in rows]; ys = [100 * r['prec'] if r['prec'] == r['prec'] else np.nan for r in rows]
        ax.scatter(xs, ys, s=[110 + 420 * (1 - r['eff']) for r in rows], marker=mk[reg], color=cc[reg],
                   edgecolor='white', lw=1.5, zorder=4, label=F.REGN[reg], alpha=0.9)
    r0 = mech.get('R0', [])
    ax.set_xlabel('instances released before their label (%)'); ax.set_ylabel('release precision (%)')
    F.clean(ax, grid='both')
    ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.45), fontsize=16, markerscale=0.75)
    yl = ax.get_ylim(); ax.set_ylim(yl[0] - 0.15 * (100 - yl[0]), 100.5)
    ax.set_yticks([t for t in ax.get_yticks() if yl[0] - 1 <= t <= 100])
    if r0:
        pass
    xl = ax.get_xlim(); ax.set_xlim(0, xl[1])
    # (d) class-mix bias of the revealed window, raw vs inverse-probability weighted
    ax = fig.add_subplot(gs[1, 1]); axes['d'] = ax
    for ri, reg in enumerate(regs):
        rows = mech.get(reg, [])
        if not rows:
            continue
        raw = np.mean([r['tv_raw'] for r in rows]); ipw = np.mean([r['tv_ipw'] for r in rows])
        F.grad_bar(ax, ri - 0.19, raw, 0.36, '#F97362', '#FDBA74', z=3)
        F.grad_bar(ax, ri + 0.19, ipw, 0.36, '#4C1D95', '#8B5CF6', z=3)
        ax.text(ri - 0.19, raw + 0.004, f'{raw:.3f}', ha='center', va='bottom', fontsize=15, color=INK)
        ax.text(ri + 0.19, ipw + 0.004, f'{ipw:.3f}', ha='center', va='bottom', fontsize=15, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([F.REGN[r] for r in regs])
    ax.set_ylabel('class-mix TV distance')
    ax.set_xlim(-0.5, 2.5)
    yl = ax.get_ylim(); ax.set_ylim(0, yl[1] * 1.42)
    F.clean(ax)
    ax.legend(handles=[Patch(fc='#F97362', label='revealed births, without weights'),
                       Patch(fc='#6D28D9', label='revealed births, weighted by $1/F_k$')], loc='upper left',
              fontsize=16)
    for k, yy in [('a', 0.952), ('b', 0.952), ('c', 0.482), ('d', 0.482)]:
        F.flabel(fig, axes[k], k, yy)
    F.save(fig, os.path.join(FD, 'fig3_mechanism'))
    plt.close(fig)


# =====================================================================================================  Fig. 4
def fig_sensitivity():
    sw = DATA['sweeps']
    fig = plt.figure(figsize=(17.5, 10.0))
    gs = fig.add_gridspec(2, 2, wspace=0.16, hspace=0.36, left=0.062, right=0.985, top=0.915, bottom=0.095)
    axes = {}
    dsl = sorted({k[0] for k in sw})
    meth = [('HERALD', GOLD[0], '-', 'o', 'HERALD'), ('HERALD-noS', '#A78BFA', (0, (4, 2)), 'o', 'HERALD without survival evidence'),
            ('ARF-esdfm', PAL['ARF-esdfm'], '-', 's', 'ES-DFM')]
    specs = [('ratio', (1.0, 3.0, 10.0, 30.0, 100.0), 'slowest / fastest class mean delay', 'a'),
             ('scale', (0.25, 0.5, 1.0, 2.0, 4.0), 'delay scale factor', 'b')]
    for si, (tag, vals, xl, lab) in enumerate(specs):
        ax = fig.add_subplot(gs[0, si]); axes[lab] = ax
        for n, c, ls, mk, nm in meth:
            ys, lo_, hi_ = [], [], []
            for v in vals:
                g = [100 * (sw[(d, n, tag, v)] - sw[(d, 'ARF', tag, v)]) for d in dsl
                     if (d, n, tag, v) in sw and (d, 'ARF', tag, v) in sw]
                ys.append(np.mean(g) if g else np.nan)
                lo_.append(np.min(g) if g else np.nan); hi_.append(np.max(g) if g else np.nan)
            if n == 'HERALD':
                ax.fill_between(vals, lo_, hi_, color=F.BAND, alpha=1.0, lw=0, zorder=1)
            ax.plot(vals, ys, color=c, lw=4.2 if n == 'HERALD' else 3.0, ls=ls, marker=mk,
                    ms=13 if n == 'HERALD' else 10.5, markeredgecolor='white', markeredgewidth=1.5, label=nm,
                    zorder=5 if n == 'HERALD' else 3)
        ax.axhline(0, color='#8A94A6', lw=1.7)
        ax.set_xscale('log'); ax.set_xticks(vals); ax.set_xticklabels([f'{v:g}' for v in vals]); ax.minorticks_off()
        ax.set_xlabel(xl); ax.set_ylabel('gain over ARF (points)')
        F.clean(ax)
        if si == 0:
            hd, lb = ax.get_legend_handles_labels()
            hd.append(Patch(fc=F.BAND, ec='none')); lb.append('HERALD range over streams')
            fig.legend(hd, lb, ncol=4, fontsize=16, loc='upper center', bbox_to_anchor=(0.53, 1.0),
                       columnspacing=1.6, borderaxespad=0.2, handlelength=2.2)
    # (c) robustness
    ax = fig.add_subplot(gs[1, 0]); axes['c'] = ax
    tags = [('beta=0.5', 'feature-dependent\ndelay, $\\beta=0.5$'), ('beta=1.0', 'feature-dependent\ndelay, $\\beta=1$'),
            ('swap', 'laws reassigned\nat $T/2$')]
    nb = len(meth); bw = 0.84 / nb
    for ti, (tg, tl) in enumerate(tags):
        for j_, (n, c, ls, mk, nm) in enumerate(meth):
            g = [100 * (sw[(d, n, 'robust', tg)] - sw[(d, 'ARF', 'robust', tg)]) for d in dsl
                 if (d, n, 'robust', tg) in sw and (d, 'ARF', 'robust', tg) in sw]
            if not g:
                continue
            v = np.mean(g); x = ti + (j_ - (nb - 1) / 2) * bw
            if n == 'HERALD' and v > 0:
                F.grad_bar(ax, x, v, bw * 0.9, GOLD[1], GOLD[0], z=3)
            else:
                ax.bar(x, v, bw * 0.9, color=F.lighten(c, 0.05), zorder=3, edgecolor='white', lw=0.6,
                       hatch='//' if n == 'HERALD-noS' else None)
            ax.scatter(np.full(len(g), x), g, s=55, color=INK, alpha=0.6, zorder=4, edgecolor='white', lw=0.8)
    ax.axhline(0, color='#8A94A6', lw=1.7)
    ax.set_xticks(range(len(tags))); ax.set_xticklabels([t[1] for t in tags])
    ax.set_ylabel('gain over ARF (points)'); ax.set_xlim(-0.5, len(tags) - 0.5)
    F.clean(ax)
    yl = ax.get_ylim(); ax.set_ylim(yl[0], yl[1] + 0.12 * (yl[1] - yl[0]))
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=INK, alpha=0.6, ms=8, label='one stream')],
              fontsize=15.5, loc='upper right', handletextpad=0.2)
    # (d) gain versus class information in the delay
    ax = fig.add_subplot(gs[1, 1]); axes['d'] = ax
    rows = DATA.get('gain_mi', [])
    cmap = {'R0': '#94A3B8', 'R1': '#7C3AED', 'R2': '#0EA5A4', 'R3': '#F97316', 'R4': '#E11D48'}
    for reg in ['R0', 'R1', 'R2', 'R3', 'R4']:
        rr = [r for r in rows if r['reg'] == reg]
        if not rr:
            continue
        ax.scatter([r['mi'] for r in rr], [r['gain'] for r in rr], s=120, color=cmap[reg], alpha=0.85,
                   edgecolor='white', lw=1.1, zorder=3,
                   label={'R0': 'R0', 'R1': 'R1 and sensitivity settings', 'R2': 'R2', 'R3': 'feature-dependent',
                          'R4': 'reassigned laws'}[reg])
    if rows:
        x = np.array([r['mi'] for r in rows]); yv = np.array([r['gain'] for r in rows])
        from scipy import stats as _st
        rho, pr = _st.spearmanr(x, yv)
        bfit = np.polyfit(x, yv, 1); xx = np.linspace(0, x.max() * 1.03, 50)
        ax.plot(xx, np.polyval(bfit, xx), color=INK, lw=2.6, ls=(0, (5, 3)), zorder=2)
        ax.text(0.98, 0.96, 'Spearman $\\rho$ = ' + f'{rho:.2f}', transform=ax.transAxes, ha='right',
                va='top', fontsize=16, color=INK)
        DATA['gain_mi_stats'] = (rho, pr, len(rows))
    ax.axhline(0, color='#8A94A6', lw=1.7)
    ax.set_xlabel('class information in the delay,  $I(Y;\\log D)\\,/\\,H(Y)$')
    ax.set_ylabel('gain over ARF (points)')
    F.clean(ax, grid='both')
    ax.set_xlim(-0.03, 1.02); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(fontsize=15, loc='upper center', bbox_to_anchor=(0.56, 0.89), ncol=2, columnspacing=0.6,
              handletextpad=0.1, labelspacing=0.35)
    for k, yy in [('a', 0.925), ('b', 0.925), ('c', 0.465), ('d', 0.465)]:
        F.flabel(fig, axes[k], k, yy)
    F.save(fig, os.path.join(FD, 'fig4_sensitivity'))
    plt.close(fig)


# =====================================================================================================  Fig. 5
def fig_plugin():
    fig = plt.figure(figsize=(18.5, 7.0))
    axes = {}
    # (a) plug-in dumbbells
    ax = fig.add_axes([0.082, 0.115, 0.265, 0.745]); axes['a'] = ax
    pl = DATA['plugin']
    learners = [L for L in ['NB', 'HT', 'SRP', 'LB', 'KNN', 'SAMkNN', 'AMF', 'ARF'] if L in pl]
    POOLC = '#2563EB'
    for i, L in enumerate(learners):
        d = pl[L]
        cells = d['cells']
        inf = np.array([c[1] != 'R0' for c in cells])
        for off, msk, lab in [(-0.2, ~inf, 'R0'), (0.2, inf, 'R1+R2')]:
            a, b = 100 * d['naive'][msk].mean(), 100 * d['herald'][msk].mean()
            y_ = i + off
            ax.plot([a, b], [y_, y_], color='#C4B5FD' if lab != 'R0' else '#CBD5E1', lw=6.5, solid_capstyle='round',
                    zorder=2)
            ax.scatter([a], [y_], s=125, color='#94A3B8', zorder=3, edgecolor='white', lw=1.3)
            if 'pool' in d:
                pv = 100 * d['pool'][msk].mean()
                ax.scatter([pv], [y_], s=120, marker='D', color=POOLC, zorder=5, edgecolor='white', lw=1.2)
            ax.scatter([b], [y_], s=175, color=GOLD[0] if lab != 'R0' else '#64748B', zorder=4, edgecolor='white',
                       lw=1.3)
            right = max(a, b, 100 * d['pool'][msk].mean() if 'pool' in d else a)
            ax.text(right + 0.55, y_, f'{b - a:+.1f}'.replace('-', '\u2212'), va='center', fontsize=15,
                    color=GOLD3[0] if lab != 'R0' else SUB, fontweight='semibold')
    ax.set_yticks(range(len(learners))); ax.set_yticklabels([NICE.get(L, L) for L in learners])
    ax.set_ylim(-0.55, len(learners) - 0.45)
    ax.set_xlabel('mean accuracy (%)')
    lo_ = min(100 * min(pl[L]['naive'][[c[1] != 'R0' for c in pl[L]['cells']]].mean(),
                        pl[L]['naive'][[c[1] == 'R0' for c in pl[L]['cells']]].mean()) for L in learners)
    hi_ = max(100 * max(np.max([pl[L][k][[c[1] != 'R0' for c in pl[L]['cells']]].mean() for k in pl[L] if k != 'cells']),
                        np.max([pl[L][k][[c[1] == 'R0' for c in pl[L]['cells']]].mean() for k in pl[L] if k != 'cells']))
              for L in learners)
    ax.set_xlim(lo_ - 0.8, hi_ + 2.7)
    F.clean(ax, grid='x')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color='#94A3B8', ms=11, label='trained on arrived labels'),
                       Line2D([], [], marker='D', ls='', color=POOLC, ms=10, label='Pool($L$, kNN)'),
                       Line2D([], [], marker='o', ls='', color=GOLD[0], ms=12, label='HERALD[$L$] (R1, R2)'),
                       Line2D([], [], marker='o', ls='', color='#64748B', ms=12, label='HERALD[$L$] (R0)')],
              loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=15.5, columnspacing=1.0,
              handletextpad=0.1, borderaxespad=0.15, labelspacing=0.25)
    # (b) ablation
    ax = fig.add_axes([0.567, 0.115, 0.2, 0.775]); axes['b'] = ax
    ab = DATA['ablation']
    names = ab['names']; Mab = ab['M']
    show = [n for n in names if n not in ('HERALD',)]
    nice = {'HERALD-noS': 'No survival evidence', 'HERALD-revweight': 'Unweighted expert accuracy',
            'HERALD-loglin-rev': 'Stacking on revealed births', 'HERALD-norelease': 'No early release',
            'ARF-release': 'Arrival expert only', 'CLP-only': 'Fresh expert only',
            'CLP-noS': 'Fresh expert, no survival', 'HERALD-trueS': 'True delay laws',
            'ARF': 'ARF (reference)', 'Pool{ARF,KNN}': 'Pool(ARF, kNN) (reference)'}
    dl = [100 * (Mab[:, names.index(n)] - Mab[:, 0]).mean() for n in show]
    o = np.argsort(dl)
    for yi, j in enumerate(o):
        v = dl[j]; n = show[j]
        col = '#16A34A' if v > 0 else ('#F43F5E' if v < -0.5 else '#FDA4AF')
        if n == 'HERALD-trueS':
            col = '#94A3B8'
        if n in ('ARF', 'Pool{ARF,KNN}'):
            col = '#93C5FD' if n == 'Pool{ARF,KNN}' else '#CBD5E1'
        ax.barh(yi, v, 0.72, color=col, zorder=3, hatch='//' if n in ('ARF', 'Pool{ARF,KNN}') else None,
                edgecolor='white', lw=0.5)
        ax.text(v + (0.12 if v >= 0 else -0.12), yi, f'{v:+.2f}'.replace('-', '\u2212'), va='center', ha='left' if v >= 0 else 'right',
                fontsize=15, color=INK)
    ax.set_yticks(range(len(show))); ax.set_yticklabels([nice.get(show[j], show[j]) for j in o])
    ax.set_ylim(-0.55, len(show) - 0.45)
    ax.axvline(0, color=INK, lw=1.6)
    lo, hi = min(dl), max(dl)
    ax.set_xlim(lo - 1.95, max(hi, 0) + 1.15); ax.set_xticks([-4, -2, 0, 2])
    ax.set_xlabel('change vs HERALD (points)')
    F.clean(ax, grid='x')
    # (c) runtime
    ax = fig.add_axes([0.872, 0.115, 0.112, 0.775]); axes['c'] = ax
    rt = DATA.get('runtime_seq', DATA['runtime'])
    names = [n for n in ['NB', 'HT', 'KNN', 'ARF', 'ARF-esdfm', 'ARF-st', 'SAMkNN', 'SRP', 'AMF', 'LB', 'HERALD']
             if n in rt]
    vals = [rt[n] for n in names]
    o = np.argsort(vals)
    for yi, j in enumerate(o):
        n = names[j]
        col = GOLD[0] if n.startswith('HERALD') else F.lighten(PAL.get(n, '#888'), 0.1)
        ax.barh(yi, vals[j], 0.72, color=col, zorder=3)
        ax.text(vals[j] + 0.06, yi, f'{vals[j]:.2f}', va='center', fontsize=15, color=INK)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([NICE.get(names[j], names[j]) for j in o])
    ax.set_ylim(-0.55, len(names) - 0.45)
    ax.set_xlabel('s per 1,000 instances')
    ax.set_xlim(0, max(vals) * 1.42)
    F.clean(ax, grid='x')
    for k in 'abc':
        F.flabel(fig, axes[k], k, 0.925)
    F.save(fig, os.path.join(FD, 'fig5_plugin_ablation'))
    plt.close(fig)


# =====================================================================================================  Fig. 6
def fig_real():
    R = DATA['real']
    fig = plt.figure(figsize=(18.0, 6.6))
    axes = {}
    y = R['y']; dm = R['delay_months']
    cl = [('fully paid', '#0EA5A4'), ('charged off', '#F43F5E')]
    # (a) delay distributions by class
    ax = fig.add_axes([0.06, 0.135, 0.26, 0.74]); axes['a'] = ax
    bins = np.arange(0, 46, 2)
    for k, (lab, c1) in enumerate(cl):
        h, _ = np.histogram(dm[y == k], bins=bins, density=True)
        ax.fill_between(bins[:-1] + 1, 0, 100 * h, step='mid', color=c1, alpha=0.22)
        ax.step(bins[:-1] + 1, 100 * h, where='mid', color=c1, lw=3.2,
                label=f'{lab}, median {np.median(dm[y == k]):.0f} months')
    ax.set_xlabel('months from issue to known outcome'); ax.set_ylabel('density (% per month)')
    ax.set_xlim(0, 45); ax.set_ylim(0, None)
    F.clean(ax)
    ax.legend(loc='upper left', fontsize=16, handlelength=1.3)
    # (b) survival: online estimate vs empirical
    ax = fig.add_axes([0.392, 0.135, 0.22, 0.74]); axes['b'] = ax
    sv = R['surv']
    if sv:
        mo = sv['edges'][1:] / sv['ipm']
        m = mo <= 44
        for k, (lab, c1) in enumerate(cl):
            ax.plot(mo[m], sv['S_emp'][k, m], color=c1, lw=10, alpha=0.22, solid_capstyle='round')
            ax.plot(mo[m], sv['S_est'][k, m], color=c1, lw=2.8, marker='o', ms=7.5, markeredgecolor='white',
                    markeredgewidth=1.0)
        ax.legend(handles=[Line2D([], [], color=INK, lw=10, alpha=0.22, label='empirical'),
                           Line2D([], [], color=INK, lw=2.8, marker='o', ms=7.5, label='online estimate')],
                  loc='lower left', fontsize=16)
    ax.set_xlabel('age (months)'); ax.set_ylabel('$S_k(a)$')
    ax.set_ylim(-0.02, 1.03); ax.set_xlim(0, 40)
    F.clean(ax)
    # (c) naive vs +HERALD, AUROC and balanced accuracy
    ax = fig.add_axes([0.698, 0.135, 0.297, 0.68]); axes['c'] = ax
    res = R['res']
    pairs = [(L, 'HERALD' if L == 'ARF' else f'HERALD[{L}]') for L in ['ARF', 'AMF', 'SAMkNN', 'KNN', 'HT', 'NB']]
    pairs = [p for p in pairs if p[0] in res and p[1] in res]
    for i, (L, H) in enumerate(pairs):
        for off, met, col in [(-0.19, 'auc', GOLD[0]), (0.19, 'bal', '#0EA5A4')]:
            a, b = 100 * res[L][met], 100 * res[H][met]
            y_ = i + off
            ax.plot([a, b], [y_, y_], color=F.lighten(col, 0.55), lw=6.5, solid_capstyle='round', zorder=2)
            ax.scatter([a], [y_], s=115, color='#94A3B8', zorder=3, edgecolor='white', lw=1.2)
            ax.scatter([b], [y_], s=165, color=col, zorder=4, edgecolor='white', lw=1.2)
            dv = round(b - a, 1)
            ax.text(max(a, b) + 0.3, y_, ('0.0' if dv == 0 else f'{dv:+.1f}'.replace('-', '\u2212')), va='center', fontsize=15, color=col,
                    fontweight='semibold')
    ax.set_yticks(range(len(pairs))); ax.set_yticklabels([NICE.get(p[0], p[0]) for p in pairs])
    ax.set_ylim(len(pairs) - 0.5, -0.55)
    ax.set_xlabel('AUROC or balanced accuracy (%)')
    allv = [100 * res[q][m_] for pr_ in pairs for q in pr_ for m_ in ('auc', 'bal')]
    ax.set_xlim(min(allv) - 0.45, max(allv) + 1.25)
    F.clean(ax, grid='x')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color='#94A3B8', ms=11, label='trained on arrived labels'),
                       Line2D([], [], marker='o', ls='', color=GOLD[0], ms=12, label='HERALD[$L$], AUROC'),
                       Line2D([], [], marker='o', ls='', color='#0EA5A4', ms=12, label='HERALD[$L$], BAcc')],
              loc='lower center', bbox_to_anchor=(0.42, 1.0), ncol=2, fontsize=15.5, columnspacing=0.6,
              handletextpad=0.05, borderaxespad=0.15)
    for k in 'abc':
        F.flabel(fig, axes[k], k, 0.925)
    F.save(fig, os.path.join(FD, 'fig6_lendingclub'))
    plt.close(fig)


CAPTIONS = [
    ('fig:method', r'Overview of HERALD. (0) Revealed and pending births at time $t$ under class-dependent label delays. '
     r'(1) Online survival tracker. (2) Censoring posterior of a pending instance. (3) Fresh expert by censored label '
     r'propagation. (4) Arrival expert with evidence-gated release. (5) Expert weighting by inverse-probability-weighted '
     r'(IPW) accuracy.'),
    ('fig:benchmark', r'Results on the nine real streams under three simulated delay regimes (27 tasks, mean of three random '
     r'seeds). (a) Mean prequential accuracy per regime and over all regimes. (b) Accuracy gain of HERALD over ARF, over '
     r'the most accurate of the eight ARF-based delay strategies of Tables~\ref{tab:main} and~\ref{S-tab:suppmeth} for each task, and over Pool(ARF, kNN), with the color '
     r'scale clipped at $\pm8$ points. (c) Average ranks of the 18 methods with the Nemenyi critical difference at the '
     r'5\% level. (d) Accuracy over the last 1,000 instances on INS-abr under R1.'),
    ('fig:mechanism', r'Behavior of HERALD. (a) Online estimates $\hat S_k(a)$ at the end of the stream '
     r'and true delay laws on INS-abr under R1. (b) Effective delay relative to the label delay for the fastest, middle, '
     r'and slowest thirds of the classes, averaged over the nine streams. (c) Share and precision of released instances '
     r'per stream under R1 and R2, with the marker area growing with the reduction of the effective delay. (d) '
     r'Total-variation (TV) distance between the class mix of revealed recent births and that of all recent births, without '
     r'weights and with weights $1/F_k$ from the true revelation probabilities.'),
    ('fig:sensitivity', r'Sensitivity of the accuracy gain over ARF. (a) Ratio between the slowest '
     r'and the fastest class mean delay in R1. (b) Factor applied to the delays and to the delay scale $M$ in R1. (c) '
     r'Feature-dependent delays and delay laws reassigned at $T/2$, with dots for single streams. (d) Gain against '
     r'$I(Y;\log D)/H(Y)$ for the 71 settings, with a least-squares fit. In (a)--(c), lines show the mean over Elec2, '
     r'Covtype, INS-abr, and INS-inc, and bands show the range of HERALD.'),
    ('fig:plugin', r'(a) Mean accuracy of eight learners $L$ trained on arrived labels, of Pool($L$, kNN), and of '
     r'HERALD[$L$] over the 27 tasks (no pool for kNN), with the gain of HERALD[$L$] over $L$. (b) Change in mean accuracy with respect to '
     r'HERALD when components are removed or replaced, with reference methods hatched. (c) Median running time per '
     r'1,000 instances on the nine streams under R1.'),
    ('fig:lendingclub', r'Lending Club stream. (a) Distribution of the months from issue to a known outcome. (b) Online survival estimate of '
     r'HERALD at the end of the stream and empirical survival. (c) AUROC and BAcc of six learners trained '
     r'on arrived labels and wrapped by HERALD (mean of three random seeds).'),
]


def write_captions():
    """Figure captions as LaTeX macros and as plain text, saved next to the figures."""
    md, tex = [], []
    for i, (lab, c) in enumerate(CAPTIONS, 1):
        md.append(f'Fig. {i} ({lab}). {c}')
        tex.append(r'\newcommand{\cap' + 'ABCDEF'[i - 1] + '}{' + c + '}')
    open(os.path.join(FD, 'captions.md'), 'w').write('\n\n'.join(md) + '\n')
    open(os.path.join(FD, 'captions.tex'), 'w').write('\n'.join(tex) + '\n')


if __name__ == '__main__':
    which = sys.argv[3].split(',') if len(sys.argv) > 3 else ['main']
    if 'main' in which:
        fig_main()
    if 'mech' in which:
        fig_mechanism()
    if 'sens' in which:
        fig_sensitivity()
    if 'plug' in which:
        fig_plugin()
    if 'real' in which:
        fig_real()
    if 'cap' in which:
        write_captions()
    print('done')
