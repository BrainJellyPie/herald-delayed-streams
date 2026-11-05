"""Standalone method figure for HERALD (no results, no experimental settings). White background.
Usage: python fig_method.py <out_dir>"""
import sys, os
import colorsys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Wedge, Polygon
from matplotlib.colors import to_rgb

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
plt.rcParams.update({'font.family': 'Inter', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter',
                     'mathtext.it': 'Inter:italic', 'mathtext.bf': 'Inter:bold', 'pdf.fonttype': 42})

INK = '#0F172A'; SUB = '#3F4B5E'
C = ['#0EA5A4', '#F97362', '#7C3AED']          # class colours: fast, medium, slow
ACC = {'A': '#4338CA', 'B1': '#0E7490', 'B2': '#7E22CE', 'C3': '#BE123C', 'C4': '#B45309', 'D': '#1D4ED8'}
CARD_BG = '#FBFBFC'; CARD_EC = '#DFE3EA'
INNER_BG = '#F2F3F6'; INNER_EC = '#D9DDE4'


def tint(c, f=0.9, sat=0.35):
    """light, low-saturation version of colour c (f = mix with white, sat = saturation factor)"""
    r, g, b = to_rgb(c)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(h, l, s * sat)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


W, H = 32.25, 12.9
SC = 0.6
fig = plt.figure(figsize=(W * SC, H * SC), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
fig.patch.set_facecolor('white')

FS = 17.0          # body text
FS2 = 16.0         # secondary text


def card(x, y, w, h, title, num, key, ts=20.5):
    c = ACC[key]
    for k, a in enumerate([0.045, 0.03, 0.018]):
        ax.add_patch(FancyBboxPatch((x + 0.04 + 0.04 * k, y - 0.06 - 0.04 * k), w, h,
                                    boxstyle='round,pad=0,rounding_size=0.42', fc='#1E293B', ec='none', alpha=a,
                                    zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.42', fc=CARD_BG, ec=CARD_EC,
                                lw=1.6, zorder=2))
    hh = 1.0
    hdr = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle='round,pad=0,rounding_size=0.42', fc=tint(c, 0.86, 0.45),
                         ec='none', zorder=3)
    ax.add_patch(hdr)
    ax.add_patch(plt.Rectangle((x, y + h - hh), w, 0.42, fc=tint(c, 0.86, 0.45), ec='none', zorder=3))
    ax.plot([x, x + w], [y + h - hh, y + h - hh], color=tint(c, 0.55, 0.7), lw=1.6, zorder=3.5)
    ax.add_patch(Circle((x + 0.62, y + h - hh / 2), 0.34, fc=c, ec='none', zorder=4))
    ax.text(x + 0.62, y + h - hh / 2 - 0.015, num, ha='center', va='center', fontsize=16.5, fontweight='bold',
            color='white', zorder=5)
    ax.text(x + 1.13, y + h - hh / 2 - 0.01, title, ha='left', va='center', fontsize=ts, fontweight='bold',
            color=c, zorder=5)


def arr(pts, color, lw=3.4, z=6, ms=14):
    """poly-line ending with a large arrow head; corners are mitred"""
    pts = np.asarray(pts, dtype=float)
    if len(pts) > 2:
        ax.plot(pts[:-1, 0], pts[:-1, 1], color=color, lw=lw, zorder=z, solid_capstyle='butt',
                solid_joinstyle='miter')
    a = FancyArrowPatch(tuple(pts[-2]), tuple(pts[-1]), arrowstyle='-|>,head_length=0.95,head_width=0.6',
                        mutation_scale=ms, lw=lw, color=color, zorder=z, shrinkA=0, shrinkB=0,
                        capstyle='butt', joinstyle='miter')
    ax.add_patch(a)


def pie(cx, cy, r, fr, z=8):
    st = 90
    for f, c in zip(fr, C):
        if f > 0:
            ax.add_patch(Wedge((cx, cy), r, st - 360 * f, st, fc=c, ec='white', lw=1.2, zorder=z))
            st -= 360 * f
    ax.add_patch(Circle((cx, cy), r, fc='none', ec='#334155', lw=1.9, zorder=z + 1))


def pill(x, y, text, color='#3730A3', fs=16.0, ha='center'):
    ax.text(x, y, text, ha=ha, va='center', fontsize=fs, color=color, fontweight='semibold', zorder=7,
            bbox=dict(boxstyle='round,pad=0.42,rounding_size=0.34', fc=INNER_BG, ec=INNER_EC, lw=1.4))


# ---------------------------------------------------------------- title strip
ax.text(0.15, 12.42, 'HERALD', fontsize=30, fontweight='black', color=INK, va='center')

Y0, Y1 = 0.1, 11.82
xa, wa = 0.12, 7.9
xb, wb = 8.78, 8.0
xc, wc = 17.72, 8.55
xd, wd = 27.03, 4.85
ym = 6.42     # top cards start here
hb = 5.62     # bottom card height (0.1 .. 5.72)

# ================================================================ A: stream with class-dependent delays
card(xa, Y0, wa, Y1 - Y0, 'Class-dependent label delays', '0', 'A', ts=19)
ty = 7.1
tnow = xa + wa - 1.0
wl = xa + 2.25
ax.add_patch(FancyBboxPatch((wl, 4.62), tnow - wl, 5.33, boxstyle='round,pad=0,rounding_size=0.28', fc=INNER_BG,
                            ec=INNER_EC, lw=1.4, zorder=2.5))
ax.text(wl + 0.18, 4.82, 'recent births', ha='left', va='bottom', fontsize=FS2, color='#3730A3',
        fontweight='semibold', zorder=3)
ax.add_patch(FancyArrowPatch((xa + 0.3, ty), (xa + wa - 0.22, ty), arrowstyle='-|>,head_length=0.9,head_width=0.5',
                             mutation_scale=15, lw=2.8, color=INK, zorder=5, shrinkA=0, shrinkB=0))
ax.text(tnow + 0.14, ty - 0.45, 'time', ha='left', va='center', fontsize=FS2, color=SUB, style='italic')
ax.plot([tnow, tnow], [4.62, 9.95], color=INK, lw=2.5, ls=(0, (4, 3)), zorder=4)
ax.text(tnow, 10.02, 'now  $t$', ha='center', va='bottom', fontsize=17.5, fontweight='bold', color=INK)
births = [(xa + 0.62, 2, 5.6), (xa + 1.08, 0, 0.55), (xa + 1.52, 1, 2.05), (xa + 1.98, 0, 0.75),
          (xa + 2.55, 2, 5.05), (xa + 3.02, 0, 0.6), (xa + 3.48, 1, 2.4), (xa + 3.95, 0, 0.8), (xa + 4.42, 2, 4.0),
          (xa + 4.88, 1, 1.25), (xa + 5.34, 0, 0.5), (xa + 5.78, 2, 3.2), (xa + 6.18, 1, 1.9), (xa + 6.52, 0, 0.75)]
pend = []
for bx, k, dl in births:
    if bx + dl <= tnow:
        h = 0.38 + 0.36 * dl
        xs = np.linspace(bx, bx + dl, 80)
        ys = ty + 0.24 + h * np.sin(np.pi * (xs - bx) / dl)
        ax.plot(xs, ys, color=C[k], lw=2.9, alpha=0.95, zorder=6, solid_capstyle='round')
        ax.add_patch(Circle((bx + dl, ty + 0.24), 0.12, fc=C[k], ec='white', lw=1.1, zorder=7))
        ax.add_patch(Circle((bx, ty), 0.22, fc=C[k], ec='white', lw=1.8, zorder=8))
    else:
        ax.add_patch(Circle((bx, ty), 0.22, fc='white', ec='#334155', lw=2.5, zorder=8))
        pend.append(bx)
for i, bx in enumerate([b for b in pend if tnow - b > 0.9]):
    yy = ty - 0.62 - 0.48 * i
    ax.add_patch(FancyArrowPatch((bx, yy), (tnow, yy), arrowstyle='<|-|>,head_length=0.7,head_width=0.38',
                                 mutation_scale=12, lw=2.0, color='#64748B', zorder=5, shrinkA=0, shrinkB=0))
ax.text(xa + 0.32, ty - 0.95, 'ages', fontsize=FS2, color=SUB, va='center')
ax.text(xa + 0.32, ty - 1.55, '$a_j=t-s_j$', fontsize=17.5, color=INK, va='center')
# legend
ly = 3.78
for k in range(3):
    ax.add_patch(Circle((xa + 0.62 + 0.5 * k, ly), 0.22, fc=C[k], ec='white', lw=1.6, zorder=8))
ax.text(xa + 2.05, ly, 'revealed: label arrived', va='center', fontsize=FS, color=INK)
ax.add_patch(Circle((xa + 0.62, ly - 0.85), 0.22, fc='white', ec='#334155', lw=2.4, zorder=8))
ax.text(xa + 2.05, ly - 0.85, 'pending: label not arrived', va='center', fontsize=FS, color=INK)
for k, nm in enumerate(['fast', 'medium', 'slow']):
    yy = ly - 1.75
    xx = xa + [0.42, 2.3, 5.1][k]
    ax.plot([xx, xx + 0.58], [yy, yy], color=C[k], lw=6.5, solid_capstyle='round')
    ax.text(xx + 0.75, yy, nm, va='center', fontsize=FS, color=SUB)
pill(xa + wa / 2, 0.88, 'delay law $D\\,|\\,y=k$ differs by class', fs=16.5)

# ================================================================ B1: survival tracker
card(xb, ym, wb, Y1 - ym, 'Online survival tracker', '1', 'B1')
iax = fig.add_axes([(xb + 0.95) / W, (ym + 0.72) / H, 3.35 / W, 3.45 / H])
a = np.linspace(0, 10, 300)
for k, (sc, sh) in enumerate([(0.9, 1.6), (2.6, 1.8), (6.2, 2.4)]):
    S = np.exp(-(a / sc) ** sh)
    iax.plot(a, S, color=C[k], lw=4.2, solid_capstyle='round')
    iax.fill_between(a, 0, S, color=C[k], alpha=0.07)
iax.axvline(3.4, color=INK, lw=2.0, ls=(0, (3, 2)))
iax.text(3.65, 0.98, '$a_j$', fontsize=17.5, color=INK, va='top')
iax.set_xlim(0, 10); iax.set_ylim(0, 1.05)
iax.set_xticks([]); iax.set_yticks([0, 1]); iax.set_yticklabels(['0', '1'], fontsize=15, color=SUB)
iax.set_xlabel('age $a$', fontsize=FS, color=SUB, labelpad=2)
iax.set_ylabel('$S_k(a)$', fontsize=17.5, color=INK, labelpad=-6)
iax.set_facecolor(CARD_BG)
for s in ['top', 'right']:
    iax.spines[s].set_visible(False)
for s in ['left', 'bottom']:
    iax.spines[s].set_color('#94A3B8'); iax.spines[s].set_linewidth(1.6)
tx = xb + 4.62
ax.text(tx, 10.3, '$S_k(a)=\\Pr(D>a\\,|\\,y=k)$', fontsize=17, color=INK, va='center')
for i, s in enumerate(['competing risks:', 'event = label arrival', 'type = class', 'censored = pending']):
    ax.text(tx, 9.52 - 0.53 * i, s, fontsize=FS2, color=INK if i == 0 else SUB, va='center',
            fontweight='semibold' if i == 0 else 'normal')

# ================================================================ B2: censoring posterior
card(xb, Y0, wb, hb, 'Censoring posterior', '2', 'B2')
pv = np.array([0.46, 0.34, 0.20]); sv = np.array([0.06, 0.42, 0.88]); qv = pv * sv / (pv * sv).sum()
bw = 0.44; byb = 1.02
gx = [xb + 0.42, xb + 3.02, xb + 5.62]
for gi, (lab, vals) in enumerate([('$p(k\\,|\\,x_j)$', pv), ('$S_k(a_j)$', sv), ('$q_j(k)$', qv)]):
    for k, v in enumerate(vals):
        ax.add_patch(FancyBboxPatch((gx[gi] + k * (bw + 0.1), byb), bw, 0.05 + 1.6 * v,
                                    boxstyle='round,pad=0,rounding_size=0.07', fc=C[k], ec='none', zorder=6))
    ax.plot([gx[gi] - 0.1, gx[gi] + 3 * bw + 0.3], [byb - 0.03] * 2, color='#94A3B8', lw=1.8, zorder=5)
    ax.text(gx[gi] + 1.5 * bw + 0.1, byb - 0.24, lab, ha='center', va='top', fontsize=17.5, color=INK)
ax.text(gx[0] + 3 * bw + 0.73, byb + 0.75, '$\\times$', fontsize=28, ha='center', va='center', color=SUB)
ax.text(gx[1] + 3 * bw + 0.73, byb + 0.75, '$\\propto$', fontsize=28, ha='center', va='center', color=SUB)

# ================================================================ C3: censored label propagation
card(xc, ym, wc, Y1 - ym, 'Fresh expert', '3', 'C3')
qx, qy = xc + 1.98, 8.72
nb = [(-1.45, 1.05, 'r', 0), (-1.7, -0.42, 'p', [0.12, 0.25, 0.63]), (-0.62, -1.2, 'r', 2),
      (0.9, -1.0, 'p', [0.05, 0.30, 0.65]), (1.5, 0.32, 'r', 1), (0.55, 1.35, 'p', [0.55, 0.30, 0.15]),
      (-0.38, 1.62, 'r', 0)]
for dx, dy, kind, val in nb:
    ax.plot([qx, qx + dx], [qy, qy + dy], color='#C3CAD5', lw=2.6, zorder=5)
for dx, dy, kind, val in nb:
    if kind == 'r':
        ax.add_patch(Circle((qx + dx, qy + dy), 0.33, fc=C[val], ec='white', lw=2.2, zorder=8))
    else:
        pie(qx + dx, qy + dy, 0.35, val)
star = Polygon([(qx + 0.5 * np.cos(np.pi / 2 + i * np.pi / 5) * (1 if i % 2 == 0 else 0.45),
                 qy + 0.5 * np.sin(np.pi / 2 + i * np.pi / 5) * (1 if i % 2 == 0 else 0.45)) for i in range(10)],
               closed=True, fc='#FBBF24', ec='#92400E', lw=1.8, zorder=10)
ax.add_patch(star)
ax.text(qx, ym + 0.36, 'new instance $x_t$', ha='center', va='center', fontsize=FS2, color=SUB)
tx = xc + 3.98
for i, (s, st) in enumerate([('kNN over recent births', 'b'), ('revealed: one-hot target', 'n'),
                             ('pending: target $\\ell_j$', 'n'), ('targets refreshed as', 'n'),
                             ('ages grow and labels', 'n'), ('arrive', 'n')]):
    ax.text(tx, 10.3 - 0.55 * i, s, fontsize=FS if st == 'b' else FS2, color=INK if st == 'b' else SUB,
            fontweight='semibold' if st == 'b' else 'normal', va='center')
ax.text(tx, 6.86, '$\\Rightarrow$ fresh posterior $p_F(k\\,|\\,x_t)$', fontsize=15.5, color=ACC['C3'], va='center',
        fontweight='semibold')

# ================================================================ C4: evidence-gated release
card(xc, Y0, wc, hb, 'Evidence-gated early release', '4', 'C4', ts=20)
for i, cx in enumerate([xc + 0.82, xc + 1.82, xc + 2.82]):
    cy = 3.05
    ax.plot([cx - 0.38, cx, cx + 0.38], [cy + 0.62, cy + 1.25, cy + 0.62], color='#B45309', lw=2.6, zorder=7)
    for (ex, ey) in [(cx, cy + 1.25), (cx - 0.38, cy + 0.62), (cx + 0.38, cy + 0.62)]:
        ax.add_patch(Circle((ex, ey), 0.15, fc='#F59E0B', ec='white', lw=1.3, zorder=8))
    ax.plot([cx - 0.58, cx - 0.38, cx - 0.18], [cy, cy + 0.62, cy], color='#B45309', lw=2.2, zorder=7)
    for ex in [cx - 0.58, cx - 0.18]:
        ax.add_patch(Circle((ex, cy), 0.12, fc='#FCD34D', ec='white', lw=1.1, zorder=8))
ax.text(xc + 1.82, 2.55, 'arrival expert', ha='center', va='center', fontsize=FS2, color=SUB)
ax.add_patch(FancyBboxPatch((xc + 3.58, 2.2), wc - 3.85, 2.42, boxstyle='round,pad=0,rounding_size=0.25',
                            fc=INNER_BG, ec=INNER_EC, lw=1.4, zorder=5))
ax.text(xc + 3.82, 4.18, 'train early on $(x_j,k^\\ast)$ if', fontsize=FS2, color=INK, va='center', zorder=6)
ax.text(xc + 3.82, 3.42, '$Q_j(k^\\ast)\\geq\\tau$', fontsize=17.5, color=INK, va='center', zorder=6)
ax.text(xc + 3.82, 2.68, 'censoring share $r_j\\geq\\omega$', fontsize=FS2, color=INK, va='center', zorder=6)
ax.text(xc + wc / 2, 1.58, '$\\Rightarrow$ arrival posterior $p_A(k\\,|\\,x_t)$', fontsize=FS2, color=ACC['C4'],
        ha='center', va='center', fontweight='semibold', zorder=6)
pill(xc + wc / 2, 0.68, 'disagreeing true label $\\rightarrow$ additional update', color='#9A3412', fs=15.5)

# ================================================================ D: IPW weighting + output
card(xd, Y0, wd, Y1 - Y0, 'Expert weighting', '5', 'D', ts=18.5)
# weighted revealed instances: bigger circles for slow classes (larger 1/F)
for i, (k, r) in enumerate([(0, 0.18), (0, 0.18), (1, 0.3), (0, 0.18), (2, 0.46), (1, 0.3)]):
    ax.add_patch(Circle((xd + 0.55 + 0.75 * i, 8.75), r, fc=C[k], ec='white', lw=1.6, zorder=8, alpha=0.95))
ax.text(xd + wd / 2, 7.72, '$w_j=1/F_{y_j}(a_j)$', ha='center', fontsize=19, color=INK, va='center')
ax.text(xd + wd / 2, 7.05, '$F_k=1-S_k$', ha='center', fontsize=FS2, color=SUB, va='center')
ax.add_patch(FancyBboxPatch((xd + 0.25, 3.92), wd - 0.5, 2.72, boxstyle='round,pad=0,rounding_size=0.25',
                            fc=INNER_BG, ec=INNER_EC, lw=1.4, zorder=5))
ax.text(xd + wd / 2, 6.22, 'weighted accuracy', ha='center', fontsize=FS2, color=INK, va='center', zorder=6,
        fontweight='semibold')
ax.text(xd + wd / 2, 5.55, '$\\widehat{\\mathrm{Acc}}_u=\\Sigma_j\\,w_j c_{uj}\\,/\\,\\Sigma_j\\,w_j$', ha='center',
        fontsize=17, color=INK, va='center', zorder=6)
ax.text(xd + wd / 2, 4.98, '$c_{uj}=1$ if expert $u$ is correct', ha='center', fontsize=14.5, color=SUB, va='center',
        zorder=6)
ax.text(xd + wd / 2, 4.36, '$\\lambda_u\\propto\\exp(\\eta\\,\\widehat{\\mathrm{Acc}}_u)$', ha='center', fontsize=17, color=INK,
        va='center', zorder=6)
for i, (lab, val, col) in enumerate([('fresh', 0.62, '#E11D48'), ('arrival', 0.38, '#D97706')]):
    yb = 3.2 - 0.68 * i
    ax.text(xd + 0.3, yb, lab, fontsize=FS2, color=col, va='center', fontweight='bold')
    ax.add_patch(FancyBboxPatch((xd + 1.75, yb - 0.2), (wd - 2.0) * val, 0.4,
                                boxstyle='round,pad=0,rounding_size=0.13', fc=col, ec='none', zorder=6, alpha=0.9))
ax.add_patch(FancyBboxPatch((xd + 0.25, 0.38), wd - 0.5, 1.12, boxstyle='round,pad=0,rounding_size=0.45',
                            fc=tint(ACC['D'], 0.86, 0.45), ec=tint(ACC['D'], 0.45, 0.8), lw=2.0, zorder=6))
ax.text(xd + wd / 2, 0.94, 'prediction  $\\hat y_t$', ha='center', va='center', fontsize=19, color=ACC['D'],
        fontweight='bold', zorder=7)

# ================================================================ arrows (all horizontal or vertical)
g2 = (xb + wb + xc) / 2
arr([(xa + wa + 0.06, 9.25), (xb - 0.08, 9.25)], ACC['B1'])
arr([(xa + wa + 0.06, 2.6), (xb - 0.08, 2.6)], ACC['B2'])
arr([(xb + wb / 2, ym - 0.04), (xb + wb / 2, Y0 + hb + 0.07)], ACC['B1'])
arr([(xb + wb + 0.06, 2.6), (xc - 0.08, 2.6)], ACC['B2'])
arr([(xb + wb + 0.06, 4.75), (g2, 4.75), (g2, 9.25), (xc - 0.08, 9.25)], ACC['B2'])
arr([(xc + wc + 0.06, 9.25), (xd - 0.08, 9.25)], ACC['C3'])
arr([(xc + wc + 0.06, 2.6), (xd - 0.08, 2.6)], ACC['C4'])

os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'fig1_method.pdf'), facecolor='white')
fig.savefig(os.path.join(OUT, 'fig1_method.png'), dpi=200, facecolor='white')
print('saved')
