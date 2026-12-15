"""Poster figures from saved stats tests: `python make_figures.py [ids...]` renders figures/{id}.png per figures.json."""
import io
import json
import pathlib
import re
import sys
import urllib.request
from collections import Counter

import numpy as np

import matplotlib
from matplotlib.transforms import offset_copy
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from PIL import Image
from matplotlib.transforms import blended_transform_factory

from neuropy.ui.stats_tests_backend import StatsResult, StatsTestConfig, _ViewConfig, _star, pairwise_pvals
from neuropy.ui import stats_tests_plot
from neuropy.ui.stats_tests_plot import draw_stats_figure, fit_figure_rect

HERE = pathlib.Path(__file__).parent
STATS = HERE.parents[1] / 'data' / 'project_test2' / 'stats_results'
FITS = HERE.parents[1] / 'data' / 'project_test2' / 'jitter'
DPI = 300
NSD = ('RatK_Day2', 'RatN_Day2', 'RatR_Day1NSD', 'RatS_Day2NSD', 'RatU_Day2NSD', 'RatV_Day1NSD', 'RatV_Day3NSD')
SD = ('RatJ_Day1', 'RatK_Day1', 'RatN_Day1', 'RatR_Day2SD', 'RatS_Day3SD', 'RatU_Day1SD', 'RatU_Day4SD', 'RatV_Day2SD')
_ALL = sorted(NSD + SD, key=lambda s: (s[3], int(re.search(r'Day(\d+)', s).group(1))))
SHORT = {s: s[3] + (str([x[3] for x in _ALL[:i + 1]].count(s[3])) if [x[3] for x in _ALL].count(s[3]) > 1 else '') for i, s in enumerate(_ALL)}
NAME = {s: f"{SHORT[s]}({'NSD' if s in NSD else 'SD'})" for s in _ALL}   # every session on the poster, e.g. U2(NSD)
FIGDIR = HERE / 'figures'
PALETTE = json.loads((HERE / 'palette.json').read_text())   # every colour on the poster; edit there to recolour in batch
BG, INK, BAND = (PALETTE[k] for k in ('surface', 'ink', 'band'))
CHUNKS = [PALETTE['groups'][n] for n in PALETTE['hours_ramp']]   # P1–P4 fills
CHUNK_LINES = [PALETTE['lines'][n] for n in PALETTE['hours_ramp']]   # P1–P4 lines and labels
INC, DEC, CTRL = (PALETTE['labels'][k] for k in ('increase', 'decrease', 'control'))
TITLE_COLOR = {'increased': INC, 'decreased': DEC, 'control': CTRL}
MIN_PT = 20   # no text on the poster is smaller, plots included, except CCG axes
CCG_PT = 9   # CCG ticks and axis labels, matching the template's PYR-INT/INT-PYR CCGs
FONT = 'Arial'   # one family across the poster, plots included
matplotlib.rcParams['font.family'] = FONT
FONT_SCALE = 1.45   # every figure is rendered at its poster slot's size and placed unscaled, so fonts match
stats_tests_plot.BRACKET_PT = MIN_PT * 1.1   # a bracket row clears its star at the poster's floor size


def floor_fonts(fig) -> None:
    for t in fig.findobj(Text):
        if t.get_text() and t.get_gid() != 'ccg':
            t.set_fontsize(max(t.get_fontsize(), MIN_PT))
            t.set_fontfamily(FONT)


def render_stats(fig_id: str, spec: dict) -> pathlib.Path:
    d = json.loads((STATS / spec['test']).read_text())
    results = []
    for rd in d['results']:
        sr = StatsResult(); sr.__setstate__(rd)
        if sr.resolution == spec.get('res', sr.resolution):
            results.append(sr)
    ramp = LinearSegmentedColormap.from_list('chunks', CHUNKS)
    for sr in results:   # one colour per group name across every plot, Qt defaults otherwise; numbered hours run through P1–P4
        for groups in (sr.groups, sr.plot_groups, sr.flagged_groups):
            for k, g in enumerate(groups or []):
                name = g.get('name', '')
                g['color'] = matplotlib.colors.to_hex(ramp(k / max(len(groups) - 1, 1))) if spec.get('hours') \
                    else PALETTE['groups'].get(name) or PALETTE['default'][k % len(PALETTE['default'])]
    tc = StatsTestConfig(); tc.__setstate__(d['test'])
    view = _ViewConfig(); view.__setstate__({**d['view'], **spec.get('view', {})})   # a poster-only override keeps the saved test as it is
    w, h = spec['size']
    fig = plt.figure(dpi=DPI)
    draw_stats_figure(fig, results, view, tc, dark=False)
    for t in fig.findobj(Text):
        t.set_fontsize(t.get_fontsize() * FONT_SCALE)
    ax = fig.axes[0]   # dots wear their group's colour, a shade darker
    bodies = sorted((c for c in ax.collections if type(c).__name__ == 'PolyCollection'), key=lambda c: c.get_paths()[0].vertices[:, 0].mean())
    cols = [c.get_facecolor()[0] for c in bodies] or [b.get_facecolor() for b in sorted(ax.patches, key=lambda b: b.get_x())]
    for c, col in zip((c for c in ax.collections if type(c).__name__ == 'PathCollection'), cols):
        c.set_facecolor(np.array(col[:3]) * PALETTE['dot_shade']); c.set_alpha(PALETTE['dot_alpha'])
    if spec.get('dots') is False:
        for c in [c for c in ax.collections if type(c).__name__ == 'PathCollection'] + [l for l in ax.lines if l.get_alpha() == 0.1]:
            c.remove()   # no per-pair dots or pairing lines
        top = 1.1 * max(b.get_height() for b in ax.patches)
        marks = [l for l in ax.lines if l.get_marker() == 3] + [t for t in ax.texts if t.get_text() and set(t.get_text()) <= set('*~')]
        y_of = lambda m: round(float(m.get_ydata()[0] if hasattr(m, 'get_ydata') else m.get_position()[1]), 6)
        levels = sorted({y_of(m) for m in marks})   # bracket rows were stacked above the dots; restack them above the bars
        step = 0.1 * top
        for m in marks:
            y = top + levels.index(y_of(m)) * step
            m.set_ydata([y, y]) if hasattr(m, 'get_ydata') else (m.set_y(y + 0.95 * step), m.set_va('top'))   # hung from the row above: a star's glyph sits high in its box
        ax.set_ylim(0, top + (len(levels) + 0.5) * step if levels else 1.25 * max(b.get_height() for b in ax.patches))
    for ax in fig.axes:   # the poster's label and the test's n; the rest of the test title is in the block header
        n = re.search(r'n=\S+', ax.get_title())
        ax.title.set_text(f"{spec['title']}  {n.group(0) if n else ''}".replace('\u2192', '->'))
        ax.title.set_gid('float')
        ax.title.set_color(TITLE_COLOR.get(spec['title'].split()[-1], INK))
    fit_figure_rect(fig, int(w * DPI), int(h * DPI), f'{w}:{h}')
    for ax in fig.axes:
        ax.set_ylabel(ax.get_ylabel().replace('value', 'conn strength').replace('conn strength', 'conn\nstrength' if h < 3 else 'conn strength'))   # short plots wrap it
    if spec.get('ticks'):   # e.g. hours 1–9 in place of the test's row names
        fig.axes[0].set_xticks(fig.axes[0].get_xticks(), spec['ticks'])
        fig.axes[0].set_xlabel(spec.get('xlabel', ''), fontsize=MIN_PT)
    if spec.get('xrot'):   # narrow plots: slanted group names stay apart
        plt.setp(fig.axes[0].get_xticklabels(), rotation=spec['xrot'], ha='right', rotation_mode='anchor')
    if spec.get('mark'):   # [first, last, text, stars?]: a span over the bars where the change sits
        a, b, txt, *stars = spec['mark']
        ax = fig.axes[0]
        xs, y = sorted(p.get_x() + p.get_width() / 2 for p in ax.patches), 1.18 * max(p.get_height() for p in ax.patches)
        ax.plot([xs[a - 1], xs[b - 1]], [y, y], color=DEC, lw=2, marker=3, markersize=5)
        names = [g['name'] for g in results[0].groups]
        p = {frozenset((r['a'], r['b'])): r['p_adj'] for r in pairwise_pvals(results[0].res, results[0].groups)}
        for k in range(a - 1, b - 1) if stars and stars[0] else ():   # each hour against the next, starred on the line between them
            star = _star(p.get(frozenset(names[k:k + 2]), 1.0), view.trend)
            if star:
                ax.text((xs[k] + xs[k + 1]) / 2, y, star, ha='center', va='center', color=DEC, fontsize=MIN_PT, weight='bold',
                        bbox=dict(fc='white', ec='none', pad=0.5))
        ax.text((xs[a - 1] + xs[b - 1]) / 2, y, txt, ha='center', va='bottom', color=DEC, fontsize=MIN_PT, weight='bold', gid='float',
                transform=offset_copy(ax.transData, fig=fig, y=8, units='points'))
        ax.set_ylim(0, 1.5 * max(p.get_height() for p in ax.patches))
    fig.subplots_adjust(left=(1.1 if h < 3 else 0.75) / w, right=1 - 0.1 / w, bottom=(1.05 if spec.get('chunks') else 0.9 if spec.get('xlabel') or spec.get('xrot') else 0.45) / h)
    if spec.get('square'):   # the test's own 1:1 plot box
        fig.axes[0].set_box_aspect(1)
    if spec.get('chunks'):   # the coloured chunk bar stands in for the x tick labels
        ax = fig.axes[0]
        ax.set_xticklabels([])
        under = blended_transform_factory(ax.transData, ax.transAxes)
        for i, (name, col) in enumerate(zip(spec['chunks'], CHUNKS)):
            ax.add_patch(plt.Rectangle((i - 0.5, -0.1), 1, 0.07, transform=under, color=col, lw=0, clip_on=False, gid='float'))
            ax.text(i, -0.065, name, transform=under, ha='center', va='center', color=CHUNK_LINES[i], fontsize=13, weight='bold', gid='float')
        ax.text(0.5, -0.12, spec['chunk_text'], transform=ax.transAxes, ha='center', va='top', fontsize=10, gid='float')
    if spec.get('inset'):   # headroom keeps the inset clear of the data, under the brackets
        ax = fig.axes[0]
        lo, hi = ax.get_ylim()
        ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= hi])
        ax.set_ylim(lo, lo + (hi - lo) / 0.62)
        ax.title.set_horizontalalignment('left'); ax.title.set_x(0)
        iax = ax.inset_axes([0.3, 0.62, 0.7, 0.38])
        iax.imshow(plt.imread(FIGDIR / f"{spec['inset']}.png")); iax.set_anchor('NE')
        iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_color('#888888')
    return save(fig, fig_id)


def render_pending(fig_id: str, spec: dict) -> pathlib.Path:
    """An empty plot with the test's categories, the size of the plot it stands in for."""
    w, h = spec['size']
    fig, ax = plt.subplots(figsize=(w, h), dpi=DPI)
    cats = spec['cats']
    ax.set_xlim(-0.6, len(cats) - 0.4)
    ax.set_ylim(0, 4)
    ax.set_xticks(range(len(cats)), cats, fontsize=14)
    ax.set_yticks([])
    ax.set_ylabel('log(conn strength + 1)', fontsize=14)
    ax.set_xlabel(spec.get('xlabel', ''), fontsize=14)
    for side in ax.spines.values():
        side.set(color='#999999', linestyle='--')
    ax.text(0.5, 0.5, 'pending', transform=ax.transAxes, ha='center', va='center', fontsize=26, color='#aaaaaa')
    ax.set_title(spec['title'], fontsize=15)
    fig.subplots_adjust(left=(1.1 if h < 3 else 0.75) / w, right=1 - 0.1 / w, bottom=(0.75 if spec.get('xlabel') else 0.45) / h, top=1 - 0.5 / h)
    return save(fig, fig_id)


def render_pie(fig_id: str, spec: dict) -> pathlib.Path:
    """Significant share of all pairs, the significant pairs broken down, and the counts beside them, in the poster's light theme."""
    pie = spec['pie']
    w, h = spec['size']
    fig = plt.figure(figsize=(w, h), dpi=DPI)
    sig, rest = pie['significant'], pie['n'] - pie['significant']
    fig.text(0.02, 0.97, f"{pie['title']}  n = {pie['n']}", ha='left', va='top', fontsize=16)
    big = fig.add_axes([0.0, 0.02, 0.36, 0.82])
    angle = 180 * sig / pie['n']
    big.pie([sig, rest], colors=['#4E9A4E', '#d0d0d0'], startangle=-angle, wedgeprops=dict(linewidth=0))
    rows = [('significant', sig, '#4E9A4E')]
    if pie['parts']:
        small = fig.add_axes([0.35, 0.22, 0.19, 0.42])
        small.pie([c for _, c, _ in pie['parts']], colors=[col for *_, col in pie['parts']], startangle=90, wedgeprops=dict(linewidth=0))
        for y in (1, -1):
            fig.add_artist(ConnectionPatch(xyA=(0, y), coordsA=small.transData, xyB=(0.75, 0.66 * y), coordsB=big.transData, color='#999999', lw=1))
        rows += [(name, c, col) for name, c, col in pie['parts']]
    for i, (name, c, col) in enumerate(rows):
        y = 0.8 - i * 0.12
        base = pie['n'] if name == 'significant' else sig
        fig.patches.append(plt.Rectangle((0.56, y - 0.03), 0.03, 0.06, color=col, transform=fig.transFigure))
        fig.text(0.6, y, f"{name} {c} ({100 * c / base:.0f}%)", va='center', fontsize=11)
    return save(fig, fig_id)


def render_int_inputs(fig_id: str, spec: dict) -> pathlib.Path:
    """Each interneuron's labelled PYR inputs stacked by label, one panel per session; ± above it where its rate changed."""
    rows = json.loads((HERE / spec['int_inputs']).read_text())
    w, h = spec['size']
    sessions = list(dict.fromkeys(r['session'] for r in rows))
    n = [sum(r['session'] == s for r in rows) for s in sessions]
    fig, axes = plt.subplots(1, len(sessions), figsize=(w, h), dpi=DPI, sharey=True, gridspec_kw=dict(width_ratios=[max(k, 2) for k in n], wspace=0.15))
    top = 1.15 * max(r['inc'] + r['dec'] + r['ctrl'] for r in rows)
    for ax, s in zip(axes, sessions):
        g = sorted((r for r in rows if r['session'] == s), key=lambda r: (r['dec'] - r['inc']) / (r['inc'] + r['dec'] + r['ctrl']))
        for x, r in enumerate(g):
            bottom = 0
            for k, col in (('inc', INC), ('dec', DEC), ('ctrl', CTRL)):
                ax.bar(x, r[k], bottom=bottom, color=col, width=0.8, linewidth=0)
                bottom += r[k]
            if r['rate']:
                ax.text(x, bottom + 0.4, '+' if r['rate'] == '+' else '\u2212', ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax.set_xlim(-0.6, max(len(g), 2) - 0.4)
        ax.set_ylim(0, top)
        ax.set_xticks([])
        ax.set_xlabel(SHORT[s], fontsize=MIN_PT).set_gid('float')
        ax.spines[['top', 'right']].set_visible(False)
        if ax is not axes[0]:
            ax.spines['left'].set_visible(False)
            ax.tick_params(axis='y', length=0)
    axes[0].set_ylabel('PYR inputs', fontsize=MIN_PT)
    fig.text(0.01, 0.99, f"\u00b1 INT rate {spec['span']}", ha='left', va='top', fontsize=MIN_PT, gid='float')
    floor_fonts(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.3)
    return save(fig, fig_id)


def draw_probe(ax, s: str, d: dict, links: list, marks: dict, alpha: float, notes: bool = True, arrow: dict = None) -> None:
    """Labelled PYR->INT links on the probe, coloured by label, as solid-headed arrows when *arrow* styles them; ± beside INTs whose rate changed."""
    nz = d['neurons']
    used = sorted({i for l in links for i in (l['ref'], l['tgt'])})
    for l in sorted(links, key=lambda l: ('ctrl', 'dec', 'inc').index(l['label'])):
        a, b = nz[l['ref']], nz[l['tgt']]
        # arcs bow by their length; links on one shank bow sideways
        dx, dy = b['x'] - a['x'], b['y'] - a['y']
        mx, my = (a['x'] + b['x']) / 2 - 0.25 * dy, (a['y'] + b['y']) / 2 + 0.25 * abs(dx) * 0.3
        col = {'inc': INC, 'dec': DEC, 'ctrl': CTRL}[l['label']]
        if arrow:
            ax.add_patch(FancyArrowPatch((a['x'], a['y']), (b['x'], b['y']), connectionstyle=f"arc3,rad={arrow['rad']}", color=col, alpha=alpha,
                                         arrowstyle=f"-|>,head_length={arrow['head_length']},head_width={arrow['head_width']}",
                                         mutation_scale=arrow['scale'], lw=arrow['lw'], shrinkA=2, shrinkB=arrow['shrink'], zorder=2))
        else:
            ax.add_patch(PathPatch(Path([(a['x'], a['y']), (mx, my), (b['x'], b['y'])], [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
                                   fc='none', ec=col, lw=0.9, alpha=alpha))
    for i in used:
        n = nz[i]
        pyr = n['type'] == 'pyr'
        ax.plot(n['x'], n['y'], '^' if pyr else 'o', ms=3.5 if pyr else 5, color='#c0392b' if pyr else '#2f5fd0', zorder=3)
        if notes and not pyr and marks.get((s, n['id'])):
            ax.text(n['x'] + 25, n['y'] + 12, '+' if marks[(s, n['id'])] == '+' else '\u2212', fontsize=8, fontweight='bold', zorder=4)
    xs = [nz[i]['x'] for i in used]
    top = max(x['y1'] for x in d['shanks'])
    for sh in d['shanks']:
        if min(xs) - 100 <= sh['x0'] <= max(xs) + 100:
            ax.axvspan(sh['x0'], sh['x1'], color=BAND, zorder=0)
        if notes and any(sh['x0'] - 1 <= x <= sh['x1'] + 1 for x in xs):
            ax.text(sh['x1'] + 4, top + 30, str(sh['id'] + 1), fontsize=7, color='#777777', ha='left', va='top')
    ax.set_xlim(min(xs) - 60, max(xs) + 60)
    ax.set_ylim(-40, top + 40)
    ax.axis('off')


def save(fig, fig_id: str, parts: dict = None) -> pathlib.Path:
    """The image without its 'float' artists, which go to {fig_id}.json as boxes in inches from the top left; each of *parts* ({name: ax}) also alone as {fig_id}_{name}."""
    out = FIGDIR / f'{fig_id}.png'
    floor_fonts(fig)
    fig.canvas.draw()
    W, H = fig.get_size_inches()
    items = []
    for a in fig.findobj(lambda a: a.get_gid() == 'float' and a.get_visible() and (not isinstance(a, Text) or a.get_text())):
        bb = a.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        item = dict(x=bb.x0, y=H - bb.y1, w=bb.width, h=bb.height)
        if isinstance(a, Text):
            item.update(text=a.get_text(), size=a.get_fontsize(), color=matplotlib.colors.to_hex(a.get_color()),
                        bold=a.get_fontweight() in ('bold', 700), rotation=a.get_rotation(), ha=a.get_horizontalalignment())
        else:
            item.update(fill=matplotlib.colors.to_hex(a.get_facecolor()), alpha=a.get_alpha() or 1.0)
        items.append(item)
        a.set_visible(False)
    fig.canvas.draw()
    boxes = {n: ax.get_tightbbox().transformed(fig.dpi_scale_trans.inverted()) for n, ax in (parts or {}).items()}   # floats hidden: a panel crops to what it draws
    anchors = getattr(fig, 'anchors', {})
    (FIGDIR / f'{fig_id}.json').write_text(json.dumps(dict(size=[W, H], items=items, anchors=anchors)))
    fig.savefig(out, dpi=DPI, facecolor=BG)
    for a in fig.findobj(lambda a: a.get_gid() == 'whole'):   # dividers belong to the whole figure only
        a.set_visible(False)
    split = FIGDIR / f'{fig_id}_split.png'
    if boxes:
        fig.savefig(split, dpi=DPI, facecolor=BG)
    plt.close(fig)
    for n, bb in boxes.items():   # one movable image per panel, its floats and anchors shifted with it
        x0, y0, x1, y1 = max(bb.x0, 0), max(H - bb.y1, 0), min(bb.x1, W), min(H - bb.y0, H)
        Image.open(split).crop([round(v * DPI) for v in (x0, y0, x1, y1)]).save(FIGDIR / f'{fig_id}_{n}.png', dpi=(DPI, DPI))
        inside = [dict(it, x=it['x'] - x0, y=it['y'] - y0) for it in items if x0 <= it['x'] + it['w'] / 2 <= x1 and y0 <= it['y'] + it['h'] / 2 <= y1]
        near = {k: [a - x0, b - y0] for k, (a, b) in anchors.items() if x0 <= a <= x1 and y0 <= b <= y1}
        (FIGDIR / f'{fig_id}_{n}.json').write_text(json.dumps(dict(size=[x1 - x0, y1 - y0], at=[x0, y0], items=inside, anchors=near)))
    split.unlink(missing_ok=True)
    return out


def render_int_network(fig_id: str, spec: dict) -> pathlib.Path:
    """Each session's labelled PYR->INT links on the probe, under one bold condition label."""
    every = json.loads((HERE / spec['int_network']).read_text())
    nets = {s: every[s] for s in spec['sessions']}
    marks = {(r['session'], r['id']): r['rate'] for r in json.loads((HERE / spec['int_inputs']).read_text())}
    fig, axes = plt.subplots(1, len(nets), figsize=spec['size'], dpi=DPI)
    for ax, (s, d) in zip(axes, nets.items()):
        draw_probe(ax, s, d, d['links'], marks, 0.3, notes=False, arrow=spec['arrow'])
        ax.set_title(SHORT[s], fontsize=16, pad=2, gid='float')
    fig.text(0.005, 0.5, spec['title'], rotation=90, ha='left', va='center', fontsize=26, weight='bold', color=spec['color'], gid='float')
    floor_fonts(fig)
    fig.tight_layout(pad=0.2, rect=(0.06, 0, 1, 1))
    for a, b in zip(axes, axes[1:]):   # one session per panel
        x = (a.get_position().x1 + b.get_position().x0) / 2
        fig.add_artist(plt.Line2D([x, x], [0.02, 0.98], color='#888888', lw=1.5, gid='whole'))
    fig.canvas.draw()
    fig.anchors = {f"{s}#{n['id']}": inches_at(fig, ax.transData.transform((n['x'], n['y'])))
                   for ax, (s, d) in zip(axes, nets.items()) for n in d['neurons'] if n['type'] != 'pyr'}   # where the poster marks an example's spot
    return save(fig, fig_id, dict(zip(nets, axes)))


def inches_at(fig, xy) -> list:
    """Display pixels as inches from the figure's top left."""
    return [xy[0] / fig.dpi, fig.get_size_inches()[1] - xy[1] / fig.dpi]


def draw_single(ax, r: dict, nets: dict, marks: dict, arrow: dict) -> None:
    """One interneuron with its own labelled inputs, titled by session, id, input labels and rate change."""
    d = nets[r['session']]
    t = next(i for i, x in enumerate(d['neurons']) if x['id'] == r['id'])
    draw_probe(ax, r['session'], d, [l for l in d['links'] if l['tgt'] == t], marks, 0.8, arrow=arrow)
    ax.set_title(f"{NAME[r['session']]} #{r['id']}\n"
                 f"{r['inc']}\u2191 {r['dec']}\u2193 {r['ctrl']}c\n{r['r1']:.0f}->{r['r4']:.0f} Hz", fontsize=9, pad=2, gid='float')


def render_int_singles(fig_id: str, spec: dict) -> pathlib.Path:
    """Every interneuron with its own inputs, one grid per session, saved as {fig_id}_{session}."""
    for net, inp in spec['sources']:
        nets = json.loads((HERE / net).read_text())
        rows = json.loads((HERE / inp).read_text())
        marks = {(r['session'], r['id']): r['rate'] for r in rows}
        for s in dict.fromkeys(r['session'] for r in rows):
            g = sorted((r for r in rows if r['session'] == s), key=lambda r: r['inc'] + r['dec'] + r['ctrl'], reverse=True)
            if spec.get('apart'):   # one image per interneuron, its one-line title part of it
                for r in g:
                    fig, ax = plt.subplots(figsize=spec['panel'], dpi=DPI)
                    draw_single(ax, r, nets, marks, spec['arrow'])
                    ax.set_title(f"INT #{r['id']} in {'NSD' if s in NSD else 'SD'}-{SHORT[s]}: {r['inc']}\u2191 {r['dec']}\u2193 {r['ctrl']}c, {r['r1']:.0f}->{r['r4']:.0f} Hz",
                                 fontsize=CCG_PT, pad=2, gid='ccg')
                    floor_fonts(fig)
                    fill_figure(fig, ax)
                    out = save(fig, f'{fig_id}_{s}_{r["id"]}')
                continue
            cols = min(len(g), spec['cols'])
            fig, axes = plt.subplots(-(-len(g) // cols), cols, figsize=(spec['panel'][0] * cols, spec['panel'][1] * -(-len(g) // cols)), dpi=DPI, squeeze=False)
            for ax, r in zip(axes.flat, g):
                draw_single(ax, r, nets, marks, spec['arrow'])
            for ax in axes.flat[len(g):]:
                ax.axis('off')
            floor_fonts(fig)
            fig.tight_layout(pad=0.3, w_pad=1.0)
            out = save(fig, f'{fig_id}_{s}')
    return out


def render_int_examples(fig_id: str, spec: dict) -> pathlib.Path:
    """The chosen interneurons, each drawn with its own inputs."""
    nets = json.loads((HERE / spec['int_network']).read_text())
    rows = [r for r in json.loads((HERE / spec['int_inputs']).read_text()) if r['session'] in spec['sessions']]   # spots the network shows
    picks = [next(r for r in rows if [r['session'], r['id']] == k) for k in spec['picks']]
    marks = {(r['session'], r['id']): r['rate'] for r in rows}
    fig, axes = plt.subplots(1, len(picks), figsize=spec['size'], dpi=DPI)
    for ax, r in zip(axes, picks):
        draw_single(ax, r, nets, marks, spec['arrow'])
    floor_fonts(fig)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.canvas.draw()
    fig.anchors = {f"{r['session']}#{r['id']}": inches_at(fig, ax.get_window_extent().get_points()[[0, 1], [0, 1]]) for ax, r in zip(axes, picks)}   # each panel's top left
    return save(fig, fig_id, {r['session']: ax for ax, r in zip(axes, picks)})


COUNTED = {'monosynaptic', 'sub-millisecond', 'rhythm'}   # wedges that also show their pair count


def render_pie_row(fig_id: str, spec: dict) -> pathlib.Path:
    """Pies side by side, each significant share with its breakdown right beside it."""
    specs = json.loads((HERE / 'figures.json').read_text())
    pies = [specs[i]['pie'] for i in spec['pies']]
    W, H = spec['size']
    fig = plt.figure(figsize=spec['size'], dpi=DPI)
    top = 0.45   # the significant line
    D = H - top - 0.1
    d = 0.68 * D
    cw = W / len(pies)
    for k, pie in enumerate(pies):
        sig = pie['significant']
        x0 = k * cw + (cw - (D + 0.75 + d)) / 2
        y0 = 0.05
        big = fig.add_axes([x0 / W, y0 / H, D / W, D / H])
        big.pie([sig, pie['n'] - sig], colors=['#4E9A4E', '#d0d0d0'], startangle=-180 * sig / pie['n'], wedgeprops=dict(linewidth=0))
        fig.text((x0 + D / 2) / W, (H - 0.05) / H, f"significant {sig:,} ({100 * sig / pie['n']:.0f}%)", ha='center', va='top', fontsize=MIN_PT, gid='float')
        small = fig.add_axes([(x0 + D + 0.75) / W, (y0 + (D - d) / 2) / H, d / W, d / H])
        parts = pie['parts']
        small.pie([c for _, c, _ in parts], colors=[col for *_, col in parts], startangle=90, wedgeprops=dict(linewidth=0),
                  autopct=lambda v, it=iter(parts): (lambda n: f'{v:.0f}%' + (f' ({n[1]:,})' if n[0] in COUNTED else '') if v >= 4 else '')(next(it)),
                  pctdistance=1.3, textprops=dict(fontsize=MIN_PT, gid='float'))
        for y in (1, -1):
            fig.add_artist(ConnectionPatch(xyA=(0, y), coordsA=small.transData, xyB=(0.6, 0.8 * y), coordsB=big.transData, color='#999999', lw=1))
    return save(fig, fig_id)


def render_timeline(fig_id: str, spec: dict) -> pathlib.Path:
    """Coloured chunk bars naming each condition's sleep segments, one bar per plot below."""
    fig = plt.figure(figsize=spec['size'], dpi=DPI)
    cw = 1 / len(spec['timeline'])
    for k, (text, chunks) in enumerate(spec['timeline']):
        ax = fig.add_axes([k * cw + 0.06 * cw, 0.04, 0.92 * cw, 0.5])
        total, x = sum(d for _, d in chunks), 0
        for (name, d), col in zip(chunks, CHUNKS):
            ax.add_patch(plt.Rectangle((x / total, 0), d / total, 1, color=col, alpha=0.18, lw=0))
            ax.text((x + d / 2) / total, 0.5, name, ha='center', va='center', fontsize=11, weight='bold', color=col)
            x += d
        ax.text(0.5, 1.12, text, ha='center', va='bottom', fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    return save(fig, fig_id)


BAPUN = pathlib.Path('~/Documents/ms_synchrony/bapun').expanduser()
SUBDIR = {'RatJ_Day1': 'RatJ/Day1', 'RatK_Day1': 'RatK/Day1', 'RatN_Day1': 'RatN/Day1', 'RatR_Day2SD': 'RatR/Day2SD', 'RatS_Day3SD': 'RatS/Day3SD',
          'RatU_Day1SD': 'RatU/RatUDay1SD', 'RatU_Day4SD': 'RatU/RatUDay4SD', 'RatV_Day2SD': 'RatV/RatVDay2SD', 'RatK_Day2': 'RatK/Day2',
          'RatN_Day2': 'RatN/Day2', 'RatR_Day1NSD': 'RatR/Day1NSD', 'RatS_Day2NSD': 'RatS/Day2NSD', 'RatU_Day2NSD': 'RatU/RatUDay2NSD',
          'RatV_Day1NSD': 'RatV/RatVDay1NSD', 'RatV_Day3NSD': 'RatV/RatVDay3NSD', 'RatJ_Day2': 'RatJ/Day2'}


def spike_train(session: str, nid: int) -> np.ndarray:
    nf = np.load(next((BAPUN / SUBDIR[session]).glob('*.neurons.npy')), allow_pickle=True).item()
    return nf['spiketrains'][nf['neuron_ids'].tolist().index(nid)]


def api(u: str, raw: bool = False):
    r = urllib.request.urlopen('http://127.0.0.1:8765/api' + u, timeout=900)
    return r.read() if raw else json.load(r)


def test_values(test: str, res: str = 'highres') -> dict:
    """{(session, ref, tgt): [value per group]} from a saved stats test."""
    d = json.loads((STATS / test).read_text())
    out = {}
    for g in [r for r in d['results'] if r['resolution'] == res][-1]['groups']:
        for k, v in zip(g['pairs'], g['vals']):
            sess, ref, tgt = re.match(r'sess_(.+)\.ref_(\d+)\.tgt_(\d+)', k['__keystr__']).groups()
            out.setdefault((sess, int(ref), int(tgt)), []).append(v)
    return out


def pair_ccg(s: str, r: dict, t: dict, seg: str = None, method: str = 'inference', res: str = 'highres') -> tuple:
    """Lags, CCG and *method*'s baseline of one pair, whole session or one segment."""
    q = f'?segment={seg}' if seg else ''
    meta = api(f'/traces/{s}{q}')
    n = len(meta[f'{res}_lags'])
    i = meta['pairs'].index([r['idx'], t['idx']])
    ccg = np.frombuffer(api(f'/traces/{s}/{res}.bin{q}', raw=True), np.float32).reshape(-1, 2 * n)[i, :n]
    base = np.frombuffer(api(f'/baselines/{s}/{method}/{res}.bin{q}', raw=True), np.float32).reshape(-1, n)[i]
    return np.array(meta[f'{res}_lags']), ccg, base


CCG_TICKS = [-10, -5, -3, -1, 0, 1, 3, 5, 10]
CURVES = {'fit': dict(color='#9B59B6', ls='-', label='fit'), 'base': dict(color='#e8401c', ls='--', label='background')}   # a '_fit' method is background + kernel


def ccg_axes(ax, pt: float, ylabel: str = 'Counts', ticks: list = CCG_TICKS) -> None:
    ax.set_xlim(-10, 10)
    ax.set_xticks(ticks)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=pt, length=2, pad=1)
    ax.spines[['top', 'right']].set_visible(False)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_gid('ccg')
    ax.set_xlabel('Time (ms)', fontsize=pt, gid='ccg', labelpad=1)
    ax.set_ylabel(ylabel, fontsize=pt, gid='ccg', labelpad=1)


def fill_figure(fig, ax) -> None:
    """Grows *ax* until its tight box, ticks and labels included, is exactly the figure: no margin."""
    for _ in range(5):
        fig.canvas.draw()
        bb = ax.get_tightbbox().transformed(fig.transFigure.inverted())
        p = ax.get_position()
        ax.set_position([p.x0 - bb.x0, p.y0 - bb.y0, p.width + 1 - bb.width, p.height + 1 - bb.height])


def split_inset(fig, ax, iax, name: str) -> list:
    """{name}.png: *iax* alone, cropped to its ticks and labels; returns its top-left in figure inches and hides it so the main image goes without."""
    fig.canvas.draw()
    W, H = fig.get_size_inches()
    bb = iax.get_tightbbox().transformed(fig.dpi_scale_trans.inverted())
    hidden = [a for a in ax.get_children() if a is not iax and a.get_visible()] + [x for x in fig.axes if x not in (ax, iax) and x.get_visible() and x not in ax.child_axes]
    for a in hidden:
        a.set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, facecolor=BG)
    for a in hidden:
        a.set_visible(True)
    iax.set_visible(False)
    Image.open(buf).crop([round(v * DPI) for v in (bb.x0, H - bb.y1, bb.x1, H - bb.y0)]).save(FIGDIR / f'{name}.png', dpi=(DPI, DPI))
    return [bb.x0, H - bb.y1]


def draw_bases(ax, s, r, t, methods, res, step=False) -> None:
    for m in methods:
        lags, _ccg, base = pair_ccg(s, r, t, method=m, res=res)
        st = CURVES['fit' if m.endswith('_fit') else 'base']
        (ax.step if step else ax.plot)(lags, base, **({'where': 'mid'} if step else {}), color=st['color'], ls=st['ls'], lw=1.2 if step else 1.5, label=st['label'])


CS_STYLE = dict(bar='#81a7d8', window='#eeece4', excess='#688865', base='#843223')   # the CS-definition plot's colours


def ccg_from_trains(ref: np.ndarray, tgt: np.ndarray, half_ms: float, bin_ms: float) -> tuple:
    edges = np.arange(-half_ms, half_ms + bin_ms / 2, bin_ms) / 1000
    counts = sum(np.diff(np.searchsorted(tgt, c[:, None] + edges), axis=1).sum(0) for c in np.array_split(ref, len(ref) // 20000 + 1))
    return (edges[:-1] + edges[1:]) / 2 * 1000, counts


def render_timescale(fig_id: str, spec: dict) -> pathlib.Path:
    """The CS-definition plot of one pair: 20 ms hi-res bars, inference baseline, 1–3 ms window and its excess; 600 ms shows the slow co-firing it sits on."""
    s, ref_id, tgt_id = spec['timescale']
    by = {u['id']: u for u in api(f'/session/{s}')['neurons']}
    r, t = by[ref_id], by[tgt_id]
    fig = plt.figure(figsize=spec.get('size', (3.8, 3)), dpi=DPI)
    ax = fig.add_axes([0.15, 0.15, 0.8, 0.8])
    if spec['window'] == 600:
        lags, ccg = ccg_from_trains(spike_train(s, ref_id), spike_train(s, tgt_id), 300, 1)
        ax.bar(lags, ccg, width=1, color=CS_STYLE['bar'])
        ax.axvspan(-10, 10, color=CS_STYLE['window'], alpha=0.5, lw=0, zorder=0)
        k = np.exp(-0.5 * (np.arange(-60, 61) / 20) ** 2)
        ax.plot(lags[60:-60], np.convolve(ccg, k / k.sum(), 'valid'), '--', color=CS_STYLE['base'], lw=1.5, zorder=3)
        ax.set_xlim(-300, 300)
        ax.set_xticks([-300, -150, 0, 150, 300])
    else:
        lags, ccg, base = pair_ccg(s, r, t)
        ax.bar(lags, ccg, width=0.1, color=CS_STYLE['bar'])
        ax.axvspan(1, 3, color=CS_STYLE['window'], alpha=0.75, lw=0, zorder=2)
        win = (lags >= 1) & (lags <= 3)
        ax.bar(lags[win], np.clip(ccg - base, 0, None)[win], bottom=base[win], width=0.1, color=CS_STYLE['excess'], zorder=3)
        ax.plot(lags, base, '--', color=CS_STYLE['base'], lw=1.5, zorder=4)
        ax.set_xlim(-10.5, 10.5)
        ax.set_xticks([-10, -5, -3, 0, 3, 5, 10])
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=CCG_PT, length=2, pad=1)
    ax.spines[['top', 'right']].set_visible(False)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_gid('ccg')
    ax.set_xlabel('Time (ms)', fontsize=CCG_PT, gid='ccg', labelpad=1)
    ax.set_ylabel('Count', fontsize=CCG_PT, gid='ccg', labelpad=1)
    fill_figure(fig, ax)
    return save(fig, fig_id)


def pair_title(ax, s: str, ref_id: int, tgt_id: int, r: dict, t: dict) -> None:
    """The one example title: one small line above the axes, part of the image."""
    kind = {'pyr': 'PYR', 'inter': 'INT'}
    ax.set_title(f"{kind[r['type']]}->{kind[t['type']]} #{ref_id}->#{tgt_id}, shank = ({r['shank'] + 1},{t['shank'] + 1}) in {'NSD' if s in NSD else 'SD'}-{SHORT[s]}",
                 fontsize=CCG_PT, pad=2, gid='ccg')


FIT_ALPHA = 0.4   # the 3D GUI's inference-fit area


def render_single(fig_id: str, spec: dict) -> pathlib.Path:
    """One pair, one plot: per-segment CCG over ref rate × hours ('ccg'), or each segment's inference baseline dashed under its fit with the area between shaded ('fit'); CS inset split out."""
    s, ref_id, tgt_id, segs = spec['single']
    by = {u['id']: u for u in api(f'/session/{s}')['neurons']}
    r, t = by[ref_id], by[tgt_id]
    seg_at = {x['name']: x for x in api(f'/segments/{s}')['segments']}
    fig = plt.figure(figsize=spec.get('size', (3.8, 3)), dpi=DPI)
    ax = fig.add_axes([0.15, 0.15, 0.8, 0.8])
    for seg, col in zip(segs, CHUNK_LINES):
        k = r['rate'] * seg_at[seg]['duration'] / 3600
        if spec['mode'] == 'both':   # as the progression panels: CCG steps, the inference fit dashed over them
            lags, ccg, fit = pair_ccg(s, r, t, seg, method='inference_fit')
            ax.step(lags, ccg / k, where='mid', color=col, lw=1.5, alpha=0.75)
            ax.plot(lags, fit / k, '--', color=col, lw=2.2)
        elif spec['mode'] == 'ccg':
            lags, ccg, _ = pair_ccg(s, r, t, seg)
            ax.step(lags, ccg / k, where='mid', color=col, lw=1.1, alpha=0.8)
        else:
            lags, _, base = pair_ccg(s, r, t, seg)
            _, _, fit = pair_ccg(s, r, t, seg, method='inference_fit')
            lift = fit - base
            ax.step(lags, base / k, where='mid', color=col, lw=1.2, ls=(0, (5, 3)))
            ax.step(lags, np.where(lift > np.nanmax(lift) * 1e-3, fit, np.nan) / k, where='mid', color=col, lw=1.8)   # the fit where it lifts off its baseline
            ax.fill_between(lags, base / k, fit / k, where=fit > base, step='mid', color=col, alpha=FIT_ALPHA, lw=0)
    ax.set_ylim(0, max(np.nanmax(l.get_ydata()) for l in ax.lines) * 1.05)
    ccg_axes(ax, CCG_PT, 'CCG / (ref rate × h)', [-10, -5, 0, 5, 10])
    ax.axvline(0, color='#888888', lw=1, ls='--', zorder=0)
    pair_title(ax, s, ref_id, tgt_id, r, t)
    ax.title.set_fontsize(CCG_PT * 0.8)   # one line across a 2.4 in plot
    iax = strength_inset(ax, s, r, t, segs, lags)
    fill_figure(fig, ax)
    at = split_inset(fig, ax, iax, f'{fig_id}_inset')
    (FIGDIR / f'{fig_id}_inset.json').write_text(json.dumps(dict(at_whole=at)))
    return save(fig, fig_id)


def render_ccg_example(fig_id: str, spec: dict) -> pathlib.Path:
    """One pair's hi-res CCG and its fit curves, tight to spec size; inset 'in' adds the lo-res CCG inside, 'apart' saves it as {fig_id}_inset."""
    s, ref_id, tgt_id = spec['ccg_example']
    methods = spec.get('curves', ['inference'])
    by = {u['id']: u for u in api(f'/session/{s}')['neurons']}
    r, t = by[ref_id], by[tgt_id]
    lags, ccg, _ = pair_ccg(s, r, t)
    fig = plt.figure(figsize=spec.get('size', (3.8, 3)), dpi=DPI)
    ax = fig.add_axes([0.15, 0.15, 0.8, 0.8])
    ax.bar(lags, ccg, width=0.1, color=INK)
    draw_bases(ax, s, r, t, methods, 'highres')
    ccg_axes(ax, CCG_PT)
    pair_title(ax, s, ref_id, tgt_id, r, t)
    if len(methods) > 1:
        for lab in ax.legend(fontsize=CCG_PT * 0.8, frameon=False, loc='upper right', handlelength=1.6, borderaxespad=0.1).get_texts():
            lab.set_gid('ccg')
    top = max([ccg.max(), *(np.nanmax(l.get_ydata()) for l in ax.lines)]) * (1.2 if len(methods) > 1 else 1.05)
    if spec.get('inset') == 'in':   # lo-res view on the side whose bars are lower; a separate image, placed where it is drawn here
        side = min(((0.11, lags < 0.2), (0.6, lags > 0)), key=lambda c: ccg[c[1]].max())
        iax = ax.inset_axes([side[0], 0.56, 0.37, 0.4])
        llags, lccg, _ = pair_ccg(s, r, t, res='lowres')
        iax.bar(llags, lccg, width=1.0, color=INK)
        draw_bases(iax, s, r, t, methods, 'lowres', step=True)
        ccg_axes(iax, CCG_PT * 0.7, '', [-10, -5, 0, 1, 3, 5, 10])
        iax.set_xlabel('')
        iax.set_ylim(0, lccg.max() * 1.3)
        iax.text(0.03, 0.97, 'Lo-res', transform=iax.transAxes, ha='left', va='top', fontsize=CCG_PT * 0.8, gid='ccg')
        hx = 0.82 if side[0] < 0.5 else 0.22
        hi = ax.text(hx, 0.62, 'Hi-res', transform=ax.transAxes, ha='center', va='center', fontsize=CCG_PT, gid='float')
        hi.set_in_layout(False)
    ax.set_ylim(ccg.min() * 0.9 if spec.get('ybottom') == 'data' else 0, top)   # 'data': an inhibitory trough shown at its own scale
    fill_figure(fig, ax)
    if spec.get('inset') == 'in':
        at = split_inset(fig, ax, iax, f'{fig_id}_inset')
        (FIGDIR / f'{fig_id}_inset.json').write_text(json.dumps(dict(at_whole=at)))
    out = save(fig, fig_id)
    if spec.get('inset') == 'apart':
        llags, lccg, _ = pair_ccg(s, r, t, res='lowres')
        fig = plt.figure(figsize=(1.36, 1.0), dpi=DPI)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.bar(llags, lccg, width=1.0, color=INK)
        draw_bases(ax, s, r, t, methods, 'lowres', step=True)
        ax.set_xlim(llags[0] - 0.5, llags[-1] + 0.5)
        ax.set_ylim(lccg.min() * 0.8, None)
        ax.axis('off')
        save(fig, f'{fig_id}_inset')
    return out


def ccg_frame(ax, s: str, ref_id: int, tgt_id: int, r: dict, t: dict, ylabel: str) -> None:
    """The one CCG axes style on the poster: ±10 ms, 1.2:1, title naming the pair and its shanks."""
    ax.set_title(f"{NAME[s]} {ref_id}->{tgt_id}\nshank = ({r['shank'] + 1},{t['shank'] + 1})", fontsize=MIN_PT, loc='left', gid='float')
    ax.axvline(0, color='#888888', lw=1, ls='--', zorder=0)
    ax.set_xlim(-10, 10)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=CCG_PT, length=3)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_box_aspect(1 / 1.2)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_gid('ccg')
    ax.set_xlabel('Time (ms)', fontsize=CCG_PT, gid='ccg')
    ax.set_ylabel(ylabel, fontsize=CCG_PT, gid='ccg')


def strength_inset(ax, s: str, r: dict, t: dict, segs: list, lags: np.ndarray) -> None:
    """Each segment's CS estimate and CI top left, in the chunk colours; a step is bold where the two CIs don't overlap."""
    fits = np.load(FITS / 'inference' / f'{s}.npy', allow_pickle=True).item()['fits']
    f = [fits.get((r['idx'], t['idx'], 'lo', seg), {}) for seg in segs]   # a segment never fitted shows as a gap
    e = np.array([v.get('estimate', np.nan) for v in f], float) / 1000
    lo, hi = np.array([tuple(v['interval']) if np.size(v.get('interval')) == 2 else (np.nan, np.nan) for v in f], float).T / 1000   # a fit without a CI draws no bar
    x = np.arange(len(segs))
    iax = ax.inset_axes([0.13, 0.62, 0.36, 0.34])
    for k in range(len(segs) - 1):
        iax.plot(x[k:k + 2], e[k:k + 2], color=INK, lw=2.6 if hi[k] < lo[k + 1] or hi[k + 1] < lo[k] else 0.7, zorder=1)
    iax.vlines(x, lo, hi, colors=CHUNK_LINES[:len(segs)], lw=1.2, zorder=2)
    iax.scatter(x, e, c=CHUNK_LINES[:len(segs)], s=9, zorder=3)
    iax.set_xlim(-0.4, len(segs) - 0.6)
    iax.set_xticks([])
    iax.yaxis.set_major_locator(MaxNLocator(2))
    iax.tick_params(labelsize=CCG_PT * 0.7, length=2, pad=1)
    for lab in iax.get_yticklabels():
        lab.set_gid('ccg')
    iax.text(1, 1, 'CS (×1000)', transform=iax.transAxes, ha='right', va='bottom', fontsize=CCG_PT * 0.7, gid='ccg')
    iax.spines[['top', 'right']].set_visible(False)
    return iax


def render_progression(fig_id: str, spec: dict) -> pathlib.Path:
    """Each pair's hi-res CCG per segment over ref rate × segment hours (the GUI's REF_FRATE + TIME_SPAN norms), its inference fit dashed, in the chunk colours."""
    rows = spec['progression']
    fig, axes = plt.subplots(*spec.get('grid', (1, len(rows))), figsize=spec['size'], dpi=DPI, layout='constrained', squeeze=False)
    axes = list(axes.ravel())
    insets = []
    for ax, (s, ref_id, tgt_id, segs, names, label, test) in zip(axes, rows):
        by = {u['id']: u for u in api(f'/session/{s}')['neurons']}
        r, t = by[ref_id], by[tgt_id]
        seg_at = {x['name']: x for x in api(f'/segments/{s}')['segments']}
        for seg, name, col in zip(segs, names, CHUNK_LINES):
            lags, ccg, fit = pair_ccg(s, r, t, seg, method='inference_fit')
            k = r['rate'] * seg_at[seg]['duration'] / 3600
            if not spec.get('fits_only'):   # fits_only: the fit curves alone
                ax.step(lags, ccg / k, where='mid', color=col, lw=1.2, alpha=0.7, label=name)
            ax.plot(lags, fit / k, '--' if not spec.get('fits_only') else '-', color=col, lw=1.6)
        ax.set_ylim(bottom=0)
        ccg_frame(ax, s, ref_id, tgt_id, r, t, 'CCG / (ref rate × h)' if ax is axes[0] else '')
        ax.title.set_in_layout(False)
        insets.append(strength_inset(ax, s, r, t, segs, lags))
        if spec.get('grid') and ax is not axes[-1]:
            ax.set_xlabel('')
    W, H = fig.get_size_inches()
    fig.canvas.draw()
    fig.set_layout_engine('none')   # hiding artists must not re-run the layout
    for n, (ax, iax) in enumerate(zip(axes, insets), 1):   # each inset its own image, placed where it is drawn here
        at = split_inset(fig, ax, iax, f'{fig_id}_{n}_inset')
        (FIGDIR / f'{fig_id}_{n}_inset.json').write_text(json.dumps(dict(at_whole=at, part=True)))   # a panel's offset: at_whole − its {fig_id}_{n}.json 'at'
    return save(fig, fig_id, {str(i + 1): ax for i, ax in enumerate(axes[:len(rows)])})


def render_mono_examples(fig_id: str, spec: dict) -> pathlib.Path:
    """One image per monosynaptic tag: CCG bars, inference baseline dashed, peak fit inset top right."""
    for s, ref_id, tgt_id, tag in spec['mono_examples']:
        fig, ax = plt.subplots(figsize=spec['size'], dpi=DPI)
        by = {u['id']: u for u in api(f'/session/{s}')['neurons']}
        r, t = by[ref_id], by[tgt_id]
        lags, ccg, base = pair_ccg(s, r, t)
        ax.bar(lags, ccg, width=0.1, color=INK)
        ax.plot(lags, base, '--', color='#e8401c', lw=1.5)
        ax.set_ylim(0, max(ccg.max() * 1.03, ccg[lags >= 1.5].max() / 0.57))   # data stays under the top-right inset
        ccg_frame(ax, s, ref_id, tgt_id, r, t, 'Count')
        ax.text(0.02, 0.97, tag, transform=ax.transAxes, ha='left', va='top', fontsize=MIN_PT, weight='bold', gid='float')
        fit = api(f"/fit/{s}/{r['idx']}/{t['idx']}")
        flag = np.array(fit['lags'])
        win = (lags >= 0) & (lags <= 3)
        keep = (flag >= 0) & (flag <= 3)
        iax = ax.inset_axes([0.6, 0.6, 0.4, 0.4])
        iax.set_box_aspect(1 / 1.2)
        iax.set_anchor('NE')
        iax.bar(lags[win], ccg[win], width=0.1, color=INK)
        for pk in [p_ for p_ in fit['peaks'] if p_['mono']]:   # as the 3D GUI: the mono peak's FWHM shaded, its centre dashed (green sure, amber unsure)
            iax.axvspan(*pk['edges'], color='#2e9d57', alpha=0.3, lw=0)
            iax.axvline(pk['center'], color='#2e9d57' if pk['confident'] else '#d08a1e', lw=1, ls=(0, (2, 2)))
        curve = np.array(fit['curve'])
        iax.plot(flag[keep], curve[keep], '--', color='#e8401c', lw=1.5)
        iax.set_xlim(0, 3)
        iax.set_ylim(min(ccg[win].min(), curve[keep].min()) * 0.9, None)
        iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_color(INK); sp.set_linewidth(1)
        floor_fonts(fig)
        fig.tight_layout(pad=0.2)
        out = save(fig, f'{fig_id}_{tag}')
    return out


if __name__ == '__main__':
    specs = json.loads((HERE / 'figures.json').read_text())
    FIGDIR.mkdir(exist_ok=True)
    for fig_id in sys.argv[1:] or [k for k, v in specs.items() if 'pending' not in v or 'cats' in v]:
        spec = specs[fig_id]
        print((render_mono_examples if 'mono_examples' in spec else render_timeline if 'timeline' in spec else render_pie_row if 'pies' in spec else render_progression if 'progression' in spec else render_single if 'single' in spec else render_ccg_example if 'ccg_example' in spec else render_timescale if 'timescale' in spec else render_stats if 'test' in spec else render_pie if 'pie' in spec else render_int_singles if 'sources' in spec else render_int_examples if 'n' in spec else render_int_network if 'int_network' in spec else render_int_inputs if 'int_inputs' in spec else render_pending)(fig_id, spec))
