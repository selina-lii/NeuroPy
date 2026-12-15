"""Build the next Presentation_vN.pptx from Presentation.pptx plus figures/, and overwrite poster.pdf with it."""
import copy
import io
import json
import pathlib
import re
import subprocess
import tempfile
import sys

import fitz
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = pathlib.Path(__file__).parent
FIG = HERE / 'figures'
PALETTE = json.loads((HERE / 'palette.json').read_text())
SPECS = json.loads((HERE / 'figures.json').read_text())


BODY = 28   # every body paragraph on the poster
SUB = 36   # every sub-header bar
REF = 24   # the template's reference size
RED = RGBColor(0xd0, 0x10, 0x10)

def shape(slide, text=None, name=None):
    return next(s for s in slide.shapes if (name and s.name == name) or (text and s.has_text_frame and s.text_frame.text.startswith(text)))


def by_id(slide, sid):
    return next(s for s in slide.shapes if s.shape_id == sid)


def place(sh, x, y, w=None, h=None):
    sh.left, sh.top = Inches(x), Inches(y)
    if w is not None:
        sh.width = Inches(w)
    if h is not None:
        sh.height = Inches(h)


def move_group(shapes, x, y, width=None, k=1.0):
    """Move *shapes* as one block so its top-left lands at (x, y), scaled by *k*, or to *width* inches when given."""
    x0, y0 = min(s.left for s in shapes), min(s.top for s in shapes)
    k = Inches(width) / (max(s.left + s.width for s in shapes) - x0) if width else k
    for s in shapes:
        s.left, s.top = Inches(x) + int((s.left - x0) * k), Inches(y) + int((s.top - y0) * k)
        s.width, s.height = int(s.width * k), int(s.height * k)


def take(shapes):
    """Remove *shapes* from their slide, returning each picture's blob and box for the bank."""
    out = [(s.image.blob, s.left, s.top, s.width, s.height) for s in shapes if s.shape_type == 13]
    for s in shapes:
        s._element.getparent().remove(s._element)
    return out


def set_paras(sh, paras, size=None):
    """Rewrite *sh*'s text as *paras* (lists of (text, bold_underline) runs), styled like its first paragraph and run."""
    tf = sh.text_frame
    p0 = next(p._p for p in tf.paragraphs if p._p.r_lst)
    r0 = copy.deepcopy(p0.r_lst[0])
    for p in tf.paragraphs:
        if p._p is not p0:
            p._p.getparent().remove(p._p)
    for i, runs in enumerate(paras):
        p = p0 if i == 0 else copy.deepcopy(p0)
        for r in p.r_lst + p.findall(qn('a:br')):   # template line breaks would pad every paragraph
            p.remove(r)
        for text, strong in runs:
            r = copy.deepcopy(r0)
            r.t.text = text
            rpr = r.get_or_add_rPr()
            rpr.set('b', '1' if strong else '0')
            rpr.set('u', 'sng' if strong else 'none')
            if size:
                rpr.set('sz', str(size * 100))
            p.endParaRPr.addprevious(r) if p.endParaRPr is not None else p.append(r)
        if i:
            tf._txBody.append(p)


def label(slide, text, x, y, w, size=28, bold=False, center=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.45))
    tb.text_frame.margin_left = tb.text_frame.margin_right = 0
    tb.text_frame.word_wrap = True
    para = tb.text_frame.paragraphs[0]
    para.alignment = 2 if center else 1
    r = para.add_run()
    r.text, r.font.size, r.font.bold, r.font.name = text, Pt(size), bold, 'Arial'
    return tb


def p_key(slide, x, y, w):
    """post1–post4 in their chunk colours."""
    para = label(slide, '', x, y, w, size=BODY, bold=True).text_frame.paragraphs[0]
    for name, col in zip(('post1', 'post2', 'post3', 'post4'), ('d6321f', 'e2822e', '5ccf3a', '2050d8')):
        r = para.add_run()
        r.text, r.font.size, r.font.bold, r.font.name = f'{name}  ', Pt(BODY), True, 'Arial'
        r.font.color.rgb = RGBColor.from_string(col)


def pending_box(slide, fig_id, x, y, w, h):
    """A dashed slot naming the plot still to come."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.line.color.rgb, box.line.dash_style = RGBColor(0x99, 0x99, 0x99), 4
    box.text_frame.word_wrap = True
    box.text_frame.text = 'PENDING: ' + SPECS[fig_id]['pending']
    box.text_frame.paragraphs[0].runs[0].font.size = Pt(20)
    return box


def picture(slide, fig_id, x, y, w=None, h=None, ids=False):
    if isinstance(fig_id, tuple):   # a vertical stack, each at its rendered size
        for f in fig_id:
            picture(slide, f, x, y, w=fig_size(f)[0], ids=ids)
            y += fig_size(f)[1]
        return
    if 'pending' in SPECS[fig_id] and 'cats' not in SPECS[fig_id]:   # no stand-in plot rendered for it
        fw, fh = fig_size(fig_id)
        return pending_box(slide, fig_id, x, y, w or fw * h / fh, h or fh * w / fw)
    path = FIG / f'{fig_id}.png' if fig_id in SPECS and 'file' not in SPECS[fig_id] else HERE / SPECS[fig_id]['file']
    return png(slide, path, x, y, w, h, ids)


def drop_refs(p, tags) -> str:
    """Remove the lines of paragraph *p* (split at line breaks) that start with *tags*; returns their text."""
    lines, cur = [], []
    for el in list(p):
        if el.tag.endswith('}br'):
            lines.append((cur, el)); cur = []
        elif el.tag.endswith('}r'):
            cur.append(el)
    lines.append((cur, None))
    gone = []
    for k, (runs, br) in enumerate(lines):
        text = ''.join(r.text for r in (x.find(qn('a:t')) for x in runs) if r is not None and r.text)
        if text.startswith(tags):
            gone.append(text.strip())
            for el in runs + [br if br is not None else lines[k - 1][1]]:
                p.remove(el)
    return '\n'.join(gone)


def renumber(slide, mapping: dict) -> None:
    """Citation numbers swapped in every run at once, so [6]->[4] never meets [4]->[3]."""
    pat = re.compile('|'.join(map(re.escape, mapping)))
    for sh in slide.shapes:
        if sh.has_text_frame:
            for para in sh.text_frame.paragraphs:
                for r in para.runs:
                    r.text = pat.sub(lambda m: mapping[m.group(0)], r.text)


def white_box(slide, over) -> None:
    """An editable white box hiding *over*."""
    sh = slide.shapes.add_shape(1, over.left, over.top, over.width, over.height)
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF); sh.line.fill.background(); sh.shadow.inherit = False


PAIR_IDS = re.compile(r'(?<=\)) \d+->\d+')   # 'U2(NSD) 212->266' -> 'U2(NSD)'


def png(slide, path, x, y, w=None, h=None, ids=False):
    """A rendered figure with its floating texts and boxes laid over it as editable shapes."""
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if path.with_suffix('.json').exists():   # figures rendered before texts floated have none
        d = json.loads(path.with_suffix('.json').read_text())
        k = pic.width / Inches(d['size'][0])
        for it in d['items']:
            if not ids:   # the poster names a pair by session and shanks; the bank keeps its neuron ids
                it = {**it, 'text': PAIR_IDS.sub('', it['text'])} if 'text' in it else it
            float_item(slide, it, pic.left + Inches(it['x'] * k), pic.top + Inches(it['y'] * k), Inches(it['w'] * k), Inches(it['h'] * k), k)
    return pic


def float_item(slide, it: dict, x, y, w, h, k: float) -> None:
    if 'text' not in it:
        sh = slide.shapes.add_shape(1, x, y, w, h)
        sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor.from_string(it['fill'][1:]); sh.line.fill.background()
        sh.shadow.inherit = False
        return
    turned = round(it['rotation']) % 180 == 90
    if turned:   # a pptx box rotates about its centre, so it starts unrotated over the same centre
        x, y, w, h = x + (w - h) // 2, y + (h - w) // 2, h, w
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap, tf.auto_size, tf.vertical_anchor = False, MSO_AUTO_SIZE.NONE, MSO_ANCHOR.MIDDLE
    tf.text = it['text']
    for para in tf.paragraphs:
        para.alignment = {'left': 1, 'center': 2, 'right': 3}[it['ha']]
        for r in para.runs:
            r.font.size, r.font.bold, r.font.name = Pt(it['size'] * k), it['bold'], 'Arial'
            r.font.color.rgb = RGBColor.from_string(it['color'][1:])
    tb.rotation = (360 - it['rotation']) % 360


def anchors(fid: str) -> dict:
    return json.loads((FIG / f'{fid}.json').read_text())['anchors']


def spot(slide, net, net_id, ex, ex_id) -> None:
    """A dashed box on each example interneuron's spot in its session network, and a dashed line to its own plot: first red, second green."""
    kn, ke = net.width / Inches(fig_size(net_id)[0]), ex.width / Inches(fig_size(ex_id)[0])
    on_net = anchors(net_id)
    for (key, (ex_x, ex_y)), col in zip(anchors(ex_id).items(), (RED, RGBColor(0x39, 0xFF, 0x14))):
        cx, cy = net.left + Inches(on_net[key][0] * kn), net.top + Inches(on_net[key][1] * kn)
        r = Inches(0.17)
        box = slide.shapes.add_shape(1, cx - r, cy - r, 2 * r, 2 * r)
        box.fill.background()
        line = slide.shapes.add_connector(1, cx + r, cy, ex.left + Inches(ex_x * ke), ex.top + Inches(ex_y * ke))
        for sh in (box, line):
            sh.line.color.rgb, sh.line.width, sh.line.dash_style = col, Pt(2.5), 4
        box.shadow.inherit = False


_PARTS = {n: (n, c[1:], 'box') for f in ('pies_E', 'pies_I') for p in SPECS[f]['pies'] for n, _, c in SPECS[p]['pie']['parts']}
_TYPES = ('monosynaptic', 'rhythm', 'sub-millisecond')
PIE_KEY = [('significant', '4E9A4E', 'box'), ('not significant', 'd0d0d0', 'box'), None] + [_PARTS[n] for n in _TYPES] + [None] \
    + [v for n, v in _PARTS.items() if n not in _TYPES]   # None: a gap between groups
INT_KEY = [('increase', PALETTE['labels']['increase'][1:], 'line'), ('decrease', PALETTE['labels']['decrease'][1:], 'line'),
           ('control', PALETTE['labels']['control'][1:], 'line'), ('PYR', 'c0392b', 'tri'), ('INT', '2f5fd0', 'dot')]


def key_width(name: str, size: int = BODY) -> float:
    return 0.55 * size / 72 * len(name)


def legend(slide, items, x, y, vertical: bool, size: int = BODY) -> tuple:
    """A native legend, a swatch and an editable name per item, as one group; returns its (w, h) in inches."""
    grp = slide.shapes.add_group_shape()
    row, sw = 1.5 * size / 72, 0.8 * size / 72
    cx = cy = 0.0
    for item in items:
        if item is None:
            cy, cx = (cy + row * 0.4, cx) if vertical else (cy, cx + 0.4)
            continue
        name, col, kind = item
        sh_h = sw * 0.22 if kind == 'line' else sw
        sh = grp.shapes.add_shape({'box': 1, 'line': 1, 'tri': 7, 'dot': 9}[kind], Inches(x + cx), Inches(y + cy + (row - sh_h) / 2), Inches(sw), Inches(sh_h))
        sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor.from_string(col); sh.line.fill.background()
        sh.shadow.inherit = False
        tb = grp.shapes.add_textbox(Inches(x + cx + sw + 0.1), Inches(y + cy), Inches(key_width(name, size) + 0.2), Inches(row))
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap, tf.vertical_anchor = False, MSO_ANCHOR.MIDDLE
        r = tf.paragraphs[0].add_run()
        r.text, r.font.size, r.font.name = name, Pt(size), 'Arial'
        if vertical:
            cy += row
        else:
            cx += sw + 0.1 + key_width(name, size) + 0.4
    return (sw + 0.3 + max(key_width(it[0], size) for it in items if it), cy) if vertical else (cx - 0.4, row)


def clone(slide, like, text, x, y, w, h):
    """A copy of *like* (a section header or body box) at the given box, its text replaced."""
    el = copy.deepcopy(like._element)
    slide.shapes._spTree.append(el)
    sh = slide.shapes[-1]
    place(sh, x, y, w, h)
    if text is not None:
        runs = sh.text_frame.paragraphs[0].runs
        runs[0].text = text
        for r in runs[1:]:
            r.text = ''
    return sh


WITH_SD = 'nosd' not in sys.argv   # the working poster carries SD whole-recording plots; 'nosd' builds the NSD-only one
GAP = 0.15   # between plots in a panel; panels themselves have no inner margin


def one_font(shapes) -> None:
    for sh in shapes:
        if sh.shape_type == 6:
            one_font(sh.shapes)
        elif sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    r.font.name = 'Arial'


def text_height(paras, w: float, pt: int = BODY) -> float:
    """Inches a list of paragraphs needs at *pt* in a box *w* wide, bullets and insets included."""
    per_line = (w - 0.6) / (0.5 * pt / 72)
    lines = sum(-(-len(''.join(x for x, _ in runs)) // int(per_line)) for runs in paras)
    return lines * 1.2 * pt / 72 + 0.25


def fig_size(fid) -> tuple:
    if isinstance(fid, tuple):   # a vertical stack
        return max(fig_size(f)[0] for f in fid), sum(fig_size(f)[1] for f in fid)
    return tuple(SPECS[fid]['size'])


def plot_block(slide, block_title, items, x, y, sub_header, labels=True, lead=None):
    """A titled block of plots side by side at their rendered size, each (id, label); returns its bottom."""
    w = sum(fig_size(f)[0] for f, _ in items) + GAP * (len(items) - 1)
    set_size(clone(slide, sub_header, block_title, x, y, w, 0.75), SUB)
    top = y + (1.2 if labels else 0.75)
    if lead:   # a strip spanning the block, e.g. what the plots' groups are
        picture(slide, lead, x, top, w=w)
        top += fig_size(lead)[1]
    px = x
    for fid, lab in items:
        fw, fh = fig_size(fid)
        if labels:
            label(slide, lab, px, y + 0.75, fw, size=BODY, center=True)
        picture(slide, fid, px, top, w=fw)
        px += fw + GAP
    return top + max(fig_size(f)[1] for f, _ in items)


def set_size(sh, pt: int) -> None:
    for para in sh.text_frame.paragraphs:
        for r in para.runs:
            r.font.size = Pt(pt)


def paradigm(slide, x, y):
    """The paradigm picture, its POST length replaced by editable per-condition lengths."""
    place(by_id(slide, 5), x, y)
    pic = by_id(slide, 5)
    px, py = pic.width / 914400 / 1304, pic.height / 914400 / (317 * (1 - pic.crop_top - pic.crop_bottom))   # inches per source pixel
    at = lambda u, v: (x + u * px, y + (v - 317 * pic.crop_top) * py)
    cover = slide.shapes.add_shape(1, *(Inches(c) for c in at(765, 205)), Inches(110 * px), Inches(55 * py))
    cover.fill.solid(); cover.fill.fore_color.rgb = RGBColor(0xff, 0xff, 0xff); cover.line.fill.background()
    for text, u, v, align in (('5 h', 735, 183, 3), ('4 h', 875, 183, 1), ('9 h', 1030, 98, 3)):
        tb = label(slide, text, *at(u, v), 120 * px, size=26)
        tb.text_frame.paragraphs[0].alignment = align


PYR, INT = RGBColor(0xc0, 0x39, 0x2b), RGBColor(0x2f, 0x5f, 0xd0)


def cell(slide, kind: str, x: float, y: float, d: float = 0.42) -> None:
    """A PYR triangle or INT circle, *d* inches across, its top left at (x, y)."""
    sh = slide.shapes.add_shape(7 if kind == 'PYR' else 9, Inches(x), Inches(y), Inches(d), Inches(d))
    sh.fill.solid(); sh.fill.fore_color.rgb = PYR if kind == 'PYR' else INT
    sh.line.fill.background(); sh.shadow.inherit = False


def arrow(slide, x0: float, x1: float, y: float, rgb) -> None:
    line = slide.shapes.add_connector(1, Inches(x0), Inches(y), Inches(x1), Inches(y))
    line.line.color.rgb, line.line.width = rgb, Pt(4)
    line.line._get_or_add_ln().append(line.line._get_or_add_ln().makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'}))


def conn_types(slide, x: float, y: float) -> None:
    """The connection-type key drawn natively: PYR/INT symbols, then each ref->tgt type with its arrow."""
    label(slide, 'Reference-Target / Excitability', x, y, 11.4, size=BODY, bold=True)
    box = slide.shapes.add_shape(1, Inches(x), Inches(y + 0.52), Inches(11.4), Inches(0.52))
    box.fill.background(); box.line.color.rgb = RGBColor(0, 0, 0); box.shadow.inherit = False
    for k, (name, kind) in enumerate((('Pyramidal cells - PYR', 'PYR'), ('Interneurons - INT', 'INT'))):
        label(slide, name, x + 0.2 + k * 5.8, y + 0.54, 4.6, size=BODY)
        cell(slide, kind, x + 4.75 + k * 5.8, y + 0.57)
    for k, (title, rows, col) in enumerate((('Excitatory connections', (('PYR-PYR? / E', 'PYR', 'PYR'), ('PYR-INT / E', 'PYR', 'INT')), RGBColor(0xee, 0x40, 0x22)),
                                            ('Inhibitory connections', (('INT-PYR / I', 'INT', 'PYR'), ('INT-INT / I', 'INT', 'INT')), RGBColor(0x22, 0x22, 0x22)))):
        cx = x + k * 5.8
        label(slide, title, cx, y + 1.02, 5.6, size=BODY)
        for j, (name, ref, tgt) in enumerate(rows):
            ry = y + 1.48 + j * 0.5
            tb = label(slide, '\u2022  ' + name, cx + 0.1, ry, 2.9, size=BODY)
            if name == 'PYR-INT / E':   # the type this poster studies
                tb.text_frame.paragraphs[0].runs[0].font.bold = tb.text_frame.paragraphs[0].runs[0].font.underline = True
            cell(slide, ref, cx + 3.2, ry + 0.04)
            arrow(slide, cx + 3.65, cx + 4.75, ry + 0.25, col)
            cell(slide, tgt, cx + 4.8, ry + 0.04)


def build(prs):
    s = prs.slides[0]
    bank = {'old_violins': take([by_id(s, 56), by_id(s, 62)]),
            'fine_timescale_grid': (ccgs := take([by_id(s, i) for i in (37, 34, 40, 4288, 39, 41, 36, 4293, 60, 4304, 48, 46, 61, 4310, 33, 35, 30, 3083)])),
            'emerging_pair2': take([by_id(s, 38), by_id(s, 58)]),
            'conn_types_image': take([by_id(s, 4317)])}
    sub_header = by_id(s, 13)
    for i in (11, 17, 13):
        set_size(by_id(s, i), SUB)

    next(x for x in by_id(s, 8).shapes if x.shape_id == 3078).text_frame.paragraphs[0].runs[0].text = \
        'Sleep-Dependent Remodeling of Hippocampal CA1 Connectivity Inferred from Spike Train Statistics'
    set_size(next(x for x in by_id(s, 8).shapes if x.shape_id == 3078), 54)
    # left: blocks flow top-down; the slack is shared equally between them
    lx, lw = 0.88, 12.03
    intro = [[('Sleep consolidates memory and sleep deprivation (SD) impairs it, but the synaptic changes behind this remain unclear.', False)],
             [('In long recordings of hippocampal CA1 during sleep and sleep deprivation after novel maze exploration, '
               'we identified thousands of putative synapses between pyramidal cells (PYR) and interneurons (INT).', False)],
             [('Causal inference built on cross-correlograms (CCG) gives a robust connection strength (CS) [7], '
               'following each synapse through normal sleep and SD.', False)]]
    set_paras(by_id(s, 3076), intro, size=BODY)
    ih = text_height(intro, lw)
    place(by_id(s, 3081), lx, 5.2, lw, 0.93)
    place(by_id(s, 3082), lx, 6.13, lw, ih)
    place(by_id(s, 3076), lx, 6.13, lw, ih)
    set_paras(by_id(s, 6), [[('7 rats, 15 × 12-h sessions; 72 ± 42 PYRs, 8 ± 6 INTs per session [1]', False)]], size=BODY)
    sub_header.text_frame.paragraphs[0].runs[0].text = 'CCG & Connection Strength (CS)'
    take([by_id(s, 32), by_id(s, 24), by_id(s, 3089)])
    ccg_parts = [by_id(s, i) for i in (18, 23, 44, 16, 15, 26, 28, 29, 52)]
    move_group(ccg_parts, lx + 4.85, 0, k=7.1 / 11.34)   # k from the plots' span: the labels' boxes run far wider
    for i in (15, 26):
        set_size(by_id(s, i), 20)
        by_id(s, i).width = Inches(2.2)
    ccg_h = max(max(x.top + x.height for x in ccg_parts) / 914400, json.loads((FIG / 'raster_example.json').read_text())['size'][1])
    mw, mh = fig_size('mono_examples')
    fine = [[('Hi-res CCGs: diverse, consistent synchrony; mono peaks often with sub-ms peaks and troughs.', False)]]
    set_paras(by_id(s, 27), fine, size=BODY)
    ccg_paras = [[('Bin counts', True), (' = co-spikes per lag (0.1 ms hi-res, 1 ms lo-res).', False)],
                 [('Peaks', True), (' at +1–3 ms screened [4] and verified by eye.', False)],
                 [('Baseline', True), (' = non-synaptic coupling [2].', False)]]
    set_paras(by_id(s, 12), ccg_paras, size=BODY)
    cs_paras = [[('CS', True), (' = CCG − baseline summed over the significant peak, normalized by activity:', False)]]
    set_paras(by_id(s, 21), cs_paras, size=BODY)
    cs_pic = [by_id(s, i) for i in (20, 31, 25)]
    by_id(s, 25).part.related_part(by_id(s, 25)._element.blipFill.blip.rEmbed)._blob = (FIG / 'cs_legend.png').read_bytes()   # baseline swatch red, as drawn
    move_group(cs_pic, lx, 0, width=4.4)
    cs_h = max(x.top + x.height for x in cs_pic) / 914400
    # (height, place-at-y) per block, header bars included
    blocks = [(0.94, lambda y: place(by_id(s, 3090), lx, y, lw, 0.94)),
              (0.93, lambda y: place(by_id(s, 11), lx, y, lw, 0.93)),
              (2.43, lambda y: paradigm(s, lx + 0.2, y)),
              (0.5, lambda y: place(by_id(s, 6), lx, y, lw, 0.5)),
              (0.93, lambda y: place(by_id(s, 17), lx, y, lw, 0.93)),
              (2.65, lambda y: conn_types(s, lx + 0.2, y)),
              (0.93, lambda y: place(sub_header, lx, y, lw, 0.93)),
              (ccg_h, lambda y: [setattr(x, 'top', x.top + Inches(y)) for x in ccg_parts] + [png(s, FIG / 'raster_example.png', lx, y, w=4.7)]),
              (0.5, lambda y: label(s, 'PYR->INT', lx, y, lw, size=BODY, bold=True)),
              (mh, lambda y: [png(s, FIG / f'mono_examples_{tag}.png', lx + k * (mw + GAP), y, mw, mh) for k, tag in enumerate(('best', 'good', 'ok'))]
                              + [picture(s, f'ccg_pyr_pyr_{i + 1}', lx + 3 * (mw + GAP) + i * (fig_size('ccg_pyr_pyr_1')[0] + GAP), y, h=mh) for i in (0, 1)]),
              (text_height(fine, lw), lambda y: place(by_id(s, 27), lx, y, lw, text_height(fine, lw))),
              (text_height(ccg_paras, lw), lambda y: place(by_id(s, 12), lx, y, lw, text_height(ccg_paras, lw))),
              (1.0, lambda y: [x.line.__setattr__('dash_style', 4) for x in [s.shapes.add_shape(1, Inches(lx), Inches(y), Inches(lw), Inches(1.0))]]
                              + [label(s, 'TODO: definition of synaptic inference', lx + 0.2, y + 0.25, lw - 0.4, size=BODY, bold=True, center=True)]),
              (cs_h, lambda y: ([setattr(x, 'top', x.top + Inches(y)) for x in cs_pic], place(by_id(s, 21), lx + 4.6, y, lw - 4.6, 1.3),
                                label(s, 'STG [6]', lx + 4.7, y + 1.45, 1.5, size=BODY, bold=True), place(by_id(s, 55), lx + 6.3, y + 1.4, 5.5, 0.65),
                                white_box(s, by_id(s, 31))))]
    top = 6.13 + ih + GAP
    gap = (33.89 - top - sum(h for h, _ in blocks)) / (len(blocks) - 1)
    y = top
    for k, (h, put) in enumerate(blocks):
        put(y)
        y += h + (gap if k else 0)   # the Method bar sits on its first sub-header
    place(by_id(s, 3091), lx, top + 0.94, lw, 33.89 - top - 0.94)
    print(f'left gap {gap:.2f} in')

    # center: the CS story, top to bottom; NSD-increased pairs are the largest panel
    cx, cw = 13.53, 17.99
    take([by_id(s, 10), by_id(s, 42), by_id(s, 3088), by_id(s, 3087), by_id(s, 57), by_id(s, 47), by_id(s, 3085)])
    bank['emerging_pair1'] = take([by_id(s, 19), by_id(s, 53)])
    place(by_id(s, 3084), cx, 5.2, cw, 0.97)
    by_id(s, 3084).text_frame.paragraphs[0].runs[0].text = 'Synapses: Stable in Sleep, Up in SD, Down in Recovery'
    for r in by_id(s, 3084).text_frame.paragraphs[0].runs[1:]:
        r.text = ''
    set_size(by_id(s, 3084), 44)
    claim = by_id(s, 59)
    for p in claim.text_frame.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    claim_paras = [[('Synaptic connections are stable across normal sleep while subsets of pairs reliably increase or decrease; '
                     'under SD they strengthen, then weaken in recovery sleep. ~p<0.1, *p<0.05, **p<0.01, ***p<0.001', False)]]
    set_paras(claim, claim_paras, size=BODY)
    ch = text_height(claim_paras, cw)
    y = 5.2 + 0.97
    place(claim, cx + 0.05, y, cw - 0.1, ch)
    y += ch
    rows = [[('Across sleep', ['nsd_post_quarters', 'sd_rs']), ('By the hour', [('nsd_hourly', 'sd_hourly')])],
            [('Decreased within POST', ['nsd_post_quarters_dec', 'prog_dec', 'prog_dec_sd']), ('Increased within POST', ['nsd_post_quarters_inc', 'prog_inc']), ('Control', ['prog_ctrl'])],
            [('Changed pairs, whole recording', ['nsd_overview_dec_n', 'nsd_overview_inc_n', 'sd_overview_dec']),
             ('Remaze', ['remaze_persist'])] if WITH_SD else
            [('Changed pairs, whole recording (NSD)', ['nsd_overview_dec', 'nsd_overview_inc']), ('Remaze', ['remaze_persist'])],
            [('Across brain states', ['states_nsd', 'states_sd']), ('Ripple vs non-ripple', ['ripple_nsd', 'ripple_sd'])]]
    row_h = [0.75 + max(fig_size(f)[1] for _, fs in row for f in fs) for row in rows]
    gap = (33.89 - y - sum(row_h)) / len(rows)
    for row, h in zip(rows, row_h):
        y += gap
        x = cx
        for k, (title, fs) in enumerate(row):
            if k:
                bar = s.shapes.add_connector(1, Inches(x - GAP / 2), Inches(y + 0.8), Inches(x - GAP / 2), Inches(y + h - 0.1))
                bar.line.color.rgb, bar.line.width = RGBColor(0x88, 0x88, 0x88), Pt(2)
            plot_block(s, title, [(f, '') for f in fs], x, y, sub_header, labels=False)
            x += sum(fig_size(f)[0] for f in fs) + GAP * len(fs)
        y += h
    place(by_id(s, 51), cx, 6.17, cw, 33.89 - 6.17)
    print(f'center ends at {y:.2f} in')

    # right: connection probability, interneurons, emerging examples, then future directions, conclusion and references
    rx, rw = 32.07, 15.0
    clone(s, by_id(s, 3093), 'Neural Circuit Overview', rx, 5.2, rw, 0.93)
    y = 6.13
    set_size(clone(s, sub_header, 'Connection probability (pairs ≥ 50 µm apart)', rx, y, rw, 0.75), SUB)
    y += 0.75
    legend(s, PIE_KEY, rx + fig_size('pies_E')[0] + 0.1, y + 0.6, vertical=True)
    for fid in ('pies_E', 'pies_I'):
        q = fig_size(fid)[0] / len(SPECS[fid]['pies'])
        for k, pid in enumerate(SPECS[fid]['pies']):
            pie = SPECS[pid]['pie']
            label(s, f"{pie['title'].split(',')[0]}  n = {pie['n']:,}", rx + k * q, y, q, size=BODY, center=True)
        y += 0.45
        picture(s, fid, rx, y, w=fig_size(fid)[0])
        y += fig_size(fid)[1]
    y = plot_block(s, 'Interneurons: labelled inputs, links and examples', [('int_inputs', 'NSD'), ('int_inputs_sd', 'SD')], rx, y, sub_header)
    y += legend(s, INT_KEY, rx + 0.3, y + 0.05, vertical=False)[1] + 0.1
    for net_id, ex_id in (('int_network', 'int_examples'), ('int_network_sd', 'int_examples_sd')):
        net = picture(s, net_id, rx, y, w=fig_size(net_id)[0])
        ex = picture(s, ex_id, rx + fig_size(net_id)[0] + GAP, y, w=fig_size(ex_id)[0])
        spot(s, net, net_id, ex, ex_id)
        y += fig_size(net_id)[1]
    clone(s, by_id(s, 3094), None, rx, 6.13, rw, y - 6.13)
    future = [[('Which connections explain ultrafast patterns beside mono peaks?', False)],
              [('Does CS track physiological synaptic efficacy?', False)],
              [('Does a pair\'s maze role predict its CS change?', False)],
              [('Which sleep events (ripples, spindles) drive the hourly CS changes?', False)]]
    conclusion = [[('CS is trackable for hours in active PYR->INT pairs.', False)],
                  [('Normal sleep: ', True), ('pairs rise or fall; overall CS stable.', False)],
                  [('SD: ', True), ('CS rises, then falls in recovery sleep.', False)],
                  [('Fits synaptic homeostasis; recovery sleep ≠ normal sleep.', False)],
                  [('CS is higher during ripples than outside them.', False)]]
    refs = None   # the template's own references
    blank = by_id(s, 43).text_frame.paragraphs[0]._p   # an empty lead line without a bullet would style every bullet
    blank.getparent().remove(blank)
    group = by_id(s, 14)
    ref_head, ref_box, ref_text = (next(x for x in group.shapes if x.shape_id == i) for i in (3098, 3099, 9))
    for x in (ref_head, ref_box, ref_text):   # out of the group: a group rescales children past its extent
        s.shapes._spTree.append(x._element)
    group._element.getparent().remove(group._element)
    y += 0.1
    for head, box, text, paras in ((by_id(s, 3093), by_id(s, 3094), by_id(s, 4314), future), (by_id(s, 3096), by_id(s, 3097), by_id(s, 43), conclusion),
                                   (ref_head, ref_box, ref_text, refs)):
        if paras is None:
            last = text.text_frame.paragraphs[-2]._p
            extra = copy.deepcopy(last)
            for r in extra.r_lst[1:]:
                extra.remove(r)
            extra.r_lst[0].t.text = '[7] arXiv:2405.02786 [q-bio.NC] (2024). Connection strength by causal inference.'
            last.addnext(extra)
            bank['refs_removed'] = drop_refs(text.text_frame.paragraphs[0]._p, ('[3]', '[5]'))
            renumber(s, {'[4]': '[3]', '[6]': '[4]', '[7]': '[5]'})
            paras = [[(line, False)] for p in text.text_frame.paragraphs for line in p.text.split('\x0b')]
            set_size(text, REF)
        else:
            set_paras(text, paras, size=BODY)
        h = text_height(paras, rw, REF if text is ref_text else BODY)
        place(head, rx, y, rw, 0.93)
        place(box, rx, y + 0.93, rw, h)
        place(text, rx + 0.05, y + 0.95, rw - 0.1, h - 0.04)
        text.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        for para in text.text_frame.paragraphs:
            para.space_before = para.space_after = Pt(0)
            para.line_spacing = 1.0
        y += 0.93 + h + 0.15
    y -= 0.15
    print(f'right ends at {y:.2f} in')
    return bank


def figure_bank(prs, dropped: dict) -> None:
    """A second slide with every prepared figure under its id, pending tests as boxes, and what the poster dropped."""
    b = prs.slides.add_slide(next(l for l in prs.slide_layouts if l.name == 'Blank'))
    label(b, 'Figure bank: prepared plots (ids from figures.json)', 1, 0.8, 40, size=64, bold=True)
    cells = [(fid, 1) for fid in SPECS if 'sources' not in SPECS[fid]] + [(f'old_violins_{i + 1}', 1) for i in range(len(dropped['old_violins']))] \
        + [('emerging_pair1', 1), ('emerging_pair2', 1), ('fine_timescale_grid', 2), ('conn_types_image', 2), ('raster_example', 1)] \
        + [(f'legend_{k}_{o}', 1) for k in ('pies', 'int') for o in ('vertical', 'horizontal')] + [('p_key', 1), ('refs_removed', 2)]
    col, row, cw, rh = 0, 0, 9.2, 6.6
    rows_per_page = int((prs.slide_height / 914400 - 2.2) // rh)
    for fid, span in cells:
        if col + span > 5:
            col, row = 0, row + 1
        if row == rows_per_page:   # the bank runs on over as many slides as it needs
            b = prs.slides.add_slide(next(l for l in prs.slide_layouts if l.name == 'Blank'))
            label(b, 'Figure bank (continued)', 1, 0.8, 40, size=64, bold=True)
            row = 0
        x, y, w, h = 0.8 + col * cw, 2.2 + row * rh, cw * span - 0.4, rh - 0.9
        label(b, fid, x, y, w, size=32, bold=True)
        if fid == 'mono_examples':
            mw, _ = fig_size(fid)
            for k, tag in enumerate(('best', 'good', 'ok')):
                png(b, FIG / f'mono_examples_{tag}.png', x + k * w / 3, y + 0.6, w=min(mw, w / 3 - 0.1), ids=True)
        elif fid == 'refs_removed':
            label(b, dropped[fid], x, y + 0.7, w, size=REF)
        elif fid == 'p_key':
            p_key(b, x, y + 0.7, w)
        elif fid == 'raster_example':
            png(b, FIG / 'raster_example.png', x, y + 0.6, w=w, ids=True)
        elif fid.startswith('legend_'):
            legend(b, PIE_KEY if '_pies_' in fid else INT_KEY, x, y + 0.7, vertical=fid.endswith('vertical'))
        elif fid in SPECS and 'pending' in SPECS[fid]:
            box = b.shapes.add_textbox(Inches(x), Inches(y + 0.6), Inches(w), Inches(h))
            box.line.color.rgb = RGBColor(0x99, 0x99, 0x99)
            box.text_frame.word_wrap = True
            box.text_frame.text = 'PENDING: ' + SPECS[fid]['pending']
            box.text_frame.paragraphs[0].runs[0].font.size = Pt(28)
        elif fid in SPECS:
            fw, fh = fig_size(fid)
            picture(b, fid, x, y + 0.6, w=fw * min(w / fw, h / fh), ids=True)
        else:
            key = 'old_violins' if fid.startswith('old_') else fid
            parts = dropped[key][int(fid.rsplit('_', 1)[1]) - 1:int(fid.rsplit('_', 1)[1])] if key == 'old_violins' else dropped[key]
            x0, y0 = min(p[1] for p in parts), min(p[2] for p in parts)
            bw, bh = max(p[1] + p[3] for p in parts) - x0, max(p[2] + p[4] for p in parts) - y0
            k = min(Inches(w) / bw, Inches(h) / bh)
            for blob, l, t, pw, ph in parts:
                b.shapes.add_picture(io.BytesIO(blob), Inches(x) + int((l - x0) * k), Inches(y + 0.6) + int((t - y0) * k), int(pw * k), int(ph * k))
        col += span


def singles_bank(prs) -> None:
    """A bank page of every interneuron drawn with its own inputs, one grid per session."""
    b = prs.slides.add_slide(next(l for l in prs.slide_layouts if l.name == 'Blank'))
    label(b, 'Figure bank: single interneurons (int_singles_<session>)', 1, 0.8, 40, size=64, bold=True)
    x, y, row_h = 0.8, 2.2, 0.0
    for path in sorted(FIG.glob('int_singles_*.png')):
        w, h = (v / 300 * 0.9 for v in Image.open(path).size)
        if x + w > prs.slide_width / 914400 - 0.5:
            x, y, row_h = 0.8, y + row_h + 0.4, 0.0
        label(b, path.stem.removeprefix('int_singles_'), x, y, w, size=32, bold=True)
        png(b, path, x, y + 0.6, w=w, ids=True)
        x, row_h = x + w + 0.5, max(row_h, h + 0.6)


def next_version() -> pathlib.Path:
    ns = [int(m.group(1)) for p in HERE.glob('Presentation_v*.pptx') if (m := re.match(r'Presentation_v(\d+)$', p.stem))]
    return HERE / f'Presentation_v{max(ns, default=0) + 1}.pptx'


def export(prs, out) -> pathlib.Path:
    prs.save(out)
    subprocess.run(['soffice', f'-env:UserInstallation=file://{tempfile.gettempdir()}/poster_lo', '--headless', '--convert-to', 'pdf', '--outdir', str(HERE), str(out)], check=True)
    return HERE / f'{out.stem}.pdf'


if __name__ == '__main__':
    out = next_version() if 'final' in sys.argv else HERE / 'Presentation_wip.pptx'   # versions only when the user calls it final
    out = out.with_stem(out.stem + ('' if WITH_SD else '_noSD'))
    prs = Presentation(HERE / 'Presentation.pptx')
    figure_bank(prs, build(prs))
    singles_bank(prs)
    for sl in prs.slides:
        one_font(sl.shapes)
    pdf = export(prs, out)
    (HERE / f"poster{'' if WITH_SD else '_noSD'}.pdf").write_bytes(pdf.read_bytes())
    for i, page in enumerate(fitz.open(pdf) if WITH_SD else ()):
        page.get_pixmap(dpi=50).save(HERE / f'preview_p{i + 1}.png')
    print(out)
