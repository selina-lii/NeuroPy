"""Qt widget replacement for pair_selection_panel.py.

Pure data/logic classes (SelectionData, GroupManager, CollapseState, …)
remain in pair_selection_panel.py unchanged and are imported here.

Tk var shims (CheckboxVar, LabelVar, LineEditVar from utils) expose .get()/.set()
so CCGReviewUI aliases (ui._sort_selected_var, etc.) keep working without edits.
"""

from __future__ import annotations

import re
import random
import time
from collections import defaultdict as _defaultdict
from typing import TYPE_CHECKING, Callable

import numpy as np

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from pyqtgraph.Qt.QtCore import Qt, QTimer, QObject, QPoint, Signal
from pyqtgraph.Qt.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QListWidget, QListWidgetItem, QLabel, QCheckBox,
    QTabWidget, QFrame, QLineEdit, QPushButton,
    QMenu, QApplication, QMessageBox,
    QSizePolicy, QStyledItemDelegate,
)
from pyqtgraph.Qt.QtGui import QColor, QFont, QBrush, QAction, QPainter

from neuropy.ui.ui_common import (
    DOT_SASH, area_rgb, areas_by_id, cell_areas, row_dots,
    _SPECIAL_PREFIX, _SEPARATOR_ROW, is_special_group, is_separator_row,
    group_header_label, SelectionCommand,
    pair_label,
)
from neuropy.ui.dialogs import (
    PairTagsDialog as PairTagsDialog,
    CreateGroupDialog as CreateGroupDialog,
    MissingPairsDialog as MissingPairsDialog,
)
from neuropy.analyses.utils import JsonSavable

if TYPE_CHECKING:
    from neuropy.ui.ccg_ui import CCGReviewUI as CCGReviewUI

_ROLE_PAIR = Qt.UserRole        # tuple | None
_ROLE_TAG  = Qt.UserRole + 1   # 'deleted' | 'header' | 'sep' | None
_ROLE_HKEY = Qt.UserRole + 2   # str | None  (group key for collapsible headers)
_ROLE_CHIPS = Qt.UserRole + 3   # list[(display_name, color)] drawn as tag pills
_ROLE_AREAS = Qt.UserRole + 4   # [(r,g,b), (r,g,b)] brain region of ref and target


class TagRowDelegate(QStyledItemDelegate):
    """Draw the row's text, then its group tags as Finder-style coloured pills.

    Chips arrive pre-tinted on _ROLE_CHIPS as (name, fill, fg, border) QColors,
    so paint reconstructs no colours on the per-repaint path.
    """

    _TEXT_GAP = 12   # px between the row text and the first pill

    @staticmethod
    def _chip_width(fm, name: str) -> int:
        return fm.horizontalAdvance(name) + 2 * TagChip.PAD

    _DOT_R = 3   # px radius of the ref/tgt brain-region dots
    _SASH_W = 7

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        self._paint_areas(painter, option, index)
        chips = index.data(_ROLE_CHIPS)
        if not chips:
            return
        fm = option.fontMetrics
        x = (option.rect.x() + fm.horizontalAdvance(index.data())
             + self._areas_width(index) + self._TEXT_GAP)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for name, fill, fg, border in chips:
            w = self._chip_width(fm, name)
            rect = option.rect.adjusted(0, 2, 0, -2)
            rect.setX(x); rect.setWidth(w)
            painter.setBrush(fill if fill.alpha() else Qt.BrushStyle.NoBrush)
            painter.setPen(border)
            painter.drawRoundedRect(rect, TagChip.RADIUS, TagChip.RADIUS)
            painter.setPen(fg)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, name)
            x += w + TagChip.GAP
        painter.restore()

    def _areas_width(self, index) -> int:
        """Room the region dots take, so the tag pills start clear of them."""
        dots = index.data(_ROLE_AREAS)
        return 0 if not dots else sum(self._dot_step(d) for d in dots) + 4

    def _dot_step(self, dot) -> int:
        return self._SASH_W if dot is DOT_SASH else 2 * self._DOT_R + 2

    def _paint_areas(self, painter, option, index):
        """Ref and target region as two dots, matching the network's fills."""
        areas = index.data(_ROLE_AREAS)
        if not areas:
            return
        fm = option.fontMetrics
        x = option.rect.x() + fm.horizontalAdvance(index.data()) + 6
        cy = option.rect.center().y() + 1
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        for rgb in areas:
            if rgb is DOT_SASH:
                painter.setPen(_C_GRAY_FG)
                painter.drawLine(x + self._SASH_W // 2 - 1, cy - self._DOT_R - 1,
                                 x + self._SASH_W // 2 - 1, cy + self._DOT_R + 1)
                painter.setPen(Qt.PenStyle.NoPen)
            else:
                painter.setBrush(QColor(*rgb))
                painter.drawEllipse(QPoint(x + self._DOT_R, cy), self._DOT_R, self._DOT_R)
            x += self._dot_step(rgb)
        painter.restore()

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        size.setHeight(size.height() + 2)   # breathing room between rows
        chips = index.data(_ROLE_CHIPS)
        extra = self._areas_width(index)
        if chips:
            fm = option.fontMetrics
            extra += self._TEXT_GAP + sum(
                self._chip_width(fm, n) + TagChip.GAP for n, *_ in chips)
        size.setWidth(size.width() + extra)
        return size

_C_GRAY_FG   = QColor('#AAAAAA')
_C_UNSCREENED_FG = QColor('#C04040')
_C_UNSCREENED_GRAY_FG = QColor('#B89494')   # red, desaturated toward the gray-out gray
_C_HDR_FG    = QColor('#444444')
_C_HDR_BG    = QColor('#CCCCCC')
_C_SEP_FG    = QColor('#AAAAAA')
_C_SEP_BG    = QColor('#EEEEEE')
_C_SEARCH_BG = QColor('#fff099')
_C_BM_FG     = QColor('#b71c1c')
_C_BM_BG     = QColor('#ffcdd2')
_C_BM_SEL_FG = QColor('#4a0000')
_C_BM_SEL_BG = QColor('#ef9a9a')
_C_ACTED_BG  = QColor('#b3e5fc')


import datetime
import json
import os
import re
import traceback
from collections import defaultdict as _defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from neuropy.ui.ui_common import (
    _SPECIAL_PREFIX, _SEPARATOR_ROW,
    is_special_group, is_separator_row,
    CollapseState, group_header_label, SelectionCommand,
)
from neuropy.analyses.utils import Autosave, UndoRedo, combo_header, SLIDESHOW_GROUP, is_transient_group
from neuropy.analyses.pair_selection_data import (
    SelectionData, GroupDataset, SelectionDataset as _SelectionDataset,
)
from neuropy.ui.utils import (
    CheckboxVar, ExclusiveButtonSet, LabelVar, LineEditVar, PairListWidget,
    TagChip, all_groups_dropdown, derived_chips, has_primary_modifier, hotkey_char,
    make_button, make_combo, row_chips, set_checked_quietly, small_font_pt,
)

from pyqtgraph.Qt.QtWidgets import QMessageBox
from pyqtgraph.Qt.QtCore import QTimer as _QTimer
if TYPE_CHECKING:
    from neuropy.ui.ccg_ui import CCGReviewUI as CCGReviewUI

class Groups(QObject, GroupDataset):
    """UI wrapper over GroupDataset — adds the Qt ``changed`` signal and the
    queries that need a live UI (pair validity, nd-keys, hotkey handling)."""

    changed = Signal()

    def __init__(self):
        QObject.__init__(self)
        GroupDataset.__init__(self)

    def pairs_in_group_by_session(self, gname: str) -> set[tuple]:
        ui = self.ui
        lbl = ui.key.type_label()
        out: set[tuple] = set()
        for k in ui.cd.ptr.keys():
            if k.type_label() != lbl:
                continue
            sess = str(k.session)
            valid = ui.cd.ptr.get(k).pair_set
            for pair in self.pairs_in_group(gname, sess):
                r, t = int(pair[0]), int(pair[1])
                if (r, t) in valid:
                    out.add((sess, r, t))
        return out

    def nd_keys_for_group(self, gname: str) -> list:
        ui = self.ui
        lbl = ui.key.type_label()
        seen, seen_id = [], set()
        for nk in ui.real_nd_keys():
            ckey = ui.type_key_for_nd(nk)
            if ckey is None or ckey.type_label() != lbl:
                continue
            sess = str(ckey.session)
            ptr = ui.cd.ptr.get(ckey)
            valid = ptr.pair_set
            if any((int(a), int(b)) in valid
                   for a, b in self.pairs_in_group(gname, sess)):
                nid = id(nk)
                if nid not in seen_id:
                    seen.append(nk)
                    seen_id.add(nid)
        return seen

    def iter_pairs(self, gname: str):
        ui = self.ui
        if gname not in ui.any_expanded_group_tags:
            return
        lbl = ui.key.type_label()
        dead = ui.active_selections.deleted
        for nk in ui.real_nd_keys():
            ckey = ui.type_key_for_nd(nk)
            if ckey is None or ckey.type_label() != lbl:
                continue
            sess = str(ckey.session)
            ptr = ui.cd.ptr.get(ckey)
            valid = ptr.pair_set
            pairs = self.pairs_in_group(gname, sess)
            if not pairs:
                continue
            for r, t in sorted((int(a), int(b)) for a, b in pairs):
                if r == t or (r, t) not in valid or (sess, r, t) in dead:
                    continue
                yield ckey, r, t

    def toggle_any_avail(self, gname: str) -> None:
        ui = self.ui
        if gname in ui.any_expanded_group_tags:
            ui.any_expanded_group_tags.discard(gname)
            ui.refresh_lists()
            return

        nds = self.nd_keys_for_group(gname)

        def _finish_expand():
            ui.any_expanded_group_tags.add(gname)
            ui.refresh_lists()

        if not nds:
            _finish_expand()
            return

        res = 'highres' if ui.resolution in ('hi', 'lo_hi') else 'lowres'

        def _chain(idx: int):
            if idx >= len(nds):
                _finish_expand()
                return
            ui.root._ensure_loaded(nds[idx], res, on_loaded=lambda: _chain(idx + 1))

        _chain(0)

    def set_hotkey_ui(self, group_name: str, key_str: str) -> None:
        try:
            key_str = self.valid_hotkey(key_str)
        except ValueError as exc:
            QMessageBox.warning(None, "Hotkey", str(exc))
            return
        self.set_group_hotkey(group_name, key_str)
        self.changed.emit()

    def hotkey_handler(self, key_str: str, collect_highlighted=None,
                       held: bool = False) -> None:
        nav   = self.ui
        panel = nav.root.pairs_view.pair_selection
        current_pair = nav.current_pair
        if current_pair is None:
            nav.root._show_transient_banner("Select a pair before using a group hotkey")
            return

        seg_tag = nav.segment_tag_for_hotkey(key_str)
        if seg_tag is not None:
            # a segment-scoped tag names one (pair, segment); the session-wide lists do not move
            p = tuple(current_pair)
            sess, pair = ((nav.current_session_str, p) if len(p) == 2
                          else (str(p[0]), p[1:]))   # all-session handles carry their own session
            nav.sd.seg_groups.toggle_pair(seg_tag, sess, nav.current_segment, pair)
            nav.chip_colors_changed.emit()
            return

        gname = self.group_for_hotkey(key_str)
        if gname is None:
            nav.root._show_transient_banner(
                f"'{key_str}' is not assigned to any group hotkey")
            return
        highlighted = (collect_highlighted(current_pair)
                       if collect_highlighted else [current_pair])

        # read before the rebuild: tagging moves the pair out of the row it occupies
        neighbour = panel.row_below_cursor()
        changes, group_changes = panel.apply_group_toggle(highlighted, gname)

        # shift-held tagging is one action: the lists reorder once, on release
        if held and not panel._batch_held:
            # first tag of the batch fixes the landing row; later ones must not move it
            panel._deferred_jump, panel._batch_held = neighbour, True
        panel._transition_many(changes, group_changes, anchor=current_pair,
                               nxt=None if held else neighbour, held=held)


class SelectionDataset(_SelectionDataset):
    """UI SelectionDataset — analyses logic, but its groups are the Qt ``Groups``
    subclass (adds the ``changed`` signal for panel refreshes)."""

    def __init__(self, cd):
        super().__init__(cd, groups_factory=Groups)


class SearchBar(QWidget):
    """Qt search bar — toggle via Ctrl+F.  Replaces SearchBar."""

    _MATCH_BG = QColor('#fff099')

    def __init__(self, parent_widget: QWidget,
                 get_listboxes: Callable,
                 on_style_reset: Callable):
        super().__init__(parent_widget)
        self._get_listboxes  = get_listboxes
        self._on_style_reset = on_style_reset
        self._matches: list  = []
        self._cur:    int    = -1

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)

        layout.addWidget(QLabel('🔍'))
        self._entry = QLineEdit()
        layout.addWidget(self._entry)

        self._count_lbl = QLabel('')
        self._count_lbl.setFixedWidth(42)
        layout.addWidget(self._count_lbl)

        for txt, delta in [('▲', -1), ('▼', 1)]:
            btn = QPushButton(txt)
            btn.setFixedWidth(26)
            btn.clicked.connect(lambda _, d=delta: self.go(d))
            layout.addWidget(btn)

        close_btn = QPushButton('✕')
        close_btn.setFixedWidth(26)
        close_btn.clicked.connect(self.hide)
        layout.addWidget(close_btn)

        self._entry.textChanged.connect(lambda _: self._rebuild(preserve_cur=False))
        self._entry.returnPressed.connect(lambda: self.go(1))
        self._entry.installEventFilter(self)

        self.setVisible(False)

    @property
    def active(self) -> bool:
        return bool(self._entry.text())

    def eventFilter(self, obj, event):
        if (obj is self._entry
                and event.type() == QtCore.QEvent.KeyPress
                and event.key() == Qt.Key_Escape):
            self.hide()
            return True
        return super().eventFilter(obj, event)

    def toggle(self):
        if self.isVisible():
            self.hide()
        else:
            self.setVisible(True)
            self._entry.setFocus()
            self._entry.selectAll()

    def hide(self):
        self._clear()
        self.setVisible(False)

    def go(self, delta: int):
        if not self._matches:
            return
        n = len(self._matches)
        self._cur = (self._cur + delta) % n
        self._apply_highlights()
        lb, i = self._matches[self._cur]
        lb.scrollToItem(lb.item(i))
        self._count_lbl.setText(f'{self._cur + 1}/{n}')

    def _rebuild(self, preserve_cur: bool = False):
        q = self._entry.text().lower()
        self._clear_highlights()
        old_cur = self._cur
        self._matches = []
        self._cur = -1
        if not q:
            self._count_lbl.setText('')
            return
        unsel, sel = self._get_listboxes()
        for lb in (unsel, sel):
            for i in range(lb.count()):
                it = lb.item(i)
                if q in it.text().lower():
                    self._matches.append((lb, i))
        n = len(self._matches)
        if n == 0:
            self._count_lbl.setText('0/0')
            return
        if preserve_cur and old_cur >= 0:
            self._cur = max(0, min(old_cur, n - 1))
        else:
            self._cur = 0
            lb, i = self._matches[0]
            lb.scrollToItem(lb.item(i))
        self._apply_highlights()
        self._count_lbl.setText(f'{self._cur + 1}/{n}')

    def _apply_highlights(self):
        for lb, i in self._matches:
            lb.item(i).setBackground(QBrush(self._MATCH_BG))
        self._on_style_reset()

    def _clear_highlights(self):
        for lb, i in self._matches:
            lb.item(i).setBackground(QBrush())
        self._on_style_reset()

    def _clear(self):
        self._clear_highlights()
        self._matches = []
        self._cur = -1
        self._count_lbl.setText('')
        self._entry.setText('')


class RegionFilterBar(QWidget):
    """Ref → tgt brain-region pickers narrowing both pair lists; hidden when the dataset names no regions."""

    ANY = 'any'

    def __init__(self, parent: QWidget, on_change: Callable):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(4)
        layout.addWidget(QLabel("Region ref:"))
        self._ref, self._tgt = make_combo([self.ANY], 80), make_combo([self.ANY], 80)
        layout.addWidget(self._ref)
        layout.addWidget(QLabel("→ tgt:"))
        layout.addWidget(self._tgt)
        layout.addWidget(make_button("✕", self._on_clear_btn, 26))
        layout.addStretch()
        self._on_change = on_change
        for cb in (self._ref, self._tgt):
            cb.currentTextChanged.connect(lambda _: self._on_change(self.selected))

    @property
    def selected(self) -> tuple:
        return tuple(None if cb.currentText() == self.ANY else cb.currentText() for cb in (self._ref, self._tgt))

    def set_areas(self, areas: list) -> None:
        """Offer *areas*, keeping a pick that is still offered."""
        self.setVisible(bool(areas))
        for cb in (self._ref, self._tgt):
            keep = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems([self.ANY, *areas])
            cb.setCurrentText(keep if keep in areas else self.ANY)
            cb.blockSignals(False)

    def _on_clear_btn(self):
        for cb in (self._ref, self._tgt):
            cb.setCurrentText(self.ANY)


class PairSelectionPanel(QWidget, UndoRedo):
    """Qt pair-selection panel."""

    _COMBO_SORT_KEY = staticmethod(
        lambda combo: (1, []) if not combo else (0, list(combo)))

    def __init__(self, parent: QWidget, data: SelectionData,
                 ui: 'CCGReviewUI', ui_state_cache: dict):
        QWidget.__init__(self, parent)
        self.ui               = ui
        self._collapsed_groups   = CollapseState()
        self.avail_list_pairs: list = []
        self.sel_list_pairs:   list = []
        self.sel_list_header_keys: list = []
        self._syncing_sel      = False
        # Debounce timer: prevents redrawing while scrolling quickly through the list.
        self._select_timer     = QTimer(self)
        self._select_timer.setSingleShot(True)
        self._select_timer.timeout.connect(self._do_pair_select_update)
        self._arrow_hold = None   # (key, press time) of the arrow being held
        self._slide = None        # (list, key) while the slideshow plays
        self._next_focus_pair: tuple | None = None
        self._deferred_jump: tuple | None = None
        self._batch_held: bool = False   # a pinned row of None is still a pending batch
        self._areas_cache: dict = {}
        self.__init_undo__()

        self._build(ui_state_cache)

    @property
    def data(self) -> 'SelectionData':
        # Live current-session SelectionData — never a stale capture (fixes cross-session
        # tag leak when switching sessions).
        return self.ui.sel_data

    def _build(self, ui_state_cache: dict):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)

        splitter = QSplitter(Qt.Horizontal)
        self._pair_list_pane = splitter
        self._tag_delegate = TagRowDelegate(self)
        for title, side, list_attr in (
            ('Available (0)', 'avail', 'unselected_list'),
            ('Selected (0)',  'sel',   'selected_list'),
        ):
            col    = QWidget()
            layout = QVBoxLayout(col)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(1)
            lbl_w = QLabel(title)
            setattr(self, f'_{side}_label_widget', lbl_w)
            setattr(self, f'_{side}_label', LabelVar(lbl_w))
            layout.addWidget(lbl_w)
            lst = PairListWidget(self)
            _f = QApplication.instance().font()
            _f.setPointSize(small_font_pt())
            lst.setFont(_f)
            lst.setItemDelegate(self._tag_delegate)
            setattr(self, list_attr, lst)
            layout.addWidget(lst)
            splitter.addWidget(col)
        root.addWidget(splitter, stretch=1)

        self.search_bar = SearchBar(
            self,
            get_listboxes=lambda: (self.unselected_list, self.selected_list),
            on_style_reset=self._reapply_bookmark_list_styles,
        )
        root.addWidget(self.search_bar)
        self.region_bar = RegionFilterBar(self, on_change=self._on_region_combo)
        root.addWidget(self.region_bar)

        btn_row    = QWidget()
        btn_layout = QHBoxLayout(btn_row)
        btn_layout.setContentsMargins(2, 2, 2, 2)
        btn_layout.setSpacing(4)
        btn_layout.addWidget(QLabel("Sort by:"))
        self._sort_btns = ExclusiveButtonSet(on_change=self._on_sort_btns, parent=btn_row)
        for key, label, cache_key in (
            ('group', 'Group',     'sort_selected'),
            ('tag',   'Tag',       'sort_by_tag'),
            ('rule',  'Rule',      'sort_by_rule'),
            ('mean',  'Mean',      'sort_by_mean'),
            ('min_p', 'Min p-val', 'sort_by_min_p'),
            ('session', 'Session', 'sort_by_session'),
        ):
            btn, _var = self._sort_btns.add(key, label, checked=ui_state_cache.get(cache_key, False))
            btn_layout.addWidget(btn)
        btn_layout.addStretch()
        root.addWidget(btn_row)
        # the buttons show and set the sort of the list holding the cursor
        self._sort_modes = {'avail': None, 'sel': self._checked_sort()}
        self._sort_list = 'sel'
        QApplication.instance().focusChanged.connect(self._on_focus_changed)

        for lst, action, other in (
            (self.unselected_list, 'add',    self.selected_list),
            (self.selected_list,   'remove', self.unselected_list),
        ):
            lst.itemSelectionChanged.connect(   # built after this panel, so resolved on emit
                lambda: self.ui.root.status_bar.refresh())
            lst.itemClicked.connect(
                lambda it, w=lst: self._on_item_clicked(w, it))
            lst.itemDoubleClicked.connect(
                lambda it, w=lst: self._on_item_double_clicked(w, it))
            lst.customContextMenuRequested.connect(
                lambda pos, w=lst, a=action: self._ctx_menu(pos, w, a))
            lst.itemPressed.connect(lambda _, o=other: self._clear_other(o))

    def _list_cursor_follows_action(self) -> bool:
        return self.ui.root.settings.list_cursor_follows_action

    def _clear_acted_highlight(self) -> None:
        self._next_focus_pair = None

    def _mark_next_focus_pair(self, inds: tuple) -> None:
        # all-session handles are (Key, ref, tgt); the lists key on (ref, tgt) only
        self._next_focus_pair = (None if self.ui.session_any_mode
                                 else tuple(int(x) for x in inds))

    def _apply_acted_highlight(self, widget: PairListWidget, item: QListWidgetItem):
        item.setBackground(QBrush(_C_ACTED_BG))

    def _focus_next_pair(self, *, move_cursor: bool = True) -> None:
        inds = self._next_focus_pair
        if inds is None:
            return
        b = self.ui.active_selections
        if inds in b.selected:
            dest = self.selected_list
        elif inds in b.unselected or inds in self.ui.active_selections.deleted:
            dest = self.unselected_list
        else:
            return
        for i in range(dest.count()):
            it   = dest.item(i)
            pair = it.data(_ROLE_PAIR)
            if pair is None:
                continue
            if pair == inds:
                if move_cursor:
                    dest.setFocus()
                    dest.clearSelection()
                    it.setSelected(True)
                    dest.setCurrentItem(it)
                    dest.scrollToItem(it)
                self._apply_acted_highlight(dest, it)
                return

    def _clear_other(self, other: PairListWidget):
        if self._syncing_sel:
            return
        mods = QApplication.keyboardModifiers()
        if not (mods & (Qt.ControlModifier | Qt.ShiftModifier | Qt.MetaModifier)):
            self._clear_acted_highlight()
            self._syncing_sel = True
            other.clearSelection()
            self._syncing_sel = False

    def _save_scroll_positions(self):
        def _frac(lb):
            sb = lb.verticalScrollBar()
            return sb.value() / sb.maximum() if sb.maximum() else 0.0
        return _frac(self.unselected_list), _frac(self.selected_list)

    def _restore_scroll_positions(self, unsel_frac, sel_frac):
        for lb, frac in [(self.unselected_list, unsel_frac),
                         (self.selected_list,   sel_frac)]:
            sb = lb.verticalScrollBar()
            sb.setValue(int(frac * sb.maximum()))

    def _make_pair_item(self, inds, should_gray, any_mode: bool) -> QListWidgetItem:
        """Build a list item for a pair (label + gray + pair role), shared by both lists."""
        ui = self.ui
        k  = ui.key_for_pair(inds)
        label = pair_label(inds,
                           bookmarked=k in ui.bookmarked_pairs,
                           any_mode=any_mode)
        it = QListWidgetItem(label)
        ptr = ui.cd.ptr.get((inds[0] if any_mode else ui.key).ptr())
        pair = (int(inds[-2]), int(inds[-1]))
        gray = should_gray(inds)
        unscreened = ptr is not None and pair not in ptr.pair_set   # shown only by "show all possible pairs"
        fg = {(True, False): _C_GRAY_FG, (False, True): _C_UNSCREENED_FG,
              (True, True): _C_UNSCREENED_GRAY_FG}.get((gray, unscreened))
        if fg is not None:
            it.setForeground(QBrush(fg))
        it.setData(_ROLE_PAIR, inds)
        automated = ([('admitted', '')] * (ptr is not None and pair in ptr.picked_set)
                     + [(f"sig {name}", color) for name, color in ui.shown_rule_sets(inds)])
        it.setData(_ROLE_CHIPS, row_chips(ui.groups, k) + derived_chips(ui.groups, k, automated))
        it.setData(_ROLE_AREAS, self._pair_area_rgb(k))
        return it

    def _pair_area_rgb(self, k) -> list:
        """Region fill for the pair's two neurons, then any gradient tag dots."""
        nd_key = k.nd()
        if nd_key not in self._areas_cache:
            self._areas_cache[nd_key] = areas_by_id(self.ui.cd.nd.neurons_for(nd_key))
        return row_dots(self._areas_cache[nd_key], k,
                        self.ui.cd.nd.ids_at(k),
                        self.ui.root.settings.area_colors,
                        self.ui.root.neuron_tags)

    def _checked_sort(self) -> str | None:
        return next((k for k in self._SORT_KEYS if self._sort_btns.is_checked(k)), None)

    _SORT_KEYS = ('group', 'tag', 'rule', 'mean', 'min_p', 'session')
    _SORT_MODE = {'group': 'group', 'tag': 'tag', 'rule': 'rule', 'mean': 'mean', 'min_p': 'minp'}

    def _on_sort_btns(self):
        self._sort_modes[self._sort_list] = self._checked_sort()
        self.refresh_lists()

    def _on_focus_changed(self, _old, new):
        side = {self.unselected_list: 'avail', self.selected_list: 'sel'}.get(new)
        if side is None or side == self._sort_list:
            return
        self._sort_list = side
        for k in self._SORT_KEYS:
            set_checked_quietly(self._sort_btns.button(k), self._sort_modes[side] == k)

    def set_sort(self, side: str, key: str) -> None:
        """Sort one list by *key* regardless of where the cursor is."""
        self._sort_modes[side] = key
        if side == self._sort_list:
            for k in self._SORT_KEYS:
                set_checked_quietly(self._sort_btns.button(k), k == key)
        self.refresh_lists()

    def _populate_avail_list(self, ui, data, should_gray):
        self.avail_list_pairs = []
        if ui.session_any_mode:
            return
        sections = ui.pair_sections(ui.active_selections.unselected,
                                    self._SORT_MODE.get(self._sort_modes['avail'], 'plain'))
        if len(sections) == 1 and sections[0][0] in ('(untagged)', '(no rule set)'):
            sections = [(None, sections[0][1])]   # no tag on any available pair: nothing to group by
        for header, pairs in sections:
            if header is not None:
                self._add_separator(self.unselected_list, f"── {header} ({len(pairs)}) ──")
                self.avail_list_pairs.append((_SEPARATOR_ROW, header))
            for inds in pairs:
                self.unselected_list.addItem(self._make_pair_item(inds, should_gray, False))
                self.avail_list_pairs.append((inds, None))

        deleted_inds = ui.active_selections.deleted
        if deleted_inds:
            self._add_separator(self.unselected_list, '── deleted ──')
            self.avail_list_pairs.append((_SEPARATOR_ROW, 'deleted'))
            for inds in sorted(deleted_inds):
                it = self._make_pair_item(inds, should_gray, False)   # chips too: rule tags stay visible
                it.setText(f"[{inds[0]}, {inds[1]}]")
                it.setForeground(QBrush(_C_GRAY_FG))
                it.setData(_ROLE_TAG, 'deleted')
                self.unselected_list.addItem(it)
                self.avail_list_pairs.append((inds, 'deleted'))

    @staticmethod
    def _add_separator(lst, text: str) -> None:
        sep = QListWidgetItem(text)
        sep.setForeground(QBrush(_C_SEP_FG))
        sep.setBackground(QBrush(_C_SEP_BG))
        sep.setFlags(Qt.ItemIsEnabled)
        lst.addItem(sep)

    def _sel_insert_pair(self, inds, should_gray, any_mode):
        self.selected_list.addItem(self._make_pair_item(inds, should_gray, any_mode))
        self.sel_list_pairs.append(inds)
        self.sel_list_header_keys.append(None)

    def _add_header_item(self, display: str, key: str) -> None:
        """Add a styled, non-selectable header row to the selected list."""
        it = QListWidgetItem(display)
        it.setForeground(QBrush(_C_HDR_FG))
        it.setBackground(QBrush(_C_HDR_BG))
        it.setFlags(Qt.ItemIsEnabled)
        it.setData(_ROLE_TAG,  'header')
        it.setData(_ROLE_HKEY, key)
        self.selected_list.addItem(it)
        self.sel_list_pairs.append(None)
        self.sel_list_header_keys.append(key)

    def _sel_insert_header(self, text: str, count: int) -> bool:
        is_col = self._collapsed_groups.is_collapsed(text)
        self._add_header_item(group_header_label(text, count, is_col), text)
        return is_col

    def _any_metric_values(self, kind: str) -> dict:
        """Metric per cross-session handle for Mean/Min-p sort. Eager-loads every
        session's CCG and captures the value while it is memory-resident."""
        ui  = self.ui
        res = 'highres' if ui.resolution in ('hi', 'lo_hi') else 'lowres'
        by_nd = _defaultdict(list)
        for h in ui.cross_session_handles:
            by_nd[h[0].nd()].append(h)
        ui.root._ensure_sessions_loaded(list(by_nd), res)
        out, worst = {}, (1.0 if kind == 'minp' else -1e18)
        for nd_key, hs in by_nd.items():
            ccgd = ui.cd.ccg_for(nd_key.change(resolution=res))
            has  = ccgd is not None and ccgd.ccg is not None
            seg  = min(ui.segment_index(ui.current_segment),
                       ccgd.ccg.shape[0] - 1) if has else 0
            for h in hs:
                out[h] = (worst if not has else
                          ccgd.mean_ccg(int(h[1]), int(h[2]), seg) if kind == 'mean'
                          else ccgd.min_pval(int(h[1]), int(h[2]), seg, h[0].excitability))
        return out

    def _populate_selected_list(self, ui, should_gray) -> int:
        """Populate selected list for all sort modes. Returns total_any_count."""
        self.sel_list_pairs       = []
        self.sel_list_header_keys = []
        any_mode   = ui.session_any_mode
        sort = self._sort_modes['sel']
        sort_group = sort == 'group'
        sort_mean, sort_minp, sort_session = sort == 'mean', sort == 'min_p', sort == 'session'
        keep = ui.region_ok   # the region bar narrows every all-session branch, which skips pair_sections

        def _ins(inds):
            if keep(inds):
                self._sel_insert_pair(inds, should_gray, any_mode)

        def _ins_hdr(text, count) -> bool:
            return self._sel_insert_header(text, count)

        total_any_count = 0
        if any_mode:
            dead      = ui.active_selections.deleted
            _expanded = ui.any_expanded_group_tags

            def _gname_sort_key(n):
                try:
                    return (0, int(n), '')
                except (ValueError, TypeError):
                    return (1, 0, n)
            all_gnames = sorted(
                (g for g in ui.groups if not g.startswith('__')),
                key=_gname_sort_key)

            _all_trips: set = set()
            for _gn in all_gnames:
                _all_trips |= {t for t in ui.groups.pairs_in_group_by_session(_gn) - dead if keep(t)}
            total_any_count = len(_all_trips)

            def _any_hdr(hdr_text, n, key=None):
                exp = (key or hdr_text) in _expanded
                hdr = f"── {hdr_text} ({n}) ──" + ("" if exp else " >>")
                self._add_header_item(hdr, key or hdr_text)
                return exp

            sel_set = ui.active_selections.selected
            sel_handles = [h for h in ui.cross_session_handles
                           if (str(h[0].session), int(h[1]), int(h[2])) in sel_set and keep(h)]

            if (sort_mean or sort_minp) and sel_set:
                vals  = self._any_metric_values('mean' if sort_mean else 'minp')
                order = sorted(sel_handles, key=lambda h: vals[h], reverse=sort_mean)
                for h in order:
                    _ins(h)
                total_any_count = len(order)
            elif sort_session or sort_mean or sort_minp:
                by_sess = _defaultdict(list)
                for h in sel_handles:
                    by_sess[str(h[0].session)].append(h)
                for sess in sorted(by_sess):
                    hs = by_sess[sess]
                    if _any_hdr(sess, len(hs), key=sess):
                        for h in hs:
                            _ins(h)
                total_any_count = len(sel_handles)
            elif sort_group:
                pair_tags: dict = {}
                for gname in all_gnames:
                    for trip in ui.groups.pairs_in_group_by_session(gname):
                        if trip not in dead and keep(trip):
                            pair_tags.setdefault(trip, set()).add(gname)
                buckets = _defaultdict(list)
                for trip, tags in sorted(pair_tags.items()):
                    buckets[tuple(sorted(tags))].append(trip)
                for h in sel_handles:   # tagged but in no group: still listed, sorted last
                    trip = (str(h[0].session), int(h[1]), int(h[2]))
                    if trip not in pair_tags and trip not in dead:
                        buckets[()].append(trip)
                for combo in sorted(buckets.keys(), key=self._COMBO_SORT_KEY):
                    hdr_text = ', '.join(combo) if combo else '(untagged)'
                    trips    = buckets[combo]
                    if _any_hdr(hdr_text, len(trips)):
                        for sess, r, t in trips:
                            nk   = ui.nd_key_for_session(sess)
                            ckey = ui.type_key_for_nd(nk) if nk else None
                            if ckey:
                                _ins((ckey, r, t))
            else:
                for gname in all_gnames + ui.groups.derived_groups():
                    trips_g = ui.groups.pairs_in_group_by_session(gname)
                    n_tag   = len({t for t in trips_g - dead if keep(t)})
                    if n_tag and _any_hdr(combo_header([gname]), n_tag, key=gname):
                        for row in ui.groups.iter_pairs(gname):
                            _ins(row)

        else:
            for header, pairs in ui.pair_sections(ui.active_selections.selected,
                                                  self._SORT_MODE.get(sort, 'plain')):
                if header is not None and _ins_hdr(header, len(pairs)):
                    continue
                for inds in pairs:
                    _ins(inds)

        return total_any_count

    def _update_list_labels(self, ui, data, total_any_count):
        if ui.session_any_mode:
            self._avail_label.set("Available (0) — Any mode")
            self._sel_label.set(f"Selected ({total_any_count})")
        else:
            n_avail = len(ui.active_selections.unselected)
            del_suffix = f", {len(ui.active_selections.deleted)} deleted" if ui.active_selections.deleted else ""
            self._avail_label.set(f"Available ({n_avail}{del_suffix})")
            self._sel_label.set(f"Selected ({len(ui.active_selections.selected)})")

        ui.root.jitter_mgr.apply_list_colors()
        ui.root.status_bar.refresh()

    def refresh_font(self):
        f = QApplication.instance().font()
        f.setPointSize(small_font_pt())
        self.unselected_list.setFont(f)
        self.selected_list.setFont(f)

    def refresh_lists(self):
        ui, data = self.ui, self.data
        unsel_frac, sel_frac = self._save_scroll_positions()
        self._areas_cache.clear()
        ui.groups.derived.clear()   # derived members follow the tags they are built from
        self.search_bar._matches = []   # its row indices die with the rows
        self.unselected_list.clear()
        self.selected_list.clear()

        if ui.session_any_mode:
            ui.root.all_sess_mgr.rebuild_pair_handles()
            ui.root.all_sess_mgr.sync_selection_from_universe()

        net = ui.root.neuron_network
        should_gray = net.build_should_gray(ui.session_any_mode)

        self._sort_btns.button('session').setVisible(ui.session_any_mode)
        found = [cell_areas(ui.cd.nd.neurons_for(k)) for k in ui.cd.nd.session_keys]
        self.region_bar.set_areas(sorted({a for arr in found if arr is not None for a in arr}))
        ui.region_filter = self.region_bar.selected

        self._populate_avail_list(ui, data, should_gray)
        total_any = self._populate_selected_list(ui, should_gray)
        self._update_list_labels(ui, data, total_any)

        if self.search_bar.active:
            self.search_bar._rebuild(preserve_cur=True)
        else:
            self._reapply_bookmark_list_styles()

        cursor_follows = self._list_cursor_follows_action()
        if self._next_focus_pair is not None:
            self._focus_next_pair(move_cursor=cursor_follows)
        if self._next_focus_pair is None or not cursor_follows:
            self._restore_scroll_positions(unsel_frac, sel_frac)

    def _on_region_combo(self, picked: tuple) -> None:
        self.ui.region_filter = picked
        self._refresh_keeping_scroll()

    def _on_item_clicked(self, widget: PairListWidget, item: QListWidgetItem):
        """Single click: debounced pair navigation."""
        self._clear_acted_highlight()
        if item.data(_ROLE_TAG) in ('header', 'sep'):
            return
        pair = item.data(_ROLE_PAIR)
        if pair is not None:
            self.ui.set_current_pair(self.ui.get_pair_index(pair))
        # Debounced update
        self._select_timer.stop()
        self._select_timer.start(180)

    def header_keys(self) -> list:
        """Collapse keys of the headers the selected list is showing, in any sort mode."""
        return [k for k in self.sel_list_header_keys if k is not None]

    def set_all_collapsed(self, collapsed: bool) -> None:
        """Collapse or expand every header currently rendered."""
        if collapsed:
            self._collapsed_groups.collapse_all(self.header_keys())
        else:
            self._collapsed_groups.expand_all()
        self._refresh_keeping_scroll()

    def _refresh_keeping_scroll(self) -> None:
        """Rebuild the lists without losing the selected list's scroll position."""
        _, sel_frac = self._save_scroll_positions()
        self.refresh_lists()
        self._restore_scroll_positions(0.0, sel_frac)

    def _on_item_double_clicked(self, widget: PairListWidget, item: QListWidgetItem):
        """Double click: shuttle pair or toggle header collapse."""
        tag  = item.data(_ROLE_TAG)
        hkey = item.data(_ROLE_HKEY)

        if tag == 'header' and hkey is not None:
            # Toggle group collapse (selected list) or any-mode expand
            ui = self.ui
            if ui.session_any_mode:
                if hkey in ui.any_expanded_group_tags:
                    ui.any_expanded_group_tags.discard(hkey)
                    self.refresh_lists()
                else:
                    ui.groups.toggle_any_avail(hkey)
            else:
                self._collapsed_groups.toggle(hkey)
                self._refresh_keeping_scroll()
            return

        if widget is self.unselected_list:
            self.move_to_selected(item)
        else:
            self.move_to_unselected(item)

    SLIDE_HOLD_S = 5.0

    def slide_thru_ccg_deck(self, widget, key, repeat: bool) -> bool:
        """An arrow held 5 s plays the list as a slideshow; that arrow pressed again stops it. True = key consumed."""
        if self._slide is not None:
            if not repeat and key == self._slide[1]:
                self._stop_slideshow()
            return True
        if not repeat:
            self._arrow_hold = (key, time.monotonic())
            return False
        settings = self.ui.root.settings
        held = self._arrow_hold is not None and self._arrow_hold[0] == key \
            and time.monotonic() - self._arrow_hold[1] >= self.SLIDE_HOLD_S
        if not (settings.slideshow_on and held):
            return False
        self._arrow_hold = None
        self._start_slideshow(widget, key)
        return True

    def _start_slideshow(self, widget, key) -> None:
        if not self.ui.root.settings.slideshow_warned and not self._slideshow_warning():
            return
        self._slide = (widget, key)
        self.ui.slideshow = True
        groups = self.ui.groups
        if SLIDESHOW_GROUP in groups.registry:   # each slideshow starts a fresh pick list
            groups.delete_group(SLIDESHOW_GROUP)
        groups.create_group(SLIDESHOW_GROUP)
        widget.setFocus()   # the stopping arrow and Space reach the list
        QTimer.singleShot(0, self._slide_step)

    def slide_pick(self) -> bool:
        """Space during a slideshow tags the pair on screen into the temporary picks group. True = key consumed."""
        if self._slide is None:
            return False
        ui = self.ui
        ui.groups.add_member(SLIDESHOW_GROUP, ui.key_for_pair(self._slide[0].currentItem().data(_ROLE_PAIR)))
        n = len(ui.groups.forward(SLIDESHOW_GROUP))
        ui.root._show_transient_banner(f"Slideshow picks: {n}", 1500)
        return True

    def _slideshow_warning(self) -> bool:
        box = QMessageBox(QMessageBox.Icon.Information, "Slideshow",
                          "Slideshow: the list plays on its own, drawing only the CCG and baseline "
                          "of the current segment.\nSpace adds the pair on screen to the temporary "
                          "special group 'slideshow picks' (never saved).\n"
                          "Press the same arrow again to stop.", parent=self)
        box.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        hide = QCheckBox("Don't show again")
        box.setCheckBox(hide)
        ok = box.exec() == QMessageBox.StandardButton.Ok
        self.ui.root.settings.slideshow_warned = hide.isChecked()
        return ok

    def _slide_step(self):
        """Advance one visible pair row, holding each for at least the configured time."""
        if self._slide is None:
            return
        widget, key = self._slide
        step = 1 if key == Qt.Key_Down else -1
        row = widget.currentRow() + step
        while 0 <= row < widget.count() and (widget.item(row).data(_ROLE_PAIR) is None
                                             or is_separator_row(widget.item(row).data(_ROLE_PAIR))):
            row += step
        if not 0 <= row < widget.count():
            self._stop_slideshow()
            return
        t0 = time.monotonic()
        widget.setCurrentRow(row)
        self.ui.set_current_pair(self.ui.get_pair_index(widget.item(row).data(_ROLE_PAIR)))
        spent_ms = (time.monotonic() - t0) * 1000
        QTimer.singleShot(int(max(0.0, self.ui.root.settings.slideshow_min_ms - spent_ms)), self._slide_step)

    def _stop_slideshow(self):
        self._slide = None
        self.ui.slideshow = False
        if self.ui.groups.forward(SLIDESHOW_GROUP):   # picks were added quietly: show their pills
            self.ui.groups.changed.emit()
            self.refresh_lists()
        self.ui.pair_changed.emit(self.ui.current_pair_idx)   # one full render of the last pair

    def _on_arrow_key(self):
        """Arrow key: update plot after list moves cursor."""
        lb = self.unselected_list if self.unselected_list.hasFocus() else self.selected_list
        cur = lb.currentItem()
        if cur is None:
            return
        pair = cur.data(_ROLE_PAIR)
        if pair is not None and not is_separator_row(pair):
            self.ui.set_current_pair(self.ui.get_pair_index(pair))
        self._select_timer.stop()
        self._select_timer.start(180)

    def _on_enter_key(self, widget: PairListWidget):
        """Return key: same as double-click."""
        cur = widget.currentItem()
        if cur:
            self._on_item_double_clicked(widget, cur)

    def _on_list_key(self, event):
        """Handle key events forwarded from PairListWidget."""
        ui   = self.ui
        key  = event.key()
        mods = event.modifiers()   # per-event modifiers: reliable on macOS, unlike the global state
        ctrl = has_primary_modifier(mods)   # Cmd on macOS, Ctrl elsewhere

        if ctrl and key == Qt.Key_B:
            self._bookmark_toggle_current()
            return
        if ctrl and key == Qt.Key_Z:
            self.undo()
            return
        if ctrl and key == Qt.Key_Y:
            self.redo()
            return
        if ctrl and key == Qt.Key_F:
            self.search_bar.toggle()
            return

        # Group hotkey: tags the highlighted pairs and advances past the last of them.
        if not ctrl:
            c = hotkey_char(event)
            if c is not None:
                ui.groups.hotkey_handler(
                    c, collect_highlighted=self._collect_highlighted_pairs,
                    held=bool(mods & Qt.ShiftModifier))
                return

    def _do_pair_select_update(self):
        ui = self.ui
        ui.root.pairs_view.spike_pairs.clear()
        ui.root.jitter_mgr.mark_viewed()
        ui.root.neuron_network._focused_pair = None
        ui.root.neuron_network._focus_pair_entry.setText("")
        ui.root.neuron_network._focus_pair_info_label.setText("")
        ui.root.mainview.request_render()

    def move_to_selected(self, item: QListWidgetItem = None):
        ui = self.ui
        if ui.session_any_mode:
            return
        self._select_timer.stop()

        if item is None:
            item = self.unselected_list.currentItem()
        if item is None:
            return

        entry = self.avail_list_pairs[self.unselected_list.row(item)]
        if is_separator_row(entry):
            return
        inds, pred_group = entry

        if inds in ui.active_selections.selected:
            if pred_group is not None:
                ui.groups.add_to_group(pred_group,
                                          ui.current_session_str, inds)
                self.refresh_lists()
            return
        nxt = self.row_below_cursor()
        if pred_group is not None:
            ui.groups.add_to_group(pred_group, ui.current_session_str, inds)
        self._transition_many({inds: ('unsel', 'sel')}, anchor=inds, nxt=nxt)

    def advance_cursor(self, inds, nxt=None, *, held: bool = False) -> None:
        """Sole gateway for landing the cursor after a pair changes.

        `nxt` is the row that sat below the cursor before the mutation; the
        cursor goes there, else it stays on `inds`. While shift is held the
        batch is one action: the lists resort once, when it is released."""
        ui = self.ui
        dest = nxt if (nxt is not None
                       and ui.root.settings.jump_to_next_after_select) else inds
        self._mark_next_focus_pair(dest)
        if not held:
            self.refresh_lists()
            self._focus_next_pair(move_cursor=self._list_cursor_follows_action())
        ui.set_current_pair(ui.get_pair_index(dest))
        ui.root.mainview.request_render()
        ui.root.neuron_network.draw()

    def _on_shift_released(self) -> None:
        """Sort and land the batch shift-held tagging deferred; plain selects have none."""
        if not self._batch_held:
            return
        nxt, self._deferred_jump, self._batch_held = self._deferred_jump, None, False
        self.advance_cursor(nxt if nxt is not None else self.ui.current_pair)

    def admit_rule_set(self, name: str) -> None:
        """Every pair carrying *name*'s pass tag, in every session and conn type, moves to Selected."""
        self._select_tagged(self.ui.sd.rule_set_pairs(name))
        self.ui.sd.save()

    def group_rule_set(self, name: str, parent) -> None:
        """Every pair carrying *name*'s pass tag joins a new group and, as grouped pairs do, Selected."""
        group = CreateGroupDialog.show(self.ui.sel_data, self, parent)
        if not group:
            return
        ui = self.ui
        ui.sd.ensure_groups_loaded_for(list(ui.cd.sessions))   # the save mirrors every session's groups back
        tagged = ui.sd.rule_set_pairs(name)
        added = [(group, str(k.session), p, 'add') for k, pairs in tagged.items()
                 for p in pairs - ui.sd.get_selection_by_session(k).selections[k].deleted]
        for g, sess, p, _ in added:
            ui.groups.add_to_group(g, sess, p)
        self._select_tagged(tagged, added)
        ui.root.pairs_view.save_quietly()

    def _select_tagged(self, tagged: dict, group_changes: list = ()) -> None:
        """Move ``{ptr key: pairs}`` out of Available; only the list on screen goes through the undoable path."""
        ui = self.ui
        here = None if ui.session_any_mode else ui.key.ptr()
        for k, pairs in tagged.items():
            bucket = ui.sd.get_selection_by_session(k).selections[k]
            if k != here:
                for p in pairs - bucket.selected - bucket.deleted:
                    bucket.set_pair_state(p, 'sel')
        sel = ui.active_selections
        self._transition_many({p: ('unsel', 'sel') for p in tagged.get(here, set()) - sel.selected - sel.deleted},
                              list(group_changes), nxt=self.row_below_cursor())
        self.refresh_lists()

    def move_to_unselected(self, item: QListWidgetItem = None):
        ui = self.ui
        self._select_timer.stop()

        if item is None:
            item = self.selected_list.currentItem()
        if item is None:
            return

        i   = self.selected_list.row(item)
        tag = item.data(_ROLE_TAG)
        if tag == 'header':
            hkey = item.data(_ROLE_HKEY)
            if hkey is not None:
                self._on_item_double_clicked(self.selected_list, item)
            return

        inds = self.sel_list_pairs[i]
        if inds is None:
            return

        if ui.session_any_mode:
            return

        self._transition(inds, 'unsel')

    def _sync_state_to_tags(self, pair) -> None:
        """Tagged pairs belong in selected, untagged ones in available."""
        if self.ui.session_any_mode:
            return
        k = self.ui.key_for_pair(pair)
        sel = self.ui.active_selections
        if any(not is_special_group(g)
               for g in self.ui.groups.groups_for_pair(k.session, k.ref, k.tgt)):
            if pair in sel.unselected:
                sel.set_pair_state(pair, 'sel')
        elif pair in sel.selected:
            sel.set_pair_state(pair, 'unsel')

    def _select_pair_in_list(self, inds):
        if inds is None:
            return
        data = self.ui.active_selections

        def _focus(widget, idx):
            it = widget.item(idx)
            widget.clearSelection()
            it.setSelected(True)
            widget.setCurrentItem(it)
            widget.scrollToItem(it)

        if inds in data.unselected or inds in self.ui.active_selections.deleted:
            for i, entry in enumerate(self.avail_list_pairs):
                if not is_separator_row(entry) and entry[0] == inds:
                    _focus(self.unselected_list, i)
                    return
        elif inds in data.selected:
            for i, entry in enumerate(self.sel_list_pairs):
                if entry == inds:
                    _focus(self.selected_list, i)
                    return

    def _selected_pair_from_lists(self):
        for lb, mp in [(self.unselected_list, self.avail_list_pairs),
                       (self.selected_list,   self.sel_list_pairs)]:
            items = lb.selectedItems()
            if not items:
                continue
            i = lb.row(items[-1])
            if mp and i < len(mp):
                entry = mp[i]
                if entry is None or is_separator_row(entry):
                    continue
                inds = entry[0] if (isinstance(entry, tuple) and len(entry) == 2
                                    and isinstance(entry[1], str)) else entry
                if self.ui.session_any_mode:
                    return (str(inds[0].session), int(inds[1]), int(inds[2]))
                return (int(inds[0]), int(inds[1]))
        return None

    def _selected_pairs_from_lists(self) -> list:
        any_mode = self.ui.session_any_mode
        out, seen = [], set()

        def _add(inds):
            pair = ((str(inds[0].session), int(inds[1]), int(inds[2])) if any_mode
                    else (int(inds[0]), int(inds[1])))
            if pair not in seen:
                seen.add(pair)
                out.append(pair)

        for it in self.unselected_list.selectedItems():
            entry = self.avail_list_pairs[self.unselected_list.row(it)]
            if not is_separator_row(entry):
                _add(entry[0])
        for it in self.selected_list.selectedItems():
            inds = self.sel_list_pairs[self.selected_list.row(it)]
            if inds is not None:
                _add(inds)
        out.sort(key=lambda x: (str(x[0]), x[1], x[2]) if len(x) == 3 else ('', x[0], x[1]))
        return out

    def _pair_at_all_inds_idx(self, idx: int):
        ui = self.ui
        if ui.session_any_mode:
            hl = ui.cross_session_handles or []
            if idx < 0 or idx >= len(hl):
                return None
            ck, r, t = hl[idx]
            return (str(ck.session), int(r), int(t))
        row = ui.all_pairs_np[idx]
        return tuple(int(x) for x in row)

    def _pair_state(self, pair) -> str:
        sel = self.ui.active_selections
        return ('sel' if pair in sel.selected else
                'del' if pair in sel.deleted else 'unsel')

    def _transition(self, pair, new_state: str) -> None:
        """One pair changes state; the cursor lands on the row that was below it."""
        nxt = self.row_below_cursor()
        self._transition_many({pair: (self._pair_state(pair), new_state)},
                              anchor=pair, nxt=nxt)

    def _transition_many(self, changes: dict, group_changes: list = (),
                         *, anchor=None, nxt=None, held: bool = False) -> None:
        """Bulk state change: {pair: (old, new)}, then advance the cursor."""
        if not changes and not group_changes:
            return
        ui = self.ui
        unsel_frac, sel_frac = self._save_scroll_positions()
        self.push_undo(SelectionCommand(changes, list(group_changes)))
        for p, (_, new) in changes.items():
            ui.active_selections.set_pair_state(p, new)
        if not ui.session_any_mode:   # a pair leaving Available from outside the screen joins the pointer
            picked = {tuple(p) for p, (old, _) in changes.items() if old == 'unsel'} \
                - ui.cd.ptr[ui.key.ptr()].pair_set
            if picked:
                ui.cd.pick_pairs(ui.key, picked)
        self.advance_cursor(anchor if anchor is not None else ui.current_pair, nxt,
                            held=held)
        self._restore_scroll_positions(unsel_frac, sel_frac)

    def _on_show_all_pairs_action(self, on: bool) -> None:
        self.ui.show_all_pairs = on
        self.ui.apply_sel_for_key(self.ui.key)
        self.refresh_lists()

    def _ctx_menu(self, pos, widget: PairListWidget, action: str):
        ui         = self.ui
        global_pos = widget.viewport().mapToGlobal(pos)
        _any       = ui.session_any_mode

        if action == 'add':
            pairs, deleted_pairs = [], []
            for it in widget.selectedItems():
                entry = self.avail_list_pairs[widget.row(it)]
                if is_separator_row(entry):
                    continue
                inds, tag = entry
                (deleted_pairs if tag == 'deleted' else pairs).append(inds)
        else:
            pairs = []
            for it in widget.selectedItems():
                inds = self.sel_list_pairs[widget.row(it)]
                if inds is not None:
                    pairs.append(inds)
            deleted_pairs = []

        n, nd = len(pairs), len(deleted_pairs)
        menu  = QMenu(widget)
        _lbl  = lambda label, count: f"{label} ({count})" if count > 1 else label

        def _move(pp, new):
            # neighbour read here, not at menu build: the lists are still untouched
            self._transition_many({p: (self._pair_state(p), new) for p in pp
                                   if self._pair_state(p) != new},
                                  nxt=self.row_below_cursor())

        if action == 'add' and not _any:
            if pairs:
                menu.addAction(_lbl("Move to Selected", n),
                               lambda pp=pairs: _move(pp, 'sel'))
                menu.addAction(_lbl("Move to Deleted", n),
                               lambda pp=pairs: _move(pp, 'del'))
            if deleted_pairs:
                menu.addAction(_lbl("Restore to Available", nd),
                               lambda pp=deleted_pairs: _move(pp, 'unsel'))
        elif action != 'add':
            if not _any:
                menu.addAction(_lbl("Move to Available", n),
                               lambda pp=pairs: _move(pp, 'unsel'))
            if not _any or pairs:
                menu.addAction(_lbl("Move to Deleted", n),
                               lambda pp=pairs: _move(pp, 'del'))

        if action == 'add':
            label = "Hide all non-significant pairs" if ui.show_all_pairs else "Show all possible pairs"
            show_all = menu.addAction(label + (" (single session only)" if _any else ""),
                                      lambda: self._on_show_all_pairs_action(not ui.show_all_pairs))
            show_all.setEnabled(not _any)

        menu.addAction("Start slideshow (↓ stops)", lambda: self._start_slideshow(widget, Qt.Key_Down))

        menu.addSeparator()

        grp_menu = QMenu("Group tag", menu)
        grp_menu.addAction("Create new group…",
                           lambda: CreateGroupDialog.show(ui.sel_data, self, widget))
        if pairs:
            menu.addAction(_lbl("Create group from selection…", n),
                           lambda pp=pairs: self._create_group_from(pp, widget))
        if pairs:
            def _checkmark(gname):
                return all((k.ref, k.tgt) in ui.groups.pairs_in_group(gname, k.session)
                           for p in pairs for k in (ui.key_for_pair(p),))
            all_groups_dropdown(self.ui.groups, grp_menu, _checkmark,
                                      lambda g, pp=pairs: self._toggle_pairs_group(pp, g))
        grp_menu.addSeparator()
        bm_menu = QMenu("Add bookmarked pairs to group", grp_menu)
        all_groups_dropdown(self.ui.groups, bm_menu, lambda g: False,
                            self._add_bookmarked_pairs_to_group)
        grp_menu.addMenu(bm_menu)
        menu.addMenu(grp_menu)

        if pairs:
            menu.addSeparator()
            tog_tuples = [tuple(x) for x in ui.together_pairs]
            all_pinned = all(tuple(p) in tog_tuples for p in pairs)
            menu.addAction("Remove from 'Show Together'" if all_pinned else "Show Together",
                           lambda pp=pairs: ui.toggle_together(pp))
            if ui.together_pairs:
                menu.addAction(
                    f"Clear 'Show Together' ({len(ui.together_pairs)} pairs)",
                    ui.clear_together)

        if n == 1:
            menu.addSeparator()
            p = pairs[0]
            _k = ui.key_for_pair(p)
            has_tags = (_k.ref, _k.tgt) in self.data.selections[ui.key].tags
            def _open_pair_tags():
                inds = ui.current_pair_inds
                ref, tgt = int(inds[0]), int(inds[1])
                pair = (ref, tgt)
                sd = ui.sel_data.selections[ui.key]
                dlg = PairTagsDialog(ref, tgt, sd.tags.get(pair, {}), self)
                if dlg.exec():
                    entry = dlg.result()
                    if entry:
                        sd.tags[pair] = entry
                    else:
                        sd.tags.pop(pair, None)
                    self.refresh_lists()
                    ui.selection_changed.emit()
            menu.addAction(f"{'✓ ' if has_tags else ''}Pair tags…", _open_pair_tags)

        menu.addSeparator()
        menu.addAction("Export view…", ui.root.mainview._export_png)

        if ui.session_any_mode:
            all_names = ({g for g in ui.groups if not g.startswith('__')}
                         | {str(k.session) for k in ui.real_nd_keys()})
            menu.addSeparator()
            menu.addAction("Collapse all groups",
                           lambda: (ui.any_expanded_group_tags.clear(),
                                    self.refresh_lists()))
            menu.addAction("Expand all groups",
                           lambda: (ui.any_expanded_group_tags.update(all_names),
                                    self.refresh_lists()))
        elif self.header_keys():
            menu.addSeparator()
            menu.addAction("Collapse all groups", lambda: self.set_all_collapsed(True))
            menu.addAction("Expand all groups", lambda: self.set_all_collapsed(False))

        menu.exec_(global_pos)

    def _on_delete_pair(self, event=None):
        ui = self.ui
        if ui.current_pair_idx >= len(ui.all_pairs_np):
            return
        if ui.session_any_mode:
            self._on_delete_pair_any()
        elif tuple(int(x) for x in ui.all_pairs_np[ui.current_pair_idx]) in ui.active_selections.selected:
            self._on_delete_pair_single()
        else:
            self._on_toggle_deleted()

    def _on_delete_pair_any(self):
        ui = self.ui
        trip = self._pair_at_all_inds_idx(ui.current_pair_idx)
        if trip is None or trip not in ui.active_selections.selected:
            return
        self._transition(trip, 'del')

    def _on_delete_pair_single(self):
        inds = tuple(int(x) for x in self.ui.all_pairs_np[self.ui.current_pair_idx])
        self._transition(inds, 'del')

    def _on_toggle_deleted(self):
        ui = self.ui
        inds = tuple(int(x) for x in ui.all_pairs_np[ui.current_pair_idx])
        self._transition(inds, 'unsel' if inds in ui.active_selections.deleted else 'del')

    def _bookmark_toggle_current(self, event=None):
        ui = self.ui
        pairs = self._selected_pairs_from_lists()
        if not pairs:
            if ui.current_pair_idx >= len(ui.all_pairs_np):
                return
            inds = self._pair_at_all_inds_idx(ui.current_pair_idx)
            if inds is None:
                return
            pairs = [inds]
        bm = ui.bookmarked_pairs
        for inds in pairs:
            k = ui.key_for_pair(inds)
            bm.discard(k) if k in bm else bm.add(k)
        self.refresh_lists()

    def _clear_bookmarks(self):
        if self.ui.bookmarked_pairs:
            self.ui.bookmarked_pairs.clear()
            self.refresh_lists()

    def _reapply_bookmark_list_styles(self):
        bm = self.ui.bookmarked_pairs
        if not bm:
            return
        ui = self.ui
        for i, entry in enumerate(self.avail_list_pairs):
            if not is_separator_row(entry) and ui.key_for_pair(entry[0]) in bm:
                it = self.unselected_list.item(i)
                it.setForeground(QBrush(_C_BM_FG))
                it.setBackground(QBrush(_C_BM_BG))
        for i, entry in enumerate(self.sel_list_pairs):
            if entry is not None and ui.key_for_pair(entry) in bm:
                it = self.selected_list.item(i)
                it.setForeground(QBrush(_C_BM_FG))
                it.setBackground(QBrush(_C_BM_BG))

    def row_below_cursor(self):
        """The pair shown directly under the cursor's row, in the list holding it."""
        pair = self.ui.current_pair
        in_sel = pair is not None and pair in self.ui.active_selections.selected
        lb = self.selected_list if in_sel else self.unselected_list
        for i in range(lb.currentRow() + 1, lb.count()):
            pair = lb.item(i).data(_ROLE_PAIR)
            if pair is not None and not is_separator_row(pair):
                return pair
        return None

    def _collect_highlighted_pairs(self, current_pair: tuple) -> list:
        """Return pairs highlighted in both listboxes, falling back to current_pair."""
        result = []
        for it in self.unselected_list.selectedItems():
            entry = self.avail_list_pairs[self.unselected_list.row(it)]
            if not is_separator_row(entry) and entry[1] != 'deleted':
                result.append(entry[0])
        for it in self.selected_list.selectedItems():
            inds = self.sel_list_pairs[self.selected_list.row(it)]
            if inds is not None:
                result.append(inds)
        return result or [current_pair]

    def _show_hotkeys_dialog(self):
        """Show a dialog listing all keyboard shortcuts."""
        hotkeys_text = (
            "Ctrl+E    Toggle between waveform and CCG\n"
            "Ctrl+R    Toggle resolution (hi / lo)\n"
            "Ctrl+S    Save selection\n"
            "Ctrl+B    Toggle bookmark on current pair (pin + highlight in lists)\n"
            "Ctrl+Z    Undo\n"
            "Ctrl+Y    Redo\n"
            "\n"
            "1..0          Assign group to the highlighted pairs + advance cursor\n"
            "Ctrl+Delete / Ctrl+Backspace   Move current pair to Deleted"
        )
        QMessageBox.information(None, "Keyboard Shortcuts", hotkeys_text)

    # Highlight color for undo/redo indicators (matches CCG baseline orange)
    _UNDO_HIGHLIGHT = '#ff7f0e'

    def apply_command(self, cmd: 'SelectionCommand', reverse: bool = False) -> None:
        ui = self.ui
        for pair, (old, new) in cmd.pair_changes.items():
            target = old if reverse else new
            if target is None:
                ui.active_selections.unselected.discard(pair)
            else:
                ui.active_selections.set_pair_state(pair, target)
        grps = ui.groups
        for g, s, p, op in cmd.group_changes:
            effective = ('remove' if op == 'add' else 'add') if reverse else op
            if effective == 'add':
                grps.add_to_group(g, s, p)
            else:
                grps.discard_from_group(g, s, p)
        if cmd.pair_changes or cmd.group_changes:
            ui.refresh_lists()
        ui.root.mainview.request_render()
        ui.root.neuron_network.draw()
        ui.root.status_bar.refresh()

    def _clear_undo_highlight(self):
        for lb in (self.unselected_list, self.selected_list):
            for idx in range(lb.count()):
                it = lb.item(idx)
                if it is not None:
                    it.setBackground(QBrush())
                    it.setForeground(QBrush())


    def _add_bookmarked_pairs_to_group(self, group_name):
        ui = self.ui
        pairs = [(k.session, k.ref, k.tgt) if ui.session_any_mode else (k.ref, k.tgt)
                 for k in ui.bookmarked_pairs]
        self._toggle_pairs_group(pairs, group_name, remove=False)

    def apply_group_toggle(self, pairs, group_name, *, remove=None) -> tuple[dict, list]:
        """Add or drop one group across pairs, syncing selection; returns undo records."""
        ui = self.ui
        all_in = remove if remove is not None else all(
            (k.ref, k.tgt) in ui.groups.pairs_in_group(group_name, k.session)
            for p in pairs for k in (ui.key_for_pair(p),))
        changes, group_changes = {}, []
        for p in pairs:
            k = ui.key_for_pair(p)
            (ui.groups.discard_from_group if all_in else ui.groups.add_to_group)(
                group_name, k.session, (k.ref, k.tgt))
            group_changes.append((group_name, k.session, (k.ref, k.tgt),
                                  'remove' if all_in else 'add'))
            old = self._pair_state(p)
            self._sync_state_to_tags(p)
            if self._pair_state(p) != old:
                changes[p] = (old, self._pair_state(p))
        return changes, group_changes

    def _create_group_from(self, pairs, parent) -> None:
        name = CreateGroupDialog.show(self.ui.sel_data, self, parent)
        if name:
            self._toggle_pairs_group(pairs, name)

    def _toggle_pairs_group(self, pairs, group_name, *, remove=None):
        nxt = self.row_below_cursor()
        changes, group_changes = self.apply_group_toggle(pairs, group_name, remove=remove)
        self._transition_many(changes, group_changes,
                              anchor=self.ui.current_pair, nxt=nxt)


class SpikePairsPanel(QWidget):
    """Qt spike pairs tab content. Replaces SpikePairsPanel."""

    def __init__(self, notebook: QTabWidget, data: SelectionData, ui: 'CCGReviewUI'):
        super().__init__()
        self.data    = data
        self.ui     = ui
        self._notebook = notebook
        self._spike_pairs: list = []
        self._selected_idx: int = -1
        self._spike_pairs_tab_index: int = 1

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        self._spike_pairs_count = LabelVar(QLabel(""))
        layout.addWidget(self._spike_pairs_count._lbl)

        self._spike_pairs_listbox = QListWidget()
        _mf = QFont(); _mf.setStyleHint(QFont.StyleHint.Monospace); _mf.setPointSize(9)
        self._spike_pairs_listbox.setFont(_mf)
        self._spike_pairs_listbox.itemClicked.connect(self._on_spike_pair_click)
        layout.addWidget(self._spike_pairs_listbox, stretch=1)

        self._raster_ok = False
        try:
            import matplotlib
            matplotlib.use('QtAgg')
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            self._raster_fig = Figure(figsize=(4, 2.5), tight_layout=True)
            self._raster_canvas = FigureCanvasQTAgg(self._raster_fig)
            layout.addWidget(self._raster_canvas, stretch=2)
            self._raster_ok = True
        except Exception:
            pass

        # _tab compat alias
        self._tab = self

    def populate(self, spike_pairs: list):
        self._spike_pairs   = spike_pairs
        self._selected_idx  = -1
        self._spike_pairs_listbox.clear()
        if not spike_pairs:
            self._spike_pairs_count.set("0 spike pairs in this bin")
            if self._raster_ok:
                self._raster_fig.clear()
                self._raster_canvas.draw()
            return
        for i, (rt, tt) in enumerate(spike_pairs):
            lag_ms = (tt - rt) * 1000.0
            self._spike_pairs_listbox.addItem(
                f"{i+1:>5}  ref {rt:10.4f}  tgt {tt:10.4f}  lag {lag_ms:+6.2f}ms")
        self._spike_pairs_count.set(f"{len(spike_pairs)} spike pairs")
        self._spike_pairs_listbox.setCurrentRow(0)
        self._selected_idx = 0
        self._draw_raster(0)

    def clear(self):
        self._notebook.setTabEnabled(self._spike_pairs_tab_index, False)
        self._notebook.setCurrentIndex(0)
        self._spike_pairs   = []
        self._selected_idx  = -1
        self._spike_pairs_count.set("")
        if self._raster_ok:
            self._raster_fig.clear()
            self._raster_canvas.draw()

    def activate(self):
        self._notebook.setTabEnabled(self._spike_pairs_tab_index, True)
        self._notebook.setCurrentIndex(self._spike_pairs_tab_index)

    def _on_spike_pair_click(self, item: QListWidgetItem):
        idx = self._spike_pairs_listbox.row(item)
        if idx >= len(self._spike_pairs):
            return
        self._selected_idx = idx
        self._draw_raster(idx)

    def _draw_raster(self, idx: int):
        """Separate ref/tgt spike raster plots (not on the CCG plot)."""
        if not self._raster_ok or idx >= len(self._spike_pairs):
            return
        ui = self.ui
        inds = ui.current_pair_inds
        if inds is None:
            return
        ref, tgt = int(inds[0]), int(inds[1])
        neurons = ui.neurons
        if (neurons is None or ref >= len(neurons.spiketrains)
                or tgt >= len(neurons.spiketrains)):
            return
        ref_t, tgt_t = self._spike_pairs[idx]
        ref_lbl = f'Ref {ui.root.neuron_network._shank_label(ref)}'
        tgt_lbl = f'Tgt {ui.root.neuron_network._shank_label(tgt)}'
        from neuropy.analyses.spike_attribution import RASTER_WINDOW_SEC
        from neuropy.plotting.ccg import plot_spike_attribution_raster
        plot_spike_attribution_raster(
            self._raster_fig,
            np.asarray(neurons.spiketrains[ref]),
            np.asarray(neurons.spiketrains[tgt]),
            ref_t, tgt_t, window=RASTER_WINDOW_SEC,
            ref_label=ref_lbl, tgt_label=tgt_lbl, pair_idx=idx)
        self._raster_canvas.draw()


class PairSelectionPanelContainer(QWidget, Autosave):
    """Top-level tab container for pair selection.
    Also manages autosaving and session-level persistence."""

    autosave_interval_minutes = 30
    autosave_retain_days      = 7

    def __init__(self, parent: QWidget, data: SelectionData,
                 ui: 'CCGReviewUI', ui_state_cache: dict):
        super().__init__(parent)
        self.ui = ui
        self.data = data
        self._closing = False
        ui.closing.connect(self._on_closing)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        tab_widget = QTabWidget(self)
        layout.addWidget(tab_widget)

        # Tab 0: Pair Selection
        pair_tab = QWidget()
        pair_layout = QVBoxLayout(pair_tab)
        pair_layout.setContentsMargins(0, 0, 0, 0)
        self.pair_selection = PairSelectionPanel(pair_tab, data, ui, ui_state_cache)
        pair_layout.addWidget(self.pair_selection)
        tab_widget.addTab(pair_tab, "Pair Selection")

        # Back-wire notebook reference so PairSelectionPanel can expose it
        self.pair_selection.current_left_tab_content = tab_widget

        # Tab 1: Spike Pairs (initially disabled)
        self.spike_pairs = SpikePairsPanel(tab_widget, data, ui)
        tab_widget.addTab(self.spike_pairs, "Spike Pairs")
        tab_widget.setTabEnabled(1, False)

        self.widget = self   # compat: CCGReviewUI packs .widget

    def _on_closing(self):
        self._closing = True

    def autosave_active(self) -> bool:
        return self.ui.ccg_ptr is not None and not self._closing

    def autosave_base_dir(self) -> str:
        return self.ui.sd.save_dir

    def autosave_label(self) -> str:
        return str(self.ui.key.session)

    def schedule_autosave(self) -> None:
        t = _QTimer(self)
        t.setInterval(self.autosave_interval_minutes * 60 * 1000)
        t.timeout.connect(lambda: self.ui.sd.save() if self.autosave_active() else None)
        t.start()

    def _autoload_session_latest(self, restore_groups: bool = False):
        ui = self.ui
        if restore_groups and os.path.isfile(ui.groups.save_path() + '.json'):
            ui.groups.load()   # a freshly built project has no groups file yet
        sd = ui.sd.get_selection_by_session(ui.key)
        latest_path = sd.save_path()
        if not latest_path or not os.path.isfile(latest_path + '.json'):
            return
        self._load_selection_from_file(latest_path + '.json',
                                       restore_groups=restore_groups,
                                       _skip_redraw=True)

    def _load_selection_from_file(self, path: str, restore_groups: bool = True,
                                   _skip_redraw: bool = False):
        ui = self.ui
        sd = ui.sd.get_selection_by_session(ui.key)
        p = path[:-5] if path.endswith('.json') else path
        sd.load(p)

        if restore_groups:
            sess = ui.current_session_str
            for gname in list(ui.groups):
                for pair in list(ui.groups.pairs_in_group(gname, sess)):
                    ui.groups.discard_from_group(gname, sess, pair)
            all_tags = {k: v for bucket in sd.selections.values() for k, v in bucket.tags.items()}
            added = []
            for bucket in sd.selections.values():
                for (ref, tgt), entry in bucket.tags.items():
                    for gname in entry.get('groups', []):
                        if isinstance(gname, str) and gname:
                            ui.groups.add_to_group(gname, sess, (ref, tgt))
                            added.append((gname, ref, tgt))
            ui.groups.changed.emit()

        bucket = ui.active_selections
        universe = ui._pairs_for_ptr_key(ui.key)
        selected = bucket.selected & universe
        deleted  = bucket.deleted  & universe

        missing = selected - ui.all_pairs_set
        if missing:
            if restore_groups and not _skip_redraw:
                action = MissingPairsDialog.show(ui, missing)
                if action == 'cancel':
                    return
                if action == 'partial':
                    selected &= ui.all_pairs_set
                else:
                    selected |= missing
                    universe = ui._pairs_for_ptr_key(ui.key) | missing

        _before = {p: self.pair_selection._pair_state(p) for p in universe}
        bucket.reset(universe, selected=selected, deleted=deleted)

        if not _skip_redraw:
            _after = {p: self.pair_selection._pair_state(p) for p in universe}
            self.pair_selection.push_undo(SelectionCommand(
                {p: (_before[p], _after[p]) for p in universe if _before[p] != _after[p]}, []))
            ui.root._post_load_refresh()

    def _list_selection_versions(self) -> list:
        """Return (name, path, saved_at, is_valid, is_history) tuples for the current
        session's saved versions (<session>__<name>.json) plus any .history/ backups."""
        ui = self.ui
        save_dir = ui.sd.save_dir
        prefix = f"{ui.key.session}__"

        def _entry(fpath: str, fname: str, is_hist: bool) -> tuple:
            name = fname[len(prefix):-len('.json')]
            try:
                with open(fpath, encoding='utf-8') as f:
                    json.load(f)
                saved_at = datetime.datetime.fromtimestamp(
                    os.path.getmtime(fpath)).isoformat()
                return (name, fpath, saved_at, True, is_hist)
            except (OSError, ValueError):
                return (name, fpath, '', False, is_hist)

        versions = []
        if os.path.isdir(save_dir):
            for fname in sorted(os.listdir(save_dir)):
                if fname.startswith(prefix) and fname.endswith('.json'):
                    versions.append(_entry(os.path.join(save_dir, fname), fname, False))
        hdir = os.path.join(save_dir, '.history')
        if os.path.isdir(hdir):
            hist = [_entry(os.path.join(hdir, f), f, True)
                    for f in os.listdir(hdir)
                    if f.startswith(prefix) and f.endswith('.json')]
            hist.sort(key=lambda e: e[2], reverse=True)
            versions.extend(hist)
        return versions

    def save_quietly(self) -> None:
        """Persist tags with no dialog, so a session switch cannot drop them."""
        self._mirror_groups_into_tags()
        self.ui.sd.save()

    def _mirror_groups_into_tags(self):
        """Flush the on-screen bucket; the save mirrors groups into tags itself."""
        self.ui.apply_sel_for_key(self.ui.key)

    def _do_save(self, name: str = ''):
        ui = self.ui
        self._mirror_groups_into_tags()
        ui.sd.save()   # persist latest (<session>.json + dataset + groups export)
        latest_path = ui.sd.get_selection_by_session(ui.key).save_path()
        if name:
            vpath = os.path.join(ui.sd.save_dir, f"{ui.key.session}__{name}")
            ui.sd.get_selection_by_session(ui.key).save(path=vpath)
        type_keys = ui.available_type_keys(ui.key.nd())
        total = sum(
            ui.sd.get_selection_by_session(tk_).selections[tk_].selected.__len__()
            for tk_ in type_keys
        )
        groups_msg = f"\nGroups exported ({len(ui.groups.registry)} groups)." if ui.groups else ""
        vmsg = f"\nSnapshot: {name}" if name else ""
        latest_msg = f"\nLatest: {latest_path}.json" if latest_path else ""
        QMessageBox.information(
            None, "Saved",
            f"Saved {total} pairs across {len(type_keys)} types.{groups_msg}{latest_msg}{vmsg}")

    def _save_all_state(self, **_) -> None:
        ui = self.ui
        ui.apply_sel_for_key(ui.key)
        ui.sd.save()
        ui.root._save_ui_state()

    def _current_filter_state(self) -> dict:
        b = self.ui.root.time_slider.backend
        return {
            'theme': b.current_theme,
            'labels': {str(lbl): bool(v) for lbl, v in b.legend_toggles.items()},
        }
