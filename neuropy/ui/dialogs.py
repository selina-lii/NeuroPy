"""Qt dialog replacements for dialogs.py."""
from __future__ import annotations

import datetime
import glob
import os
import pkgutil
import shutil
from collections import Counter
from dataclasses import replace
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING, Callable

import numpy as np

import pyqtgraph as pg
from pyqtgraph.Qt.QtCore import Qt, QTimer
from pyqtgraph.Qt.QtWidgets import (
    QDialog, QDialogButtonBox, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QTextEdit, QPlainTextEdit, QCheckBox, QListWidget, QListWidgetItem,
    QPushButton, QTabWidget, QWidget, QMessageBox, QMenu, QApplication,
    QScrollArea, QSpinBox, QDoubleSpinBox, QGroupBox, QSplitter,
    QAbstractItemView, QFrame, QComboBox, QInputDialog, QFileDialog,
)
from pyqtgraph.Qt.QtGui import QFont, QColor, QCursor
from neuropy.ui.group_manager import GroupManagerPage
from neuropy.ui.neuron_tag_ui import NeuronTagPage
from neuropy.ui.neuron_tags_frontend import NeuronTagsPanel
from neuropy.ui.ui_common import area_rgb, cell_areas, _SPECIAL_PREFIX
from neuropy.analyses.ms_connectivity import CCGConfig, ProjectConfig
from neuropy.analyses.ccg_transforms import SignificanceRule, Rules, ConnectionStrength
from neuropy.analyses.pair_selection_data import RuleBook, RuleSet, DerivedRule, SegmentGroups
from neuropy.analyses.utils import DERIVED_PREFIX, group_display, moved

RULE_TESTS = tuple(ConnectionStrength.RULE_TESTS)
from neuropy.analyses.neurons_dataset import Key, NeuronsDatasetConfig
from neuropy.core.nwb_session import NWBDataset
from neuropy.io import datasets
from neuropy.io.fieldmap import Field, FieldMap, OPTIONAL
from neuropy.io.nwbio import NWB_DEFAULT, UNITS_SCHEMA, NWBFile

from neuropy.ui.utils import (ConfigOptionsWidget, FlowLayout, MetricInput, SideNavPanel,
                              ListPickerButton, RangeListWidget, ScopeField, ScopePicker, ALL_OPTION,
                              ValueMapEditor, chip_button, make_button, move_buttons, MOVE_STEPS, ColorLabelButton, widget_row,
                              prompt_name, regular_font_pt, small_font_pt, ExplicitCloseDialog)

if TYPE_CHECKING:
    from neuropy.ui.app_state import AppState
    from neuropy.ui.pair_selection_panel import PairSelectionPanel, Groups, SelectionData


class PairTagsDialog(QDialog):
    """Tags + notes for the current pair."""

    def __init__(self, ref: int, tgt: int, existing: dict, parent=None):
        super().__init__(parent)
        self._ref, self._tgt = ref, tgt
        self._existing = existing
        self._build()

    def _build(self):
        self.setWindowTitle(f"Pair Tags — [{self._ref}, {self._tgt}]")
        self.resize(420, 340)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Tags (comma-separated):"))
        self._tags_edit = QLineEdit(', '.join(self._existing.get('tags', [])))
        lay.addWidget(self._tags_edit)
        lay.addWidget(QLabel("Notes:"))
        self._notes_edit = QTextEdit()
        self._notes_edit.setPlainText(self._existing.get('notes', ''))
        lay.addWidget(self._notes_edit)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def result(self) -> dict | None:
        tags  = [t.strip() for t in self._tags_edit.text().split(',') if t.strip()]
        notes = self._notes_edit.toPlainText()
        if not tags and not notes:
            return None
        entry = {'tags': tags, 'notes': notes}
        if self._existing.get('groups'):
            entry['groups'] = self._existing['groups']
        return entry


class CreateGroupDialog(QDialog):
    """Create a new named group."""

    def __init__(self, sel_data: 'SelectionData', group_mgr: 'PairSelectionPanel',
                 parent=None):
        super().__init__(parent)
        self.sel_data = sel_data
        self._group_mgr = group_mgr
        self._groups = group_mgr.ui.groups
        self.created = None
        self.setWindowTitle("Create Group")
        self.setFixedSize(320, 130)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Group name:"))
        self._name_edit = QLineEdit()
        self._name_edit.returnPressed.connect(self._ok)
        row.addWidget(self._name_edit)
        lay.addLayout(row)
        self._special_cb = QCheckBox("Create as special group")
        lay.addWidget(self._special_cb)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._name_edit.setFocus()

    def _ok(self):
        name = self._name_edit.text().strip()
        if not name:
            return
        full = (_SPECIAL_PREFIX + name) if self._special_cb.isChecked() else name
        if full in self._groups:
            kind = 'special group' if self._special_cb.isChecked() else 'group'
            QMessageBox.information(self, "Create group",
                                    f"{kind.capitalize()} '{name}' already exists.")
            return
        self._groups.get_group_metadata(full)
        self._groups.changed.emit()
        self.created = full
        self.accept()

    @classmethod
    def show(cls, sel_data: 'SelectionData', group_mgr: 'PairSelectionPanel',
             parent=None) -> str | None:
        """The new group's name, or None when cancelled."""
        dlg = cls(sel_data, group_mgr, parent)
        dlg.exec()
        return dlg.created


class DerivedRuleRow(QWidget):
    """One rule as cascaded combos: subject (pair/neuron), then what of it is tested."""

    def __init__(self, nav: 'AppState', rule: DerivedRule = None, parent=None):
        super().__init__(parent)
        self.nav = nav
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self._subject, self._field = QComboBox(), QComboBox()
        self._name, self._side = QComboBox(), QComboBox()
        self._negate = QCheckBox("not")
        self._subject.addItems(list(dict.fromkeys(DerivedRule.split(k)[0] for k in DerivedRule.KINDS)))
        self._side.addItems(DerivedRule.SIDES)
        self._values = ListPickerButton("is", plural="values", select_all_when_empty=False,
                                        display=group_display)
        self._lo, self._hi = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, v in ((self._lo, 0.0), (self._hi, 50.0)):
            spin.setRange(0.0, 10000.0)
            spin.setDecimals(1)
            spin.setSuffix(' µm')
            spin.setValue(v)
        self._subject.currentTextChanged.connect(self._on_subject_combo)
        self._field.currentTextChanged.connect(self._on_field_combo)
        self._name.currentTextChanged.connect(self._on_name_combo)
        for w in (self._subject, self._field, self._side, self._name, self._negate, self._values, self._lo, self._hi):
            row.addWidget(w)
        row.addWidget(make_button("x", self.deleteLater, width=22))
        self._on_subject_combo(self._subject.currentText())
        if rule is not None:
            subject, field = DerivedRule.split(rule.kind)
            self._subject.setCurrentText(subject)
            self._field.setCurrentText(field)
            self._name.setCurrentText(rule.name)
            self._side.setCurrentText(rule.side)
            self._negate.setChecked(rule.negate)
            if rule.kind == DerivedRule.PAIR_DISTANCE:
                self._lo.setValue(rule.values[0])
                self._hi.setValue(rule.values[1])
            else:
                self._values.set_selected(rule.values)

    @property
    def kind(self) -> str:
        return f"{self._subject.currentText()} {self._field.currentText()}"

    def _on_subject_combo(self, subject: str) -> None:
        self._field.blockSignals(True)
        self._field.clear()
        self._field.addItems([f for s, f in map(DerivedRule.split, DerivedRule.KINDS) if s == subject])
        self._field.blockSignals(False)
        self._side.setVisible(subject == 'neuron')
        self._on_field_combo()

    def _on_field_combo(self, *_) -> None:
        names = {DerivedRule.NEURON_TAG: self.nav.cd.nd.tag_names,
                 DerivedRule.PAIR_SIGNIFICANCE: [r.name for r in self.nav.cd.rule_book.later_sets()],
                 **DerivedRule.NAMED}.get(self.kind, ())
        self._name.blockSignals(True)
        self._name.clear()
        self._name.addItems(list(names))
        self._name.blockSignals(False)
        self._name.setVisible(bool(names))
        ranged = self.kind == DerivedRule.PAIR_DISTANCE
        self._values.setVisible(not ranged)
        self._lo.setVisible(ranged)
        self._hi.setVisible(ranged)
        self._on_name_combo()

    def _on_name_combo(self, *_) -> None:
        groups = self.nav.sd.groups
        items = {DerivedRule.PAIR_TAG: lambda: groups.groups + groups.special_groups(),
                 DerivedRule.PAIR_LOCATION: lambda: ['yes', 'no'],
                 DerivedRule.PAIR_DISTANCE: lambda: [],
                 DerivedRule.PAIR_CONN: lambda: list(self.nav.cd.conf.conn_type_labels),
                 DerivedRule.PAIR_SIGNIFICANCE: lambda: list(DerivedRule.VERDICTS),
                 DerivedRule.NEURON_TAG: lambda: self.nav.cd.nd.tag_labels(self._name.currentText()),
                 DerivedRule.NEURON_GROUP: lambda: self.nav.sd.neuron_groups.groups}[self.kind]
        self._values.set_items(items(), keep_selection=False)

    def rule(self) -> DerivedRule:
        values = ([self._lo.value(), self._hi.value()] if self.kind == DerivedRule.PAIR_DISTANCE
                  else self._values.selected)
        return DerivedRule(self.kind, self._name.currentText() if self._name.isVisibleTo(self) else '',
                           values, self._side.currentText(), self._negate.isChecked())


class DerivedRulesEditor(QWidget):
    """Editable rule rows plus '+ Add rule'; a pair joins when every rule holds."""

    def __init__(self, nav: 'AppState', rules: list = (), parent=None):
        super().__init__(parent)
        self.nav = nav
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel("A pair joins when every rule holds; members follow the tags live."))
        self._rows = QVBoxLayout()
        lay.addLayout(self._rows)
        lay.addWidget(make_button("+ Add rule", self._on_add_rule_btn))
        for rule in rules or [None]:
            self._rows.addWidget(DerivedRuleRow(nav, rule, self))

    def _on_add_rule_btn(self) -> None:
        self._rows.addWidget(DerivedRuleRow(self.nav, None, self))

    def rules(self) -> list:
        """The rows that pick at least one value, as rules."""
        rules = [self._rows.itemAt(i).widget().rule() for i in range(self._rows.count())]
        return [r for r in rules if r.values]


class RulePickerButton(ListPickerButton):
    """ListPickerButton whose selection is a list of DerivedRules, edited as rule rows."""

    def __init__(self, nav: 'AppState', title: str, *args, **kw):
        super().__init__(title, *args, **kw)
        self.nav = nav
        self._selected = []
        self._update_label()

    def set_items(self, items: list, keep_selection: bool = True):
        self._items = list(items)

    def set_selected(self, selected: list):
        self._selected = list(selected)
        self._update_label()

    def _open_dialog(self):
        if self._leader is not None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(self._title)
        dlg.resize(560, 260)
        lay = QVBoxLayout(dlg)
        editor = DerivedRulesEditor(self.nav, self._selected, dlg)
        lay.addWidget(editor)
        lay.addStretch()
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.set_selected(editor.rules())
            self.selection_changed.emit(self._selected)

    def _update_label(self):
        self.setText(' & '.join(map(str, self._selected)) or f"{self._title}: All")
        self.setToolTip(self.text())


class CreateDerivedGroupDialog(QDialog):
    """A group for comparison: the pairs meeting every rule, kept live under the __derived_ prefix."""

    def __init__(self, nav: 'AppState', parent=None):
        super().__init__(parent)
        self.nav = nav
        self.setWindowTitle("Create group for comparison")
        self.resize(560, 260)
        lay = QVBoxLayout(self)
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Group name:"))
        self._name = QLineEdit()
        name_row.addWidget(self._name)
        lay.addLayout(name_row)
        self._editor = DerivedRulesEditor(nav, parent=self)
        lay.addWidget(self._editor)
        lay.addStretch()
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._on_ok_btn)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _on_ok_btn(self) -> None:
        name = self._name.text().strip()
        rules = self._editor.rules()
        groups = self.nav.sd.groups
        full = DERIVED_PREFIX + name
        problem = ("Name is empty." if not name else "No rule picked." if not rules
                   else "Name is taken." if full in groups.registry else '')
        if problem:
            QMessageBox.information(self, "Create group for comparison", problem)
            return
        groups.get_group_metadata(full).rules = rules
        groups.dirty = True
        groups.save()
        groups.changed.emit()
        self.accept()


def pair_scope_fields(nav: 'AppState') -> list:
    """Segment / session / conn type / group: the scope of a per-pair compute."""
    cd = nav.cd
    return [ScopeField('seg', "Segments", "segments", lambda: sorted(cd.available_segments()),
                       select_all_when_empty=False, all_option=True),
            ScopeField('sess', "Sessions", "sessions", lambda: sorted({str(k.session) for k in cd.ptr}),
                       select_all_when_empty=False, all_option=True),
            ScopeField('ct', "Conn type", "types", lambda: list(cd.conf.conn_type_labels),
                       select_all_when_empty=False, all_option=True),
            ScopeField('grp', "Groups", "groups", nav.sd.groups.pickable_groups,
                       select_all_when_empty=False, all_option=True, display=group_display)]


def pair_scope_jobs(nav: 'AppState', sel: dict) -> tuple:
    """``([(ptr_key, segment, pairs)], [(session, why)])`` for a pair_scope_fields selection."""
    return nav.sd.scope_jobs(**pair_scope_kwargs(nav, sel))


def pair_scope_kwargs(nav: 'AppState', sel: dict) -> dict:
    """``SelectionDataset.scope_jobs`` arguments for a pair_scope_fields selection."""
    # every group means every screened pair, ungrouped ones included
    groups = [None] if set(sel['grp']) >= set(nav.sd.groups.groups) else sel['grp']
    return dict(sessions=sel['sess'], type_labels=sel['ct'], segments=sel['seg'], groups=groups)


class OnOffPage(QWidget):
    """On/off hotkey and the pairs each verdict holds, shown like any other group."""

    def __init__(self, nav, gname: str, parent=None):
        super().__init__(parent)
        self.nav = nav
        self._gname = gname
        self._want_on = gname == SegmentGroups.ON
        lay = QVBoxLayout(self)
        lay.setSpacing(6)
        lay.addWidget(QLabel(
            f"Pairs the swept rules put '{gname}', hand-set tags winning. The hotkey tags the "
            f"current pair '{gname}' in the current segment; pressing again clears it."))
        lay.addLayout(self._hotkey_row())
        lay.addWidget(self._pairs_box(), stretch=1)

    def _pairs_box(self) -> QWidget:
        """Session tabs of pairs, as every group shows them; a tab fills only when first opened."""
        nav = self.nav
        by_sess: dict = {}
        for k, ptr in nav.cd.ptr.items():
            by_sess.setdefault(str(k.session), []).append((k, ptr.pair_set))
        sessions = sorted(by_sess)
        tabs = QTabWidget()
        tabs.setTabPosition(QTabWidget.TabPosition.North)
        for sess in sessions:
            tabs.addTab(QListWidget(), sess)
        built: set = set()

        def fill(i: int):
            if i < 0 or i in built:
                return
            built.add(i)
            lst = tabs.widget(i)
            members = nav.sd.rule_members(sessions[i], by_sess[sessions[i]], self._want_on)
            for seg, pairs in members.items():
                head = QListWidgetItem(seg)
                head.setFlags(Qt.ItemFlag.NoItemFlags)
                f = head.font(); f.setBold(True); head.setFont(f)
                lst.addItem(head)
                for ref, tgt in pairs:
                    lst.addItem(f"[{ref} {tgt}]")
            if lst.count() == 0:
                lst.addItem("(no pairs in this group)")

        tabs.currentChanged.connect(fill)
        cur = nav.current_session_str
        tabs.setCurrentIndex(sessions.index(cur) if cur in sessions else 0)
        fill(tabs.currentIndex())
        return ManageGroupsDialog._labelled_box("Pairs in group:", tabs)

    def _hotkey_row(self) -> QHBoxLayout:
        sg = self.nav.sd.seg_groups
        meta = sg.get_group_metadata(self._gname)
        edit = QLineEdit(meta.hotkey)
        edit.setMaximumWidth(60)
        set_btn = QPushButton("Set")

        def apply():
            try:
                key = sg.valid_hotkey(edit.text())
                clash = key and self.nav.sd.groups.group_for_hotkey(key)
                if clash:
                    raise ValueError(
                        f"'{key}' already tags '{clash}'; a segment tag would shadow it.")
                sg.set_group_hotkey(self._gname, key)
                sg.dirty = True
            except ValueError as exc:
                QMessageBox.warning(self, "Hotkey", str(exc))
                edit.setText(sg.get_group_metadata(self._gname).hotkey)

        set_btn.clicked.connect(apply)
        row = QHBoxLayout()
        row.addWidget(QLabel("Hotkey (0-9/a-z):"))
        row.addWidget(edit)
        row.addWidget(set_btn)
        row.addStretch()
        return row


class ExtendSaveDialog(QDialog):
    """Name an extend and pick the pairs it is computed and stored for."""

    def __init__(self, nav: 'AppState', window_ms: float, bin_ms: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Save extend CCG")
        lay = QVBoxLayout(self)
        self.name = nav.cd.extend_name(window_ms, bin_ms)
        lay.addWidget(QLabel(f"Name: <b>{self.name}</b>"))
        lay.addWidget(QLabel(f"Window {window_ms:g} ms, bin {bin_ms:g} ms. "
                             "Only the picked pairs are computed; saving again adds more."))
        self.scope = ScopePicker(pair_scope_fields(nav))
        self.scope.set_selected({'seg': nav.visible_segments(), 'sess': [nav.current_session_str]})
        lay.addWidget(self.scope)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    @classmethod
    def run(cls, nav: 'AppState', window_ms: float, bin_ms: float, parent=None) -> int | None:
        """Queue the picked scope; the number of units queued, or None when cancelled."""
        dlg = cls(nav, window_ms, bin_ms, parent)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        jobs, skipped = pair_scope_jobs(nav, dlg.scope.selected)
        return nav.root.custom_mgr.queue_extend(dlg.name, jobs, window_ms, bin_ms, skipped)


def gray_out_page(nav: 'AppState') -> QWidget:
    """The boxes deciding which pairs gray out; a pair stays clear only when every checked one keeps it."""
    book = nav.cd.rule_book
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.addWidget(QLabel("Gray out pairs unless every checked box keeps them."))
    checks = {name: QCheckBox(name) for name in RuleBook.GRAY_BOXES}
    rules = RulePickerButton(nav, "keep pairs where")
    rules.set_selected(list(book.gray_rules))

    def write(*_):
        nav.cd.rule_book = replace(nav.cd.rule_book, gray_rules=tuple(rules.selected),
                                       gray_boxes=tuple(n for n, c in checks.items() if c.isChecked()))
        nav.root.neuron_network.on_gray_changed()

    for name, check in checks.items():
        check.setChecked(name in book.gray_boxes)
        check.toggled.connect(write)
        lay.addLayout(widget_row(check, rules) if name == 'rules' else widget_row(check))
    rules.selection_changed.connect(write)
    lay.addStretch()
    return page


def on_page(nav: 'AppState') -> QWidget:
    """Which later sets make a pair on, joined by AND or OR; nothing is recomputed until Apply."""
    book = nav.cd.rule_book
    page = QWidget()
    lay = QVBoxLayout(page)
    hint = QLabel("A pair is on when the checked rule sets pass it: all of them (AND) or any (OR). "
                  "Segment chips and connection strength (off pairs → 0) read the last Apply.")
    hint.setWordWrap(True)
    lay.addWidget(hint)
    c = nav.cd.conf
    screen = QCheckBox(f"Default screening: lowres corrected p ≤ {c.alpha:g} within "
                       f"{c.min_lag * 1e3:g}–{c.max_lag * 1e3:g} ms — always ANDed with the sets below")
    screen.setChecked(True)
    screen.setEnabled(False)
    lay.addWidget(screen)
    checks = {r.name: QCheckBox(r.name) for r in book.later_sets()}
    for name, check in checks.items():
        check.setChecked(not book.on_sets or name in book.on_sets)
        lay.addWidget(check)
    mode = QPushButton(book.on_mode.upper())
    mode.clicked.connect(lambda: mode.setText('OR' if mode.text() == 'AND' else 'AND'))
    status = QLabel()

    def apply():
        picked = tuple(n for n, c in checks.items() if c.isChecked())
        if not picked:
            status.setText("Check at least one rule set.")
            return
        nav.cd.rule_book = replace(nav.cd.rule_book, on_mode=mode.text().lower(),
                                   on_sets=() if len(picked) == len(checks) else picked)   # () follows new sets
        nav.sd.apply_on()
        nav.chip_colors_changed.emit()
        nav.root.pairs_view.pair_selection.refresh_lists()
        status.setText(f"Applied: {f' {mode.text()} '.join(picked)}")

    lay.addLayout(widget_row("combine:", mode, make_button("Apply", apply), status))
    lay.addStretch()
    return page


class SignificanceRulesPanel(QWidget):
    """Defaults, then one page per rule set (in run order) holding its ordered rules, plus the sweep that assigns tags."""

    _CHOICES = {'mode': ConnectionStrength.SPIKE_COUNT_MODES,
                'correction': ConnectionStrength.P_CORRECTIONS,
                'tail_source': ConnectionStrength.TAIL_SOURCES,
                'direction': tuple(ConnectionStrength.P_DIRECTIONS),
                'roi_stat': tuple(ConnectionStrength.STATS), 'baseline_stat': tuple(ConnectionStrength.STATS)}
    _HINTS = {'correction': {'none': '', 'bonferroni': 'p × number of bins in each CCG',
                             'fdr_bh': 'Benjamini–Hochberg across the bins of each CCG'},
              'direction': {'above baseline': 'peaks: p of the CCG exceeding its baseline (excitation)',
                            'below baseline': 'troughs: p of the CCG falling under its baseline (inhibition)'},
              'roi_stat': {'max': 'the largest ROI bin', 'min': 'the deepest ROI bin', 'avg': 'the mean over the ROI bins',
                           'var': 'the variance across the ROI bins'},
              'baseline_stat': {'max': 'the largest tail bin', 'min': 'the lowest tail bin',
                                'avg': 'the mean over the tail bins', 'var': 'the variance across the tail bins'},
              'tail_source': {'bins': "the CCG's own tail bins",
                              'conv': 'the hollow-convolution fit (tail rules read it over the tail bins)'}}
    _NEIGHBOR_ALPHA = 0.1   # neighbour cut offered when the condition is switched on
    _DEFAULTS = ('alpha', 'min_lag', 'max_lag', 'min_spkcount',
                 'spkcount_scope', 'multiple_correction')   # CCGConfig option rows on the Defaults page
    _BASELINE = ('conv_window',)   # the convolution baseline the run computes
    _ATTR = {'spkcount_scope': 'spkcnt_scope'}   # init param -> the attribute it sets

    def __init__(self, nav: 'AppState', parent=None):
        super().__init__(parent)
        self.nav = nav
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._assign = self._assign_page()
        self._side = None
        self._clip = ()   # SignificanceRules last copied
        self._rebuild()

    def _rebuild(self, current: str = None, rule_row: int = 0) -> None:
        """Relist Defaults and the rule sets, the assign page carried over to the new sidebar."""
        if self._side is not None:
            self._side.stack.removeWidget(self._assign)
            self._side.deleteLater()
        self._resolutions = self.nav.cd.complete_resolutions()
        self._side = SideNavPanel(min_width=100, nav_width=150)
        self._side.add_page("Defaults", self._defaults_page())
        book = self.nav.cd.rule_book
        initial, later = [r.name for r in book.initial_sets()], [r.name for r in book.later_sets()]
        rows = [None, *initial, None, *later]   # Defaults, initial sets, the sash, later sets
        rule_navs = {name: self._set_page(name) for name in initial}
        self._side.add_divider()
        rule_navs |= {name: self._set_page(name) for name in later}
        self._side.add_action_row("+ New rule set", self._on_new_set_btn)
        self._copy_menu(self._side.nav_list, lambda row: (rows[row], None) if row < len(rows) and rows[row] else None)
        self._side.add_divider()
        self._side.add_page("Assign tags", self._assign)
        self._side.setCurrentIndex(rows.index(current) if current in rule_navs else 0)
        if current in rule_navs:
            rule_navs[current].setCurrentIndex(rule_row)
        self._lay.addWidget(self._side, stretch=1)

    # -- defaults ------------------------------------------------------------

    def _defaults_page(self) -> QWidget:
        """The significance parameters every 'follow default' reads, edited as the project config's own option rows."""
        conf = self.nav.cd.conf
        opts = ConfigOptionsWidget(CCGConfig, "Significance", names=self._DEFAULTS)
        base = ConfigOptionsWidget(CCGConfig, "Baseline", names=self._BASELINE)
        for w, names in ((opts, self._DEFAULTS), (base, self._BASELINE)):
            for name in names:
                w.set_value(name, getattr(conf, self._ATTR.get(name, name)))
        tail = RangeListWidget("Baseline", conf.tail_intervals)
        base.add_row("interval (tail)", tail)
        note = QLabel("convolution: the run's null and p values; a new window takes a rerun.\n"
                      "jitter: per pair from the jitter panel, not part of the run.")
        note.setStyleSheet("color: #888;")
        base.layout().addWidget(note)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addWidget(opts)
        lay.addWidget(base)
        lay.addLayout(widget_row(make_button("Apply", lambda: self._on_defaults_apply_btn((opts, base), tail))))
        lay.addStretch()
        return page

    def _on_defaults_apply_btn(self, widgets: tuple, tail: RangeListWidget) -> None:
        conf = self.nav.cd.conf
        for name, value in (kv for w in widgets for kv in w.values().items()):
            setattr(conf, self._ATTR.get(name, name), value)
        conf.tail_intervals = tail.intervals
        self._write(self.nav.cd.rule_book)   # saves the config with the rule sets
        self._rebuild()

    def _follow_text(self, label: str, intervals) -> str:
        span = ', '.join(f"{'' if a is None else f'{a * 1e3:g}'}–{'' if b is None else f'{b * 1e3:g}'}"
                         for a, b in intervals)
        return f"{label}: follow default ({span} ms)"

    # -- rule sets -----------------------------------------------------------

    def _set_page(self, name: str) -> SideNavPanel:
        """Scope and the selected rule's order/delete buttons above the set's rule list."""
        rule_set = self.nav.cd.rule_book.set(name)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addWidget(QLabel("Pairs in this scope must pass every rule; each set judges its pairs on its own, "
                             "whatever other sets decide. Empty fields mean every pair."))
        fields = pair_scope_fields(self.nav)[1:3] + ([] if rule_set.initial else [   # pair tags derive from the screen
            ScopeField('rules', "Pairs", "rules", lambda: [], picker=partial(RulePickerButton, self.nav))])
        scope = ScopePicker(fields)
        scope.set_selected({'sess': list(rule_set.sessions) or [ALL_OPTION],
                            'ct': list(rule_set.conn_types) or [ALL_OPTION],
                            **({} if rule_set.initial else {'rules': list(rule_set.rules)})})
        scope.selection_changed.connect(lambda: self._set_scope(name, scope))
        lay.addWidget(scope)
        if not rule_set.initial:   # initial sets build the pointers; they tag no pair
            swatch = ColorLabelButton(rule_set.color or '#888888', "pass tag colour", title=f"Colour for {name}")
            swatch.color_changed.connect(lambda c: self._set_tag(name, color=c))
            shown = QCheckBox("show tag on pairs")
            shown.setChecked(rule_set.shown)
            shown.toggled.connect(lambda on: self._set_tag(name, shown=on))
            lay.addLayout(widget_row(swatch, shown))
        rules = SideNavPanel(min_width=100, nav_width=170)
        lay.addLayout(widget_row(*move_buttons(lambda step: self._on_rule_step(name, rules, step)),
                                 make_button("Delete", lambda: self._on_rule_step(name, rules, None))))
        for i, title in enumerate(rule_set.tests.titles().values()):
            rules.add_page(title, self._rule_page(name, i))
        rules.add_action_row("+ Add rule", lambda: self._on_add_rule_row(name, rules))
        n = len(rule_set.tests.rules)
        self._copy_menu(rules.nav_list, lambda row: (name, row) if row < n else None)
        lay.addWidget(rules, stretch=1)
        if not rule_set.initial:
            admit = QHBoxLayout()
            admit.addStretch()
            admit.addWidget(make_button("Clear tag", lambda: self._on_clear_tag_btn(name)))
            admit.addWidget(make_button("Admit all tagged pairs to Selected", lambda: self._on_admit_btn(name)))
            admit.addWidget(make_button("Save tag as group", lambda: self._on_group_btn(name)))
            lay.addLayout(admit)
        self._side.add_page(f"{name}  · initial" if rule_set.initial else name, page)
        return rules

    def _write(self, book: RuleBook, current: str = None, rule_row: int = 0) -> None:
        self.nav.cd.rule_book = book
        self.nav.chip_colors_changed.emit()
        if current is not None:
            self._rebuild(current, rule_row)

    def _set_scope(self, name: str, scope: ScopePicker) -> None:
        pick = {k: [v for v in p.selected if v != ALL_OPTION] for k, p in scope.pickers.items()}
        book = self.nav.cd.rule_book
        self._write(book.with_set(replace(book.set(name), sessions=tuple(pick['sess']),
                                          conn_types=tuple(pick['ct']), rules=tuple(pick.get('rules', ())))))

    def _on_new_set_btn(self) -> None:
        book = self.nav.cd.rule_book
        name = prompt_name(self, "New rule set", "Name:")
        if name and name not in [r.name for r in book.sets]:
            self._write(book.with_set(RuleSet(name)), name)

    def _set_tag(self, name: str, **tag) -> None:
        book = self.nav.cd.rule_book
        self._write(book.with_set(replace(book.set(name), **tag)))
        self.nav.root.pairs_view.pair_selection.refresh_lists()

    def _on_admit_btn(self, name: str) -> None:
        self.nav.root.pairs_view.pair_selection.admit_rule_set(name)

    def _on_clear_tag_btn(self, name: str) -> None:
        if QMessageBox.question(self, "Clear tag", f"Drop every stored verdict of '{name}'? "
                                "Assign tags rebuilds them.") != QMessageBox.StandardButton.Yes:
            return
        self.nav.sd.clear_rule_set(name)
        self.nav.root.pairs_view.pair_selection.refresh_lists()

    def _on_group_btn(self, name: str) -> None:
        self.nav.root.pairs_view.pair_selection.group_rule_set(name, self)

    def _on_initial_action(self, name: str, initial: bool) -> None:
        """An initial set drops its pair-rule scope: pair tags come from the pointers it builds."""
        book = self.nav.cd.rule_book
        rule_set = book.set(name)
        self._write(book.with_set(replace(rule_set, initial=initial, rules=() if initial else rule_set.rules)), name)

    def _rename(self, name: str) -> None:
        book, groups = self.nav.cd.rule_book, self.nav.sd.groups
        new = prompt_name(self, "Rename rule set", "Name:", name)
        if new is None or new == name:
            return
        if new in [r.name for r in book.sets]:
            QMessageBox.information(self, "Rename rule set", f"Rule set '{new}' already exists.")
            return
        for g in groups.derived_groups():   # derived tags testing this set follow the new name
            meta = groups.get_group_metadata(g)
            meta.rules = [r.set_renamed(name, new) for r in meta.rules]
        groups.dirty = True
        groups.save()
        self._write(book.renamed(name, new), new)

    def _rename_rule(self, name: str, i: int) -> None:
        """Title one rule; its test stays recorded, and a blank title shows the test again."""
        tests = self.nav.cd.rule_book.set(name).tests
        titles = list(tests.titles().values())
        new, ok = QInputDialog.getText(self, "Rename rule", f"Name ({tests.rules[i].test}; blank = test name):",
                                       text=tests.rules[i].name)
        if not ok or new.strip() == tests.rules[i].name:
            return
        if new.strip() in titles[:i] + titles[i + 1:]:
            QMessageBox.information(self, "Rename rule", f"'{new.strip()}' already names a rule in '{name}'.")
            return
        self._edit_rules(name, lambda rs: rs[:i] + [replace(rs[i], name=new.strip())] + rs[i + 1:], i)

    def _remove(self, name: str) -> None:
        if QMessageBox.question(self, "Remove rule set",
                                f"Remove rule set '{name}' and its rules?") != QMessageBox.StandardButton.Yes:
            return
        self._write(self.nav.cd.rule_book.without(name))
        self._rebuild()

    def _copy_menu(self, nav_list: QListWidget, target) -> None:
        """Right-click menu on a sidebar; target(row) is (set, rule index or None for the whole set)."""
        nav_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        nav_list.customContextMenuRequested.connect(lambda pos: self._on_rules_ctx_menu(nav_list, target, pos))

    def _on_rules_ctx_menu(self, nav_list: QListWidget, target, pos) -> None:
        row = nav_list.indexAt(pos).row()
        hit = target(row) if row >= 0 else None
        if hit is None:
            return
        name, i = hit
        tests = self.nav.cd.rule_book.set(name).tests
        menu = QMenu(nav_list)
        if i is None:
            menu.addAction(f"Copy rules of '{name}'", lambda: setattr(self, '_clip', tests.rules))
            paste = menu.addAction(f"Paste rules into '{name}'",
                                   lambda: self._edit_rules(name, lambda rs: list(self._clip), 0))
            menu.addSeparator()
            for text, step in zip(("Move to top", "Move up", "Move down", "Move to bottom"), (s for _t, s in MOVE_STEPS)):
                menu.addAction(text, lambda st=step: self._write(self.nav.cd.rule_book.moved(name, st), name))
            menu.addSeparator()
            initial = self.nav.cd.rule_book.set(name).initial
            menu.addAction("Unmark initial" if initial else "Mark as initial (builds the pointers)",
                           lambda: self._on_initial_action(name, not initial))
            menu.addAction(f"Rename rule set '{name}'…", lambda: self._rename(name))
            menu.addAction(f"Remove rule set '{name}'", lambda: self._remove(name))
        else:
            label = list(tests.titles().values())[i]
            menu.addAction(f"Rename {label}…", lambda: self._rename_rule(name, i))
            menu.addAction(f"Copy {label}", lambda: setattr(self, '_clip', (tests.rules[i],)))
            paste = menu.addAction(f"Paste below {label}",
                                   lambda: self._edit_rules(name, lambda rs: rs[:i + 1] + list(self._clip) + rs[i + 1:], i + 1))
        paste.setEnabled(bool(self._clip))
        menu.exec(nav_list.mapToGlobal(pos))

    # -- rules ---------------------------------------------------------------

    def _edit_rules(self, name: str, change, rule_row: int = None) -> None:
        """Write *change* (list of rules -> list of rules) to one set; a row to show also relists the pages."""
        book = self.nav.cd.rule_book
        rule_set = book.set(name)
        rules = tuple(change(list(rule_set.tests.rules)))
        self._write(book.with_set(replace(rule_set, tests=Rules(rules))),
                    None if rule_row is None else name, min(max(rule_row or 0, 0), max(len(rules) - 1, 0)))

    def _on_rule_step(self, name: str, rules: SideNavPanel, step: int | None) -> None:
        """Shift the selected rule *step* places, or delete it when *step* is None."""
        i = rules.nav_list.currentRow()
        if not 0 <= i < len(self.nav.cd.rule_book.set(name).tests.rules):   # nothing selected yet
            return
        if step is None:
            self._edit_rules(name, lambda rs: rs[:i] + rs[i + 1:], i - 1)
        else:
            self._edit_rules(name, lambda rs: moved(rs, i, step), i + step)

    def _on_add_rule_row(self, name: str, rules: SideNavPanel) -> None:
        menu = QMenu(rules.nav_list)
        for test in RULE_TESTS:
            menu.addAction(test, lambda t=test: self._edit_rules(
                name, lambda rs: rs + [SignificanceRule(t, self._resolutions[0])], 10**6))
        menu.exec(QCursor.pos())

    def _rule_page(self, name: str, i: int) -> QWidget:
        """Enable, resolution, cutoff, and the rule's own arguments, read straight off the registry."""
        rule = self.nav.cd.rule_book.set(name).tests.rules[i]
        _fn, targ, default, below, extra = ConnectionStrength.RULE_TESTS[rule.test]
        args = rule.args
        put = lambda new: (lambda rs: rs[:i] + [new(rs[i])] + rs[i + 1:])
        set_arg = lambda arg, value: self._edit_rules(name, put(lambda r: r.with_args(**{arg: value})))
        page = QWidget()
        lay = QVBoxLayout(page)
        on = QCheckBox("enabled")
        on.setChecked(rule.enabled)
        on.toggled.connect(lambda v: self._edit_rules(name, put(lambda r: replace(r, enabled=v))))
        res = QComboBox()
        res.addItems(list(dict.fromkeys(self._resolutions + [rule.resolution])))
        res.setCurrentText(rule.resolution)
        res.currentTextChanged.connect(lambda v: self._edit_rules(name, put(lambda r: replace(r, resolution=v)), i))
        initial = self.nav.cd.rule_book.set(name).initial   # the screen runs at the computed resolution
        lay.addLayout(widget_row(QLabel(f"<b>{rule.test}</b>"), on, *(() if initial else ("resolution:", res))))

        def row(label: str, widget: QWidget, *more):
            lay.addLayout(widget_row(label, widget, *more))

        thr = QDoubleSpinBox()
        thr.setRange(-1e6, 1e6)
        thr.setDecimals(4)
        # rule_test takes the cutoff as 'threshold'; targ is only the registry's label for it
        thr.setValue(float(args.get('threshold', default)))
        thr.valueChanged.connect(lambda v: set_arg('threshold', v))
        bound = 'max' if below else 'min'
        flipped = args.get('bound', bound) != bound
        side = lambda inv: f"{targ} ({'pass ≤' if below != inv else 'pass ≥'}):"
        side_label = QLabel(side(flipped))
        inverse = QCheckBox("inverse")
        inverse.setChecked(flipped)
        inverse.toggled.connect(lambda v: side_label.setText(side(v)))
        inverse.toggled.connect(lambda v: set_arg('bound', ('min' if below else 'max') if v else bound))
        row(side_label, thr, inverse)

        for arg, adef in extra.items():
            if arg in ('tail', 'roi'):
                conf = self.nav.cd.conf
                label, default = (("Baseline", conf.tail_intervals) if arg == 'tail'
                                  else ("ROI", ConnectionStrength.default_roi(rule.test, conf)))
                own = args.get(arg)
                follow = QCheckBox(self._follow_text(label, default))
                follow.setChecked(own is None)
                ranges = RangeListWidget(label, own or default)
                ranges.setEnabled(own is not None)
                follow.toggled.connect(ranges.setDisabled)
                write = lambda *_, a=arg, f=follow, r=ranges: set_arg(
                    a, None if f.isChecked() else r.intervals)
                follow.toggled.connect(write)
                ranges.changed.connect(write)
                lay.addWidget(follow)
                lay.addWidget(ranges)
            elif arg == 'neighbor_alpha':
                lay.addWidget(self._neighbor_box(args, set_arg))
            elif arg == 'neighbors':
                continue   # edited inside the neighbour box
            elif arg in self._CHOICES:
                combo = QComboBox()
                combo.addItems(self._CHOICES[arg])
                combo.setCurrentText(str(args.get(arg, adef)))
                combo.currentTextChanged.connect(lambda v, a=arg: set_arg(a, v))
                hint = QLabel()
                hint.setStyleSheet("color: #888;")
                if arg in self._HINTS:
                    combo.currentTextChanged.connect(lambda v, h=hint, a=arg: h.setText(self._HINTS[a][v]))
                    hint.setText(self._HINTS[arg][combo.currentText()])
                row(f"{arg}:", combo, hint)
            else:
                box = QDoubleSpinBox()
                box.setRange(0.0, 1e6)
                box.setDecimals(3)
                box.setValue(float(args.get(arg, adef)))
                box.valueChanged.connect(lambda v, a=arg: set_arg(a, v))
                row(f"{arg}:", box)
        lay.addStretch()
        return page

    def _neighbor_box(self, args: dict, set_arg) -> QGroupBox:
        """p_value's neighbour condition: off when neighbor_alpha is None."""
        box = QGroupBox("Set alpha for neighboring bins")
        box.setCheckable(True)
        box.setChecked(args.get('neighbor_alpha') is not None)
        alpha = QDoubleSpinBox()
        alpha.setRange(0.0001, 1.0)
        alpha.setDecimals(4)
        alpha.setSingleStep(0.01)
        alpha.setValue(args.get('neighbor_alpha') or self._NEIGHBOR_ALPHA)
        count = QSpinBox()
        count.setRange(1, 2)
        count.setValue(int(args.get('neighbors', 1)))
        hint = QLabel()
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888;")
        show = lambda: hint.setText(
            f"A bin in the ROI counts as significant only if at least {count.value()} of its 2 adjacent bins "
            f"also have corrected p ≤ {alpha.value():g}; isolated one-bin dips are ignored.")
        show()
        alpha.valueChanged.connect(show)
        count.valueChanged.connect(show)
        box.toggled.connect(lambda on: set_arg('neighbor_alpha', alpha.value() if on else None))
        alpha.valueChanged.connect(lambda v: box.isChecked() and set_arg('neighbor_alpha', v))
        count.valueChanged.connect(lambda v: set_arg('neighbors', v))
        lay = QVBoxLayout(box)
        lay.addLayout(widget_row("neighbor alpha:", alpha, "adjacent bins needed:", count))
        lay.addWidget(hint)
        return box

    # -- assign tags ---------------------------------------------------------

    def _assign_page(self) -> QWidget:
        nav = self.nav
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addWidget(QLabel("Sweep the enabled rules over this scope; results land live."))
        self._scope = ScopePicker(pair_scope_fields(nav) + [
            ScopeField('sets', "Rule sets", "rule sets", lambda: [r.name for r in nav.cd.rule_book.later_sets()],
                       select_all_when_empty=False, all_option=True)])
        self._scope.set_selected({'seg': nav.visible_segments(), 'sess': [nav.current_session_str]})
        lay.addWidget(self._scope)
        run = QPushButton("Run rules")
        run.clicked.connect(self._on_run_btn)
        r = QHBoxLayout()
        r.addWidget(run)
        r.addStretch()
        lay.addLayout(r)
        self._running = QLabel("Running…")
        self._running.setStyleSheet("color: #C08000;")
        lay.addWidget(self._running)
        self._status = QLabel("")
        self._status.setStyleSheet("color: #888;")
        lay.addWidget(self._status)
        lay.addStretch()
        # the task queue has no signal: poll it while the dialog is open
        self._busy_timer = QTimer(self, interval=500, timeout=self._sync_running)
        self._busy_timer.start()
        self._sync_running()
        return page

    def _sync_running(self):
        runner = self.nav.root.custom_mgr.worker._runner
        self._running.setVisible(runner.is_running() or runner.pending_count() > 0)

    def _on_run_btn(self):
        nav = self.nav
        sel = self._scope.selected
        if not any(r.tests.enabled for r in nav.cd.rule_book.later_sets() if r.name in sel['sets']):
            QMessageBox.warning(self, "Custom CCG tags", "No rule is enabled in the picked rule sets.")
            return
        jobs, skipped = nav.sd.rule_sweep_jobs(sel['sets'], **pair_scope_kwargs(nav, sel))
        self._jobs_per_sess = Counter(str(k.session) for k, *_ in jobs)
        n = nav.root.custom_mgr.queue_rule_sweeps(jobs, skipped, on_done=self._on_sweep_done,
                                          on_progress=self._on_sweep_progress)
        self._status.setText(f"Queued {n} sweep(s) over {len(self._jobs_per_sess)} session(s)…")

    def _on_sweep_progress(self, rows: list):
        seen = Counter(sess for sess, *_ in rows)
        done = sum(seen[s] >= n for s, n in self._jobs_per_sess.items())
        self._status.setText(f"{done}/{len(self._jobs_per_sess)} sessions tagged")

    def _on_sweep_done(self, failed: list):
        n = len(self._jobs_per_sess)
        self._status.setText(f"{n}/{n} sessions tagged{f', {len(failed)} failed' if failed else ''}.")
        self.nav.root.pairs_view.pair_selection.refresh_lists()   # the pass tags on pair rows

    @classmethod
    def kept_by(cls, nav: 'AppState', owner) -> 'SignificanceRulesPanel':
        """One panel per window, outliving any dialog showing it: a sweep reports back to it later."""
        panel = getattr(owner, '_significance_panel', None)
        if panel is None:
            panel = owner._significance_panel = cls(nav)
        return panel


class ManageGroupsDialog(ExplicitCloseDialog):
    """Rename, set hotkey, edit notes, and delete groups.

    Top-tab layout: regular groups alphabetically, "Special" last.
    All edits autosaved (notes to disk) on tab switch and close.
    """

    PAIR, NEURON = 'pair', 'neuron'

    def __init__(self, sel_data: 'SelectionData', group_mgr: 'PairSelectionPanel',
                 pairs_by_conn_type_fn=None, parent=None, kind: str = PAIR):
        super().__init__(parent)
        self.kind = kind
        self.sel_data = sel_data
        self._group_mgr = group_mgr
        self._groups = group_mgr.ui.groups
        self._pairs_by_ct = pairs_by_conn_type_fn
        self._notes_widgets: dict[str, QPlainTextEdit] = {}
        self._neuron_groups_page = None
        self.setWindowTitle(f"Manage {kind.capitalize()} Groups")
        self.resize(820 if kind == self.PAIR else 600, 560)   # pair: two sidebars deep
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        gr = self._groups
        app = gr.ui
        gr_seg = app.sd.seg_groups
        nav = SideNavPanel(min_width=100, nav_width=160)

        if self.kind == self.NEURON:
            self._neuron_groups_page = GroupManagerPage(
                app.root.neuron_groups, member_label=lambda m: f"neuron {m[0]}",
                session_of=lambda: app.current_session_str, parent=self)
            nav.add_page("Neuron Groups", self._neuron_groups_page)
            nav.add_page("Neuron Tags",
                         NeuronTagPage(app.root.neuron_tags, app, parent=self))
            nav.add_page("Assign Tags",
                         NeuronTagsPanel(app.root.neuron_tags, app, parent=self))
        else:
            for gname in gr_seg.segment_tags():
                nav.add_page(gname, OnOffPage(app, gname, parent=self))
            nav.add_divider()
            for gname in gr.groups:
                nav.add_page(gname, self._make_group_tab(gname, is_special=False))
            special = gr.special_groups()
            if special:
                sp_tabs = QTabWidget()
                sp_tabs.setTabPosition(QTabWidget.TabPosition.North)
                for gname in special:
                    display = gr.get_group_metadata(gname).display_name
                    sp_tabs.addTab(self._make_group_tab(gname, is_special=True), display)
                sp_tabs.currentChanged.connect(self._autosave_notes)
                nav.add_page("Special", sp_tabs)
            derived = gr.derived_groups()
            if derived:
                d_tabs = QTabWidget()
                for gname in derived:
                    d_tabs.addTab(self._make_derived_tab(gname), group_display(gname)[1])
                nav.add_page("Derived", d_tabs)

        nav.currentChanged.connect(self._autosave_notes)
        if self.kind == self.PAIR:
            significance = SignificanceRulesPanel.kept_by(app, self.parentWidget())
            self.finished.connect(lambda _r: significance.setParent(None))   # the panel outlives this dialog
            outer = SideNavPanel(min_width=90, nav_width=110)
            outer.add_page("groups", nav)
            outer.add_page("significance", significance)
            outer.add_page("gray out", gray_out_page(app))
            outer.add_page("on", on_page(app))
            lay.addWidget(outer, stretch=1)
        else:
            lay.addWidget(nav, stretch=1)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self._autosave_and_close)
        lay.addWidget(close_btn)

    def _apply_group_change(self, what: str, change) -> None:
        """Save notes, run one group mutation, then refresh every view of it."""
        groups = self._groups
        try:
            self._autosave_notes()
            change()
        except ValueError as exc:
            QMessageBox.warning(self, what, str(exc))
            return
        groups.changed.emit()
        groups.ui.refresh_lists()
        self._rebuild()

    def _make_group_tab(self, gname: str, is_special: bool) -> QWidget:
        display = self._groups.get_group_metadata(gname).display_name

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(6)
        layout.addLayout(self._name_row(gname, is_special, display))
        if not is_special:
            layout.addLayout(self._hotkey_row(gname))
        layout.addWidget(self._notes_and_pairs(gname), stretch=1)
        layout.addLayout(self._group_button_row(gname, is_special, display))
        return tab

    def _make_derived_tab(self, gname: str) -> QWidget:
        """A derived group's editable rules and its live members; it has no hand tags to edit."""
        groups = self._groups
        meta = groups.get_group_metadata(gname)
        tab = QWidget()
        layout = QVBoxLayout(tab)
        editor = DerivedRulesEditor(groups.ui, meta.rules, tab)
        layout.addWidget(editor)
        layout.addWidget(self._labelled_box("Pairs in group:", self._session_pair_tabs(gname)),
                         stretch=1)

        def apply_rules():
            rules = editor.rules()
            if not rules:
                raise ValueError("No rule picked.")
            meta.rules = rules
            groups.dirty = True
            groups.save()

        buttons = QHBoxLayout()
        buttons.addWidget(make_button("Apply rules", lambda: self._apply_group_change("Rules", apply_rules)))
        buttons.addWidget(make_button(f"Delete group '{group_display(gname)[1]}'",
                                      lambda: self._delete_group(gname)))
        buttons.addStretch()
        layout.addLayout(buttons)
        return tab

    def _name_row(self, gname: str, is_special: bool, display: str) -> QHBoxLayout:
        name_edit = QLineEdit(display)
        rename_btn = QPushButton("Rename")

        def rename():
            new_name = name_edit.text().strip()
            if is_special:
                new_name = _SPECIAL_PREFIX + new_name
            self._apply_group_change(
                "Rename", lambda: self._groups.rename_group(gname, new_name))

        rename_btn.clicked.connect(rename)
        row = QHBoxLayout()
        row.addWidget(QLabel("Group name:"))
        row.addWidget(name_edit, stretch=1)
        row.addWidget(rename_btn)
        return row

    def _hotkey_row(self, gname: str) -> QHBoxLayout:
        groups = self._groups
        meta = groups.get_group_metadata(gname)
        hotkey_edit = QLineEdit(meta.hotkey)
        hotkey_edit.setMaximumWidth(60)
        set_btn = QPushButton("Set")

        def set_colour(colour):
            groups.get_group_metadata(gname).ui_color = colour
            groups.changed.emit()
            groups.ui.refresh_lists()

        set_btn.clicked.connect(
            lambda: groups.set_hotkey_ui(gname, hotkey_edit.text()))
        swatch = ColorLabelButton(meta.display_color, "Colour:", title="Tag colour")
        swatch.color_changed.connect(set_colour)

        row = QHBoxLayout()
        row.addWidget(QLabel("Hotkey (0-9/a-z):"))
        row.addWidget(hotkey_edit)
        row.addWidget(set_btn)
        row.addWidget(swatch)
        row.addStretch()
        return row

    def _notes_and_pairs(self, gname: str) -> QSplitter:
        notes_edit = QPlainTextEdit()
        notes_edit.setPlainText(self._groups.get_group_metadata(gname).notes)
        self._notes_widgets[gname] = notes_edit

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self._labelled_box("Notes:", notes_edit))
        splitter.addWidget(self._labelled_box("Pairs in group:",
                                              self._session_pair_tabs(gname)))
        splitter.setSizes([160, 200])
        return splitter

    @staticmethod
    def _labelled_box(label: str, widget: QWidget) -> QWidget:
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(QLabel(label))
        layout.addWidget(widget)
        return host

    def _session_pair_tabs(self, gname: str) -> QTabWidget:
        """One tab of pair indices per session the group touches."""
        tabs = QTabWidget()
        tabs.setTabPosition(QTabWidget.TabPosition.North)
        sessions = sorted(self._groups.sessions_for_group(gname))
        if not sessions:
            empty = QLabel("(no pairs in this group)")
            empty.setStyleSheet("color: #888; padding: 8px;")
            tabs.addTab(empty, "—")
            return tabs
        for session in sessions:
            pair_list = QListWidget()
            for ref, tgt in sorted(self._groups.pairs_in_group(gname, session)):
                pair_list.addItem(f"[{ref} {tgt}]")
            tabs.addTab(pair_list, session)
        return tabs

    def _group_button_row(self, gname: str, is_special: bool,
                          display: str) -> QHBoxLayout:
        convert_btn = QPushButton("Convert to group" if is_special
                                  else "Convert to special group")
        if is_special:
            convert_btn.clicked.connect(lambda: self._convert_to_group(gname, display))
        else:
            convert_btn.clicked.connect(lambda: self._apply_group_change(
                "Convert",
                lambda: self._groups.rename_group(gname, _SPECIAL_PREFIX + display)))

        delete_btn = QPushButton(f"Delete group '{display}'")
        delete_btn.clicked.connect(lambda: self._delete_group(gname))

        row = QHBoxLayout()
        row.addWidget(convert_btn)
        row.addWidget(delete_btn)
        row.addStretch()
        return row

    def _convert_to_group(self, gname: str, display: str) -> None:
        """Un-special a group, reclaiming its hotkey — which someone else may now hold."""
        groups = self._groups
        hotkey = groups.get_group_metadata(gname).hotkey
        while hotkey and groups.group_for_hotkey(hotkey) is not None:
            hotkey, accepted = QInputDialog.getText(
                self, "Hotkey taken",
                f"Hotkey '{hotkey}' is no longer available — "
                "enter another hotkey, or leave blank.", text=hotkey)
            if not accepted:
                return
            hotkey = hotkey.strip().lower()

        def convert():
            groups.rename_group(gname, display)
            groups.set_group_hotkey(display, hotkey)

        self._apply_group_change("Convert", convert)

    def _delete_group(self, gname: str) -> None:
        if QMessageBox.question(self, "Delete group",
                                f"Delete group '{gname}'?") \
                != QMessageBox.StandardButton.Yes:
            return
        self._apply_group_change("Delete", lambda: self._groups.delete_group(gname))

    def _autosave_notes(self, *_):
        gr = self._groups
        for gname, widget in self._notes_widgets.items():
            gr.get_group_metadata(gname).notes = widget.toPlainText()
        gr.save()
        if self._neuron_groups_page is not None:
            self._neuron_groups_page.save_notes()   # its own registry, same trigger

    def _autosave_and_close(self):
        self._autosave_notes()
        self.accept()

    def _rebuild(self):
        self._notes_widgets = {}
        sd, gm, pct, par = (self.sel_data, self._group_mgr,
                             self._pairs_by_ct, self.parentWidget())
        self.accept()
        ManageGroupsDialog.show(sd, gm, pct, par, self.kind)

    @classmethod
    def show(cls, sel_data: 'SelectionData', group_mgr: 'PairSelectionPanel',
             pairs_by_conn_type_fn=None, parent=None, kind: str = PAIR):
        dlg = cls(sel_data, group_mgr, pairs_by_conn_type_fn, parent, kind)
        dlg.finished.connect(dlg.deleteLater)
        dlg.setVisible(True)   # modeless: the main window stays usable


class VersionSaveDialog(QDialog):
    """Name entry + Save / optional Save-as-default."""

    @classmethod
    def show(cls, parent, title: str, default_name: str,
             on_save: Callable, on_save_default: Callable | None = None):
        dlg = QDialog(parent)
        dlg.setWindowTitle(title)
        dlg.setFixedSize(360, 110)
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("Version name:"))
        name_edit = QLineEdit(default_name)
        name_edit.selectAll()
        lay.addWidget(name_edit)
        btn_row = QHBoxLayout()

        def _named():
            name = name_edit.text().strip() or default_name
            dlg.accept()
            on_save(name)

        save_btn = QPushButton("Save")
        save_btn.clicked.connect(_named)
        name_edit.returnPressed.connect(_named)
        btn_row.addWidget(save_btn)
        if on_save_default is not None:
            def_btn = QPushButton("Save as Default")
            def _save_def():
                dlg.accept()
                on_save_default()
            def_btn.clicked.connect(_save_def)
            btn_row.addWidget(def_btn)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(dlg.reject)
        btn_row.addWidget(cancel_btn)
        lay.addLayout(btn_row)
        name_edit.setFocus()
        dlg.exec()


class VersionLoadDialog(QDialog):
    """Pick one version from a list of (name, path, saved_at, is_valid, is_history)."""

    @classmethod
    def show(cls, parent, title: str, versions: list,
             on_load: Callable, empty_msg: str = "No saved versions found."):
        if not versions:
            QMessageBox.information(parent, title, empty_msg)
            return
        versions = list(versions)
        dlg = QDialog(parent)
        dlg.setWindowTitle(title)
        dlg.resize(640, 360)
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("Select a version to load (double-click to rename):"))
        lst = QListWidget()
        lst.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

        def _fill():
            lst.clear()
            for name, path, saved_at, is_valid, is_history in versions:
                pfx = '' if is_valid else '⚠  '
                item = QListWidgetItem(f"{pfx}{name:30s}  {saved_at[:19]}")
                if not is_valid:
                    item.setForeground(Qt.GlobalColor.red)
                elif is_history:
                    item.setForeground(Qt.GlobalColor.gray)
                lst.addItem(item)
        _fill()
        lay.addWidget(lst)

        def _selected():
            row = lst.currentRow()
            return (row, versions[row]) if 0 <= row < len(versions) else (-1, None)

        def _do_load():
            row, ver = _selected()
            if ver is None or len(lst.selectedIndexes()) > 1:   # multi-select is for delete
                return
            name, path, saved_at, is_valid, is_history = ver
            if not is_valid:
                QMessageBox.warning(dlg, title, f"'{name}' appears corrupted.")
                return
            dlg.accept()
            on_load(path)

        def _do_rename():
            row, ver = _selected()
            if ver is None or len(lst.selectedIndexes()) > 1:
                return
            name, path, saved_at, is_valid, is_history = ver
            new = prompt_name(dlg, "Rename", "New name:", name)
            if new is None or new == name:
                return
            ext = os.path.splitext(path)[1]
            dst = path[:-len(name + ext)] + new + ext   # a name with a folder ("family/x") moves the file there
            if os.path.exists(dst):
                QMessageBox.warning(dlg, "Rename", f"'{new}' already exists.")
                return
            try:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.rename(path, dst)
            except OSError as exc:
                QMessageBox.warning(dlg, "Rename", f"Rename failed:\n{exc}")
                return
            versions[row] = (new, dst, saved_at, is_valid, is_history)
            _fill()
            lst.setCurrentRow(row)

        def _do_delete():
            rows = sorted((i.row() for i in lst.selectedIndexes()), reverse=True)
            if not rows:
                return
            names = [versions[r][0] for r in reversed(rows)]
            what = f"'{names[0]}'" if len(names) == 1 else f"{len(names)} versions"
            if QMessageBox.question(dlg, "Delete", f"Delete {what}?") != QMessageBox.StandardButton.Yes:
                return
            for row in rows:   # back to front: earlier rows keep their index
                try:
                    os.remove(versions[row][1])
                except OSError as exc:
                    QMessageBox.warning(dlg, "Delete", f"Delete failed:\n{exc}")
                    continue
                versions.pop(row)
            _fill()
            if not versions:
                dlg.reject()

        lst.doubleClicked.connect(_do_rename)
        btn_row = QHBoxLayout()
        load_btn = QPushButton("Load")
        load_btn.clicked.connect(_do_load)
        rename_btn = QPushButton("Rename")
        rename_btn.clicked.connect(_do_rename)
        del_btn = QPushButton("Delete")
        del_btn.clicked.connect(_do_delete)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(dlg.reject)
        btn_row.addWidget(load_btn)
        btn_row.addWidget(rename_btn)
        btn_row.addWidget(del_btn)
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        lay.addLayout(btn_row)
        dlg.exec()


class QuickSaveDialog(QDialog):
    """Ctrl+S save dialog — update latest and optionally name a snapshot."""

    def __init__(self, group_mgr: 'PairSelectionPanel', parent=None):
        super().__init__(parent)
        self._group_mgr = group_mgr
        self.setWindowTitle("Save Selection")
        self.setFixedSize(360, 130)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Snapshot name (optional):"))
        self._name_edit = QLineEdit(datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
        self._name_edit.selectAll()
        self._name_edit.returnPressed.connect(self._save)
        lay.addWidget(self._name_edit)
        btn_row = QHBoxLayout()
        latest_btn = QPushButton("Save to Latest")
        latest_btn.clicked.connect(self._save_latest)
        save_btn = QPushButton("Save Snapshot")
        save_btn.clicked.connect(self._save)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(latest_btn)
        btn_row.addWidget(save_btn)
        btn_row.addWidget(cancel_btn)
        lay.addLayout(btn_row)
        self._name_edit.setFocus()

    def _save_latest(self):
        self.accept()
        self._group_mgr._do_save('')

    def _save(self):
        name = self._name_edit.text().strip()
        self.accept()
        self._group_mgr._do_save(name)

    @classmethod
    def show(cls, group_mgr: 'PairSelectionPanel', parent=None) -> int:
        return cls(group_mgr, parent).exec()


class LoadSelectionDialog(QDialog):
    """List saved selection versions for user to pick."""

    def __init__(self, group_mgr: 'PairSelectionPanel', sel_save_dir: str,
                 parent=None):
        super().__init__(parent)
        self._group_mgr = group_mgr
        self._sel_save_dir = sel_save_dir
        self._versions = group_mgr._list_selection_versions()
        self.setWindowTitle("Load Selection")
        self.resize(640, 360)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Select a version to load:"))
        self._list = QListWidget()
        for name, path, saved_at, is_valid, is_history in self._versions:
            pfx = '' if is_valid else '⚠  '
            item = QListWidgetItem(f"{pfx}{name:30s}  {saved_at[:19]}")
            if not is_valid:
                item.setForeground(Qt.GlobalColor.red)
            elif is_history:
                item.setForeground(Qt.GlobalColor.gray)
            self._list.addItem(item)
        self._list.doubleClicked.connect(self._do_load)
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._ctx_menu)
        lay.addWidget(self._list)

        hint = QLabel("gray = backup/autosave  ⚠ = corrupted")
        hint.setStyleSheet(f"color: #888; font-size: {small_font_pt()}pt;")
        lay.addWidget(hint)

        btn_row = QHBoxLayout()
        load_btn = QPushButton("Load")
        load_btn.clicked.connect(self._do_load)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(load_btn)
        btn_row.addWidget(cancel_btn)
        btn_row.addStretch()
        lay.addLayout(btn_row)

    def _do_load(self):
        row = self._list.currentRow()
        if row < 0:
            return
        name, path, saved_at, is_valid, is_history = self._versions[row]
        if not is_valid:
            r = QMessageBox.question(self, "Corrupted file",
                                     f"'{name}' appears to be corrupted.\nDelete it and continue?")
            if r != QMessageBox.StandardButton.Yes:
                return
            try:
                os.remove(path)
            except OSError as ex:
                QMessageBox.critical(self, "Delete failed", str(ex))
            self.reject()
            return
        try:
            self._group_mgr._load_selection_from_file(path)
            self.accept()
        except Exception as ex:
            QMessageBox.critical(self, "Load selection", f"Failed to load:\n{ex}")

    def _ctx_menu(self, pos):
        row = self._list.currentRow()
        if row < 0:
            return
        name, path, *_ = self._versions[row]
        menu = QMenu(self)
        del_act = menu.addAction("Delete")
        act = menu.exec(self._list.viewport().mapToGlobal(pos))
        if act == del_act:
            r = QMessageBox.question(self, "Delete selection",
                                     f"Move '{name}' to deleted folder?")
            if r != QMessageBox.StandardButton.Yes:
                return
            deleted_dir = os.path.join(self._sel_save_dir, 'deleted')
            os.makedirs(deleted_dir, exist_ok=True)
            try:
                shutil.move(path, os.path.join(deleted_dir, os.path.basename(path)))
            except OSError as ex:
                QMessageBox.critical(self, "Delete failed", str(ex))
                return
            self.reject()

    @classmethod
    def show(cls, group_mgr: 'PairSelectionPanel', sel_save_dir: str, parent=None):
        versions = group_mgr._list_selection_versions()
        if not versions:
            QMessageBox.information(parent, "Load selection",
                                    "No saved selections found for this key.")
            return
        dlg = cls(group_mgr, sel_save_dir, parent)
        dlg.exec()


class MissingPairsDialog(QDialog):
    """Shown when a loaded selection contains pairs absent from available set.

    Returns 'partial', 'admit_all', or 'cancel'.
    """

    def __init__(self, missing: set, parent=None):
        super().__init__(parent)
        self._result = 'cancel'
        self.setWindowTitle("Missing Pairs")
        self.resize(420, 300)
        self._build(missing)

    def _build(self, missing: set):
        lay = QVBoxLayout(self)
        n = len(missing)
        lay.addWidget(QLabel(f"<b>{n} selected pair(s) are no longer in available pairs.</b>"))
        lay.addWidget(QLabel("These pairs may have lost significance after CCG/epoch changes."))
        lb = QListWidget()
        _mf = QFont(); _mf.setStyleHint(QFont.StyleHint.Monospace); _mf.setPointSize(9)
        lb.setFont(_mf)
        for ref, tgt in sorted(missing):
            lb.addItem(f"  ({ref:3d}, {tgt:3d})")
        lay.addWidget(lb)
        btn_row = QHBoxLayout()
        partial = QPushButton("Keep only available")
        admit   = QPushButton("Admit all missing")
        cancel  = QPushButton("Cancel")
        partial.clicked.connect(lambda: (setattr(self, '_result', 'partial'),  self.accept()))
        admit.clicked.connect(  lambda: (setattr(self, '_result', 'admit_all'), self.accept()))
        cancel.clicked.connect( self.reject)
        for b in (partial, admit, cancel):
            btn_row.addWidget(b)
        lay.addLayout(btn_row)

    @classmethod
    def show(cls, ui, missing: set) -> str:  # ui unused; kept for compat signature
        dlg = cls(missing)
        dlg.exec()
        return dlg._result


class CustomCCGManageDialog(QDialog):
    """List saved custom CCG entries (by session or name). Load or delete."""

    def __init__(self, custom_mgr, time_slider=None, *, select_mode: bool = False,
                 parent=None):
        super().__init__(parent)
        self._mgr = custom_mgr
        self._ts = time_slider
        self._select_mode = select_mode
        self.setWindowTitle("Load custom CCG" if select_mode else "Custom CCG files")
        self.resize(560, 420)
        self._build()
        self._refresh_list()

    def _scan_entries(self) -> list[dict]:
        """Appended-window segments on disk."""
        cd = self._mgr._ui.nav.cd
        combos = sorted({(str(k.session), str(k.segment)) for k in cd.saved_customs()})
        return [{'name': name, 'session': sess, 'display': f"{sess} · {name}"}
                for sess, name in combos]

    def _build(self):
        lay = QVBoxLayout(self)
        self._tabs = QTabWidget()
        self._tabs.setTabPosition(QTabWidget.TabPosition.West)
        lay.addWidget(self._tabs)
        self._by_sess = QListWidget()
        self._by_name = QListWidget()
        self._tabs.addTab(self._by_sess, "By session")
        self._tabs.addTab(self._by_name, "By name")
        for lw in (self._by_sess, self._by_name):
            lw.setSelectionMode(QAbstractItemView.ExtendedSelection)

        btn_row = QHBoxLayout()
        if self._select_mode:
            load_btn = QPushButton("Load selected")
            load_btn.clicked.connect(self._load_selected)
            btn_row.addWidget(load_btn)
        del_btn = QPushButton("Delete selected")
        del_btn.clicked.connect(self._delete_selected)
        ref_btn = QPushButton("Refresh list")
        ref_btn.clicked.connect(self._refresh_list)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        for b in (del_btn, ref_btn, cancel_btn):
            btn_row.addWidget(b)
        lay.addLayout(btn_row)

    def _refresh_list(self):
        entries = self._scan_entries()
        for lw in (self._by_sess, self._by_name):
            lw.clear()
        by_sess: dict[str, list] = {}
        by_name: dict[str, list] = {}
        for e in entries:
            by_sess.setdefault(e['session'] or '(unknown)', []).append(e)
            by_name.setdefault(e['name'], []).append(e)
        for sess in sorted(by_sess):
            for e in sorted(by_sess[sess], key=lambda x: x['name']):
                it = QListWidgetItem(e['display'])
                it.setData(256, e)
                self._by_sess.addItem(it)
        for name in sorted(by_name):
            for e in sorted(by_name[name], key=lambda x: x['session']):
                it = QListWidgetItem(e['display'])
                it.setData(256, e)
                self._by_name.addItem(it)

    def _selected_entries(self) -> list[dict]:
        lw = self._by_sess if self._tabs.currentIndex() == 0 else self._by_name
        return [it.data(256) for it in lw.selectedItems() if it.data(256)]

    def _load_selected(self):
        entries = self._selected_entries()
        if not entries:
            QMessageBox.information(self, "Load", "Select one or more entries.")
            return
        cd = self._mgr._ui.nav.cd
        keys = [Key(session=e['session'], segment=e['name']) for e in entries]
        cd.load_segment(keys)
        self._mgr._ui.nav.custom_segs_changed.emit()
        QMessageBox.information(self, "Load", f"Loaded {len(entries)} custom CCG(s).")
        self.accept()

    def _delete_selected(self):
        entries = self._selected_entries()
        if not entries:
            return
        # Each entry is a distinct (session, name); delete exactly those, not the whole name.
        targets = sorted({(e['session'], e['name']) for e in entries})
        if QMessageBox.question(
                self, "Delete custom CCG",
                f"Are you sure you want to delete {len(targets)} custom CCG(s)?"
        ) != QMessageBox.StandardButton.Yes:
            return
        nav = self._mgr._ui.nav
        for sess, name in targets:
            base = os.path.join(nav.cd.custom_dir, f"{name}.{sess}")
            for p in glob.glob(base + '.*'):
                shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
            nav.cd.drop_segment([Key(session=sess, segment=name)])
        self._refresh_list()
        nav.clamp_segment()
        nav.custom_segs_changed.emit()

    @classmethod
    def show(cls, custom_mgr, time_slider=None, *, select_mode: bool = False,
             parent=None):
        dlg = cls(custom_mgr, time_slider, select_mode=select_mode, parent=parent)
        dlg.exec()


def _dual_list(parent_layout, label_avail: str, label_sel: str,
               choices: list, preselected: list) -> tuple:
    """Build a dual-listbox (available | selected) widget. Returns (avail_lb, sel_lb, selected_list)."""
    grp = QGroupBox()
    grp_lay = QHBoxLayout(grp)

    left = QVBoxLayout()
    left.addWidget(QLabel(label_avail))
    avail_lb = QListWidget()
    avail_lb.setSelectionMode(QAbstractItemView.ExtendedSelection)
    left.addWidget(avail_lb)
    grp_lay.addLayout(left)

    mid = QVBoxLayout()
    mid.addStretch()
    add_btn = QPushButton("→")
    rem_btn = QPushButton("←")
    add_btn.setFixedWidth(32)
    rem_btn.setFixedWidth(32)
    mid.addWidget(add_btn)
    mid.addWidget(rem_btn)
    mid.addStretch()
    grp_lay.addLayout(mid)

    right = QVBoxLayout()
    right.addWidget(QLabel(label_sel))
    sel_lb = QListWidget()
    sel_lb.setSelectionMode(QAbstractItemView.ExtendedSelection)
    right.addWidget(sel_lb)
    grp_lay.addLayout(right)

    parent_layout.addWidget(grp)

    selected = list(preselected)
    sel_set  = set(preselected)

    for c in choices:
        if c not in sel_set:
            avail_lb.addItem(c)
    for c in preselected:
        if c in choices or c in ('Current', 'All'):
            sel_lb.addItem(c)

    def _add():
        for it in avail_lb.selectedItems():
            t = it.text()
            if t not in selected:
                selected.append(t)
                sel_lb.addItem(t)
            avail_lb.takeItem(avail_lb.row(it))

    def _rem():
        for it in sel_lb.selectedItems():
            t = it.text()
            if t in selected:
                selected.remove(t)
            sel_lb.takeItem(sel_lb.row(it))
            avail_lb.addItem(t)

    add_btn.clicked.connect(_add)
    rem_btn.clicked.connect(_rem)
    avail_lb.doubleClicked.connect(lambda: _add())
    sel_lb.doubleClicked.connect(lambda: _rem())

    return avail_lb, sel_lb, selected


class ExportOptionsDialog(QDialog):
    """Export options + preview.  Returns opt-dict or None on cancel."""

    def __init__(self, nav: 'AppState', cd, sel_data: 'SelectionData',
                 group_mgr: 'PairSelectionPanel', ui_state: dict,
                 fmt: str = 'png', preview_pair=None, selected_pairs=None,
                 segment_names: list = None, parent=None):
        super().__init__(parent)
        self.nav            = nav
        self.cd             = cd
        self.sel_data       = sel_data
        self._group_mgr      = group_mgr
        self._groups         = group_mgr.ui.groups
        self._ui_state       = ui_state
        self._fmt            = fmt
        self._preview_pair   = preview_pair
        self._selected_pairs = selected_pairs or []
        self._segment_names  = segment_names or ['Current', 'All']
        self._out: dict | None = None
        self._action         = 'current'

        defs = ui_state.get('export_defaults', {}) or {}
        self._defs = defs

        self.setWindowTitle(f"Export options ({fmt.upper()})")
        self.resize(900, 700)
        self._build()


    def _sv(self, key, default='') -> QLineEdit:
        """A text field holding this option's saved default."""
        return QLineEdit(str(self._defs.get(key) or default))

    def _bv(self, key, default=True, label: str = '') -> QCheckBox:
        """A checkbox holding this option's saved default."""
        checkbox = QCheckBox(label)
        checkbox.setChecked(bool(self._defs.get(key, default)))
        return checkbox

    @staticmethod
    def _field_box(title: str, fields: list, extra: list = None) -> QGroupBox:
        """A group box of label/field rows, with any extra widgets stacked below."""
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        for label, field in fields:
            row = QHBoxLayout()
            row.addWidget(QLabel(label), 1)
            row.addWidget(field, 2)
            layout.addLayout(row)
        for widget in extra or []:
            layout.addWidget(widget)
        return box

    @staticmethod
    def _checkbox_box(title: str, checkboxes: list) -> QGroupBox:
        """A group box holding one row of checkboxes."""
        box = QGroupBox(title)
        layout = QHBoxLayout(box)
        for checkbox in checkboxes:
            layout.addWidget(checkbox)
        return box


    def _preview_column(self, all_groups: list) -> QVBoxLayout:
        """The right column: live preview, export scope buttons, save and cancel."""
        self._preview_plot = pg.PlotWidget()
        self._preview_plot.setMinimumHeight(220)
        self._preview_plot.setBackground('w')

        column = QVBoxLayout()
        column.addWidget(QLabel("Preview (current segment):"))
        column.addWidget(self._preview_plot, stretch=1)
        column.addStretch()
        column.addWidget(self._scope_box(all_groups))

        save_btn = QPushButton("Save as defaults")
        save_btn.clicked.connect(self._save_defaults)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addWidget(save_btn)
        buttons.addWidget(cancel_btn)
        column.addLayout(buttons)
        return column

    def _scope_box(self, all_groups: list) -> QGroupBox:
        """One button per export scope that currently has anything to export."""
        scopes = [('current', f"Export current as {self._fmt.upper()}")]
        if len(self._selected_pairs) > 1:
            scopes.append(('all', f"Export all selected ({len(self._selected_pairs)})…"))
        bookmarked = len(self.nav.bookmarked_pairs)
        if bookmarked:
            scopes.append(('bookmarked', f"Export bookmarked ({bookmarked})…"))
        if all_groups:
            scopes.append(('groups', "Export selected group(s)…"))

        box = QGroupBox("Export scope")
        layout = QVBoxLayout(box)
        for action, label in scopes:
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, a=action: self._done(a))
            layout.addWidget(button)
        return box

    def _build(self):
        root = QHBoxLayout(self)

        options_widget = QWidget()
        opt_lay = QVBoxLayout(options_widget)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(480)
        scroll.setWidget(options_widget)
        root.addWidget(scroll, stretch=3)

        all_groups = sorted(g for g in self._groups.defined_groups
                            if g and not str(g).startswith('__'))
        root.addLayout(self._preview_column(all_groups), stretch=2)

        self._ccg_color    = self._sv('ccg_color')
        self._base_color   = self._sv('baseline_color')
        self._tw_color     = self._sv('test_window_color')
        self._tw_alpha     = self._sv('test_window_alpha', '0.12')
        self._pval_color   = self._sv('pval_line_color')
        self._alpha_color  = self._sv('alpha_line_color')
        self._cs_shade_col = self._sv('cs_shade_color')
        opt_lay.addWidget(self._field_box(
            "Colors (name or #hex, blank = default)",
            [("CCG:", self._ccg_color), ("Baseline:", self._base_color),
             ("Test window:", self._tw_color), ("TW alpha:", self._tw_alpha),
             ("P-value line:", self._pval_color), ("Alpha line:", self._alpha_color),
             ("CS shade:", self._cs_shade_col)]))

        self._ccg_alpha  = self._sv('ccg_alpha', '0.5')
        self._base_alpha = self._sv('baseline_alpha', '0.3')
        self._min_text   = self._sv('min_text_size', '8')
        self._xticks     = self._sv('xticks_raw')
        self._mirror_cb  = self._bv('mirror_xticks', True, "Mirror x-ticks to negative")
        self._legend_cb  = self._bv('show_legend', True, "Show legend")
        opt_lay.addWidget(self._field_box(
            "Appearance",
            [("CCG alpha:", self._ccg_alpha), ("Baseline alpha:", self._base_alpha),
             ("Min text size (pt):", self._min_text),
             ("X-ticks (ms, comma-sep):", self._xticks)],
            extra=[self._mirror_cb, self._legend_cb]))

        self._t_shanks = self._bv('title_show_shanks', True, "Shanks")
        self._t_inds   = self._bv('title_show_inds', True, "Inds")
        self._t_type   = self._bv('title_show_type', True, "Type")
        self._t_seg    = self._bv('title_show_seg', True, "Segment")
        self._t_norm   = self._bv('title_show_norm_details', True, "Norm")
        self._t_sess   = self._bv('title_show_session', False, "Session")
        opt_lay.addWidget(self._checkbox_box(
            "Title", [self._t_shanks, self._t_inds, self._t_type,
                      self._t_seg, self._t_norm, self._t_sess]))

        self._lo_res  = self._bv('export_lores', True, "Lo-res")
        self._hi_res  = self._bv('export_hires', False, "Hi-res")
        self._stg_cb  = self._bv('print_cs_stg', False, "Print STG")
        self._jbsi_cb = self._bv('print_cs_jbsi', False, "Print JBSI")
        opt_lay.addWidget(self._checkbox_box(
            "Resolution & CS",
            [self._lo_res, self._hi_res, self._stg_cb, self._jbsi_cb]))

        seg_default = list(self._defs.get('export_segments') or ['Current'])
        _, _, self._selected_segments = _dual_list(
            opt_lay, "Available segments", "Export segments",
            self._segment_names,
            [s for s in seg_default if s in self._segment_names or s in ('Current', 'All')])

        sf_choices = ["conn type", "excitatory/inhibitory", "session", "animal"]
        sf_default = [x for x in (self._defs.get('subfolder_by') or []) if x in sf_choices]
        _, _, self._selected_subfolders = _dual_list(
            opt_lay, "Available subfolder keys", "Subfolder by (ordered)",
            sf_choices, sf_default)

        _, _, self._selected_groups = _dual_list(
            opt_lay, "Available groups", "Selected groups",
            all_groups, [])

        opt_lay.addStretch()

        # Initial preview
        self._refresh_preview()

        # Re-preview when color fields change
        for w in (self._ccg_color, self._base_color, self._tw_color,
                  self._ccg_alpha, self._base_alpha):
            w.textChanged.connect(lambda _: self._refresh_preview())


    def _refresh_preview(self):
        """Draw the current pair's whole-session CCG in the preview plot."""
        if self._preview_plot is None or self._preview_pair is None:
            return
        ref, tgt = int(self._preview_pair[0]), int(self._preview_pair[1])
        key = self.nav.get_complete_key().change(segment=0, ref=ref, tgt=tgt)
        slices = self.nav.cd.pair_slices(key)
        if slices is None:
            return
        ccg = slices[0].astype(float)
        baseline = slices[1].astype(float) if slices[1] is not None else None

        conf = self.nav.cd.ccg_for(key).conf
        bin_ms = conf.bin_size * 1000.0
        half = conf.duration * 1000.0 / 2
        xs = np.linspace(-half, half, len(ccg))

        plot = self._preview_plot
        plot.clear()
        plot.addItem(pg.BarGraphItem(
            x=xs, height=ccg, width=bin_ms * 0.85, pen=None,
            brush=self._ccg_color.text().strip() or '#4a7fd4'))
        if baseline is not None:
            plot.plot(xs, baseline, pen=pg.mkPen(
                self._base_color.text().strip() or '#e88', width=1.5))
        plot.setLabel('bottom', 'Lag (ms)')


    @staticmethod
    def _text_or_none(field) -> str | None:
        return field.text().strip() or None

    @staticmethod
    def _float_or(field, default: float) -> float:
        """The field's value, or `default` when it doesn't parse as a number."""
        try:
            return float(field.text())
        except ValueError:
            return default

    def _collect(self) -> dict:
        """Every option the dialog holds, as the dict the exporter consumes."""
        _s = self._text_or_none
        _f = self._float_or
        o: dict = {
            'ccg_color':          _s(self._ccg_color),
            'baseline_color':     _s(self._base_color),
            'test_window_color':  _s(self._tw_color),
            'test_window_alpha':  _f(self._tw_alpha, 0.12),
            'pval_line_color':    _s(self._pval_color),
            'alpha_line_color':   _s(self._alpha_color),
            'cs_shade_color':     _s(self._cs_shade_col),
            'ccg_alpha':          _f(self._ccg_alpha, 0.5),
            'baseline_alpha':     _f(self._base_alpha, 0.3),
            'min_text_size':      _f(self._min_text, 8),
            'show_legend':        self._legend_cb.isChecked(),
            'mirror_xticks':      self._mirror_cb.isChecked(),
            'xticks_raw':         self._xticks.text().strip(),
            'export_lores':       self._lo_res.isChecked(),
            'export_hires':       self._hi_res.isChecked(),
            'print_cs_stg':       self._stg_cb.isChecked(),
            'print_cs_jbsi':      self._jbsi_cb.isChecked(),
            'title_show_shanks':       self._t_shanks.isChecked(),
            'title_show_inds':         self._t_inds.isChecked(),
            'title_show_type':         self._t_type.isChecked(),
            'title_show_seg':          self._t_seg.isChecked(),
            'title_show_norm_details': self._t_norm.isChecked(),
            'title_show_session':      self._t_sess.isChecked(),
            'export_segments':    list(self._selected_segments) or ['Current'],
            'subfolder_by':       list(self._selected_subfolders),
        }
        o['xticks_ms'] = self._parse_xticks(o['xticks_raw'])
        return o

    @staticmethod
    def _parse_xticks(raw: str) -> list | None:
        """Comma-separated tick positions in ms; None when blank or malformed."""
        if not raw:
            return None
        try:
            return [float(x.strip()) for x in raw.split(',') if x.strip()]
        except ValueError:
            return None

    def _save_defaults(self):
        self._ui_state['export_defaults'] = self._collect()
        try:
            self._group_mgr._save_all_state(selection_name=None, silent=True)
        except OSError as exc:
            QMessageBox.warning(self, "Save defaults",
                                f"Could not write settings: {exc}")

    def _done(self, action: str):
        self._action = action
        self._out = self._collect()
        self._out['_action']          = action
        self._out['_selected_pairs']  = list(self._selected_pairs)
        self._out['_selected_groups'] = list(self._selected_groups)
        self.accept()

    @classmethod
    def show(cls, nav: 'AppState', fmt: str = 'png', preview_pair=None,
             selected_pairs=None) -> dict | None:
        """Show dialog. Returns opt-dict or None on cancel."""
        cd        = nav.cd
        sel_data  = nav.sel_data
        group_mgr = nav.root.pairs_view   # the container owns both .ui and _save_all_state
        ui_state  = nav.root.ui_states.panel_state
        seg_names = nav.available_segments()

        parent = nav.root
        dlg = cls(nav, cd, sel_data, group_mgr, ui_state, fmt,
                  preview_pair, selected_pairs, seg_names, parent)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            return dlg._out
        return None


class SettingsTabs:
    """West-tab settings pages, reusable shell.
    """

    def __init__(self, ui, nav: 'SideNavPanel'):
        self._ui = ui
        self.nav = nav
        self._appliers: list = []
        self._autosave_sel_cb = self._autosave_sel_metric = None
        self._autosave_grp_cb = self._autosave_grp_metric = None
        self._save_ui_cb = None
        self._build()

    def _spin_row(self, layout, label, obj, attr, lo, hi, on_live=None):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        spin = QSpinBox()
        spin.setRange(lo, hi)
        spin.setValue(getattr(obj, attr))
        if on_live is not None:
            spin.valueChanged.connect(on_live)
        row.addWidget(spin)
        layout.addLayout(row)
        self._appliers.append(lambda: setattr(obj, attr, spin.value()))
        return spin

    def _check_row(self, layout, label, obj, attr):
        cb = QCheckBox(label)
        cb.setChecked(getattr(obj, attr))
        layout.addWidget(cb)
        self._appliers.append(lambda: setattr(obj, attr, cb.isChecked()))
        return cb

    def _area_colors_row(self, layout, ui):
        """One swatch per brain region, from the palette plus this session's own."""
        colors = dict(ui.settings.area_colors)
        present = cell_areas(getattr(ui, 'neurons', None))
        for name in ({str(a) for a in present} if present is not None else set()):
            colors.setdefault(name, list(area_rgb(name, colors)))

        layout.addWidget(QLabel("Brain region colors:"))
        grid = QWidget()
        flow = FlowLayout(grid, spacing=6)
        for name in sorted(colors):
            sw = ColorLabelButton(tuple(colors[name]), name, title=f'Colour for {name}')
            sw.color_changed.connect(
                lambda _c, w=sw, n=name: colors.__setitem__(n, list(w.rgb)))
            flow.addWidget(sw)
        layout.addWidget(grid)
        self._appliers.append(lambda: setattr(ui.settings, 'area_colors', colors))

    def _build(self):
        ui = self._ui
        nav = self.nav

        disp = QWidget()
        dl = QVBoxLayout(disp)
        dl.setSpacing(8)
        self._spin_row(dl, "Max pairs in 'Show Together':",
                       ui.nav, 'max_together_pairs', 2, 20)
        self._spin_row(dl, "Neuron view: neurons shown together:",
                       ui.nav, 'neuron_view_count', 1, 50)
        self._spin_row(dl, "Minimum font size:", ui.settings, 'min_font_size', 6, 32,
                       on_live=lambda v: ui._apply_min_font_size(v))
        self._spin_row(dl, "Classifier: min pairs per label:", ui.settings,
                       'classifier_min_count', 5, 500)
        self._area_colors_row(dl, ui)
        dl.addStretch()
        nav.add_page("Display", disp)

        pairs = QWidget()
        pl = QVBoxLayout(pairs)
        pl.setSpacing(8)
        self._check_row(pl, "Jump to next pair after selection",
                        ui.settings, 'jump_to_next_after_select')
        self._check_row(pl, "List cursor follows action",
                        ui.settings, 'list_cursor_follows_action')
        pl.addStretch()
        nav.add_page("Pair selection", pairs)

        slides = QWidget()
        sl = QVBoxLayout(slides)
        sl.setSpacing(8)
        self._check_row(sl, "Hold ↑/↓ for 5 s in a pair list to play it as a slideshow",
                        ui.settings, 'slideshow_on')
        self._spin_row(sl, "Minimum time per pair (ms):", ui.settings, 'slideshow_min_ms', 0, 10000)
        self._check_row(sl, "Don't show the slideshow notice", ui.settings, 'slideshow_warned')
        sl.addStretch()
        nav.add_page("Slideshow", slides)

        cache = QWidget()
        cl = QVBoxLayout(cache)
        cl.setSpacing(8)
        self._spin_row(cl, "Max CCG queue size (0 = unrestricted):",
                       ui.nav, 'max_ccg_queue', 0, 100000)
        self._spin_row(cl, "Max jitter queue size:", ui.nav, 'max_jitter_queue', 1, 500)
        self._check_row(cl, "Load saved batch jitter results (slow; read once per project)",
                        ui.settings, 'load_saved_jitter')
        cl.addStretch()
        nav.add_page("Cache", cache)

        auto = QWidget()
        al = QVBoxLayout(auto)
        al.setSpacing(6)

        def _interval_row(label, attr_prefix):
            row = QHBoxLayout()
            s = ui.settings
            cb = QCheckBox(label)
            cb.setChecked(getattr(s, f'{attr_prefix}_on'))
            metric = MetricInput("", ['min', 'hour', 'day'],
                                 suggestions=(1, 5, 10, 15, 30, 60), input_width=60)
            metric.set_value(getattr(s, f'{attr_prefix}_interval'),
                             getattr(s, f'{attr_prefix}_unit'))
            row.addWidget(cb)
            row.addWidget(metric)
            row.addStretch()
            setattr(self, f'_{attr_prefix}_cb', cb)
            setattr(self, f'_{attr_prefix}_metric', metric)
            al.addLayout(row)

        _interval_row("Autosave selections:", 'autosave_sel')
        _interval_row("Autosave groups:", 'autosave_grp')
        row_ui = QHBoxLayout()
        self._save_ui_cb = QCheckBox("Save UI status")
        self._save_ui_cb.setChecked(ui.settings.save_ui_on_close)
        row_ui.addWidget(self._save_ui_cb)
        al.addLayout(row_ui)
        clear_btn = QPushButton("Clear autosaved data")
        clear_btn.clicked.connect(self._on_clear_autosave)
        al.addWidget(clear_btn)
        al.addStretch()
        nav.add_page("Autosave", auto)

    def apply(self):
        ui = self._ui
        for write in self._appliers:   # each Tunable write fans out via its on_change
            write()
        ui._apply_min_font_size(ui.settings.min_font_size)
        ui.settings.autosave_sel_on = self._autosave_sel_cb.isChecked()
        (ui.settings.autosave_sel_interval,
         ui.settings.autosave_sel_unit) = self._autosave_sel_metric.value()
        ui.settings.autosave_grp_on = self._autosave_grp_cb.isChecked()
        (ui.settings.autosave_grp_interval,
         ui.settings.autosave_grp_unit) = self._autosave_grp_metric.value()
        ui.settings.save_ui_on_close = self._save_ui_cb.isChecked()
        ui.pairs_view.pair_selection.refresh_lists()
        ui.neuron_network.draw()

    def _on_clear_autosave(self):
        ui = self._ui
        history_dir = os.path.join(ui._sel_save_dir, '.history')
        removed = 0
        for f in glob.glob(os.path.join(history_dir, '*.autosaved.json')):
            try:
                os.remove(f)
                removed += 1
            except OSError:
                pass
        QMessageBox.information(self.nav, "Clear autosaved data",
                                f"Removed {removed} autosaved file(s).")


class _TargetBox(QFrame):
    """One schema field's slot: click to select it, holds the chips assigned to it."""

    def __init__(self, field, on_click, on_unassign):
        super().__init__()
        self.field = field
        self.columns: list[str] = []
        self.value_map: dict = {}       # source value -> what the loader should see
        self.needs_map = False          # assigned values don't say what the field wants yet
        self._selected = False
        self._on_unassign = on_unassign
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._flow = FlowLayout(self, spacing=3)
        self.mousePressEvent = lambda _e: on_click(self)
        self.set_selected(False)

    def set_selected(self, on: bool):
        self._selected = on
        self.restyle()

    def restyle(self):
        """Blue while selected, amber while the assigned values still need a map."""
        border = ('2px solid #4a7fd4' if self._selected
                  else '2px solid #d99000' if self.needs_map else '1px solid #bbb')
        self.setStyleSheet(f"QFrame {{ border: {border};"
                           f" border-radius: 3px; min-height: 24px; }}")

    def binding(self):
        """What this box contributes to a mapping — the dict form only when values remap."""
        return {'col': self.columns, 'map': self.value_map} if self.value_map else self.columns

    def set_columns(self, columns: list):
        """Replace the assigned columns and rebuild their chips."""
        self.columns = list(columns)
        self._flow.clear_widgets()
        for col in self.columns:
            chip = chip_button(f"{col} ✕", checkable=False)
            chip.clicked.connect(lambda _c, x=col: self._on_unassign(self, x))
            self._flow.addWidget(chip)
            chip.show()
        self.updateGeometry()


def _chip_ss(background: str = '', color: str = '') -> str:
    """chip_button's own style, with the resting fill overridden."""
    fill = f"background: {background}; color: {color};" if background else ''
    return (f"QPushButton {{ border: 1px solid #aaa; border-radius: 3px; padding: 1px 6px; "
            f"font-size: {regular_font_pt()}pt; {fill} }}"
            "QPushButton:checked { background: #4a7fd4; color: white; border-color: #3366cc; }"
            "QPushButton:hover { background: #dde; }")


class FieldMapWidget(QWidget):
    """Edit a field map: source columns on the left, one target drop box per schema field."""

    def __init__(self, field_map, available: list, column_values=None, parent=None):
        super().__init__(parent)
        self.field_map = field_map      # FieldMap being edited
        self.available = available      # the dataset's real column names
        self.column_values = column_values   # NWBDataset.column_values, once a source is scanned
        self._boxes = {}                # field name -> _TargetBox
        self._rows = {}                 # field name -> its QHBoxLayout
        self._extra = set()             # names of the wildcard fields, not in the schema
        self._selected: _TargetBox = None
        self._build()

    def _build(self):
        """Source list on the left, one drop box per schema field on the right."""
        root = QHBoxLayout(self)

        left = QVBoxLayout()
        left.addWidget(QLabel("Available columns"))
        self._source_host = QWidget()
        self._source_flow = FlowLayout(self._source_host, spacing=3)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(self._source_host)
        left.addWidget(area)
        root.addLayout(left, stretch=1)

        right = QVBoxLayout()
        right.addWidget(QLabel("Target fields  (* required)"))
        for field in self.field_map.schema:
            self._add_row(right, field)
        self._extra_rows = right          # extra fields append here, above the stretch
        right.addWidget(make_button("+ Extra field…", self._on_add_extra_btn))
        right.addStretch()
        root.addLayout(right, stretch=2)

        self.set_available(self.available)
        self.set_mapping(self.field_map.mapping)

    def _add_row(self, layout, field, extra: bool = False):
        """One target field's label + drop box; extra ones also get a remove button."""
        row = QHBoxLayout()
        row.addWidget(QLabel(field.name + (' *' if field.required else '')))
        box = _TargetBox(field, self._on_target_box_click, self._on_unassign_chip)
        box.setToolTip(field.note)
        row.addWidget(box, stretch=1)
        if extra:
            row.addWidget(make_button("✕", lambda: self._remove_extra(field.name), width=24))
            self._extra.add(field.name)
        if extra:
            layout.insertLayout(layout.count() - 2, row)   # above the button and the stretch
        else:
            layout.addLayout(row)
        self._boxes[field.name] = box
        self._rows[field.name] = row
        return box

    def _on_add_extra_btn(self):
        """Name a field the schema does not have; its values land in Neurons.metadata."""
        name = prompt_name(self, "Extra field", "Name for this metadata field:")
        if name is None:
            return
        if name in self._boxes:
            QMessageBox.information(self, "Extra field", f"'{name}' is already a field.")
            return
        field = Field(name, OPTIONAL, value_map=True,
                      note=f"carried into Neurons.metadata['{name}']")
        self._add_row(self._extra_rows, field, extra=True)

    def _remove_extra(self, name: str):
        row = self._rows.pop(name)
        while row.count():
            w = row.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
        self._extra_rows.removeItem(row)
        self._boxes.pop(name)
        self._extra.discard(name)
        self._restyle_chips()

    def set_available(self, columns: list):
        """Repopulate the source chips from a dataset's real column names."""
        self.available = list(columns)
        self._source_flow.clear_widgets()
        self._chips = {}
        for col in self.available:
            chip = chip_button(col, checkable=True)
            self._source_flow.addWidget(chip)
            chip.show()
            self._chips[col] = chip
        self._source_host.updateGeometry()
        self._restyle_chips()

    def _restyle_chips(self):
        """Gray a column already assigned somewhere — still reusable, just spoken for."""
        assigned = {c for box in self._boxes.values() for c in box.columns}
        for col, chip in self._chips.items():
            chip.setStyleSheet(_chip_ss('#e0e0e0', '#777') if col in assigned else _chip_ss())

    def set_mapping(self, mapping: dict):
        """Fill the target boxes from a {"target": "input"} dict, value maps included."""
        for name in list(self._extra):
            self._remove_extra(name)
        extra = mapping.get(FieldMap.EXTRA) or {}
        for name in extra:
            self._add_row(self._extra_rows,
                          Field(name, OPTIONAL, value_map=True,
                                note=f"carried into Neurons.metadata['{name}']"),
                          extra=True)
        mapping = {**{k: v for k, v in mapping.items() if k != FieldMap.EXTRA}, **extra}
        for name, box in self._boxes.items():
            value = mapping.get(name)
            if isinstance(value, dict):
                value, box.value_map = value.get('cols', value.get('col')), value.get('map') or {}
            else:
                box.value_map = {}
            cols = [] if value is None else ([value] if isinstance(value, str) else list(value))
            box.set_columns([c for c in cols if c in self.available])
            self._mark_unmapped(box)

    def _checked_chips(self) -> list:
        """Source chips currently ticked, in display order."""
        return [self._source_flow.itemAt(i).widget()
                for i in range(self._source_flow.count())
                if self._source_flow.itemAt(i).widget().isChecked()]

    def _on_target_box_click(self, box: '_TargetBox'):
        """Select this box, then move any ticked source chips into it."""
        if self._selected is not None:
            self._selected.set_selected(False)
        self._selected = box
        box.set_selected(True)
        picked = self._checked_chips()
        if not picked and box.needs_map:
            self._map_values(box)
            return
        if picked:
            cols = [c.text() for c in picked]
            box.set_columns(box.columns + cols if box.field.multi else cols[:1])
            for chip in picked:
                chip.setChecked(False)
            self._mark_unmapped(box)
            if box.needs_map:
                self._map_values(box)

    def _mark_unmapped(self, box: '_TargetBox'):
        """Amber the box while no value reaches the field — unmapped ones are ignored, not wrong."""
        if box.field.value_map and self.column_values and box.columns:
            values = self.column_values(box.columns[0])
            box.needs_map = not any(box.value_map.get(v, v) in box.field.values
                                    for v in values)
        box.restyle()
        self._restyle_chips()

    def _map_values(self, box: '_TargetBox'):
        """Open the value editor for the assigned column."""
        column = box.columns[0]
        edited = ValueMapEditor.edit(f"Map {column}", self.column_values(column),
                                     box.field.values, box.value_map, self)
        if edited is not None:
            box.value_map = edited
        self._mark_unmapped(box)

    def _on_unassign_chip(self, box: '_TargetBox', column: str):
        box.set_columns([c for c in box.columns if c != column])
        box.value_map = {}
        self._mark_unmapped(box)

    def mapping(self) -> dict:
        """The {"target": "input"} dict this widget describes, value maps included."""
        out = {name: box.binding() for name, box in self._boxes.items()
               if box.columns and name not in self._extra}
        extra = {name: self._boxes[name].binding() for name in self._extra
                 if self._boxes[name].columns}
        if extra:
            out[FieldMap.EXTRA] = extra
        return out


class AddProjectDialog(QDialog):
    """Add a project: pick the source folder, map the fields its sessions share, load them."""

    def __init__(self, nav: 'AppState', parent=None, draft: ProjectConfig = None):
        super().__init__(parent)
        self.nav = nav
        self._out = None
        self._dataset = None    # NWBDataset, set once a source folder is scanned
        self._rate_overrides: dict = {}
        self._rate_inferred = False
        self._editing = draft.name if (draft is not None and draft.built) else None
        self._verb = "Update" if self._editing else "Build"
        self.setWindowTitle(f"Edit Project — {self._editing}" if self._editing
                            else "Add Project")
        self._build()
        if draft is not None:
            self._restore_draft(draft)

    def _build(self):
        """Path row + FieldMapWidget + config options + Ok/Cancel."""
        self.resize(760, 620)
        lay = QVBoxLayout(self)

        row = QHBoxLayout()
        row.addWidget(QLabel("Name:"))
        self._name_edit = QLineEdit()
        row.addWidget(self._name_edit, stretch=1)
        row.addWidget(QLabel("Source:"))
        self._path_edit = QLineEdit()
        self._path_edit.setReadOnly(True)
        row.addWidget(self._path_edit, stretch=2)
        row.addWidget(make_button("Browse…", self._on_browse_btn))
        row.addWidget(QLabel("Format:"))
        self._format_combo = QComboBox()
        self._format_combo.addItem("NWB", NWBDataset)
        row.addWidget(self._format_combo)
        self._dataset_name = None      # the io.datasets module a prefill came from, if any
        row.addWidget(make_button("Prefill from dataset…", self._on_prefill_btn))
        lay.addLayout(row)

        self._map_widget = FieldMapWidget(FieldMap(UNITS_SCHEMA, {}, partial=True), [])
        box = QGroupBox("Fields to load")
        QVBoxLayout(box).addWidget(self._map_widget)

        opts = QScrollArea()
        opts.setWidgetResizable(True)
        host = QWidget()
        host_lay = QVBoxLayout(host)
        self._nd_opts = ConfigOptionsWidget(NeuronsDatasetConfig, "Neurons")
        self._nd_opts.add_row("sampling_rate", self._rate_row())   # how spike times are read
        self._ccg_opts = ConfigOptionsWidget(CCGConfig, "CCG")
        host_lay.addWidget(self._nd_opts)
        host_lay.addWidget(self._ccg_opts)
        opts.setWidget(host)

        sash = QSplitter(Qt.Orientation.Vertical)   # drag to trade field map for options
        sash.addWidget(box)
        sash.addWidget(opts)
        sash.setSizes([300, 300])
        lay.addWidget(sash, stretch=1)

        self._compute_check = QCheckBox("Compute CCGs after building")
        lay.addWidget(self._compute_check)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(f"{self._verb} project")
        bb.accepted.connect(self._on_accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _on_browse_btn(self):
        """Pick the project root (or one file), scan it, and refresh the field map widget."""
        path = QFileDialog.getExistingDirectory(self, "Choose project root")
        if not path:
            return
        if not self._name_edit.text().strip():
            self._name_edit.setText(os.path.basename(os.path.normpath(path)))
        self._scan_source(path)

    def _scan_source(self, path: str, mapping: dict = None):
        """Read every session's columns under *path*; *mapping* seeds the field map."""
        scanner = self._format_combo.currentData()
        self.setEnabled(False)
        self._dataset = scanner(path, on_progress=self._on_scan_progress)
        self.setEnabled(True)
        n = len(self._dataset.files)
        self._path_edit.setText(f"{path}   ({n} sessions, "
                                f"{len(self._dataset.input_fields)} fields)")
        self._map_widget.set_available(self._dataset.input_fields)
        self._map_widget.column_values = self._dataset.column_values
        self._map_widget.set_mapping(mapping or NWB_DEFAULT)
        self._nd_opts.set_choices('themes', self._dataset.themes)

    def _restore_draft(self, draft: ProjectConfig):
        """Refill the dialog from a saved-but-unbuilt header so the build can be finished."""
        self._name_edit.setText(draft.name)
        self._format_combo.setCurrentText(draft.format)
        self._dataset_name = draft.dataset
        self._rate_edit.setText('' if draft.sampling_rate is None else str(draft.sampling_rate))
        self._rate_inferred = draft.sampling_rate_inferred
        self._rate_overrides = dict(draft.sampling_rate_overrides)
        if draft.source:   # a ProcessData project has no scannable source to reread
            self._scan_source(draft.source, draft.fields)   # its own mapping, never a default
        for name, value in (draft.nd_conf or {}).items():
            self._nd_opts.set_value(name, value)

    def _rate_row(self) -> QWidget:
        """Sampling-rate box plus the button that recovers it from the spike times."""
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        self._rate_edit = QLineEdit()
        self._rate_edit.setFixedWidth(80)
        self._rate_edit.setPlaceholderText("derived")
        self._rate_edit.setToolTip("Clock the spike times quantize onto; blank derives per file")
        row.addWidget(self._rate_edit)
        row.addWidget(make_button("Derive", self._on_derive_rate_btn))
        row.addStretch()
        return w

    def _on_derive_rate_btn(self):
        """Read every file's clock: the signature rate, plus overrides for the odd ones."""
        if self._dataset is None:
            QMessageBox.information(self, "Sampling rate", "Choose a source folder first.")
            return
        # declared first: deriving one sorts every spike in the file
        rates, undeclared = {}, []
        for path in self._dataset.files:
            with NWBFile(path) as f:
                rate = f.declared_sampling_rate
            if rate:
                rates[self._dataset.naming(path)] = rate
            else:
                undeclared.append(path)
        inferred = False
        for i, path in enumerate(undeclared):
            self._path_edit.setText(f"deriving rate {i + 1}/{len(undeclared)}  {path.name}")
            QApplication.processEvents()
            with NWBFile(path) as f:
                rate = f.sampling_rate
            if rate is not None:
                rates[self._dataset.naming(path)] = rate
                inferred = True
        if not rates:
            QMessageBox.information(self, "Sampling rate",
                                    "These sessions have too few spikes to derive a rate.")
            return
        signature = Counter(rates.values()).most_common(1)[0][0]
        self._rate_overrides = {s: r for s, r in rates.items() if r != signature}
        self._rate_inferred = inferred
        self._rate_edit.setText(str(signature))
        if self._rate_overrides:
            QMessageBox.information(
                self, "Sampling rate",
                f"{signature:g} Hz for {len(rates) - len(self._rate_overrides)} sessions; "
                f"{len(self._rate_overrides)} recorded at a different clock:\n\n"
                + '\n'.join(f'{s}: {r:g} Hz' for s, r in self._rate_overrides.items()))

    def _on_prefill_btn(self):
        """Pick a known dataset and take its field map, value renames included."""
        names = [m.name for m in pkgutil.iter_modules(datasets.__path__)]
        name, ok = QInputDialog.getItem(self, "Prefill from dataset",
                                        "Dataset conventions:", names, 0, False)
        if ok and name:
            self._dataset_name = name
            self._map_widget.set_mapping(import_module(
                f'neuropy.io.datasets.{name}').FIELDS)

    def _on_scan_progress(self, i: int, total: int, path):
        self._path_edit.setText(f"scanning {i + 1}/{total}  {path.name}")
        QApplication.processEvents()

    def _on_accept(self):
        """Check the mapping against the schema and store the build spec in _out."""
        name = self._name_edit.text().strip()
        if not name or self._dataset is None:
            QMessageBox.information(self, f"{self._verb} project",
                                    "A project name and a source folder are both required.")
            return
        existing = ProjectConfig(name=name)
        if os.path.isfile(existing.save_path() + '.json'):
            existing.load()
        # A header with no build behind it is a failed attempt, not a project. Rebuilding
        # the one being edited is the point; colliding with a different one is not.
        if existing.built and name != self._editing:
            QMessageBox.information(self, f"{self._verb} project",
                                    f"Project '{name}' already exists "
                                    f"({len(existing.session_names)} sessions, built {existing.built_at}).")
            return
        try:
            field_map = FieldMap(UNITS_SCHEMA, self._map_widget.mapping())
        except ValueError as e:
            QMessageBox.information(self, "Fields to load", str(e))
            return
        sessions = self._dataset.sessions(field_map)
        if not sessions:
            QMessageBox.information(self, f"{self._verb} project",
                                    "No session supplies every required field.\n\n"
                                    + self._dataset.report(field_map))
            return
        if QMessageBox.question(self, f"{self._verb} project",
                                self._dataset.report(field_map)
                                + f"\n\n{self._verb} the project?"
                                ) != QMessageBox.StandardButton.Yes:
            return
        header = ProjectConfig(name=name, source=str(self._dataset.path),
                               format=self._format_combo.currentText(),
                               dataset=self._dataset_name,
                               fields=field_map.mapping,
                               nd_conf=self._nd_opts.values(),
                               sampling_rate=float(self._rate_edit.text() or 0) or None,
                               sampling_rate_inferred=self._rate_inferred,
                               sampling_rate_overrides=self._rate_overrides)
        # The build runs after this dialog closes, so it can report into the
        # window's status bar instead of freezing a modal.
        self._out = (header, CCGConfig(name=name, **self._ccg_opts.values()),
                     self._compute_check.isChecked())
        self.accept()

    @classmethod
    def show(cls, nav, parent=None, draft: ProjectConfig = None):
        """Run the dialog; returns ``(header, ccg_conf, compute)`` or None if cancelled."""
        dlg = cls(nav, parent, draft)
        dlg.exec()
        return dlg._out


class SettingsDialog(QDialog):
    """Settings > Settings — modal wrapper around SettingsTabs."""

    def __init__(self, ui, parent=None):
        super().__init__(parent)
        self._ui = ui
        self.setWindowTitle("Settings")
        self.resize(480, 340)
        root = QVBoxLayout(self)
        nav = SideNavPanel(self, min_width=120, nav_width=160)
        self._settings = SettingsTabs(ui, nav)
        root.addWidget(nav)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

    def _on_accept(self):
        self._settings.apply()
        self.accept()

    @classmethod
    def show(cls, ui, parent=None):
        dlg = cls(ui, parent)
        dlg.exec()
