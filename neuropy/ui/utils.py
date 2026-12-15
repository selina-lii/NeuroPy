"""Reusable Qt widgets shared across NeuroPy UI panels.

Chip buttons, cycle buttons, flow layout, collapsible sections — all panels
import from here so identical widgets don't diverge across files.

Also: CheckboxVar / LabelVar / LineEditVar — tk var .get()/.set() shims for Qt widgets.
PairListWidget — QListWidget with tkinter-compat helpers and key forwarding.
"""
from __future__ import annotations

import inspect
import math
import os
from dataclasses import dataclass, fields
from typing import Any, Callable, TYPE_CHECKING

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from pyqtgraph.Qt.QtCore import Qt
from pyqtgraph.Qt.QtGui import QColor, QBrush, QFont
from pyqtgraph.Qt.QtCore import Signal
from pyqtgraph.Qt.QtWidgets import (
    QApplication, QAbstractItemView, QCheckBox, QColorDialog, QDialog, QDialogButtonBox,
    QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QPushButton, QScrollArea,
    QSizePolicy, QSlider,
    QToolButton, QVBoxLayout, QWidget, QFrame,
    QSplitter, QStackedWidget, QComboBox, QCompleter, QInputDialog,
    QMessageBox, QTableWidget, QTableWidgetItem,
    QButtonGroup, QRadioButton,
)

from neuropy.analyses.utils import group_display
from neuropy.ui.ui_common import qt_dark_mode

if TYPE_CHECKING:
    from neuropy.ui.pair_selection_panel import LeftPanel


# Platform primary shortcut modifier: Cmd on macOS, Ctrl elsewhere. Qt maps macOS Cmd →
# ControlModifier; we accept Meta too so the physical Cmd key always registers regardless of
# Qt's Ctrl/Meta swap. Single source of truth for every "Ctrl-click" style shortcut.
PRIMARY_MODIFIER = Qt.ControlModifier | Qt.MetaModifier


def has_primary_modifier(mods) -> bool:
    """True if the platform primary modifier (Cmd on macOS, Ctrl elsewhere) is held."""
    return bool(mods & PRIMARY_MODIFIER)


def prompt_name(parent, title: str, label: str, default: str = '') -> str | None:
    """Ask for a name; None when cancelled or left blank, so callers test one thing."""
    text, ok = QInputDialog.getText(parent, title, label, text=default)
    return text.strip() if ok and text.strip() else None


class ConfigBound:
    """Widgets that round-trip a dataclass through `_BIND` = {field: (get, set)}."""
    _CONFIG: type = None
    _BIND: dict = {}

    @property
    def config(self):
        return self._CONFIG(**{f.name: self._BIND[f.name][0](self)
                               for f in fields(self._CONFIG) if f.name in self._BIND})

    def apply(self, cfg) -> None:
        for f in fields(type(cfg)):
            if f.name in self._BIND:
                self._BIND[f.name][1](self, getattr(cfg, f.name))


class CheckboxVar:
    """Wrap QCheckBox with .get()/.set() like tk.BooleanVar."""

    def __init__(self, cb: 'QCheckBox'):
        self._cb = cb

    def get(self) -> bool:
        return self._cb.isChecked()

    def set(self, v: bool):
        self._cb.setChecked(bool(v))


class LabelVar:
    """Wrap QLabel with .get()/.set() like tk.StringVar."""

    def __init__(self, label: 'QLabel'):
        self._lbl = label

    def get(self) -> str:
        return self._lbl.text()

    def set(self, v: str):
        self._lbl.setText(v)


class LineEditVar:
    """Wrap QLineEdit with .get()/.set() like tk.StringVar."""

    def __init__(self, entry: 'QLineEdit'):
        self._entry = entry

    def get(self) -> str:
        return self._entry.text()

    def set(self, v: str):
        self._entry.setText(v)

    def trace_add(self, *_):
        pass   # connect to QLineEdit.textChanged directly



class PairListWidget(QListWidget):
    """QListWidget with tkinter-compat helpers and key forwarding to LeftPanel."""

    def __init__(self, panel: 'LeftPanel', parent: QWidget = None):
        super().__init__(parent)
        self._panel = panel
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        _mf = QFont()
        _mf.setStyleHint(QFont.StyleHint.Monospace)
        _mf.setPointSize(9)
        self.setFont(_mf)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setUniformItemSizes(True)
        if qt_dark_mode():
            self.setStyleSheet(
                "QListWidget { color: #ffffff; background: #1e1e1e; }"
                "QListWidget::item:selected { background: #3366cc; color: #ffffff; }"
            )

    def curselection(self) -> tuple:
        return tuple(sorted(self.row(it) for it in self.selectedItems()))

    def size(self) -> int:
        return self.count()

    def get(self, i: int) -> str:
        it = self.item(i)
        return it.text() if it else ''

    def yview(self) -> tuple:
        sb = self.verticalScrollBar()
        frac = sb.value() / sb.maximum() if sb.maximum() else 0.0
        return (frac, frac)

    def yview_moveto(self, frac: float):
        sb = self.verticalScrollBar()
        sb.setValue(int(frac * sb.maximum()))

    def see(self, i: int):
        it = self.item(i)
        if it:
            self.scrollToItem(it)

    def selection_clear(self, _a=None, _b=None):
        self.clearSelection()

    def selection_set(self, i: int):
        it = self.item(i)
        if it:
            it.setSelected(True)

    def activate(self, i: int):
        it = self.item(i)
        if it:
            self.setCurrentItem(it)

    def nearest(self, y: int) -> int:
        it = self.itemAt(0, y)
        return self.row(it) if it else max(0, self.count() - 1)

    def selection_includes(self, i: int) -> bool:
        it = self.item(i)
        return it is not None and it.isSelected()

    def itemconfig(self, i: int, **kw):
        it = self.item(i)
        if it is None:
            return
        bg = kw.get('background') or kw.get('selectbackground')
        fg = kw.get('foreground') or kw.get('selectforeground')
        if bg:
            it.setBackground(QBrush(QColor(bg)))
        elif 'background' in kw:
            it.setBackground(QBrush())
        if fg:
            it.setForeground(QBrush(QColor(fg)))
        elif 'foreground' in kw:
            it.setForeground(QBrush())

    def keyPressEvent(self, event):
        key = event.key()
        mods = event.modifiers()   # per-event modifiers: reliable on macOS, unlike the global state
        primary = has_primary_modifier(mods)

        if key == Qt.Key_Space and self._panel.slide_pick():
            return
        if key in (Qt.Key_Up, Qt.Key_Down):
            if self._panel.slide_thru_ccg_deck(self, key, event.isAutoRepeat()):
                return
            super().keyPressEvent(event)
            self._panel._on_arrow_key()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter):
            self._panel._on_enter_key(self)
            return
        if key in (Qt.Key_Delete, Qt.Key_Backspace) and not primary:
            self._panel._on_delete_pair()
            return
        self._panel._on_list_key(event)
        event.accept()

    def keyReleaseEvent(self, event):
        super().keyReleaseEvent(event)
        if event.key() == Qt.Key_Shift:
            self._panel._on_shift_released()

    def focusOutEvent(self, event):
        # a release delivered elsewhere would leave the held batch unsorted
        super().focusOutEvent(event)
        self._panel._on_shift_released()


_SHIFT_DIGITS = {
    Qt.Key_Exclam: '1', Qt.Key_At: '2', Qt.Key_NumberSign: '3', Qt.Key_Dollar: '4',
    Qt.Key_Percent: '5', Qt.Key_AsciiCircum: '6', Qt.Key_Ampersand: '7',
    Qt.Key_Asterisk: '8', Qt.Key_ParenLeft: '9', Qt.Key_ParenRight: '0',
}


def hotkey_char(event) -> str | None:
    """The group-hotkey char an unmodified key event names — shifted digits mapped back."""
    if has_primary_modifier(event.modifiers()):
        return None
    key = event.key()
    if Qt.Key_A <= key <= Qt.Key_Z:
        return chr(key).lower()
    if Qt.Key_0 <= key <= Qt.Key_9:
        return chr(key)
    return _SHIFT_DIGITS.get(key)


class HotkeyTagFilter(QtCore.QObject):
    """Pair-list keys for a table standing in for the pair list, which would otherwise swallow them."""

    def __init__(self, table, tag, delete=None, admit=None):
        super().__init__(table)
        self._tag = tag          # hotkey char -> True once handled
        self._delete = delete    # Delete/Backspace, as in PairListWidget
        self._admit = admit      # Return/Enter, for a table that accepts rows
        table.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:
        if event.type() != QtCore.QEvent.Type.KeyPress:
            return False
        if (self._admit is not None
                and event.key() in (Qt.Key_Return, Qt.Key_Enter)
                and not has_primary_modifier(event.modifiers())):
            return bool(self._admit())
        if (self._delete is not None
                and event.key() in (Qt.Key_Delete, Qt.Key_Backspace)
                and not has_primary_modifier(event.modifiers())):
            return bool(self._delete())
        char = hotkey_char(event)
        if char is None:
            return False
        return bool(self._tag(char))


class ShowDeferral(QtCore.QObject):
    """Wrapped slots run now on a visible widget, else once, with their latest args, when it is shown."""

    def __init__(self, widget: QWidget):
        super().__init__(widget)
        self._widget, self._pending = widget, {}
        widget.installEventFilter(self)

    def wrap(self, fn: Callable) -> Callable:
        return lambda *a: fn(*a) if self._widget.isVisible() else self._pending.update({fn: a})

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QtCore.QEvent.Type.Show:
            pending, self._pending = self._pending, {}
            for fn, a in pending.items():
                fn(*a)
        return False


def chip_button(label: str, checkable: bool = True, checked: bool = False,
                parent=None) -> 'QPushButton':
    """Flat toggleable chip-style QPushButton."""
    btn = QPushButton(label, parent)
    btn.setCheckable(checkable)
    btn.setChecked(checked)
    btn.setFlat(False)
    btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    btn.setStyleSheet(
        f"QPushButton {{ border: 1px solid #aaa; border-radius: 3px; padding: 1px 6px; "
        f"font-size: {regular_font_pt()}pt; }}"
        "QPushButton:checked { background: #4a7fd4; color: white; border-color: #3366cc; }"
        "QPushButton:hover { background: #dde; }"
    )
    return btn


class RangeListWidget(QWidget):
    """Editable list of lag intervals in ms; blank or ±inf is the window edge, and one row always stays."""

    changed = Signal()

    def __init__(self, label: str, intervals=((None, None),), parent=None):
        super().__init__(parent)
        self._label = label
        self._rows: list = []   # (host, start box, end box)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(2)
        self.set_intervals(intervals)

    def set_intervals(self, intervals) -> None:
        """Replace the rows with *intervals*, (start, end) in seconds with None where open."""
        for host, *_ in self._rows:
            host.setParent(None)
            host.deleteLater()
        self._rows = []
        for start, end in (list(intervals) or [(None, None)]):
            self._add_row(start, end)

    def _add_row(self, start=None, end=None):
        host = QWidget()
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        boxes = []
        for v in (start, end):
            box = QLineEdit('' if v is None else f"{v * 1000.0:g}")
            box.setFixedWidth(44)
            box.setPlaceholderText("inf")
            box.editingFinished.connect(self.changed)
            boxes.append(box)
        for w in (QLabel(f"{self._label}:"), boxes[0], QLabel("–"), boxes[1], QLabel("ms")):
            row.addWidget(w)
        add_btn = chip_button("+")
        add_btn.clicked.connect(lambda: (self._add_row(), self.changed.emit()))
        row.addWidget(add_btn)
        if self._rows:
            del_btn = chip_button("−")
            del_btn.clicked.connect(lambda: self._delete_row(host))
            row.addWidget(del_btn)
        row.addStretch()
        self._rows.append((host, *boxes))
        self._lay.addWidget(host)

    def _delete_row(self, host: QWidget):
        self._rows = [r for r in self._rows if r[0] is not host]
        host.setParent(None)
        host.deleteLater()
        self.changed.emit()

    @property
    def intervals(self) -> list:
        """[(start, end)] in seconds, None where the bound is open."""
        def parse(box):
            try:
                v = float(box.text())
            except ValueError:
                return None
            return None if math.isinf(v) else v / 1000.0
        return [(parse(a), parse(b)) for _host, a, b in self._rows]


class TagChip(QLabel):
    """Display-only Finder-style tag pill: filled rounded label, full outline.

    Empty *color* → transparent fill with a dashed border (special/uncoloured
    tags, which cannot be tinted).
    """

    RADIUS, PAD, GAP = 6, 5, 4   # pill corner radius; text padding; gap between pills

    def __init__(self, text: str, color: str = '', parent=None):
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.set_color(color)

    @staticmethod
    def tint(color: str):
        """(fill, fg, border) QColors for a tag pill; empty → transparent+dashed."""
        if not color:
            return QColor(Qt.transparent), QColor('#888'), QColor('#999')
        c = QColor(color)
        lum = (c.red() * 299 + c.green() * 587 + c.blue() * 114) / 1000
        return c, QColor('#000' if lum > 140 else '#fff'), c.darker(130)

    def set_color(self, color: str) -> None:
        fill, fg, border = self.tint(color)
        style = (f"background: transparent; border: 1px dashed {border.name()};" if not color
                 else f"background: {fill.name()}; color: {fg.name()}; "
                      f"border: 1px solid {border.name()};")
        self.setStyleSheet(f"QLabel {{ border-radius: {self.RADIUS}px; padding: 0px {self.PAD+1}px; "
                           f"font-size: {regular_font_pt()}pt; {style} }}")


def make_combo(items: list[str], width: int, current: str = None) -> 'QComboBox':
    """Fixed-width QComboBox pre-filled with items (and optional current selection)."""
    cb = QComboBox()
    cb.addItems(items)
    if current:
        cb.setCurrentText(current)
    cb.setFixedWidth(width)
    return cb


class AddableDropdown(QComboBox):
    """Dropdown whose last row is 'Add <name>…'; picking it calls on_add instead of selecting."""

    ADD_MARKER = object()   # itemData marking the trailing Add row

    def __init__(self, name: str, on_add: Callable[[], None] = None, width: int = None):
        super().__init__()
        self.name = name
        self.on_add = on_add   # None -> no Add row (fixed enum, e.g. conn type)
        self._prev_index = -1
        if width:
            self.setMinimumWidth(width)
        self.currentIndexChanged.connect(self._on_current_index_changed)

    def set_items(self, items: list, data: list = None) -> None:
        """Replace all rows (optionally with per-row itemData) and re-append the Add row."""
        self.clear()
        for i, text in enumerate(items):
            self.addItem(text, data[i] if data else None)
        self.append_add_row()

    def append_add_row(self) -> None:
        """Separator + Add row at the end; only needed when not using set_items."""
        if self.on_add is None:
            return
        self.insertSeparator(self.count())
        self.addItem(f"＋ Add {self.name}…", self.ADD_MARKER)

    def is_add_row(self, index: int) -> bool:
        return index >= 0 and self.itemData(index) is self.ADD_MARKER

    def _on_current_index_changed(self, index: int):
        if not self.is_add_row(index):
            self._prev_index = index
            return
        self.blockSignals(True)
        self.setCurrentIndex(self._prev_index)
        self.blockSignals(False)
        self.on_add()


class MetricInput(QWidget):
    """Label + free-text number (suggestions autocomplete, don't restrict) + unit dropdown."""

    def __init__(self, label: str, units: list, default: str = "0",
                 suggestions: list = None, input_width: int = 50, unit_width: int = 55,
                 parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        if label:
            lay.addWidget(QLabel(label))
        self.input = QLineEdit(default)
        self.input.setFixedWidth(input_width)
        self.input.setCompleter(QCompleter([str(s) for s in (suggestions or [])], self))
        lay.addWidget(self.input)
        self.unit_combo = QComboBox()
        self.unit_combo.addItems([str(u) for u in units])
        self.unit_combo.setFixedWidth(unit_width)
        lay.addWidget(self.unit_combo)
        self._stretch = QtWidgets.QSpacerItem(0, 0, QtWidgets.QSizePolicy.Policy.Expanding,
                                              QtWidgets.QSizePolicy.Policy.Minimum)
        lay.addSpacerItem(self._stretch)

    def pack(self) -> 'MetricInput':
        """Drop the trailing stretch so this sits flush against the next widget in a row."""
        self.layout().removeItem(self._stretch)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        return self

    def value(self) -> tuple:
        """(number, unit); number is 0.0 when the box holds no valid float."""
        try:
            return float(self.input.text()), self.unit_combo.currentText()
        except ValueError:
            return 0.0, self.unit_combo.currentText()

    def set_value(self, number, unit: str = None) -> None:
        self.input.setText(str(number))
        if unit is not None:
            self.unit_combo.setCurrentText(unit)


MOVE_STEPS = (('⤒', -10**6), ('▲', -1), ('▼', 1), ('⤓', 10**6))   # top, up, down, bottom


def move_buttons(on_step) -> list:
    """Top/up/down/bottom buttons, each calling *on_step* with its shift (pairs with analyses.utils.moved)."""
    return [make_button(text, lambda *_, s=step: on_step(s), width=28) for text, step in MOVE_STEPS]


def make_button(text: str, slot, width: int = None) -> 'QPushButton':
    """QPushButton wired to slot, optionally fixed-width."""
    b = QPushButton(text)
    b.clicked.connect(slot)
    if width:
        b.setFixedWidth(width)
    return b


def sync_follow_column(pickers: list) -> None:
    """Each following picker mirrors the nearest one above it that is not following.

    The top picker is freed if locked: all following would leave no one to follow."""
    if pickers and pickers[0].following:
        pickers[0].set_following(False)
    for i, p in enumerate(pickers):
        p.set_leader(next((q for q in reversed(pickers[:i]) if not q.following), None)
                     if p.following else None)


FAMILY_PREFIX = '⊞ '   # marks a segment family among plain segments in pickers
_MEMBER_ROLE = Qt.ItemDataRole.UserRole + 1   # a family member's row, folded under its family


def fold_families(items: list, families: dict) -> list:
    """*items* with each family whose members are all there folded into its picker item, at its first member's place."""
    owner = {m: f for f, ms in families.items() if ms and set(ms) <= set(items) for m in ms}
    out = []
    for x in items:
        y = FAMILY_PREFIX + owner[x] if x in owner else x
        if y not in out:
            out.append(y)
    return out


class ListPickerButton(QPushButton):
    """Button that opens a multi-select dialog. Text auto-summarizes selection."""
    selection_changed = Signal(list)
    follow_toggled = Signal()

    def __init__(self, title: str, items: list[str] = (), plural: str = "items",
                 refresh_provider=None, select_all_when_empty: bool = True,
                 add_name: str = None, ordered: bool = False, followable: bool = False,
                 single: bool = False, disabled_items=(), display=None, families=None, parent=None):
        super().__init__(parent)
        self._display = display or (lambda item: ('', item))   # item -> (section, shown text)
        self._families = families or dict   # () -> {family: members}; members fold under the family's row
        self._single = single                       # one choice: no Select all/none, picking closes
        self._disabled = set(disabled_items)        # listed but unpickable
        self._leader = None
        self._follow_btn = None
        if followable:
            lay = QHBoxLayout(self)
            lay.setContentsMargins(0, 0, 2, 0)
            lay.addStretch(1)
            self._follow_btn = chip_button('⇪', parent=self)
            self._follow_btn.setFixedSize(18, 16)
            self._follow_btn.setToolTip('Follow the nearest row above that is not following')
            self._follow_btn.toggled.connect(lambda _: self.follow_toggled.emit())
            lay.addWidget(self._follow_btn)
        self._title  = title
        self._plural = plural
        self._items: list[str] = list(items)
        self._select_all_when_empty = select_all_when_empty and not single
        self._selected: list[str] = list(items) if self._select_all_when_empty else []
        self._refresh_provider = refresh_provider   # callable → fresh item list, or None
        self._add_name = add_name                   # non-None → dialog offers "Add <name>…"
        self._ordered = ordered                     # drag to reorder; selection keeps list order
        self._update_label()
        self.clicked.connect(self._open_dialog)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_disabled(self, items) -> None:
        """Options still listed but unpickable."""
        self._disabled = set(items)

    def set_items(self, items: list[str], keep_selection: bool = True):
        prev = list(self._selected) if keep_selection else []
        self._items = list(items)
        self._selected = [x for x in prev if x in self._items]   # keeps the pick order
        if not self._selected and self._select_all_when_empty:
            self._selected = list(items)
        self._update_label()

    def add_items(self, items: list[str]):
        """Offer more choices alongside the ones already listed, keeping order."""
        self._items += [x for x in items if x not in self._items]
        self._update_label()

    def set_selected(self, selected: list[str]):
        # A selection IS an order — the order things were picked in — so it is taken as given.
        self._selected = [x for x in selected if x in self._items]
        if not self._selected and self._select_all_when_empty:
            self._selected = list(self._items)
        self._update_label()

    @property
    def selected(self) -> list[str]:
        return list(self._selected)

    @property
    def following(self) -> bool:
        return self._follow_btn is not None and self._follow_btn.isChecked()

    def set_following(self, value: bool) -> None:
        if self._follow_btn is not None:
            self._follow_btn.blockSignals(True)
            self._follow_btn.setChecked(bool(value))
            self._follow_btn.blockSignals(False)

    def set_leader(self, leader: 'ListPickerButton | None') -> None:
        """Mirror *leader*'s selection while it is set; None frees this picker."""
        if leader is not self._leader:
            if self._leader is not None:
                self._leader.selection_changed.disconnect(self._on_leader_changed)
            self._leader = leader
            if leader is not None:
                leader.selection_changed.connect(self._on_leader_changed)
        # not setEnabled: the follow chip is a child, and disabling it would trap the row
        self.setStyleSheet('' if leader is None else 'color: #999;')
        if leader is not None:
            self._on_leader_changed(leader.selected)

    def _on_leader_changed(self, selected: list) -> None:
        self.set_selected(selected)
        self.selection_changed.emit(self._selected)   # a follower of this one chains on

    def _open_dialog(self):
        if self._leader is not None:   # a follower's selection is its leader's to set
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(self._title)
        dlg.resize(260, 320)
        lay = QVBoxLayout(dlg)
        lst = QListWidget()
        lst.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection if self._single
                             else QAbstractItemView.SelectionMode.ExtendedSelection)
        if self._ordered:
            lst.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
            lay.addWidget(QLabel("Drag to set the order they run in."))

        def _value(i):
            return lst.item(i).data(Qt.ItemDataRole.UserRole)

        def _populate():
            keep = {_value(i) for i in range(lst.count())
                    if lst.item(i).isSelected()} or set(self._selected)
            lst.clear()
            # Ordered pickers list the chosen items first, in their run order, so
            # the sequence reads off the top of the list.
            items = ([x for x in self._selected if x in self._items]
                     + [x for x in self._items if x not in self._selected]
                     if self._ordered else self._items)
            fams = {FAMILY_PREFIX + f: [m for m in ms if m in items] for f, ms in self._families().items()
                    if FAMILY_PREFIX + f in items}
            folded = {m for ms in fams.values() for m in ms}
            section = ''

            def _add(item, text, hidden=False):
                it = QListWidgetItem(text)
                it.setData(Qt.ItemDataRole.UserRole, item)
                it.setData(_MEMBER_ROLE, hidden)
                if item in self._disabled:
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                lst.addItem(it)
                it.setHidden(hidden)
                if item in keep and item not in self._disabled:
                    it.setSelected(True)

            for item in items:
                if item in folded:
                    continue
                sec, text = self._display(item)
                if sec != section:
                    section = sec
                    header = QListWidgetItem(f"─── {sec} ───")
                    header.setFlags(Qt.ItemFlag.NoItemFlags)
                    lst.addItem(header)
                _add(item, f"{text} ({len(fams[item])})" if item in fams else text)
                for m in fams.get(item, []):
                    _add(m, f"      {self._display(m)[1]}", hidden=True)
            members_check.toggled.emit(members_check.isChecked())

        # Selection order is the stored order, so a later pick stacks after an earlier one.
        click_order = [x for x in self._selected if x in self._items]

        def _on_selection_changed():
            live = [_value(i) for i in range(lst.count()) if lst.item(i).isSelected()]
            click_order[:] = [x for x in click_order if x in set(live)]
            click_order.extend(x for x in live if x not in click_order)

        members_check = QCheckBox("show family members")
        members_check.toggled.connect(lambda on: [lst.item(i).setHidden(not on) for i in range(lst.count())
                                                  if lst.item(i).data(_MEMBER_ROLE)])
        _populate()
        lst.itemSelectionChanged.connect(_on_selection_changed)
        lay.addWidget(lst)
        if self._families():
            lay.addWidget(members_check)
        btns = QHBoxLayout()
        if not self._single:
            sel_all = QPushButton("Select all")
            sel_none = QPushButton("Select none")
            sel_all.clicked.connect(lst.selectAll)
            sel_none.clicked.connect(lst.clearSelection)
            btns.addWidget(sel_all); btns.addWidget(sel_none)
        if self._refresh_provider is not None:
            def _refresh():
                self._items = list(self._refresh_provider())
                _populate()
            refresh_btn = QPushButton("Refresh")
            refresh_btn.clicked.connect(_refresh)
            btns.addWidget(refresh_btn)
        if self._add_name is not None:
            def _add():
                """Append a label the source didn't offer, pre-selected."""
                text = QInputDialog.getText(dlg, f"Add {self._add_name}",
                                            f"New {self._add_name}:")[0].strip()
                if text and text not in self._items:
                    self._items.append(text)
                    _populate()
                    lst.item(lst.count() - 1).setSelected(True)
            btns.addWidget(make_button(f"Add {self._add_name}…", _add))
        btns.addStretch()
        apply_btn = QPushButton("Apply")
        cancel_btn = QPushButton("Cancel")
        apply_btn.setDefault(True)   # Enter → apply
        apply_btn.setAutoDefault(True)
        btns.addWidget(apply_btn); btns.addWidget(cancel_btn)
        lay.addLayout(btns)
        apply_btn.clicked.connect(dlg.accept)
        cancel_btn.clicked.connect(dlg.reject)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            # an ordered picker's order is the list itself, set by dragging
            self._selected = ([_value(i) for i in range(lst.count())
                               if lst.item(i).isSelected()] if self._ordered
                              else list(click_order))
            if not self._selected and self._select_all_when_empty:
                self._selected = list(self._items)
            self._update_label()
            self.selection_changed.emit(self._selected)

    def _update_label(self):
        n, total = len(self._selected), len(self._items)
        fams = self._families() if n else {}
        shown = [self._display(x)[1] + (f" ×{len(fams[x.removeprefix(FAMILY_PREFIX)])}" if x.removeprefix(FAMILY_PREFIX) in fams
                                        and x not in self._selected else '')
                 for x in fold_families(self._selected, fams)]
        if self._single:
            self.setText(self._display(self._selected[0])[1] if n else f"{self._title}: None")
        elif n == 0 and not self._select_all_when_empty:
            self.setText(f"{self._title}: None")
        elif n == 0 or n == total:
            self.setText(f"{self._title}: All")
        elif len(shown) <= 2:
            self.setText(', '.join(shown))
        else:
            self.setText(f"{self._title}: {len(shown)} {self._plural}")


@dataclass(frozen=True)
class ScopeField:
    """One picker of a ScopePicker; the options are ListPickerButton's own."""
    key: str
    label: str
    plural: str
    provider: Callable
    single: bool = False
    followable: bool = False
    add_name: str = None
    disabled: tuple = ()
    select_all_when_empty: bool = True
    all_option: bool = False   # lead with '(all)'; it, or nothing picked, reads as every option
    display: Callable = None   # item -> (section, shown text); see ListPickerButton
    families: Callable = None  # () -> {family: members}; see ListPickerButton
    picker: Callable = None    # ListPickerButton subclass factory, e.g. a rule picker; None = plain list


ALL_OPTION = '(all)'


class ScopePicker(QWidget):
    """A row of ListPickerButtons, one per ScopeField: the scope a compute or a test runs over."""

    selection_changed = Signal()

    def __init__(self, fields_: list, *, labelled: bool = True, parent=None):
        super().__init__(parent)
        self._fields = {f.key: f for f in fields_}
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.pickers: dict = {}
        for f in fields_:
            items = self._items_of(f)
            p = (f.picker or ListPickerButton)(f.label, items(), plural=f.plural, refresh_provider=items,
                                 select_all_when_empty=f.select_all_when_empty,
                                 add_name=f.add_name, followable=f.followable,
                                 single=f.single, disabled_items=f.disabled, display=f.display,
                                 families=f.families)
            p.selection_changed.connect(lambda *_: self.selection_changed.emit())
            if f.all_option:
                p.set_selected([ALL_OPTION])
            if labelled:
                lay.addWidget(QLabel(f.label))
            lay.addWidget(p)
            self.pickers[f.key] = p
        if labelled:
            lay.addStretch()

    @staticmethod
    def _items_of(f: ScopeField) -> Callable:
        return (lambda: [ALL_OPTION] + list(f.provider())) if f.all_option else f.provider

    @property
    def selected(self) -> dict:
        """Picked options per field; an '(all)' field resolves to every option it offers."""
        out = {}
        for k, p in self.pickers.items():
            f, sel = self._fields[k], p.selected
            out[k] = list(f.provider()) if f.all_option and (not sel or ALL_OPTION in sel) else sel
        return out

    def set_selected(self, selection: dict) -> None:
        for k, v in selection.items():
            self.pickers[k].set_selected(list(v))

    def refresh(self) -> None:
        for k, p in self.pickers.items():
            p.set_items(self._items_of(self._fields[k])(), keep_selection=True)


_UNIT_SEC = {'s': 1.0, 'ms': 1e-3}
_BLANK = object()   # number box left empty -> omit the kwarg, let __init__'s default win


def _make_multi(choices, default, name):
    """None choices mean the source scan fills this row, so the user may also add to it."""
    picker = ListPickerButton('', choices or [], select_all_when_empty=False,
                              add_name=None if choices else name.rstrip('s'))
    picker.set_selected(default or [])
    return picker


def _make_choice(choices, default, name):
    """Choices carry their real value as itemData, so non-str options survive the round trip."""
    combo = QComboBox()
    for c in choices:
        combo.addItem('auto' if c is None else str(c), c)
    combo.setCurrentIndex(max(0, choices.index(default) if default in choices else 0))
    return combo


def _make_bool(choices, default, name):
    cb = QCheckBox()
    cb.setChecked(bool(default))
    return cb


def _make_metric(units, default, name):
    text = '' if default is None else str(default / _UNIT_SEC[units[0]])
    return MetricInput('', units, default=text, input_width=70)


def _make_number(choices, default, name):
    edit = QLineEdit('' if default is None else str(default))
    edit.setFixedWidth(70)
    return edit


def _read_metric(w):
    if not w.input.text().strip():
        return _BLANK
    number, unit = w.value()
    return number * _UNIT_SEC[unit]


def _read_number(w, cast):
    return cast(w.text()) if w.text().strip() else _BLANK


# _options kind -> (build the editor, read it back)
_OPTION_KINDS = {
    'multi':  (_make_multi,   lambda w: w.selected),
    'choice': (_make_choice,  lambda w: w.currentData()),
    'bool':   (_make_bool,    lambda w: w.isChecked()),
    'metric': (_make_metric,  _read_metric),
    'int':    (_make_number,  lambda w: _read_number(w, int)),
    'float':  (_make_number,  lambda w: _read_number(w, float)),
}


class ConfigOptionsWidget(QGroupBox):
    """Form built from a Config subclass's _options; values() feeds its constructor."""

    def __init__(self, conf_cls, title: str = None, parent=None, names: tuple = None):
        super().__init__(title or conf_cls.__name__, parent)
        self.conf_cls = conf_cls
        self._rows = {}     # init-param name -> (reader, widget)
        defaults = {n: p.default for n, p
                    in inspect.signature(conf_cls.__init__).parameters.items()}
        form = QVBoxLayout(self)
        form.setSpacing(3)
        for name, (kind, choices) in conf_cls._options.items():
            if names is not None and name not in names:
                continue
            make, read = _OPTION_KINDS[kind]
            w = make(choices, defaults.get(name), name)
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{name}:"))
            row.addWidget(w)
            row.addStretch()
            form.addLayout(row)
            self._rows[name] = (read, w)

    def add_row(self, label: str, widget: QWidget) -> None:
        """Append a caller-built row — for a setting the config exposes no _options entry for."""
        row = QHBoxLayout()
        row.addWidget(QLabel(f"{label}:"))
        row.addWidget(widget)
        row.addStretch()
        self.layout().addLayout(row)

    def set_choices(self, name: str, choices: list) -> None:
        """Feed a discovered row the labels a source scan found."""
        self._rows[name][1].set_items(choices)

    def set_value(self, name: str, value) -> None:
        """Put a stored value back into its row — the inverse of values()."""
        w = self._rows[name][1]
        if isinstance(w, ListPickerButton):
            w.add_items(value or [])   # a stored choice the scan didn't offer is still valid
            w.set_selected(value or [])
        elif isinstance(w, QComboBox):
            w.setCurrentIndex(max(0, w.findData(value)))
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, MetricInput):
            w.set_value(value / _UNIT_SEC[w.unit_combo.currentText()])
        else:
            w.setText('' if value is None else str(value))

    def values(self) -> dict:
        """Kwargs for conf_cls(**values()); a blank number box falls back to the default."""
        vals = ((name, read(w)) for name, (read, w) in self._rows.items())
        return {name: v for name, v in vals if v is not _BLANK}


class StayOpenMenu(QMenu):
    """Ticking a checkable item keeps the menu open, so several can be ticked in one visit."""

    def mouseReleaseEvent(self, event):
        action = self.activeAction()
        if action is not None and action.isCheckable():
            action.trigger()
            return
        super().mouseReleaseEvent(event)


def cascade_menu(tree: dict, on_pick: Callable, parent=None, checked: set = None) -> QMenu:
    """Flyout menus from {label: subtree | value}; leaves call on_pick(value), checkable when *checked* is given."""
    menu = StayOpenMenu(parent)
    for label, sub in tree.items():
        if isinstance(sub, dict):
            menu.addMenu(cascade_menu(sub, on_pick, menu, checked)).setText(label)
            continue
        action = menu.addAction(label)
        if checked is not None:
            action.setCheckable(True)
            action.setChecked(sub in checked)
        action.triggered.connect(lambda _on=False, v=sub: on_pick(v))
    return menu


class CheckMenuButton(QPushButton):
    """A button whose flyout menus tick any number of values; its text lists them."""

    changed = Signal()

    def __init__(self, tree: dict, parent=None):
        super().__init__(parent)
        self._tree, self.checked = tree, []
        self.clicked.connect(self._on_click)
        self._sync()

    def _on_click(self) -> None:
        cascade_menu(self._tree, self._toggle, self, set(self.checked)).exec(
            self.mapToGlobal(self.rect().bottomLeft()))

    def _toggle(self, value) -> None:
        self.checked = [v for v in self.checked if v != value] if value in self.checked \
            else self.checked + [value]
        self._sync()
        self.changed.emit()

    def _sync(self) -> None:
        self.setText(', '.join(self.checked) or '(choose)')


class ExplicitCloseDialog(QDialog):
    """Closes only through accept()/reject() from its own buttons: Return, Escape and the title bar leave it open."""

    def keyPressEvent(self, event):
        if event.key() not in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            super().keyPressEvent(event)

    def closeEvent(self, event):
        event.ignore()


class QueueDialog(QDialog):
    """Pending tasks of a BackgroundTaskRunner; selected ones, or their whole batch, can be removed."""

    def __init__(self, runner, title: str, label: Callable = str, batch_of: Callable = None,
                 on_removed: Callable = None, parent=None):
        super().__init__(parent)
        self._runner, self._label, self._batch_of = runner, label, batch_of
        self._on_removed = on_removed or (lambda _task: None)
        self.setWindowTitle(title)
        self.resize(480, 320)
        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        row = QHBoxLayout()
        for text, slot, shown in (("Remove selected", self._on_remove_btn, True),
                                  ("Remove batch", self._on_remove_batch_btn, batch_of is not None),
                                  ("Refresh", self._refresh, True)):
            if shown:
                btn = QPushButton(text)
                btn.clicked.connect(slot)
                row.addWidget(btn)
        row.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay = QVBoxLayout(self)
        lay.addWidget(self._list)
        lay.addLayout(row)
        self._refresh()

    @property
    def _first(self) -> int:
        """Index of the first removable task: the running one heads the deque."""
        return 1 if self._runner.is_running() and self._runner._pending else 0

    def _refresh(self):
        self._list.clear()
        for i, task in enumerate(self._runner._pending):
            item = QListWidgetItem(f"{'[running] ' if i < self._first else ''}{self._label(task)}")
            if i < self._first:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self._list.addItem(item)
        if self._list.count() == 0:
            self._list.addItem("(queue empty)")

    def _remove(self, drop):
        """Drop tasks matching *drop* from the queue, past the running one."""
        pending, first = self._runner._pending, self._first
        tasks = list(pending)
        gone = [t for i, t in enumerate(tasks) if i >= first and drop(i, t)]
        pending.clear()
        pending.extend(t for t in tasks if not any(t is g for g in gone))
        for t in gone:
            self._on_removed(t)
        self._refresh()

    def _on_remove_btn(self):
        rows = {self._list.row(it) for it in self._list.selectedItems()}
        self._remove(lambda i, _t: i in rows)

    def _on_remove_batch_btn(self):
        tasks = list(self._runner._pending)
        batches = {self._batch_of(tasks[self._list.row(it)]) for it in self._list.selectedItems()
                   if self._list.row(it) < len(tasks)} - {None}
        self._remove(lambda _i, t: self._batch_of(t) in batches)


class ResultsDialog(QDialog):
    """Small read-only run-report dialog (Windows-style small monospace text).

    Reused for custom-CCG batch results, jitter save summaries, and any other
    "here is what ran / where it saved / what was skipped" output.
    """

    def __init__(self, title: str, body: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(560, 360)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        text = QtWidgets.QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText(body)
        text.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        mf = QFont()
        mf.setStyleHint(QFont.StyleHint.Monospace)
        mf.setPointSize(8)
        text.setFont(mf)
        lay.addWidget(text)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        btns.accepted.connect(self.accept)
        lay.addWidget(btns)

    @classmethod
    def show_report(cls, title: str, body: str, parent=None) -> None:
        cls(title, body, parent).exec()


class ValueMapEditor(QDialog):
    """Build a {source value: target value} dict for whoever applies it downstream."""

    def __init__(self, title: str, values: list, targets: list, current: dict = None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        current = current or {}
        self._rows = {}
        lay = QVBoxLayout(self)
        if not values:
            lay.addWidget(QLabel(
                "This column has no values to map — it holds too many distinct\n"
                "entries to be a label set, or the dataset has not been scanned yet."))
        else:
            lay.addWidget(QLabel(
                "Rename the values of this column. Left is what the file holds, "
                "right is what it\nbecomes. Blank keeps a value unchanged."))
        for value in values:
            row = QHBoxLayout()
            row.addWidget(QLabel(value), stretch=1)
            # A field with no fixed vocabulary (regions, shank indices) is renamed
            # freely; only one with declared values offers a choice.
            if targets:
                editor = make_combo([''] + list(targets), 120,
                                    current.get(value, value if value in targets else ''))
            else:
                editor = QLineEdit(current.get(value, ''))
                editor.setPlaceholderText(value)
                editor.setFixedWidth(120)
            row.addWidget(editor)
            lay.addLayout(row)
            self._rows[value] = editor
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    @staticmethod
    def _text(editor) -> str:
        return editor.currentText() if hasattr(editor, 'currentText') else editor.text()

    @property
    def value_map(self) -> dict:
        """Only the values that change — an unlisted one is left alone by whoever applies this."""
        return {v: t for v, e in self._rows.items()
                for t in (self._text(e).strip(),) if t and t != v}

    @classmethod
    def edit(cls, title: str, values: list, targets: list, current: dict = None,
             parent=None) -> dict | None:
        """Run the editor; the new map, or None if cancelled."""
        dlg = cls(title, values, targets, current, parent)
        return dlg.value_map if dlg.exec() == QDialog.DialogCode.Accepted else None


class SliderWithInput(QWidget):
    """Horizontal slider paired with a numeric QLineEdit.

    valueChanged emits the scaled float on slider release or input commit.
    """

    value_changed = Signal(float)

    def __init__(self, lo: int, hi: int, init: int, scale: float = 0.01,
                 fmt: str = "{:.2f}", tracking: bool = False, min_value: float = 0.01,
                 parent=None):
        super().__init__(parent)
        self._scale = scale
        self._fmt   = fmt
        self._min   = min_value
        self._value = init * scale   # typed input may exceed the slider's range
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(lo, hi)
        self._slider.setValue(init)
        self._slider.setPageStep(0)
        self._slider.setTracking(tracking)
        self._slider.wheelEvent = lambda ev: ev.ignore()
        self._slider.setFixedWidth(60)
        self._input = QLineEdit(fmt.format(init * scale))
        self._input.setFixedWidth(44)
        self._slider.valueChanged.connect(self._on_slider)
        self._input.editingFinished.connect(self._on_input)
        lay.addWidget(self._slider)
        lay.addWidget(self._input)

    def _on_slider(self, v: int):
        self._value = v * self._scale
        self._input.setText(self._fmt.format(self._value))
        self.value_changed.emit(self._value)

    def _on_input(self):
        try:
            v = float(self._input.text())
        except ValueError:
            return
        self.set_value(v)
        self.value_changed.emit(self._value)

    @property
    def value(self) -> float:
        return self._value

    def set_value(self, v: float):
        """Accepts values past the slider's upper range; the slider parks at its end."""
        v = max(self._min, v)
        self._value = v
        raw = int(round(v / self._scale))
        raw = max(self._slider.minimum(), min(self._slider.maximum(), raw))
        self._slider.blockSignals(True)
        self._slider.setValue(raw)
        self._slider.blockSignals(False)
        self._input.setText(self._fmt.format(v))


class ExclusiveButtonSet:
    """Checkable chip buttons with at-most-one checked (or none)."""

    def __init__(self, *, on_change=None, parent=None):
        self._parent = parent
        self._on_change = on_change
        self._buttons: dict[str, QPushButton] = {}
        self._syncing = False

    def add(self, key: str, label: str, *, checked: bool = False
            ) -> tuple['QPushButton', CheckboxVar]:
        btn = chip_button(label, checkable=True, checked=checked,
                          parent=self._parent)
        btn.toggled.connect(lambda on, k=key: self._on_toggled(k, on))
        self._buttons[key] = btn
        return btn, CheckboxVar(btn)

    def button(self, key: str) -> 'QPushButton':
        return self._buttons[key]

    def select(self, key: str) -> None:
        self._buttons[key].setChecked(True)

    def is_checked(self, key: str) -> bool:
        return self._buttons[key].isChecked()

    def _on_toggled(self, key: str, checked: bool) -> None:
        if self._syncing:
            return
        if checked:
            self._syncing = True
            for k, btn in self._buttons.items():
                if k != key:
                    btn.setChecked(False)
            self._syncing = False
        if self._on_change:
            self._on_change()



def set_checked_quietly(button, checked: bool) -> None:
    """Reflect state on a button without re-emitting back at whoever just set it."""
    button.blockSignals(True)
    button.setChecked(checked)
    button.blockSignals(False)


def widget_row(*widgets, stretch: bool = True, spacing: int = None) -> 'QHBoxLayout':
    """A horizontal row of widgets, trailing stretch unless stretch=False.

    A str item becomes a QLabel and None becomes a vertical separator, so a row
    reads as the thing it draws.
    """
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    if spacing is not None:
        row.setSpacing(spacing)
    for item in widgets:
        if item is None:
            separator = QFrame()
            separator.setFrameShape(QFrame.Shape.VLine)
            row.addWidget(separator)
        elif isinstance(item, str):
            row.addWidget(QLabel(item))
        elif isinstance(item, QtWidgets.QLayout):
            row.addLayout(item)
        else:
            row.addWidget(item)
    if stretch:
        row.addStretch()
    return row


def radio_group(options: 'list[tuple[str, str]]', selected: str, parent=None,
                on_click=None) -> 'tuple[QButtonGroup, dict[str, QRadioButton]]':
    """Exclusive radio buttons from (key, label) pairs, keyed by their key."""
    group = QButtonGroup(parent)
    buttons = {}
    for key, label in options:
        button = QRadioButton(label)
        button.setChecked(key == selected)
        group.addButton(button)
        buttons[key] = button
    if on_click is not None:
        group.buttonClicked.connect(on_click)
    return group, buttons


def collapsible(title: str, parent=None) -> 'tuple[QGroupBox, QVBoxLayout]':
    """Checkable QGroupBox that shows/hides its children on toggle."""
    box = QGroupBox(title, parent)
    box.setCheckable(True)
    box.setChecked(True)
    layout = QVBoxLayout(box)
    layout.setContentsMargins(4, 4, 4, 4)
    layout.setSpacing(2)

    def _toggle(checked):
        for i in range(layout.count()):
            item = layout.itemAt(i)
            if item and item.widget():
                item.widget().setVisible(checked)

    box.toggled.connect(_toggle)
    return box, layout



def all_groups_dropdown(groups, parent_menu, checkmark, on_pick) -> None:
    """Every taggable group, special ones under a section header; derived ones are never tagged by hand."""
    section = ''
    for gname in groups.groups + groups.special_groups():   # registry, not _fwd: untagged groups count too
        sec, display = group_display(gname)
        if sec != section:
            section = sec
            parent_menu.addAction(f"─── {sec} ───").setEnabled(False)
        parent_menu.addAction(f"{'✓ ' if checkmark(gname) else '  '}{display}",
                              lambda g=gname: on_pick(g))


def row_chips(groups, key) -> list:
    """Tag pills for one list row, pre-tinted so the delegate never rebuilds colours."""
    return [(name, *TagChip.tint(color))
            for name, color in groups.chips_for_member(key)]


def derived_chips(groups, key, automated: list = ()) -> list:
    """Pills for the automated tags (derived groups, *automated* ``(name, colour)``) on a pair, after a bare '|' that sets them apart."""
    tags = [(group_display(g)[1], '') for g in groups.derived.groups_for_pair(str(key.session), key.ref, key.tgt)]
    tags += list(automated)
    clear = QColor(Qt.transparent)
    return ([('|', clear, QColor('#888'), clear)] * bool(tags)
            + [(n, *TagChip.tint(color)) for n, color in tags])


TRACE_COLOR = '#4a7fd4'        # the main series, light theme
TRACE_COLOR_DARK = '#7aafff'

LINE_W = 2   # pen width for every line-mode overlay


def plot_pen(color, style=None):
    """Overlay pen at LINE_W. Round cap/join keeps dashes even on horizontal runs."""
    pen = pg.mkPen(color, width=LINE_W)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    if style is not None:
        pen.setStyle(style)
    return pen




def apply_plot_chrome(p, dark: bool) -> None:
    """Grid, axis and title colours for one PlotItem, in either theme."""
    fg = '#dddddd' if dark else '#333333'
    muted = '#888888' if dark else '#666666'
    p.showGrid(x=False, y=True, alpha=0.25 if dark else 0.3)
    for axis_name in ('bottom', 'left'):
        axis = p.getAxis(axis_name)
        if axis is not None:
            axis.setPen(pg.mkPen(muted))
            axis.setTextPen(pg.mkPen(fg))
    # a plain QGraphicsTextItem title has no setAttr; only LabelItem's does
    if hasattr(p.titleLabel.item, 'setAttr'):
        p.titleLabel.item.setAttr('color', fg)


class CycleButton(QPushButton):
    """Three-state cycle: solid(■) → line(□) → hidden(x) or reverse start.

    Properties:
        show  — whether the item should be rendered at all
        line  — whether to use line style instead of solid bars
    """

    _STATES_FWD = [('■', True, False),  # solid
                   ('□', True, True),   # line
                   ('x', False, False)] # hidden
    _STATES_REV = [('x', False, False), # hidden  (start_hidden=True)
                   ('□', True, True),   # line
                   ('■', True, False)]  # solid

    def __init__(self, name: str, start_hidden: bool = False, start_line: bool = False,
                 parent=None):
        super().__init__(parent)
        self._name   = name
        self._states = self._STATES_REV if start_hidden else self._STATES_FWD
        self._idx    = 1 if start_line else 0
        self._apply()
        self.clicked.connect(self._cycle)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            "QPushButton { border: 1px solid #aaa; border-radius: 3px; padding: 1px 6px; }"
            "QPushButton:hover { background: #dde; }"
        )

    def _apply(self):
        sym, _, _ = self._states[self._idx]
        self.setText(f"{sym} {self._name}")

    def _cycle(self):
        self._idx = (self._idx + 1) % len(self._states)
        self._apply()

    @property
    def show(self) -> bool:
        return self._states[self._idx][1]

    @property
    def line(self) -> bool:
        return self._states[self._idx][2]



def pick_color(initial, parent, title: str = "Colour") -> QColor | None:
    """Modal colour picker; None if cancelled. Instance API: the static one aborts shiboken."""
    dlg = QColorDialog(QColor(*initial) if isinstance(initial, tuple) else QColor(initial), parent)
    dlg.setWindowTitle(title)
    accepted = dlg.exec() == QDialog.Accepted
    parent.window().raise_()   # macOS hands focus to an arbitrary window when the native panel closes
    parent.window().activateWindow()
    return dlg.currentColor() if accepted else None


class ColorLabelButton(QWidget):
    """A colour swatch beside its name; the name is editable when `editable`."""

    color_changed = Signal(str)
    name_changed = Signal(str)

    def __init__(self, color, name: str = "", editable: bool = False,
                 title: str = "Colour", swatch: int = 20, name_width: int = 0, parent=None):
        super().__init__(parent)
        self._title = title
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)

        self._btn = QPushButton()
        self._btn.setFixedSize(swatch, swatch)
        self._btn.clicked.connect(self._on_swatch_btn)
        row.addWidget(self._btn)

        self._label = QLineEdit(name) if editable else QLabel(name)
        if name_width:
            self._label.setFixedWidth(name_width)
        if editable:
            self._label.textChanged.connect(self.name_changed)
        row.addWidget(self._label)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.set_color(color)

    @property
    def color(self) -> str:
        return self._color.name()

    @property
    def rgb(self) -> tuple:
        return self._color.red(), self._color.green(), self._color.blue()

    @property
    def name(self) -> str:
        return self._label.text()

    def set_name(self, name: str) -> None:
        self._label.setText(name)

    def set_color(self, color) -> None:
        if not color:   # an unset config field must not repaint the swatch black
            return
        self._color = QColor(*color) if isinstance(color, tuple) else QColor(color)
        self._btn.setStyleSheet(
            f"background:{self._color.name()}; border:1px solid #888; border-radius:2px;")

    def _on_swatch_btn(self) -> None:
        c = pick_color(self._color, self, self._title)
        if c is not None:
            self.set_color(c)
            self.color_changed.emit(c.name())


class FlowLayout(QtWidgets.QLayout):
    """Left-to-right wrapping layout — chip buttons wrap to next row when full."""

    def __init__(self, parent=None, spacing: int = 4):
        super().__init__(parent)
        self._items: list = []
        self._spacing = spacing

    def addItem(self, item):
        self._items.append(item)

    def addWidget(self, w):
        self.addItem(QtWidgets.QWidgetItem(w))
        w.setParent(self.parentWidget())

    def clear_widgets(self):
        """Remove all widgets without destroying the layout container."""
        while self._items:
            item = self._items.pop()
            w = item.widget()
            if w is not None:
                w.setParent(None)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QtCore.QRect(0, 0, width, 0), test=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, test=False)

    def sizeHint(self):
        w = self.geometry().width() or self.minimumSize().width()
        return QtCore.QSize(w, self.heightForWidth(w))

    def minimumSize(self):
        s = QtCore.QSize()
        for item in self._items:
            s = s.expandedTo(item.minimumSize())
        return s + QtCore.QSize(2, 2)

    def _do_layout(self, rect, test: bool) -> int:
        x, y = rect.x(), rect.y()
        row_h = 0
        for item in self._items:
            w = item.widget()
            # isHidden, not isVisible: a collapsed ancestor must not zero the height
            if w is None or w.isHidden():
                continue
            hint = w.sizeHint()
            next_x = x + hint.width() + self._spacing
            if next_x - self._spacing > rect.right() and row_h > 0:
                x = rect.x()
                y += row_h + self._spacing
                row_h = 0
                next_x = x + hint.width() + self._spacing
            if not test:
                item.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), hint))
            x = next_x
            row_h = max(row_h, hint.height())
        return y + row_h - rect.y()


class SideNavPanel(QWidget):
    """Sidebar-nav shell — shared by the Settings dialog and Manage Groups.

    A draggable sash separates the nav list (sidebar) from the page stack (main).
    The content pane stretches to fill the window; the nav pane is user-resizable
    (no hard width cap, so neither side is squeezed).
    """

    def __init__(self, parent=None, *, min_width: int = 108, nav_width: int = 160):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.nav_list = QListWidget()
        self.nav_list.setMinimumWidth(min_width)
        # the horizontal scrollbar sits over the viewport: without the pad it covers the last row
        self.nav_list.setViewportMargins(0, 0, 0, self.nav_list.horizontalScrollBar().sizeHint().height())
        self.stack = QStackedWidget()
        self.splitter.addWidget(self.nav_list)
        self.splitter.addWidget(self.stack)
        self.splitter.setStretchFactor(0, 0)   # nav keeps its width on resize
        self.splitter.setStretchFactor(1, 1)   # content absorbs the extra space
        self.splitter.setSizes([nav_width, max(nav_width, 360)])
        self.nav_list.currentRowChanged.connect(self.stack.setCurrentIndex)
        lay.addWidget(self.splitter)

    @property
    def currentChanged(self):
        """Signal(int) emitted when the selected page changes (compat alias)."""
        return self.nav_list.currentRowChanged

    def add_page(self, label: str, widget: QWidget) -> int:
        self.nav_list.addItem(label)
        idx = self.stack.addWidget(widget)
        if self.nav_list.currentRow() < 0:
            self.nav_list.setCurrentRow(0)
        return idx

    def add_action_row(self, label: str, slot) -> None:
        """A row that runs *slot* when clicked instead of showing a page; a blank page keeps rows and pages aligned."""
        item = QListWidgetItem(label)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        item.setForeground(Qt.GlobalColor.gray)
        self.nav_list.addItem(item)
        self.stack.addWidget(QWidget())
        self.nav_list.itemClicked.connect(lambda it: it is item and slot())

    def add_divider(self) -> None:
        """A non-selectable rule; the stack gets a filler so row and page stay aligned."""
        item = QListWidgetItem()
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        item.setSizeHint(QtCore.QSize(0, 9))
        self.nav_list.addItem(item)
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        self.nav_list.setItemWidget(item, line)
        self.stack.addWidget(QWidget())

    def setCurrentIndex(self, index: int) -> None:
        self.nav_list.setCurrentRow(index)

    def count(self) -> int:
        return self.stack.count()


class ArrowChipBar(QWidget):
    """[arrowed chip bar] ◀ [chips] ▶ — horizontal scroll row for chip widgets."""

    def __init__(self, parent=None, height: int = 22):
        super().__init__(parent)
        self.setMaximumHeight(height + 4)
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        self._left = QToolButton()
        self._left.setText('◀')
        self._left.setFixedHeight(height)   # width stays natural: 18 clips the glyph
        root.addWidget(self._left)
        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll_area.setFixedHeight(height)
        self._host = QWidget()
        self._lay = QHBoxLayout(self._host)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(3)
        self._lay.addStretch()
        self._scroll_area.setWidget(self._host)
        root.addWidget(self._scroll_area, stretch=1)
        self._right = QToolButton()
        self._right.setText('▶')
        self._right.setFixedHeight(height)
        root.addWidget(self._right)
        self._left.clicked.connect(lambda: self._scroll(-80))
        self._right.clicked.connect(lambda: self._scroll(80))

    def ensure_visible(self, w: QWidget) -> None:
        self._scroll_area.ensureWidgetVisible(w)

    def _scroll(self, delta: int):
        bar = self._scroll_area.horizontalScrollBar()
        bar.setValue(max(0, min(bar.maximum(), bar.value() + delta)))

    def _sync_host_width(self):
        w = 0
        for i in range(self._lay.count() - 1):
            item = self._lay.itemAt(i)
            if item and item.widget():
                w += item.widget().sizeHint().width() + self._lay.spacing()
        self._host.setMinimumWidth(
            max(w + 8, self._scroll_area.viewport().width()))

    def clear(self):
        while self._lay.count() > 1:
            item = self._lay.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)   # hide immediately; deleteLater alone leaves stale paints
                w.deleteLater()

    def add_widget(self, w: QWidget):
        self._lay.insertWidget(self._lay.count() - 1, w)
        self._sync_host_width()

    def set_widgets(self, widgets: list):
        self.clear()
        for w in widgets:
            self.add_widget(w)
        self._sync_host_width()


def regular_font_pt() -> int:
    """Body-text point size — the live app font (Settings > min font size)."""
    app = QApplication.instance()
    return app.font().pointSize() if app is not None else 12


def small_font_pt() -> int:
    """Small/caption-text point size, scaled off the live app font."""
    return regular_font_pt() - 2


def _UI_FS() -> str:
    return f'font-size: {small_font_pt()}pt;'

class CollapsibleSection(QWidget):
    """Base class for a titled collapsible panel. Subclasses add widgets to body_layout."""

    def __init__(self, title: str, expanded: bool = True, parent=None):
        super().__init__(parent)
        self.setStyleSheet('QWidget { border: 1px solid #ccc; }')
        sec_lay = QVBoxLayout(self)
        sec_lay.setContentsMargins(2, 2, 2, 2)
        sec_lay.setSpacing(1)

        hdr = QWidget()
        hdr.setStyleSheet('QWidget { border: none; }')
        hdr_lay = QHBoxLayout(hdr)
        hdr_lay.setContentsMargins(0, 0, 0, 0)
        hdr_lay.setSpacing(2)
        self._arrow_btn = QPushButton(('▾ ' if expanded else '▸ ') + title)
        self._arrow_btn.setFlat(True)
        self._arrow_btn.setStyleSheet(
            f'font-weight: bold; font-size: {regular_font_pt()}pt; text-align: left; border: none;')
        hdr_lay.addWidget(self._arrow_btn)
        hdr_lay.addStretch()
        sec_lay.addWidget(hdr)

        self._body = QWidget()
        self._body.setStyleSheet('QWidget { border: none; }')
        self._body.setVisible(expanded)
        self.body_layout = QVBoxLayout(self._body)
        self.body_layout.setContentsMargins(4, 2, 4, 2)
        self.body_layout.setSpacing(2)
        sec_lay.addWidget(self._body)

        self._title = title
        self._arrow_btn.clicked.connect(self._toggle)

    def _toggle(self):
        visible = self._body.isVisible()
        self._body.setVisible(not visible)
        self._arrow_btn.setText(('▾ ' if not visible else '▸ ') + self._title)

    @staticmethod
    def make_spin(options, default: str, width: int = 70):
        cb = QComboBox()
        for v in options:
            cb.addItem(str(v), v)
        cb.setCurrentText(default)
        cb.setEditable(True)
        cb.setFixedWidth(width)
        return cb


def make_collapsible_section(parent_layout, title: str,
                             *, expanded: bool = True) -> tuple:
    """Deprecated — use CollapsibleSection base class instead."""
    sec = CollapsibleSection(title, expanded)
    parent_layout.addWidget(sec)
    return sec, sec._arrow_btn, sec._body, sec.body_layout

class GroupHotkeysBar(QWidget):
    """Horizontal group hotkey chip bar below the index bar."""

    _SLOT_ORDER = ([str(i) for i in range(1, 10)] + ['0']
                   + list('abcdefghijklmnopqrstuvwxyz'))

    def __init__(self, ui, parent=None):
        super().__init__(parent)
        self._ui = ui
        self.frame = self  # compat alias
        root = QHBoxLayout(self)
        root.setContentsMargins(4, 0, 4, 0)
        root.setSpacing(6)
        title = QLabel('Hotkeys')
        title.setStyleSheet(f'font-size: {small_font_pt()}pt; font-weight: bold;')
        root.addWidget(title)
        del_lbl = QLabel('Del/⌫: deleted')
        del_lbl.setStyleSheet(f'color: #888; font-size: {small_font_pt()}pt;')
        root.addWidget(del_lbl)
        self._bar = ArrowChipBar(self, height=20)
        root.addWidget(self._bar, stretch=1)
        self.refresh()

    def refresh(self):
        import random
        win = self._ui
        nav = win.nav
        gr = nav.view.groups_of(win)
        hk_map = {k: name for k in self._SLOT_ORDER
                  for name in [gr.group_for_hotkey(k)] if name}
        chips: list = []
        for key_str in self._SLOT_ORDER:
            if key_str not in hk_map:
                continue
            gname = hk_map[key_str]
            meta = gr.get_group_metadata(gname)
            chip = TagChip(f'{key_str}: {meta.display_name}', meta.display_color)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)

            def _jump(g, pick):
                """Move the cursor to one member of *g*; pick chooses which."""
                keys = sorted(gr.keys_in_group(g, nav.current_session_str))
                if not keys:
                    return
                nav.set_current_pair(nav.view.row_of(pick(keys)))
                nav.view.render(win)

            chip.mousePressEvent = lambda _e, g=gname: _jump(g, lambda m: m[0])
            chip.mouseDoubleClickEvent = lambda _e, g=gname: (
                _jump(g, random.choice), nav.view.redraw_network(win))
            chips.append(chip)
        self._bar.set_widgets(chips)


class Tunable:
    """Descriptor: default value + on_change propagation to live consumers."""

    def __init__(self, default, *, on_change: Callable[[Any, Any], None] | None = None):
        self.default = default
        self.on_change = on_change
        self.name = None          # set by __set_name__

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return obj.__dict__.get(self.name, self.default)

    def __set__(self, obj, value):
        obj.__dict__[self.name] = value
        if self.on_change is not None:
            self.on_change(obj, value)

    @staticmethod
    def apply_defaults(obj) -> None:
        """Materialize declared defaults into obj.__dict__ so they serialize."""
        for klass in type(obj).__mro__:
            for name, attr in vars(klass).items():
                if isinstance(attr, Tunable):
                    obj.__dict__.setdefault(name, attr.default)


class BusyButton(QPushButton):
    """Button that shows an inline spinner while its action runs.

    Disabled while busy so the action cannot re-fire, but the button is the only
    thing blocked — the dialog holding it stays interactive.
    """

    _FRAMES = '◐◓◑◒'

    def __init__(self, text: str = '', parent=None):
        super().__init__(text, parent)
        self._idle_text = text
        self._frame = 0
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)

    def set_busy(self, busy: bool, text: str = None):
        """Start/stop the spinner; *text* replaces the label while busy."""
        self._busy_text = text or self._idle_text
        self.setEnabled(not busy)
        if busy:
            self._timer.start(80)
            self._tick()
        else:
            self._timer.stop()
            self.setText(self._idle_text)

    def set_busy_text(self, text: str):
        """Update the message without restarting the spinner (e.g. a progress count)."""
        self._busy_text = text

    def _tick(self):
        self._frame = (self._frame + 1) % len(self._FRAMES)
        self.setText(f"{self._FRAMES[self._frame]}  {self._busy_text}")


def read_only_table(headers: list[str]) -> QTableWidget:
    """A table the user reads but never edits, with its last column stretched."""
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.horizontalHeader().setStretchLastSection(True)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.verticalHeader().setVisible(False)
    # rows, not cells: every action here acts on a pair
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    return t


def read_only_cell(text: str) -> QTableWidgetItem:
    """One non-editable cell — the item form of ``read_only_table``."""
    item = QTableWidgetItem(text)
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return item


def confirm_overwrite(parent, path: str, what: str = 'file') -> bool:
    """True to go ahead: either nothing is there, or the user agreed to replace it."""
    if not os.path.exists(path):
        return True
    return QMessageBox.question(
        parent, f"Overwrite {what}?",
        f"{what.capitalize()} '{os.path.basename(path)}' already exists in "
        f"{os.path.dirname(path)}.\n\nReplace it?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes
