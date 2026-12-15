"""Central navigation state for CCG Review UI.

AppState owns all cross-panel shared state and is the single
write path for any value that multiple panels read.  Panels subscribe
to its signals; they never write each other's state directly.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import os
import re
import collections
from collections import defaultdict as _defaultdict
import numpy as np
from pyqtgraph.Qt.QtCore import QObject, Signal, QTimer
import json
from dataclasses import dataclass, field, replace
from neuropy.analyses.ccg_transforms import NormalizeBy
from neuropy.analyses.neurons_dataset import Key
from neuropy.analyses.pair_selection_data import _SelectionData
from neuropy.analyses.utils import _compact_json_str, JsonSavable, combo_header, is_derived_group
from neuropy.analyses.view_spec import NEURON_VIEW, PAIR_VIEW, NeuronView, PairView, ViewSpec
from neuropy.ui.ui_common import cell_areas, is_special_group
from neuropy.ui.pair_selection_panel import SelectionDataset
from neuropy.ui.utils import FAMILY_PREFIX, Tunable
from neuropy.utils.data_storage_util import atomic_write_json

if TYPE_CHECKING:
    from neuropy.analyses.ms_connectivity import CCGDataset

# Whole-session view == the permanent dim0[0]='all' segment (no virtual sum view any more).
_ALL_SEGS = "all"
ALL_PAIRS = '(all pairs)'   # stats-panel "every valid pair" group choice
SIG_CHIP_COLOR = '#90EE90'  # default chip background when no other source supplies one
SEG_ON_COLOR   = '#4E9A4E'  # hand-set on: darker than the p-value green it overrides
SEG_OFF_COLOR  = '#B0B0B0'

# Sentinel for the virtual "All sessions" entry in the session list
_ALL_SESSION_MARKER = object()


class NavField:
    """Storage + read access for one AppState scalar; *on_display* names its DisplayConfig field."""

    def __init__(self, name: str, *, coerce=None, compare: bool = True,
                 on_display: str = None):
        self._name = name
        self._private = f"_{name}"
        self._sanitize = coerce
        self._compare_value = compare
        self._on_display = on_display

    def _read(self, obj):
        return (getattr(obj.display, self._on_display) if self._on_display
                else getattr(obj, self._private))

    def _write(self, obj, value):
        if self._on_display:
            setattr(obj.display, self._on_display, value)
        else:
            setattr(obj, self._private, value)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return self._read(obj)

    def __set__(self, obj, value):
        raise AttributeError(
            f"use set_{self._name}() on AppState, not assignment")

    def set(self, obj, value, signal):
        """Called from AppState.set_* methods."""
        if self._sanitize is not None:
            value = self._sanitize(value)
        if self._compare_value:
            if value == self._read(obj):
                return
        self._write(obj, value)
        signal.emit(value)


@dataclass
class DisplayConfig(JsonSavable):
    """What the CCG panel shows and the stats backend computes from."""
    _FLAGS = ('cs_nonneg', 'cs_offzero', 'cs_uncertain_zero', 'show_test_window', 'show_tail_window', 'show_p', 'show_pc')

    norms: list = field(default_factory=list)
    same_scale_mode: str | None = None
    baseline_method: str = 'conv'
    cs_metric: str = 'STG'
    test_window: list = field(default_factory=lambda: [1e-3, 3e-3])
    tail_window: list = field(default_factory=lambda: [[None, -1e-3], [3e-3, None]])
    tail_source: str = 'bins'
    cs_nonneg: bool = False
    cs_offzero: bool = False
    cs_peak_mode: str = 'off'   # see peak_cs.PEAK_MODES: what of the pair's fitted peak CS is measured over
    cs_fit_source: str = 'whole recording'   # the fit that sets the peak window: one per pair, or each segment's own
    cs_flat: float = 0.01   # the whole peak ends where the fit falls below this fraction of its height
    cs_uncertain_zero: bool = False
    peak_mono_window: list = field(default_factory=lambda: [1e-3, 6e-3])
    peak_max: int = 3
    peak_tolerance: float = 1.0
    peak_loss: str = 'gaussian'   # 'poisson' fits the raw counts by likelihood
    cs_tail_extend: str = ''   # extend set the tailed baseline reads; '' = the native window
    baseline_store: str = ''   # the fit store a stored baseline's CS reads, e.g. a thinned one; '' = its own
    show_test_window: bool = True
    show_tail_window: bool = False
    show_p: bool = True
    show_pc: bool = True

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        if vars(self).pop('cs_peak_fit', False):   # the one peak mode there was: the half-max width
            self.cs_peak_mode = 'fwhm'
        if (store := vars(self).pop('inference_store', None)) is not None:
            self.baseline_store = store
        if self.tail_window and not isinstance(self.tail_window[0], (list, tuple)):
            begin, end = self.tail_window   # a flat pair meant the flanks outside it
            self.tail_window = [[None, begin], [end, None]]


class AppState(QObject):
    """Cross-panel shared state.  Single write path via set_* methods.
    Signals fire only when the value actually changes.
    """

    key_changed              = Signal(object)
    pair_changed             = Signal(int)
    segment_changed          = Signal(str)
    resolution_changed       = Signal(str)   # "lo" | "hi" | "lo_hi"
    session_mode_changed     = Signal(bool)
    cross_session_handles_changed      = Signal(object)
    selection_changed        = Signal()
    norms_changed            = Signal(object)
    sig_threshold_changed            = Signal(float)
    scale_mode_changed       = Signal(object)
    stacked_segments_changed = Signal(object)
    cs_params_changed        = Signal(str, str)
    cs_overlay_changed       = Signal(bool)
    chip_colors_changed      = Signal()
    display_changed          = Signal(object)   # CS/baseline toggles and lag windows
    custom_segs_changed      = Signal()
    groups_rewired           = Signal()   # sd.groups replaced → reconnect groups.changed
    themes_changed           = Signal(dict)   # {attr: Epoch} for current session
    closing                  = Signal()

    key                  = NavField("key")
    current_pair_idx     = NavField("current_pair_idx", coerce=int)
    current_segment      = NavField("current_segment")
    resolution           = NavField("resolution")   # "lo" | "hi" | "lo_hi"
    session_any_mode     = NavField("session_any_mode", coerce=bool)
    cross_session_handles = NavField("cross_session_handles", compare=False)
    active_sig_threshold         = NavField("active_sig_threshold", coerce=float)
    active_norms         = NavField("active_norms")
    same_scale_mode      = NavField("same_scale_mode", on_display="same_scale_mode")
    stacked_segments     = NavField("stacked_segments")
    stacked_transposed   = NavField("stacked_transposed", coerce=bool)
    baseline_method      = NavField("baseline_method", on_display="baseline_method")
    cs_metric            = NavField("cs_metric", on_display="cs_metric")
    cs_overlay_active    = NavField("cs_overlay_active", coerce=bool)
    cs_nonneg            = NavField("cs_nonneg", coerce=bool, on_display="cs_nonneg")
    cs_offzero           = NavField("cs_offzero", coerce=bool, on_display="cs_offzero")
    cs_peak_mode         = NavField("cs_peak_mode", on_display="cs_peak_mode")
    cs_fit_source        = NavField("cs_fit_source", on_display="cs_fit_source")
    cs_flat              = NavField("cs_flat", coerce=float, on_display="cs_flat")
    cs_uncertain_zero    = NavField("cs_uncertain_zero", coerce=bool, on_display="cs_uncertain_zero")
    peak_mono_window     = NavField("peak_mono_window", coerce=list, on_display="peak_mono_window")
    peak_max             = NavField("peak_max", coerce=int, on_display="peak_max")
    peak_tolerance       = NavField("peak_tolerance", coerce=float, on_display="peak_tolerance")
    peak_loss            = NavField("peak_loss", on_display="peak_loss")
    cs_tail_extend       = NavField("cs_tail_extend", on_display="cs_tail_extend")
    baseline_store       = NavField("baseline_store", on_display="baseline_store")
    show_test_window     = NavField("show_test_window", coerce=bool, on_display="show_test_window")
    show_tail_window     = NavField("show_tail_window", coerce=bool, on_display="show_tail_window")
    show_p               = NavField("show_p", coerce=bool, on_display="show_p")
    show_pc              = NavField("show_pc", coerce=bool, on_display="show_pc")

    max_together_pairs = Tunable(5)
    neuron_view_count = Tunable(10, on_change=lambda nav, v: hasattr(nav.root, 'neuron_view')
                                and nav.root.neuron_view.render())   # the view is built on first visit
    max_ccg_queue = Tunable(0, on_change=lambda nav, v: setattr(   # 0 = unrestricted
        nav.root.custom_mgr.worker._runner, '_max_queue', v))
    max_jitter_queue = Tunable(50, on_change=lambda nav, v: setattr(   # the queue every pair method shares
        nav.root.pair_jobs.runner, '_max_queue', v))

    def __init__(self, cd: 'CCGDataset', key: Key):
        super().__init__()
        self.cd = cd
        self._key = key
        self._current_pair_idx = 0
        self._current_segment = _ALL_SEGS
        self._resolution = "lo"
        self._session_any_mode = False
        self._cross_session_handles = []
        self._all_pairs_np = np.empty((0, 2), dtype=int)
        self._chip_color_source = None
        self._all_session_bucket = _SelectionData()
        self.set_sd(SelectionDataset(cd))
        self._active_sig_threshold = cd.conf.alpha
        self._active_norms = set()
        self.display = DisplayConfig()
        self._stacked_segments = []
        self._stacked_transposed = False
        self._cs_overlay_active = False
        self.active_extend = ''   # a stored extend set to read instead of recomputing
        self.root = None  # set by CCGReviewUI after construction
        self._views = {v.name: v(self) for v in (PairView, NeuronView)}
        self._view = PAIR_VIEW
        self._view_rows: dict = {}   # each view keeps its own row across switches
        self.together_pairs: list = []
        self.slideshow = False        # a pair list is auto-playing: draw only the CCG and baseline
        self.show_all_pairs = False   # Available lists every pair of the conn type, not just pointer pairs
        self.bookmarked_pairs: set = set()
        self.region_filter: tuple = (None, None)   # (ref area, tgt area); None passes either
        self.any_expanded_group_tags: set = set()

    @property
    def ccg_ptr(self):
        return self.cd.ptr.get(self.key.ptr())

    @property
    def ccg_data(self):
        return self.cd.ccg_for(self.get_key_with_resolution())

    @property
    def neurons(self):
        """Neurons of the selected pair's session — the pair's own in all-session mode."""
        return self.cd.nd.neurons_for(self.get_complete_key())

    @property
    def n_segments(self) -> int:
        return self.cd.n_segments(self.get_key_with_resolution())

    @property
    def all_pairs_np(self) -> np.ndarray:
        """All (ref, tgt) pairs currently visible, as Nx2 int array."""
        if self.session_any_mode:
            return self._all_pairs_np

        b = self.active_selections
        combined = b.unselected | b.selected | b.deleted
        base = sorted(p for p in combined if p[0] != p[1])
        return np.array(base, dtype=int) if base else np.empty((0, 2), dtype=int)

    @property
    def all_pairs_set(self) -> set:
        """All visible (ref, tgt) pairs as a set of int tuples (membership tests)."""
        return {(int(r), int(t)) for r, t in self.all_pairs_np}

    @property
    def current_pair_inds(self) -> np.ndarray | None:
        inds = self.all_pairs_np
        if self.current_pair_idx < len(inds):
            return inds[self.current_pair_idx]
        return None

    @property
    def current_pair(self):
        """Current pair in selection representation:
        (ref, tgt) normally, or the (ckey, ref, tgt) handle in all-session mode."""
        idx = self.current_pair_idx
        if self.session_any_mode:
            hl = self.cross_session_handles
            return hl[idx] if 0 <= idx < len(hl) else None
        inds = self.all_pairs_np
        return tuple(int(x) for x in inds[idx]) if 0 <= idx < len(inds) else None

    @property
    def current_session_str(self) -> str:
        return str(self.key.session)

    @property
    def sel_data(self):
        return self.sd.get_selection_by_session(self.key)

    @property
    def active_selections(self):
        if self.session_any_mode:
            return self._all_session_bucket
        return self.sel_data.selections[self.key]

    @property
    def groups(self):
        return self.sd.groups

    def refresh_lists(self):
        self.root.pairs_view.pair_selection.refresh_lists()
        if hasattr(self.root, 'neuron_view'):   # built on first switch to the neuron view
            self.root.neuron_view.rebuild()

    def set_sd(self, sd) -> None:
        """Install a SelectionDataset, bound and rewired to this nav.

        Binding belongs here rather than at the call site: its groups reach back
        through ``groups.ui`` (hotkey tagging, save paths), so a dataset that is
        installed but unbound is broken, and a project switch builds a new one.
        ``groups_rewired`` lets panels re-subscribe: ``groups.changed`` belongs to
        the Groups instance, so connections made to the old one are dropped with it.
        """
        self.sd = sd
        sd.groups.bind(self)
        self.groups_rewired.emit()

    def set_cd(self, cd: 'CCGDataset'):
        """Replace the CCGDataset (on project switch). No signal."""
        self.cd = cd

    def set_key(self, key: Key):
        if key.conn_type is None:   # nd keys carry no type; every reader of nav.key needs one
            excitability, conn_type = self.cd.conf.conn_types_labeled[0]
            key = key.change(excitability=excitability, conn_type=conn_type)
        type(self).key.set(self, key, self.key_changed)
        self.themes_changed.emit(self.cd.nd.get_themes(key))

    def switch_key(self, new_key: Key, load_selection=None):
        """Single-session transition to *new_key*: set key, reconcile the bucket, keep the
        segment if still valid, reset pair/norms on a real switch.

        load_selection: optional callable run right after the key is set (before reconciling)
        so a session-change can populate the new bucket from disk first. Ordering matters —
        set_key must precede the load, apply_sel_for_key must follow it.
        """
        prev_key, prev_seg = self.key, self.current_segment
        self.set_key(new_key)
        if load_selection is not None:
            load_selection()
        self.apply_sel_for_key(self.key)   # set_key types an nd-key; only that one finds a ptr
        if prev_seg in self.available_segments():
            self.set_current_segment(prev_seg)
        self.clamp_segment()
        if new_key != prev_key:                 # fast path preserves current pair + norms
            self.set_current_pair(0)
            self.set_active_norms(set())

    def set_current_pair(self, idx: int, *, source=None):
        # the one write path, so a row remembered from a longer list is clamped here
        n = len(self.all_pairs_np)
        type(self).current_pair_idx.set(self, min(max(int(idx), 0), n - 1) if n else 0,
                                        self.pair_changed)

    @property
    def view(self) -> 'ViewSpec':
        """The active view; views are exclusive, so there is one at a time."""
        return self._views[self._view]

    def set_view(self, name: str) -> None:
        """Switch views, each keeping the row it was on."""
        if name not in self._views:
            raise ValueError(f"unknown view {name!r}; have {sorted(self._views)}")
        if name == self._view:
            return
        self._view_rows[self._view] = self.current_pair_idx
        self._view = name
        self.set_current_pair(self._view_rows.get(name, 0))

    @property
    def current_item(self):
        """What the active view has selected, or None when its list is empty."""
        items = self.view.items(self.key)
        idx = self.current_pair_idx
        return items[idx] if 0 <= idx < len(items) else None

    def set_current_segment(self, name: str, *, source=None):
        type(self).current_segment.set(self, name, self.segment_changed)

    def set_resolution(self, value: str):
        assert value in ("lo", "hi", "lo_hi"), f"invalid resolution {value!r}"
        type(self).resolution.set(self, value, self.resolution_changed)

    def set_session_any_mode(self, value: bool):
        type(self).session_any_mode.set(self, value, self.session_mode_changed)

    def set_cross_session_handles(self, handles: list):
        if handles:
            self._all_pairs_np = np.array([[int(r), int(t)] for _, r, t in handles], dtype=int)
        else:
            self._all_pairs_np = np.empty((0, 2), dtype=int)
        type(self).cross_session_handles.set(self, handles, self.cross_session_handles_changed)

    def reset_selection_for_project(self, cd) -> None:
        """Replace selection state with the new project's own, read from its file."""
        sd = SelectionDataset(cd)
        sd.load_sessions()
        self.set_sd(sd)
        self.selection_changed.emit()

    def set_active_sig_threshold(self, alpha: float):
        type(self).active_sig_threshold.set(self, alpha, self.sig_threshold_changed)

    def set_active_norms(self, norms: set):
        type(self).active_norms.set(self, set(norms), self.norms_changed)

    def set_same_scale_mode(self, mode: str | None):
        type(self).same_scale_mode.set(self, mode, self.scale_mode_changed)

    def set_cs_overlay(self, active: bool):
        type(self).cs_overlay_active.set(self, bool(active), self.cs_overlay_changed)

    def set_tail_extend(self, name: str):
        type(self).cs_tail_extend.set(self, name, self.display_changed)

    def set_display_flag(self, name: str, value: bool):
        getattr(type(self), name).set(self, bool(value), self.display_changed)

    def set_display_value(self, name: str, value):
        getattr(type(self), name).set(self, value, self.display_changed)

    def get_display_config(self) -> 'DisplayConfig':
        """A snapshot: the fields nav owns, plus the lag windows cd.conf owns."""
        c = self.cd.conf
        return replace(self.display,
                       norms=sorted(n.name for n in self.active_norms),
                       test_window=[c.min_lag, c.max_lag],
                       tail_window=[list(iv) for iv in c.tail_intervals],
                       tail_source=c.tail_source)

    def apply_display_config(self, cfg: 'DisplayConfig'):
        """Drive every panel from one saved snapshot; panels follow their signals."""
        self.set_active_norms({NormalizeBy[n.rsplit('.', 1)[-1]] for n in cfg.norms})
        self.set_same_scale_mode(cfg.same_scale_mode)
        self.set_cs_params(cfg.baseline_method, cfg.cs_metric)
        self.cd.set_significance_window(*cfg.test_window)
        self.cd.set_tail_window(cfg.tail_window, cfg.tail_source)
        self.set_tail_extend(cfg.cs_tail_extend)
        for f in DisplayConfig._FLAGS:
            getattr(type(self), f).set(self, bool(getattr(cfg, f)), self.display_changed)
        self.display_changed.emit(None)

    def set_cs_params(self, baseline_method: str, cs_metric: str):
        if (baseline_method == self.baseline_method
                and cs_metric == self.cs_metric):
            return
        self.display.baseline_method = baseline_method
        self.display.cs_metric = cs_metric
        self.cs_params_changed.emit(baseline_method, cs_metric)

    def toggle_stacked_transposed(self) -> None:
        self._stacked_transposed = not self._stacked_transposed
        self.stacked_segments_changed.emit(self.stacked_segments)

    def toggle_stacked_segments(self, labels) -> None:
        """Add *labels* to the stack, or remove them when all are already stacked."""
        segs = list(self.stacked_segments)
        if all(l in segs for l in labels):
            segs = [s for s in segs if s not in labels]
        else:
            segs += [l for l in labels if l not in segs]
        self._stacked_segments = segs
        self.stacked_segments_changed.emit(segs)

    def clear_stacked_segments(self):
        if not self.stacked_segments:
            return
        self._stacked_segments = []
        self.stacked_segments_changed.emit([])

    def visible_segments(self) -> list:
        """Segments on screen right now: the stacked set, else the one being viewed."""
        return list(self.stacked_segments) or [self.current_segment]

    def segment_tag_for_hotkey(self, key_str: str) -> str | None:
        """The segment-scoped tag *key_str* triggers, or None — the session-wide path then runs."""
        return self.sd.seg_groups.group_for_hotkey(key_str)

    def set_chip_color_source(self, fn) -> None:
        """Install a (ref, tgt, seg) -> colour str | None supplier; None restores p-value green."""
        self._chip_color_source = fn
        self.chip_colors_changed.emit()

    @property
    def pair_ptr_key(self) -> Key:
        """The current pair's own session/conn-type key: in all-session mode it is not nav.key."""
        return self.current_pair[0] if self.session_any_mode and self.current_pair is not None else self.key

    def chip_color(self, ref: int, tgt: int, seg: int) -> str | None:
        """Chip background for one pair in one segment, or None to leave the default."""
        if self._chip_color_source is not None:
            return self._chip_color_source(ref, tgt, seg)
        manual = self.seg_manual_state(ref, tgt, seg)
        if manual is not None:
            return SEG_ON_COLOR if manual else SEG_OFF_COLOR
        if not self.is_significant(ref, tgt, seg):
            return None
        names = self.segment_names()
        on = self.sd.on_verdict(self.pair_ptr_key, names[seg]) if seg < len(names) else None
        return SIG_CHIP_COLOR if on is None or on[ref, tgt] else SEG_OFF_COLOR   # the on page's last Apply

    def seg_manual_state(self, ref: int, tgt: int, seg: int) -> bool | None:
        """A hand-set on/off for this pair in segment *seg*, or None when the tests decide."""
        names = self.segment_names()
        if seg >= len(names):
            return None
        return self.sd.seg_groups.pair_off(str(self.pair_ptr_key.session), names[seg], (ref, tgt))

    def is_significant(self, ref: int, tgt: int, seg: int) -> bool:
        """The default screen for one pair in segment *seg*, always on lowres."""
        names = self.segment_names()
        if seg >= len(names):
            return False
        key = self.pair_ptr_key.change(resolution='lowres', segment=names[seg])
        data = self.cd.ccg_for(key)
        # the UI list and this array's dim0 are built separately; go by label, not index
        return bool(data.screened(data.segment_index(names[seg]), key.excitability)[ref, tgt])

    @property
    def data_resolution(self) -> str:
        """CCGData resolution the view mode reads ('lo_hi' renders both, data is highres)."""
        return 'highres' if self.resolution in ("hi", "lo_hi") else 'lowres'

    def get_key_with_resolution(self) -> Key:
        """CCG store key: the current pair's session + the resolution the view mode requests."""
        return Key(session=self.pair_ptr_key.session, resolution=self.data_resolution)

    def get_complete_key(self) -> Key:
        """Complete Key for the current view: the selected pair's session + resolution,
        plus the current segment label and (ref, tgt) as coordinates on that array."""
        pair = self.current_pair
        inds = self.current_pair_inds
        ref, tgt = (int(inds[0]), int(inds[1])) if inds is not None else (None, None)
        sess = pair[0] if self.session_any_mode and pair is not None else self.key
        return Key(session=sess.session, resolution=self.data_resolution,
                   segment=self.current_segment, ref=ref, tgt=tgt)

    def segment_index(self, label: str) -> int:
        return self.cd.segment_index(self.get_key_with_resolution(), label)

    def segment_name(self, idx: int) -> str:
        return self.cd.segment_name(self.get_key_with_resolution(), idx)

    def segment_names(self) -> list[str]:
        return self.cd.segment_names(self.get_key_with_resolution())

    def available_segments(self) -> list[str]:
        """Disk segment labels for the current session."""
        return self.cd.available_segments(self.key)

    def all_available_segments(self) -> list[str]:
        """Project-wide disk segment labels (union across sessions) — cross-session pickers."""
        return self.cd.available_segments()

    def attach_segment(self, src, seg_data) -> None:
        """Stack a pre-computed window (single-segment CCGData) onto the current session's
        array as a new dim0 segment, then notify listeners. Main-thread only."""
        self.cd.attach_segment(self.key.nd(), src, seg_data)
        self.custom_segs_changed.emit()

    def drop_segment(self, label: str) -> None:
        """Remove an appended window segment from the current session (never 'full')."""
        if label == _ALL_SEGS:
            return
        self.cd.drop_segment([self.key.nd().change(segment=label)])
        if self.current_segment == label:
            self.set_current_segment(_ALL_SEGS)
        self.custom_segs_changed.emit()

    def available_sessions(self) -> list[str]:
        """Session id strings for every real nd-key (ALL-session marker excluded)."""
        return [str(k.session) for k in self.real_nd_keys()]

    def available_resolutions(self) -> list[str]:
        """Resolutions available (live or saved) — robust to lazy loading."""
        return self.cd.available_resolutions()

    def available_conn_types(self) -> list[str]:
        return self.cd.conf.conn_type_labels

    def clamp_segment(self):
        if self.current_segment not in self.available_segments():
            self.set_current_segment(_ALL_SEGS)

    def ensure_groups_loaded_for(self, sessions: list[str]) -> None:
        self.sd.ensure_groups_loaded_for(sessions)

    def available_type_keys(self, nd_key) -> list:
        if nd_key is _ALL_SESSION_MARKER:
            return self.available_type_keys_any()
        nd_session = nd_key.session
        return [k for k in self.cd.ptr.keys() if k.nd().session == nd_session]

    def available_type_keys_any(self) -> list:
        by_lbl: dict = {}
        for k in sorted(self.cd.ptr.keys(),
                        key=lambda k: (str(k.session), k.type_label())):
            by_lbl.setdefault(k.type_label(), k)
        return sorted(by_lbl.values(), key=self._conn_type_sort_key)

    def type_key_for_nd(self, nd_key) -> 'Key | None':
        cur_lbl = self.key.type_label()
        matches = [k for k in self.cd.ptr.keys()
                   if k.nd() == nd_key and k.type_label() == cur_lbl]
        return matches[0] if matches else None

    @staticmethod
    def _conn_type_sort_key(key: Key) -> tuple:
        ep = 0 if key.excitability == 'E' else 1 if key.excitability == 'I' else 2

        def _rank(cell):
            s = str(cell).lower()
            if s in ('pyr', 'pyramidal'): return (0, s)
            if s in ('inter', 'int'):     return (1, s)
            return (2, s)

        ct = key.conn_type
        ct_key = (_rank(ct[0]), _rank(ct[1])) if ct else ((99, ''), (99, ''))
        return (ep, ct_key)

    def real_nd_keys(self) -> list:
        """Unique session nd-keys for the dataset, excluding _ALL_SESSION_MARKER.

        cd.nd owns session identity: a session exists iff it has neurons. Pointers left on disk
        under an old naming convention are stale data, not sessions — they have no Neurons.
        """
        seen, keys = set(), []
        for k in self.cd.nd.session_keys:
            nd = k.nd()
            sess = str(nd.session)
            if sess not in seen:
                seen.add(sess)
                keys.append(nd)
        return [k for k in keys if k is not _ALL_SESSION_MARKER]

    def nd_key_for_session(self, sess_str: str) -> 'Key | None':
        for nk in self.real_nd_keys():
            if str(nk.session) == sess_str:
                return nk
        return None

    def iter_type_keys(self) -> list:
        """All ptr keys matching current type label, one per session."""
        lbl = self.key.type_label()
        return [tk for nk in self.real_nd_keys()
                for tk in (self.type_key_for_nd(nk),)
                if tk is not None and tk.type_label() == lbl]

    def all_nd_keys(self) -> list:
        """Unique nd-keys including _ALL_SESSION_MARKER if present."""
        seen, keys = set(), []
        for k in list(self.cd.ptr.keys()):
            nd = k.nd()
            sess = str(nd.session)
            if sess not in seen:
                seen.add(sess)
                keys.append(nd)
        return keys

    @staticmethod
    def session_label(nd_key) -> str:
        if nd_key is _ALL_SESSION_MARKER:
            return 'All'
        return str(nd_key.session)

    @staticmethod
    def sanitize_sess_slug(sess: str) -> str:
        s = re.sub(r'[^\w.\-]+', '_', str(sess))[:48]
        return s or 'sess'

    def _pairs_by_conn_type(self, session_str: str, pairs) -> dict:
        pair_ct = {}
        for key in self.cd.ptr:
            if str(key.session) != session_str and str(key.nd().session) != session_str:
                continue
            ct_label = Key.format_conn_type(key.conn_type)
            pt = self.cd.ptr[key]
            for ref, tgt in pt.pair_set:
                pair_ct[(ref, tgt)] = ct_label
        result = collections.OrderedDict()
        for pair in sorted(pairs):
            result.setdefault(pair_ct.get(tuple(pair), 'unknown'), []).append(pair)
        return result

    @property
    def _sess_mgr(self):
        return self

    def after(self, ms: int, fn):
        QTimer.singleShot(int(ms), fn)

    def after_cancel(self, _id):
        pass

    def get_pair_index(self, inds) -> int:
        if self.session_any_mode:
            hl = self.cross_session_handles
            if len(inds) >= 3:
                sess = str(inds[0].session)
                r, t = int(inds[1]), int(inds[2])
                for i, (k2, r2, t2) in enumerate(hl):
                    if str(k2.session) == sess and r2 == r and t2 == t:
                        return i
                return 0
            r, t = int(inds[0]), int(inds[1])
            for i, (k2, r2, t2) in enumerate(hl):
                if r2 == r and t2 == t:
                    return i
            return 0
        for i, pair in enumerate(self.all_pairs_np):
            if tuple(pair) == tuple(inds):
                return i
        return 0

    _COMBO_SORT_KEY = staticmethod(
        lambda combo: (1, []) if not combo else (0, list(combo)))

    def _pair_group_combo(self, inds) -> tuple:
        """Sorted tuple of non-special group names this pair belongs to."""
        k = self.key_for_pair(inds)
        return tuple(sorted(
            g for g in self.groups
            if not is_special_group(g)
            and (k.ref, k.tgt) in self.groups.pairs_in_group(g, k.session)))

    def shown_rule_sets(self, inds) -> list:
        """``[(rule set, colour)]`` the pair passed in the swept 'all' segment, for the sets whose tag is shown."""
        k = self.key_for_pair(inds)
        sets = {r.name: r for r in self.cd.rule_book.later_sets() if r.shown}
        return [(n, sets[n].color) for n in self.groups.derived.passed_rule_sets(str(k.session), (k.ref, k.tgt))
                if n in sets]

    def pair_sections(self, pairs, sort_mode: str) -> list:
        """Ordered (header|None, [inds]) sections of *pairs* for a sort mode in {'mean','minp','group','tag','rule','plain'}."""
        selected = [p for p in pairs if self.region_ok(p)]
        if sort_mode in ('mean', 'minp'):
            ccg_d = self.ccg_data
            if ccg_d is not None:
                seg = self.segment_index(self.current_segment)
                metric = (ccg_d.mean_ccg if sort_mode == 'mean' else
                          lambda r, t, s: ccg_d.min_pval(r, t, s, self.key.excitability))
                order = sorted(selected,
                               key=lambda p: metric(int(p[0]), int(p[1]), seg),
                               reverse=(sort_mode == 'mean'))
            else:
                order = sorted(selected)
            return [(None, order)]

        if sort_mode == 'group':
            buckets = _defaultdict(list)
            for inds in sorted(selected):
                buckets[self._pair_group_combo(inds)].append(inds)
            sections = []
            for combo in sorted(buckets, key=self._COMBO_SORT_KEY):
                hdr = ', '.join(combo) if combo else '(untagged)'
                sections.append((hdr, buckets[combo]))
            return sections

        if sort_mode == 'tag':
            non_internal = [g for g in self.groups.defined_groups
                            if not is_special_group(g) and not is_derived_group(g)]
            tag_buckets = _defaultdict(list)
            untagged = []
            for inds in sorted(selected):
                k = self.key_for_pair(inds)
                tags = [g for g in non_internal
                        if (k.ref, k.tgt) in self.groups.pairs_in_group(g, k.session)] \
                    + self.groups.derived.groups_for_pair(str(k.session), k.ref, k.tgt)
                if tags:
                    for t in tags:
                        tag_buckets[t].append(inds)
                else:
                    untagged.append(inds)
            sections = [(combo_header([t]), tag_buckets[t])
                        for t in sorted(tag_buckets, key=lambda t: (is_derived_group(t), t))]
            if untagged:
                sections.append(('(untagged)', untagged))
            return sections

        if sort_mode == 'rule':
            buckets, none = _defaultdict(list), []
            for inds in sorted(selected):
                names = [n for n, _c in self.shown_rule_sets(inds)]
                for n in names:
                    buckets[n].append(inds)
                none += [inds] * (not names)
            order = [r.name for r in self.cd.rule_book.later_sets() if r.name in buckets]
            return [(n, buckets[n]) for n in order] + ([('(no rule set)', none)] if none else [])

        return [(None, sorted(selected))]

    def region_ok(self, inds) -> bool:
        """Whether the pair's ref and tgt sit in ``region_filter``'s areas."""
        want = self.region_filter
        if want == (None, None):
            return True
        k = self.key_for_pair(inds)
        areas = cell_areas(self.cd.nd.neurons_for(k))
        return all(w is None or areas[i] == w for w, i in zip(want, (k.ref, k.tgt)))

    def key_for_pair(self, inds) -> 'Key':
        # TODO band-aid: inds[0] is either a keyed session object or an already-resolved str; unify shapes later.
        if self.session_any_mode:
            sess = inds[0] if isinstance(inds[0], str) else str(inds[0].session)
            return Key.pair(sess, inds[1], inds[2])
        return Key.pair(str(self.key.session), inds[0], inds[1])

    def toggle_together(self, pairs):
        for p in pairs:
            pt = tuple(p)
            if pt in [tuple(x) for x in self.together_pairs]:
                self.together_pairs = [x for x in self.together_pairs if tuple(x) != pt]
            else:
                self.together_pairs.append(pt)
        self.root.mainview.request_render()

    def clear_together(self):
        self.together_pairs.clear()
        self.root.mainview.request_render()

    def _pairs_for_ptr_key(self, key) -> set:
        ptr = self.cd.ptr.get(key.ptr())
        pairs = ptr.pair_set if ptr is not None else set()
        return pairs | self.cd.type_pairs(key) if self.show_all_pairs else pairs

    def apply_sel_for_key(self, key=None):
        key = key or self.key
        self.sd.reconcile(key, self._pairs_for_ptr_key(key))
