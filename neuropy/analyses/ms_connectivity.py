import datetime
import glob
import json
import math
import os
import copy
import shutil
import weakref
import dataclasses
from dataclasses import dataclass, field
from functools import cached_property
from importlib import import_module
from pathlib import Path as _Path

import numpy as np
import hickle as hkl

try:
    import cupy as cp
except ImportError:
    cp = None

import neuropy.analyses.correlations as correlations
from neuropy.analyses.utils import (_san_np, Config, AnalysisDataset, JsonSavable,
                                    NpzSavable, HklSavable, Cacheable, SetOp, SessionMemoryCache)
from neuropy.analyses.neurons_dataset import Key, NeuronsDataset, NeuronsDatasetConfig
from neuropy.analyses.pair_selection_data import RuleBook, RuleSet, SelectionDataset
from neuropy.analyses.peak_fit import fit_peaks
from neuropy.analyses.placefield_data import PlacefieldCurveData, PlacefieldData
from neuropy.core.nwb_session import NWBDataset
from neuropy.io.fieldmap import FieldMap
from neuropy.io.nwbio import UNITS_SCHEMA
from neuropy.analyses.ccg_transforms import (
    CCGNorm, ConnectionStrength, NormalizeBy, ConnStrengthConfig, lag_window_bins,
    hollow_conv, multiple_correction)
from neuropy.utils.data_storage_util import atomic_write_json
from neuropy.utils.data_management import (bin_token as _bin_token, read_meta,
                                           split_unit_name, is_complete, meta_name)
from collections import defaultdict

_REPO_ROOT = _Path(__file__).resolve().parents[2]
DATA_ROOT = str(_REPO_ROOT / "data")

def _san(v) -> str:
    """Sanitize for dir names ('.' → '-')."""
    return str(v).replace('.', '-')


def _nan_to_none(v):
    """NaN is not valid JSON; an unmeasurable test reads back as null."""
    f = float(v)
    return None if np.isnan(f) else f


class CCGConfig(Config):
    """CCG compute config (`key` → recompute; `derived` → EranConv only)."""

    RESOLUTIONS = {'lowres': 1e-3, 'highres': 0.1e-3/3}

    _groups = {
        'key': ['name', 'resolution', 'bin_size', 'duration', 'conv_window',
                'conn_types', 'use_acceleration', 'symmetrize_ccg'],
        'derived': ['alpha', 'min_lag', 'max_lag', 'tail_intervals', 'tail_source',
                    'min_spkcount', 'spkcnt_scope', 'multiple_correction', 'gray_out', 'pair_on'],
    }
    # the significance parameters: stored together as the rule sets' Defaults, read as attributes
    SIGNIFICANCE_DEFAULTS = ('alpha', 'min_lag', 'max_lag', 'tail_intervals',
                             'min_spkcount', 'spkcnt_scope', 'multiple_correction')

    # "init param": ("kind", choices)  — what a builder UI exposes; defaults come from __init__
    _options = {
        'duration':            ('metric', ['ms', 's']),
        'bin_size':            ('metric', ['ms', 's']),   # blank -> resolution preset
        'resolution':          ('choice', ['lowres', 'highres']),
        'conv_window':         ('metric', ['ms', 's']),
        'alpha':               ('float', None),
        'min_lag':             ('metric', ['ms', 's']),
        'max_lag':             ('metric', ['ms', 's']),
        'tail_source':         ('choice', ['bins', 'conv', 'jitter']),
        'min_spkcount':        ('float', None),
        'spkcount_scope':      ('metric', ['ms', 's']),
        'multiple_correction': ('choice', ['bonferroni', 'fdr_bh']),
        'use_acceleration':    ('choice', [None, True, False]),   # None -> auto-detect CuPy
        'symmetrize_ccg':      ('bool', None),
    }

    def __init__(
        self,
        name="default",
        conn_types: list = None,
        duration: float = 20e-3,
        bin_size: float = None,
        resolution: str = 'lowres',
        resolutions: dict = None,
        conv_window: float = 5e-3,
        alpha: float = 0.05,
        min_lag: float = 1e-3,
        max_lag: float = 3e-3,
        tail_intervals: list = None,   # [(start, end)] in seconds; None edge = window edge
        tail_source: str = 'bins',     # 'bins' | 'conv' | 'jitter'
        min_spkcount=2.5,
        spkcount_scope=12e-3,
        gray_out: dict = None,
        pair_on: dict = None,
        significance_defaults: dict = None,   # overrides the parameters above it names
        multiple_correction: str = 'bonferroni',  # 'bonferroni' or 'fdr_bh'
        use_acceleration=None,  # None → auto-detect CuPy; True/False to override
        symmetrize_ccg=True,
    ):
        if conn_types is None:
            conn_types = [('E', ('pyr', 'pyr')),
                          ('E', ('pyr', 'inter')),
                          ('I', ('inter', 'inter')),
                          ('I', ('inter', 'pyr'))]
        super().__init__()
        self.name = name
        self.resolution = resolution
        self._root = DATA_ROOT

        self.resolutions = dict(resolutions or self.RESOLUTIONS)
        if bin_size is None:
            bin_size = self.resolutions.get(resolution, 1e-3)
        self.bin_size = bin_size
        self.resolutions[resolution] = bin_size

        self.conn_types = conn_types
        self.duration = duration
        self.conv_window = conv_window
        self.tail_source = tail_source   # the CS 'tailed' baseline's; rules set their own
        self.significance_defaults = {}
        self.alpha = alpha
        self.multiple_correction = multiple_correction
        self.min_lag = min_lag
        self.max_lag = max_lag
        self.tail_intervals = (tail_intervals if tail_intervals is not None
                               else [(None, -min_lag), (max_lag, None)])
        self.min_spkcount = min_spkcount
        self.spkcnt_scope = spkcount_scope
        for k, v in (significance_defaults or {}).items():
            setattr(self, k, v)
        self.gray_out = dict(gray_out or {})
        self.pair_on = dict(pair_on or {})
        self.use_acceleration = use_acceleration
        self.symmetrize_ccg = symmetrize_ccg

    def _default(name):
        return property(lambda self: self.significance_defaults[name],
                        lambda self, v: self.significance_defaults.__setitem__(name, v))

    alpha = _default('alpha')
    min_lag, max_lag = _default('min_lag'), _default('max_lag')
    multiple_correction = _default('multiple_correction')
    min_spkcount, spkcnt_scope = _default('min_spkcount'), _default('spkcnt_scope')
    del _default

    @property
    def tail_intervals(self) -> list:
        return [tuple(iv) for iv in self.significance_defaults['tail_intervals']]

    @tail_intervals.setter
    def tail_intervals(self, intervals) -> None:
        """Tuples, not lists: this travels into cache keys, and JSON reads it back as lists."""
        self.significance_defaults['tail_intervals'] = [tuple(iv) for iv in (intervals or [])]

    @property
    def conn_types_E(self):
        return [ct for ei, ct in self.conn_types if ei == 'E']

    @property
    def conn_types_I(self):
        return [ct for ei, ct in self.conn_types if ei == 'I']

    @property
    def conn_types_flat(self):
        return [ct for _, ct in self.conn_types]

    @property
    def conn_types_labeled(self):
        """Same order as ``conn_types_flat``, with E/I labels."""
        return list(self.conn_types)

    @staticmethod
    def conn_type_label(ei, ct) -> str:
        """Labeled conn-type string, e.g. "E PYR→PYR" (matches Key.type_label())."""
        parts = [p for p in (ei, Key.format_conn_type(ct) if ct else '') if p]
        return ' '.join(parts)

    @property
    def conn_type_labels(self) -> list[str]:
        """All conn types as labeled strings, in config order."""
        return [self.conn_type_label(ei, ct) for ei, ct in self.conn_types]

    def parse_conn_type_label(self, label: str):
        """(excitability, conn_type) for a label, or (None, None) if unknown."""
        for ei, ct in self.conn_types:
            if self.conn_type_label(ei, ct) == label:
                return ei, ct
        return None, None

    def at(self, resolution: str) -> 'CCGConfig':
        """This conf at another resolution — bin_size and every derived lag bin follow."""
        return self if resolution == self.resolution else self.copy(
            bin_size=self.resolutions[resolution], resolution=resolution)

    def floored(self, sampling_rate: float) -> 'CCGConfig':
        """This conf with bins no finer than one sample: what a session at *sampling_rate* is computed and stored at."""
        floor = 1.0 / (sampling_rate or np.inf)
        return self.copy(bin_size=floor) if self.bin_size < floor else self

    @property
    def center_bin(self) -> int:
        return int(self.duration / self.bin_size // 2)

    @property
    def nbins(self) -> int:
        return int(self.duration / self.bin_size) + 1

    @property
    def min_lag_bin(self) -> int:
        return lag_window_bins(self.min_lag, self.max_lag,
                               self.bin_size, self.center_bin)[0]

    @property
    def max_lag_bin(self) -> int:
        return lag_window_bins(self.min_lag, self.max_lag,
                               self.bin_size, self.center_bin)[1]

    def save_path(self, suffix='config') -> str:
        """Path under ``data/project_{name}/ccg/config/``."""
        base = os.path.join(self._root, f"project_{self.name}", "ccg", "config",
                            f"{self.name}_{self.resolution}")
        return f"{base}_{suffix}" if suffix else base

    def __reduce__(self):
        return type(self), (), self.__dict__

    def __setstate__(self, state: dict) -> None:
        """JSON has no tuples, so conn types come back as lists — they must stay hashable."""
        state = dict(state)
        legacy = {k: state.pop(k) for k in ('aux_tests', 'default_significance_rules', 'rule_groups')
                  if k in state}   # configs from before rule sets
        if legacy and 'gray_out' not in state:
            state.update(RuleBook.from_legacy({**state, **legacy}).conf_fields())
        state.pop('rule_sets', None)   # shared across projects: data/rule_sets.json
        defaults = state.pop('significance_defaults', {})   # merged: a key the file lacks keeps its default
        for d in (state, defaults):   # the retired built-in screen's I neighbour cut
            d.pop('alpha2', None)
        if 'tail_source' in defaults:   # no longer a rule default: rules set their own
            state.setdefault('tail_source', defaults.pop('tail_source'))
        super().__setstate__(state)
        self.significance_defaults.update(defaults)
        self.conn_types = [(ei, tuple(ct)) for ei, ct in self.conn_types]

    def __str__(self):
        s = ""
        for key, val in self.__dict__.items():
            s += f"{key}: {val}\n"
        s += f"config file: {self.save_path()}\n"
        return s


class ProjectConfig(JsonSavable):
    """Where a project's sessions came from — header at ``project_<name>/project_plan.json``."""

    def __init__(self, name: str = 'default', source: str = None, format: str = None,
                 dataset: str = None, fields: dict = None, nd_conf: dict = None,
                 sampling_rate: float = None, sampling_rate_inferred: bool = False,
                 sampling_rate_overrides: dict = None, resolution: list = None,
                 built_at: str = None, session_names: list = None, root: str = DATA_ROOT):
        super().__init__()
        self.name = name
        self.source = source
        self.format = format
        self.dataset = dataset      # neuropy.io.datasets module supplying session_name + FIELDS
        self.fields = fields
        self.nd_conf = nd_conf      # NeuronsDatasetConfig kwargs this project was built with
        self.sampling_rate = sampling_rate   # the dataset's signature clock; None = read each file
        self.sampling_rate_inferred = sampling_rate_inferred   # recovered, not stated by the source
        self.sampling_rate_overrides = sampling_rate_overrides or {}
        self.resolution = resolution
        self.built_at = built_at    # set once the build succeeded; absent means it never finished
        self.session_names = session_names or []
        self._root = root

    def save_path(self, **_) -> str:
        return os.path.join(self._root, f"project_{self.name}", "project_plan")

    @property
    def built(self) -> bool:
        """Whether a build ever ran to completion — a bare header is a failed attempt."""
        return self.built_at is not None

    def mark_built(self, session_names: list) -> None:
        """Stamp the header now that the project loaded; call only after a build succeeds."""
        self.built_at = datetime.datetime.now().isoformat(timespec='seconds')
        self.session_names = [str(s) for s in session_names]
        self.save()

    @property
    def conventions(self):
        """The dataset module — its session_name, FIELDS, and label lists."""
        return import_module(f'neuropy.io.datasets.{self.dataset}') if self.dataset else None

    @property
    def naming(self):
        """How this dataset names a session; the file stem when it declares no rule."""
        return self.conventions.session_name if self.dataset else None

    @property
    def scannable(self) -> bool:
        """True when the header alone can find its sessions: a source to scan, or a dataset naming its own."""
        return bool(self.source) or hasattr(self.conventions, 'sessions')

    def sessions(self) -> list:
        """This project's sessions, read and mapped as the header describes."""
        if not self.source:
            return self.conventions.sessions()
        return NWBDataset(self.source, naming=self.naming).sessions(
            FieldMap(UNITS_SCHEMA, self.fields), sampling_rate=self.sampling_rate,
            overrides=self.sampling_rate_overrides)


def build_project(header: ProjectConfig, ccg_conf: CCGConfig, compute: bool = False):
    """Create a project: record how to read it, open it, and stamp it once the run finished."""
    header.save()
    ccg_conf.save()
    neurons, cd, sd = open_project(header.name)
    if compute:
        cd.get_ccg()
    header.mark_built([k.session for k in neurons.session_keys])
    return neurons, cd, sd


def projects_on_disk(root: str = DATA_ROOT) -> list:
    """Names of the projects that have a saved header, in name order."""
    base = _Path(root)
    return [d.name[len('project_'):] for d in sorted(base.iterdir())
            if d.is_dir() and (d / 'project_plan.json').is_file()] if base.is_dir() else []


def open_project(name: str = None, sessions: list = None):
    """Everything a project is, from its header; falls back to the first on disk."""
    available = projects_on_disk()
    if name not in available:
        name = available[0]
    header = ProjectConfig(name=name)
    header.load()
    conf = CCGConfig(name=name)
    conf.load()
    nd_conf = NeuronsDatasetConfig(**(header.nd_conf or {}))
    # A scannable project finds and names its own sessions, so it ignores any the
    # caller offered: those belong to whichever project the caller had open, and
    # its naming rule reads paths, not the session objects handed in here.
    if header.scannable:                       # scannable source -> stage 1 names them
        if sessions is not None:
            print(f"[open_project] {name!r} scans its own source; ignoring the "
                  f"{len(sessions)} session(s) passed in", flush=True)
        neurons = NeuronsDataset(header.sessions(), nd_conf,
                                 naming=None if header.source else header.naming)
    elif sessions is None:
        raise ValueError(
            f"project {name!r} is {header.format}: it has no source to scan, "
            "so open_project(name, sessions) must be given its sessions")
    else:                                      # caller-supplied (ProcessData) -> name them here
        neurons = NeuronsDataset(sessions, nd_conf, naming=header.naming)
    cd = CCGDataset(conf, neurons, header=header)
    neurons.load_tags(cd.save_path, missing_ok=True)
    cd.missing_sessions()
    sd = SelectionDataset(cd)
    sd.load_sessions()
    cd.sync_pointers(sd.kept_pairs())
    return neurons, cd, sd


@dataclass(eq=False)
class CCGBatchRequest:
    """UI batch ticket expanded into per-session ``CCGSourceConfig`` children."""
    name: str
    t0: float | str
    t1: float | str
    scope: str = ''                                      # '' | 'all' | a session
    sessions: list = field(default_factory=list)
    n_splits: int = 1
    seg_len_sec: float = 0.0                             # >0 sizes the splits instead of n_splits
    discard_last: bool = False                           # drop the short tail a fixed length leaves
    overlap_raw: float = 0.0
    overlap_unit: str = 'sec'                            # 'sec' | 'min' | 'hr' | '%'
    filter_state: list = field(default_factory=list)
    split_mode: str = 'raw_span'                          # 'raw_span' | 'equal_effective'

    _JSON_KEYS = frozenset([
        'name', 't0', 't1', 'scope', 'sessions', 'n_splits', 'seg_len_sec', 'discard_last',
        'overlap_raw', 'overlap_unit', 'filter_state', 'split_mode',
    ])

    def splits_for(self, span_sec: float) -> int:
        """Split count for a span: a fixed segment length sizes them, else n_splits stands."""
        if self.seg_len_sec <= 0:
            return max(1, self.n_splits)
        exact = span_sec / self.seg_len_sec
        return max(1, int(exact) if self.discard_last else math.ceil(exact - 1e-9))

    @staticmethod
    def resolve_overlap_sec(t0, t1, overlap_raw, overlap_unit) -> float:
        """Convert overlap value + unit to seconds (`%` needs numeric t0/t1)."""
        dur = (t1 - t0) if not (isinstance(t0, str) or isinstance(t1, str)) else 0.0
        factor = {'sec': 1.0, 'min': 60.0, 'hr': 3600.0, '%': dur / 100.0}[overlap_unit]
        return max(0.0, overlap_raw * factor)

    def _key(self) -> tuple:
        fs = tuple((str(th['name']), tuple(str(x) for x in th['labels']))
                   for th in self.filter_state)
        return (str(self.name), str(self.t0), str(self.t1), str(self.scope),
                str(self.split_mode), fs)
    def __eq__(self, other) -> bool:
        return isinstance(other, CCGBatchRequest) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def serialize(self) -> dict:
        return {k: getattr(self, k) for k in self._JSON_KEYS}

    @classmethod
    def deserialize(cls, d: dict) -> 'CCGBatchRequest':
        return cls(**{k: d[k] for k in cls._JSON_KEYS if k in d})


_UNIT_META = ('session', 'segment', 'bin_size', 'n_bins')


class CCGSourceConfig(Config):
    """One custom segment's timing/filter metadata (owns its ``Key``)."""

    _groups = {
        'key': ['name', 't0', 't1', 'filter_state'],
    }
    _JSON_KEYS = frozenset([
        't0', 't1', 'overlap_sec', 'filter_state', 'active_duration',
    ])

    def __init__(self, key, t0=None, t1=None, overlap_sec=0.0,
                 filter_state=None, active_duration=None, firing_rates=None, families=None):
        super().__init__(ignored_attrs=['key', *_UNIT_META])   # the unit json writes these itself
        self.key = key
        self.families = families
        self.t0 = self._coerce_time(t0)
        self.t1 = self._coerce_time(t1)
        self.overlap_sec = overlap_sec
        self.firing_rates = firing_rates
        self.filter_state = filter_state
        # effective seconds; fall back to span only when both bounds are numeric
        if active_duration is None and not (isinstance(self.t0, str) or self.t0 is None
                                            or isinstance(self.t1, str) or self.t1 is None):
            active_duration = self.t1 - self.t0
        self.active_duration = active_duration

    @staticmethod
    def _coerce_time(v):
        """Pass through None/start/end; else float."""
        if v is None or (isinstance(v, str) and v.lower() in ('start', 'end')):
            return v
        return float(v)

    @property
    def name(self) -> str:
        return self.key.segment

    @property
    def total_time_hours(self) -> float | None:
        """From ``active_duration`` (not stored separately)."""
        return None if self.active_duration is None else self.active_duration / 3600.0

    def _stem(self) -> str:
        return f"{_san(self.key.segment)}.{_san(self.key.session)}"

    def data_dir(self, resolution, bin_size=None) -> str:
        token = _bin_token(bin_size) if bin_size else _san(resolution)
        return os.path.join(self._root, 'custom_ccg', f"{self._stem()}.{token}")

    def save_path(self) -> str:
        """Every unit dir's json carries this whole config; any one of them reads back."""
        units = sorted(glob.glob(os.path.join(self._root, 'custom_ccg', f"{self._stem()}.*",
                                              f"{self._stem()}.json")))
        return units[0][:-len('.json')] if units else os.path.join(self._root, 'custom_ccg', self._stem())

    def erase(self) -> None:
        """Remove everything on disk named for this segment: the config json and every unit dir."""
        base = self.save_path()
        for d in glob.glob(base + '.*'):
            shutil.rmtree(d, ignore_errors=True) if os.path.isdir(d) else os.remove(d)

    @staticmethod
    def stem_to_key(stem: str) -> 'Key':
        segment, session = stem.split('.')
        return Key(segment=segment, session=session)

    @property
    def t0_sec(self) -> float:
        """Numeric t0; raises if unresolved sentinel."""
        if isinstance(self.t0, str):
            raise ValueError(f"t0='{self.t0}' is unresolved — call resolve(session) first")
        return float(self.t0)

    @property
    def t1_sec(self) -> float:
        """Numeric t1; raises if unresolved sentinel."""
        if isinstance(self.t1, str):
            raise ValueError(f"t1='{self.t1}' is unresolved — call resolve(session) first")
        return float(self.t1)


_PAIR_SETS = weakref.WeakKeyDictionary()   # CCGPointer -> (inds, picked, pair set): off the instance, so never saved


class CCGPointer(HklSavable):
    """Indices of significant pairs into ``CCGData``, plus pairs picked by hand outside the screen."""
    IGNORED_KEYS = ('conf', '_root', '_ignored_attrs')
    picked = np.empty((0, 2), dtype=int)   # class default: pointers saved before picking existed

    def __init__(
        self,
        key,
        inds,
        conf: CCGConfig = None,
        root=DATA_ROOT,
    ):
        super().__init__(ignored_attrs=self.IGNORED_KEYS)
        self.key = key
        raw = _san_np(inds)
        self._inds = np.empty((0, 3), dtype=int) if (raw is None or raw.size == 0) else raw
        if conf is None:
            raise ValueError("CCGPointer requires a CCGConfig")
        self.conf = conf
        self._root = root

    @property
    def inds(self):
        if self._inds.ndim == 2 and self._inds.shape[1] == 2:
            self._inds = np.column_stack(
                [np.zeros(len(self._inds), dtype=int), self._inds])
        if self._inds.size and (self._inds[:, -2] == self._inds[:, -1]).any():
            self._inds = self._inds[self._inds[:, -2] != self._inds[:, -1]]   # stale pointers predate the eranconv ACG filter
        return self._inds

    @property
    def stored_by_segment(self) -> bool:
        """inds carries a segment column, so a row names one segment, not the session sum."""
        return True

    @property
    def pairs(self):
        return SetOp.unique(self.inds[:, 1:])  # unique (ref, tgt)

    @property
    def screened_set(self) -> set:
        """Unique ``(ref, tgt)`` pairs the screen passed."""
        return {(int(r), int(t)) for r, t in self.pairs}

    @property
    def pair_set(self) -> frozenset:
        """Screened and picked ``(ref, tgt)`` pairs, rebuilt only when inds or picked are replaced."""
        memo = _PAIR_SETS.get(self)
        if memo is None or memo[0] is not self.inds or memo[1] is not self.picked:
            memo = _PAIR_SETS[self] = (self.inds, self.picked, frozenset(self.screened_set | self.picked_set))
        return memo[2]

    @property
    def picked_set(self) -> set:
        return {(int(r), int(t)) for r, t in self.picked}

    def pick(self, pairs) -> None:
        new = sorted(set(pairs) - self.pair_set)
        self.picked = np.vstack([self.picked, np.array(new, dtype=int).reshape(-1, 2)])

    @property
    def n_pairs(self):
        return self.pairs.shape[0]

    @staticmethod
    def _dir_base(root, conf) -> str:
        """Pointer file stem under project root."""
        return os.path.join(root, "ccg", "pointers", f"{conf.name}_{conf.resolution}")

    def save_path(self) -> str:
        return f"{self._dir_base(self._root, self.conf)}_ccgpointers_{self.key.session}"

    @classmethod
    def load(cls, ptr: dict, conf: 'CCGConfig', root: str = DATA_ROOT) -> str:
        base = cls._dir_base(root, conf)
        files = glob.glob(base + '_ccgpointers_*.hkl')
        if not files:
            return 'missing'
        ptr.clear()
        for f in files:
            try:
                bundle = hkl.load(f)
                for p in (bundle.values() if isinstance(bundle, dict) else [bundle]):
                    if isinstance(p, cls):
                        p.conf = conf
                        p._root = root
                        p._ignored_attrs = cls.IGNORED_KEYS   # unpickling skips __init__, which sets it
                        ptr[p.key.ptr()] = p
            except Exception as exc:
                print(f"[CCGPointer] skip {f}: {exc}")
        if not ptr:
            return 'missing'
        print(f"[CCGPointer] loaded {len(ptr)} pointers ← {base}_*.hkl")
        return 'loaded'

    def __str__(self):
        sess = getattr(self.key, 'session', '?')
        ct   = getattr(self.key, 'conn_type', '?')
        return (f"CCGPointer(session={sess}, conn_type={ct}, "
                f"n_pairs={self.n_pairs}, inds={self._inds.shape})")


class _CCGData(NpzSavable):
    def __init__(self, key, ccg=None, ccg_null=None, pval=None, qval=None, root=DATA_ROOT,
                 bin_size=None, segment=None, src=None):
        super().__init__()
        self.key = key
        self._root = root  # caller-supplied npy target dir
        self.ccg = ccg
        self.ccg_null = ccg_null
        self.pval = pval
        self.qval = qval
        self.bin_size = bin_size
        self.segment = segment
        self.src = src

    def save(self):
        super().save(path=self._root)
        cfg = self.src.serialize() if self.src is not None else {}
        meta = {'session': str(self.key.session), 'segment': self.segment,
                'families': cfg.pop('families', None),
                'bin_size': self.bin_size, 'n_bins': int(self.ccg.shape[-1]), **cfg}
        atomic_write_json(os.path.join(self._root, meta_name(self._root)),
                          {k: v for k, v in meta.items() if v is not None})



class CCGData(NpzSavable):
    """Session CCG arrays ``[seg, ref, tgt, bin]`` and p-values."""
    IGNORED_KEYS = ('conf', 'key', '_root', '_ignored_attrs', 'sources')

    def __init__(self, key, conf, ccg=None, ccg_null=None, pval=None, qval=None, root=None):
        super().__init__(ignored_attrs=self.IGNORED_KEYS)
        self.key = key
        self.conf = conf
        self._root = _Path(root) if root is not None else DATA_ROOT / f'project_{self.conf.name}'
        self.ccg = ccg
        self.ccg_null = ccg_null
        self.pval = pval
        self.qval = qval
        self.sources = {}
        self._pval_corrected = None
        self._qval_corrected = None
        self.set_arrays()

    def copy(self) -> 'CCGData':
        """Deep copy of arrays (safe for in-place transforms)."""
        c = CCGData(key=self.key, conf=self.conf,
                    ccg=None if self.ccg is None else self.ccg.copy(),
                    ccg_null=None if self.ccg_null is None else self.ccg_null.copy(),
                    pval=None if self.pval is None else self.pval.copy(),
                    qval=None if self.qval is None else self.qval.copy(),
                    root=str(self._root))
        c.sources = dict(self.sources)
        return c

    def set_arrays(self):
        """Ensure 4D arrays and refresh multiple-test correction."""
        for name in ('ccg', 'ccg_null', 'pval', 'qval'):
            setattr(self, name, CCGData._ensure_4d(getattr(self, name)))
        self.refresh_corrected()

    def load(self, path=None):
        super().load(path=path)
        self.set_arrays()
        return self

    def refresh_corrected(self):
        self._pval_corrected = self._qval_corrected = None

    @property
    def pval_corrected(self):
        if self._pval_corrected is None and self.pval is not None:
            _, self._pval_corrected = _multiple_correction(
                self.pval, self.conf.alpha, method=self.conf.multiple_correction)
        return self._pval_corrected

    @property
    def qval_corrected(self):
        if self._qval_corrected is None and self.qval is not None:
            _, self._qval_corrected = _multiple_correction(
                self.qval, self.conf.alpha, method=self.conf.multiple_correction)
        return self._qval_corrected

    @staticmethod
    def _ensure_4d(a):
        return a[np.newaxis, ...] if a is not None and a.ndim == 3 else a

    @property
    def n_segment(self):
        return self.ccg.shape[0]
    
    @property
    def n_ref(self):
        return self.ccg.shape[1]

    @property
    def n_tgt(self):
        return self.ccg.shape[2]

    def _ref_tgt_grid(self):
        n_ref, n_tgt = self.n_ref, self.n_tgt
        return np.meshgrid(np.arange(n_ref), np.arange(n_tgt), indexing="ij")

    @property
    def segment_names(self) -> list:
        """In-memory segment labels (dim0 stack order); index 0 is whole-session ``all``."""
        return ['all'] + list(self.sources.keys())

    def has_segment(self, label: str) -> bool:
        """True if *label* is on dim0 of this array (index 0 'all' is always present)."""
        if not label or label == 'all':
            return self.ccg is not None
        return label in self.segment_names and self.segment_index(label) < self.n_segment

    def segment_index(self, label: str) -> int:
        """dim0 index of *label*; unknown/'all'/None → 0 (whole session)."""
        names = self.segment_names
        return names.index(label) if label in names else 0

    def segment_name(self, idx: int) -> str:
        """Label at dim0 *idx* (inverse of segment_index)."""
        return self.segment_names[idx]
    
    def attach_segment(self, src: 'CCGSourceConfig', seg: 'CCGData', *, save: bool = True):
        self.drop_segment(src.name)
        for attr in ('ccg', 'ccg_null', 'pval', 'qval'):
            a, b = getattr(self, attr), CCGData._ensure_4d(getattr(seg, attr))
            if a is not None and b is not None:
                setattr(self, attr, np.concatenate([a, b[:1]], axis=0))
        self.sources[src.name] = src
        self.refresh_corrected()
        if save:
            self.save_segment(src.name)

    def save(self):
        _CCGData(key=self.key,
                ccg=self.ccg[0],
                ccg_null=self.ccg_null[0] if self.ccg_null is not None else None,
                pval=self.pval[0] if self.pval is not None else None,
                qval=self.qval[0] if self.qval is not None else None,
                root =self.save_path(),
                bin_size=self.conf.bin_size, segment='full'
        ).save()

    def save_segment(self, seg_name: str):
        seg_idx = self.segment_index(seg_name)
        src = self._src(seg_name)
        _CCGData(key=self.key,
                ccg=self.ccg[seg_idx],
                ccg_null=self.ccg_null[seg_idx] if self.ccg_null is not None else None,
                pval=self.pval[seg_idx] if self.pval is not None else None,
                qval=self.qval[seg_idx] if self.qval is not None else None,
                root=src.data_dir(self.key.resolution, self.conf.bin_size),
                bin_size=self.conf.bin_size, segment=seg_name, src=src
        ).save()

    def drop_segment(self, seg_name: str):
        """Drop segment from memory (index 0 is permanent)."""
        if seg_name not in self.segment_names:  # not attached in this resolution → nothing to drop
            return
        i = self.segment_index(seg_name)
        if i != 0:
            for _ in ('ccg', 'ccg_null', 'pval', 'qval'):
                a = getattr(self, _)
                if a is not None:
                    setattr(self, _, np.delete(a, i, axis=0))
            self.sources.pop(seg_name, None)

    def delete_segment(self, seg_name: str):
        """Remove segment from disk and memory."""
        src = CCGSourceConfig(key=self.key.change(segment=seg_name))
        src._root = str(self._root)
        if seg_name in self.sources:
            self.drop_segment(seg_name)
        src.erase()

    def load_segment(self, seg_name: str):
        src = CCGSourceConfig(key=self.key.change(segment=seg_name))
        src._root = str(self._root)
        src.load()
        d = src.data_dir(self.key.resolution, self.conf.bin_size)
        seg = _CCGData(key=self.key, root=str(d))
        seg.load(path=d)
        self.attach_segment(src, seg, save=False)

    def __str__(self):
        shape = self.ccg.shape if self.ccg is not None else None
        return (f"CCGData(session={getattr(self.key,'session','?')}, "
                f"resolution={getattr(self.key,'resolution','?')}, shape={shape})")

    def to_save_name(self):
        return f"{_san(self.key.session)}.{_bin_token(self.conf.bin_size)}"

    @staticmethod
    def from_save_name(name, resolutions=None):
        session, token = split_unit_name(name)
        labels = {_bin_token(bs): lb
                  for lb, bs in (resolutions or CCGConfig.RESOLUTIONS).items()}
        return Key(session=session, resolution=labels.get(token, token))

    def save_path(self) -> str:
        return self._root / 'ccg' / 'ccgdata' / self.to_save_name()

    def _src(self, seg_name) -> 'CCGSourceConfig':
        """Segment ``CCGSourceConfig`` with project root set."""
        src = self.sources[seg_name]
        src._root = str(self._root)
        return src

    def p_values(self, excitability: str) -> tuple:
        """(raw, corrected) p for *excitability*: inhibition tests the lower tail, held in qval."""
        if excitability == 'I':
            return self.qval, self.qval_corrected
        return self.pval, self.pval_corrected

    def pair(self, seg_idx: int, ref: int, tgt: int, excitability: str) -> tuple:
        """Per-bin (ccg, baseline, p, p corrected) for one pair on one segment."""
        def sl(a):
            return None if a is None else a[seg_idx, ref, tgt, :]
        return (sl(self.ccg), sl(self.ccg_null),
                *(sl(a) for a in self.p_values(excitability)))

    def mean_ccg(self, ref: int, tgt: int, seg_idx: int) -> float:
        ccg = self.ccg
        return float(np.mean(ccg[seg_idx, ref, tgt, :]))

    def screened(self, seg_idx: int, excitability: str) -> np.ndarray:
        lb, ub = int(self.conf.min_lag_bin), int(self.conf.max_lag_bin)
        return self.p_values(excitability)[1][seg_idx, :, :, lb:ub].min(axis=-1) <= self.conf.alpha

    def min_pval(self, ref: int, tgt: int, seg_idx: int, excitability: str) -> float:
        pval = self.p_values(excitability)[0]
        if pval is None:
            return 1.0
        lb, ub = int(self.conf.min_lag_bin), int(self.conf.max_lag_bin)
        sl = pval[seg_idx, ref, tgt, lb:ub]
        if sl.size == 0:
            return 1.0
        m = float(np.nanmin(sl))
        return m if np.isfinite(m) else 1.0


class CCGDataset(AnalysisDataset, Cacheable):
    """Experiment CCG store, pointers, and compute/load API."""

    _ccg: dict[CCGData]
    ptr: dict[CCGPointer] 
    src_conf: CCGSourceConfig
    conf: CCGConfig
    nd: NeuronsDataset

    def __init__(self, conf: CCGConfig, nd=None, src_conf=None, save_path=DATA_ROOT,
                 header: 'ProjectConfig' = None):
        if conf is None:
            raise ValueError("CCGDataset requires a CCGConfig — conf must not be None")
        super().__init__(conf)
        self.header = header
        self.conf_meta = {
            'resolution':['lowres', 'highres']
            }
        self.save_path = os.path.join(save_path, f"project_{self.conf.name}")
        self.conf._root = save_path
        self.nd = nd
        self._ccg = {}
        self.ptr = {}
        self.src_conf = src_conf
        if self.src_conf is not None:
            self.src_conf._root = save_path
        self.cache = SessionMemoryCache(self._ccg)
        self._applied_norm_methods: list[str] | None = None
        self._custom_keys_cache: tuple | None = None
        self._jitter_results: dict = {}   # nd_key -> {(ref, tgt, res_key, seg): jitter tuple}
        self._extend_tails: dict = {}     # (unit dir, norms, tail intervals) -> extend_tail result
        self._peak_fits: dict = {}        # (ptr key, ref, tgt, segment, baseline method, fit params) -> PeakSet | None
        self.conn_strength_config: ConnStrengthConfig | None = None
        self.conn_strength: dict = {}
        if src_conf is not None:
            return
        CCGPointer.load(self.ptr, self.conf, root=self.save_path)

    @property
    def sessions(self) -> list:
        """The project's constituents, as its plan declares them."""
        return self.header.session_names

    def session_rate(self, key: Key) -> float | None:
        """A session's sampling rate: its neurons' when loaded, else what the plan declares; None = undeclared."""
        if self.nd is not None:
            return self.nd.neurons_for(key).sampling_rate
        if self.header is None:   # a scoring-only dataset: the plan on disk still names the rate
            self.header = ProjectConfig(name=self.conf.name)
            self.header.load()
        return self.header.sampling_rate_overrides.get(str(key.session), self.header.sampling_rate)

    def ccg_for(self, key: Key):
        """Lazy-load ``CCGData`` for ``key`` (segments on dim0)."""
        sk = key.cd()
        data = self._ccg.get(sk)
        if data is None:
            self.get_ccg(sk)
            data = self._ccg.get(sk)
            if data is None:   # a cached load that didn't carry this session
                return None
        if not data.has_segment(key.segment):
            self._load_segment(key)
        return data

    def pair_slices(self, key: Key):
        """Per-pair CCG slices for ``key.segment`` (label resolved against this resolution's array)."""
        data = self.ccg_for(key)
        if data is None or data.ccg is None:
            return None
        seg = self.segment_index(key, key.segment)
        if seg >= data.ccg.shape[0]:   # segment not computed at this resolution
            return None
        return data.pair(seg, key.ref, key.tgt, key.excitability)

    def live_sessions(self) -> set:
        """Sessions with in-memory ``CCGData``."""
        return {str(k.session) for k in self._ccg}

    def missing_sessions(self) -> list:
        """``nd`` sessions with no CCG pointers on disk; warns if any."""
        on_disk = {str(k.session) for k in self.ptr}
        missing = [name for s in self.nd._sessions
                   if (name := s.session_name) not in on_disk]
        if missing:
            print(f"[CCGDataset] {len(missing)} of {len(self.nd._sessions)} sessions "
                  f"have no CCGs computed yet: {missing}")
        return missing

    @property
    def ccg_dir(self):
        return os.path.join(self.save_path, "ccg", "ccgdata")

    def check_file_integrity(self, file_path):
        pass

    def _list_dir(self, dir, decode):
        return [decode(os.path.basename(d)) for d in glob.glob(os.path.join(dir, '*'))
                if os.path.isdir(d) and is_complete(d)]

    @property
    def data_root(self):
        """Parent of all ``project_*`` dirs (dataset-family root)."""
        return os.path.dirname(self.save_path)

    @property
    def selections_dir(self):
        return os.path.join(self.save_path, "selections")

    @property
    def stats_results_dir(self):
        return os.path.join(self.save_path, "stats_results")

    @property
    def placefield_dir(self):
        return os.path.join(self.save_path, "placefield")

    @cached_property
    def placefields(self) -> PlacefieldData:
        return PlacefieldData.load_dir(self.placefield_dir)

    @cached_property
    def placefield_curves(self) -> PlacefieldCurveData:
        return PlacefieldCurveData.load_dir(os.path.join(self.save_path, "placefields"))

    @property
    def custom_dir(self):
        return os.path.join(self.save_path, "custom_ccg")

    @property
    def extend_dir(self):
        return os.path.join(self.save_path, "extend_ccg")

    @staticmethod
    def extend_name(window_ms: float, bin_ms: float) -> str:
        """The only name an extend set gets: its window and bin."""
        return f"extend_{window_ms:g}ms_bin{bin_ms:g}ms"

    def extend_unit_dir(self, name: str, key, window_ms: float, bin_ms: float) -> str:
        """One unit per (segment, session) under the set's name, named like a custom-CCG unit."""
        return os.path.join(self.extend_dir, _san(name),
                            f"{key.segment}.{key.session}.{_bin_token(bin_ms / 1000.0)}")

    def saved_extends(self) -> list:
        """(name, session, window_ms, bin_ms, n_computed, segment) per stored extend unit."""
        out = []
        for d in sorted(glob.glob(os.path.join(self.extend_dir, '*', '*', ''))):
            m = read_meta(d)
            if m is not None:
                out.append((m['name'], m['session'], m['window_ms'], m['bin_ms'],
                            m['n_computed'], m['segment']))
        return out

    def extend_ccg_for(self, name: str, key, window_ms: float, bin_ms: float):
        """``(ccg [ref, tgt, bin], computed [ref, tgt])`` of one stored unit, or None when never saved."""
        d = self.extend_unit_dir(name, key, window_ms, bin_ms)
        if not os.path.isfile(os.path.join(d, 'ccg.npy')):
            return None
        return (np.load(os.path.join(d, 'ccg.npy'), mmap_mode='r'),
                np.load(os.path.join(d, 'computed.npy')))

    def extend_tail(self, key, name: str, active_norms) -> tuple | None:
        """``(tail mean [ref, tgt], NaN where not computed; tail range)`` from extend *name* at *key*'s session, segment and bin; None when no unit matches."""
        seg = key.segment or 'all'
        conf = self.conf.at(key.resolution)
        unit = next(((w, b) for n, s, w, b, _, sg in self.saved_extends()
                     if n == name and s == str(key.session) and sg == seg
                     and np.isclose(b / 1000.0, conf.bin_size)), None)
        if unit is None:
            return None
        memo = (self.extend_unit_dir(name, key.change(segment=seg), *unit),
                tuple(sorted(n.name for n in active_norms)), tuple(map(tuple, conf.tail_intervals)))
        if memo not in self._extend_tails:
            ext, computed = self.extend_ccg_for(name, key.change(segment=seg), *unit)
            refs, tgts = self.ccg_for(key)._ref_tgt_grid()
            ext, _ = CCGNorm.apply(np.asarray(ext, dtype=float), None, refs, tgts, active_norms,
                                   self.nd.neurons_for(key), custom_time_hours=self.time_hours_for(key, seg))
            mask = ConnectionStrength.tail_mask(ext.shape[-1], conf, conf.bin_size)
            self._extend_tails[memo] = (np.where(computed, ext[..., mask].mean(axis=-1), np.nan),
                                        ConnectionStrength.tail_range(mask, conf.bin_size))
        return self._extend_tails[memo]

    def compute_extend(self, name: str, key, window_ms: float, bin_ms: float, pairs) -> str:
        """Extend every combination of the neurons *pairs* touch, ACGs included, and merge it into the unit."""
        self.segment_index(key, key.segment)
        src = self.ccg_for(key).sources.get(key.segment)
        sliced = self.nd.sliced_neurons_for(src) if src is not None else None
        neurons = sliced[0] if sliced else self.nd.neurons_for(key)
        inds = np.unique(np.asarray(pairs, dtype=int).ravel())
        duration = window_ms / 1000.0
        bin_size = max(bin_ms, 1000.0 / neurons.sampling_rate) / 1000.0
        sub = np.asarray(correlations.spike_correlations(
            neurons=neurons, neuron_inds=inds, bin_size=bin_size, window_size=duration,
            symmetrize=self.conf.symmetrize_ccg, use_acceleration=self.conf.use_acceleration),
            dtype=float)
        n = neurons.n_neurons
        stored = self.extend_ccg_for(name, key, window_ms, bin_ms)
        ccg = np.array(stored[0]) if stored else np.full((n, n, sub.shape[-1]), np.nan)
        computed = np.array(stored[1]) if stored else np.zeros((n, n), dtype=bool)
        ccg[np.ix_(inds, inds)] = sub
        computed[np.ix_(inds, inds)] = True
        d = self.extend_unit_dir(name, key, window_ms, bin_ms)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, 'ccg.npy'), ccg)
        np.save(os.path.join(d, 'computed.npy'), computed)
        atomic_write_json(os.path.join(d, meta_name(d)), {
            'name': name, 'session': str(key.session), 'segment': str(key.segment),
            'window_ms': window_ms, 'bin_ms': bin_ms, 'n_bins': int(ccg.shape[-1]),
            'n_computed': int(computed.sum()),
            'computed_at': datetime.datetime.now().isoformat(),
        })
        return d

    def saved_sessions(self):
        return self._list_dir(
            self.ccg_dir,
            lambda n: CCGData.from_save_name(n, self.conf.resolutions))

    def saved_customs(self):
        """Custom segment keys from on-disk meta json."""
        return list(dict.fromkeys(self._custom_keys()))

    def segment_intervals(self, key, name: str) -> list | None:
        src = CCGSourceConfig(key=key.nd().change(segment=name))
        src._root = self.save_path
        if not os.path.isfile(src.save_path() + '.json'):
            return self.nd.label_intervals(key.nd(), name)
        src.load()
        return self.nd.resolve_intervals(key.nd(), src.t0, src.t1, src.filter_state)[0] or []

    def custom_windows(self, key) -> list:
        """(segment, effective intervals, config dict) for *key*'s session's saved custom CCGs."""
        out = []
        for k in sorted(self.saved_customs(), key=lambda k: str(k.segment)):
            if str(k.session) != str(key.session):
                continue
            src = CCGSourceConfig(key=k)
            src._root = self.save_path
            with open(src.save_path() + '.json') as f:
                cfg = json.load(f)
            iv, _ = self.nd.resolve_intervals(key, cfg['t0'], cfg['t1'], cfg.get('filter_state'))
            out.append((str(k.segment), iv or [], cfg))
        return out

    @property
    def custom_families_path(self):
        return os.path.join(self.custom_dir, 'families.json')

    def custom_families(self, segments) -> dict:
        """Numbered name-stem families (≥2 members, in name order) merged with the manual ones in ``families.json``."""
        fam = defaultdict(list)
        for seg in sorted(segments):
            stem = seg.rstrip('0123456789')
            if stem != seg:   # 'sd' stays a segment while sd01, sd02 make the family
                fam[stem].append(seg)
        fam = {f: m for f, m in fam.items() if len(m) > 1}
        if os.path.exists(self.custom_families_path):
            with open(self.custom_families_path) as f:
                manual = json.load(f)
            fam.update({f: [s for s in m if s in segments] for f, m in manual.items()})
        return {f: m for f, m in fam.items() if m}

    def save_custom_family(self, name: str, segments: list) -> None:
        path = self.custom_families_path
        manual = {}
        if os.path.exists(path):
            shutil.copy2(path, path + '.bak')
            with open(path) as f:
                manual = json.load(f)
        manual[name] = list(segments)
        atomic_write_json(path, manual)
        
    def by_session(self, session) -> dict:
        """In-memory ``CCGData`` for one session, keyed by ``Key``."""
        return {k: v for k, v in self._ccg.items() if str(k.session) == str(session)}

    def by_resolution(self, resolution) -> dict:
        """In-memory ``CCGData`` at one resolution."""
        return {k: v for k, v in self._ccg.items() if k.resolution == resolution}

    def by_segment(self, segment) -> dict:
        """In-memory ``CCGData`` with matching segment label."""
        return {k: v for k, v in self._ccg.items() if k.segment == segment}

    def available_resolutions(self) -> list:
        """Resolutions available in memory or on disk."""
        return self.conf_meta['resolution']
    
    @property
    def available_sessions(self) -> set:
        """All sessions in memory or on disk."""
        return self.live_sessions() | self.saved_sessions()

    def complete_resolutions(self) -> list:
        """Resolutions every session has CCGs at."""
        gaps = self.check_all_sessions_have_all_resolutions()
        return [r for r in self.available_resolutions() if not any(r in m for m in gaps.values())]

    def check_all_sessions_have_all_resolutions(self, sessions=None) -> dict:
        """``{session: [missing resolutions]}``."""
        if sessions is None:
            sessions = self.sessions
        gaps = {}
        for s in sessions:
            missing = []
            for res in self.available_resolutions():
                key = Key(session=s, resolution=res)
                probe = CCGData(key=key, conf=self.conf.at(res), ccg=None, ccg_null=None,
                                pval=None, qval=None, root=self.save_path)
                if key not in self._ccg and not probe.is_saved:
                    missing.append(res)
            if missing:
                gaps[s] = missing
        return gaps

    @property
    def applied_norm_methods(self) -> list[str] | None:
        return self._applied_norm_methods

    def apply_ccg_transform_for(self, key, active_norms):
        data = self.ccg_for(key).copy()
        if not active_norms:
            return data.ccg, data.ccg_null
        neurons = self.nd.neurons_for(key)
        refs, tgts = data._ref_tgt_grid()
        data.ccg = data.ccg.astype(float)          # norms yield fractions; int counts would truncate
        data.ccg_null = data.ccg_null.astype(float)
        for seg, label in enumerate(data.segment_names):
            data.ccg[seg], data.ccg_null[seg] = CCGNorm.apply(
                data.ccg[seg], data.ccg_null[seg], refs, tgts, active_norms, neurons,
                custom_time_hours=self.time_hours_for(key, label))
        return data.ccg, data.ccg_null

    # PATCH: 'all' has no CCGSourceConfig, so it falls back to session extent — seg 0 should carry its own
    def time_hours_for(self, key, label) -> float | None:
        """Recording hours for a segment — TIME norm divisor."""
        src = self.source_config(key, label)
        if src is not None and src.total_time_hours is not None:
            return float(src.total_time_hours)
        neurons = self.nd.neurons_for(key)
        return (float(neurons.t_stop) - float(neurons.t_start)) / 3600.0

    def apply_ccg_transform(self, active_norms):
        out = copy.deepcopy(self)
        for key, data in out._ccg.items():
            data.ccg, data.ccg_null = out.apply_ccg_transform_for(key, active_norms)
        return out

    def set_significance_window(self, start: float, end: float) -> tuple[int, int]:
        """Move the test window to lags *start*..*end* (seconds); returns its bin range.

        Every consumer reads conf.min_lag/max_lag or the bins derived from them, so
        this is the single place the window changes — no stored result is rewritten,
        because significance and connection strength are both recomputed on read.
        """
        if end < start:
            raise ValueError(f"window end {end} precedes start {start}")
        self.conf.min_lag = float(start)
        self.conf.max_lag = float(end)
        for data in self._ccg.values():
            data.conf.min_lag = float(start)
            data.conf.max_lag = float(end)
        return self.conf.min_lag_bin, self.conf.max_lag_bin

    @property
    def significance_window(self) -> tuple[float, float]:
        """The test window in seconds."""
        return float(self.conf.min_lag), float(self.conf.max_lag)

    def set_tail_window(self, intervals: list, source: str = None) -> None:
        """Replace the tail intervals (seconds, None = window edge) everywhere they are read."""
        for conf in [self.conf] + [d.conf for d in self._ccg.values()]:
            conf.tail_intervals = [tuple(iv) for iv in intervals]
            if source is not None:
                conf.tail_source = source

    def get_conn_strength_for(self, key, active_norms, cfg: ConnStrengthConfig, on: np.ndarray) -> np.ndarray:
        """Connection-strength grid after norms — batch call of the per-pair chain; *on* decides the off pairs."""
        cs = self._conn_strength_raw(key, active_norms, cfg)
        if cfg.off_mode == 'flag':
            return cs
        return np.where(on, 1.0, 0.0) if cfg.off_mode == 'binarize' else np.where(on, cs, 0.0)

    def peak_fit_for(self, key, ref: int, tgt: int, segment: str, method: str, params: tuple):
        """One pair's hi-res peak fit over its *method* baseline in *segment*; *params* follow fit_peaks' bin_s."""
        k = (key.ptr(), ref, tgt, segment, method, params)
        if k not in self._peak_fits:
            hk = key.change(resolution='highres', segment=segment)
            d = self.ccg_for(hk)
            i = self.segment_index(hk, segment)
            bin_s = d.conf.duration / (d.ccg.shape[-1] - 1)
            ccg = d.ccg[i][ref, tgt]
            base = ConnectionStrength.baseline(ccg, d.ccg_null[i][ref, tgt], d.conf, method, bin_size_eff=bin_s)
            self._peak_fits[k] = fit_peaks(ccg, base, bin_s, *params)
        return self._peak_fits[k]

    def _conn_strength_raw(self, key, active_norms, cfg: ConnStrengthConfig) -> np.ndarray:
        data = self.ccg_for(key)
        refs, tgts = data._ref_tgt_grid()
        seg = self.segment_index(key, key.segment)
        neurons, hours = self.nd.neurons_for(key), self.time_hours_for(key, key.segment)
        return ConnectionStrength.conn_strength(
            data.ccg[seg], data.ccg_null[seg], refs, tgts, data.conf,
            metric=cfg.cs_metric, method=cfg.baseline_method, active_norms=active_norms,
            lo=cfg.min_lag_bin, hi=cfg.max_lag_bin, neurons=neurons, custom_time_hours=hours,
            baseline=self._extended_tail_baseline(key, data, seg, active_norms, cfg, neurons, hours),
            excitability=key.excitability)

    def extend_tail_fallbacks(self, name: str, segment: str) -> list:
        """``[(session, resolution, why)]`` where extend *name* leaves the tailed baseline native, wholly or for some pairs."""
        units = {(s, sg): (b, n) for nm, s, _w, b, n, sg in self.saved_extends() if nm == name}
        out = []
        for k in self.nd.session_keys:
            sess, unit = str(k.session), units.get((str(k.session), segment))
            n_all = self.nd.neurons_for(k).n_neurons ** 2
            for res in self.conf.resolutions:
                bin_ms = self.conf.at(res).bin_size * 1e3
                why = (f"no extend for segment '{segment}'" if unit is None
                       else f"extend bin {unit[0]:g} ms ≠ {bin_ms:g} ms" if not np.isclose(unit[0], bin_ms)
                       else f"{n_all - unit[1]} of {n_all} pairs not extended" if unit[1] < n_all else None)
                if why:
                    out.append((sess, res, why))
        return out

    def uses_extend_tail(self, baseline_method: str, tail_extend: str) -> bool:
        """Whether an extend can feed the baseline: only the tailed mean of the CCG's own bins reads tails."""
        return bool(tail_extend) and baseline_method == 'tailed' and self.conf.tail_source == 'bins'

    def _extended_tail_baseline(self, key, data, seg, active_norms, cfg, neurons, hours):
        """Tailed baseline grid with the extend's tail mean wherever it was computed; None leaves the native fit."""
        ext = (self.extend_tail(key, cfg.tail_extend, active_norms)
               if self.uses_extend_tail(cfg.baseline_method, cfg.tail_extend) else None)
        if ext is None:
            return None
        refs, tgts = data._ref_tgt_grid()
        ccg, null = CCGNorm.apply(data.ccg[seg], data.ccg_null[seg], refs, tgts, active_norms,
                                  neurons, custom_time_hours=hours)
        native = ConnectionStrength.baseline(ccg, null, data.conf, 'tailed')
        return np.where(np.isfinite(ext[0])[..., None], ext[0][..., None], native)

    def jitter_path(self) -> str:
        return os.path.join(self.save_path, 'jitter', 'jitter_results.hkl')

    def save_jitter(self) -> str:
        """Persist jitter percentile bands; the raw njitter draws are never stored."""
        path = self.jitter_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        bundle = hkl.load(path) if os.path.isfile(path) else {}
        for nd, pairs in self._jitter_results.items():
            bundle.setdefault(str(nd), {}).update({'_'.join(str(p) for p in ck): v for ck, v in pairs.items()})
        tmp = path + '.tmp'
        hkl.dump({nd: pairs for nd, pairs in bundle.items() if pairs}, tmp)
        os.replace(tmp, path)
        return path

    def pair_jitter_path(self) -> str:
        return os.path.join(self.save_path, 'jitter', 'pair_cache.npy')

    def save_pair_jitter(self, items: list) -> None:
        """Persist single-pair jitter runs, oldest first: [((nd_str, ref, tgt, res_key, seg), result)]."""
        path = self.pair_jitter_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, {'items': items}, allow_pickle=True)

    def load_pair_jitter(self) -> list:
        path = self.pair_jitter_path()
        return np.load(path, allow_pickle=True).item()['items'] if os.path.isfile(path) else []

    def load_jitter(self) -> int:
        """Read saved jitter back into ``_jitter_results``; returns how many pairs landed."""
        path = self.jitter_path()
        if not os.path.isfile(path):
            return 0
        n = 0
        for nd_str, pairs in hkl.load(path).items():
            out = self._jitter_results.setdefault(Key.from_str(nd_str), {})
            for ck_str, val in pairs.items():
                ref, tgt, res_key, seg = ck_str.split('_', 3)
                out[(int(ref), int(tgt), res_key,
                     None if seg == 'None' else int(seg))] = val   # seg is a dim0 index
                n += 1
        return n

    @property
    def rule_book(self) -> RuleBook:
        """The rule sets deciding on/off — sets shared across projects, gray-out and pair-on on conf; parsed again only when either changes."""
        c, path = self.conf, self.rule_sets_path
        mtime = os.path.getmtime(path) if os.path.exists(path) else None
        fields = (mtime, c.gray_out, c.pair_on)
        memo = self.__dict__.get('_rule_book_memo')
        if memo is None or memo[0][0] != mtime or any(a is not b for a, b in zip(memo[0][1:], fields[1:])):
            sets = []
            if mtime is not None:
                with open(path) as f:
                    sets = json.load(f)
            memo = self._rule_book_memo = (fields, RuleBook.from_conf(c, sets))
        return memo[1]

    @rule_book.setter
    def rule_book(self, book: RuleBook) -> None:
        atomic_write_json(self.rule_sets_path, [r.serialize() for r in book.sets])
        for k, v in book.conf_fields().items():
            setattr(self.conf, k, v)
        self.conf.save()

    @property
    def rule_sets_path(self) -> str:
        """Beside groups.json: rule sets name tests that mean the same thing in every project."""
        return os.path.join(self.data_root, 'rule_sets.json')

    def keys_in_scope(self, sessions: list = None, type_labels: list = None) -> list:
        """Pointer keys inside a scope; an empty or ``None`` list means no narrowing."""
        want_sess, want_type = set(sessions or []), set(type_labels or [])
        return [key for key in self.ptr
                if (not want_sess or str(key.session) in want_sess)
                and (not want_type or key.type_label() in want_type)]

    def rule_tests_for(self, key, tests: dict = None, pairs: tuple = None) -> dict:
        """``{label: (value, passed)}`` per pair of *key*'s segment, or of *pairs* (an index tuple); None runs every test."""
        specs = {n: {} for n in ConnectionStrength.RULE_TESTS} if tests is None else tests
        out = {}
        for label, kw in specs.items():
            kw = dict(kw)
            name = kw.pop('test', label)
            rkey = key.change(resolution=kw.pop('resolution', None) or key.resolution)
            data = self.ccg_for(rkey)
            seg = self.segment_index(rkey, key.segment)
            direction = kw.get('direction', ConnectionStrength.RULE_TESTS[name][4].get('direction'))
            src = (data.p_values(ConnectionStrength.P_DIRECTIONS[direction])[0][seg]
                   if name in ConnectionStrength.PVAL_TESTS else data.ccg[seg])
            out[label] = ConnectionStrength.rule_test(name, src if pairs is None else src[pairs], data.conf, **kw)
        return out

    def sweep_rule_sets(self, key, plan: list, overrides: dict = None) -> tuple:
        """``({label: (value, passed)}, on)``: each set judges every pair in its scope on its own, a rule only on pairs its set still passes; on = passing every covering set."""
        shape = self.ccg_for(key).ccg.shape[1:3]
        on, results = np.ones(shape, dtype=bool), {}
        for name, tests, mask in plan:
            kept = mask.copy()
            for label, kw in tests.items():
                idx = np.nonzero(kept)
                value, passed = np.full(shape, np.nan), np.ones(shape, dtype=bool)
                if len(idx[0]):
                    value[idx], passed[idx] = self.rule_tests_for(key, {label: kw}, idx)[label]
                results[f"{name}:{label}"] = (value, passed)
                kept &= passed
            results[name] = (np.where(mask, 1.0, np.nan), kept | ~mask)
            on &= kept | ~mask
        for (ref, tgt), state in (overrides or {}).items():
            if ref < on.shape[0] and tgt < on.shape[1]:
                on[ref, tgt] = state
        return results, on

    def _custom_keys(self):
        """Segment keys on disk, cached on the dir mtime: a rescan opens a json per unit dir."""
        stamp = os.path.getmtime(self.custom_dir) if os.path.isdir(self.custom_dir) else None
        if self._custom_keys_cache is None or self._custom_keys_cache[0] != stamp:
            keys = self._list_dir(self.custom_dir,
                                  lambda b: CCGSourceConfig.stem_to_key(split_unit_name(b)[0]))
            self._custom_keys_cache = (stamp, keys)
        return self._custom_keys_cache[1]

    def available_segments(self, key=None):
        """Computed segment labels on disk (ccgdata); ``key=None`` → project-wide, else that session."""
        keys = self._custom_keys()
        names = ['all']
        for sk in keys:
            nm = str(sk.segment)
            if (key is None or str(sk.session) == str(key.session)) and nm not in names:
                names.append(nm)
        return names

    def segment_names(self, key) -> list:
        """In-memory segment labels (dim0 stack order) for *key*'s session."""
        return self.ccg_for(key).segment_names

    def n_segments(self, key) -> int:
        return self.ccg_for(key).n_segment

    def segment_index(self, key, label) -> int:
        data = self.ccg_for(key)
        if label and label != 'all' and label not in data.segment_names \
                and label in self.available_segments(key):
            self._load_segment(key.change(segment=label))
        return data.segment_index(label)

    def segment_name(self, key, idx) -> str:
        return self.ccg_for(key).segment_name(idx)

    def source_config(self, key, label) -> 'CCGSourceConfig | None':
        return self.ccg_for(key).sources.get(label)

    def check_segment_integrity(self, key, label) -> dict:
        """TODO: per-resolution npy completeness for a segment."""
        raise NotImplementedError

    def ccg_config_relpath(self, key) -> str:
        """TODO: project-relative ``CCGConfig`` path for segment meta."""
        raise NotImplementedError

    def save_batch_request(self, request: 'CCGBatchRequest', kind: str = 'suggest') -> None:
        """TODO: persist batch request (`suggest` capped list or `history` log)."""
        raise NotImplementedError

    def list_batch_requests(self, kind: str = 'suggest') -> list:
        """TODO: load batch requests (newest first)."""
        raise NotImplementedError

    def delete_batch_request(self, request: 'CCGBatchRequest') -> None:
        """TODO: remove one saved batch request."""
        raise NotImplementedError

    def _request_sessions(self, spec: 'CCGBatchRequest') -> list:
        """Sessions targeted by ``spec``: the explicit picker list, else ``scope``."""
        # every session nd knows (not just those already on disk — missing ones lazy-compute)
        all_sess = sorted(str(k.session) for k in self.nd.session_keys)
        want = {str(s) for s in (spec.sessions or []) if str(s).lower() != 'all'}
        if want:
            return [s for s in all_sess if s in want]
        return all_sess if str(spec.scope).lower() == 'all' else [str(spec.scope)]

    def parse_ccg_batch_request(self, spec: 'CCGBatchRequest') -> tuple:
        """Expand batch request → ``(work, skipped)`` segment configs."""
        from neuropy.core.intervals import IntervalOp
        work, skipped = [], []
        for sess in self._request_sessions(spec):
            key = Key(session=str(sess))
            # resolve window against this session's bounds
            t0, t1 = self.nd.resolve_time(key, spec.t0), self.nd.resolve_time(key, spec.t1)
            t_start, t_end = self.nd.session_bounds(key)
            if not (t_start <= t0 < t1 <= t_end):
                skipped.append((sess, f"window {t0:.0f}–{t1:.0f}s outside session {t_end:.0f}s"))
                continue
            # per-session overlap ('%' needs window length)
            overlap = CCGBatchRequest.resolve_overlap_sec(t0, t1, spec.overlap_raw, spec.overlap_unit)
            before = len(work)
            name, fs = str(spec.name), list(spec.filter_state)
            active, _ = self.nd.resolve_intervals(key, t0, t1, fs) if fs else (None, None)
            if spec.split_mode == 'equal_effective':  # cut the active-time axis, not the real-time axis
                span = IntervalOp.duration(IntervalOp.merge(active)) if active else 0.0
                n = spec.splits_for(span)
                chunks = IntervalOp.partition_effective(active, n, name) if active else []
            else:
                n = spec.splits_for((active[-1][1] - active[0][0]) if active else t1 - t0)
                if active:   # raw_span with a filter: split the filtered span, not the full window
                    t0, t1 = active[0][0], active[-1][1]
                chunks = (IntervalOp.partition_fixed(t0, t1, spec.seg_len_sec, n, name) if spec.seg_len_sec > 0
                          else IntervalOp.partition(t0, t1, n, overlap, name))
            for c0, c1, cname in chunks:  # keep chunks that have real active intervals
                src = CCGSourceConfig(key=key.change(segment=cname), t0=c0, t1=c1,
                                      overlap_sec=overlap, filter_state=fs)
                intervals, active_dur = self.nd.resolve_intervals(src.key, src.t0, src.t1, src.filter_state)
                if intervals or active_dur:
                    src.active_duration = active_dur
                    work.append(src)
            if len(work) == before:
                names = '∩'.join(t['name'] for t in fs)
                skipped.append((sess, f"no '{names}' overlap"))
        return work, skipped

    def compute_segment(self, key, src: 'CCGSourceConfig', neurons_slice) -> 'CCGData':
        """Compute one segment from pre-sliced neurons (no ``cd`` mutation)."""
        src.firing_rates = neurons_slice.firing_rate
        return self._compute_ccg_data(key, neurons_slice, np.arange(neurons_slice.n_neurons),
                                      self.conf.at(key.resolution))

    def attach_segment(self, key, src: 'CCGSourceConfig', seg: 'CCGData'):
        """Append computed segment to session dim0 (main thread)."""
        data = self.ccg_for(key.cd())   # base array; key.segment is what we are attaching
        data.attach_segment(src, seg)

    def _drop_segment(self, key) -> None:
        data = self._ccg.get(key.cd())   # dropping from memory must never load it
        if data is not None:
            data.drop_segment(key.segment)

    def drop_segment(self, keys, resolutions=None) -> None:
        for key in keys:
            for res in resolutions or self.available_resolutions():
                self._drop_segment(key.change(resolution=res))

    def _load_segment(self, key) -> None:
        """Load ``key.segment`` at ``key.resolution``; compute it when that resolution has no data."""
        data = self.ccg_for(key.cd())   # cd() drops segment → no recursion into this method
        try:
            data.load_segment(key.segment)
        except FileNotFoundError:
            src = CCGSourceConfig(key=key)
            src._root = self.save_path
            src.load()
            neurons_slice, _ = self.nd.sliced_neurons_for(src)
            data.attach_segment(src, self.compute_segment(key, src, neurons_slice))

    def load_segment(self, keys, resolutions=None) -> None:
        for key in keys:
            for res in resolutions or self.available_resolutions():
                self._load_segment(key.change(resolution=res))

    def _delete_segment(self, key) -> None:
        data = self._ccg.get(key.cd())   # files, not arrays: never load a session to delete from it
        if data is not None:
            data.delete_segment(key.segment)
            return
        src = CCGSourceConfig(key=key)
        src._root = self.save_path
        src.erase()

    def delete_segment(self, keys, resolutions=None) -> None:
        """Remove segment on disk across resolutions (main thread)."""
        for key in keys:
            for res in resolutions or self.available_resolutions():
                self._delete_segment(key.change(resolution=res))

    def _try_load_cached(self, conv, key=None) -> bool:
        """Load cached CCG + pointers; True if complete."""
        if self.load(key) != 'loaded':
            return False
        if CCGPointer.load(self.ptr, self.conf, root=self.save_path) == 'loaded':
            for k in self._ccg:
                self.cache.touch(k)
            return True
        print("[CCGDataset] re-running significance detection.")
        for k, cd in self._ccg.items():
            self._rerun_significance(k, cd, conv)
        self._save_pointers()
        self.conf.save()
        for k in self._ccg:
            self.cache.touch(k)
        return True

    def _missing_keys(self, keys: list, resolution: str) -> list:
        """Try disk load per key; return keys still missing."""
        missing = []
        for k in keys:
            rk = k.change(resolution=resolution)
            if rk in self._ccg:
                self.cache.touch(rk)
            elif self.load(k.change(resolution=resolution)) == 'loaded':
                self.cache.touch(rk)
            else:
                missing.append(k)
        return missing

    def _compute_ccg_data(self, key, neurons, neuron_inds, conf,
                          start_end_times=None) -> 'CCGData':
        """Compute CCG + baseline; result not stored on ``cd``."""
        conf = conf.floored(neurons.sampling_rate)
        print(f"[CCGDataset] {key.session} {key.resolution} "
              f"bin={conf.bin_size*1e3:.2f}ms …", flush=True)
        ccg = correlations.spike_correlations(
            neurons=neurons, neuron_inds=neuron_inds,
            bin_size=conf.bin_size, window_size=conf.duration,
            use_acceleration=conf.use_acceleration, symmetrize=conf.symmetrize_ccg,
            start_end_times=start_end_times,
        )
        if ccg.ndim == 3:  # 'all' mode (no segments) → add n_seg axis; CCGData is 4D [seg,ref,tgt,bin]
            ccg = ccg[None]
        pvals, pred, qvals = EranConv._conv(
            ccg, W=conf.conv_window / conf.bin_size, wintype="gauss", hollow_frac=None)
        print(f"[CCGDataset]   → shape {ccg.shape}")
        return CCGData(key=key, conf=conf, ccg=ccg, ccg_null=pred,
                       pval=pvals, qval=qvals, root=self.save_path)

    def get_ccg(self, key=None):
        """Load or compute whole-session CCG (seg0 ``full``); auto-save."""
        resolution = key.resolution if key is not None else 'lowres'
        highres = resolution == 'highres'
        conf = self.conf.at(resolution)
        conv = EranConv(self.conf)
        et = None
        keys = [key] if key is not None else self.nd.session_keys

        if not highres and self._try_load_cached(conv, key=key):
            return
        missing = self._missing_keys(keys, resolution)
        if not missing:
            return

        computed = []
        for k in missing:
            if highres:
                nd = self.nd.neurons_for(k)
                hi_key = k.change(resolution='highres')
                _set = et[['start', 'stop']].values.T if et is not None else None
                self._ccg[hi_key] = self._compute_ccg_data(
                    hi_key, nd, np.arange(nd.n_neurons), conf, start_end_times=_set)
                self._rerun_significance(hi_key, self._ccg[hi_key], conv=None, skip_ptr=True)
                self.cache.touch(hi_key)
                computed.append(hi_key)
            else:
                self._compute_and_store(key=k, conv=conv, edge_times=et)
                computed.append(k)

        self.save(keys=computed)
        if not highres:
            for sess in {str(k.session) for k in missing}:
                self._save_pointers(session=sess)
            if key is None:   # every session built under this config
                atomic_write_json(self.last_run_path, self.run_snapshot())
        for k in self._ccg:
            self.cache.touch(k)

    def find(self, query: str, *, type_label: str = '', strict: bool = True):
        """First ``Key`` matching ``query`` session; ``type_label`` pins conn type; ``strict=False`` returns None instead of raising."""
        if query is None:                             # only saved-restore passes None
            return None
        live = {str(k.session) for k in self.nd.session_keys}   # nd owns session identity
        if not (matches := [                          # '' matches every session → first key
                k for k in self.ptr.keys()
                if k.session and str(k.session) in live
                and query.replace('_', '').replace(' ', '').lower()
                in k.session.replace('_', '').replace(' ', '').lower()]):
            if strict:
                raise KeyError(f"No CCG session matching {query!r}")
            return None
        if type_label:
            hit = next((k for k in matches if k.type_label() == type_label), None)
            if hit is not None:
                return hit
        for ei, ct in self.conf.conn_types:
            hit = next((k for k in matches if k.excitability == ei and tuple(k.conn_type or ()) == tuple(ct)), None)
            if hit is not None:
                return hit
        return matches[0]

    def _summary(self, key) -> str:
        """Log line: significant pair counts for a session."""
        neurons = self.nd.neurons_for(key)
        nd_attrs = {f: getattr(key, f) for f in key.__dataclass_fields__
                    if getattr(key, f) is not None}

        def belongs(k):
            return all(getattr(k, attr, None) == val for attr, val in nd_attrs.items())

        def n_pairs(ptr):
            return ptr.n_pairs if ptr is not None else 0

        s = f"======={key.session}=======\n"
        for ntype in getattr(getattr(self.nd, 'conf', None), 'neuron_types', []):
            s += f"{ntype}={neurons.get_neuron_type(ntype).n_neurons} "
        s += "\n"

        N_E = sum(n_pairs(ptr) for k, ptr in self.ptr.items()
                  if belongs(k) and k.excitability == 'E')
        N_I = sum(n_pairs(ptr) for k, ptr in self.ptr.items()
                  if belongs(k) and k.excitability == 'I')
        printstr = f"{'session':10}: E/I {N_E:03d}/{N_I:03d} | "
        for EI, (ref, tgt) in self.conf.conn_types_labeled:
            N = next((n_pairs(ptr) for k, ptr in self.ptr.items()
                      if belongs(k) and k.excitability == EI
                      and tuple(getattr(k, 'conn_type', ()) or ()) == (ref, tgt)), 0)
            printstr += f"{ref}-{tgt}/{EI} {N:02d} | "
        printstr += '\n'
        return s + printstr

    def _rerun_significance(self, nd_key, ccg_data, conv, skip_ptr=False):
        """Re-run EranConv on loaded data; ``skip_ptr`` for highres."""
        conf = ccg_data.conf
        ccg = ccg_data.ccg
        n_bins = ccg.shape[-1]
        bin_size_eff = conf.duration / (n_bins - 1) if n_bins > 1 else conf.bin_size
        W = max(1, int(round(conf.conv_window / bin_size_eff)))

        if skip_ptr:
            pvals, pred, qvals = EranConv._conv(ccg, W=W)
            sig, _ = _multiple_correction(pvals, alpha=conf.alpha,
                                                   method=conf.multiple_correction)
            ccg_data.ccg_null = pred
            ccg_data.pval = pvals
            ccg_data.qval = qvals
            ccg_data.set_arrays()
            n_sig = int(sig.any(axis=-1).sum()) if sig is not None else 0
            print(f"[EranConv] {nd_key} shape={ccg.shape} W={W} → {n_sig} sig pair-segs")
            return

        ccg_data.pval, ccg_data.ccg_null, ccg_data.qval = conv.eranconv(ccg, self.conf)
        ccg_data.set_arrays()
        self._attr_append(nd_key, self._build_ptrs(nd_key), 'ptr')
        print(self._summary(nd_key))

    def _build_ptrs(self, key) -> dict:
        """One ``CCGPointer`` per conn type from the initial screen, keeping each one's hand-picked pairs."""
        ptrs = {}
        for EI, conn_type in self.conf.conn_types:
            ccg_key = key.add(conn_type=conn_type, excitability=EI)
            ptr = CCGPointer(key=ccg_key, conf=self.conf, inds=self.screen_inds(ccg_key), root=self.save_path)
            if ccg_key.ptr() in self.ptr:
                ptr.picked = self.ptr[ccg_key.ptr()].picked
            ptrs[ccg_key.ptr()] = ptr
        return ptrs

    def screen_inds(self, key) -> np.ndarray:
        """``[seg, ref, tgt]`` rows of *key*'s conn type passing every initial set covering it on 'all'; uncovered pairs all pass."""
        on = self.type_mask(key)
        plan = [(r.name, {label: {**kw, 'resolution': key.resolution} for label, kw in r.tests.specs().items()}, on)
                for r in self.rule_book.initial_sets() if r.covers(key)]
        if plan:
            on = on & self.sweep_rule_sets(key.change(segment='all'), plan)[1]
        idx = np.argwhere(on)
        return np.column_stack([np.zeros(len(idx), dtype=int), idx])

    def _compute_and_store(self, key, conv, edge_times):
        """Compute CCG, significance, and store in ``self._ccg`` / ``self.ptr``."""
        print("EranConv significant pairs")

        neurons = self.nd.neurons_for(key)
        conf = self.conf.at(key.resolution)

        ccg = correlations.spike_correlations(
            neurons=neurons,
            neuron_inds=np.arange(neurons.n_neurons),  # all
            bin_size=conf.bin_size,
            window_size=conf.duration,
            use_acceleration=conf.use_acceleration,
            symmetrize=conf.symmetrize_ccg,
            start_end_times=edge_times,
        )
        if ccg.ndim == 3:  # 'all' mode (no segments) → add n_seg axis; CCGData is 4D [seg,ref,tgt,bin]
            ccg = ccg[None]

        pvals, pred, qvals = conv.eranconv(ccg, conf)

        ccg_data = CCGData(
            key=key, conf=conf,
            ccg=ccg, ccg_null=pred,
            pval=pvals, qval=qvals,
            root=self.save_path,
        )

        self._ccg[key] = ccg_data
        self._attr_append(key, self._build_ptrs(key), 'ptr')

        print(self._summary(key))

    def save_path(self, suffix='') -> str:
        """Project data root for save/load paths."""
        return self.conf.save_path(suffix=suffix)

    def type_mask(self, key) -> np.ndarray:
        """``[ref, tgt]``: position pairs whose neuron types match *key*'s conn type, autocorrelations off."""
        nt = np.asarray(self.nd.neurons_for(key.nd()).neuron_type)
        mask = (nt == key.conn_type[0])[:, None] & (nt == key.conn_type[1])[None, :]
        np.fill_diagonal(mask, False)
        return mask

    def type_pairs(self, key) -> set:
        """Every ``(ref, tgt)`` position pair whose neuron types match *key*'s conn type."""
        return {(int(r), int(t)) for r, t in np.argwhere(self.type_mask(key))}

    def pick_pairs(self, key, pairs) -> None:
        """Record *pairs* on *key*'s pointer as hand-picked and save that session's pointers."""
        self.ptr[key.ptr()].pick(pairs)
        self._save_pointers(key.session)

    def _save_pointers(self, session=None) -> None:
        if not self.ptr:
            print("[CCGDataset] no pointers to save.")
            return
        by_sess: dict = defaultdict(dict)
        for p in self.ptr.values():
            if session is None or str(p.key.session) == str(session):
                by_sess[p.key.session][str(p.key)] = p
        n = 0
        for sess, bundle in by_sess.items():
            path = next(iter(bundle.values())).save_path() + '.hkl'
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            hkl.dump(bundle, path)
            n += len(bundle)
        print(f"[CCGDataset] saved {n} pointers in {len(by_sess)} session file(s)")

    _CCG_FIELDS = ('resolutions', 'bin_size', 'duration', 'conv_window', 'symmetrize_ccg')   # what a stored CCG and its null depend on

    @property
    def last_run_path(self) -> str:
        """Hidden file beside the config: what the stored CCGs and pointers were built from."""
        head, tail = os.path.split(self.conf.save_path(suffix=''))
        return os.path.join(head, f".{tail}_last_run.json")

    def run_snapshot(self) -> dict:
        """The config as the stored data sees it: CCG compute fields, then the initial screen (sets and the defaults they follow)."""
        c = self.conf.serialize()
        return json.loads(json.dumps({
            'ccg': {k: c[k] for k in self._CCG_FIELDS},
            'screen': {'conn_types': c['conn_types'], 'defaults': c['significance_defaults'],
                       'initial_sets': [r.serialize() for r in self.rule_book.initial_sets()]}}))

    def sync_pointers(self, keep: dict) -> None:
        """Rebuild the pointers from the stored lowres CCGs when the initial screen changed since the last run; CCGs are never recomputed here, and *keep* (ptr key -> pairs) stays as picked."""
        now = self.run_snapshot()
        if not os.path.exists(self.last_run_path):
            atomic_write_json(self.last_run_path, now)
            return
        with open(self.last_run_path) as f:
            last = json.load(f)
        last['screen']['initial_sets'] = json.loads(json.dumps(   # re-read: a newer rule format alone is no change
            [RuleSet.from_dict(r).serialize() for r in last['screen']['initial_sets']]))
        if last['ccg'] != now['ccg']:
            print("[CCGDataset] CCG compute settings changed since the stored CCGs were built; they are kept as they are.")
        if last['screen'] == now['screen']:
            return
        print("[CCGDataset] initial screen changed: rebuilding pointers from the stored CCGs.")
        keys = [k for k in self.nd.session_keys]
        for k in keys:
            self.ccg_for(k)
        for k in keys:
            self._attr_append(k, self._build_ptrs(k), 'ptr')
        for pk, pairs in keep.items():
            if pk in self.ptr:
                self.ptr[pk].pick(pairs)
        self._save_pointers()
        atomic_write_json(self.last_run_path, {'ccg': last['ccg'], 'screen': now['screen']})

    def save(self, keys=None) -> None:
        """Save in-memory ``CCGData`` (all or ``keys``)."""
        for k in (list(self._ccg) if keys is None else list(keys)):
            self._ccg[k].save()
        self.conf.save()

    def load(self, key: Key = None) -> str:
        """Load from disk; returns ``loaded`` | ``missing`` | ``stale``."""
        resolution = key.resolution if key is not None else 'lowres'
        keys = [key] if key is not None else self.nd.session_keys
        if not keys:
            return 'missing'
        loaded = 0
        for sk in keys:
            load_key = sk.change(resolution=resolution)
            cd = CCGData(key=load_key, conf=self.conf.at(resolution).floored(self.session_rate(sk)),
                         ccg=None, ccg_null=None, pval=None, qval=None,
                         root=self.save_path)
            if not is_complete(cd.save_path()):       # a torn unit recomputes, never loads
                continue
            try:
                cd.load()
                self._ccg[load_key] = cd
                self.cache.touch(load_key)
                loaded += 1
            except Exception as exc:
                print(f"[CCGDataset] load failed {sk}: {exc}")
        if loaded:
            print(f"[CCGDataset] {resolution} loaded ({loaded}/{len(keys)} session(s))")
        return 'loaded' if loaded == len(keys) else ('stale' if loaded else 'missing')


_multiple_correction = multiple_correction   # lives in ccg_transforms with the CCG maths


class EranConv:
    """Convolution baseline (Stark & Abeles 2009): the null and both tails' p per bin."""

    def __init__(self, conf):
        self.conf = conf

    @staticmethod
    def _conv(ccg, W=5, wintype="gauss", hollow_frac=None):
        """Hollow convolution baseline; returns ``pvals``, ``pred``, ``qvals``."""
        return hollow_conv(ccg, W=W, wintype=wintype, hollow_frac=hollow_frac)

    def eranconv(self, ccg, conf: CCGConfig) -> tuple:
        """``(pvals, pred, qvals)``: upper-tail p, the null, lower-tail p."""
        return EranConv._conv(ccg, W=conf.conv_window / conf.bin_size, wintype="gauss", hollow_frac=None)

