"""Stats-test compute layer: metrics, configs and StatsTestBackend.

Takes data, never widgets; the frontend calls in and reads results back.
"""
from __future__ import annotations

import ast
import collections
import datetime
import json
import pathlib
import re
from dataclasses import dataclass, field
from itertools import product
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats as _sp
import pingouin as pg
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import statsmodels.formula.api as smf

from neuropy.ui.app_state import _ALL_SEGS, ALL_PAIRS, FAMILY_PREFIX, DisplayConfig
from neuropy.ui.pair_selection_panel import SelectionData
from neuropy.analyses.neurons_dataset import Key
from neuropy.analyses.ccg_transforms import CCGNorm, ConnStrengthConfig, NormalizeBy
from neuropy.analyses.peak_cs import pair_peak_cs
from neuropy.analyses.utils import _compact_json_str, JsonSavable, is_derived_group
from neuropy.analyses.pair_selection_data import DerivedRule
from neuropy.plugins import stored_baselines
from neuropy.utils.data_storage_util import atomic_write_json

_BAR_COLORS = ['#8FB3FF', '#FFB3B3', '#B3FFB3', '#FFD9B3', '#E0B3FF',
               '#B3F0FF', '#FFB3E6']


# ─────────────────────────── data classes ───────────────────────────
# picker key -> (RowConfig field, button label, plural noun, backend options method).
# The only list of pickers: widgets, binding and follow resolution all read it.
PICKERS = {
    'sess': ('sessions',   "Session",    "sessions",    'available_sessions'),
    'ct':   ('conn_types', "ConnType",   "types",       'available_conn_types'),
    'seg':  ('segments',   "Segment",    "segments",    'available_segment_items'),
    'res':  ('resolution', "Resolution", "resolutions", 'available_resolutions'),
    'grp':  ('rules',      "Group",      "rules",       'available_groups'),
    'data': ('data_type',  "Data",       "metrics",     'available_data_types'),
}
PICKER_FIELD = {k: v[0] for k, v in PICKERS.items()}
SINGLE_PICKERS = {'data'}   # one metric per row: the value is a str, not a list


@dataclass
class RowConfig(JsonSavable):
    """Input/data config for one group row: which pairs to pull and as what metric."""
    id: int = 0
    name: str = ''
    color: str = ''
    sessions: list = field(default_factory=list)
    conn_types: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    resolution: list = field(default_factory=list)
    rules: list = field(default_factory=list)   # DerivedRules a pair meets all of; none = all pairs
    data_type: str = ''
    follow: int | None = None                      # row id this one mirrors
    follow_pickers: list = field(default_factory=list)   # which pickers follow; empty = all
    follow_exclude: bool = False                   # invert: these are the ones that do NOT follow

    def __setstate__(self, state: dict) -> None:
        JsonSavable.__setstate__(self, state)
        self.rules = [DerivedRule(**r) for r in state.get('rules', [])]


# post-hoc correction -> statsmodels multipletests method; Tukey's HSD corrects its own comparisons
P_ADJUST = {'Bonferroni': 'bonferroni', 'Holm': 'holm', 'Benjamini-Hochberg (FDR)': 'fdr_bh', 'uncorrected': None}


def adjust_pvals(p_raw: list, label: str) -> list:
    method = P_ADJUST[label]
    return [float(p) for p in multipletests(p_raw, method=method)[1]] if method and p_raw else list(p_raw)


TEST_TYPES = ("Independent t-test", "Pairwise t-test",
              "One-way ANOVA + Tukey", "Welch's ANOVA + Games-Howell", "Repeated-measures ANOVA", "Logistic regression (CS > 0)")
# test -> how many groups it accepts; None = any number above the minimum
TEST_N_GROUPS = {"Independent t-test": (2, 2), "Pairwise t-test": (2, 2),
                 "One-way ANOVA + Tukey": (3, None), "Welch's ANOVA + Games-Howell": (3, None),
                 "Repeated-measures ANOVA": (3, None), "Logistic regression (CS > 0)": (2, None)}


@dataclass
class StatsTestConfig(JsonSavable):
    """Stats-test config: how to test (independent of which data). None test_type = infer."""
    test_type: str | None = 'Pairwise t-test'
    sides: str = 'Two-sided'
    direction: str = 'A > B'
    nonparametric: bool = False
    log_transform: bool = False
    zscore: bool = False   # plot only: each pair from its first-row value, in its own SDs
    remove_outliers: bool = False   # drop >3 SD pairs before testing
    post_hoc: bool = True
    p_adjust: str = 'Bonferroni'   # see P_ADJUST
    greenhouse_geisser: bool = False   # repeated-measures ANOVA: sphericity-corrected omnibus p and df
    thin: int = 0   # test this many randomly sampled pairs; 0 = all
    thin_seed: int = 0   # drawn per run, saved so a result reproduces its sample
    exclude_zero: bool = False
    unit: str = 'pairs'   # what a value belongs to: 'pairs', or the 'ref', 'tgt' or 'both' neurons of a row's pairs
    in_rows_min: int = 0   # keep pairs on in at least this many rows; 0 = no bound
    in_rows_max: int = 0

    @property
    def alternative(self) -> str:
        if self.sides == 'Two-sided':
            return 'two-sided'
        return 'greater' if self.direction.strip() == 'A > B' else 'less'


@dataclass
class _ViewConfig(JsonSavable):
    """Pure display toggles for the plot widget (not part of the test)."""
    violin: bool = False
    outliers: bool = True
    sig_brackets: bool = False
    sig_inside: bool = False   # brackets inside the axes, above the data
    trend: bool = False   # 0.05 ≤ p < 0.10 marked ~
    show_n: bool = True
    wh_ratio: str = '3:1'


def _restore_key(p):
    if isinstance(p, dict) and '__keystr__' in p:
        k = Key(); k.__setstate__(p); return k
    if isinstance(p, str):   # legacy flat form
        return Key.from_str(p)
    return p


def _restore_group_pairs(groups):
    """Rebuild list[Key] in each group dict's 'pairs' after a JSON load."""
    for g in groups or []:
        if 'pairs' in g:
            g['pairs'] = [_restore_key(p) for p in g['pairs']]
        g['seg_configs'] = [_seg_config(c) for c in (g.get('seg_configs') or [])]


_SEG_CONFIG_RE = re.compile(
    r"^(?P<session>\S+) (?P<segment>.+?): "
    r"(?:t0=(?P<t0>\S+) t1=(?P<t1>\S+) dur=(?P<dur>\S+) filter=(?P<filter>.*?)"
    r"|whole session) \((?P<n_pairs>\d+) pairs\)$")


def _seg_config(c):
    """Seg configs were once saved preformatted; parse those back to the dict form."""
    if isinstance(c, dict):
        return c
    m = _SEG_CONFIG_RE.match(c)
    out = dict(session=m['session'], segment=m['segment'], n_pairs=int(m['n_pairs']))
    if m['t0'] is not None:
        out.update(t0=float(m['t0']), t1=float(m['t1']), dur=float(m['dur']),
                   filter=ast.literal_eval(m['filter']))
    return out


@dataclass
class StatsResult(JsonSavable):
    resolution: str = 'lowres'
    groups: list = field(default_factory=list)
    res: dict = field(default_factory=dict)
    plot_groups: list | None = None
    is_paired: bool = False
    is_one_sample: bool = False
    outliers: dict = field(default_factory=dict)      # group index → outlier value indices
    orig_groups: list | None = None                   # pre-removal groups the indices refer to
    display: DisplayConfig | None = None              # settings this result was computed under
    zscored: bool = False
    log_shift: float | None = None                    # values are log(v + shift); None = untransformed

    @property
    def flagged_groups(self) -> list:
        """Groups the outlier indices index into (untrimmed when removal is on)."""
        return self.orig_groups if self.orig_groups is not None else self.groups

    def __setstate__(self, state: dict) -> None:
        JsonSavable.__setstate__(self, state)
        _restore_group_pairs(self.groups)
        _restore_group_pairs(self.plot_groups)
        _restore_group_pairs(self.orig_groups)
        if 'common_pairs' in self.res:
            self.res['common_pairs'] = [_restore_key(p) for p in self.res['common_pairs']]
        # int keys survive as pair lists; an empty dict stays a dict
        self.outliers = {int(k): v for k, v in (self.outliers.items()
                         if isinstance(self.outliers, dict) else self.outliers)}
        self.display = DisplayConfig()
        self.display.__setstate__(state['display'])


# ─────────────────────────── metrics ───────────────────────────

NormMode = Literal["pct", "geom"]
Source = Literal[
    "conn_strength",
    "ref_firing_rate",
    "tgt_firing_rate",
    "baseline",
]

@dataclass(frozen=True, slots=True)
class Metric:
    source: Source
    enabled: bool = True
    highres: bool = False
    norm: NormMode | None = None
    off_mode: str = 'flag'   # 'binarize' reports the on/off label rather than the CS value
    changes: bool = False    # count pairs rising / falling between consecutive rows instead of testing
    log_shift: float | None = None   # a fixed log-transform offset; None = fitted to the values


METRICS: dict[str, Metric] = {
    "Conn Strength":          Metric("conn_strength", highres=True),
    "CS binarized (on/off)":  Metric("conn_strength", highres=True, off_mode='binarize'),
    "CS increase/decrease":   Metric("conn_strength", highres=True, changes=True),
    "CS norm (% change)":     Metric("conn_strength", highres=True, norm="pct"),
    "CS norm (geometric)":    Metric("conn_strength", highres=True, norm="geom"),
    "Ref Firing Rate":        Metric("ref_firing_rate"),
    "Tgt Firing Rate":        Metric("tgt_firing_rate", log_shift=1.0),
    "Baseline":               Metric("baseline"),
    "Peak Width":             Metric("conn_strength", enabled=False),
    "Peak Center":            Metric("conn_strength", enabled=False),
}
DISABLED_METRICS = tuple(n for n, m in METRICS.items() if not m.enabled)


def cs_norm(a, b, mode: NormMode) -> np.ndarray:
    """Per-pair normalized change; ``a`` = group A, ``b`` = group B (same ref/tgt)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == "pct":
            x = np.where(a != 0, (b - a) / np.abs(a), np.nan)
        else:
            d = np.sqrt(np.abs(a) * np.abs(b))
            x = np.where(d > 0, (b - a) / d, np.nan)
    return x


# ─────────────────────────── backend ───────────────────────────

class StatsTestBackend:
    """One stats test: owns its rows, configs and results. Takes data, never widgets."""

    def __init__(self, cd, sd, *, display: 'DisplayConfig' = None):
        self.cd = cd
        self.sd = sd
        self.display = display if display is not None else DisplayConfig()
        self.rows: list[RowConfig] = []
        self.universal_rules: list[DerivedRule] = []   # every row's pairs meet these too
        self._next_id = 1
        self.test_config = StatsTestConfig()
        self.view_config = _ViewConfig()
        self.results: list[StatsResult] = []
        self.text: str = ''
        self.missing_segments: dict[str, set] = {}   # segment → sessions it was never computed for
        self.tail_sources: dict[tuple, tuple] = {}   # (session, segment, resolution) → (n extended, n native, extend range)
        self.peak_fallbacks: dict[tuple, tuple] = {}   # (session, segment, resolution) → (n fell back to the test window, n)
        self.unfitted: dict[tuple, tuple] = {}   # (session, segment, resolution) → (n pairs with no stored fit, n, the method's label)

    @property
    def norms(self) -> set:
        """The NormalizeBy set the display config names."""
        return {NormalizeBy[n.rsplit('.', 1)[-1]] for n in self.display.norms}

    # -- options (what a picker may offer) -----------------------------------
    def available_sessions(self) -> list[str]:
        seen, out = set(), []
        for k in self.cd.nd.session_keys:
            s = str(k.session)
            if s not in seen:
                seen.add(s); out.append(s)
        return out

    def available_resolutions(self) -> list[str]:
        return self.cd.available_resolutions()

    def available_conn_types(self) -> list[str]:
        return self.cd.conf.conn_type_labels

    def available_groups(self) -> list[str]:
        return self.sd.groups.groups + self.sd.groups.special_groups()

    def available_segments(self) -> list[str]:
        return sorted(self.cd.available_segments())

    def segment_families(self) -> dict:
        """``{family: [segments in order]}``: picking one spreads its members over consecutive rows."""
        return self.cd.custom_families(self.available_segments())

    def available_segment_items(self) -> list[str]:
        return [FAMILY_PREFIX + f for f in sorted(self.segment_families())] + self.available_segments()

    @staticmethod
    def available_data_types() -> list[str]:
        return list(METRICS)

    def pairs_for_rules(self, rules: list, ptr_key) -> set:
        """Valid (significant) pairs meeting every rule for a ptr key; no rules = every valid pair."""
        valid = self.cd.ptr[ptr_key].pair_set
        if not rules:
            return valid
        return self.sd.groups.derived.rule_based_filter(rules, str(ptr_key.session)) & valid

    def legacy_rules(self, names: list) -> list:
        """Rules for a row saved as group names: a derived group stands for its rules, the rest OR into one."""
        groups = self.sd.groups
        tags = [g for g in names if g != ALL_PAIRS and not is_derived_group(g)]
        return ([r for g in names if is_derived_group(g) for r in groups.get_group_metadata(g).rules]
                + ([DerivedRule(values=tags)] if tags else []))

    # -- rows ----------------------------------------------------------------
    def add_row(self, name: str = '', *, color: str = '', sessions=(), conn_types=(),
                segments=(), resolution=(), rules=(), data_type: str = '',
                follow: int | None = None, pickers=(), exclude: bool = False) -> int:
        """Append a row; returns its id. *pickers* lists what `follow` applies to
        (or, with *exclude*, what it does not). *rules* pick the pairs it draws from."""
        cfg = RowConfig(id=self._next_id, name=name, color=color,
                        sessions=list(sessions), conn_types=list(conn_types),
                        segments=list(segments), resolution=list(resolution),
                        rules=list(rules), data_type=data_type,
                        follow=follow, follow_pickers=list(pickers), follow_exclude=exclude)
        self._next_id += 1
        self.rows.append(cfg)
        return cfg.id

    def remove_row(self, row_id: int) -> None:
        self.rows = [r for r in self.rows if r.id != row_id]
        for r in self.rows:      # a row following the removed one becomes independent
            if r.follow == row_id:
                r.follow = None

    def update_row(self, row_id: int, **kw) -> None:
        row = self.row(row_id)
        for k, v in kw.items():
            setattr(row, k, v)

    def row(self, row_id: int) -> RowConfig:
        return next(r for r in self.rows if r.id == row_id)

    def followed_pickers(self, row: RowConfig) -> list[str]:
        """Picker keys this row mirrors from its leader."""
        if row.follow is None:
            return []
        keys = list(PICKER_FIELD)
        chosen = set(row.follow_pickers) if row.follow_pickers else set(keys)
        return [k for k in keys if (k in chosen) != row.follow_exclude]

    def resolve_follows(self) -> None:
        """Copy mirrored picker values from each leader; a no-op for live Qt pickers."""
        by_id = {r.id: r for r in self.rows}
        for row in self.rows:
            leader = by_id.get(row.follow)
            if leader is None or leader is row:
                continue
            for key in self.followed_pickers(row):
                setattr(row, PICKER_FIELD[key], list(getattr(leader, PICKER_FIELD[key])))

    @staticmethod
    def log_shift(rows: list) -> float:
        """Offset making every pooled value positive: 0, 1 when the minimum is 0, else minus the minimum plus half the smallest positive gap."""
        pooled = np.concatenate([np.asarray(g.get('vals', []), dtype=float) for g in rows])
        lo = np.nanmin(pooled)
        if lo >= 0:
            return 0.0 if lo > 0 else 1.0
        return float(0.5 * np.nanmin((pooled - lo)[pooled > lo]) - lo)

    @staticmethod
    def log_rows(rows: list, shift: float | None) -> list:
        """Every row's values as log(v + shift); None leaves them raw."""
        if shift is None:
            return rows
        return [dict(g, vals=list(np.log(np.asarray(g.get('vals', []), dtype=float) + shift))) for g in rows]

    @staticmethod
    def zscore_rows(rows: list) -> list:
        """Each pair as (v − its first-row value) / its SD across rows; pairs missing from the first row or constant drop out."""
        maps = [SelectionData.pairs_vals_map(g.get('pairs'), g.get('vals')) for g in rows]
        sd = {k: np.std([m[k] for m in maps if k in m]) for k in maps[0]}
        out = []
        for g in rows:
            keys = [SelectionData.as_pair_key(p) for p in g.get('pairs', [])]
            g = StatsTestBackend.drop_indices(g, [j for j, k in enumerate(keys) if not sd.get(k)])
            keys = [SelectionData.as_pair_key(p) for p in g['pairs']]
            out.append(dict(g, vals=[(v - maps[0][k]) / sd[k] for v, k in zip(g['vals'], keys)]))
        return out

    @staticmethod
    def outlier_indices(row: dict) -> list[int]:
        """Indices of pairs >3 SD from the row mean, on the scale *row* is given in."""
        vals = np.asarray(row.get('vals', []), dtype=float)
        if vals.size < 4:
            return []
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1))
        if s == 0:
            return []
        return [j for j in range(vals.size) if abs(vals[j] - m) > 3 * s]

    @staticmethod
    def infer_test_type(n_groups: int, dtype: str) -> str:
        """The test the data implies, for a None test_type: 2 groups compare, 3+ go to ANOVA."""
        if METRICS[dtype].norm:
            return "Pairwise t-test"        # a norm metric is per-pair by construction
        return "One-way ANOVA + Tukey" if n_groups > 2 else "Pairwise t-test"

    @staticmethod
    def check_test_type(test_type: str, n_groups: int) -> str | None:
        """Why *test_type* cannot run on this many groups, or None."""
        if test_type not in TEST_N_GROUPS:
            return (f"Unknown test type {test_type!r}; expected one of "
                    + ", ".join(TEST_TYPES) + ".")
        lo, hi = TEST_N_GROUPS[test_type]
        if n_groups < lo or (hi is not None and n_groups > hi):
            want = f"exactly {lo}" if lo == hi else f"at least {lo}"
            return f"'{test_type}' needs {want} groups; {n_groups} selected."
        return None

    @staticmethod
    def is_matched(test_type: str, dtype: str) -> bool:
        """True when the test compares the same pair across groups (paired/RM/CS-norm)."""
        return (test_type in ("Pairwise t-test", "Repeated-measures ANOVA", "Logistic regression (CS > 0)")
                or bool(METRICS[dtype].norm))

    @staticmethod
    def to_neurons(rows: list, unit: str) -> list:
        """Each row's pairs folded onto their *unit* neurons, one value each: the mean of its pairs' (a rate is the neuron's own)."""
        out = []
        for g in rows:
            at = collections.defaultdict(list)
            for j, p in enumerate(g.get('pairs', [])):
                k = SelectionData.as_pair_key(p)
                for n in {'ref': (k.ref,), 'tgt': (k.tgt,)}.get(unit, (k.ref, k.tgt)):
                    at[Key.pair(k.session, n, n)].append(j)   # a neuron is its self-pair, so rows match it as they match a pair
            keys = sorted(at, key=lambda k: k.pair_sort_key())
            mean = lambda f: [float(np.mean([g[f][j] for j in at[k]])) for k in keys]
            out.append(dict(g, pairs=keys, vals=mean('vals'), **({'raw': mean('raw')} if 'raw' in g else {}),
                            **({'on': [int(any(g['on'][j] for j in at[k])) for k in keys]} if 'on' in g else {})))
        return out

    @staticmethod
    def keep_present(rows: list, exclude_zero: bool, lo: int, hi: int, by_ref_tgt: bool = False) -> list:
        """Zeros dropped when asked, then only pairs on in *lo*..*hi* rows (0 = unbounded); a row without verdicts counts a value as on."""
        _id = lambda p: (lambda k: (k.ref, k.tgt) if by_ref_tgt else k)(SelectionData.as_pair_key(p))
        if exclude_zero:
            rows = [StatsTestBackend.drop_indices(g, [j for j, v in enumerate(g.get('vals', [])) if v == 0]) for g in rows]
        if not (lo or hi):
            return rows
        count = collections.Counter(i for g in rows for i in {_id(p) for p, on in zip(g.get('pairs', []), g.get('on') or [1] * len(g.get('pairs', []))) if on})
        ok = lambda p: count[_id(p)] >= lo and (not hi or count[_id(p)] <= hi)
        return [StatsTestBackend.drop_indices(g, [j for j, p in enumerate(g.get('pairs', [])) if not ok(p)]) for g in rows]

    @staticmethod
    def thin_rows(rows: list, n: int, matched: bool, by_ref_tgt: bool = False, seed: int = 0) -> list:
        """Each row cut to *n* random pairs, the same pairs in every row when the test matches them; a fixed seed repeats the sample."""
        rng = np.random.default_rng(seed)
        def _id(p):
            k = SelectionData.as_pair_key(p)
            return (k.ref, k.tgt) if by_ref_tgt else k
        if matched:
            common = sorted(set.intersection(*({_id(p) for p in g.get('pairs', [])} for g in rows)), key=str)
            if len(common) <= n:
                return rows
            keep = {common[i] for i in rng.choice(len(common), n, replace=False)}
            return [StatsTestBackend.drop_indices(g, [j for j, p in enumerate(g.get('pairs', [])) if _id(p) not in keep])
                    for g in rows]
        out = []
        for g in rows:
            m = len(g.get('vals', []))
            keep = set(rng.choice(m, n, replace=False).tolist()) if m > n else set(range(m))
            out.append(StatsTestBackend.drop_indices(g, [j for j in range(m) if j not in keep]))
        return out

    @staticmethod
    def union_outlier_indices(rows: list, outliers: dict, by_ref_tgt: bool = False) -> dict:
        """Re-map per-row outliers so any pair flagged in one row is dropped from all.

        ``by_ref_tgt`` matches on (ref, tgt) alone — the identity CS-norm uses, where
        rows intentionally come from different sessions."""
        def _id(p):
            k = SelectionData.as_pair_key(p)
            return (k.ref, k.tgt) if by_ref_tgt else k
        bad = {_id(g.get('pairs', [])[j]) for i, g in enumerate(rows)
               for j in outliers.get(i, []) if j < len(g.get('pairs', []))}
        return {i: [j for j, p in enumerate(g.get('pairs', [])) if _id(p) in bad]
                for i, g in enumerate(rows)}

    @staticmethod
    def drop_indices(row: dict, idx: list[int]) -> dict:
        """Row with the given value indices removed (every per-pair list stays aligned)."""
        if not idx:
            return row
        drop = set(idx)
        keep = [j for j in range(len(row.get('vals', []))) if j not in drop]
        pairs = row.get('pairs') or []
        return dict(row, vals=[row['vals'][j] for j in keep],
                    pairs=[pairs[j] for j in keep if j < len(pairs)],
                    **{f: [row[f][j] for j in keep] for f in ('on', 'raw') if f in row})


    # -- top-level -----------------------------------------------------------
    def sessions_for(self) -> list[str]:
        """Deduped session-id list participating across all rows (row sessions ∪ all-concrete)."""
        return list(dict.fromkeys(
            s for r in self.rows
            for s in (r.sessions or self.available_sessions())))

    def ensure_loaded(self) -> None:
        """Force every participating session to hold CCGs at every resolution the run needs."""
        sessions = self.sessions_for()
        nd_keys = [k for k in self.cd.nd.session_keys if str(k.session) in sessions]
        pending = [(k, res) for res in self.available_resolutions() for k in nd_keys
                   if self.cd._ccg.get(k.change(resolution=res).cd()) is None]
        if pending:
            print(f"[stats] {len(pending)} session/resolution pair(s) missing — "
                  f"generating CCGs first, this will take longer.", flush=True)
        for k, res in pending:
            self.cd.get_ccg(k.change(resolution=res))

    def run(self) -> list[StatsResult]:
        rows = self.rows
        self.resolve_follows()
        dtype = rows[0].data_type
        self.missing_segments = {}
        self.tail_sources = {}
        self.peak_fallbacks = {}
        self.unfitted = {}
        all_sessions = self.sessions_for()
        self.sd.ensure_groups_loaded_for(all_sessions)
        self.ensure_loaded()

        resolutions = list(dict.fromkeys(
            res for r in rows for res in (r.resolution or self.available_resolutions())))
        results = []
        for resolution in resolutions:
            rows_at_res = [r for r in rows
                           if resolution in (r.resolution or self.available_resolutions())]
            collected = [self.collect_row(r, resolution) for r in rows_at_res]
            empty = [g['name'] for g in collected if not g['vals']]
            if empty and self.unfitted:
                raise ValueError(f"no values in row(s) {', '.join(empty)}\n{self.section_unfitted()}")
            cfg = self.test_config
            nonparam = cfg.nonparametric
            tt = cfg.test_type or self.infer_test_type(len(collected), dtype)
            if cfg.unit != 'pairs':
                collected = self.to_neurons(collected, cfg.unit)
            collected = self.keep_present(collected, cfg.exclude_zero, cfg.in_rows_min, cfg.in_rows_max, by_ref_tgt=bool(METRICS[dtype].norm))
            if cfg.thin:
                collected = self.thin_rows(collected, cfg.thin, self.is_matched(tt, dtype), by_ref_tgt=bool(METRICS[dtype].norm),
                                           seed=cfg.thin_seed)
            # one shift from every collected value, so outliers, test and plot share a scale
            fixed = METRICS[dtype].log_shift
            shift = ((self.log_shift(collected) if fixed is None else fixed) if cfg.log_transform and not METRICS[dtype].norm
                     and any(len(g.get('vals', [])) for g in collected) else None)
            outliers = {i: self.outlier_indices(g) for i, g in enumerate(self.log_rows(collected, shift))}
            orig = collected if cfg.remove_outliers else None
            if cfg.remove_outliers:
                # Matched tests compare the same pair across rows: drop the whole pair everywhere,
                # else an outlier in A would silently pull its partner out of B via the key intersection.
                if self.is_matched(tt, dtype):
                    outliers = self.union_outlier_indices(
                        collected, outliers, by_ref_tgt=bool(METRICS[dtype].norm))
                collected = [self.drop_indices(g, outliers[i]) for i, g in enumerate(collected)]
            tested = self.log_rows(collected, shift)
            if METRICS[dtype].changes:
                res = {}
            elif (bad := self.check_test_type(tt, len(collected))):
                res = {'error': bad}
            elif tt == "Logistic regression (CS > 0)":
                res = self.run_logistic(collected, cfg.post_hoc, cfg.p_adjust)
            elif tt == "Repeated-measures ANOVA":
                res = self.run_rm_anova(tested, nonparam, cfg.post_hoc, cfg.p_adjust, cfg.greenhouse_geisser)
            elif tt in ("One-way ANOVA + Tukey", "Welch's ANOVA + Games-Howell"):
                res = self.run_anova(tested, nonparam, cfg.post_hoc, cfg.p_adjust, welch=tt.startswith("Welch"))
            elif (norm := METRICS[dtype].norm):
                res = self.run_cs_norm(collected[0], collected[1], norm)
            else:
                res = self.run_test(tested[0]['vals'], tested[1]['vals'],
                                    tested[0]['pairs'], tested[1]['pairs'],
                                    tt, cfg.alternative, nonparam)
            sr = StatsResult(resolution=resolution, groups=collected, res=res,
                             outliers=outliers, orig_groups=orig,
                             display=self.display, log_shift=shift)
            self.finalize_plot_groups(sr, dtype)
            results.append(sr)
        self.results = results
        self.text = self.result_text(results)
        return results

    # -- collection ----------------------------------------------------------
    def collect_row(self, cfg: RowConfig, resolution: str) -> dict:
        sessions  = cfg.sessions or self.available_sessions()
        conn_types = cfg.conn_types or ['']
        seg_names = cfg.segments or [_ALL_SEGS]
        rules     = cfg.rules + self.universal_rules
        dtype     = cfg.data_type
        m = METRICS[dtype]
        merged: dict[Key, float] = {}
        verdicts: dict[Key, tuple] = {}
        used_sessions: set[str] = set()
        seg_configs: list[dict] = []
        for seg_name, conn_type in product(seg_names, conn_types):
            ei, ct = self.cd.conf.parse_conn_type_label(conn_type)
            for sess in sessions:
                ptr_key = Key(session=sess, excitability=ei, conn_type=ct)
                if ptr_key not in self.cd.ptr:
                    continue
                if not m.enabled:
                    vals_map = {}
                elif m.source == "conn_strength":
                    try:
                        vals_map = self.get_cs_values_for_sess(ptr_key, resolution, seg_name,
                                                               rules, m.off_mode)
                        if self.display.cs_nonneg:
                            vals_map = {k: 0.0 if v < 0 else v for k, v in vals_map.items()}
                        for k, v in self.cs_verdicts_for_sess(ptr_key, resolution, seg_name, rules).items():
                            verdicts.setdefault(k, v)
                    except FileNotFoundError:
                        self.missing_segments.setdefault(seg_name, set()).add(sess)
                        continue
                elif m.source in ("ref_firing_rate", "tgt_firing_rate"):
                    try:
                        vals_map = self.get_fr_for_sess(
                            ptr_key, resolution, seg_name, rules,
                            0 if m.source == "ref_firing_rate" else 1)
                    except FileNotFoundError:
                        self.missing_segments.setdefault(seg_name, set()).add(sess)
                        continue
                elif m.source == "baseline":
                    try:
                        vals_map = self.get_baseline_for_sess(ptr_key, resolution, seg_name, rules)
                    except FileNotFoundError:
                        self.missing_segments.setdefault(seg_name, set()).add(sess)
                        continue
                data = self.cd._ccg.get(
                    ptr_key.change(resolution=resolution, segment=seg_name).cd())
                src = data.sources.get(seg_name) if data is not None else None
                seg_configs.append(dict(
                    session=sess, segment=seg_name, n_pairs=len(vals_map),
                    **(dict(t0=src.t0, t1=src.t1, dur=src.active_duration,
                            filter=src.filter_state) if src is not None else {})))
                if vals_map:
                    used_sessions.add(sess)
                for k, v in vals_map.items():
                    merged.setdefault(k, v)

        sess_str = sessions[0] if len(sessions) == 1 else ','.join(sessions)
        return dict(name=cfg.name, session=sess_str, conn_type=','.join(conn_types),
                    segment=seg_names[0], pair_groups=' & '.join(map(str, rules)) or ALL_PAIRS, data_type=dtype,
                    pairs=list(merged), vals=list(merged.values()), color=cfg.color,
                    sessions_used=sorted(used_sessions), seg_configs=seg_configs,
                    **(dict(on=[verdicts[k][0] for k in merged], raw=[verdicts[k][1] for k in merged])
                       if verdicts else {}))

    def _pair_value_dict(self, ptr_key, rules, value_fn) -> dict[Key, float]:
        """{Key.pair(session,ref,tgt): value_fn(ref,tgt)} over the valid pairs meeting *rules*."""
        out: dict[Key, float] = {}
        for ref, tgt in sorted(self.pairs_for_rules(rules, ptr_key)):
            out[Key.pair(ptr_key.session, int(ref), int(tgt))] = float(value_fn(int(ref), int(tgt)))
        return out

    def _seg_data(self, ptr_key, resolution, seg_name, array: str):
        """(data_key, data) for one segment; data is None when *array* is not there to read."""
        data_key = ptr_key.change(resolution=resolution, segment=seg_name)   # keeps excitability for CS sign
        data = self.cd.ccg_for(data_key)
        return data_key, (data if data is not None and getattr(data, array) is not None else None)

    def value_interval(self, k: Key, segments: list, dtype: str, resolution: str) -> list | None:
        """A stored CS value's CI in the value's own units, its fit's interval scaled as the estimate was; None without one."""
        d = self.display
        stored = stored_baselines().get(d.baseline_method)
        if dtype != 'Conn Strength' or stored is None or d.cs_peak_mode != 'off' or len(segments) > 1:
            return None
        seg = segments[0] if segments else _ALL_SEGS
        interval = stored.interval(self.cd, str(k.session), k.ref, k.tgt, seg, d.baseline_store)
        if interval is None:
            return None
        data_key, data = self._seg_data(k, resolution, seg, 'ccg')
        scale = float(CCGNorm.scale(data.ccg[self.cd.segment_index(data_key, seg)][k.ref, k.tgt], k.ref, k.tgt, self.norms,
                                    self.cd.nd.neurons_for(data_key), self.cd.time_hours_for(data_key, seg)))
        return [max(x / scale, 0.0) if d.cs_nonneg else x / scale for x in interval]

    def get_cs_values_for_sess(self, ptr_key, resolution, seg_name, rules,
                               off_mode: str = 'flag') -> dict[Key, float]:
        data_key, data = self._seg_data(ptr_key, resolution, seg_name, 'ccg')
        if data is None:
            return {}
        c = self.cd.conf.at(resolution)   # the bins must match the array being measured
        if off_mode == 'flag' and self.display.cs_offzero:
            off_mode = 'zero'
        if self.display.cs_peak_mode != 'off':
            return self._peak_cs_values(ptr_key, data_key, rules, off_mode)
        cfg = ConnStrengthConfig(self.display.baseline_method, self.display.cs_metric,
                                 c.min_lag_bin, c.max_lag_bin, off_mode, self.display.cs_tail_extend, self.display.baseline_store)
        grid = self.cd.get_conn_strength_for(data_key, self.norms, cfg, self.sd.on_grid(ptr_key, seg_name))
        self._note_tail_source(ptr_key, data_key, rules)
        values = self._pair_value_dict(ptr_key, rules, lambda r, t: grid[r, t])
        if (stored := stored_baselines().get(cfg.baseline_method)) is None:
            return values
        kept = stored.keep(self.cd, str(ptr_key.session), seg_name, cfg.baseline_store, values)
        self.unfitted[(str(ptr_key.session), seg_name, resolution)] = (len(values) - len(kept), len(values), stored.LABEL)
        return kept

    def _peak_cs_values(self, ptr_key, data_key, rules, off_mode: str) -> dict[Key, float]:
        """CS on each pair's own fitted peak (peak_cs); a pair with no mono peak falls back to the test window, and is counted."""
        d = self.display
        neurons, hours = self.cd.nd.neurons_for(data_key), self.cd.time_hours_for(data_key, data_key.segment)
        on = self.sd.on_grid(ptr_key, data_key.segment)
        fell = []

        def value(r, t):
            cs, back = pair_peak_cs(self.cd, self.sd, ptr_key, data_key, r, t, d, self.norms, neurons, hours)
            fell.append(back)
            if d.cs_peak_mode == 'signed' or off_mode == 'flag':   # signed counts every pair as connected
                return cs
            return float(on[r, t]) if off_mode == 'binarize' else (cs if on[r, t] else 0.0)

        out = self._pair_value_dict(ptr_key, rules, value)
        k = (str(ptr_key.session), data_key.segment, data_key.resolution)
        prev = self.peak_fallbacks.get(k, (0, 0))
        self.peak_fallbacks[k] = (prev[0] + sum(fell), prev[1] + len(fell))
        return out

    def section_unfitted(self) -> str:
        """Pairs a stored CS left out for want of a fit in their segment."""
        lines = [f"   {res} {s} {seg}: {n_out} of {n} pairs have no {label} fit, left out"
                 for (s, seg, res), (n_out, n, label) in sorted(self.unfitted.items()) if n_out]
        labels = sorted({label for *_, label in self.unfitted.values()})
        return '\n'.join([f"-- {', '.join(labels)} fits --"] + lines) if lines else ''

    def section_peak(self) -> str:
        """How CS was measured when not over the test window: stated, never implied."""
        d = self.display
        if d.cs_peak_mode == 'off':
            return ''
        whole = f", whole peak to {d.cs_flat:.0%} of its height" if d.cs_peak_mode in ('fitted area', 'signed') else ''
        out = [f"-- CS over each pair's peak fit: {d.cs_peak_mode} (window from the {d.cs_fit_source} fit{whole}"
               f"{', uncertain/no fit → 0' if d.cs_uncertain_zero and d.cs_peak_mode != 'signed' else ''}) --"]
        for (s, seg, res), (n_back, n) in sorted(self.peak_fallbacks.items()):
            if n:
                out.append(f"   {res} {s} {seg}: {n_back} of {n} pairs had no mono peak"
                           + (" → 0" if d.cs_uncertain_zero and d.cs_peak_mode != 'signed' else " → test window"))
        return '\n'.join(out)

    def _note_tail_source(self, ptr_key, data_key, rules) -> None:
        """Count this session's pairs whose tailed baseline came from the extend, and those left native."""
        name = self.display.cs_tail_extend
        if not self.cd.uses_extend_tail(self.display.baseline_method, name):
            return
        ext = self.cd.extend_tail(data_key, name, self.norms)
        pairs = self.pairs_for_rules(rules, ptr_key)
        n_ext = 0 if ext is None else sum(bool(np.isfinite(ext[0][r, t])) for r, t in pairs)
        k = (str(ptr_key.session), data_key.segment, data_key.resolution)
        prev = self.tail_sources.get(k, (0, 0, ''))
        self.tail_sources[k] = (prev[0] + n_ext, prev[1] + len(pairs) - n_ext, ext[1] if ext else prev[2])

    def tail_fallbacks(self) -> list:
        """``[(session, segment, resolution, n native, n total)]`` where the tailed baseline stayed native for some pairs."""
        return [(s, seg, res, n_nat, n_ext + n_nat)
                for (s, seg, res), (n_ext, n_nat, _) in sorted(self.tail_sources.items()) if n_nat]

    def section_tail(self) -> str:
        if not self.tail_sources:
            return ''
        out = [f"-- Tail baseline: '{self.display.cs_tail_extend}' where available --"]
        for (s, seg, res), (n_ext, n_nat, rng) in sorted(self.tail_sources.items()):
            out.append(f"   {res} {s} {seg}: {n_ext} extended" + (f" ({rng})" if n_ext else "")
                       + f", {n_nat} native")
        return '\n'.join(out)

    def cs_verdicts_for_sess(self, ptr_key, resolution, seg_name, rules) -> dict[Key, tuple]:
        """``{pair: (on, unthresholded CS)}``: the verdict that can zero a pair, and the CS it has before that."""
        data_key, data = self._seg_data(ptr_key, resolution, seg_name, 'ccg')
        if data is None:
            return {}
        c = self.cd.conf.at(resolution)
        cfg = ConnStrengthConfig(self.display.baseline_method, self.display.cs_metric,
                                 c.min_lag_bin, c.max_lag_bin, 'flag', self.display.cs_tail_extend, self.display.baseline_store)
        on = self.sd.on_grid(ptr_key, seg_name)
        raw = self.cd.get_conn_strength_for(data_key, self.norms, cfg, on)
        return {Key.pair(ptr_key.session, int(r), int(t)): (bool(on[r, t]), float(raw[r, t]))
                for r, t in sorted(self.pairs_for_rules(rules, ptr_key))}

    def get_fr_for_sess(self, ptr_key, resolution, seg_name, rules, role) -> dict[Key, float]:
        """A neuron counts once, so its key is the self-pair rather than every pair it joins."""
        _, data = self._seg_data(ptr_key, resolution, seg_name, 'ccg')
        src = data.sources.get(seg_name) if data is not None else None
        rates = src.firing_rates if src is not None else None
        if rates is None:   # the whole-session segment declares none of its own
            rates = self.cd.nd.neurons_for(ptr_key).firing_rate
        out: dict[Key, float] = {}
        for ref, tgt in sorted(self.pairs_for_rules(rules, ptr_key)):
            idx = int((ref, tgt)[role])
            out.setdefault(Key.pair(ptr_key.session, idx, idx), float(rates[idx]))
        return out

    def get_baseline_for_sess(self, ptr_key, resolution, seg_name, rules) -> dict[Key, float]:
        data_key, data = self._seg_data(ptr_key, resolution, seg_name, 'ccg_null')
        if data is None:
            return {}
        seg = self.cd.segment_index(data_key, seg_name)
        # Normalized null (same active_norms as the CCG shown in the UI; BASELINE excluded there too).
        _, null = self.cd.apply_ccg_transform_for(data_key, self.norms)
        return self._pair_value_dict(ptr_key, rules,
                                     lambda r, t: np.mean(null[seg, r, t, :]))

    # -- statistical tests ---------------------------------------------------
    def run_anova(self, test_rows: list, nonparam: bool, post_hoc: bool = True, p_adjust: str = 'Bonferroni',
                  welch: bool = False) -> dict:
        arrays = [np.asarray(g.get('vals', []), dtype=float) for g in test_rows]
        if any(a.size < 2 for a in arrays):
            return {'error': "Need ≥2 values per group (got "
                             + ", ".join(str(a.size) for a in arrays) + ")."}
        if nonparam:
            stat, p = _sp.kruskal(*[a for a in arrays if a.size])
            names = [g.get('name', '') for g in test_rows]
            posthoc = [dict(a=names[i], b=names[j], p_raw=float(_sp.mannwhitneyu(arrays[i], arrays[j])[1]))
                       for i in range(len(arrays) if post_hoc else 0) for j in range(i + 1, len(arrays))]
            for r, pa in zip(posthoc, adjust_pvals([r['p_raw'] for r in posthoc], p_adjust)):
                r.update(p_adj=pa, reject=pa < 0.05)
            return dict(test='Kruskal-Wallis', stat=float(stat), p_val=float(p),
                        posthoc=posthoc, posthoc_method=f'Mann-Whitney ({p_adjust})')
        if welch:
            df = pd.DataFrame({'val': np.concatenate(arrays),
                               'grp': [g.get('name', '') for g, a in zip(test_rows, arrays) for _ in range(len(a))]})
            aov = pg.welch_anova(data=df, dv='val', between='grp').iloc[0]
            out = dict(test="Welch's ANOVA", f_stat=float(aov['F']), df=f"{aov['ddof1']:.0f}, {aov['ddof2']:.1f}",
                       p_val=float(aov['p-unc']), n_groups=len(test_rows))
            if post_hoc:
                out['posthoc_method'] = 'Games-Howell (corrects its own family-wise error)'
                out['tukey'] = [dict(a=str(r.A), b=str(r.B), meandiff=float(r.diff), p_adj=float(r.pval),
                                     reject=bool(r.pval < 0.05))
                                for r in pg.pairwise_gameshowell(data=df, dv='val', between='grp').itertuples()]
            return out
        stat, p = _sp.f_oneway(*[a for a in arrays if a.size])
        out = dict(test='One-way ANOVA', f_stat=float(stat), p_val=float(p),
                   n_groups=len(test_rows))
        if post_hoc:
            labels = [g.get('name', '') for g, a in zip(test_rows, arrays) for _ in range(len(a))]
            tukey = pairwise_tukeyhsd(np.concatenate(arrays), labels)
            out['posthoc_method'] = 'Tukey HSD (corrects its own family-wise error)'
            out['tukey'] = [dict(a=str(r[0]), b=str(r[1]), meandiff=float(r[2]),
                                 p_adj=float(r[3]), reject=bool(r[6]))
                            for r in tukey.summary().data[1:]]
        return out

    @staticmethod
    def run_logistic(test_rows: list, post_hoc: bool = True, p_adjust: str = 'Bonferroni') -> dict:
        """Whether a pair's value is above 0, by row: GEE logistic regression with each pair's rows as one cluster."""
        names = [g.get('name', f'G{i+1}') for i, g in enumerate(test_rows)]
        df = pd.DataFrame([dict(pair=str(SelectionData.as_pair_key(p)), row=i, y=float(v > 0))
                           for i, g in enumerate(test_rows) for p, v in zip(g.get('pairs', []), g.get('vals', []))])
        if df.empty or df['y'].nunique() < 2:
            return {'error': "Every value is on the same side of 0: nothing to model."}
        fit = smf.gee('y ~ C(row)', groups='pair', data=df, family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        k = len(names) - 1
        wald = fit.wald_test(np.eye(len(fit.params))[1:], scalar=True)
        coef = lambda i: np.eye(len(fit.params))[i] if i else np.zeros(len(fit.params))
        posthoc = []
        for i in range(len(names) if post_hoc else 0):
            for j in range(i + 1, len(names)):
                c = coef(j) - coef(i)
                d, se = float(c @ fit.params), float(np.sqrt(c @ fit.cov_params() @ c))
                posthoc.append(dict(a=names[i], b=names[j], stat=float(np.exp(d)), p_raw=float(2 * _sp.norm.sf(abs(d / se)))))
        for r, pa in zip(posthoc, adjust_pvals([r['p_raw'] for r in posthoc], p_adjust)):
            r.update(p_adj=pa, reject=pa < 0.05)
        frac = df.groupby('row')['y'].agg(['sum', 'count'])
        return dict(test='Logistic regression (GEE, pair clusters, CS > 0)', stat=float(wald.statistic), df=str(k), p_val=float(wald.pvalue),
                    n_subjects=int(df['pair'].nunique()), n_conditions=len(names),
                    above_zero=[(names[i], int(r['sum']), int(r['count'])) for i, r in frac.iterrows()],
                    posthoc=posthoc, posthoc_method=f"Wald z on log-odds, odds ratio b/a ({p_adjust})")

    def run_rm_anova(self, test_rows: list, nonparam: bool, post_hoc: bool = True, p_adjust: str = 'Bonferroni',
                     greenhouse_geisser: bool = False) -> dict:
        """Repeated-measures test: pairs common to every row are the within-subject units; conditions = rows."""
        pair_maps = []
        for g in test_rows:
            pairs = [SelectionData.as_pair_key(p) for p in (g.get('pairs') or [])]
            vals  = np.asarray(g.get('vals', []), dtype=float)
            pair_maps.append({p: v for p, v in zip(pairs, vals)})
        common = sorted(set.intersection(*(set(pm) for pm in pair_maps)),
                        key=lambda k: k.pair_sort_key())
        if len(common) < 2:
            return {'error': f"Need ≥2 pairs in all rows (found {len(common)})."}
        row_names = [g.get('name', f'G{i+1}') for i, g in enumerate(test_rows)]
        arrays = [np.array([pm[p] for p in common], dtype=float) for pm in pair_maps]
        pair_test = (lambda a, b: _sp.wilcoxon(a, b, zero_method='wilcox')) if nonparam else _sp.ttest_rel
        posthoc = []
        for i in range(len(test_rows) if post_hoc else 0):
            for j in range(i + 1, len(test_rows)):
                w, wp = pair_test(arrays[i], arrays[j])
                posthoc.append(dict(a=row_names[i], b=row_names[j], stat=float(w), p_raw=float(wp)))
        for r, pa in zip(posthoc, adjust_pvals([r['p_raw'] for r in posthoc], p_adjust)):
            r.update(p_adj=pa, reject=pa < 0.05)
        method = f"{'Wilcoxon' if nonparam else 'Paired t-test'} ({p_adjust})"
        if nonparam:
            stat, p = _sp.friedmanchisquare(*arrays)
            return dict(test='Friedman test', stat=float(stat), p_val=float(p),
                        n_subjects=len(common), n_conditions=len(test_rows),
                        posthoc=posthoc, posthoc_method=method,
                        common_pairs=common)
        records = [{'subject': str(p), 'condition': gn, 'val': pm[p]}
                   for gn, pm in zip(row_names, pair_maps) for p in common]
        aov = pg.rm_anova(data=pd.DataFrame(records), dv='val', within='condition',
                          subject='subject', detailed=True, correction=True)
        cr  = aov[aov['Source'] == 'condition'].iloc[0]
        scale = float(cr['eps']) if greenhouse_geisser else 1.0
        df_num   = float(cr['DF']) * scale
        df_denom = float(aov[aov['Source'] == 'Error'].iloc[0]['DF']) * scale
        return dict(test='Repeated-measures ANOVA',
                    f_stat=float(cr['F']), p_val=float(cr['p-GG-corr' if greenhouse_geisser else 'p-unc']),
                    df=f"{df_num:.4g},{df_denom:.4g}", eps=float(cr['eps']), greenhouse_geisser=greenhouse_geisser,
                    p_mauchly=float(cr['p-spher']) if 'p-spher' in cr else None,
                    n_subjects=len(common), n_conditions=len(test_rows),
                    posthoc=posthoc, posthoc_method=method,
                    common_pairs=common)

    def run_test(self, a_vals, b_vals, a_pairs, b_pairs,
                 test_type, alternative='two-sided', nonparametric=False) -> dict:
        a = np.asarray(a_vals, dtype=float)
        b = np.asarray(b_vals, dtype=float)
        if a.size < 2 or b.size < 2:
            return {'error': f"Need ≥2 values per group (got {a.size}, {b.size})."}
        paired = (test_type == "Pairwise t-test")
        if paired:
            a_map = SelectionData.pairs_vals_map(a_pairs, a)
            b_map = SelectionData.pairs_vals_map(b_pairs, b)
            common = sorted(set(a_map) & set(b_map), key=lambda k: k.pair_sort_key())
            if len(common) < 2:
                return {'error': f"Only {len(common)} matched pairs — need ≥2."}
            a = np.array([a_map[p] for p in common])
            b = np.array([b_map[p] for p in common])
        if nonparametric:
            if paired:
                stat, p = _sp.wilcoxon(a, b, zero_method='wilcox', alternative=alternative)
                test_name = 'Wilcoxon signed-rank'
            else:
                stat, p = _sp.mannwhitneyu(a, b, alternative=alternative)
                test_name = 'Mann-Whitney U'
        else:
            if paired:
                stat, p = _sp.ttest_rel(a, b, alternative=alternative)
                test_name = 'Paired t-test'
            else:
                stat, p = _sp.ttest_ind(a, b, equal_var=False, alternative=alternative)
                test_name = "Welch's t-test"
        return dict(test=test_name, stat=float(stat), p_val=float(p),
                    n_a=int(a.size), n_b=int(b.size),
                    mean_a=float(np.mean(a)), mean_b=float(np.mean(b)),
                    sem_a=float(np.std(a, ddof=1)/np.sqrt(a.size)),
                    sem_b=float(np.std(b, ddof=1)/np.sqrt(b.size)),
                    paired=paired, alternative=alternative)

    def run_cs_norm(self, g_a: dict, g_b: dict, norm: NormMode) -> dict:
        # Match by (ref, tgt) only — sessions differ intentionally across groups
        def _rt(p):
            k = SelectionData.as_pair_key(p)
            return (k.ref, k.tgt)
        a_map = {_rt(p): v for p, v in zip(g_a.get('pairs', []), g_a.get('vals', []))}
        b_map = {_rt(p): v for p, v in zip(g_b.get('pairs', []), g_b.get('vals', []))}
        common = sorted(set(a_map) & set(b_map))
        if len(common) < 2:
            return {'error': f"Only {len(common)} matched pairs."}
        a = np.array([a_map[p] for p in common], dtype=float)
        b = np.array([b_map[p] for p in common], dtype=float)
        x = cs_norm(a, b, norm)
        finite = np.isfinite(x)
        norm_arr = x[finite]
        if norm_arr.size < 2:
            return {'error': f"Only {norm_arr.size} finite normalized values."}
        stat, p = _sp.ttest_1samp(norm_arr, 0.0, alternative='two-sided')
        return dict(test='One-sample t-test', stat=float(stat), p_val=float(p),
                    n=int(norm_arr.size), mean=float(np.mean(norm_arr)),
                    sem=float(np.std(norm_arr, ddof=1) / np.sqrt(norm_arr.size)),
                    norm_vals=norm_arr.tolist(), norm_pairs=[c for c, f in zip(common, finite) if f])

    # -- plot-data prep + text ----------------------------------------------
    def finalize_plot_groups(self, sr: StatsResult, dtype: str):
        """Derive sr.plot_groups (and paired/one-sample flags) for one resolution."""
        cfg = self.test_config
        groups = self.log_rows(sr.groups, sr.log_shift)
        if cfg.test_type == "Repeated-measures ANOVA":
            common = (sr.res.get('common_pairs')
                      if sr.res and 'error' not in sr.res else None)
            sr.is_paired = True
            if not common:
                sr.plot_groups = groups
            else:
                sr.plot_groups = [
                    dict(g, vals=[pmap[p] for p in common if p in pmap], pairs=list(common))
                    for g in groups
                    for pmap in [SelectionData.pairs_vals_map(g.get('pairs'), g.get('vals'))]]
        elif (metric := METRICS[dtype]).norm:
            a_name = groups[0].get('name', 'A')
            b_name = groups[1].get('name', 'B') if len(groups) > 1 else 'B'
            if metric.norm == "pct":
                lbl = f"({a_name}−{b_name})/{a_name}"
            else:
                lbl = f"({a_name}−{b_name})/√(|{a_name}||{b_name}|)"
            sr.is_one_sample = True
            if not sr.res or 'error' in sr.res or 'norm_vals' not in sr.res:
                sr.plot_groups = None
            else:
                sr.plot_groups = [dict(name=lbl, vals=list(sr.res['norm_vals']),
                                       pairs=list(sr.res.get('norm_pairs', [])),
                                       data_type=dtype)]
        else:
            sr.plot_groups = groups
        if cfg.zscore and sr.plot_groups and not METRICS[dtype].norm:
            sr.plot_groups, sr.zscored = self.zscore_rows(sr.plot_groups), True

    # -- result text (one function per section) --------------------------------
    _RES_LBL = {'lowres': 'lo-res', 'highres': 'hi-res'}

    def _res(self, sr) -> str:
        return self._RES_LBL.get(sr.resolution, sr.resolution)

    def section_missing(self) -> str:
        """Sessions a selected segment was never computed for; empty when nothing is missing."""
        if not self.missing_segments:
            return ''
        body = '\n'.join(f"   {seg}: {', '.join(sorted(s))}"
                         for seg, s in sorted(self.missing_segments.items()))
        return ("-- Missing segments --\n"
                "   these sessions have no CCG for the segment and were left out:\n" + body)

    def section_stats(self, results: list[StatsResult] = None) -> str:
        results = self.results if results is None else results
        cfg = self.test_config
        alt = cfg.alternative if cfg else 'two-sided'
        dtype = (results[0].groups[0].get('data_type', '')
                 if results and results[0].groups else '')
        if dtype in METRICS and METRICS[dtype].changes:
            return ''
        # the test that ran, not the one picked: nonparametric turns a t-test into Wilcoxon
        ran = next((sr.res['test'] for sr in results if sr.res.get('test')),
                   cfg.test_type if cfg else '')
        out = [f"-- Stats: {ran} "
               f"({'two-sided' if alt == 'two-sided' else alt}) --",
               f"   dtype={dtype}",
               # the line drawn is what the test compares: ranks for a nonparametric test, means otherwise
               f"   plot: {('violin line is the ' + ('median' if cfg and cfg.nonparametric else 'mean')) if self.view_config.violin else 'bar is the mean ± SEM'}"]
        for sr in results:
            scale = '' if sr.log_shift is None else f" (values as log(v + {sr.log_shift:.4g}))"
            out.append(f"   {self._res(sr)}{scale}:")
            out += self._fmt_res(sr.res, self.log_rows(sr.groups, sr.log_shift))
        return '\n'.join(out)

    @staticmethod
    def _fmt_res(r, groups_) -> list[str]:
        if not r:
            return ["(no result)"]
        if 'error' in r:
            return [f"Error: {r['error']}"]
        means = [round(float(np.mean(g['vals'])), 4) if g.get('vals') else 'n/a' for g in groups_]
        if r.get('paired') and 'n_a' in r:   # matched N differs from raw group N pre-intersection
            n_line = f"  N (matched pairs): {[r['n_a'], r['n_b']]}"
            m_line = f"  Means (matched): {[round(r['mean_a'], 4), round(r['mean_b'], 4)]}"
        elif 'n_subjects' in r:
            n_line = f"  N (matched pairs): {r['n_subjects']}"
            m_line = f"  Means: {means}"
        else:
            n_line = f"  N: {[len(g.get('vals') or []) for g in groups_]}"
            m_line = f"  Means: {means}"
        lines = [f"  Test: {r.get('test', '?')}", n_line, m_line]
        if 'f_stat' in r:
            lines.append(f"  F({r['df']}) = {r['f_stat']:.4f}" if r.get('df') else f"  F = {r['f_stat']:.4f}")
        if 'eps' in r:   # whether the omnibus p is sphericity-corrected is stated, never implied
            mauchly = f", Mauchly p = {r['p_mauchly']:.3g}" if r.get('p_mauchly') is not None else ""
            lines.append(f"  p {'Greenhouse-Geisser corrected' if r.get('greenhouse_geisser') else 'not corrected for sphericity'}"
                         f" (ε = {r['eps']:.3f}{mauchly})")
        elif 'above_zero' in r:
            lines.append(f"  Wald χ²({r['df']}) = {r['stat']:.4f}")
            lines += [f"    {n}: {a}/{c} pairs > 0 ({100 * a / c:.0f}%)" for n, a, c in r['above_zero']]
        elif 'stat' in r:
            lines.append(f"  stat = {r['stat']:.4f}")
        if 'p_val' in r:
            p = r['p_val']
            lines.append(f"  p = {p:.4g}" + (f" {_star(p)}" if _star(p) else ""))
        if r.get('tukey') or r.get('posthoc'):
            lines.append(f"  Post hoc: {r.get('posthoc_method', '?')}")
        for row in (r.get('tukey') or r.get('posthoc') or []):
            raw = (f"OR={row['stat']:.3g}, " if 'above_zero' in r else "") + (f"p_raw={row['p_raw']:.4g}, " if 'p_raw' in row else "")
            lines.append(f"    {row.get('a','?')} vs {row.get('b','?')}: "
                         f"{raw}p_adj={row.get('p_adj',1.0):.4g}")
        return lines

    @staticmethod
    def pair_changes(sr: StatsResult) -> list:
        """``[(name_a, name_b, up, down, same, appeared, gone, n_b)]`` per consecutive row; a pair that is off counts as absent."""
        names = [g.get('name') or chr(65 + i) for i, g in enumerate(sr.groups)]
        out = []
        for (na, a), (nb, b) in zip(zip(names, sr.groups), zip(names[1:], sr.groups[1:])):
            va, vb = dict(zip(a['pairs'], a['vals'])), dict(zip(b['pairs'], b['vals']))
            on_a = {p for p, on in zip(a['pairs'], a.get('on', [True] * len(a['pairs']))) if on}
            on_b = {p for p, on in zip(b['pairs'], b.get('on', [True] * len(b['pairs']))) if on}
            d = np.array([vb[p] - va[p] for p in va.keys() & vb.keys()])
            out.append((na, nb, int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum()),
                        len(on_b - on_a), len(on_a - on_b), len(b['pairs'])))
        return out

    def section_pair_changes(self, results: list[StatsResult] = None) -> str:
        results = self.results if results is None else results
        if not (results and results[0].groups and METRICS[results[0].groups[0]['data_type']].changes):
            return ''
        out = ["-- Pair changes --"]
        for sr in results:
            out += [f"   {self._res(sr)} {na} → {nb}: ↑ {up}  ↓ {down}  = {same}  only {na}: {gone}  only {nb}: {new}  / {n}  "
                    f"{'more increase' if up > down else 'more decrease' if down > up else 'even'}"
                    for na, nb, up, down, same, new, gone, n in self.pair_changes(sr)]
        return '\n'.join(out)

    def section_segments(self, results: list[StatsResult] = None) -> str:
        """Which window each segment contributed, sorted by segment then session."""
        results = self.results if results is None else results
        out = ["-- Segments --"]
        for sr in results:
            for g in sr.groups:
                for c in sorted(g.get('seg_configs') or [],
                                key=lambda d: (d['segment'], d['session'])):
                    extent = (f"t0={c['t0']} t1={c['t1']} dur={c['dur']} filter={c['filter']}"
                              if 't0' in c else "whole session")
                    out.append(f"   {self._res(sr)} {g.get('name','?')} | "
                               f"{c['session']} {c['segment']}: {extent} "
                               f"({c['n_pairs']} pairs)")
        return '\n'.join(out)

    def section_outliers(self, results: list[StatsResult] = None) -> str:
        results = self.results if results is None else results
        multi = len(results) > 1
        verb = "removed" if self.test_config.remove_outliers else "flagged"
        out = []
        for sr in results:
            label = f" [{self._res(sr).capitalize()}]" if multi else ""
            out += ["", f"Outliers (>3 SD from group mean, {verb}){label}:"]
            found = [f"  {g.get('name') or chr(65+i)}: {', '.join(items)}"
                     for i, g in enumerate(sr.flagged_groups)
                     if (items := [f"{(p := (g.get('pairs') or [])[j]).ref}-{p.tgt} ({p.session})"
                                   for j in sr.outliers.get(i, [])
                                   if j < len(g.get('pairs') or [])])]
            out += found or ["  (none)"]
        return '\n'.join(out)

    def section_raw(self, results: list[StatsResult] = None) -> str:
        results = self.results if results is None else results
        out = ["-- Raw values --"]
        for sr in results:
            for g in sr.groups:
                vals = g.get('vals') or []
                tag = f"   {self._res(sr)} {g.get('name','?')}"
                out.append(f"{tag} sessions: {g.get('sessions_used') or []}")
                out.append(f"{tag} pairs: {[str(p) for p in (g.get('pairs') or [])]}")
                out.append(f"{tag} (n={len(vals)}): {[round(float(v), 6) for v in vals]}")
        return '\n'.join(out)

    def result_text(self, results: list[StatsResult] = None) -> str:
        """Every section in display order; missing segments lead so they are never buried."""
        results = self.results if results is None else results
        return '\n'.join(s for s in (self.section_missing(),
                                     self.section_tail(),
                                     self.section_peak(),
                                     self.section_unfitted(),
                                     self.section_stats(results),
                                     self.section_pair_changes(results),
                                     self.section_segments(results),
                                     self.section_outliers(results),
                                     self.section_raw(results)) if s)

    # -- validation and persistence -------------------------------------------
    def validate(self) -> str | None:
        """Why this test cannot run, or None."""
        rows = self.rows
        if len(rows) < 2:
            return "Need at least 2 groups to compare."
        dtype = rows[0].data_type
        metric = METRICS[dtype]
        if not metric.enabled:
            return f"Data type '{dtype}' is not yet implemented."
        if metric.changes:
            return None
        if metric.norm and len(rows) != 2:
            return f"'{dtype}' requires exactly 2 groups."
        if self.test_config.test_type is not None:
            if (bad := self.check_test_type(self.test_config.test_type, len(rows))):
                return bad
        if self.test_config.test_type == "Pairwise t-test":
            sess_sets = [tuple(r.sessions or self.available_sessions()) for r in rows]
            if len(set(sess_sets)) > 1:
                return "Pairwise t-test requires same sessions in all groups."
        return None

    def to_dict(self) -> dict:
        return dict(rows=[r.serialize() for r in self.rows],
                    universal_rules=[r.serialize() for r in self.universal_rules],
                    test=self.test_config.serialize(),
                    view=self.view_config.serialize())

    def from_dict(self, d: dict) -> None:
        self.rows = []
        for rd in d.get('rows') or []:
            rc = RowConfig(); rc.__setstate__(rd)
            if 'groups' in rd:
                rc.rules = self.legacy_rules(rd['groups'])
                del rc.groups
            if not rc.id:
                rc.id = self._next_id
            self._next_id = max(self._next_id, rc.id) + 1
            self.rows.append(rc)
        self.universal_rules = [DerivedRule(**r) for r in d.get('universal_rules') or []]
        for key, cls, attr in (('test', StatsTestConfig, 'test_config'),
                               ('view', _ViewConfig, 'view_config')):
            if d.get(key):
                cfg = cls(); cfg.__setstate__(d[key]); setattr(self, attr, cfg)

    # -- save / load ---------------------------------------------------------
    @property
    def save_dir(self) -> pathlib.Path:
        d = pathlib.Path(self.cd.stats_results_dir)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def saved_results(self) -> list:
        """Name, path and mtime per saved result; a family's tests are named ``family/name``, from its folder."""
        files = sorted([*self.save_dir.glob('*.json'), *(p for p in self.save_dir.glob('*/*.json') if not p.parent.name.startswith('.'))])
        return [(p.relative_to(self.save_dir).with_suffix('').as_posix(), str(p),
                 datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat(), True, False)
                for p in files]

    def move(self, name: str, family: str) -> str:
        """File *name* under *family* ('' = no family); returns its new name."""
        new = f"{family}/{pathlib.PurePosixPath(name).name}" if family else pathlib.PurePosixPath(name).name
        dst = self.save_dir / f"{new}.json"
        if dst.exists():
            raise FileExistsError(f"'{new}' already exists")
        dst.parent.mkdir(parents=True, exist_ok=True)
        (self.save_dir / f"{name}.json").rename(dst)
        return new

    def save(self, name: str, **extra) -> str:
        """Write the config, the results and the caller's widget state under *name*."""
        path = self.save_dir / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path = str(path)
        data = dict(self.to_dict(), **extra,
                    results=[r.serialize() for r in self.results],
                    saved_at=datetime.datetime.now().isoformat())
        atomic_write_json(path, text=_compact_json_str(data))
        return path

    def load(self, path: str) -> dict:
        """Restore config and results from *path*; returns the raw dict for widget state."""
        d = json.loads(pathlib.Path(path).read_text())
        self.from_dict(d)
        self.results = []
        for rd in d.get('results') or []:
            sr = StatsResult(); sr.__setstate__(rd)
            self.results.append(sr)
        return d


TREND_DEFS = ('step-wise', 'first → last', 'linear fit')


def pair_trends(y: np.ndarray, drawn: np.ndarray, definition: str) -> np.ndarray:
    """Per pair (row of *y*), +1 rising, −1 falling, 0 neither, over its drawn values in row order: every step,
    the last against the first, or the slope of a line through them."""
    out = np.zeros(len(y), dtype=int)
    for i, (row, ok) in enumerate(zip(y, drawn)):
        x, v = np.flatnonzero(ok), row[ok]
        if len(v) < 2:
            continue
        if definition == 'step-wise':
            d = np.diff(v)
            out[i] = 1 if (d > 0).all() else -1 if (d < 0).all() else 0
        elif definition == 'first → last':
            out[i] = int(np.sign(v[-1] - v[0]))
        else:
            slope = np.polyfit(x, v, 1)[0]
            out[i] = 0 if abs(slope) <= 1e-9 * max(np.abs(v).max(), 1e-12) else int(np.sign(slope))
    return out


def _star(p, trend: bool = False) -> str | None:
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '~' if trend and p < 0.1 else None


def pairwise_pvals(result, groups) -> list:
    if not result or 'error' in result:
        return []
    for key in ('tukey', 'posthoc'):
        rows = result.get(key)
        if rows:
            return [{'a': r.get('a', ''), 'b': r.get('b', ''),
                     'p_adj': r.get('p_adj', 1.0)} for r in rows]
    if 'p_val' in result and len(groups) == 2:   # a two-group test is its own single comparison
        return [{'a': groups[0].get('name', 'A'), 'b': groups[1].get('name', 'B'), 'p_adj': result['p_val']}]
    if 'p_val' in result and len(groups) == 1:   # one-sample: the group against 0
        return [{'a': groups[0].get('name', 'A'), 'b': None, 'p_adj': result['p_val']}]
    return []


def plot_ns(sr: StatsResult) -> list:
    """The n a result's title reports: the pairs the test kept when matched, else each row's count."""
    r = sr.res or {}
    matched = r.get('n_subjects') or r.get('n') or (r.get('n_a') if r.get('paired') else None)
    return [matched] if matched else list(dict.fromkeys(len(g.get('vals') or []) for g in sr.plot_groups or []))
