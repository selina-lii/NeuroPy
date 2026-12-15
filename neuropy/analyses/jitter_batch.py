"""Jitter as a pair method; a batch over another group merges into the same (session, conn-type, segment) store."""

from __future__ import annotations

import time
import types

import numpy as np

from neuropy.analyses.jitter import Jitter, JitterConfig
from neuropy.analyses.fit_store import ALL
from neuropy.analyses.pair_methods import PairMethod, RESOLUTIONS, neurons_for
from neuropy.analyses.pair_methods import run_resumable as run_resumable_pairs

DEFAULT_NJITTER = 500


class JitterMethod(PairMethod):
    """Stored value: (j_avg, j_pval, j_pval_bins, j_lo, j_hi, bands)."""

    TAG = 'jitter'
    LABEL = 'Jitter'
    BATCH_OPTIONS = {'njitter': ((100, 200, 500, 1000, 2000), DEFAULT_NJITTER)}

    @staticmethod
    def run_pair(*, key, neurons, ccg_data, edge_times, ref, tgt, njitter, bin_size_eff, ccg_conf,
                 segment=None, t0=None, t1=None) -> dict:
        """*segment* not None: that segment's real CCG, *neurons* already windowed to its active fragments."""
        # ccg_conf passed explicitly: CCGData.IGNORED_KEYS drops `conf` during pickle
        # (Savable.__getstate__), so ccg_data.conf is absent in this subprocess.
        # Config.copy rebuilds via __init__ — copy.copy would round-trip through
        # __getstate__ and lose _ignored_attrs.
        jconf = JitterConfig(ccg=ccg_conf.copy(bin_size=bin_size_eff), njitter=njitter)
        by_segment = segment is not None and t0 is not None and t1 is not None
        ptr = types.SimpleNamespace(inds=np.array([[segment, ref, tgt]] if by_segment else [[ref, tgt]]),
                                    stored_by_segment=by_segment, edge_times=edge_times, n_pairs=1)
        j = Jitter(key=key, neurons=neurons, conf=jconf, ccg_ptr=ptr, ccg_data=ccg_data)
        j.run()
        j_avg, j_lo, j_hi = j._j_ccg_cache.get(0, (None, None, None))
        return {'ref': ref, 'tgt': tgt, 'j_avg': j_avg, 'j_lo': j_lo, 'j_hi': j_hi,
                'bands': j.percentiles.get(0),
                'j_pval': float(j.pval[0]) if j.pval is not None and len(j.pval) else None,
                'j_pval_bins': j.pval_bins[0] if j.pval_bins is not None else None}

    @staticmethod
    def value(result: dict):
        if result.get('j_avg') is None:
            return None
        return dict(j_avg=result['j_avg'], p=result.get('j_pval'), p_bins=result.get('j_pval_bins'),
                    lo=result.get('j_lo'), hi=result.get('j_hi'), bands=result.get('bands'))

    @classmethod
    def run_batch(cls, cd, sd, ptr_key, segment: str, pairs: list, res_key: str, progress=None,
                  njitter: int = DEFAULT_NJITTER, jitter_chunk: int = 5, n_threads: int = 0):
        """All *pairs* in one Jitter run, its draws vectorized across pairs; yields them as run_batch does."""
        key = ptr_key.change(resolution=RESOLUTIONS[res_key], segment=segment)
        data = cd.ccg_for(key)
        seg_idx = cd.segment_index(key, segment)
        ptr = types.SimpleNamespace(
            inds=np.array([[seg_idx, r, t] for r, t in pairs]),
            stored_by_segment=True,
            edge_times=getattr(cd.ptr[ptr_key], 'edge_times', None),
            n_pairs=len(pairs),
        )
        jconf = JitterConfig(ccg=data.conf, njitter=njitter, jitter_chunk=jitter_chunk, n_threads=n_threads)
        t0 = time.perf_counter()
        j = Jitter(key=key, neurons=neurons_for(cd, key, segment), conf=jconf, ccg_ptr=ptr, ccg_data=data)
        j.run()
        if progress is not None:
            progress(f"{ptr_key.session} {ptr_key.type_label()} {segment}: "
                     f"{len(pairs)} pairs, njitter={njitter}, {time.perf_counter() - t0:.1f}s")
        out = {}
        for i, (r, t) in enumerate(pairs):
            avg, lo, hi = j._j_ccg_cache.get(i, (None, None, None))
            out[(int(r), int(t), res_key, segment or ALL)] = dict(j_avg=avg, p=float(j.pval[i]), p_bins=j.pval_bins[i], lo=lo, hi=hi, bands=j.percentiles.get(i))
        yield from out.items()


def run_resumable(cd, sd, groups=('best', 'good'), *, njitter: int = 1000, res_key: str = 'lo',
                  segment: str = 'all', chunk: int = 50, sessions: list | None = None) -> int:
    """Jitter every pair in *groups* (every screened pair if empty) of *sessions* (default all) not yet stored, saving every *chunk* pairs: rerun to resume."""
    sessions = sorted(map(str, cd.sessions)) if sessions is None else sessions
    sd.ensure_groups_loaded_for(sessions)
    jobs = [(k, cd.ptr[k].pair_set & sd.groups.pairs_in_groups(groups, str(k.session)) if groups else cd.ptr[k].pair_set)
            for k in sorted((k for k in cd.ptr if str(k.session) in sessions), key=str)]
    return run_resumable_pairs(cd, sd, JitterMethod, jobs, segment=segment, res_key=res_key, chunk=chunk, save_every=chunk, njitter=njitter)
