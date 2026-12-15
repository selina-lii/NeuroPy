"""Per-pair CS methods: one pair in a worker process, many in a batch, one result store."""
from __future__ import annotations

import multiprocessing as _mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from neuropy.analyses.fit_store import ALL

RESOLUTIONS = {'lo': 'lowres', 'hi': 'highres'}


class PairMethod:
    """A method run pair by pair; its results key on (ref, tgt, res_key, segment) in its fit store."""

    TAG = ''
    STORE = ''   # the fit store its results land in; '' = its TAG
    LABEL = ''
    BATCH_OPTIONS: dict = {}   # option name -> (choices, default), offered by the batch dialog
    BY_RESOLUTION = True   # False: reads spike trains alone, so one result serves both resolutions, keyed 'lo'

    @classmethod
    def fit_store(cls, cd):
        return cd.fits(cls.STORE or cls.TAG)

    @staticmethod
    def run_pair(**kw) -> dict:
        """One pair: a dict carrying 'ref', 'tgt' and the method's own fields; raises on failure."""
        raise NotImplementedError

    @staticmethod
    def admit(sd, ptr_key, pair) -> bool:
        """Whether *pair* is one this method fits at all."""
        return True

    @staticmethod
    def stale(value, sd, ptr_key, pair) -> bool:
        """Whether a stored *value* no longer matches the pair's inputs and must be refitted."""
        return False

    @staticmethod
    def value(result: dict):
        """The stored form of a run_pair result; None when it carries nothing to keep."""
        raise NotImplementedError

    @classmethod
    def pair_options(cls, cd, ptr_key, segment: str, pair: tuple) -> dict:
        """run_pair options of one pair beyond the batch's own."""
        return {}

    @classmethod
    def run_batch(cls, cd, sd, ptr_key, segment: str, pairs: list, res_key: str, progress=None,
                  n_workers: int = 1, **opts):
        """Yields ((ref, tgt, res_key, seg), value) as each pair lands, one run_pair each on *n_workers* processes; a failed pair yields its exception."""
        key = ptr_key.change(resolution=RESOLUTIONS[res_key], segment=segment)
        neurons, seg = neurons_for(cd, key, segment), segment or ALL
        failed = []
        pool = ProcessPoolExecutor(n_workers, mp_context=_mp.get_context('spawn'), initializer=_init_batch_worker,
                                   initargs=(neurons,))
        # a stopped run drops its queued pairs, waiting only for those being fitted
        try:
            futures = {pool.submit(_run_batch_pair, cls, int(r), int(t), opts | cls.pair_options(cd, ptr_key, segment, (int(r), int(t)))): (int(r), int(t)) for r, t in pairs}
            for i, fut in enumerate(as_completed(futures)):
                r, t = futures[fut]
                try:
                    value = cls.value(fut.result())
                except Exception as ex:
                    failed.append((r, t))
                    value = ex
                    if progress is not None:
                        progress(f"{cls.TAG} {ptr_key.session} {r}->{t} failed: {ex}")
                if progress is not None:
                    progress(f"{ptr_key.session} {ptr_key.type_label()} {segment}: {i + 1}/{len(pairs)} pairs"
                             + (f", {len(failed)} failed" if failed else ""))
                yield (r, t, res_key, seg), value
        finally:
            pool.shutdown(cancel_futures=True)


_BATCH_NEURONS = None   # a batch worker's session neurons, sent once rather than with every pair


def _init_batch_worker(neurons):
    global _BATCH_NEURONS
    _BATCH_NEURONS = neurons
    os.environ['OMP_NUM_THREADS'] = '1'   # one core per worker; read when a method first imports its numeric backend


def _run_batch_pair(method: type[PairMethod], ref: int, tgt: int, opts: dict) -> dict:
    return method.run_pair(neurons=_BATCH_NEURONS, ref=ref, tgt=tgt, **opts)


def pair_method_worker(queue, method: type[PairMethod], kwargs: dict):
    """Run one pair of *method* in a separate process (no GIL contention); the result, or the error, goes on *queue*."""
    try:
        queue.put(method.run_pair(**kwargs))
    except Exception as ex:
        queue.put({'error': str(ex)})


def pairs_for(cd, sd, ptr_key, group: str | None) -> list:
    """Screened pairs for *ptr_key*, narrowed to *group* when one is named."""
    valid = cd.ptr[ptr_key].pair_set
    if not group:
        return sorted(valid)
    sess = str(ptr_key.session)
    sd.ensure_groups_loaded_for([sess])
    return sorted(sd.groups.pairs_in_group(group, sess) & valid)


def neurons_for(cd, key, segment: str):
    """Neurons over the segment's active fragments, so a run sees the CCG's own time."""
    src = cd.source_config(key, segment) if segment and segment != 'all' else None
    sliced = cd.nd.sliced_neurons_for(src) if src is not None else None
    return sliced[0] if sliced is not None else cd.nd.neurons_for(key)


def pairs_in_states(cd, sd, ptr_key, states=('sel', 'unsel')) -> list:
    """*ptr_key*'s screened pairs whose selection state is one of *states*: 'sel', 'unsel' (available), 'del'."""
    bucket = sd.get_selection_by_session(ptr_key).selections[ptr_key.ptr()]
    state = lambda p: 'del' if p in bucket.deleted else 'sel' if p in bucket.selected else 'unsel'
    return sorted(p for p in ((int(r), int(t)) for r, t in cd.ptr[ptr_key].pair_set) if p[0] != p[1] and state(p) in states)


def run_resumable(cd, sd, method: type[PairMethod], jobs: list, *, segment: str = 'all', res_key: str = 'lo',
                  chunk: int | None = None, save_every: int = 10, progress=print, since: float = 0.0, **opts) -> int:
    """Run *method* over *jobs* [(ptr_key, pairs)], *chunk* pairs per batch (None: all), skipping pairs stored at or after *since* and saving every *save_every*: rerun to resume."""
    res_key = res_key if method.BY_RESOLUTION else 'lo'
    done = 0
    for ptr_key, pairs in jobs:
        stored = method.fit_store(cd).fits(str(ptr_key.session))
        key_of = lambda p: (int(p[0]), int(p[1]), res_key, segment)
        todo = sorted(p for p in pairs if method.admit(sd, ptr_key, p)
                      and (key_of(p) not in stored or method.stale(stored[key_of(p)], sd, ptr_key, p) or stored[key_of(p)].get('at', 0) < since))
        step = chunk or len(todo) or 1
        for c in range(0, len(todo), step):
            done += run_and_store(cd, sd, method, ptr_key, segment, pairs=todo[c:c + step], res_key=res_key,
                                  save_every=save_every, progress=progress, **opts)
    return done


def run_and_store(cd, sd, method: type[PairMethod], ptr_key, segment: str, *, group: str | None = None,
                  pairs: list | None = None, res_key: str = 'lo', save: bool = True, save_every: int = 0,
                  progress=None, **opts) -> int:
    """Run one batch, putting each pair into the method's fit store as it lands; returns pairs added."""
    pairs = pairs_for(cd, sd, ptr_key, group) if pairs is None else pairs
    store, session = method.fit_store(cd), str(ptr_key.session)
    n = 0
    try:
        for key, value in method.run_batch(cd, sd, ptr_key, segment, pairs, res_key, progress=progress, **opts) if pairs else ():
            if isinstance(value, Exception):
                store.fail(session, key, f'{type(value).__name__}: {value}')
                continue
            store.put(session, key, value)
            n += 1
            if save and save_every and n % save_every == 0:
                store.save(session)
    finally:   # a stopped run keeps what it fitted
        if save and n:
            store.save(session)
    return n
