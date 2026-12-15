"""Jitter on the shared pair-job queue."""
from __future__ import annotations

from neuropy.analyses.jitter_batch import JitterMethod
from neuropy.ui.pair_jobs import PairJobKind


class JitterManager(PairJobKind):
    METHOD = JitterMethod

    def worker_kwargs(self, task, ccg_data) -> dict:
        # no CCG-derived edge times; window bounds ride on the task
        return dict(key=self.nav.key, neurons=self.neurons_for_task(task), ccg_data=ccg_data, edge_times=None,
                    ref=task.ref, tgt=task.tgt, njitter=task.opts['njitter'], bin_size_eff=task.bin_size_eff,
                    ccg_conf=self.cd.conf, segment=None if task.seg_arg is None else ccg_data.segment_index(task.seg_arg), t0=task.t0, t1=task.t1)
