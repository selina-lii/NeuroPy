"""Spike thinning to a matched rate: a neuron keeps a random subset of its spikes, so CCGs compare at equal rates."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import neuropy.analyses.correlations as correlations
from neuropy.analyses.ms_connectivity import EranConv
from neuropy.core.neurons import Neurons

MODES = ('pre', 'post', 'both')


@dataclass(frozen=True)
class ThinConfig:
    mode: str = 'pre'
    among: tuple = field(default_factory=tuple)   # segments the target rate is the lowest over; empty: the shown segment's family
    burst_ms: float = 0.0   # spikes closer than this are kept or dropped together; 0 thins spikes alone
    draws: int = 10
    seed: int = 0


def thin(train: np.ndarray, keep: int, rng: np.random.Generator, burst_ms: float = 0.0) -> np.ndarray:
    """*keep* of *train*'s spikes at random, in time order; burst units are drawn whole, so the count lands at or just over *keep*."""
    if keep >= len(train):
        return train
    if not burst_ms:
        return train[np.sort(rng.choice(len(train), keep, replace=False))]
    units = np.split(np.arange(len(train)), np.flatnonzero(np.diff(train) * 1e3 >= burst_ms) + 1)
    order = rng.permutation(len(units))
    n = int(np.searchsorted(np.cumsum([len(units[u]) for u in order]), keep)) + 1
    return train[np.sort(np.concatenate([units[u] for u in order[:n]]))]


def family_of(cd, key, segment: str) -> list:
    """The family *segment* belongs to, else the segment alone."""
    return next((m for m in cd.custom_families(cd.available_segments(key)).values() if segment in m), [segment])


def _rates(cd, key, segment: str) -> tuple:
    """Each neuron's spikes, its rate in the segment (spikes per active second), and the segment's active seconds."""
    src = cd.source_config(key.change(resolution='lowres', segment=segment), segment) if segment != 'all' else None
    sliced = cd.nd.sliced_neurons_for(src) if src is not None else None
    neurons, dur = sliced if sliced is not None else (cd.nd.neurons_for(key), None)
    dur = dur or float(neurons.t_stop - neurons.t_start)
    return neurons, np.array([len(t) for t in neurons.spiketrains]) / dur, dur


def thinned_ccgs(cd, sd, key, segment: str, pairs: list, cfg: ThinConfig, res: str) -> tuple:
    """``(ccg, baseline)`` rows, one per pair in *segment*: the sides cfg.mode names thinned to their lowest rate over cfg.among where the pair is on."""
    among = list(cfg.among) or family_of(cd, key, segment)
    rates = {seg: _rates(cd, key, seg)[1] for seg in among}
    on = {seg: sd.on_grid(key, seg) for seg in among}
    neurons, _rate, dur = _rates(cd, key, segment)
    conf = cd.conf.at(res).floored(neurons.sampling_rate)
    sides = {'pre': (0,), 'post': (1,), 'both': (0, 1)}[cfg.mode]
    rows = []
    for ref, tgt in pairs:
        segs = [seg for seg in among if on[seg][ref, tgt]]
        trains = []
        for side, n in enumerate((ref, tgt)):
            train = np.asarray(neurons.spiketrains[n])
            if side in sides and segs:
                rng = np.random.default_rng([cfg.seed, ref, tgt, side])
                train = thin(train, int(round(min(rates[seg][n] for seg in segs) * dur)), rng, cfg.burst_ms)
            trains.append(train)
        two = Neurons(spiketrains=trains, t_start=neurons.t_start, t_stop=neurons.t_stop, neuron_ids=[0, 1], sampling_rate=neurons.sampling_rate)
        rows.append(correlations.spike_correlations(neurons=two, ref_neuron_inds=np.array([0]), neuron_inds=np.array([1]),
                                                    bin_size=conf.bin_size, window_size=conf.duration, use_acceleration=conf.use_acceleration,
                                                    symmetrize=conf.symmetrize_ccg, one_to_many=True)[0, 0])
    ccg = np.asarray(rows, dtype=float)
    _p, null, _q = EranConv._conv(ccg[None, :, None], W=conf.conv_window / conf.bin_size, wintype="gauss", hollow_frac=None)
    return ccg, np.asarray(null)[0, :, 0]
