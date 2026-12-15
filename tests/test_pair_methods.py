"""Pair methods on synthetic trains: the parallel batch, the results store."""
from __future__ import annotations

import types

import numpy as np

from neuropy.analyses.ms_connectivity import CCGDataset
from neuropy.analyses.pair_methods import PairMethod, run_and_store
from neuropy.core import Neurons

FS = 30000


def synthetic_neurons(T=120.0, seed=0) -> tuple:
    """Neuron 1 fires 1.8 ms after a tenth of neuron 0's spikes; neuron 2 is independent."""
    rng = np.random.default_rng(seed)
    ref = np.sort(rng.uniform(0, T, int(10 * T)))
    drive = ref[rng.random(len(ref)) < 0.1] + 0.0018
    tgt = np.sort(np.r_[drive, rng.uniform(0, T, int(15 * T))])
    other = np.sort(rng.uniform(0, T, int(15 * T)))
    return Neurons([ref, tgt, other], t_stop=T + 1, sampling_rate=FS, neuron_ids=[0, 1, 2]), len(drive)


def stand_in_cd(neurons, tmp_path):
    """Just what run_and_store reads and writes, on a temporary save path."""
    cd = types.SimpleNamespace(save_path=str(tmp_path), pair_results={}, nd=types.SimpleNamespace(neurons_for=lambda k: neurons))
    for name in ('pair_results_path', '_read_pair_results', 'save_pair_results', 'load_pair_results'):
        setattr(cd, name, getattr(CCGDataset, name).__get__(cd))
    cd.segment_index = lambda key, segment: 0
    cd.source_config = lambda key, segment: None
    return cd


class Flaky(PairMethod):
    """Fails on one pair, so a batch must keep the others."""
    TAG = 'flaky'
    LABEL = 'Flaky'

    @staticmethod
    def run_pair(*, neurons, ref, tgt):
        if tgt == 2:
            raise ValueError('no fit')
        return {'ref': ref, 'tgt': tgt, 'n': len(neurons.spiketrains[ref])}

    @staticmethod
    def value(result):
        return result['n']


def test_parallel_batch_keeps_good_pairs_and_stores_them(tmp_path):
    neurons, _ = synthetic_neurons(T=10.0)
    cd = stand_in_cd(neurons, tmp_path)
    ptr_key = types.SimpleNamespace(session='synth', type_label=lambda: 'synth', nd=lambda: 'synth',
                                    change=lambda **kw: ptr_key)
    messages = []
    n = run_and_store(cd, None, Flaky, ptr_key, 'all', pairs=[(0, 1), (0, 2), (1, 0)], progress=messages.append,
                      n_workers=2)
    assert n == 2 and any('failed' in m for m in messages)
    assert set(cd.pair_results['flaky']['synth']) == {(0, 1, 'lo', None), (1, 0, 'lo', None)}


def test_results_store_round_trips_both_formats(tmp_path):
    neurons, _ = synthetic_neurons(T=10.0)
    cd = stand_in_cd(neurons, tmp_path)
    nd = 'sess_X'
    cd.pair_results = {'inference': {nd: {(3, 4, 'lo', None): {'estimate': 7.0, 'interval': (1.0, 9.0)}}},
                       'jitter': {nd: {(3, 4, 'hi', 'sd01'): (np.ones(5), 0.01, None, None, None, None)}}}
    for tag in ('inference', 'jitter'):
        cd.save_pair_results(tag)
    back = stand_in_cd(neurons, tmp_path)
    assert back.load_pair_results('inference') == 1 and back.load_pair_results('jitter') == 1
    (key,) = back.pair_results['inference']
    assert back.pair_results['inference'][key][(3, 4, 'lo', None)]['estimate'] == 7.0
    assert np.allclose(back.pair_results['jitter'][key][(3, 4, 'hi', 'sd01')][0], np.ones(5))