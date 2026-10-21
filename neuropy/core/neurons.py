import numpy as np
import pandas as pd
from ..utils.mathutil import gaussian_kernel1D
import scipy.signal as sg
from .datawriter import DataWriter
from . import Epoch
from .. import core
from copy import deepcopy
from joblib import Parallel, delayed
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from typing import Self, Union
from neuropy.core.intervals import IntervalOp


NO_TAG = 'none'   # in the labelling, but unlabelled; absent from it entirely is None


def is_labelled(label) -> bool:
    """True when a stored tag label actually tags its neuron."""
    return label is not None and label is not False and label != NO_TAG


class Neurons(DataWriter):
    """Class to hold a group of spiketrains and their labels, ids etc."""

    # TODO: Contemplate adding implicit support for noisy_epochs, such that firing_rate, get_binned_spiketrains, get_mua etc. deletes/ignores these time points for more accurate estimations

    def __init__(
        self,
        spiketrains: np.ndarray,
        t_stop,
        t_start=0.0,
        sampling_rate=1,
        neuron_ids=None,
        neuron_type=None,
        waveforms=None,
        waveforms_amplitude=None,
        peak_channels=None,
        clu_q=None,
        shank_ids=None,
        metadata=None,
        tags=None,
        tag_values=None,
    ) -> None:
        """Initializes the Neurons instance

        Parameters
        ----------
        spiketrains : np.array/list of numpy arrays
            each array contains spiketimes in seconds, 5 arrays for 5 neurons
        t_stop : float
            time when the recording was stopped
        t_start : float, optional
            start time for the recording/spike trains, by default 0.0
        sampling_rate : int, optional
            at what sampling rate the spike times were recorded, by default 1
        neuron_ids : array, optional
            id for each spiketrain/neuron, by default None
        neuron_type : array of strings, optional
            what neuron type, by default None
        waveforms : (n_neurons x n_channels x n_timepoints), optional
            waveshape for each neuron, by default None
        waveforms_amplitude : list/array of arrays, optional
            the number of arrays should match spiketrains, each value gives scaling factor used for template waveform to extract that spike, by default None
        peak_channels : array, optional
            peak channel for waveform, by default None
        shank_ids : array of int, optional
            which shank of the probe each spiketrain was recorded from, by default None
        tags : dict, optional
            name -> per-neuron label array, aligned to neuron_ids, by default None
        metadata : dict, optional
            any additional metadata, by default None
        """
        super().__init__(metadata=metadata)

        self.spiketrains = np.array(spiketrains, dtype="object")
        #TODO keep the list structure when spiketrain lengths happen to be the same
        if len(self.spiketrains.shape)==2:
            result = np.empty(self.spiketrains.shape[0], dtype="object")
            result[:] = [np.asarray(self.spiketrains[i],dtype=float) for i in range(self.spiketrains.shape[0])]
            self.spiketrains=result
        if neuron_ids is None:
            self.neuron_ids = np.arange(len(self.spiketrains))
        else:
            self.neuron_ids = neuron_ids

        if waveforms is not None:
            assert (
                waveforms.shape[0] == self.n_neurons
            ), "Waveforms first dimension should match number of neurons"

        if waveforms_amplitude is not None:
            assert len(waveforms_amplitude) == len(
                self.spiketrains
            ), "length should match"
            self.waveforms_amplitude = waveforms_amplitude
        else:
            self.waveforms_amplitude = None

        self.waveforms = waveforms
        self.shank_ids = shank_ids
        self.neuron_type = neuron_type
        self.peak_channels = peak_channels
        self._sampling_rate = sampling_rate
        self.t_start = t_start
        self.t_stop = t_stop
        self.clu_q = clu_q
        self.tags = dict(tags) if tags else {}
        self.tag_values = dict(tag_values) if tag_values else {}

    @staticmethod
    def load(file):
        """Loads a previously saved Neurons class from an .npy file"""
        neurons_dict = DataWriter.from_file(file)

        return Neurons.from_dict(neurons_dict)

    def __getitem__(self, i):
        # copy object
        spiketrains = self.spiketrains[i]
        if self.neuron_type is not None:
            neuron_type = self.neuron_type[i]
        else:
            neuron_type = self.neuron_type

        if self.waveforms is not None:
            waveforms = self.waveforms[i]
        else:
            waveforms = self.waveforms

        if self.waveforms_amplitude is not None:
            waveforms_amplitude = self.waveforms_amplitude[i]
        else:
            waveforms_amplitude = self.waveforms_amplitude

        if self.peak_channels is not None:
            peak_channels = self.peak_channels[i]
        else:
            peak_channels = self.peak_channels

        if self.shank_ids is not None:
            shank_ids = self.shank_ids[i]
        else:
            shank_ids = self.shank_ids

        return Neurons(
            spiketrains=spiketrains,
            t_start=self.t_start,
            t_stop=self.t_stop,
            sampling_rate=self.sampling_rate,
            neuron_ids=self.neuron_ids[i],
            neuron_type=neuron_type,
            waveforms=waveforms,
            waveforms_amplitude=waveforms_amplitude,
            peak_channels=peak_channels,
            shank_ids=shank_ids,
            metadata=self.metadata and {k: (v[i] if k != 'intervals' and isinstance(v, np.ndarray) and len(v) == self.n_neurons else v)
                                        for k, v in self.metadata.items()},   # intervals are the session's, not a neuron's
            tags={name: labels[i] for name, labels in self.tags.items()},
            tag_values={name: vals[i] for name, vals in self.tag_values.items()},
        )

    @property
    def tag_names(self) -> list:
        """Every tag name carried by these neurons."""
        return list(self.tags.keys())

    def tagged(self, name: str) -> np.ndarray:
        """Boolean mask of neurons labelled under *name*; None and NO_TAG both read False."""
        if name not in self.tags:
            raise ValueError(f"no such tag: {name!r}; have {self.tag_names}")
        return np.array([is_labelled(lab) for lab in self.tags[name]])

    def by_tag(self, name: str, label=None) -> Self:
        """Neurons whose *name* label is non-null, or equal to *label* when given."""
        if name not in self.tags:
            raise ValueError(f"no such tag: {name!r}; have {self.tag_names}")
        if label is None:
            keep = self.tagged(name)
        else:
            keep = np.array([lab == label for lab in self.tags[name]])
        return self[np.flatnonzero(keep)]

    def add_metadata(self,data:dict):
        if self.metadata is None:
            self.metadata=data
        else:
            self.metadata.update(data)

    def merge(self, neurons: Self):
        """
        Combine another Neurons object with self
        Doesn't sort cell ids.
        """
        def _safe_merge(list1, list2):
            if list1 is None and list2 is None:
                return None
            if list2 is None:
                list2=[None]*neurons.n_neurons
            if list1 is None:
                list1=[None]*self.n_neurons
            return np.concatenate([list1,list2])

        def _safe_merge3d(list1, list2,):
            """
            Always returns (N1+N2, x, y) array, filling None with NaN
            """
            if list1 is None and list2 is None:
                return None
            # follow the present side's own shape: a mean waveform is 1-D, per-channel is 2-D
            if list2 is None:
                list2 = np.full((neurons.n_neurons, *np.asarray(list1[0]).shape), np.nan)
            if list1 is None:
                list1 = np.full((self.n_neurons, *np.asarray(list2[0]).shape), np.nan)
            return np.concatenate([list1,list2])
        
        # SL: Make sure the two groups being merged are aligned. Are there better conditions?
        assert self.t_start==neurons.t_start
        assert self.t_stop==neurons.t_stop
        self.spiketrains = _safe_merge(self.spiketrains,neurons.spiketrains)
        self.neuron_ids = _safe_merge(self.neuron_ids,neurons.neuron_ids)
        self.neuron_type = _safe_merge(self.neuron_type,neurons.neuron_type)
        self.waveforms = _safe_merge3d(self.waveforms,neurons.waveforms)
        self.waveforms_amplitude = _safe_merge(self.waveforms_amplitude,neurons.waveforms_amplitude)
        self.peak_channels = _safe_merge(self.peak_channels,neurons.peak_channels)
        self.clu_q = _safe_merge(self.clu_q,neurons.clu_q)
        self.shank_ids = _safe_merge(self.shank_ids,neurons.shank_ids)
        #TODO metadata

    @property
    def spiketrains(self):
        return self._spiketrains
    
    @spiketrains.setter
    def spiketrains(self,v):
        self._spiketrains=v
        self._n_spikes=np.asarray([len(_) for _ in self._spiketrains]) # reduce overhead of counting spiketrain lengths

    @property
    def t_start(self):
        return self._t_start

    @t_start.setter
    def t_start(self,v):
        self._t_start = v
        if np.isin('intervals',list(self.metadata.keys())):
            self.metadata['intervals']=self._clip_intervals(self.metadata['intervals'],t_start=v)

    @property
    def t_stop(self):
        return self._t_stop
    
    @t_stop.setter
    def t_stop(self,v):
        self._t_stop = v
        if np.isin('intervals',list(self.metadata.keys())):
            self.metadata['intervals']=self._clip_intervals(self.metadata['intervals'],t_stop=v)

    @property
    def sampling_rate(self):
        return self._sampling_rate

    @property
    def n_neurons(self):
        return self.spiketrains.shape[0]

    def __repr__(self) -> str:
        try:
            neuron_types = np.unique(self.neuron_type)
        except TypeError:
            neuron_types = "Error importing - check inputs"
        return f"{self.__class__.__name__}\n n_neurons: {self.n_neurons}\n t_start: {self.t_start}\n t_stop: {self.t_stop}\n neuron_type: {neuron_types}"

    def time_slice(self, t_start=None, t_stop=None, zero_spike_times=False):
        """
        Time sclicing of the neuron

        zero_spike_times = True will subtract t_start from all spike times
        Default t_start and t_stop are neuron's own attributes
        """
        t_start, t_stop = super()._time_slice_params(t_start, t_stop)
        neurons = deepcopy(self)
        if zero_spike_times:
            spiketrains = [t[(t >= t_start) & (t <= t_stop)] - t_start for t in neurons.spiketrains]
            t_stop = t_stop - t_start
            t_start = 0
        else:
            spiketrains = [t[(t >= t_start) & (t <= t_stop)] for t in neurons.spiketrains]

        if np.isin('intervals',list(neurons.metadata.keys())):
            iv = neurons.metadata["intervals"]
            iv = iv[(iv[:,1]>=t_start)&(iv[:,0]<=t_stop)]
            neurons.metadata["intervals"] = iv - (t_start if zero_spike_times else 0)

        return Neurons(
            spiketrains=spiketrains,
            t_stop=t_stop,
            t_start=t_start,
            sampling_rate=neurons.sampling_rate,
            neuron_ids=neurons.neuron_ids,
            neuron_type=neurons.neuron_type,
            waveforms=neurons.waveforms,
            waveforms_amplitude=neurons.waveforms_amplitude,
            peak_channels=neurons.peak_channels,
            shank_ids=neurons.shank_ids,
            clu_q=neurons.clu_q,
            metadata=neurons.metadata,
        )

    def zero_spike_times(self):
        t_start, t_stop = super()._time_slice_params()
        neurons = deepcopy(self)
        spiketrains = [t - t_start for t in neurons.spiketrains]
        if np.isin('intervals',list(neurons.metadata.keys())):
            neurons.metadata['intervals']=neurons.metadata['intervals']-t_start
        t_stop = t_stop - t_start
        t_start = 0

        return Neurons(
            spiketrains=spiketrains,
            t_stop=t_stop,
            t_start=t_start,
            sampling_rate=neurons.sampling_rate,
            neuron_ids=neurons.neuron_ids,
            neuron_type=neurons.neuron_type,
            waveforms=neurons.waveforms,
            waveforms_amplitude=neurons.waveforms_amplitude,
            peak_channels=neurons.peak_channels,
            shank_ids=neurons.shank_ids,
            clu_q=neurons.clu_q,
            metadata=neurons.metadata,
        )
    
    def _edges_time_split(self, n_segments=1, t_start=None, t_stop=None):
        t_start, t_stop = super()._time_slice_params(t_start, t_stop)
        return IntervalOp.split_n(t_start, t_stop, n_segments)

    def _edges_time_window(self, stride=None, seg_len=None, keep_incomplete=False, t_start=None, t_stop=None):
        t_start, t_stop = super()._time_slice_params(t_start, t_stop)
        return IntervalOp.sliding_windows(t_start, t_stop, stride, seg_len, keep_incomplete)

    def _edges_spikecount(self, i, n=1000, discard_tail=False):
        """
        Returns bin starts to slice spiketrain so that each bin has k spikes for neuron i
        e.g. t_starts[i] are the starting timepoints of slices where neuron i always has X spikes in each segment
        TODO for CCG binned by number of presynaptic spikes
        i: index of the neuron whose spiketrain is used to divide time bins
        """
        spkt = self.spiketrains[i]
        N=spkt.shape[0]
        edges = np.array([[spkt[i],spkt[min(i+n,N-1)]] for i in range(0, N, n)])
        seg_starts, seg_stops = edges[:,0], edges[:,1]
        if discard_tail: 
            return seg_starts[:-1], seg_stops[:-1] 
        return seg_starts, seg_stops
    
    def time_split(self, n_segments=1, zero_spike_times=False):
        """
        Divide spiketrains into N equal-lengthed time segments
        """
        neurons=deepcopy(self) # NOTE there's not really a way to create views without deep coping data, since each spiketrain has a different length
        return [neurons.time_slice(s,e,zero_spike_times=zero_spike_times) for s,e in self._edges_time_split(n_segments)]

    def time_windows(self, stride=None, seg_len=None, keep_incomplete=False, zero_spike_times=False):
        """
        Divide spiketrains into time segments using a sliding window.
        (equal length, except the last segment can be short)

        stride is in seconds, e.g. 5min will be 5*60 = 300
        """
        neurons=deepcopy(self) # NOTE there's not really a way to create views without deep coping data, since each spiketrain has a different length
        return [neurons.time_slice(s,e,zero_spike_times=zero_spike_times) for s,e in self._edges_time_window(stride, seg_len, keep_incomplete)]

    def spikecount_split(self, i, neuron_inds=None, n=1000, discard_tail=False, zero_spike_times=False):
        """
        Each split has an equal amount of presynaptic spikes = k
        **
            with neuron[i] as the presynaptic reference.
        **
        """
        neurons=deepcopy(self) # NOTE there's not really a way to create views without deep coping data, since each spiketrain has a different length
        if neuron_inds is not None: neurons = neurons.neuron_slice(neuron_inds)
        edges = self._edges_spikecount(i=i,n=n,discard_tail=discard_tail)
        splits = [neurons.time_slice(s,e,zero_spike_times=zero_spike_times) for s,e in edges]
        return splits

    def _clip_intervals(self, intervals, t_start=None, t_stop=None):
        clipped = IntervalOp.clip([(r[0], r[1]) for r in intervals], t_start, t_stop)
        return np.array(clipped) if clipped else np.empty((0, 2))

    def time_multislices(self, t_starts, t_stops):
        """Erase spikes outside any [t_start, t_stop] interval and tighten bounds."""
        intervals = IntervalOp.merge(zip(t_starts, t_stops))
        t_start, t_stop = super()._time_slice_params(
            max(t_starts[0], self.t_start),
            min(self.t_stop, t_stops[-1])
        )
        neurons = deepcopy(self)
        neurons.spiketrains = np.asarray(
            [IntervalOp.mask_spikes(spks, intervals) for spks in neurons.spiketrains],
            dtype='object')
        neurons.t_stop = t_stop
        neurons.t_start = t_start
        neurons.metadata = {'intervals': np.array(intervals)}
        return neurons
    
    def neuron_slice(self, neuron_inds=None, neuron_ids=None):
        neurons = deepcopy(self)

        if neuron_inds is not None and neuron_ids is not None:
            raise ValueError("Specify either neuron_inds or neuron_ids, but not both.")

        # Handle selection of neuron indices
        if neuron_inds is not None:
            if isinstance(neuron_inds, int):
                neuron_inds = [neuron_inds]

            # Find the positional indices directly from the numpy array
            positions = np.array(neuron_inds)  # Use provided indices directly

        # Handle selection by neuron IDs
        elif neuron_ids is not None:
            if isinstance(neuron_ids, int):
                neuron_ids = [neuron_ids]

            # Find the positions corresponding to the given neuron IDs
            positions = np.where(np.isin(neurons.neuron_ids, neuron_ids))[0]
            if len(positions) == 0:
                raise ValueError(f"No neurons found for given neuron_ids: {neuron_ids}")

        else:
            raise ValueError("Must specify either neuron_inds or neuron_ids.")

        # Extract data using the found positions
        #TODO this is built on the assumption that all positions either have values in field or don't
        spiketrains = neurons.spiketrains[positions]
        neuron_type = None if neurons.neuron_type is None else neurons.neuron_type[positions]
        waveforms = None if neurons.waveforms is None else neurons.waveforms[positions]
        waveforms_amplitude = None if neurons.waveforms_amplitude is None else neurons.waveforms_amplitude[positions]
        peak_channels = None if neurons.peak_channels is None else neurons.peak_channels[positions]
        shank_ids = None if neurons.shank_ids is None else neurons.shank_ids[positions]
        clu_q = None if neurons.clu_q is None else neurons.clu_q[positions]

        # Ensure neuron_ids remains a NumPy array and retains its original values
        sliced_neuron_ids = np.array(neurons.neuron_ids)[positions]

        # Create and return the new Neurons object
        return Neurons(
            spiketrains=spiketrains,
            t_stop=neurons.t_stop,
            t_start=neurons.t_start,
            sampling_rate=neurons.sampling_rate,
            neuron_ids=sliced_neuron_ids,  # Now a NumPy array
            neuron_type=neuron_type,  # Still an np.ndarray
            waveforms=waveforms,
            waveforms_amplitude=waveforms_amplitude,
            peak_channels=peak_channels,
            clu_q=clu_q,
            shank_ids=shank_ids,
            metadata=neurons.metadata
        )

    def behav_slice(self, behav_times:Epoch, 
                    labels: Union[list[str], str]=None,
                    discard = False,
                    min_dur=0,
                    ):
        """
        Return neurons with only spikes during specified behavioral or brain states
        (for example, sleep/wake)

        If no labels are provided, all epochs are kept by start/stop times

        b_times: Epoch
            An epeoch object that specifies what brain states happened at when
        label: name of the brainstates
            Usually from ["QW","AW","REM","NREM"].
        min_dur: minimum duration threshold in seconds
        return_t: if true, return original timestamps of slice t_start and t_end
        """
        if not behav_times.has_labels: # no labels
            if discard: behav_times = behav_times.invert_time()
            # If no labels are provided, this function just cuts neurons by intervals in b_times 
        else:
            if discard: labels = list(set(behav_times.get_unique_labels()) - set(labels))
            behav_times = behav_times.label_slice(labels)
        
        behav_times = behav_times.duration_slice(min_dur=min_dur)

        return self.time_multislices(t_starts=behav_times.starts,
                                    t_stops=behav_times.stops,)

    def burst_slice(self,k:int=1,threshold=1e-4):
        """
        k: keep the first k spike in a burst
        """
        def limit_cluster(arr, threshold, k):
            arr = np.sort(np.asarray(arr))
            keep = [arr[0]]
            cluster = [arr[0]]
            for x in arr[1:]:
                if x - cluster[-1] <= threshold:
                    cluster.append(x)
                    if len(cluster) <= k:
                        keep.append(x)
                else:
                    cluster = [x]
                    keep.append(x)
            return np.array(keep)
        neurons = deepcopy(self)
        neurons.spiketrains = [limit_cluster(st,threshold,k) for st in self.spiketrains]
        return neurons # TODO burst criteria TODO untested

    def isi_slice(self,threshold=0):
        # TODO untested
        """Remove as few spikes as possible to achieve minimum ISI"""
        def minimal_removal(x, threshold):
            mask = np.zeros_like(x, dtype=bool)
            mask[0] = True
            last = x[0]
            for i, _ in enumerate(np.diff(x), 1):
                if x[i] - last > threshold:
                    mask[i] = True
                    last = x[i]
            return x[mask]
        neurons = deepcopy(self)
        neurons.spiketrains = [minimal_removal(st,threshold) for st in self.spiketrains]
        return neurons

    def concatenate(self, neurons_to_add, index_to_add=0):
        """Add two neuron spike trains together. Adds 'index_to_add' to neuron_ids, shank_ids, and peak_channels
        to help differentiate different sessions (e.g. index_to_add=100 will make the cluster_ids from
        neurons_to_add be 101, 102, 103... """
        t_start = np.min((self.t_start, neurons_to_add.t_start))
        t_stop = np.max((self.t_stop, neurons_to_add.t_stop))

        # Check to make sure everything is compatible
        assert self.sampling_rate == neurons_to_add.sampling_rate
        feature_dict = {}
        for feature in ["spiketrains", "neuron_ids", "neuron_type", "waveforms",
                        "peak_channels", "shank_ids"]:
            print(f"{feature} with kind={getattr(self, feature).dtype.kind}")
            # try:
            if feature in ["spiketrains", "neuron_type", "waveforms"]:
                feature_dict[feature] = np.concatenate((getattr(self, feature),
                                                        getattr(neurons_to_add, feature)),
                                                        axis=0)
            else:  # only add to id related fields

                feature_dict[feature] = np.concatenate((getattr(self, feature),
                                                        getattr(neurons_to_add, feature) + index_to_add),
                                                       axis=0)
            # except:
            #     print(f"Error concatenating {feature}. Set to None")
            #     feature_dict[feature] = None

        return Neurons(spiketrains=feature_dict["spiketrains"],
                       t_start=t_start,
                       t_stop=t_stop,
                       sampling_rate=self.sampling_rate,
                       neuron_ids=feature_dict["neuron_ids"],
                       neuron_type=feature_dict["neuron_type"],
                       waveforms=feature_dict["waveforms"],
                       # waveforms_amplitude=feature_dict["waveforms_amplitude"],
                       peak_channels=feature_dict["peak_channels"],
                       shank_ids=feature_dict["shank_ids"])

    def get_neuron_type(self, neuron_type):
        if isinstance(neuron_type, str):
            indices = self.neuron_type == neuron_type
        if isinstance(neuron_type, list):
            indices = np.any(
                np.vstack([ntype == self.neuron_type for ntype in neuron_type]), axis=0
            )
        indices = np.flatnonzero(np.array(indices))
        return self[indices]

    def _check_integrity(self):
        n_neurons = self.n_neurons
        assert all(
            len(arr) == n_neurons
            for arr in [
                self.shankid,
                self.labels,
                self.ids,
                self.waveforms,
                self.instfiring,
            ]
        )

    def __str__(self) -> str:
        return f"# neurons = {self.n_neurons}"

    def __len__(self):
        return self.n_neurons

    def get_all_spikes(self):
        return np.concatenate(self.spiketrains).astype("float")

    @property
    def n_spikes(self):
        "number of spikes within each spiketrain"
        return self._n_spikes
    
    @property
    def firing_rate(self):
        # TODO right now it's always effective frate, if imaging time is segmented
        return self.n_spikes / self.effective_time
    
    @property
    def total_time(self):
        return self.t_stop - self.t_start
    
    @property
    def effective_time(self):
        # TODO temporary
        if np.isin('intervals',list(self.metadata.keys())):
            intervals = self.metadata['intervals']
            total_time=np.sum(intervals[:,1]-intervals[:,0])
            return total_time
        else:
            return self.total_time
    
    @property
    def total_time_hours(self):
        return self.total_time/3600
    
    @property
    def effective_time_hours(self):
        return self.effective_time/3600

    def get_above_firing_rate(self, thresh: float):
        """Return neurons which have firing rate above thresh"""
        indices = self.firing_rate > thresh
        return self[indices]

    def get_by_id(self, ids):
        """Returns neurons object with neuron_ids equal to ids"""
        # indices = np.isin(self.neuron_ids, ids, assume_unique=True)
        indices = np.array([np.where(self.neuron_ids == _)[0][0] for _ in ids])
        return self[indices]

    def id2ind(self, v):
        """Receives indices from neuron ids
        Fits any array shape
        TODO untested"""
        lookup = {nid: i for i, nid in enumerate(self.neuron_ids)}
        f = np.vectorize(lambda x: lookup[x])
        return f(v)

    def ind2id(self, indices):
        """Return neuron id from indices
        Fits any array shape"""
        f = np.vectorize(lambda i: self.neuron_ids[i])
        return f(indices)

    def to_dataframe(self):
        """Generates a pandas dataframe with some descriptions about the neurons"""
        print("Number of neurons:", self.n_neurons)
        return pd.DataFrame(
            dict(
                neuron_type=self.neuron_type,
                neuron_id = self.neuron_ids,
                nspikes=self.n_spikes,
                mean_frate=self.firing_rate,
            )
        )

    def get_low_isi(self, high_thres=2e-3):
        """Return count of super short spike intervals

        Parameters
        ----------

        Returns
        -------
        """
        return [np.count_nonzero(np.diff(spktrn)<high_thres) for spktrn in self.spiketrains]

    def get_waveform_similarity(self):
        waveforms = np.reshape(self.waveforms, (self.n_neurons, -1)).astype(float)
        similarity = np.corrcoef(waveforms)
        np.fill_diagonal(similarity, 0)
        return similarity

    def binned_counts(self, index: int, bin_size=0.25):
        """One neuron's spike counts and bin start times; binning every train to plot one is waste."""
        n_bins = np.floor((self.t_stop - self.t_start) / bin_size)
        edges = np.arange(n_bins + 1) * bin_size + self.t_start
        counts = np.histogram(self.spiketrains[index], bins=edges)[0].astype(float)
        return counts, edges[:-1]

    def get_binned_spiketrains(self, bin_size=0.25, ignore_epochs: Epoch = None):
        """Get binned spike counts

        Parameters
        ----------
        bin_size : float, optional
            bin size in seconds, by default 0.25

        Returns
        -------
        neuropy.core.BinnedSpiketrains

        """
        duration = self.t_stop - self.t_start
        n_bins = np.floor(duration / bin_size)
        # bins = np.arange(self.t_start, self.t_stop + bin_size, bin_size)
        bins = np.arange(n_bins + 1) * bin_size + self.t_start
        spike_counts = np.asarray(
            [np.histogram(_, bins=bins)[0] for _ in self.spiketrains]
        ).astype("float")
        if ignore_epochs is not None:
            ignore_bins = ignore_epochs.flatten()
            ignore_indices = np.digitize(bins[:-1], ignore_bins) % 2 == 1
            spike_counts[:, ignore_indices] = np.nan

        return BinnedSpiketrain(
            spike_counts,
            t_start=self.t_start,
            bin_size=bin_size,
            neuron_ids=self.neuron_ids,
            peak_channels=self.peak_channels,
            shank_ids=self.shank_ids,
        )

    def get_mua(self, bin_size=0.001):
        """Get mua between two time points

        Parameters
        ----------
        bin_size : float, optional
            [description], by default 0.001

        Returns
        -------
        MUA object
            [description]
        """

        spks = self.get_all_spikes()
        bins = np.arange(self.t_start, self.t_stop, bin_size)
        # spike_counts = np.histogram(all_spikes, bins=bins)[0] # super slow
        counts = stats.binned_statistic(spks, spks, bins=bins, statistic="count")[0]
        return Mua(counts.astype("int"), t_start=self.t_start, bin_size=bin_size)

    def get_psth(self, t: np.array, bin_size: float, n_bins: int, n_jobs=1):
        """Get peristimulus time histograms with respect to timepoints

        Parameters
        ----------
        t : np.array
            timepoints around which psths are computed, in seconds
        bin_size : float
            binsize in seconds
        n_bins : int
            number of bins before/after the timepoints, total number of bins= 2*n_bins
        n_jobs : int, optional
            number of cpus to speed up calculations, by default 1

        Returns
        -------
        psths: shape(n_neurons, 2*n_bins, len(t))
            number of spikes for each neuron around each timepoint
        """
        n_bins_around = 2 * n_bins
        n_t = len(t)
        bins = np.linspace(-n_bins, n_bins, n_bins_around + 1) * bin_size
        t_bins = np.tile(bins, len(t)) + np.repeat(t, n_bins_around + 1)

        def get_counts(spiketimes):
            indx_right = np.searchsorted(spiketimes, t_bins[:-1], side="right")
            indx_left = np.searchsorted(spiketimes, t_bins[1:], side="left")
            # count the number of spikes and skip time bins that represent bins between adjacent time points
            counts_in_bins = np.delete(
                indx_left - indx_right,
                np.arange(n_bins_around, indx_left.size, n_bins_around + 1),
            )
            return counts_in_bins.reshape(1, n_bins_around, n_t)

        psths = Parallel(n_jobs=n_jobs)(
            delayed(get_counts)(_) for _ in self.spiketrains
        )

        return np.vstack(psths)

    def get_neurons_in_epochs(self, epochs: Epoch):
        """Remove spikes that lie outside of given epochs and return a new Neurons object with t_start and t_stop changed to start of first epoch and stop of last epoch.

        Parameters
        ----------
        epochs : Epoch
            epochs defining starts and stops
        """
        assert epochs.is_overlapping == False, "epochs should be non-overlapping"
        spktrns = self.spiketrains
        epochs_bins = epochs.flatten()

        new_spktrns = []
        for spktrn in spktrns:
            bin_loc = np.digitize(spktrn, epochs_bins)
            new_spktrns.append(spktrn[bin_loc % 2 == 1])

        new_spktrns = np.array(new_spktrns, dtype="object")

        return Neurons(
            spiketrains=new_spktrns,
            t_start=epochs.starts[0],
            t_stop=epochs.stops[-1],
            sampling_rate=self.sampling_rate,
            neuron_ids=self.neuron_ids,
            neuron_type=self.neuron_type,
            waveforms=self.waveforms,
            peak_channels=self.peak_channels,
            shank_ids=self.shank_ids,
        )

    def get_modulation_in_epochs(self, epochs: Epoch, n_bins):
        """Total number of across all epochs where each epoch is divided into equal number of bins

        Parameters
        ----------
        epochs : Epoch
            epochs for calculation
        n_bins : int
            number of bins to divide each epoch

        Returns
        -------
        2d array: n_neurons x n_bins
            total number of spikes within each bin across all epochs
        """
        assert epochs.is_overlapping == False, "epochs should be non-overlapping"
        assert isinstance(n_bins, int), "n_bins can only be integer"
        starts = epochs.starts.reshape(-1, 1)
        bin_size = (epochs.durations / n_bins).reshape(-1, 1)

        # create 2D-array (n_epochs x n_bins+1) with bin_size spacing along columns
        bins = np.arange(n_bins + 1) * bin_size

        epoch_bins = (starts + bins).flatten()

        # calculate spikes on flattened epochs and delete bins which represent spike counts between (not within) epochs and then sums across all epochs for each bin
        counts = [
            np.delete(
                np.histogram(_, epoch_bins)[0],
                np.arange(n_bins, epoch_bins.size, n_bins + 1)[:-1],
            )
            .reshape(-1, n_bins)
            .sum(axis=0)
            for _ in self.spiketrains
        ]

        return np.asarray(counts)

    def get_spikes_in_epochs(
        self, epochs: Epoch, bin_size=0.01, slideby=None, sigma=None
    ):
        """A list of 2D arrays containing spike counts

        Parameters
        ----------
        epochs : Epoch
            start and stop times of epochs
        bin_size : float, optional
            bin size to be used to within each epoch, by default 0.01
        slideby : [type], optional
            if spike counts should have sliding window, by default None
        sigma: float, optional
            standard deviation for gaussian kernel used for smoothing in seconds, by default None

        Returns
        -------
        spkcount, nbins
            list of arrays, number of bins within each epoch
        """
        spkcount = []
        nbins = np.zeros(epochs.n_epochs, dtype="int")

        # ----- little faster but requires epochs to be non-overlapping ------

        if (~epochs.is_overlapping) and (slideby is None):
            bins_epochs = []
            for i, epoch in enumerate(epochs.to_dataframe().itertuples()):
                bins = np.arange(epoch.start, epoch.stop, bin_size)
                nbins[i] = len(bins) - 1
                bins_epochs.extend(bins)
            spkcount = np.asarray(
                [np.histogram(_, bins=bins_epochs)[0] for _ in self.spiketrains]
            )

            # deleting unwanted columns that represent time between events
            cumsum_nbins = np.cumsum(nbins)
            del_columns = cumsum_nbins[:-1] + np.arange(len(cumsum_nbins) - 1)
            spkcount = np.delete(spkcount, del_columns.astype(int), axis=1)
            spkcount = np.hsplit(spkcount, cumsum_nbins[:-1])

        else:
            if slideby is None:
                slideby = bin_size
            for i, epoch in enumerate(epochs.to_dataframe().itertuples()):
                # first dividing in 1ms
                bins = np.arange(epoch.start, epoch.stop, 0.001)
                spkcount_ = np.asarray(
                    [np.histogram(_, bins=bins)[0] for _ in self.spiketrains]
                )

                # if signficant portion at end of epoch is not included then append zeros
                # if (frac := epoch.duration / bin_size % 1) > 0.7:
                #     extra_columns = int(100 * (1 - frac))
                #     spkcount_ = np.hstack(
                #         (spkcount_, np.zeros((neurons.n_neurons, extra_columns)))
                #     )

                slide_view = np.lib.stride_tricks.sliding_window_view(
                    spkcount_, int(bin_size * 1000), axis=1
                )[:, :: int(slideby * 1000), :].sum(axis=2)

                nbins[i] = slide_view.shape[1]
                spkcount.append(slide_view)

        if sigma is not None:
            kernel = gaussian_kernel1D(sigma=sigma, bin_size=bin_size)
            spkcount = [
                np.apply_along_axis(np.convolve, arr=_, v=kernel, mode="same", axis=1)
                for _ in spkcount
            ]

        return spkcount, nbins

    def pair_count(self, ref_t, tgt_t):
        """(n_ref, n_tgt, n_poss) for one session's neurons; None if type absent."""
        n_ref = self.get_neuron_type(ref_t).n_neurons
        n_tgt = self.get_neuron_type(tgt_t).n_neurons
        n_poss = n_ref * (n_ref - 1) if ref_t == tgt_t else n_ref * n_tgt
        return n_ref, n_tgt, n_poss

class BinnedSpiketrain(DataWriter):
    """Class to hold binned spiketrains"""

    def __init__(
        self,
        spike_counts: np.ndarray,
        bin_size: float,
        t_start=0.0,
        neuron_ids=None,
        peak_channels=None,
        shank_ids=None,
        metadata=None,
    ) -> None:
        super().__init__()
        self.spike_counts = spike_counts
        self.bin_size = bin_size
        self.t_start = t_start
        self.peak_channels = peak_channels
        self.shank_ids = shank_ids
        if neuron_ids is None:
            self.neuron_ids = np.arange(self.n_neurons)
        else:
            self.neuron_ids = neuron_ids

        self.metadata = metadata

    @staticmethod
    def from_neurons(neurons: Neurons, t_start=None, t_stop=None, bin_size=0.25):
        pass

    @property
    def spike_counts(self):
        return self._spike_counts

    @spike_counts.setter
    def spike_counts(self, arr):
        self._spike_counts = arr

    @property
    def n_neurons(self):
        return self.spike_counts.shape[0]

    @property
    def n_bins(self):
        return self.spike_counts.shape[1]

    @property
    def duration(self):
        return self.n_bins * self.bin_size

    @property
    def t_stop(self):
        return self.t_start + self.duration

    def add_metadata(self,data:dict):
        if self.metadata is None:
            self.metadata=data
        else:
            self.metadata.update(data)

    @property
    def time(self):
        return np.arange(self.n_bins) * self.bin_size + self.t_start

    def _get_nan_bins(self):
        return np.isnan(self.spike_counts).any(axis=0)

    def get_pairwise_corr(self, pairs_bool=None, return_pair_id=False):
        """Pairwise correlation between pairs of binned of spiketrains

        Parameters
        ----------
        pairs_bool : 2D bool/logical array, optional
            Only these pairs are returned, by default None which means all pairs
        return_pair_id : bool, optional
            If true pair_ids are returned, by default False

        Returns
        -------
        corr
            1d vector of pairwise correlations
        """

        assert self.n_neurons > 1, "Should have more than 1 neuron"
        corr = np.corrcoef(self.spike_counts[:, ~self._get_nan_bins()])

        if pairs_bool is not None:
            assert (
                pairs_bool.shape[0] == pairs_bool.shape[1]
            ), "pairs_bool should be sqare shpae"
            assert (
                pairs_bool.shape[0] == self.n_neurons
            ), f"pairs_bool should be of {corr.shape} shape"
            pairs_bool = pairs_bool.astype("bool")
        else:
            pairs_bool = np.ones(corr.shape).astype("bool")

        pairs_bool = np.tril(pairs_bool, k=-1)

        return corr[pairs_bool]

    @property
    def firing_rate(self):
        return self.spike_counts / self.bin_size


class Mua(DataWriter):
    def __init__(
        self,
        spike_counts: np.ndarray,
        bin_size: float,
        t_start: float = 0.0,
        metadata=None,
    ) -> None:
        super().__init__()
        self.spike_counts = spike_counts
        self.t_start = t_start
        self.bin_size = bin_size
        self.metadata = metadata

    @property
    def spike_counts(self):
        return self._spike_counts

    @spike_counts.setter
    def spike_counts(self, arr: np.ndarray):
        assert arr.ndim == 1, "only 1 dimensional arrays are allowed"
        self._spike_counts = arr

    @property
    def bin_size(self):
        return self._bin_size

    @bin_size.setter
    def bin_size(self, val):
        self._bin_size = val

    @property
    def n_bins(self):
        return len(self._spike_counts)

    @property
    def duration(self):
        return self.n_bins * self.bin_size

    @property
    def t_stop(self):
        return self.t_start + self.duration

    @property
    def time(self):
        return np.arange(self.n_bins) * self.bin_size + self.t_start

    @property
    def firing_rate(self):
        return self.spike_counts / self.bin_size

    def get_smoothed(self, sigma=0.02, **kwargs):
        """Smoothing of mua spike counts

        Parameters
        ----------
        sigma : float, optional
            gaussian kernel in seconds, by default 0.02 s (20 milliseconds)
        kwargs : float, optional
            keyword arguments for scipy.ndimage.gaussian_filter1d, by default 4.0

        Returns
        -------
        core.MUA object
            containing smoothed spike counts
        """

        dt = self.bin_size
        spike_counts = gaussian_filter1d(
            self.spike_counts, sigma=sigma / dt, output="float", **kwargs
        )
        return Mua(spike_counts, t_start=self.t_start, bin_size=self.bin_size)

    def time_slice(self, t_start, t_stop):
        indices = (self.time >= t_start) & (self.time <= t_stop)

        return Mua(
            spike_counts=self.spike_counts[indices],
            bin_size=self.bin_size,
            t_start=t_start,
        )

    def to_dataframe(self):
        return pd.DataFrame({"time": self.time, "spike_counts": self.spike_counts})


def pe_raster(
    neurons: Neurons,
    neuron_id: int,
    event_times: np.ndarray or list,
    buffer_sec=(5, 5),
):
    """Get peri-event raster of spike times"""
    spiketrain = neurons.spiketrains[neuron_id]
    rast = []
    for event_time in event_times:
        time_bool = (spiketrain > (event_time - buffer_sec[0])) & (
            spiketrain <= (event_time + buffer_sec[1])
        )
        rast.append(spiketrain[time_bool] - event_time)

    return Neurons(rast, t_stop=buffer_sec[1], t_start=-buffer_sec[0])


def binned_pe_raster(
    binned_spiketrain: (BinnedSpiketrain, Mua),
    event_times: np.ndarray or list,
    neuron_id: int = 0,
    buffer_sec=(5, 5),
):
    """Build a peri-event raster for a binned spiketrain or MUA. neuron_id only needed for
    binned_spiketrain class."""

    if isinstance(binned_spiketrain, BinnedSpiketrain):
        binned_fr = binned_spiketrain.firing_rate[neuron_id == binned_spiketrain.neuron_ids].squeeze()
    elif isinstance(binned_spiketrain, Mua):
        binned_fr = binned_spiketrain.firing_rate

    firing_rate = []
    for event_time in event_times:
        time_bool = (binned_spiketrain.time > (event_time - buffer_sec[0])) & (
            binned_spiketrain.time
            <= (event_time + buffer_sec[1] + binned_spiketrain.bin_size * 0.5)
        )
        firing_rate.append(binned_fr[time_bool])

    fr_len = [len(f) for f in firing_rate]
    if np.max(fr_len) == np.min(fr_len):
        fr_array = np.array(firing_rate)
    elif (
        np.max(fr_len) - np.min(fr_len)
    ) == 1:  # append a 0 firing rate to last bin of any short
        for id in np.where(fr_len == np.min(fr_len))[0]:
            firing_rate[id] = np.append(firing_rate[id], np.nan)
        fr_array = np.array(firing_rate)
    else:
        fr_array = np.nan
        print(
            "Raster has uneven # of bins in one row, likely due to edge effects. Fix code or delete start/end event from input"
        )

    pe_times = np.arange(
        -buffer_sec[0],
        buffer_sec[1] + binned_spiketrain.bin_size * 0.5,
        binned_spiketrain.bin_size,
    )

    return fr_array, pe_times

