import re
from pathlib import Path

import shutil

import numpy as np
import pandas as pd
from neuropy.analyses.artifact import detect_artifact_epochs
from neuropy.core import Epoch, Signal
from neuropy.io.binarysignalio import BinarysignalIO
from scipy.signal import decimate

from .concat import layout
from .scan import scan
from .vault import bad_note

LINE = re.compile(r"^\s*([\d.]+)\s*-\s*([\d.]+)\s*(.*)$")
LFP_HZ = 1250


def auto(joined: Path, channels: int = 4, **detect) -> pd.DataFrame:
    """Windows where a few channels' mean LFP leaves its z-score band."""
    n, rate = layout(joined)
    raw = BinarysignalIO(joined / "continuous.dat", n_channels=n, sampling_rate=rate).get_signal(list(range(0, n, max(1, n // channels))))
    lfp = decimate(raw.traces.astype(np.float32), int(rate // LFP_HZ), ftype="fir", axis=1)
    found = detect_artifact_epochs(Signal(lfp, rate / int(rate // LFP_HZ), source_file=raw.source_file), **detect)
    return pd.DataFrame(columns=["start", "stop", "label"]) if found is None else found.to_dataframe()[["start", "stop"]].assign(label="auto")


def manual(node: Path, vault: Path, edges: pd.DataFrame) -> pd.DataFrame:
    """The windows typed into each recording's "Bad windows" note, moved onto the joined file's clock."""
    recs = next(n for s in scan(node.parent) for n in s.nodes if n.path == node).recordings
    rows = [(edges.start_s[i] + float(m[1]), edges.start_s[i] + float(m[2]), m[3].strip() or "manual")
            for i, r in enumerate(recs) for m in map(LINE.match, (vault / "items" / f"{bad_note(r.path)}.md").read_text().splitlines()) if m]
    return pd.DataFrame(rows, columns=["start", "stop", "label"])


def bad_windows(node, vault=None, silence: bool = False, **detect) -> Path:
    """Automatic, hand-marked and join windows of a joined record node, saved as a NeuroPy Epoch."""
    node = Path(node)
    joined = node / "joined"
    edges = pd.read_csv(node / "joined" / "boundaries.csv")
    joins = pd.DataFrame({"start": edges.start_s[1:], "stop": edges.start_s[1:], "label": "join"})
    hand = manual(node, Path(vault), edges) if vault else None
    epochs = pd.concat([auto(joined, **detect), hand, joins]).sort_values("start", ignore_index=True)
    out = node / "joined" / f"{node.parent.name}.artifact.npy"
    Epoch(epochs).save(out)
    if silence:
        n, rate = layout(joined)
        (node / "silenced").mkdir(exist_ok=True)
        shutil.copy(joined / "continuous.dat", node / "silenced" / "continuous.dat")
        x = np.memmap(node / "silenced" / "continuous.dat", dtype=np.int16, mode="r+").reshape(-1, n)
        for a, b in zip(epochs.start, epochs.stop):
            x[int(a * rate): int(b * rate)] = 0
        x.flush()
    return out
