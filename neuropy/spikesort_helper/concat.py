import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from neuropy.io.openephysio import get_recording_start

from .scan import recordings, stream, scan


def layout(joined: Path) -> tuple[int, float]:
    c = json.loads((joined / "structure.oebin").read_text())["continuous"][0]
    return c["num_channels"], c["sample_rate"]


def dat(rec: Path, index: int = 0) -> Path:
    return rec / "continuous" / stream(rec, index)["folder_name"] / "continuous.dat"


def samples(rec: Path, index: int = 0) -> int:
    return dat(rec, index).stat().st_size // (2 * stream(rec, index)["num_channels"])


def boundaries(recs: list[Path], index: int = 0) -> pd.DataFrame:
    """Where each piece sits in the joined file, the wall-clock time it was recorded, and the gap before it."""
    rate = stream(recs[0], index)["sample_rate"]
    n = np.array([samples(r, index) for r in recs])
    stop = np.cumsum(n)
    wall = pd.Series([get_recording_start(r)[0] for r in recs])
    wall_stop = wall + pd.to_timedelta(n / rate, unit="s")
    gap = [0.0, *((wall.values[1:] - wall_stop.values[:-1]) / pd.Timedelta(seconds=1))]
    return pd.DataFrame({"recording": [r.relative_to(r.parents[1]).as_posix() for r in recs],
                         "start_sample": stop - n, "stop_sample": stop, "start_s": (stop - n) / rate, "stop_s": stop / rate,
                         "wall_start": wall, "wall_stop": wall_stop, "gap_before_s": gap})


def look(rec: Path, index: int = 0, bins: int = 240, window: float = 0.05) -> dict:
    """Each channel's spread (µV) in short windows evenly through the piece; a window flat on every channel is dead."""
    c = stream(rec, index)
    n, rate = c["num_channels"], c["sample_rate"]
    x = np.memmap(dat(rec, index), dtype=np.int16, mode="r").reshape(-1, n)
    w = min(int(window * rate), len(x))
    at = np.linspace(0, len(x) - w, bins).astype(int)
    spread = np.stack([x[a:a + w].std(0) for a in at], 1)
    uv = spread * np.array([ch["bit_volts"] for ch in c["channels"]])[:, None]
    flat = (spread < 1).all(0)
    return dict(uv=uv.round(1).tolist(), t=(at / rate).tolist(), flat=flat.tolist(), dead=bool(flat.mean() > 0.9),
                channels=[ch["channel_name"] for ch in c["channels"]])


def pieces(root) -> list[dict]:
    """Every record node under *root* with its streams, and its recordings in order with their gaps."""
    nodes = []
    for s in scan(root):
        for node in s.nodes:
            recs = [r.path for r in node.recordings]
            edges = boundaries(recs) if recs else None
            nodes.append(dict(path=str(node.path), name=f"{s.path.name} / {node.path.name}",
                              streams=[c["folder_name"].rstrip("/") for c in json.loads((recs[0] / "structure.oebin").read_text())["continuous"]] if recs else [],
                              joined=(node.path / "joined" / "boundaries.csv").exists(),
                              recordings=[dict(path=str(r.path), name=e.recording, start=str(e.wall_start), seconds=r.samples / r.rate,
                                               gap=e.gap_before_s, channels=r.channels, rate=r.rate)
                                          for r, e in zip(node.recordings, edges.itertuples())] if recs else []))
    return nodes


def join(node, index: int = 0, keep: list | None = None) -> Path:
    """The chosen recordings of a record node (all by default), one stream, appended into joined/continuous.dat, with its structure.oebin and boundaries.csv."""
    node = Path(node)
    recs = [r for r in recordings(node) if keep is None or str(r) in map(str, keep)]
    out = node / "joined"
    out.mkdir(exist_ok=True)
    with open(out / "continuous.dat", "wb") as f:
        for r in recs:
            with open(dat(r, index), "rb") as part:
                shutil.copyfileobj(part, f, 1 << 24)
    oebin = json.loads((recs[0] / "structure.oebin").read_text()) | {"continuous": [stream(recs[0], index)]}
    (out / "structure.oebin").write_text(json.dumps(oebin, indent=2))
    boundaries(recs, index).to_csv(out / "boundaries.csv", index=False)
    return out
