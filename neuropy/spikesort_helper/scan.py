import json
import re
from dataclasses import dataclass
from pathlib import Path

from neuropy.io.openephysio import get_recording_start

# the fixed set of files a recording is made of, by the glob that finds each under its folder
RECORDING = {"continuous": "continuous/*/continuous.dat", "sample numbers": "continuous/*/sample_numbers.npy",
             "timestamps": "continuous/*/timestamps.npy", "structure": "structure.oebin", "events": "events/*/*",
             "sync": "sync_messages.txt"}
# a record node's own files, and what this helper writes beside them
NODE = {"settings": "settings*.xml", "joined": "joined/continuous.dat", "boundaries": "joined/boundaries.csv",
           "bad windows": "joined/*.artifact.npy", "silenced": "silenced/continuous.dat"}


@dataclass
class Resource:
    kind: str
    path: Path


@dataclass
class Recording:
    path: Path
    start: str
    rate: float
    samples: int
    channels: int
    resources: list[Resource]


@dataclass
class Node:
    path: Path
    recordings: list[Recording]
    files: list[Resource]


@dataclass
class Session:
    path: Path
    nodes: list[Node]


def found(folder: Path, globs: dict[str, str]) -> list[Resource]:
    return [Resource(kind, p) for kind, g in globs.items() for p in sorted(folder.glob(g))]


def natural(p: Path) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(p))]


def recordings(node: Path) -> list[Path]:
    """A record node's recording folders in acquisition order (recording10 after recording9)."""
    return sorted(node.glob("experiment*/recording*"), key=natural)


def stream(rec: Path, index: int = 0) -> dict:
    return json.loads((rec / "structure.oebin").read_text())["continuous"][index]


def recording(path: Path) -> Recording:
    c = stream(path)
    dat = path / "continuous" / c["folder_name"] / "continuous.dat"
    return Recording(path, str(get_recording_start(path)[0]), c["sample_rate"], dat.stat().st_size // (2 * c["num_channels"]),
                     c["num_channels"], found(path, RECORDING))


def scan(root) -> list[Session]:
    """Every Open Ephys session folder under *root* (or *root* itself)."""
    sessions = sorted({p.parent for p in Path(root).rglob("Record Node*")})
    return [Session(s, [Node(n, [recording(r) for r in recordings(n)], found(n, NODE)) for n in sorted(s.glob("Record Node*"), key=natural)])
            for s in sessions]
