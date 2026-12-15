import json
import re
from pathlib import Path
from urllib.request import urlopen, urlretrieve

import numpy as np
import probeinterface as pi
from probeinterface.library import get_cache_folder
from probeinterface.wiring import pathways
from pydantic import BaseModel

# listing the sources spends GitHub's rate-limited API: kept beside probeinterface's probe cache
CATALOG = get_cache_folder() / "catalog.json"
KWIK = get_cache_folder().parent / "kwikteam"
KWIK_TREE = "https://api.github.com/repos/kwikteam/probes/git/trees/master?recursive=1"
KWIK_RAW = "https://raw.githubusercontent.com/kwikteam/probes/master/"
# NeuroNexus: A<shanks>x<sites>-<length>mm-<site spacing>-<shank pitch>-<site area>
NEURONEXUS = re.compile(r"A(\d+)x\d+-\d+mm-\d+-(\d+)-\d+")


def pitch_of(name: str) -> float | None:
    m = NEURONEXUS.search(name)
    return float(m[2]) if m and int(m[1]) > 1 else None


def catalog(refresh: bool = False) -> list[dict]:
    if refresh or not CATALOG.exists():
        lib = [dict(source="probeinterface", maker=m, name=n) for m, names in pi.list_all_probes().items() for n in names]
        files = [Path(t["path"]) for t in json.load(urlopen(KWIK_TREE))["tree"] if t["path"].endswith(".prb")]
        kwik = [dict(source="kwikteam", maker=f.parent.as_posix(), name=f.stem) for f in files]
        CATALOG.parent.mkdir(parents=True, exist_ok=True)
        CATALOG.write_text(json.dumps(lib + kwik))
    return json.loads(CATALOG.read_text())


class Dims(BaseModel):
    pitch: float | None = None   # between shanks
    spacing: float | None = None   # between consecutive sites down a shank
    stagger: float | None = None   # sites alternate between x=0 and x=stagger
    flip: bool = False   # each shank mirrored left to right: the other column starts


def group(source: str, maker: str, name: str) -> pi.ProbeGroup:
    if source == "probeinterface":
        g = pi.ProbeGroup()
        g.add_probe(pi.get_probe(maker, name))
        return g
    # a file of the user's own: *maker* is its folder
    f = (Path(maker) if source == "file" else KWIK / maker) / f"{name}.prb"
    if source == "kwikteam" and not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(KWIK_RAW + f"{maker}/{name}.prb".replace(" ", "%20"), f)
    return pi.read_prb(f)


def shanks(g: pi.ProbeGroup, source: str) -> list:
    """(probe, contact mask) per shank: a library probe names its shanks, a .prb's channel groups are its shanks."""
    if source == "probeinterface":
        p = g.probes[0]
        return [(p, p.shank_ids == s) for s in dict.fromkeys(p.shank_ids)]
    return [(p, np.ones(p.get_contact_count(), bool)) for p in g.probes]


def stacked(xs: list) -> bool:
    return len(xs) > 1 and all(a.min() <= b.max() and b.min() <= a.max() for a, b in zip(xs, xs[1:]))


def measured(g: pi.ProbeGroup, source: str, name: str) -> Dims:
    sh = shanks(g, source)
    steps = np.concatenate([np.diff(np.sort(p.contact_positions[m, 1])) for p, m in sh])
    xs = [p.contact_positions[m, 0] for p, m in sh]
    # shanks stacked end to end: only the name can tell their pitch
    pitch = pitch_of(name) if stacked(xs) else float(np.median(np.diff([x.mean() for x in xs]))) if len(sh) > 1 else None
    return Dims(pitch=pitch, spacing=float(np.median(steps[steps > 0])) if (steps > 0).any() else None,
                stagger=float(np.median([np.ptp(x) for x in xs])))


def shaped(g: pi.ProbeGroup, source: str, d: Dims) -> pi.ProbeGroup:
    for i, (p, m) in enumerate(shanks(g, source)):
        xy = p.contact_positions[m]
        down = np.argsort(xy[:, 1], kind="stable")
        if d.spacing:
            xy[down, 1] = np.arange(len(down)) * d.spacing
        if d.stagger is not None:
            xy[down, 0] = np.arange(len(down)) % 2 * d.stagger
        if d.flip:
            xy[:, 0] = xy[:, 0].min() + xy[:, 0].max() - xy[:, 0]
        if d.pitch:
            xy[:, 0] += i * d.pitch - xy[:, 0].min()
            xy[:, 1] -= xy[:, 1].min()
        p.contact_positions[m] = xy
    return g


def wired(g: pi.ProbeGroup, source: str, wiring: str | None) -> pi.ProbeGroup:
    if source == "probeinterface":
        p = g.probes[0]
        # library probes carry no headstage wiring: without a pathway, channels follow contact order
        p.wiring_to_device(wiring) if wiring else p.set_device_channel_indices(np.arange(p.get_contact_count()))
    return g


def drawn(g: pi.ProbeGroup, source: str) -> dict:
    """Sites shank by shank with their channels; *stacked*: shanks overlap side to side, as kwikteam draws them."""
    sh = shanks(g, source)
    xs = [p.contact_positions[m, 0] for p, m in sh]
    return dict(xy=np.concatenate([p.contact_positions[m] for p, m in sh]).tolist(),
                shank=[str(i) for i, (_, m) in enumerate(sh) for _ in range(m.sum())],
                channel=[int(c) for p, m in sh for c in p.device_channel_indices[m]],
                stacked=stacked(xs))


def layout(source: str, maker: str, name: str, d: Dims, wiring: str | None = None) -> dict:
    g = group(source, maker, name)
    guess = measured(g, source, name)
    # a stacked .prb takes its named pitch unless told otherwise
    if stacked([p.contact_positions[m, 0] for p, m in shanks(g, source)]) and d.pitch is None:
        d = d.model_copy(update=dict(pitch=guess.pitch))
    g = wired(shaped(g, source, d), source, wiring)
    lib = source == "probeinterface"
    return dict(drawn(g, source), contour=g.probes[0].probe_planar_contour.tolist() if lib and d == Dims() else [],
                wirings=[w for w in pathways if w.split(">")[0] in name] if lib else [],
                guess=guess.model_dump(), applied=d.model_dump())


def opened(path: str) -> dict:
    return drawn(pi.read_prb(path), "kwikteam")


def save(source: str, maker: str, name: str, path: str, d: Dims, wiring: str | None = None) -> str:
    g = group(source, maker, name)
    if stacked([p.contact_positions[m, 0] for p, m in shanks(g, source)]) and d.pitch is None:
        d = d.model_copy(update=dict(pitch=pitch_of(name)))
    g = wired(shaped(g, source, d), source, wiring)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pi.write_prb(path, g, group_mode="by_shank" if source == "probeinterface" else "by_probe")
    return str(Path(path).resolve())


def custom(shank_sites: list, origins: list, outline: list | None, path: str) -> list[str]:
    """Each shank's sites ``(x, y, channel)`` beside its origin; a channel left out is dead; an outline also writes a .json, which the .prb cannot hold."""
    g = pi.ProbeGroup()
    for sites, x0 in zip(shank_sites, origins):
        p = pi.Probe(ndim=2, si_units="um")
        p.set_contacts(np.array([(x + x0, y) for x, y, _ in sites], float), shapes="circle", shape_params={"radius": 6})
        p.set_device_channel_indices([c for _, _, c in sites])
        if outline:
            p.set_planar_contour(np.array(outline, float) + [x0, 0])
        g.add_probe(p)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pi.write_prb(path, g, group_mode="by_probe")
    if outline:
        pi.write_probeinterface(Path(path).with_suffix(".json"), g)
    return [str(Path(path).resolve())] + ([str(Path(path).with_suffix(".json").resolve())] if outline else [])
