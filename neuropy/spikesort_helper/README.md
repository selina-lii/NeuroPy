# spikesort_helper

Before sorting: Open Ephys recordings as Inspoboard boards, a record node's fragments joined into one file, and bad
windows (automatic and hand-marked) saved for NeuroPy.

## Suite
1. **spikesort_helper** (`neuropy/spikesort_helper`, here): before sorting.
2. **ccg_gui** (`neuropy/ui`): the Qt CCG viewer.
3. **insponeuro** (`../neuromap`): the 3D workspace for pairs and CCGs.

## Use

```sh
python -m neuropy.spikesort_helper scan <data root> --vault <vault folder>   # open the vault in Inspoboard
python -m neuropy.spikesort_helper join "<session>/Record Node 108"          # → Record Node 108/joined/ + boundaries.csv
python -m neuropy.spikesort_helper bad  "<session>/Record Node 108" --vault <vault folder> [--silence]
```

- **scan**: one board per session → record node → recording. Each file of the fixed set (continuous, sample
  numbers, timestamps, structure.oebin, events, sync messages; settings and this helper's outputs on the node board) is
  a card holding its path. Rescanning updates the cards, keeps where you moved them and keeps your notes.
- **join**: all recordings of a record node in one binary file (`joined/continuous.dat`, int16, for Kilosort, with its `structure.oebin`).
  `boundaries.csv` gives each recording's start and stop in the joined file and the wall-clock gap before it.
- **bad**: writes `joined/<session>.artifact.npy`, a NeuroPy `Epoch` labelled `auto` (LFP z-score,
  `neuropy.analyses.artifact`), your own reasons (lines `start-stop reason` typed into each recording's "Bad windows"
  card, in that recording's seconds) and `join` (zero-length, at each fragment join). `--silence` writes
  `silenced/` with those windows zeroed.

## Probes (in neuromap)

The neuromap start screen offers **spike sorting helper** beside the projects: search probeinterface's library by
brand or name, see the contacts by shank, pick a headstage wiring (else contact order) and save a `.prb` (one channel
group per shank) to a folder. Two sources: probeinterface's library and kwikteam/probes (`.prb` files wired as
published). kwikteam stacks shanks end to end; a NeuroNexus name (`A4x8-5mm-100-200-177`) gives the shank pitch,
else type one. Shank pitch, site spacing and column offset re-lay any picked probe; empty keeps its own. The code stays here: `web/` is symlinked as `neuromap/web/plugins/spikesort`, and
`neuromap/pyproject.toml` registers `server.py` with neuromap (`pip install --no-deps -e neuromap`). The library
listing is cached in `~/.config/probeinterface/library/catalog.json`; `GET /api/spikesort/probes?refresh=true` relists it.

Tests: `cd tests/spikesort_helper && pytest` (a fake Open Ephys tree, `fake_oe.py`).
