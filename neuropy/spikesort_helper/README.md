# spikesort_helper

Before sorting: Open Ephys recordings as Inspoboard boards, a record node's fragments joined into one file, and bad
windows (automatic and hand-marked) saved for NeuroPy.

## Suite
1. **spikesort_helper** (`neuropy/spikesort_helper`, here): before sorting.
2. **ccg_gui** (`neuropy/ui`): the Qt CCG viewer.
3. **insponeuro** (`../neuromap`): the 3D workspace for pairs and CCGs.

## Use

The app (macOS or Linux, in the NeuroPy environment; Python standard library only, nothing to install):

```sh
python -m neuropy.spikesort_helper app <vault folder>   # opens the boards in the browser
```

- The vault folder is an empty folder, or one that this tool made (it never writes in your other vaults).
- **Scan** a data folder: each session → record node → recording becomes a board, each file a card. Click a board
  card to open it, **drag cards** to arrange them (saved at once), type bad windows into the yellow "Bad windows" notes.
- **Join** and **Find bad windows** run on the record node of the board you are on (or the folder you choose). After
  a tool, the boards show its new files.
- Only this computer can open the page (127.0.0.1), with the link (token) that the app prints. `app.py`, `board/`.
- The vault still opens in Inspoboard, but nothing needs Inspoboard.

The same steps without the app:

```sh
python -m neuropy.spikesort_helper scan <data root> --vault <vault folder>   # open the vault in Inspoboard
python -m neuropy.spikesort_helper join "<session>/Record Node 108" [--keep experiment1/recording2 …]  # → joined/ + boundaries.csv
python -m neuropy.spikesort_helper bad  "<session>/Record Node 108" --vault <vault folder> [--silence]
```

- **scan**: one board per session → record node → recording. Each file of the fixed set (continuous, sample
  numbers, timestamps, structure.oebin, events, sync messages; settings and this helper's outputs on the node board) is
  a card holding its path. Rescanning updates the cards, keeps where you moved them and keeps your notes.
- **join**: a record node's recordings (all, or those kept) in one binary file (`joined/continuous.dat`, int16, for
  Kilosort, with its `structure.oebin`). `boundaries.csv`, one row per piece: `recording`, `start_sample`/`stop_sample`
  and `start_s`/`stop_s` in the joined file, `wall_start`/`wall_stop` when it was recorded, `gap_before_s`.
- **bad**: writes `joined/<session>.artifact.npy`, a NeuroPy `Epoch` labelled `auto` (LFP z-score,
  `neuropy.analyses.artifact`), your own reasons (lines `start-stop reason` typed into each recording's "Bad windows"
  card, in that recording's seconds) and `join` (zero-length, at each fragment join). `--silence` writes
  `silenced/` with those windows zeroed.

## In neuromap

The neuromap start screen offers **spike sorting helper** beside the projects, in two branches.

**File concatenation**: choose a session or record node folder; each piece is listed with its start, length and the
gap before it, beside a strip of each channel's spread through the piece. A piece flat on every channel is marked dead
and starts unticked. Join writes the ticked pieces into `joined/` as above.

**Probe geometry**: search probeinterface's library by
brand or name, see the contacts by shank, pick a headstage wiring (else contact order) and save a `.prb` (one channel
group per shank) to a folder. Two sources: probeinterface's library and kwikteam/probes (`.prb` files wired as
published); **read .prb…** adds a file of your own to the list, previewed, re-laid and edited the same way. kwikteam stacks shanks end to end; a NeuroNexus name (`A4x8-5mm-100-200-177`) gives the shank pitch,
else type one. Shank pitch, site spacing and column offset re-lay any picked probe; empty keeps its own. The code stays here: `web/` is symlinked as `neuromap/web/plugins/spikesort`, and
`neuromap/pyproject.toml` registers `server.py` with neuromap (`pip install --no-deps -e neuromap`). The library
listing is cached in `~/.config/probeinterface/library/catalog.json`; `GET /api/spikesort/probes?refresh=true` relists it.

Tests: `cd tests/spikesort_helper && pytest` (a fake Open Ephys tree, `fake_oe.py`).
