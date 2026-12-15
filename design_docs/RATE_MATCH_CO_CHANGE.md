# Rate matching and shared-neuron co-change

## 1. Rate matching between conditions

**Goal.** Before comparing a pair across conditions A and B, randomly drop spikes until each neuron fires the same amount in both. A strength change then can't come from a rate change alone.

**Rule.** Every mode keeps a random subset of spikes, drawn without replacement from a fixed seed. A condition already at or below its target is left as it is.

**Modes.** One setting, `ThinMode`:

| Mode | What gets thinned | Target |
|---|---|---|
| `pre` | the presynaptic neuron only | the lower of its rates in A and B |
| `post` | the postsynaptic neuron only | the lower of its rates in A and B |
| `both` | each neuron on its own | the lower of each neuron's rates in A and B |
| `product` | either side, whichever loses the fewest spikes | equal N_pre · N_post per hour (the expected chance coincidences, which is what the CCG baseline scales with) |
| `all rows` | `pre`, `post` or `both`, across every row of a test with three or more conditions | the lowest rate over all the rows, so every condition matches every other |
| `lowest on` | `pre`, `post` or `both` | each neuron's lowest spike count over the segments where the pair is on; a segment is matched to it, never thinned below it |
| `fixed rate` | `pre`, `post` or `both` | a stated rate in Hz; a neuron already below it is left as it is, and that pair is flagged |
| `local rate` | `pre`, `post` or `both` | the instantaneous-rate distribution: rate is binned (for example in 1 s bins) and thinned per rate bin, so bursty and tonic stretches match, not just the mean |

**Options**, valid with any mode:
- **burst units:** spikes under a 6 ms ISI are dropped together, which keeps the burst structure that ms CCGs are sensitive to;
- **draws (k):** k seeds, default 10. Never average the thinned CCGs: that smooths the baseline below a real low-rate segment's. The metric (synaptic-inference strength) runs on each draw, and a pair reports the median and quartiles across draws.

**Core (NeuroPy).**
- New file `neuropy/analyses/rate_match.py`: `ThinMode`, `ThinConfig(mode, against, rate_hz, burst_ms, draws, seed)`, and `thin(neurons, other, cfg) -> Neurons`. It is pure and keeps order.
- `CCGSourceConfig` gains `thin: ThinConfig | None`, saved in the unit json, so a matched segment reproduces.
- `NeuronsDataset.sliced_neurons_for(src)` thins after slicing whenever `src.thin` is set, using the counts of the other segment's slice. This is the only place thinning happens. The CCG compute (`compute_segment`) and every pair method (`pair_methods` → `InferenceMethod.run_pair`) read spikes through it, so both see the same thinned trains.
- Matched segments are ordinary custom segments, labelled `maze~pre.both` (maze matched to pre, both neurons thinned) and `pre~maze.both`. Everything downstream already handles them: hours, stats rows, the grid, the queue.
- Compute: the queue gets a ticket `kind='segment'` that runs `cd` headless. It computes the two matched segments at lowres and highres, then, optionally, chains an inference ticket on them. There is still one heavy process: the existing runner.
- `draws`: k seeds give `maze~pre#1..k`. The stats code takes the per-pair median over draws, and the quartiles show how much the thinning noise matters.
- **Inference per draw** warm-starts from the unthinned fit of the same segment (delay and kernel width held, early stop), so 10 draws cost about one cold fit.
- **View first:** the thinned CCG is shown before anything is fitted. It shows one draw (seed 0) with a "redraw" button that steps the seed; it is never a mean over draws.

**Where it is set. It is set in one place only: Normalization.**
- **Qt:** the CCG panel's Normalization section gets a "Thin spikes" row:
  - a mode combo (off / pre / post / both / product / fixed rate / local rate), the segment to match against, and the options;
  - it lives in `DisplayConfig`, as the norms do, so the CCG view, the stats tests and the pair methods all read it from there;
  - when it is on, a segment X shows as its matched label (`X~Y.mode`), computed through the queue if it is missing.
- **3D:** the CCG Config's Normalization block gets the same row, written into `CcgOptions` and sent to the server as `display`. The stats-card series and the stats runs already pass `display` through.
- **Stats tests:** the old "thin" box, which keeps N random pairs, is renamed "sample pairs". It is pair subsampling, not thinning.

**Checks.**
- Spike counts after thinning hit each mode's target for every neuron. `product` gives equal N_pre·N_post per hour.
- `local rate`: the rate histogram matches per bin.
- A matched segment's CCG total drops by the expected factor.
- Matching a segment to itself is a no-op.
- Run on test2: maze vs pre for RatU_Day2NSD, then rate-matched vs unmatched strength for the best/good/ok PYR→INT pairs.

### 1b. Thinning node (3D, built first)

The first build shows thinned CCGs; fitting thinned draws comes after.

**Node.** A `thin` node kind beside the filter, style and sort nodes, cabled into a grid like a style node.
- Config on its bar: mode (`pre` / `post` / `both`), the segments it matches among (default: the family of the grid's segment, e.g. `post_quarter01..04` or `sd01, sd02, rs01, rs02`), burst units in ms (0 = off), draws (10), and the seed with a "redraw" button that steps it.
- Target per neuron: the lowest rate (spikes per active hour) over the segments in `among` where the pair is on. A segment is thinned to that rate times its own active hours; one already at or below it is left as it is.
- A grid with a thin cable **replaces** each card's CCG with one thinned draw at the node's seed. Unplugging the cable shows the originals again.

**Core** (`neuropy/analyses/rate_match.py`, pure):
- `ThinConfig(mode, among, burst_ms, draws, seed)`;
- `target_rates(cd, key, pair, among)` uses the rule book's on/off and the segments' active hours;
- `thin(train, keep, rng, burst_ms)` keeps a sorted random subset, drawing bursts as units;
- `thinned_ccg(cd, key, segment, pair, cfg, res)` slices the segment through `sliced_neurons_for`, thins both trains, and computes the pair's CCG at *res*'s bin and window with `correlations.spike_correlations`.

**Server:** `POST /api/thin_ccgs {session, segment, res, pairs, cfg}` returns float32 rows in the order of `pairs`, memoised on its arguments.

**Web:**
- `ThinNode` in `core/grid.ts` and `thinNodes` in the store;
- a `thin` entry in `nodeKinds.ts` and a `thin` wire role;
- `ThinNodeObject.tsx` and `ThinBar.tsx`, following `StyleNodeObject` and `StyleBar`;
- the grid card's CCG source swaps to the thinned rows when the grid has a thin cable.

**Checks:**
- kept counts equal the target for every neuron;
- the segment at the target rate is unchanged;
- the CCG total drops by about keep_ref·keep_tgt;
- a redraw changes the draw, and the same seed reproduces it.

## 2. Shared-neuron co-change (cell-wide vs synapse-specific)

**Question.** Is a pair's change part of its neuron changing, or is that one synapse changing? If every pair sharing a pre (or post) moves the same way as this pair, the change is cell-wide; if this pair goes its own way, it is synapse-specific.

**Input.** A paired comparison: two stats rows with the same pairs (an existing `StatsResult` with `is_paired`). Each pair's change is Δ = s_B − s_A on the test's own scale (log, zscore), and its direction is sign(Δ). A change inside its CI counts as no change.

**Measure, per pair:** the share of its pre-mates (other pairs with the same pre) changing in its direction, and the same for its post-mates.
- **p:** shuffle the Δ across pairs within the session, keeping every neuron's pair count, and recompute.
- **Calls:**
  - *cell-wide*: it agrees with its pre-mates or its post-mates beyond chance;
  - *synapse-specific*: it doesn't;
  - no call with fewer than 2 mates.

**Per neuron (as pre, as post):** the same measure summed over its pairs:
- number of pairs, rising minus falling, and the agreement share with its p;
- the neuron's own rate change, which shows whether a cell-wide shift tracks excitability.

**Population:** the overall agreement against the shuffle.

**Core.** New file `neuropy/analyses/co_change.py`: `co_change(result: StatsResult, n_shuffle=1000, seed=0) -> CoChange`, a typed result with a `to_dict` method at the JSON boundary. It runs headless, so a plan alone reproduces it.

**Server.** `POST /api/neurons/co_change {stats name | config}` returns the per-neuron table plus the population shares. It is cached per result.

**3D GUI: neuron grid.** A new 3D object with one card per neuron, built like the CCG grid. It reuses the grid's paging, its sorter and style cables, and a pair filter or network as its source.

Layout:

```
┌ neuron grid ─ source: RatU_Day2NSD ─ view [place field ▾] ─ split by [firing_during_maze ▾] ─ 1/3 ┐
│ TAGS                    │  maze-active (hi) · 42            │  maze-silent (lo) · 57           │
│ firing_during_maze      │  ┌────┐┌────┐┌────┐┌────┐         │  ┌────┐┌────┐┌────┐┌────┐        │
│ ▁▂▅█▆▃▁|▁  lo | hi      │  │#12 ││#31 ││#40 ││#58 │         │  │#7  ││#19 ││#22 ││#63 │        │
│ maze-none_ratio         │  │ ▓▒ ││ ░▓ ││    ││ ▒▓ │         │  │ ░  ││ ▒  ││ ░▒ ││    │        │
│ ▁▃█▅▂|▁▁|  dec|same|hi  │  └────┘└────┘└────┘└────┘         │  └────┘└────┘└────┘└────┘        │
│ hasE  no | yes          │   chips: hi · same · yes          │                                  │
│ [assign] [+ tag]        │                                   │                                  │
└─────────────────────────┴───────────────────────────────────┴──────────────────────────────────┘
```

- **Tags rail** on the left: every `NeuronTagSpec` (from `neuron/neuron_tags.json`, the Qt neuron-tag panel's own) drawn as the Qt cutoff slider:
  - the value histogram over the grid's neurons, with draggable cutoffs, coloured bands and labels;
  - log axis and "+ cutoff", as in Qt;
  - dragging recolours the cards live;
  - "assign" writes the tags through the server: writable check, backup, and the unsaved count, as label peak does;
  - specs are read and written through `NeuronTagSet`, so Qt and 3D share them.
- **Split by tag:** the grid divides into side-by-side blocks, one per band of the chosen spec, for example maze-active (hi) and maze-silent (lo) from `firing_during_maze`. Each block has its own count and page, and the sort is shared.
  - The same split is offered for pairs: a pair filter rule "ref/tgt in band", so a CCG grid can show maze-active pairs beside maze-silent pairs in two trays.
- **Card views** (dropdown):
  - place field: the DetailPanel's map, reused; "no place field" where there is none;
  - rate per segment;
  - co-change: the pre and post agreement bars;
  - tag value: the spec's raw value, with a marker on its band.
- **Card footer:** a chip per enabled tag band.
- **Click a card:** focuses that neuron in the network (its in and out links light up) and opens its details. ⌘-click picks it, as on CCG cards.
- **Table mode:** a toggle swaps the cards for a sortable table of the same neurons, with a column per property, for reading numbers.
- **Population strip** in table mode: the overall co-change agreement and its p.
- **Generic by design:** a property is `{name, values by neuron key}`. Future per-neuron measures become views and columns without touching the grid.
- **Server:**
  - `GET /api/neuron_tags` returns the specs plus per-neuron values;
  - `POST /api/neuron_tags` saves a spec;
  - `GET /api/placefield/{session}/{id}` already feeds DetailPanel.

**Checks.**
- **Synthetic, cell-wide:** every pair of a neuron shifted the same way; every pair called cell-wide.
- **Synthetic, synapse-specific:** Δ as pure noise; p ≈ uniform, no calls.
- **Real data, test2:** the post_quarter01 vs post_quarter04 best/good/ok PYR→INT result.
- **e2e:**
  - cable a board into the grid; check the rows, the colouring and the click-to-focus;
  - drag a cutoff: the cards recolour, and the split blocks re-count;
  - assign the tags, then reload Qt's neuron-tag panel and see them there.

## Decisions
1. **Matching unit:** per neuron.
2. **Co-change:** one measure: does a pair change the same way as the pairs sharing its pre or post (cell-wide) or not (synapse-specific).
3. **Matching:** rate matching is optional, off by default.
