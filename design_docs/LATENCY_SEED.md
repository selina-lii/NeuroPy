# Hand-set latency as the synaptic-inference seed

## Today
- monosyn starts gradient descent from `_initial_delay_ms`: the CCG's peak inside `delay_search_low/high` (`ccg_fit.py:445`). `synaptic_delay_ms` is then a free parameter of the descent.
- The "label peak" mark (centre + edge, two clicks) is stored as pair tag `peak` by `sd.set_peak_label`/`clear_peak_label`.
  - **3D GUI:** "clear" deletes it (`POST /api/peak_label` with `mark: null`).
  - **Qt:** it can only be set (`ccg_panel.py:2407`). There is no way to delete it.

## Model
- **Latency mark:** one click on the CCG plot stores pair tag `latency: {ms}` in the same store as `peak`.
  - API in the data class: `sd.latency(key, pair)`, `sd.set_latency(...)`, `sd.clear_latency(...)`.
  - Drawn as a vertical line on the CCG, in Qt and in 3D.
- **Seed:** `InferenceSeeded` (TAG `inference_seeded`, its own shard store, so the existing fits stay):
  - its `run_pair` reads the pair's seed and sets the delay band to seed ± 1 sample. The seed is the hand-set latency, or else the labelled peak's centre;
  - monosyn's heuristic then starts exactly there, and the descent refines the delay from it;
  - no monosyn change is needed.
- **Seed only.** The descent may move the delay away from the mark (the user chose seed, not fixed).
- **Minimum peak width:** a TUNE knob `min_width_ms` sets monosyn's `min_kernel_tau_ms` to width / 2.45 (an alpha kernel's FWHM is about 2.45·τ). It is set per ticket, beside the existing knobs.
- **Rerun:** a queue ticket `method='inference_seeded'` whose pairs are every pair with a latency mark (`scope='latency marks'`). Pairs whose mark changed since their fit are refitted; the mark is saved in the fit's `fit_options`.
- **Viewing:** the 3D CCG Config gains the mode "inference · seeded", next to sub-ms and trough. The ripple mode was removed, and its stored fits stay on disk under `jitter/inference_ripple/`.

## UI
- **Qt CCG panel:**
  - a "set latency" chip: one click on the plot sets the latency;
  - a "clear" chip next to "label peak" and "set latency" removes the current pair's marks; Qt then can delete a manual peak.
- **3D CCG Config:**
  - a "latency" button: one click on the plot sets it, and "clear" removes it, as label peak does;
  - "refit marked pairs" queues the ticket.

## Checks
- Set, clear, save and reload a latency in Qt and in 3D, each seeing the other's (same store).
- Delete a label peak in Qt; 3D shows it gone after a reload.
- Seeded fit on a badly fitted pair: the initial delay equals the mark (from the fit log), and the fit sits in `inference_seeded/`.
- `min_width_ms`: no fitted kernel has an FWHM under the set width.
