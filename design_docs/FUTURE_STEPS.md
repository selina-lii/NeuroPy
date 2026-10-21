# Future Steps — NeuroPy CCG UI

Unbuilt features. Current code runs complete without these (stubs have no callers).
Created 2026-07-27.

## 1. Jitter persistence → JitterDataset
- New `JitterDataset` owning `_jitter_results` + `save`/`load`.
- `jitter_ui`: drop `self.cd._jitter_results` / `hasattr` guards → use `self.jd`.
- Current: jitter results not saved, silently dropped.

## 3. Dissolve CustomCCGState
- `load/save/update_suggestions` → delegate to cd batch-request store.
- Remove local `suggested_custom_ccgs.json` ownership.
- `_emit_inventory_event`: compare `cd.saved_customs` (segment inventory), not JSON.
- `SuggestedCCGDialog` reads `cd.list_batch_requests('suggest')`.

## 4. Ticket owner = CustomCCGManager
- Ticket creation/tracking + queue-custom logic moves into the manager.

## 5. Integrity report (deferrable)
- Implement `cd.check_segment_integrity(key, label)` — verify each resolution's npy set on disk.
- `cd.ccg_config_relpath(key)` — srcconf → conf link.

## 6. meta data/conf link fields (B remainder)
- meta json stores `ccg_config_relpath` + `data.{res}.dir_relpath` for integrity checks.

## 7. Stats collect_group ignores multi conn_type
- `collect_group` (stats_tests.py): `conn_type = cfg.conn_types[0] if cfg.conn_types else ''` — only first conn_type used, `cfg.conn_types[1:]` dropped.
- `cfg.conn_types` is a list (picker allows multi-select) but collection loops sessions/segments/groups, not conn_types.
- Fix: add `for conn_type in (cfg.conn_types or [''])` loop alongside the seg/grp loops so each selected conn_type gets its own ptr key + collection.

## 8. Port Simulation to Qt (dropped in tkinter→Qt cutover)
- Never migrated: `219370e1` dropped it wholesale; no Qt equivalent exists. Last intact at `ee34d49f`.
- Recover `SimulationDialog` (`ee34d49f:neuropy/ui/dialogs.py:195`) + `SimulationManager` (`ee34d49f:neuropy/ui/ccg_ui.py:2626`, `_sim_mgr` at :3989).
- Generation math lived inside the UI file — move it to `analyses/` on port, leave the dialog thin.
- Re-wire under `Modules > Simulation > New simulation…` (was top-level `Simulation` in the spec).
- Spec: `neuropy/ui/CCGUI Display.md:258` — simulated-CCG area, Run / Export / Import simulation settings.

## 10. Special group tags show raw __special_ prefix in row label
- `pair_label` (ui_common.py:153) tags special group names verbatim, e.g. `[__special_Interesting]` not `[Interesting]`.
- `ManageGroupsDialog` already strips it for tab display (`dialogs.py:156,171`) — reuse that pattern.
- Fix: strip `_SPECIAL_PREFIX` when building the `[g]` tag string for names where `is_special_group(g)`.

## UI todos (next)
- ~~Stats test segment not refreshing~~ DONE — picker now reads cd.available_segments (disk ccgdata).
- ~~Time slider "select none" button~~ DONE.
- Stats tests plot does not fill width/height.
- Stale overlay: re-running with a different ratio does not clear the previous plot.
- Disk-only segment lazy-load on access (segment_index falls back to 0 when a disk segment isn't in memory).
- Move CS-grid to backend: new `cd.conn_strength_grid(key, active_norms, baseline_method, cs_metric)` builds `ConnStrengthConfig` internally (only construction site is stats_tests.get_cs_values_for_sess). stats + ccg_panel (2 sites) call it; UI keeps baseline_method/cs_metric as nav toggle state.

## UI cleanup (separate branch — 10-item plan)
- items 1–8, 10 approved. item 9 (drop `legend_toggles` from save_state) pending: verify per-theme state fully reconstructs toggles before removing.

## 11. Probe as a first-class object (not started — decide before adding datasets)
Trigger: bapun's data has a dangling issue with contact numbering per probe channel.
Need one object holding every parameter the network visuals and the connectivity
compute read, so probe geometry stops being re-derived per call site.

**Does a standard define this?** Partly, and not enough on its own:
- Core NWB has only `ElectrodeGroup` + the electrodes table (`x/y/z`, `location`,
  `group`). It describes *channels*, not a probe: no shank index, no contact
  layout, no per-probe geometry. `pynwb` 3.1.3 here exposes nothing else.
- `ndx-extracellular-channels` (NWB extension, not installed) does model
  `Probe`/`ProbeInsertion`/`ContactsTable`, mirroring **ProbeInterface**'s JSON
  schema — that is the closest thing to a standard probe object.
- SpikeInterface/ProbeInterface `Probe` is the de-facto standard: contact
  positions, shapes, shank ids, device-channel mapping, `to_dataframe()`.

**Recommendation**: do not invent a schema. `neuropy/core/probe.py:216`
`ProbeGroup` already carries `x, y, contact_id, channel_id, shank_id, connected,
probe_id` — the same columns ProbeInterface uses. Keep it as the in-memory object
and give it ProbeInterface JSON import/export, so probes round-trip through the
standard while the UI keeps one type to read.

Open questions to settle first:
- Where `ch_per_shank` belongs (currently `nd_conf`, applied in `_load_probe_info`).
- Whether dataset x/y columns override probegroup coords (see project_neuron_xy_override).
- What the bapun per-channel numbering issue actually is — diagnose before designing.

## Segment families (queued)
- Store `family` and `index` in each unit json.
- Backfill family/index from name stem, keep names.
- Stats compares segments by (family, index).
- Segment picker: families on top, sash, then segments.
- Groups › Manage segments: two-sided picker assigns families.
- Fold `custom_ccg/families.json` into unit configs.
- Record pair count per unit json.
- Main-session ccgdata json: same union format?
- `post.RatJ_Day2.lowres`: legacy unit dir, no json.

## Web front end (decided 2026-10-12, not started)
- Why: most bugs are UI-logic bugs from hand-synced Qt state (signals/refresh paths); a state-derived front end (React) removes that class and forces a clean backend boundary.
- Route: expose the headless core (plan.json reproduces the GUI) through a thin Python API; port the stats test first (already frontend/backend split); compare bug rate and speed before porting more.
- Before or alongside: profile slow interactions; keep disk IO and compute out of render paths (`ccg_for` lazy loads from getters such as `chip_color`); type the Key variants (ptr / segment / pair) so a wrong key fails instead of writing misnamed stores.
- Hot numeric kernels: numba before C/C++.
