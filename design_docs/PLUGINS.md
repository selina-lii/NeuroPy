# Modules as plugins

A module is a pip package, usually in its own repo. The core only loops over the hooks a module registers; it never names a module. `../neuropy-inference` (synaptic inference) is the reference module.

## Install / remove
- `pip install -e <repo>` (NeuroPy2 env). If it has a web part, also `ln -s <repo>/web neuromap/web/plugins/<name>`.
- To remove: `pip uninstall <pkg>`, then `rm neuromap/web/plugins/<name>`. Nothing in core changes. Saved configs keep the module's keys untouched.

## Entry points (`pyproject.toml`)
- `neuropy.plugins: <name> = <pkg>:plugin` takes a `neuropy.plugins.Plugin` instance.
- `neuromap.plugins: <name> = <pkg>.server:plugin` takes a `server.plugins.ServerPlugin` instance.

## NeuroPy core: `neuropy/plugins.py`
- `Plugin.BASELINES` holds `StoredBaseline`s. Each is a baseline whose CS is a per-pair value in a fit store (`cd.fits(tag)`).
- The stats test, `ConnectionStrength.baseline` and `CCGDataset._conn_strength_raw` read these.
- `DisplayConfig.baseline_store` picks the store variant.
- `Plugin.qt()` returns the Qt hooks, or None if the module has no Qt front end.

## Qt viewer: `neuropy/ui/plugin_hooks.py` (`QtPlugin`; every hook is a no-op by default)
- `managers` adds pair-job kinds on the shared queue. They join `CCGReviewUI.pair_methods` and the Modules menu's batch and queue entries.
- `sections` adds toolbox sections after the core ones.
- `attach(window)` wires a module's sections to its managers once the window is built.
- `menu(menu, window)` adds entries to the Modules menu.
- `plot_tools` adds chips to the correlogram row. While a chip is on, plot clicks go to it, and the 'clear' chip calls its `clear()`.
- `decorate(nav, ctx, key, pair)` adds overlays to every rendered context. Each overlay has a `draw(plot, ctx, geom)`.
- `side_figure(panel)` returns a figure that takes the waveform panel's place.
- `BASELINES` holds `QtBaseline`s, which control how a stored baseline shows in the panel: its background, its own marks (`dress`), the CS readout and the export line.

## neuromap server: `neuromap/server/plugins.py`
- `ServerPlugin.router` holds the module's routes.
- `fit_methods` is a `FitMethods`: the baseline methods served from its fit stores. It feeds `/api/baselines`, `/api/cs_available` and the stats backend's display.
- `pair_detail` adds fields to the peak-fit detail.

## neuromap web
`web/src/plugins.ts` loads every `web/plugins/*/index.ts` at build time. Each module's `index.ts` registers itself into the core registries.
