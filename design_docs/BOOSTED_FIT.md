# Boosted fit

A special round of synaptic inference for hand-picked misbehaved pairs. Default and seeded fits are not touched; every knob below lives only here.

## Fit (`InferenceBoosted`, tag `inference_boosted`)

Opt-in monosyn `FitOptions`, off by default:

| option | boosted value | does |
|---|---|---|
| `delay_bounds_ms` | seed ± 0.3 ms, floor 0.8 ms (no seed: 0.8–4 ms) | delay projected into the band after every step |
| `count_weighted_loss` | on | CCG residual weighted by 1/expected count (relative, mean 1) |
| `min_kernel_tau_ms` | FWHM 0.5 ms | peak-width floor |
| `initial_background_window` / `initial_interaction_window` | 5.0 / 1.1 ms (median of the seeded fits) | start values |

Multi-start: delay starts spread across the band × two background starts. Fits are ranked by final loss; the top 3 that are apart (delay ≥ 0.1 ms or background window ≥ 20% from every kept one) are stored.

Sub-segments (quarters) warm-start from the pair's whole-session fit, its chosen rank — delay and width held — as seeded quarter fits do. Single start.

## Store

`jitter/inference_boosted/<nd>.npy`, its own folder. Each entry: `fits` (the 3 values), `rank`, `cancel`, and the top-level fields of the view: `fits[rank]`, with estimate 0, classification `cancelled` and a zero kernel when cancelled. `InferenceBoosted.choose` rebuilds the view; stats tests read it like any inference value. Every choice is saved at once, the file backed up first.

## UI (method "inference · boosted" only)

- Label section: **cancel peak** (action style, a toggle: again undoes) and **fit 1 · 2 · 3** for the focused pair in the focused segment.
- Grid: a green box is the cursor — the focused card, the single-select highlight — beside the existing pick boxes.
- Enter on the cursor card starts cycling: 1–3 pick its fit (over group hotkeys), Esc stops. Only the picked fit is drawn.

Choices are per pair per segment.
