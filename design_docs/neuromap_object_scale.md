# neuromap — one scale for every 3D object

Every object in the 3D space (stats board, CCG grid, pair filter, curve style, panel, network copy) is sized by the
same handle. New object kinds must use it too, not add their own scale.

## The handle

- **World scale = `objectScale × s`.** `objectScale` is the global setting; `s` is the object's own factor, stored on
  its pose (`board.pose.s`, `grid.s`, `node.s`, `panel.pose.s`, `net.s`).
- **`s` is set once, at creation, to `newScale()`** (`statsActions.ts`): the factor that makes a board as tall as the
  network. After that, only a hand resize (the corner ticks) changes it.
- **Objects saved without `s`** are given `newScale()` in `noteScene`, once the scene is measured. This is the only
  place a missing `s` gets filled in.
- A summoned object is placed in front of the camera at a distance proportional to its world scale, so it fills the
  same share of the view whatever `s` is.

## Titles

- Every object's blue title bar is the same size on screen, whatever its `s`. One component, `TitleBar`, draws them
  all, counter-scaled by `titleK(worldScale) = objectScale × newScale() / worldScale`.
- Anything placed against the bar (the toolbar anchor, ports, the outline, the resize corners) uses the bar's top as
  `TitleBar` draws it, `TITLE_BAR × k`, never a constant of its own.
- 3D panels set their header font from the same `titleK`, and toolbars size their text from it.

## Link dots and body text

- Every object's link dot (cable port) sits `PORT_GAP` off the right end of its title bar, at the bar's middle.
  `TitleBar` places it when given `port`; no object sets its own. 3D panels place theirs the same way, off the head.
- Body text in 3D objects uses `BODY_LINE` (a 3D panel's 11px body text), in the object's own units.

## Snap

`snapTo3` puts each object in the first free slot beside the lead, then beside the ones already set, in the order
right, below, left, above. A slot is taken if any placed object already overlaps it.

## Rules for new code

- No per-kind `BAR`, title height or label size constant: use `TitleBar`, `TITLE_BAR` and `titleK`.
- No object group scaled by `objectScale` alone: it is always `objectScale × s`.
- Do not recompute `newScale()` at render time as a fallback for a missing `s`; fill `s` in `noteScene` instead.
