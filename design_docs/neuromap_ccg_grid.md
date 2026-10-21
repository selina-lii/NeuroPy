# neuromap: CCG grid (a 3D object of small CCG images, no physical layout)

## Decided with the user
- An object in the 3D space, not a panel: a 2D array of small CCG images, each the size of the existing CCG cards. Move it by its title bar; select, resize, delete it like the other objects.
- Its pairs come from whatever it is cabled to:
  - a network (shown or selected pairs, in chosen segments);
  - a stats board (the test's pairs, one curve or image per row).
- Sort: by session, by strength, by number of on segments, or by ref id.
- Rows × columns set by typing in its float bar, or by dragging its ⇲ handle.
- Segments are overlaid in one image, or laid out in series along x or y.
- Pages beyond rows × cols stack behind along −z. Only the front page is drawn; later pages show as outlines. ◀ ▶ or a click on an outline leafs through.
- Every object's float bar folds.

## Files
- `core/grid.ts`: types, sort, cell/page geometry (pure).
- `gridActions.ts`: add, patch, remove, persist per project (localStorage).
- `ui/galaxy/grid/gridItems.ts`: the items from a grid's source.
- `ui/galaxy/grid/GridObject.tsx`: the 3D object.
- `ui/galaxy/grid/GridBar.tsx`: its float bar.
- Ports: a grid port cables to a network or a board.
