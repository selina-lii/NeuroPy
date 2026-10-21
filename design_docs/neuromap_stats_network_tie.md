# neuromap: tie a stats board to a network (session stack, overlay CCG cards, playback)

## Decided with the user
- Tie = node-editor cable: a port on each board and each network; drag from one to the other. The cable stays drawn and follows both objects; right-click it → untie.
- The tied network grows into a stack, one layer per session in the test, along z, each in its physical (shank) layout with shanks aligned by shank id. The open session is one of the layers.
- The board stands on the stack's side wall: right of the layers, facing +x, its rows running back along the depth, as long as the stack.
- CCG cards on the stack: a "picked / all" toggle (the picked dot's pair vs every pair in the test).
- One card per pair, beside its link on its session's layer. It overlays one curve per test row containing that pair, in the row's colour, scaled by the CCG panel's active norms (shown on the card).
- Playback steps through rows in order: on each card the current row's curve is bold and the others faint; links on layers covered by that row recolour to the row's segment; the board highlights that row. Play/pause, step, speed.
- Pair lines on the board have a toggle: off / all faint / picked. A picked dot draws its pair's line and dots full, dims the others, and makes its link glow pink on its layer.
- Loading: lazy, no cap, drawn ad hoc. Each layer is fetched once and kept in the browser; the server loads that session, extracts the data, and releases it, keeping the focused session.

## Server
- `GET /api/stack/{session}?segments=a,b&pairs=r-t,...&norms=` returns:
  - neurons, links and shanks (the existing builders);
  - per listed pair, per segment, lo-res and hi-res `ccg` + `baseline`, normalised as asked.
- The server loads, extracts, and drops the session unless it is the focused one (no `focus_session` switch). One request at a time (`DATA_LOCK`).

## Web
- `core/store.ts`: `ties: {board, network}[]`, `playback: {board, row, playing, speed} | null`, `stackData: Record<session, StackLayer>`.
- `core/stack.ts` (pure):
  - layer z offsets from the test's sessions;
  - shank alignment;
  - back-wall pose for the board;
  - which rows cover which session.
- `io/stack.ts`: fetch + parse.
- `stackActions.ts`: tie/untie, arrange, ensureLayer (queued), playback timer.
- `ui/galaxy/tie/`:
  - `Ports.tsx`: port meshes + drag-a-cable;
  - `Cable.tsx`;
  - `StackLayers.tsx`: reuses `networkParts` per layer;
  - `OverlayCards.tsx`: canvas texture with multi-curve, reusing `drawCcg` pieces;
  - `PlaybackBar.tsx`: DOM toolbar on the board.
- Board: pair-line mode on the board toolbar; dot pick → semi-highlight as above.

## Checks
- Playwright on test2: tie by dragging the cable → stack built with N layers = number of test sessions; board on the stack's side wall; picking a dot → its pair's card and link glow; playback steps rows; untie restores the single network.
- Server RSS before and after building a stack; the focused session stays loaded.
