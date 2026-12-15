# neuromap: networks without an open session

## Goal

There is no "open session". A project opens with one empty neuron network. A network draws exactly the pairs
cabled into it (CCG grid, pair filter, stats board), one stacked layer per session those pairs span. Every
network setting lives in a network config panel cabled to it. No session picker, no network submenu.

## Today (what this replaces)

- `State.session` plus ~20 session-scoped fields (`neurons`, `links`, `shanks`, `segments`, `bounds`, `themes`,
  `extendUnits`, `segLinks`, `neuronValues`, `positions`, `embedding3`, `traces`, `areas`) describe one session;
  ~95 call sites read them.
- Three network kinds: the main network (open session, `mainAt`/`mainHidden`), copies (`NetworkCopy`, same session,
  other segment), and tie stacks (a board tied to a network grows layers for other sessions, data in `s.stack`).
- The open session's data and another session's layer are two parallel stores (`s.links` vs `s.stack[x].links`),
  which is why grids/panels need separate `networkItems` / `layerItems` paths.
- Per-network look is global: `layout`, `zMetric`, `spacing`, `neuronColor`, `linkColor`, `encoding`, `linkAlpha`,
  `filters`, `maps/activeMap` (segment).

## Model

```ts
// one cache, per session, loaded on demand; replaces the open-session fields and s.stack
type SessionData = { neurons; links; shanks; segments; bounds; areas; themes; extendUnits; hours;
                     segLinks: Record<string, SegLinks>; neuronValues?; embedding3? };
sessions: Record<string, SessionData>;

type Network = { id; label?; pose: Pose; config: NetConfig };     // replaces main + NetworkCopy
type NetConfig = { segment; layout; zMetric; spacing; neuronColor; linkColor; encoding; linkAlpha; onOnly; cards };
networks: Network[];
```

- **Input**: a wire `grid:* | node:* | board:* → net:*` (role `input`; a board's tie becomes this). The network's
  pairs = the source's pairs (`gridPairs` / `nodePairs` / board rows). Sessions = those pairs' sessions, in order.
- **Layers**: one per session, stacked along z with today's tie-stack geometry (shank alignment, layer gap). A
  single-session network is one layer at full metric lift; with several, each keeps `STACK_LIFT`.
- **No input**: frame + input port + "cable a grid, pair filter or board in".
- **Config panel**: new panel kind `network`, cabled to one network (role `config`, as a CCG config is to a grid).
  A network with no config panel uses defaults.
- **Focus / selection**: session-qualified keys (`"session|ref|tgt"`, `"session|idx"`), like `cells` and stats
  picks already are. The CCG, details and timeline panels follow the focus's session.
- **Grids**: one item builder over `sessions[x]` replaces `networkItems` + `layerItems`; traces still come from the
  bulk per-(session, segment) cache.

## Stages (each passes typecheck + e2e before the next)

1. `sessions` cache: merge open-session fields and `s.stack` into `SessionData`; `loadSession(x)` idempotent.
   `s.session` stays as a temporary alias for the focused session.
2. `Network` model: one `NetworkObject` draws layers from its input; main, copies and tie stacks go through it.
   Ties become `input` wires (playback row segment and side-wall board placement kept).
3. Network config panel + `config` role on networks; move per-network settings out of `State`.
4. Session-qualified focus/selection; panels read the focus's session; delete `s.session`.
5. UI: remove the session select and the "neuron network ▸" submenu (one "neuron network" add); a new project
   gets one network and its config panel.
6. Workspace migration: old main → a network (its old session's settings into its config), copies → networks with
   their segment, ties → input wires. Real-mouse e2e: cable a pair filter, a grid and a board into networks;
   check layers, focus → CCG panel, config changes.

## Decisions

1. The 2D map and everything only it used (areas, manual layout, map instances, overview) is deleted.
2. Pair filters live only in pair filter nodes: the global type/state/group/strength/same-channel/same-shank filters
   and the Links menu are gone. "Confident fit only" and the same-channel/shank screens have no node equivalent yet.
3. A pair list shows the network cabled into it (`net → panel:pairs`, role `list`); ↑/↓ step the focus's network,
   else the listed one, else the first.
4. Peak fits run in the background per session, queued in the order sessions are first shown; nothing shows until a
   fit lands.

## Wiring

| from → to | role |
|---|---|
| grid / pair node → net | input (one per network; replaces any other) |
| board → net | tie (the network's input; side-wall board, row playback) |
| panel:network → net | config (one each way) |
| net → panel:pairs | list |
| net → panel:legend | legend |
| net / node / board → grid | pairs |

Old workspaces: the open session's network becomes network `main`, its copies keep their ids and segment; any not
fed by a grid or tie gets pair node `n-main` (that session, selected pairs); each gets a collapsed config panel.
