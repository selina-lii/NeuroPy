import { useEffect, useMemo, useState } from "react";
import { store } from "../../src/core/store";
import { NumField } from "../../src/ui/NumField";
import { Canvas, type Start } from "./Canvas";
import { api, OWN, type Dims, type Layout, type Probe } from "./api";

const FOLDER = "spikesort:prbFolder";
const SHANK_COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#eeca3b", "#9d755d"];

const fail = (e: unknown) => store.set({ error: String(e) });

export function Helper() {
  return (
    <div className="ssh">
      <div className="menubar">
        <button onClick={() => store.set({ tool: null, picker: true })}>← start</button>
        <b>spike sorting helper</b>
      </div>
      <ProbePanel />
    </div>
  );
}

function ProbePanel() {
  const [all, setAll] = useState<Probe[]>([]);
  const [query, setQuery] = useState("");
  const [picked, setPicked] = useState<Probe | null>(null);
  const [layout, setLayout] = useState<Layout | null>(null);
  const [wiring, setWiring] = useState("");
  const [dims, setDims] = useState<Dims>(OWN);
  const [folder, setFolder] = useState(() => localStorage.getItem(FOLDER) ?? "");
  const [saved, setSaved] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  // the canvas keeps its edits while the probe stays picked; a new start remounts it
  const [start, setStart] = useState<{ from: Start; n: number } | null>(null);
  const keepFolder = (f: string) => (setFolder(f), localStorage.setItem(FOLDER, f));
  const edit = (from: Start) => (setStart({ from, n: (start?.n ?? 0) + 1 }), setEditing(true));
  const open = () => api.pickFile().then(async (r) => r.path && edit({ ...(await api.open(r.path)), contour: [], pitch: null, name: r.path.split("/").pop()!.replace(/\.prb$/, "") }), fail);
  useEffect(() => void api.probes().then(setAll, fail), []);
  useEffect(() => (setDims(OWN), setWiring(""), setEditing(false), setStart(null)), [picked]);
  useEffect(() => {
    setSaved(null);
    if (picked) api.layout(picked, dims, wiring).then((l) => (setLayout(l), !wiring && l.wirings[0] && setWiring(l.wirings[0])), fail);
  }, [picked, dims, wiring]);
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const hits = useMemo(() => all.filter((p) => words.every((w) => `${p.source} ${p.maker} ${p.name}`.toLowerCase().includes(w))), [all, query]);
  const path = picked && `${folder.replace(/\/$/, "")}/${picked.name}.prb`;
  const save = () => api.save(picked!, path!, dims, wiring || null).then((r) => setSaved(r.path), fail);
  return (
    <div className={editing ? "ssh-probes editing" : "ssh-probes"}>
      <div className="ssh-list" hidden={editing}>
        <div className="ssh-dims">
          <input autoFocus placeholder="search probes: brand or name" value={query} onChange={(e) => setQuery(e.target.value)} />
          <button onClick={open}>open .prb…</button>
        </div>
        <div className="menu-sec-title">{hits.length} of {all.length} probes</div>
        <div className="ssh-scroll">
          {hits.map((p) => (
            <button key={`${p.source}/${p.maker}/${p.name}`} className={picked === p ? "on" : ""} onClick={() => setPicked(p)}>
              <span className="ssh-maker">{p.maker}</span> {p.name} <span className="ssh-maker">{p.source}</span>
            </button>
          ))}
        </div>
      </div>
      {(picked || editing) && (
        <div className="ssh-detail">
          <div className="menu-sec-title">{editing ? start!.from.name : `${picked!.source} · ${picked!.maker} · ${picked!.name}${layout ? ` · ${layout.xy.length} channels · ${new Set(layout.shank).size} shank(s)` : ""}`}</div>
          {start && <div style={{ display: editing ? "contents" : "none" }}><Canvas key={start.n} from={start.from} folder={folder} done={() => setEditing(false)} open={open} /></div>}
          {!editing && picked && <>
            {layout ? <ProbeDrawing layout={layout} /> : <div className="splash">loading…</div>}
            {layout?.stacked && <div className="ssh-note">this file stacks its shanks end to end and its name gives no pitch: they are drawn apart here only; set a shank pitch to save them so</div>}
            {layout && <DimsRow layout={layout} dims={dims} set={(patch) => setDims({ ...dims, ...patch })} reset={() => setDims(OWN)} />}
            <label>wiring <select value={wiring} onChange={(e) => setWiring(e.target.value)}>
              <option value="">{picked.source === "kwikteam" ? "as in the file" : "contact order"}</option>
              {layout?.wirings.map((w) => <option key={w}>{w}</option>)}
            </select></label>
          </>}
          <label>folder <input placeholder="/path/to/session" value={folder} onChange={(e) => keepFolder(e.target.value)} />
            <button onClick={() => api.pickFolder(folder).then((r) => r.path && keepFolder(r.path), fail)}>choose…</button></label>
          {!editing && picked && <div className="ssh-dims">
            <button disabled={!folder || !layout} onClick={save}>save {picked.name}.prb</button>
            <button disabled={!layout} onClick={() => (start ? setEditing(true) : edit({ ...layout!, pitch: layout!.applied.pitch ?? layout!.guess.pitch, name: picked.name }))}>{start ? "back to the new geometry" : "new geometry from this probe…"}</button>
          </div>}
          {!editing && saved && <div className="ssh-saved">saved {saved}</div>}
        </div>
      )}
    </div>
  );
}

const DIMS: [Exclude<keyof Dims, "flip">, string, string][] = [
  ["pitch", "shank pitch", "between shanks, µm; 0 keeps a file's own"],
  ["spacing", "site spacing", "between consecutive sites down a shank, µm"],
  ["stagger", "column offset", "sites alternate between two columns this far apart, µm; 0 is one column"],
];

/** Each box empty: the probe's own value, shown greyed; typed: the probe re-laid to it. */
function DimsRow({ layout, dims, set, reset }: { layout: Layout; dims: Dims; set(patch: Partial<Dims>): void; reset(): void }) {
  return (
    <div className="ssh-dims">
      {DIMS.map(([k, label, title]) => (
        <label key={k} title={title}>{label}
          <NumField value={dims[k]} min={0} placeholder={String(layout.applied[k] ?? layout.guess[k] ?? "unknown")} onCommit={(v) => set({ [k]: v })} />
        </label>
      ))}
      <button className={dims.flip ? "chip plain on" : "chip plain"} title="mirror each shank left to right: the sites start on the other side" onClick={() => set({ flip: !dims.flip })}>⇋ flip</button>
      <button disabled={dims === OWN} onClick={reset}>reset</button>
    </div>
  );
}

function ProbeDrawing({ layout }: { layout: Layout }) {
  const shanks = [...new Set(layout.shank)];
  const span = Math.max(...layout.xy.map((p) => p[0])) - Math.min(...layout.xy.map((p) => p[0]));
  const top = Object.fromEntries(shanks.map((s) => [s, Math.min(...layout.xy.filter((_, i) => layout.shank[i] === s).map((p) => p[1]))]));
  const xy: [number, number][] = layout.stacked ? layout.xy.map(([x, y], i) => [x + shanks.indexOf(layout.shank[i]!) * (span + 150), y - top[layout.shank[i]!]!]) : layout.xy;
  const xs = [...layout.contour, ...xy].map((p) => p[0]), ys = xy.map((p) => p[1]);
  const [x0, x1] = [Math.min(...xs) - 20, Math.max(...xs) + 20];
  // the tip is long and empty: the view frames the contacts, cutting the contour
  const [y0, y1] = [Math.min(...ys) - 60, Math.max(...ys) + 60];
  return (
    <svg className="ssh-probe" viewBox={`${x0} ${-y1} ${x1 - x0} ${y1 - y0}`}>
      {layout.contour.length > 0 && <polygon points={layout.contour.map(([x, y]) => `${x},${-y}`).join(" ")} />}
      {xy.map(([x, y], i) => (
        <g key={i}>
          <circle cx={x} cy={-y} r={6} fill={SHANK_COLORS[shanks.indexOf(layout.shank[i]!) % SHANK_COLORS.length]} />
          <text x={x + 8} y={-y} className="ssh-ch">{layout.channel[i]}</text>
        </g>
      ))}
    </svg>
  );
}
