import { useEffect, useRef, useState } from "react";
import { store } from "../../src/core/store";
import { api, type Edge, type Look, type Node } from "./api";

const ROOT = "spikesort:concatRoot";
const fail = (e: unknown) => store.set({ error: String(e) });
const clock = (s: number) => (s < 60 ? `${s.toFixed(1)} s` : s < 3600 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(2)} h`);

/** A record node's pieces, each looked at quickly, the dead ones left out, the rest joined end to end. */
export function Concat() {
  const [root, setRoot] = useState(() => localStorage.getItem(ROOT) ?? "");
  const [nodes, setNodes] = useState<Node[]>([]);
  const [at, setAt] = useState(0);
  const [stream, setStream] = useState(0);
  const [looks, setLooks] = useState<Record<string, Look>>({});
  const [keep, setKeep] = useState<Set<string>>(new Set());
  const [shown, setShown] = useState<string | null>(null);
  const [joining, setJoining] = useState(false);
  const [done, setDone] = useState<{ path: string; boundaries: Edge[] } | null>(null);
  const node = nodes[at];
  const keepRoot = (r: string) => (setRoot(r), localStorage.setItem(ROOT, r));
  useEffect(() => void (root && api.pieces(root).then((n) => (setNodes(n), setAt(0)), fail)), [root]);
  useEffect(() => {
    setLooks({}), setDone(null), setShown(null), setKeep(new Set(node?.recordings.map((r) => r.path)));
    node?.recordings.forEach((r) => api.look(r.path, stream).then((l) => {
      setLooks((all) => ({ ...all, [r.path]: l }));
      // a dead piece starts left out; ticking it back in is the user's call
      if (l.dead) setKeep((k) => new Set([...k].filter((p) => p !== r.path)));
    }, fail));
  }, [node, stream]);
  const toggle = (p: string) => setKeep(keep.has(p) ? new Set([...keep].filter((q) => q !== p)) : new Set([...keep, p]));
  const join = () => (setJoining(true), api.join(node!.path, stream, node!.recordings.filter((r) => keep.has(r.path)).map((r) => r.path))
    .then(setDone, fail).finally(() => setJoining(false)));
  const look = shown ? looks[shown] : undefined;

  return (
    <div className="ssh-concat">
      <label>folder <input placeholder="an Open Ephys session or record node" value={root} onChange={(e) => keepRoot(e.target.value)} />
        <button onClick={() => api.pickFolder(root, "Open Ephys session or record node").then((r) => r.path && keepRoot(r.path), fail)}>choose…</button></label>
      {nodes.length > 1 && <label>record node <select value={at} onChange={(e) => setAt(+e.target.value)}>{nodes.map((n, i) => <option key={n.path} value={i}>{n.name}</option>)}</select></label>}
      {node && node.streams.length > 1 && <label>stream <select value={stream} onChange={(e) => setStream(+e.target.value)}>{node.streams.map((s, i) => <option key={s} value={i}>{s}</option>)}</select></label>}
      {root && !nodes.length && <div className="ssh-note">no record node found under this folder</div>}
      {node && <>
        <table className="ssh-pieces">
          <thead><tr><th>join</th><th>piece</th><th>started</th><th>length</th><th>gap before</th><th>signal (each channel, through the piece)</th></tr></thead>
          <tbody>{node.recordings.map((r) => {
            const l = looks[r.path];
            return (
              <tr key={r.path} className={(shown === r.path ? "on " : "") + (keep.has(r.path) ? "" : "out")} onClick={() => setShown(r.path)}>
                <td><input type="checkbox" checked={keep.has(r.path)} onChange={() => toggle(r.path)} onClick={(e) => e.stopPropagation()} /></td>
                <td>{r.name}</td>
                <td>{r.start.slice(0, 19)}</td>
                <td>{clock(r.seconds)}</td>
                <td>{r.gap ? clock(r.gap) : "–"}</td>
                <td>{l ? <><Heat look={l} height={28} />{l.dead && <span className="ssh-bad"> dead</span>}</> : "looking…"}</td>
              </tr>
            );
          })}</tbody>
        </table>
        <div className="ssh-note">click a row to look closer; a dead piece (flat on every channel) starts unticked. Colour: each channel's spread in short windows, dark = flat, bright = large</div>
        {look && <div className="ssh-look">
          <div className="menu-sec-title">{node.recordings.find((r) => r.path === shown)!.name} · {look.channels.length} channels · {look.flat.filter(Boolean).length} of {look.flat.length} windows flat</div>
          <Heat look={look} height={Math.min(480, Math.max(160, look.channels.length * 6))} labels />
        </div>}
        <div className="ssh-dims">
          <button disabled={!keep.size || joining} onClick={join}>{joining ? "joining…" : `join ${keep.size} of ${node.recordings.length} pieces → joined/`}</button>
          {node.joined && !done && <span className="ssh-note">this node already has a joined/ folder: joining again replaces it</span>}
        </div>
        {done && <div className="ssh-look">
          <div className="ssh-saved">wrote {done.path}/continuous.dat, structure.oebin and boundaries.csv</div>
          <table className="ssh-pieces">
            <thead><tr><th>piece</th><th>in joined file</th><th>samples</th><th>recorded</th><th>gap before</th></tr></thead>
            <tbody>{done.boundaries.map((b) => (
              <tr key={b.recording}>
                <td>{b.recording}</td>
                <td>{clock(b.start_s)} – {clock(b.stop_s)}</td>
                <td>{b.start_sample} – {b.stop_sample}</td>
                <td>{b.wall_start.slice(11, 19)} – {b.wall_stop.slice(11, 19)}</td>
                <td>{b.gap_before_s ? clock(b.gap_before_s) : "–"}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>}
      </>}
    </div>
  );
}

// log µV, 1 to 1000: dark blue → teal → yellow
const STOPS: [number, number, number][] = [[20, 24, 60], [33, 145, 140], [250, 230, 80]];
const color = (uv: number) => {
  const v = Math.min(1, Math.max(0, Math.log10(Math.max(uv, 1)) / 3)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(v)), f = v - i;
  return STOPS[i]!.map((c, k) => Math.round(c + (STOPS[i + 1]![k]! - c) * f));
};

/** Channels down, time across; windows flat on every channel in red. */
function Heat({ look, height, labels }: { look: Look; height: number; labels?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const n = look.uv.length, bins = look.flat.length;
  useEffect(() => {
    const ctx = ref.current!.getContext("2d")!;
    const img = ctx.createImageData(bins, n + 2);
    const put = (row: number, b: number, [r, g, bl]: number[], a = 255) => img.data.set([r!, g!, bl!, a], (row * bins + b) * 4);
    look.uv.forEach((ch, c) => ch.forEach((uv, b) => put(c, b, look.flat[b] ? [0, 0, 0] : color(uv))));
    look.flat.forEach((f, b) => (put(n, b, [228, 87, 86], f ? 255 : 0), put(n + 1, b, [228, 87, 86], f ? 255 : 0)));
    ctx.putImageData(img, 0, 0);
  }, [look]);
  const end = look.t[look.t.length - 1] ?? 0;
  return (
    <div className="ssh-heat">
      {labels && <div className="ssh-heat-ch" style={{ height }}>{look.channels.map((c, i) => (n <= 40 || i % Math.ceil(n / 40) === 0) && <span key={c} style={{ top: `${((i + 0.5) / (n + 2)) * 100}%` }}>{c}</span>)}</div>}
      <div>
        <canvas ref={ref} width={bins} height={n + 2} style={{ height, width: labels ? "100%" : 240 }} />
        {labels && <div className="ssh-heat-t"><span>0</span><span>{clock(end / 2)}</span><span>{clock(end)}</span></div>}
      </div>
    </div>
  );
}
