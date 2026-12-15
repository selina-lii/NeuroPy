export type Probe = { source: string; maker: string; name: string };
export type Dims = { pitch: number | null; spacing: number | null; stagger: number | null; flip: boolean };
/** Sites shank by shank with their channels; *stacked*: shanks overlap side to side, as kwikteam draws them. */
export type Drawn = { xy: [number, number][]; shank: string[]; channel: number[]; stacked: boolean };
export type Layout = Drawn & { contour: [number, number][]; wirings: string[]; guess: Dims; applied: Dims };

export type Piece = { path: string; name: string; start: string; seconds: number; gap: number; channels: number; rate: number };
export type Node = { path: string; name: string; streams: string[]; joined: boolean; recordings: Piece[] };
/** Each channel's spread (µV) in windows through a piece; *flat*: windows flat on every channel. */
export type Look = { uv: number[][]; t: number[]; flat: boolean[]; dead: boolean; channels: string[] };

/** A joined piece: where it sits in the joined file, when it was recorded, the gap before it. */
export type Edge = { recording: string; start_sample: number; stop_sample: number; start_s: number; stop_s: number; wall_start: string; wall_stop: string; gap_before_s: number };

export const OWN: Dims = { pitch: null, spacing: null, stagger: null, flip: false };
const set = (d: Dims) => Object.entries(d).filter(([, v]) => v !== null && v !== false).map(([k, v]) => [k, String(v)]);

async function call<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(`/api/spikesort/${path}`, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

export const api = {
  probes: () => call<Probe[]>("probes"),
  layout: (p: Probe, d: Dims, wiring: string) => call<Layout>(`probes/layout?${new URLSearchParams([...Object.entries(p), ...set(d), ...(wiring ? [["wiring", wiring]] : [])])}`),
  open: (path: string) => call<Drawn>(`probes/open?path=${encodeURIComponent(path)}`),
  pickFile: () => call<{ path: string | null }>("pick-file", {}),
  pickFolder: (start: string, prompt?: string) => call<{ path: string | null }>(`pick-folder?${new URLSearchParams({ start, ...(prompt ? { prompt } : {}) })}`, {}),
  pieces: (root: string) => call<Node[]>(`concat/pieces?root=${encodeURIComponent(root)}`),
  look: (rec: string, stream: number) => call<Look>(`concat/look?rec=${encodeURIComponent(rec)}&stream=${stream}`),
  join: (node: string, stream: number, keep: string[]) => call<{ path: string; boundaries: Edge[] }>("concat/join", { node, stream, keep }),
  custom: (shanks: [number, number, number][][], origins: number[], outline: [number, number][] | null, path: string) => call<{ paths: string[] }>("probes/custom", { shanks, origins, outline, path }),
  save: (p: Probe, path: string, dims: Dims, wiring: string | null) => call<{ path: string }>("probes/save", { ...p, path, dims, wiring }),
};
