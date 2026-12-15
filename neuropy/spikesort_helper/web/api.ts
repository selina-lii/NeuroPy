export type Piece = { path: string; name: string; start: string; seconds: number; gap: number; channels: number; rate: number };
export type Node = { path: string; name: string; streams: string[]; joined: boolean; recordings: Piece[] };
/** Each channel's spread (µV) in windows through a piece; *flat*: windows flat on every channel. */
export type Look = { uv: number[][]; t: number[]; flat: boolean[]; dead: boolean; channels: string[] };

/** A joined piece: where it sits in the joined file, when it was recorded, the gap before it. */
export type Edge = { recording: string; start_sample: number; stop_sample: number; start_s: number; stop_s: number; wall_start: string; wall_stop: string; gap_before_s: number };


async function call<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(`/api/spikesort/${path}`, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

export const api = {
  pickFolder: (start: string, prompt: string) => call<{ path: string | null }>(`pick-folder?${new URLSearchParams({ start, prompt })}`, {}),
  pieces: (root: string) => call<Node[]>(`concat/pieces?root=${encodeURIComponent(root)}`),
  look: (rec: string, stream: number) => call<Look>(`concat/look?rec=${encodeURIComponent(rec)}&stream=${stream}`),
  join: (node: string, stream: number, keep: string[]) => call<{ path: string; boundaries: Edge[] }>("concat/join", { node, stream, keep }),
};
