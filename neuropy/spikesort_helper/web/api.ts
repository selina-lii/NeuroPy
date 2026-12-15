export type Probe = { source: string; maker: string; name: string };
export type Dims = { pitch: number | null; spacing: number | null; stagger: number | null; flip: boolean };
/** Sites shank by shank with their channels; *stacked*: shanks overlap side to side, as kwikteam draws them. */
export type Drawn = { xy: [number, number][]; shank: string[]; channel: number[]; stacked: boolean };
export type Layout = Drawn & { contour: [number, number][]; wirings: string[]; guess: Dims; applied: Dims };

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
  pickFolder: (start: string) => call<{ path: string | null }>(`pick-folder?start=${encodeURIComponent(start)}`, {}),
  custom: (shanks: [number, number, number][][], origins: number[], outline: [number, number][] | null, path: string) => call<{ paths: string[] }>("probes/custom", { shanks, origins, outline, path }),
  save: (p: Probe, path: string, dims: Dims, wiring: string | null) => call<{ path: string }>("probes/save", { ...p, path, dims, wiring }),
};
