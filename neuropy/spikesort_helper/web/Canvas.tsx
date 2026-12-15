import { useEffect, useRef, useState, type PointerEvent } from "react";
import { NumField } from "../../src/ui/NumField";
import { store } from "../../src/core/store";
import { api, type Drawn } from "./api";

type XY = [number, number];
type Mode = "sites" | "outline";
/** A site on shank *s*, *x* from the shank's origin, recording on *ch*. */
type Site = { s: number; x: number; y: number; ch: number };
/** What the canvas starts from: a probe's layout or an opened .prb. */
export type Start = Drawn & { contour: XY[]; pitch: number | null; name: string };
type Shape = { sites: Site[]; origins: number[]; outline: XY[] };

const PAD = 60;

/** Each shank at its own origin; shanks drawn on top of each other are laid side by side *pitch* apart. */
function shape(from: Start): Shape {
  const labels = [...new Set(from.shank)];
  const of = (s: number) => from.xy.filter((_, i) => from.shank[i] === labels[s]);
  const lows = labels.map((_, s) => Math.min(...of(s).map((p) => p[0])));
  const tops = labels.map((_, s) => Math.min(...of(s).map((p) => p[1])));
  const origins = from.stacked ? labels.map((_, s) => s * (from.pitch ?? 200)) : lows;
  const y0 = Math.min(...tops);
  const sites = from.xy.map(([x, y], i): Site => {
    const s = labels.indexOf(from.shank[i]!);
    return { s, x: x - lows[s]!, y: y - (from.stacked ? tops[s]! : y0), ch: from.channel[i]! };
  });
  const outline = labels.length === 1 ? from.contour.map(([x, y]): XY => [x - lows[0]!, y - y0]) : [];
  return { sites, origins, outline };
}

const free = (sites: Site[]) => {
  const used = new Set(sites.map((p) => p.ch));
  let c = 0;
  while (used.has(c)) c++;
  return c;
};

/** Every shank's sites, each with its channel; a site deleted is a dead channel, left out of the file. */
export function Canvas({ from, folder, done, open }: { from: Start; folder: string; done(): void; open(): void }) {
  const [first] = useState(() => shape(from));
  const [sites, setSites] = useState(first.sites);
  const [origins, setOrigins] = useState(first.origins);
  const [corners, setCorners] = useState<XY[]>(first.outline);
  const [closed, setClosed] = useState(first.outline.length > 2);
  const [mode, setMode] = useState<Mode>("sites");
  const [grid, setGrid] = useState(10);
  const [flipped, setFlipped] = useState(false);
  const [file, setFile] = useState(`${from.name}-custom`);
  const [held, setHeld] = useState<number[] | null>(null);
  const [picked, setPicked] = useState<number | null>(null);
  const [solo, setSolo] = useState(false);
  const [saved, setSaved] = useState<string | null>(null);
  const [step, setStep] = useState<XY>([0, 20]);
  const [typed, setTyped] = useState(0);
  const svg = useRef<SVGSVGElement>(null);
  const shanks = origins.length;
  const snap = (v: number) => Math.round(v / grid) * grid;
  const abs = (p: Site): XY => [origins[p.s]! + p.x, p.y];
  const at = (e: { clientX: number; clientY: number }): XY => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.current!.getScreenCTM()!.inverse());
    return [p.x, -p.y];
  };
  // the shank a point belongs to: the last whose origin it has passed
  const shankAt = (x: number) => origins.reduce((k, o, s) => (x >= o - PAD ? s : k), 0);
  const gaps = origins.slice(1).map((o, s) => o - origins[s]!);
  const pitch = gaps.length && gaps.every((g) => g === gaps[0]) ? gaps[0]! : null;
  const pts = [...sites.map(abs), ...origins.flatMap((o) => corners.map(([x, y]): XY => [x + o, y]))];
  const fit = (): [number, number, number, number] => [
    Math.min(0, ...pts.map((p) => p[0])) - PAD, Math.max(grid, ...pts.map((p) => p[0])) + PAD,
    Math.min(0, ...pts.map((p) => p[1])) - PAD, Math.max(grid, ...pts.map((p) => p[1])) + PAD,
  ];
  // the view holds still under the pointer: it refits when the shanks change, or when a typed value leaves it
  const [view, setView] = useState(fit);
  const [x0, x1, y0, y1] = view;
  useEffect(() => setView(fit()), [shanks, pitch]);
  useEffect(() => setView((v) => (pts.every(([x, y]) => x >= v[0] && x <= v[1] && y >= v[2] && y <= v[3]) ? v : fit())), [typed]);
  // pinch or ⌘/ctrl-wheel zooms about the pointer, a plain scroll pans; native, since React's wheel listener is passive
  useEffect(() => {
    const el = svg.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const m = el.getScreenCTM()!;
      if (e.ctrlKey || e.metaKey) {
        const [wx, wy] = at(e), k = Math.exp(e.deltaY * 0.01);
        setView(([a, b, c, d]) => [wx - (wx - a) * k, wx + (b - wx) * k, wy - (wy - c) * k, wy + (d - wy) * k]);
      } else {
        const dx = e.deltaX / m.a, dy = e.deltaY / m.a;
        setView(([a, b, c, d]) => [a + dx, b + dx, c - dy, d - dy]);
      }
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, []);
  const refit = () => setTyped(typed + 1);
  const twice = new Set(sites.map((p) => p.ch).filter((c, i, all) => all.indexOf(c) !== i));
  const sel = picked !== null && mode === "sites" ? sites[picked] : undefined;
  const corner = picked !== null && mode === "outline" ? corners[picked] : undefined;
  // a site's twins sit at the same spot on the other shanks; a right-click edits the one shank alone
  const twins = (i: number) => (solo ? [i] : sites.flatMap((p, j) => (p.x === sites[i]!.x && p.y === sites[i]!.y ? [j] : [])));
  const linked = picked !== null && mode === "sites" ? twins(picked) : [];
  const setSite = (i: number, patch: Partial<Site>) => setSites(sites.map((p, j) => (j === i ? { ...p, ...patch } : p)));
  const setAt = (group: number[], x: number, y: number) => setSites(sites.map((p, j) => (group.includes(j) ? { ...p, x, y } : p)));
  const setCorner = (i: number, p: XY) => setCorners(corners.map((q, j) => (j === i ? p : q)));
  const add = (site: Omit<Site, "ch">, one: boolean) => {
    let all = sites;
    (one ? [site.s] : origins.map((_, s) => s)).forEach((s) => (all = [...all, { ...site, s, ch: free(all) }]));
    setSites(all), setPicked(all.findIndex((p, j) => j >= sites.length && p.s === site.s));
  };
  const down = (e: PointerEvent<SVGSVGElement>) => {
    svg.current!.focus();
    const one = e.button === 2;
    setSolo(one);
    const [x, y] = at(e);
    const s = shankAt(x), lx = snap(x - origins[s]!), ly = snap(y);
    if (mode === "sites") {
      const hit = sites.findIndex((p) => Math.hypot(abs(p)[0] - x, p.y - y) < grid / 2 + 3);
      if (hit >= 0) return setPicked(hit), setHeld(one ? [hit] : sites.flatMap((p, j) => (p.x === sites[hit]!.x && p.y === sites[hit]!.y ? [j] : [])));
      return add({ s, x: lx, y: ly }, one);
    }
    // the outline is one shape for every shank, edited at whichever shank is clicked
    const hit = corners.findIndex(([cx, cy]) => Math.hypot(cx - (x - origins[s]!), cy - y) < grid / 2 + 3);
    if (hit === 0 && !closed && corners.length > 2) return setClosed(true), setPicked(0);
    if (hit >= 0) return setPicked(hit), setHeld([hit]);
    if (closed) return setPicked(null);
    setCorners([...corners, [lx, ly]]), setPicked(corners.length);
  };
  const move = (e: PointerEvent<SVGSVGElement>) => {
    if (held === null) return;
    const [x, y] = at(e);
    if (mode === "sites") return setAt(held, snap(x - origins[sites[held[0]!]!.s]!), snap(y));
    setCorner(held[0]!, [snap(x - origins[shankAt(x)]!), snap(y)]);
  };
  const remove = () => {
    if (picked === null) return;
    if (mode === "sites") setSites(sites.filter((_, i) => !linked.includes(i)));
    else setCorners(corners.filter((_, i) => i !== picked)), setClosed(false);
    setPicked(null);
  };
  const pick = (m: Mode) => (setMode(m), setPicked(null));

  // the probe view's dimensions, applied to every shank as it now stands
  const ofShank = (s: number) => sites.filter((p) => p.s === s);
  const shown = ofShank(sel?.s ?? 0);
  const ys = shown.map((p) => p.y).sort((a, b) => a - b);
  const steps = ys.slice(1).map((y, i) => y - ys[i]!).filter((d) => d > 0).sort((a, b) => a - b);
  const spacing = steps.length ? steps[steps.length >> 1]! : null;
  const offset = shown.length ? Math.max(...shown.map((p) => p.x)) - Math.min(...shown.map((p) => p.x)) : null;
  const relay = (f: (p: Site, rank: number) => Site) => {
    const rank = new Map<Site, number>();
    origins.forEach((_, s) => [...ofShank(s)].sort((a, b) => a.y - b.y).forEach((p, r) => rank.set(p, r)));
    setSites(sites.map((p) => f(p, rank.get(p)!))), refit();
  };
  const flip = () => {
    const xs = (s: number) => ofShank(s).map((p) => p.x);
    const lo = origins.map((_, s) => Math.min(...xs(s))), hi = origins.map((_, s) => Math.max(...xs(s)));
    setSites(sites.map((p) => ({ ...p, x: lo[p.s]! + hi[p.s]! - p.x })));
    const [a, b] = [Math.min(...corners.map((c) => c[0])), Math.max(...corners.map((c) => c[0]))];
    setCorners(corners.map(([x, y]) => [a + b - x, y])), setFlipped(!flipped);
  };
  const setShanks = (n: number) => {
    const last = origins.length - 1, gap = pitch ?? 200;
    const grown = Array.from({ length: Math.max(0, n - origins.length) }, (_, k) => origins[last]! + (k + 1) * gap);
    let kept = sites.filter((p) => p.s < n);
    grown.forEach((_, k) => ofShank(last).forEach((p) => (kept = [...kept, { ...p, s: origins.length + k, ch: free(kept) }])));
    setOrigins([...origins.slice(0, n), ...grown]), setSites(kept), setPicked(null);
  };
  const copyShank = (k: number) => {
    const one = ofShank(k), n = one.length;
    setSites(origins.flatMap((_, s) => (s === k ? one : one.map((p) => ({ ...p, s, ch: p.ch + (s - k) * n }))))), setPicked(null);
  };
  const reset = () => (setSites(first.sites), setOrigins(first.origins), setCorners(first.outline), setClosed(first.outline.length > 2), setFlipped(false), setPicked(null), refit());
  const save = () => api.custom(origins.map((_, s) => ofShank(s).map((p): [number, number, number] => [p.x, p.y, p.ch])), origins, closed ? corners : null, `${folder.replace(/\/$/, "")}/${file}.prb`)
    .then((r) => setSaved(r.paths.join(" and ")), (e) => store.set({ error: String(e) }));
  const line = (o: number) => corners.map(([x, y]) => `${x + o},${-y}`).join(" ");

  return (
    <>
      <div className="ssh-dims">
        <button onClick={open}>open .prb…</button>
        <div className="seg">{(["sites", "outline"] as const).map((m) => <button key={m} className={mode === m ? "on" : ""} onClick={() => pick(m)}>{m}</button>)}</div>
        <label>grid µm <NumField value={grid} min={1} onCommit={(v) => v && setGrid(v)} /></label>
        <label>shanks <NumField value={shanks} min={1} step={1} onCommit={(v) => v && setShanks(Math.round(v))} /></label>
        <button title="fit the whole probe in view (pinch or ⌘-scroll zooms, scroll pans)" onClick={() => setView(fit())}>fit</button>
        <span className={twice.size ? "ssh-note ssh-bad" : "ssh-note"}>{sites.length} channels{twice.size > 0 && ` · channel ${[...twice].join(", ")} used twice: saving waits until each is used once`}</span>
      </div>
      <div className="ssh-dims">
        <label title="between shanks, µm">shank pitch <NumField value={pitch} min={0} placeholder="uneven" onCommit={(v) => v !== null && (setOrigins(origins.map((_, s) => s * v)), refit())} /></label>
        <label title="between consecutive sites down each shank, µm">site spacing <NumField value={spacing} min={0} onCommit={(v) => v && relay((p, r) => ({ ...p, y: r * v }))} /></label>
        <label title="sites alternate between two columns this far apart, µm; 0 is one column">column offset <NumField value={offset} min={0} onCommit={(v) => v !== null && relay((p, r) => ({ ...p, x: ((r + Number(flipped)) % 2) * v }))} /></label>
        <button className={flipped ? "chip plain on" : "chip plain"} title="mirror each shank left to right: the sites start on the other side" onClick={flip}>⇋ flip</button>
        <button onClick={reset}>reset</button>
      </div>
      <div className="ssh-dims">
        {sel ? <>
          <b>{linked.length > 1 ? `${linked.length} shanks` : `shank ${sel.s + 1} alone`}</b>
          <label>channel <NumField value={sel.ch} min={0} step={1} onCommit={(v) => v !== null && setSite(picked!, { ch: Math.round(v) })} /></label>
          <label>x µm <NumField value={sel.x} onCommit={(v) => v !== null && (setAt(linked, v, sel.y), refit())} /></label>
          <label>y µm <NumField value={sel.y} onCommit={(v) => v !== null && (setAt(linked, sel.x, v), refit())} /></label>
          <span className="sep" />
          <label>next at Δx <NumField value={step[0]} onCommit={(v) => v !== null && setStep([v, step[1]])} /></label>
          <label>Δy <NumField value={step[1]} onCommit={(v) => v !== null && setStep([step[0], v])} /></label>
          <button onClick={() => (add({ s: sel.s, x: sel.x + step[0], y: sel.y + step[1] }, solo), refit())}>add</button>
          <span className="sep" />
          <button onClick={() => copyShank(sel.s)} title="every other shank takes this one's sites, channels shifted by a shank's worth">copy this shank to all</button>
        </> : corner ? <>
          <b>corner {picked! + 1}</b>
          <label>x µm <NumField value={corner[0]} onCommit={(v) => v !== null && (setCorner(picked!, [v, corner[1]]), refit())} /></label>
          <label>y µm <NumField value={corner[1]} onCommit={(v) => v !== null && (setCorner(picked!, [corner[0], v]), refit())} /></label>
        </> : <span className="ssh-note">select a {mode === "sites" ? "site to set its channel and position" : "corner to set its position"}</span>}
      </div>
      <svg ref={svg} tabIndex={0} className="ssh-probe ssh-canvas" viewBox={`${x0} ${-y1} ${x1 - x0} ${y1 - y0}`}
        onContextMenu={(e) => e.preventDefault()} onPointerDown={down} onPointerMove={move} onPointerUp={() => setHeld(null)} onPointerLeave={() => setHeld(null)}
        onKeyDown={(e) => (e.key === "Delete" || e.key === "Backspace") && (e.stopPropagation(), remove())}>
        <defs>
          <pattern id="ssh-grid" width={grid} height={grid} x={-grid / 2} y={-grid / 2} patternUnits="userSpaceOnUse">
            <circle cx={grid / 2} cy={grid / 2} r={Math.min(1.2, grid / 8)} />
          </pattern>
        </defs>
        <rect x={x0} y={-y1} width={x1 - x0} height={y1 - y0} fill="url(#ssh-grid)" className="ssh-edit" />
        {origins.map((o, s) => (closed
          ? <polygon key={`o${s}`} points={line(o)} className="ssh-outline" />
          : <polyline key={`o${s}`} points={line(o)} className="ssh-outline" />))}
        {mode === "outline" && origins.map((o, s) => corners.map(([x, y], i) => (
          <rect key={`c${s}/${i}`} x={x + o - 4} y={-y - 4} width={8} height={8} className={i === picked ? "ssh-corner on" : "ssh-corner"} />
        )))}
        {sites.map((p, i) => {
          const [x, y] = abs(p);
          return (
            <g key={i} className={mode === "outline" ? "ssh-copy" : twice.has(p.ch) ? "ssh-site twice" : linked.includes(i) ? "ssh-site on" : "ssh-site"}>
              <circle cx={x} cy={-y} r={6} />
              <text x={x + 8} y={-y} className="ssh-ch">{p.ch}</text>
            </g>
          );
        })}
      </svg>
      <div className="ssh-note">{mode === "sites"
        ? "click to add a site on every shank, drag to move it on all; right-click to add, pick or drag on this shank alone; Delete removes (dead channels, left out of the file)"
        : "click to add corners in order, click the first one to close; drag to move, Delete removes a corner; every shank shares the outline"}</div>
      <label>file <input value={file} onChange={(e) => setFile(e.target.value)} />.prb{closed && " + .json (the .prb holds no outline)"}</label>
      <div className="ssh-dims">
        <button disabled={!folder || !sites.length || twice.size > 0} onClick={save}>save {file}.prb</button>
        <button onClick={done}>back to the probe</button>
      </div>
      {saved && <div className="ssh-saved">saved {saved}</div>}
    </>
  );
}
