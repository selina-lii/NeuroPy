import { useState } from "react";
import { store } from "../../src/core/store";
// probe geometry is its own module, probemaker, linked in beside this one
import { ProbeMaker } from "../probemaker";
import { Concat } from "./Concat";

const BRANCHES = { probe: "probe geometry", concat: "file concatenation" } as const;
type Branch = keyof typeof BRANCHES;

/** First a choice of branch, as on the start screen; back steps from a branch to that choice, then to the start. */
export function Helper() {
  const [branch, setBranch] = useState<Branch | null>(null);
  const [seen, setSeen] = useState<Set<Branch>>(new Set());
  const go = (b: Branch) => (setBranch(b), setSeen(new Set([...seen, b])));
  return (
    <div className="ssh">
      <div className="menubar">
        <button onClick={() => (branch ? setBranch(null) : store.set({ tool: null, picker: true }))}>← {branch ? "spike sorting helper" : "start"}</button>
        <b>{branch ? BRANCHES[branch] : "spike sorting helper"}</b>
      </div>
      {!branch && <div className="splash">
        <div className="picker">
          <div className="menu-sec-title">spike sorting helper</div>
          {(Object.keys(BRANCHES) as Branch[]).map((b) => <button key={b} className="chip plain" onClick={() => go(b)}>{BRANCHES[b]}</button>)}
        </div>
      </div>}
      {/* a branch once opened stays mounted: going back and in again keeps its work */}
      {seen.has("probe") && <div hidden={branch !== "probe"} className="ssh-branch"><ProbeMaker /></div>}
      {seen.has("concat") && <div hidden={branch !== "concat"} className="ssh-branch"><Concat /></div>}
    </div>
  );
}
