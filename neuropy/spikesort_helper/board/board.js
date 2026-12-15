// The spike sort helper page (app.py serves it). Plain JS: no build step.
// A board shows its cards where they are in the vault; drag a card to move it (saved on drop), click a board card to
// open it, drag the background to pan, Ctrl/⌘ + wheel (or pinch) to zoom.
"use strict";

const TOKEN = new URLSearchParams(location.search).get("t") || "";
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

async function api(path, body) {
  const response = await fetch(`/api/${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { "X-Token": TOKEN, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({ error: `${response.status}` }));
  if (!response.ok) throw new Error(data.error || `${response.status}`);
  return data;
}

function toast(text) {
  const box = $("toast");
  box.textContent = text;
  box.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (box.hidden = true), 2500);
}

// ---- state -------------------------------------------------------------------------------------------------------
let state = { vault: null, root: null, data: null, job: null };
let current = null; // the board shown
const views = new Map(); // board id → { x, y, zoom }
let view = { x: 40, y: 40, zoom: 1 };

function boardId() {
  return new URLSearchParams(location.hash.slice(1)).get("b") || null;
}

function go(id) {
  location.hash = id ? `b=${id}` : "";
}

window.addEventListener("hashchange", () => void show());

// ---- the board ---------------------------------------------------------------------------------------------------
function applyView() {
  $("world").style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.zoom})`;
}

function fit(cards) {
  if (cards.length === 0) return { x: 40, y: 40, zoom: 1 };
  const left = Math.min(...cards.map((c) => c.x));
  const top = Math.min(...cards.map((c) => c.y));
  return { x: 40 - left, y: 40 - top, zoom: 1 };
}

async function show() {
  if (current) views.set(current.id, view);
  if (!state.vault) {
    renderEmpty("Open a vault folder (top right): an empty folder, or one that this tool made.");
    return;
  }
  try {
    current = await api(`board${boardId() ? `?id=${encodeURIComponent(boardId())}` : ""}`);
  } catch (error) {
    renderEmpty(error.message);
    return;
  }
  view = views.get(current.id) || fit(current.cards);
  renderTrail();
  renderCards();
  if (current.node) $("node").value = current.node;
}

function renderEmpty(text) {
  $("world").replaceChildren();
  $("trail").replaceChildren();
  const empty = $("empty");
  empty.textContent = text;
  empty.hidden = false;
}

function renderTrail() {
  const trail = $("trail");
  trail.replaceChildren();
  current.trail.forEach((step, index) => {
    if (index > 0) trail.append(el("span", "sep", "›"));
    const button = el("button", "", step.name || "Recordings");
    button.title = step.name;
    button.onclick = () => go(index === 0 ? null : step.id);
    trail.append(button);
  });
}

function renderCards() {
  const world = $("world");
  world.replaceChildren();
  const empty = $("empty");
  empty.hidden = current.cards.length > 0;
  if (current.cards.length === 0)
    empty.textContent = current.id === null ? "No boards yet. Choose the data folder on the right and press Scan." : "This board is empty.";
  for (const card of current.cards) world.append(cardNode(card));
  applyView();
}

function cardNode(card) {
  const node = el("div", `card ${card.kind === "board" ? "board-card" : card.kind}`);
  Object.assign(node.style, { left: `${card.x}px`, top: `${card.y}px`, width: `${card.w}px`, height: `${card.h}px` });
  if (card.kind === "board") {
    node.append(el("div", "card-title", card.name));
    node.append(el("div", "card-sub", `${card.count} card${card.count === 1 ? "" : "s"}`));
    node.title = "Click to open. Drag to move.";
  } else if (card.kind === "file") {
    const title = el("div", "card-title", card.name);
    title.title = card.url;
    const copy = el("button", "copy", "⧉");
    copy.title = "Copy the path";
    copy.onclick = async (event) => {
      event.stopPropagation();
      try {
        await navigator.clipboard.writeText(card.url);
        toast("Path copied.");
      } catch {
        prompt("The path:", card.url);
      }
    };
    node.append(title, copy);
  } else {
    node.append(el("div", "card-title", card.name));
    const text = el("textarea");
    text.value = card.text || "";
    text.spellcheck = false;
    text.onblur = async () => {
      if (text.value === card.text) return;
      try {
        await api("text", { id: card.id, text: text.value });
        card.text = text.value;
        toast("Note saved.");
      } catch (error) {
        toast(error.message);
      }
    };
    node.append(text);
  }
  dragging(node, card);
  return node;
}

/** Drag a card (saved on drop); a click without a move opens a board card. */
function dragging(node, card) {
  node.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || event.target.closest("textarea, button")) return;
    event.stopPropagation();
    const start = { x: event.clientX, y: event.clientY, cx: card.x, cy: card.y };
    let moved = false;
    node.setPointerCapture(event.pointerId);
    const move = (e) => {
      const dx = (e.clientX - start.x) / view.zoom;
      const dy = (e.clientY - start.y) / view.zoom;
      if (!moved && Math.hypot(dx, dy) < 3) return;
      moved = true;
      node.classList.add("dragging");
      card.x = Math.round(start.cx + dx);
      card.y = Math.round(start.cy + dy);
      node.style.left = `${card.x}px`;
      node.style.top = `${card.y}px`;
    };
    const up = async () => {
      node.removeEventListener("pointermove", move);
      node.removeEventListener("pointerup", up);
      node.classList.remove("dragging");
      if (!moved) {
        if (card.kind === "board") go(card.id);
        return;
      }
      try {
        await api("move", { link: card.link, x: card.x, y: card.y });
      } catch (error) {
        toast(error.message);
      }
    };
    node.addEventListener("pointermove", move);
    node.addEventListener("pointerup", up);
  });
}

// pan and zoom
$("board").addEventListener("pointerdown", (event) => {
  if (event.button !== 0 && event.button !== 1) return;
  const board = $("board");
  const start = { x: event.clientX, y: event.clientY, vx: view.x, vy: view.y };
  board.setPointerCapture(event.pointerId);
  board.classList.add("panning");
  const move = (e) => {
    view.x = start.vx + e.clientX - start.x;
    view.y = start.vy + e.clientY - start.y;
    applyView();
  };
  const up = () => {
    board.removeEventListener("pointermove", move);
    board.removeEventListener("pointerup", up);
    board.classList.remove("panning");
  };
  board.addEventListener("pointermove", move);
  board.addEventListener("pointerup", up);
});

$("board").addEventListener(
  "wheel",
  (event) => {
    if (event.target.closest("textarea")) return;
    event.preventDefault();
    if (event.ctrlKey || event.metaKey) {
      const rect = $("board").getBoundingClientRect();
      const px = event.clientX - rect.left;
      const py = event.clientY - rect.top;
      const zoom = Math.min(3, Math.max(0.2, view.zoom * Math.exp(-event.deltaY * 0.01)));
      view.x = px - ((px - view.x) * zoom) / view.zoom;
      view.y = py - ((py - view.y) * zoom) / view.zoom;
      view.zoom = zoom;
    } else {
      view.x -= event.deltaX;
      view.y -= event.deltaY;
    }
    applyView();
  },
  { passive: false },
);

// ---- the vault and the tools -------------------------------------------------------------------------------------
function renderState() {
  $("vault").textContent = state.vault || "No vault open";
  $("vault").title = state.vault || "";
  if (state.data && !$("data").value) $("data").value = state.data;
  renderJob(state.job);
}

function renderJob(job) {
  const box = $("job");
  const running = !!(job && job.running);
  for (const id of ["run-scan", "run-join", "run-bad"]) $(id).disabled = running;
  if (!job || (!job.running && job.ok === null)) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  box.className = `job${job.ok === false ? " error" : ""}`;
  box.replaceChildren();
  if (job.running) box.append(el("div", "", `⏳ ${job.label}`));
  else {
    box.append(el("div", "", job.message));
    if (job.error) box.append(el("pre", "", job.error));
  }
}

async function runTool(body) {
  try {
    renderJob(await api("run", body));
  } catch (error) {
    renderJob({ running: false, ok: false, message: error.message, error: "" });
    return;
  }
  await poll();
}

/** Waits for the running tool, then shows its result and the boards again (a tool can add cards). */
async function poll() {
  for (;;) {
    await new Promise((resolve) => setTimeout(resolve, 700));
    const job = await api("job");
    renderJob(job);
    if (!job.running) break;
  }
  state = await api("state");
  renderState();
  await show();
}

$("run-scan").onclick = () => void runTool({ tool: "scan", data: $("data").value });
$("run-join").onclick = () => void runTool({ tool: "join", node: $("node").value, stream: $("stream").value });
$("run-bad").onclick = () => void runTool({ tool: "bad", node: $("node").value, thresh: $("thresh").value, silence: $("silence").checked });

// ---- the folder chooser (the server lists the folders: works the same on macOS and Linux) -------------------------
function choose(title, start) {
  return new Promise((resolve) => {
    const dialog = $("chooser");
    $("chooser-title").textContent = title;
    const path = $("chooser-path");
    const list = $("chooser-list");
    const load = async (at) => {
      try {
        const found = await api(`list${at ? `?path=${encodeURIComponent(at)}` : ""}`);
        path.value = found.path;
        list.replaceChildren();
        if (found.parent) {
          const up = el("button", "", "↑ ..");
          up.onclick = () => void load(found.parent);
          list.append(up);
        }
        for (const name of found.dirs) {
          const button = el("button", "", `📁 ${name}`);
          button.onclick = () => void load(`${found.path.replace(/\/$/, "")}/${name}`);
          list.append(button);
        }
      } catch (error) {
        toast(error.message);
      }
    };
    path.onkeydown = (event) => event.key === "Enter" && void load(path.value);
    const close = (value) => {
      dialog.hidden = true;
      resolve(value);
    };
    $("chooser-cancel").onclick = () => close(null);
    $("chooser-ok").onclick = () => close(path.value);
    dialog.hidden = false;
    void load(start || null);
  });
}

for (const button of document.querySelectorAll("[data-choose]")) {
  button.onclick = async () => {
    const input = $(button.dataset.choose);
    const chosen = await choose("Choose a folder", input.value || state.data);
    if (chosen) input.value = chosen;
  };
}

$("open-vault").onclick = async () => {
  const chosen = await choose("Open a vault folder (empty, or made by this tool)", state.vault);
  if (!chosen) return;
  try {
    state = await api("open", { vault: chosen });
    views.clear();
    current = null;
    renderState();
    go(null);
    await show();
  } catch (error) {
    toast(error.message);
  }
};

// ---- start -------------------------------------------------------------------------------------------------------
(async () => {
  try {
    state = await api("state");
  } catch (error) {
    renderEmpty(error.message);
    return;
  }
  renderState();
  await show();
  if (state.job && state.job.running) void poll();
})();
