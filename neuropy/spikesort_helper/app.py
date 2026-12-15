"""The spike sort helper as its own app: a board of the recordings in the browser, with the look of Inspoboard.

    python -m neuropy.spikesort_helper app [vault folder]

A small local server (Python standard library only, so it runs in any NeuroPy environment, macOS or Linux) serves
`board/` and a JSON API. Only this computer can reach it (127.0.0.1), and each call needs the token of the link that
it opens. The boards are an Inspoboard vault (`vault.py`), so the same folder also opens in Inspoboard.

It writes only in a vault that it made (or an empty folder), and in the record node folders that you run a tool on.
"""

import json
import secrets
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .vault import read_table, rid, write, write_table

HERE = Path(__file__).resolve().parent / "board"
STATIC = {"/": ("index.html", "text/html"), "/board.js": ("board.js", "text/javascript"), "/board.css": ("board.css", "text/css")}
# the data folder last scanned into each vault, so a join or bad-windows run can rescan it
CONFIG = Path.home() / ".config" / "neuropy" / "spikesort_helper.json"


def own_vault(path: Path) -> None:
    """The vault folder must be empty, or a vault that this tool made (its root id comes from its path)."""
    meta = path / "vault.json"
    if meta.exists():
        if json.loads(meta.read_text()).get("root") != rid("root", path):
            raise ValueError(f"{path} is a vault that this tool did not make. Choose an empty folder: the tool never writes in your other vaults.")
    elif path.exists() and any(e.name != ".DS_Store" for e in path.iterdir()):
        raise ValueError(f"{path} is not empty and not a vault of this tool. Choose an empty folder.")


def folder(text, what: str) -> Path:
    path = Path(str(text or "").strip()).expanduser()
    if not str(text or "").strip():
        raise ValueError(f"Choose the {what}.")
    if not path.is_dir():
        raise ValueError(f"{path} is not a folder.")
    return path.resolve()


class Config:
    def __init__(self, path: Path = CONFIG):
        self.path = path

    def read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def data_root(self, vault: Path) -> str | None:
        return self.read().get("roots", {}).get(str(vault))

    def set_data_root(self, vault: Path, root: Path) -> None:
        data = self.read()
        data.setdefault("roots", {})[str(vault)] = str(root)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write(self.path, json.dumps(data, indent=2))


class Helper:
    """What the API does. One vault at a time; one tool run at a time."""

    def __init__(self, vault: Path | None = None, config: Config | None = None):
        self.lock = threading.Lock()
        self.config = config or Config()
        self.vault: Path | None = None
        self.job = {"running": False, "label": "", "ok": None, "message": "", "error": ""}
        if vault is not None:
            self.open(vault)

    # the vault ------------------------------------------------------------------------------------------------------
    def open(self, path) -> dict:
        path = Path(str(path).strip()).expanduser().resolve()
        if path.exists() and not path.is_dir():
            raise ValueError(f"{path} is not a folder.")
        own_vault(path)
        self.vault = path
        return self.state()

    def need_vault(self) -> Path:
        if self.vault is None:
            raise ValueError("Open a vault folder first.")
        return self.vault

    def tables(self):
        v = self.need_vault()
        return read_table(v / "table/items.jsonl"), read_table(v / "table/links.jsonl")

    def root_id(self) -> str | None:
        meta = self.need_vault() / "vault.json"
        return json.loads(meta.read_text())["root"] if meta.exists() else None

    def state(self) -> dict:
        v = self.vault
        return {"vault": str(v) if v else None, "root": self.root_id() if v else None,
                "data": self.config.data_root(v) if v else None, "job": dict(self.job)}

    def board(self, id: str | None) -> dict:
        items, links = self.tables()
        root = self.root_id()
        id = id or root
        if id is None:
            return {"id": None, "name": "", "trail": [], "cards": [], "node": None}
        homes = {l["to"]: l["from"] for l in links.values() if l.get("kind") == "place"}
        trail, at = [], id
        while at is not None and at not in [t["id"] for t in trail]:
            trail.insert(0, {"id": at, "name": items.get(at, {}).get("name", "")})
            at = homes.get(at)
        counts: dict[str, int] = {}
        for l in links.values():
            if l.get("kind") == "place":
                counts[l["from"]] = counts.get(l["from"], 0) + 1
        cards, node = [], None
        for l in links.values():
            if l.get("kind") != "place" or l.get("from") != id or l["to"] not in items:
                continue
            it = items[l["to"]]
            kind = "board" if it.get("board") else "file" if it.get("url") else "note"
            card = {"link": l["id"], "id": it["id"], "name": it.get("name", ""), "kind": kind, "x": l.get("x", 0), "y": l.get("y", 0),
                    "w": l.get("w", 200), "h": l.get("h", 60), "url": it.get("url"), "count": counts.get(it["id"], 0)}
            if kind == "note":
                md = self.vault / "items" / f"{it['id']}.md"
                card["text"] = md.read_text() if md.exists() else ""
            if kind == "file" and it.get("name", "").startswith("settings ·"):
                node = str(Path(it["url"]).parent)   # a record node board: its settings file sits in the node folder
            cards.append(card)
        cards.sort(key=lambda c: (c["y"], c["x"]))
        return {"id": id, "name": items.get(id, {}).get("name", ""), "trail": trail, "cards": cards, "node": node}

    def move(self, link: str, x: float, y: float) -> None:
        v = self.need_vault()
        with self.lock:
            links = read_table(v / "table/links.jsonl")
            if link not in links or links[link].get("kind") != "place":
                raise ValueError("That card is not on a board any more. Reload.")
            links[link]["x"], links[link]["y"] = round(float(x)), round(float(y))
            write_table(v / "table/links.jsonl", links)

    def text(self, id: str, text: str) -> None:
        v = self.need_vault()
        items = read_table(v / "table/items.jsonl")
        it = items.get(id)
        if it is None or it.get("board") or it.get("url"):
            raise ValueError("Only a note can be edited.")
        with self.lock:
            write(v / "items" / f"{id}.md", text)

    # the tools ------------------------------------------------------------------------------------------------------
    def run(self, body: dict) -> dict:
        tool = body.get("tool")
        if tool == "scan":
            v, root = self.need_vault(), folder(body.get("data"), "data folder (Open Ephys sessions)")
            own_vault(v)
            work, label = (lambda: self.scan(root)), "Reading the recordings…"
        elif tool == "join":
            node, stream = folder(body.get("node"), "record node folder"), int(body.get("stream") or 0)
            work, label = (lambda: self.join(node, stream)), "Joining the recordings (this can take minutes)…"
        elif tool == "bad":
            node = folder(body.get("node"), "record node folder")
            if not (node / "joined" / "boundaries.csv").exists():
                raise ValueError("Join this record node first.")
            silence, thresh = bool(body.get("silence")), float(body.get("thresh") or 4)
            work, label = (lambda: self.bad(node, silence, thresh)), "Looking for bad windows…"
        else:
            raise ValueError(f'No tool "{tool}".')
        with self.lock:
            if self.job["running"]:
                raise ValueError("A tool is still running.")
            self.job = {"running": True, "label": label, "ok": None, "message": "", "error": ""}
        threading.Thread(target=self.finish, args=(work,), daemon=True).start()
        return dict(self.job)

    def finish(self, work) -> None:
        try:
            message, ok, error = work(), True, ""
        except Exception as e:  # shown in the page, whole
            message, ok, error = str(e) or type(e).__name__, False, traceback.format_exc()
        with self.lock:
            self.job = {"running": False, "label": "", "ok": ok, "message": message, "error": error}

    def scan(self, root: Path) -> str:
        from .vault import to_vault

        v = self.need_vault()
        with self.lock:
            sessions = to_vault(root, v)
        self.config.set_data_root(v, root)
        if not sessions:
            return f'No Open Ephys session ("Record Node …" folder) in {root}.'
        recs = sum(len(n.recordings) for s in sessions for n in s.nodes)
        return f"{len(sessions)} session{'' if len(sessions) == 1 else 's'}, {recs} recordings. A rescan keeps your notes and where you moved the cards."

    def rescan(self) -> str:
        """After a tool wrote files: the cards of its outputs (if the data folder of this vault is known)."""
        root = self.config.data_root(self.vault) if self.vault else None
        if root and Path(root).is_dir():
            self.scan(Path(root))
            return " The boards show the new files."
        return ""

    def join(self, node: Path, stream: int) -> str:
        import pandas as pd

        from .concat import join

        out = join(node, stream)
        n = len(pd.read_csv(out / "boundaries.csv"))
        size = (out / "continuous.dat").stat().st_size / 2**30
        return f"{n} recordings joined: {out / 'continuous.dat'} ({size:.2f} GB), with structure.oebin and boundaries.csv." + self.rescan()

    def bad(self, node: Path, silence: bool, thresh: float) -> str:
        from neuropy.core import Epoch

        from .bad import bad_windows

        out = bad_windows(node, self.vault, silence, thresh=thresh)
        epochs = Epoch.from_file(out).to_dataframe()
        parts = ", ".join(f"{n} {label}" for label, n in epochs.label.value_counts().items())
        silenced = f" Silenced copy: {node / 'silenced' / 'continuous.dat'}." if silence else ""
        return f"{len(epochs)} windows ({parts or 'none'}) saved in {out}.{silenced}" + self.rescan()

    # the folder chooser ---------------------------------------------------------------------------------------------
    @staticmethod
    def listing(path: str | None) -> dict:
        at = Path(path).expanduser() if path else (Path.home())
        at = at.resolve()
        if not at.is_dir():
            raise ValueError(f"{at} is not a folder.")
        try:
            dirs = sorted((e.name for e in at.iterdir() if e.is_dir() and not e.name.startswith(".")), key=str.lower)
        except PermissionError:
            dirs = []
        return {"path": str(at), "parent": str(at.parent) if at.parent != at else None, "dirs": dirs}


def handler(helper: Helper, token: str, port_of):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet: errors go to the page
            pass

        def allowed(self) -> bool:
            host = self.headers.get("Host", "")
            return host in (f"127.0.0.1:{port_of()}", f"localhost:{port_of()}")

        def reply(self, code: int, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def handle_any(self, method: str):
            if not self.allowed():
                return self.reply(403, {"error": "Wrong host."})
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if method == "GET" and url.path in STATIC:
                name, kind = STATIC[url.path]
                return self.reply(200, (HERE / name).read_bytes(), kind)
            if not url.path.startswith("/api/"):
                return self.reply(404, {"error": "Not found."})
            if not secrets.compare_digest(self.headers.get("X-Token", ""), token):
                return self.reply(403, {"error": "Wrong token. Open the link that the app printed."})
            body = {}
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
            try:
                route = (method, url.path[5:])
                if route == ("GET", "state"):
                    result = helper.state()
                elif route == ("POST", "open"):
                    result = helper.open(body.get("vault", ""))
                elif route == ("GET", "board"):
                    result = helper.board(query.get("id"))
                elif route == ("POST", "move"):
                    helper.move(body["link"], body["x"], body["y"])
                    result = {}
                elif route == ("POST", "text"):
                    helper.text(body["id"], body.get("text", ""))
                    result = {}
                elif route == ("POST", "run"):
                    result = helper.run(body)
                elif route == ("GET", "job"):
                    result = dict(helper.job)
                elif route == ("GET", "list"):
                    result = helper.listing(query.get("path"))
                else:
                    return self.reply(404, {"error": "Not found."})
            except Exception as e:
                return self.reply(400, {"error": str(e) or type(e).__name__})
            return self.reply(200, result)

        def do_GET(self):
            self.handle_any("GET")

        def do_POST(self):
            self.handle_any("POST")

    return Handler


def serve(vault=None, port: int = 0, browser: bool = True, helper: Helper | None = None):
    """Starts the server; returns (server, url). `serve_forever` is the caller's (see main)."""
    helper = helper or Helper(Path(vault) if vault else None)
    token = secrets.token_urlsafe(16)
    box = {}
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(helper, token, lambda: box["port"]))
    box["port"] = server.server_address[1]
    url = f"http://127.0.0.1:{box['port']}/?t={token}"
    server.token = token
    if browser:
        webbrowser.open(url)
    return server, url


def main(vault=None, port: int = 0, browser: bool = True) -> None:
    server, url = serve(vault, port, browser)
    print(f"Spike sort helper: {url}\n(Open that link if no browser window opened. Ctrl+C stops it.)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
