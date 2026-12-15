import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .scan import Node, Recording, Resource, Session, scan

BOARD = {"view": "note", "w": 200, "h": 160}
CARD = {"view": "weblink", "w": 200, "h": 36, "expanded": True}
NOTE = {"view": "note", "w": 220, "h": 160, "expanded": True}


def rid(*key) -> str:
    """A stable 12-character id, so a rescan updates its cards instead of adding new ones."""
    return hashlib.sha1("|".join(map(str, key)).encode()).hexdigest()[:12]


def bad_note(rec: Path) -> str:
    return rid("bad windows", rec)


def write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def read_table(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def write_table(path: Path, rows: dict[str, dict]) -> None:
    write(path, "".join(json.dumps(rows[k], ensure_ascii=False) + "\n" for k in sorted(rows)))


class Vault:
    def __init__(self, folder):
        self.folder = Path(folder)
        (self.folder / "items").mkdir(parents=True, exist_ok=True)
        (self.folder / "table").mkdir(exist_ok=True)
        self.items = read_table(self.folder / "table/items.jsonl")
        self.links = read_table(self.folder / "table/links.jsonl")
        self.now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        meta = self.folder / "vault.json"
        if not meta.exists():
            write(meta, json.dumps({"format": 2, "root": rid("root", self.folder)}, indent=2))
        self.root = json.loads(meta.read_text())["root"]
        self.item(self.root, "Recordings")

    def item(self, id: str, name: str, body: str = "", **fields) -> str:
        # a rescan renames and repoints, and keeps the creation time and the user's text
        self.items[id] = {"created": self.now, **self.items.get(id, {}), "id": id, "name": name, **fields}
        md = self.folder / "items" / f"{id}.md"
        if not md.exists():
            write(md, body)
        return id

    def place(self, board: str, id: str, at: int, look: dict, across: bool) -> None:
        # a card the user moved stays where they put it
        self.links.setdefault(rid("place", board, id), {"id": rid("place", board, id), "kind": "place", "from": board, "to": id,
                                                        "x": at * 240 if across else 0, "y": 0 if across else at * 50, **look})

    def board(self, parent: str, key, name: str, at: int) -> str:
        id = self.item(rid("board", key), name, board=True)
        self.place(parent, id, at, BOARD, True)
        return id

    def files(self, board: str, resources: list[Resource], first: int) -> None:
        for i, r in enumerate(resources):
            self.place(board, self.item(rid("file", r.path), f"{r.kind} · {r.path.name}", url=str(r.path)), first + i, CARD, False)

    def save(self) -> None:
        write_table(self.folder / "table/items.jsonl", self.items)
        write_table(self.folder / "table/links.jsonl", self.links)


def recording_name(r: Recording) -> str:
    return f"{r.path.parent.name}/{r.path.name} · {r.start} · {r.samples / r.rate / 60:.1f} min · {r.channels} ch"


def add_node(v: Vault, parent: str, n: Node, at: int) -> None:
    b = v.board(parent, n.path, n.path.name, at)
    v.files(b, n.files, 0)
    for i, r in enumerate(n.recordings):
        rb = v.board(b, r.path, recording_name(r), i + 1)
        v.place(rb, v.item(bad_note(r.path), "Bad windows", "start-stop reason, in seconds of this recording\n"), 0, NOTE, True)
        v.files(rb, r.resources, 1)


def to_vault(root, folder) -> list[Session]:
    """Write every session under *root* into the Inspoboard vault *folder*: session → record node → recording → files."""
    v = Vault(folder)
    sessions = scan(root)
    for i, s in enumerate(sessions):
        sb = v.board(v.root, s.path, s.path.name, i)
        for j, n in enumerate(s.nodes):
            add_node(v, sb, n, j)
    v.save()
    return sessions
