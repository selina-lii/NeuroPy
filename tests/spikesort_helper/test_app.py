import json
import time
import urllib.error
import urllib.request
from threading import Thread

import pytest

from fake_oe import make
from neuropy.spikesort_helper.app import Config, Helper, serve
from neuropy.spikesort_helper.vault import bad_note


def call(url, token, path, body=None):
    req = urllib.request.Request(f"{url}/api/{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"X-Token": token, "Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def wait(url, token):
    for _ in range(600):
        job = call(url, token, "job")
        if not job["running"]:
            return job
        time.sleep(0.1)
    raise TimeoutError


@pytest.fixture
def app(tmp_path):
    helper = Helper(tmp_path / "vault", Config(tmp_path / "config.json"))
    server, link = serve(port=0, browser=False, helper=helper)
    Thread(target=server.serve_forever, daemon=True).start()
    yield link.split("/?")[0], server.token, tmp_path
    server.shutdown()
    server.server_close()


def test_board_drag_note_rescan(app):
    url, token, tmp = app
    node = make(tmp / "data")
    call(url, token, "run", {"tool": "scan", "data": str(tmp / "data")})
    assert wait(url, token)["ok"]

    root = call(url, token, "board")
    session = next(c for c in root["cards"] if c["kind"] == "board")
    node_board = call(url, token, f"board?id={session['id']}")["cards"][0]
    inside = call(url, token, f"board?id={node_board['id']}")
    assert inside["node"] == str(node.resolve())
    assert [t["id"] for t in inside["trail"]] == [root["id"], session["id"], node_board["id"]]

    # drag a card, write a bad window into a note
    recording = next(c for c in inside["cards"] if c["kind"] == "board")
    call(url, token, "move", {"link": recording["link"], "x": 555, "y": 777})
    note = next(c for c in call(url, token, f"board?id={recording['id']}")["cards"] if c["kind"] == "note")
    call(url, token, "text", {"id": note["id"], "text": "start-stop reason\n1-2 grooming\n"})

    # join: the app rescans the data folder, the moved card and the note stay
    call(url, token, "run", {"tool": "join", "node": str(node)})
    assert wait(url, token)["ok"]
    again = call(url, token, f"board?id={node_board['id']}")
    moved = next(c for c in again["cards"] if c["id"] == recording["id"])
    assert (moved["x"], moved["y"]) == (555, 777)
    assert any(c["name"].startswith("boundaries") for c in again["cards"])
    assert note["id"] in {bad_note(r) for r in (node / "experiment1").glob("recording*")}
    assert (tmp / "vault" / "items" / f"{note['id']}.md").read_text().endswith("1-2 grooming\n")

    call(url, token, "run", {"tool": "bad", "node": str(node)})
    job = wait(url, token)
    assert job["ok"], job["error"]
    assert "grooming" in job["message"]


def test_refuses_wrong_token_and_other_vaults(app):
    url, token, tmp = app
    with pytest.raises(urllib.error.HTTPError) as e:
        call(url, "nope", "state")
    assert e.value.code == 403
    other = tmp / "other"
    other.mkdir()
    (other / "notes.md").write_text("mine")
    with pytest.raises(urllib.error.HTTPError) as e:
        call(url, token, "open", {"vault": str(other)})
    assert e.value.code == 400
    assert call(url, token, "list?path=" + str(tmp))["dirs"]
