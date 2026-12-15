import json

import pandas as pd
from neuropy.core import Epoch

from fake_oe import CHANNELS, RATE, make
from neuropy.spikesort_helper.bad import bad_windows
from neuropy.spikesort_helper.concat import join
from neuropy.spikesort_helper.vault import bad_note, to_vault


def rows(vault, table):
    return [json.loads(l) for l in (vault / "table" / f"{table}.jsonl").read_text().splitlines()]


def test_scan_join_bad(tmp_path):
    node = make(tmp_path / "data")
    vault = tmp_path / "vault"
    to_vault(tmp_path / "data", vault)
    items, links = rows(vault, "items"), rows(vault, "links")
    names = [i["name"] for i in items]
    assert sum(n == "Bad windows" for n in names) == 2
    assert any(n.startswith("continuous · continuous.dat") for n in names)
    assert all((vault / "items" / f"{i['id']}.md").exists() for i in items)
    assert {l["to"] for l in links} <= {i["id"] for i in items}
    assert len({l["to"] for l in links}) == len(links)   # one home per card

    out = join(node)
    edges = pd.read_csv(out / "boundaries.csv")
    assert list(edges.start_s) == [0, 20] and abs(edges.gap_before_s[1] - 60) < 1e-3
    assert (out / "continuous.dat").stat().st_size == 35 * RATE * CHANNELS * 2

    rec2 = node / "experiment1" / "recording2"
    (vault / "items" / f"{bad_note(rec2)}.md").write_text("start-stop reason\n1-2 grooming\n")
    epochs = Epoch.from_file(bad_windows(node, vault, silence=True)).to_dataframe()
    auto = epochs[epochs.label == "auto"]
    assert len(auto) == 1 and 24.5 < auto.start.iloc[0] < 25.1 and 25.4 < auto.stop.iloc[0] < 26
    assert ((epochs.label == "grooming") & (epochs.start == 21) & (epochs.stop == 22)).sum() == 1
    assert (epochs.label == "join").sum() == 1

    before = len(rows(vault, "items"))
    to_vault(tmp_path / "data", vault)
    after = rows(vault, "items")
    assert len(after) == before + 4   # rescan adds joined, boundaries, bad windows and silenced; no duplicates
    assert (vault / "items" / f"{bad_note(rec2)}.md").read_text().endswith("1-2 grooming\n")
