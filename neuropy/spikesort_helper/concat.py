import json
import shutil
from pathlib import Path

import pandas as pd
from neuropy.io.openephysio import create_sync_df

from .scan import recordings, stream


def layout(joined: Path) -> tuple[int, float]:
    c = json.loads((joined / "structure.oebin").read_text())["continuous"][0]
    return c["num_channels"], c["sample_rate"]


def boundaries(node: Path, rate: float) -> pd.DataFrame:
    """Each recording's start and stop in the joined file, and the gap of wall time before it."""
    df = create_sync_df(node, sr_dat=rate)
    starts, stops = df[df.Condition == "start"], df[df.Condition == "stop"]
    gaps = (starts.Datetime.values[1:] - stops.Datetime.values[:-1]) / pd.Timedelta(seconds=1)
    return pd.DataFrame({"recording": starts.Recording.values, "wall_start": starts.Datetime.values,
                         "start_s": starts.dat_time.values, "stop_s": stops.dat_time.values, "gap_before_s": [0.0, *gaps]})


def join(node, index: int = 0) -> Path:
    """A record node's recordings, one stream, appended into joined/continuous.dat, with its structure.oebin and boundaries.csv."""
    node = Path(node)
    recs = recordings(node)
    out = node / "joined"
    out.mkdir(exist_ok=True)
    with open(out / "continuous.dat", "wb") as f:
        for r in recs:
            with open(r / "continuous" / stream(r, index)["folder_name"] / "continuous.dat", "rb") as part:
                shutil.copyfileobj(part, f, 1 << 24)
    oebin = json.loads((recs[0] / "structure.oebin").read_text()) | {"continuous": [stream(recs[0], index)]}
    (out / "structure.oebin").write_text(json.dumps(oebin, indent=2))
    boundaries(node, layout(out)[1]).to_csv(out / "boundaries.csv", index=False)
    return out
