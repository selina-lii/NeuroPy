import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from server.plugins import ServerPlugin

from . import concat

router = APIRouter(prefix="/api/spikesort")


def choose(prompt: str, start: str = "") -> str | None:
    """A native folder dialog on the server's own screen: the browser never hands a page an absolute path."""
    if sys.platform == "darwin":
        at = f' default location POSIX file "{start}"' if start else ""
        cmd = ["osascript", "-e", f'POSIX path of (choose folder with prompt "{prompt}"{at})']
    elif os.environ.get("DISPLAY") and shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", f"--title={prompt}", "--directory", *([f"--filename={start.rstrip('/')}/"] if start else [])]
    else:
        raise HTTPException(501, "no file dialog on this machine (a server without a screen, or no zenity): type the path instead")
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or None


@router.post("/pick-folder")
def pick_folder(prompt: str, start: str = ""):
    return dict(path=choose(prompt, start))


@router.get("/concat/pieces")
def pieces(root: str):
    return concat.pieces(root)


@router.get("/concat/look")
def look(rec: str, stream: int = 0):
    return concat.look(Path(rec), stream)


class Join(BaseModel):
    node: str
    stream: int = 0
    keep: list[str]


@router.post("/concat/join")
def join(body: Join):
    out = concat.join(body.node, body.stream, body.keep)
    return dict(path=str(out), boundaries=pd.read_csv(out / "boundaries.csv").to_dict("records"))


plugin = ServerPlugin()
plugin.router = router
