import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from server.plugins import ServerPlugin

from . import concat, probes

router = APIRouter(prefix="/api/spikesort")


class Save(BaseModel):
    source: str
    maker: str
    name: str
    path: str
    dims: probes.Dims
    wiring: str | None = None


@router.get("/probes")
def catalog(refresh: bool = False):
    return probes.catalog(refresh)


@router.get("/probes/layout")
def layout(source: str, maker: str, name: str, pitch: float | None = None, spacing: float | None = None, stagger: float | None = None, flip: bool = False, wiring: str | None = None):
    return probes.layout(source, maker, name, probes.Dims(pitch=pitch, spacing=spacing, stagger=stagger, flip=flip), wiring)


@router.get("/probes/open")
def opened(path: str):
    return probes.opened(path)


@router.post("/probes/save")
def save(body: Save):
    return dict(path=probes.save(body.source, body.maker, body.name, body.path, body.dims, body.wiring))


class Custom(BaseModel):
    shanks: list[list[tuple[float, float, int]]]
    origins: list[float]
    outline: list[tuple[float, float]] | None
    path: str


@router.post("/probes/custom")
def custom(body: Custom):
    return dict(paths=probes.custom(body.shanks, body.origins, body.outline, body.path))


def choose(prompt: str, folder: bool, start: str = "") -> str | None:
    """A native file dialog on the server's own screen: the browser never hands a page an absolute path."""
    if sys.platform == "darwin":
        at = f' default location POSIX file "{start}"' if start else ""
        what = f'choose folder with prompt "{prompt}"{at}' if folder else f'choose file with prompt "{prompt}" of type {{"prb", "public.data", "public.text"}}{at}'
        cmd = ["osascript", "-e", f"POSIX path of ({what})"]
    elif os.environ.get("DISPLAY") and shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", f"--title={prompt}", *(["--directory"] if folder else ["--file-filter=*.prb"]),
               *([f"--filename={start.rstrip('/')}/"] if start else [])]
    else:
        raise HTTPException(501, "no file dialog on this machine (a server without a screen, or no zenity): type the path instead")
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or None


@router.post("/pick-file")
def pick_file():
    return dict(path=choose("Open a .prb", folder=False))


@router.post("/pick-folder")
def pick_folder(start: str = "", prompt: str = "Save the .prb in"):
    return dict(path=choose(prompt, folder=True, start=start))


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
