import subprocess

from fastapi import APIRouter
from pydantic import BaseModel
from server.plugins import ServerPlugin

from . import probes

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


def choose(what: str) -> str | None:
    # the browser never hands a page an absolute path: the server, on the same Mac, asks Finder
    r = subprocess.run(["osascript", "-e", f"POSIX path of ({what})"], capture_output=True, text=True)
    return r.stdout.strip() or None


@router.post("/pick-file")
def pick_file():
    return dict(path=choose('choose file with prompt "Open a .prb" of type {"prb", "public.data", "public.text"}'))


@router.post("/pick-folder")
def pick_folder(start: str = ""):
    at = f' default location POSIX file "{start}"' if start else ""
    return dict(path=choose(f'choose folder with prompt "Save the .prb in"{at}'))


plugin = ServerPlugin()
plugin.router = router
