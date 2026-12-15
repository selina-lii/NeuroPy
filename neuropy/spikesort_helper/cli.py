import argparse

from .bad import bad_windows
from .concat import join
from .vault import to_vault


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m neuropy.spikesort_helper")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="write recordings under ROOT into an Inspoboard vault")
    s.add_argument("root"), s.add_argument("--vault", required=True)
    j = sub.add_parser("join", help="join a record node's recordings into NODE/joined")
    j.add_argument("node"), j.add_argument("--stream", type=int, default=0)
    b = sub.add_parser("bad", help="automatic + hand-marked bad windows of NODE/joined")
    b.add_argument("node"), b.add_argument("--vault"), b.add_argument("--silence", action="store_true"), b.add_argument("--thresh", type=float, default=4)
    a = p.parse_args()
    if a.cmd == "scan":
        to_vault(a.root, a.vault)
    elif a.cmd == "join":
        print(join(a.node, a.stream))
    else:
        print(bad_windows(a.node, a.vault, a.silence, thresh=a.thresh))
