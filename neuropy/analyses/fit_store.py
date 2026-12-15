"""Per-pair fit results: one shard per (store, session), and the only code that reads or writes them."""
from __future__ import annotations

import fcntl
import os
import shutil
import time
from contextlib import contextmanager

import numpy as np

VERSION = 2
BACKUP_DAYS = 3
ALL = 'all'   # the whole session's segment label


class FitStore:
    """One store's fits keyed ``(ref, tgt, res, segment)`` per session; positions follow the session's neuron list."""

    def __init__(self, root: str, tag: str, ids_of):
        self.tag = tag
        self.dir = os.path.join(root, tag)
        self.ids_of = ids_of          # session -> neuron ids in position order
        self._held: dict = {}         # session -> (mtime, fits, history, failed)
        self._dirty: dict = {}        # session -> {key: value | None}; None deletes
        self._dirty_failed: dict = {} # session -> {key: record | None}; None clears

    def path(self, session: str) -> str:
        return os.path.join(self.dir, f'{session}.npy')

    def sessions(self) -> list:
        return sorted(f[:-4] for f in os.listdir(self.dir) if f.endswith('.npy')) if os.path.isdir(self.dir) else []

    def fits(self, session: str) -> dict:
        """``{(ref, tgt, res, segment): value}``, re-read whenever another process rewrote the shard."""
        return self._fresh(session)[1]

    def get(self, session: str, ref: int, tgt: int, segment: str = ALL, res: str = 'lo') -> dict | None:
        return self.fits(session).get((int(ref), int(tgt), res, segment))

    def stamp(self, session: str) -> float | None:
        """The shard's version: whatever was built from its fits is stale once this changes."""
        return self._fresh(session)[0]

    def history(self, session: str, key: tuple) -> list:
        """The runs *key* held before its current one, oldest first."""
        return self._fresh(session)[2].get(key, [])

    def failed(self, session: str) -> dict:
        """``{key: {'error', 'at'}}``: pairs whose fit was tried and failed, kept apart from the fits."""
        return self._fresh(session)[3]

    def fail(self, session: str, key: tuple, error: str) -> None:
        rec = dict(error=error, at=time.time())
        self.failed(session)[key] = rec
        self._dirty_failed.setdefault(session, {})[key] = rec

    def put(self, session: str, key: tuple, value: dict) -> None:
        value.setdefault('at', time.time())
        value.setdefault('origin', self.tag)
        self.fits(session)[key] = value
        self._dirty.setdefault(session, {})[key] = value
        self.failed(session).pop(key, None)
        self._dirty_failed.setdefault(session, {})[key] = None

    def delete(self, session: str, key: tuple) -> None:
        self.fits(session).pop(key, None)
        self._dirty.setdefault(session, {})[key] = None

    def save(self, session: str) -> None:
        """Apply this process's changes onto the shard as it is on disk now; a replaced run moves to history."""
        changes, fails = self._dirty.pop(session, {}), self._dirty_failed.pop(session, {})
        if not changes and not fails:
            return
        os.makedirs(self.dir, exist_ok=True)
        with self._locked(session):
            fits, history, failed = self._read(session)
            self._backup(session)
            for key, value in changes.items():
                old = fits.pop(key, None)
                if old is not None and old is not value and old.get('at') != (value or {}).get('at'):
                    history.setdefault(key, []).append(old)
                if value is not None:
                    fits[key] = value
            for key, rec in fails.items():
                failed.pop(key, None)
                if rec is not None:
                    failed[key] = rec
            self._write(session, fits, history, failed)
            self._held[session] = (os.path.getmtime(self.path(session)), fits, history, failed)

    def _fresh(self, session: str) -> tuple:
        path = self.path(session)
        mtime = os.path.getmtime(path) if os.path.isfile(path) else None
        held = self._held.get(session)
        if held is None or held[0] != mtime:
            fits, history, failed = self._read(session)
            fits.update({k: v for k, v in self._dirty.get(session, {}).items() if v is not None})
            for k in [k for k, v in self._dirty.get(session, {}).items() if v is None]:
                fits.pop(k, None)
            for k, rec in self._dirty_failed.get(session, {}).items():
                failed.pop(k, None)
                if rec is not None:
                    failed[k] = rec
            held = self._held[session] = (mtime, fits, history, failed)
        return held

    def _read(self, session: str) -> tuple:
        path = self.path(session)
        if not os.path.isfile(path):
            return {}, {}, {}
        d = np.load(path, allow_pickle=True).item()
        if d.get('version') != VERSION:
            raise ValueError(f"{path}: shard version {d.get('version')}, expected {VERSION}; run scripts/migrate_fit_stores.py")
        move = self._remap(session, d['neuron_ids'])
        return tuple({move(k): v for k, v in d.get(part, {}).items()} for part in ('fits', 'history', 'failed'))   # shards before failures were kept have none

    def _remap(self, session: str, saved_ids):
        """Keys at the positions the session's neuron list has now; a fitted neuron gone from it is an error."""
        now = [int(i) for i in self.ids_of(session)]
        saved = [int(i) for i in saved_ids]
        if saved == now:
            return lambda k: k
        at = {nid: i for i, nid in enumerate(now)}
        gone = sorted(set(saved) - set(at))
        if gone:
            raise ValueError(f"{self.tag}/{session}: fitted neurons {gone[:10]} are no longer in the session")
        return lambda k: (at[saved[k[0]]], at[saved[k[1]]], *k[2:])

    def _write(self, session: str, fits: dict, history: dict, failed: dict) -> None:
        path = self.path(session)
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            np.save(f, dict(version=VERSION, session=session, neuron_ids=[int(i) for i in self.ids_of(session)],
                            fits=fits, history=history, failed=failed), allow_pickle=True)
        os.replace(tmp, path)

    def _backup(self, session: str) -> None:
        """One copy per day before the day's first write; copies older than BACKUP_DAYS go, history keeps every run."""
        path = self.path(session)
        if not os.path.isfile(path):
            return
        today = path + time.strftime('.bak_%Y%m%d')
        if not os.path.exists(today):
            shutil.copy2(path, today)
        cutoff = time.strftime('%Y%m%d', time.localtime(time.time() - BACKUP_DAYS * 86400))
        prefix = os.path.basename(path) + '.bak_'
        for f in os.listdir(self.dir):
            if f.startswith(prefix) and len(f) == len(prefix) + 8 and f[len(prefix):] < cutoff:
                os.remove(os.path.join(self.dir, f))

    @contextmanager
    def _locked(self, session: str):
        with open(os.path.join(self.dir, f'{session}.lock'), 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
