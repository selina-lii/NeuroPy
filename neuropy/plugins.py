"""Modules installed beside NeuroPy, found through the 'neuropy.plugins' entry point; core reads their hooks, never their names."""
from __future__ import annotations

from functools import cache
from importlib.metadata import entry_points

import numpy as np


class StoredBaseline:
    """A baseline method whose CS is a value stored per pair in a fit store, not a metric over CCG bins."""

    TAG = ''
    LABEL = ''
    EXPLANATION = ''

    def stores(self, cd) -> list:
        """Fit stores on disk this method's CS can read; the first is its own."""
        return [self.TAG]

    def store(self, name: str) -> str:
        return name or self.TAG

    def cs_grid(self, cd, key, store: str, scale: np.ndarray) -> np.ndarray:
        """``[ref, tgt]`` CS in *key*'s segment, the stored estimate on the norms' scale; NaN where a pair has none."""
        return cd.fit_grid(self.store(store), key, 'estimate') / scale

    def keep(self, cd, session: str, segment: str, store: str, values: dict) -> dict:
        """A failed fit is no connection; a never-fitted pair has no value."""
        failed = cd.fits(self.store(store)).failed(session)
        return {k: v if np.isfinite(v) else 0.0 for k, v in values.items()
                if np.isfinite(v) or (k.ref, k.tgt, 'lo', segment) in failed}

    def interval(self, cd, session: str, ref: int, tgt: int, segment: str, store: str) -> tuple | None:
        fit = cd.fits(self.store(store)).get(session, ref, tgt, segment)
        return tuple(fit['interval']) if fit and fit['interval'] else None


class Plugin:
    """One module's contributions; every hook is empty by default."""

    NAME = ''
    BASELINES: tuple[StoredBaseline, ...] = ()

    def qt(self):
        """Its Qt hooks (a neuropy.ui.plugin_hooks.QtPlugin), or None without a Qt front end."""
        return None


@cache
def plugins() -> tuple[Plugin, ...]:
    return tuple(ep.load() for ep in sorted(entry_points(group='neuropy.plugins'), key=lambda ep: ep.name))


def stored_baselines() -> dict[str, StoredBaseline]:
    return {b.TAG: b for p in plugins() for b in p.BASELINES}
