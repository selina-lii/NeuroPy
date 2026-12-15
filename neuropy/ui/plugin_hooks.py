"""The Qt viewer's hooks a module fills; each is a no-op until it does."""
from __future__ import annotations

from neuropy.plugins import plugins


class QtBaseline:
    """How the CCG panel shows a stored baseline: its pair method's result for the pair, drawn its own way."""

    TAG = ''
    MANAGER = ''   # the pair-job kind holding its per-pair results

    def background(self, val: dict, ccg, bin_size: float):
        """Its fitted background on the CCG's bins, in counts."""
        raise NotImplementedError

    def dress(self, ctx, val: dict, ccg, bin_size: float):
        """The rendered context with its own fit shown in place of the other methods' marks."""
        return ctx

    def estimate(self, val: dict) -> float:
        return val['estimate']

    def readout(self, val: dict | None) -> str:
        """The CS label's text for the current pair."""
        raise NotImplementedError

    def annotation(self, val: dict) -> str:
        """The CS line stamped on an exported PNG."""
        raise NotImplementedError


class PlotTool:
    """A checkable chip in the correlogram row; while on, a click on the plot is its."""

    def chip(self):
        raise NotImplementedError

    def on_click(self, nav, key, pair: tuple, t_ms: float) -> None:
        raise NotImplementedError

    def clear(self, nav, key, pair: tuple) -> None:
        """Drop the pair's marks when the 'clear' chip is pressed."""


class QtPlugin:
    """One module's Qt contributions."""

    BASELINES: tuple[QtBaseline, ...] = ()

    def managers(self, nav, cd, queue) -> list:
        """Pair-job kinds on the shared queue."""
        return []

    def sections(self, nav) -> list:
        """Toolbox sections, after the core ones."""
        return []

    def plot_tools(self) -> list[PlotTool]:
        return []

    def attach(self, window) -> None:
        """Wire its sections, managers and signals once the window is built."""

    def menu(self, menu, window) -> None:
        """Its entries in the Modules menu."""

    def decorate(self, nav, ctx, key, pair: tuple):
        """Every rendered context, its own overlays added."""
        return ctx

    def side_figure(self, panel):
        """A ``draw(fig)`` to show in the waveform panel's place, or None."""
        return None


def qt_plugins() -> tuple[QtPlugin, ...]:
    return tuple(q for p in plugins() if (q := p.qt()) is not None)


def qt_baselines() -> dict[str, QtBaseline]:
    return {b.TAG: b for q in qt_plugins() for b in q.BASELINES}
