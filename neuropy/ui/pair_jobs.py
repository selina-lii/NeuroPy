"""Per-pair background jobs: one queue and one worker process shared by every kind."""
from __future__ import annotations

import collections
import multiprocessing as _mp
from typing import TYPE_CHECKING

from pyqtgraph.Qt.QtCore import QObject, Qt, QTimer, Signal as _Signal
from pyqtgraph.Qt.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QMessageBox,
                                    QProgressDialog, QPushButton, QVBoxLayout)

from neuropy.analyses.fit_store import ALL
from neuropy.analyses.pair_methods import RESOLUTIONS, PairMethod, pair_method_worker, run_and_store
from neuropy.analyses.utils import group_display
from neuropy.ui.ui_common import BackgroundTaskRunner
from neuropy.ui.utils import CollapsibleSection, ListPickerButton, ResultsDialog, chip_button, widget_row

if TYPE_CHECKING:
    from neuropy.ui.app_state import AppState

_ALL_SEGS = "all"

# opts: the method's own run options (jitter's njitter)
PairTask = collections.namedtuple('PairTask', ['tag', 'ref', 'tgt', 'res_key', 'bin_size_eff', 'seg_arg', 't0', 't1', 'nd_key', 'opts'])


class PairJobQueue(QObject):
    """Runs queued pair tasks one at a time; each task's ``tag`` names the kind that launches and lands it."""

    status_changed = _Signal(str)   # '' = idle

    def __init__(self, nav: 'AppState', max_queue: int):
        super().__init__()
        self.nav = nav
        self.runner = BackgroundTaskRunner(max_queue=max_queue, use_result_queue=True)
        self.kinds: dict[str, PairJobKind] = {}
        self._timer = QTimer()
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._poll)

    def submit(self, task) -> bool:
        if not self.runner.enqueue(task):
            return False
        self._start_next()
        return True

    def is_full(self) -> bool:
        cap = self.runner._max_queue
        return bool(cap) and self.runner.pending_count() >= cap

    def clear_queue(self) -> int:
        """Remove every pending task but the running one; returns how many."""
        pending = self.runner._pending
        keep = [pending[0]] if self.runner.is_running() and pending else []
        n = len(pending) - len(keep)
        pending.clear()
        pending.extend(keep)
        self._update_status()
        return n

    def _start_next(self):
        if self.runner.pending_count():
            if self.runner.start_next(lambda task, q: self.kinds[task.tag].launch(task, q)) and not self._timer.isActive():
                self._timer.start()
        self._update_status()

    def _poll(self):
        if self.runner.is_running():
            self.runner.poll()   # reads the result off the queue, so the worker can exit
            return
        self._timer.stop()
        completed, result = self.runner.poll()
        if completed is not None:
            self.kinds[completed.tag].land(completed, result or {})
        self._start_next()

    def _update_status(self):
        pending = self.runner._pending
        if not (self.runner.is_running() and pending):
            self.status_changed.emit('')
            return
        task = pending[0]
        kind = self.kinds[task.tag]
        seg = _ALL_SEGS if task.seg_arg is None else task.seg_arg
        more = f" +{len(pending) - 1} queued" if len(pending) > 1 else ''
        self.status_changed.emit(f"{kind.LABEL} [{task.ref},{task.tgt}] {seg}…{more}")


class PairJobKind(QObject):
    """One pair method on the shared queue: runs its worker and puts each result in the method's fit store."""

    METHOD: type[PairMethod] = PairMethod

    completed = _Signal(int, int, str, object)   # ref, tgt, res_key, seg_key
    failed    = _Signal(str)
    colors_changed = _Signal(object)   # the pair whose list colour changed; None = every row

    def __init__(self, nav: 'AppState', cd, queue: PairJobQueue):
        super().__init__()
        self.nav = nav
        self.queue = queue
        self.unviewed: set = set()
        queue.kinds[self.METHOD.TAG] = self
        self.set_cd(cd)

    @property
    def LABEL(self) -> str:
        return self.METHOD.LABEL

    def worker_kwargs(self, task, ccg_data) -> dict:
        """run_pair's keywords for *task*, whose resolution's CCG is *ccg_data*."""
        raise NotImplementedError

    # ── shared ─────────────────────────────────────────────────────────

    def set_cd(self, cd):
        self.cd = cd

    def store(self):
        return self.METHOD.fit_store(self.cd)

    def ccg_data(self, nd_key, res_key: str):
        res = RESOLUTIONS[res_key]
        return self.cd.ccg_for(nd_key.change(resolution=res)) or (self.nav.ccg_data if res == 'lowres' else None)

    def run(self, key, run_lo: bool = True, run_hi: bool = False, **opts):
        """Enqueue *key*'s pair at the current segment, once per asked resolution whose CCG is loaded."""
        label = self.LABEL
        if self.nav.neurons is None:
            QMessageBox.critical(None, label, "No neuron data attached.")
            return
        if self.queue.is_full():
            QMessageBox.warning(None, label, f"Queue full ({self.queue.runner._max_queue}).")
            return
        nd_key = key.nd()
        seg_arg, t0, t1 = self.window(nd_key)
        if not self.METHOD.BY_RESOLUTION:
            run_lo, run_hi = True, False
        for res_key, should_run in (('lo', run_lo), ('hi', run_hi)):
            data = self.ccg_data(nd_key, res_key) if should_run else None
            if data is None:
                if should_run and res_key == 'hi':
                    QMessageBox.warning(None, label, f"High-res CCG not loaded; cannot run hi {label.lower()}.")
                continue
            self.queue.submit(PairTask(self.METHOD.TAG, key.ref, key.tgt, res_key, self.bin_size_eff(data),
                                       seg_arg, t0, t1, nd_key, opts))

    def launch(self, task, q) -> _mp.Process | None:
        data = self.ccg_data(task.nd_key, task.res_key)
        if data is None:
            return None  # signals skip to BackgroundTaskRunner
        return _mp.Process(target=pair_method_worker, daemon=True,
                           args=(q, self.METHOD, self.worker_kwargs(task, data)))

    def seg(self, seg=None) -> str | None:
        """Cache segment key: None for the whole-session 'full' segment, else the appended window's label."""
        nav = self.nav
        if seg is None:
            seg = nav.current_segment
        if isinstance(seg, str):
            return None if seg == _ALL_SEGS or nav.segment_index(seg) <= 0 else seg
        return None if seg <= 0 else str(nav.segment_name(int(seg)))

    def window(self, nd_key) -> tuple:
        """``(seg_arg, t0, t1)`` of the current segment: an appended window runs over its own extent."""
        seg_arg = self.seg()
        src = self.cd.source_config(nd_key, seg_arg) if seg_arg is not None else None
        if src is not None and not isinstance(src.t0, str) and not isinstance(src.t1, str):
            return seg_arg, float(src.t0), float(src.t1)
        return seg_arg, None, None

    def neurons_for_task(self, task):
        """Neurons over the segment's active fragments — a contiguous slice would let the
        run see filtered-out time the real CCG never saw."""
        whole = self.cd.nd.neurons_for(task.nd_key)   # the task's session: the cursor may have moved since enqueue
        if task.seg_arg is None:
            return whole
        src = self.cd.source_config(task.nd_key, task.seg_arg)
        sliced = self.cd.nd.sliced_neurons_for(src) if src is not None else None
        return sliced[0] if sliced is not None else whole

    def bin_size_eff(self, ccg_data) -> float:
        n = ccg_data.ccg.shape[-1]
        return self.cd.conf.duration / (n - 1) if n > 1 else self.cd.conf.bin_size

    def land(self, task, result: dict):
        val = None if result.get('error') else self.METHOD.value(result)
        if val is None:
            self.failed.emit(str(result.get('error') or f"{self.LABEL} worker exited without a result"))
            return
        ref, tgt = int(result['ref']), int(result['tgt'])
        session = str(task.nd_key.session)
        self.store().put(session, (ref, tgt, task.res_key, task.seg_arg or ALL), val)
        self.store().save(session)
        self.unviewed.add((ref, tgt))
        self.completed.emit(ref, tgt, task.res_key, task.seg_arg)
        self.colors_changed.emit((ref, tgt))

    def res_key(self, key) -> str:
        return 'hi' if self.METHOD.BY_RESOLUTION and key.resolution == 'highres' else 'lo'

    def get_result(self, key):
        """The stored value for *key*'s pair at its resolution in the current segment."""
        return self.store().get(str(key.session), key.ref, key.tgt, self.seg() or ALL, self.res_key(key))

    def clear(self, key):
        """Drop *key*'s pair at both resolutions, live and saved."""
        session = str(key.session)
        for rk in ('lo', 'hi'):
            self.store().delete(session, (key.ref, key.tgt, rk, self.seg() or ALL))
        self.store().save(session)
        self.unviewed.discard((key.ref, key.tgt))
        self.colors_changed.emit((key.ref, key.tgt))

    def load_from_cd(self):
        """Recolour the list from the stored results."""
        self.colors_changed.emit(None)

    def on_save(self):
        label = self.LABEL
        try:
            store = self.store()
            counts = {s: len(store.fits(s)) for s in store.sessions()}
            lines = [f"{sum(counts.values())} {label.lower()} pair(s) stored in {store.dir}; each is saved as it lands.", ""]
            lines += [f"  {s}: {n} pair(s)" for s, n in counts.items() if n]
            ResultsDialog.show_report(f"Save {label}", "\n".join(lines))
        except Exception as exc:
            QMessageBox.critical(None, f"Save {label}", f"Save failed:\n{exc}")

    def apply_list_colors(self):
        self.colors_changed.emit(None)

    def mark_viewed(self, ref: int = None, tgt: int = None) -> bool:
        """Mark pair as viewed. Returns True if newly marked."""
        if ref is None or tgt is None:
            inds = self.nav.current_pair_inds
            if inds is None:
                return False
            ref, tgt = int(inds[0]), int(inds[1])
        if (ref, tgt) not in self.unviewed:
            return False
        self.unviewed.discard((ref, tgt))
        self.colors_changed.emit((ref, tgt))
        return True


class PairMethodSection(CollapsibleSection):
    """A pair method's controls: Run, Clear, Save and the resolutions to run; a method adds its own after *opts_widgets*."""

    done = _Signal()   # a run landed or was cleared: the panel rerenders
    _OUTLINE_STYLE = ("QPushButton { border: 1px solid palette(mid); border-radius: 3px; "
                      "padding: 2px 8px; } "
                      "QPushButton:hover { border-color: palette(highlight); }")

    def __init__(self, nav: 'AppState', label: str, parent=None):
        super().__init__(label, parent=parent)
        self.nav = nav
        self.label = label
        self.mgr: PairJobKind | None = None
        self._run_btn = self._outline_button(f"Run {label}", self._run_btn_clicked)
        self.lo_btn = chip_button("lo", checkable=True, checked=True)
        self.hi_btn = chip_button("hi", checkable=True, checked=False)
        self._res_lbl = QLabel("Resolution:")
        self.body_layout.addLayout(widget_row(
            *self.opts_widgets(), self._run_btn,
            self._outline_button("Clear", self._clear_btn_clicked),
            self._outline_button("Save", lambda: self.mgr.on_save()),
            self._res_lbl, self.lo_btn, self.hi_btn, spacing=4))

    def opts_widgets(self) -> list:
        """Widgets ahead of the Run button; run_opts reads them."""
        return []

    def run_opts(self) -> dict:
        return {}

    def set_mgr(self, mgr: PairJobKind):
        self.mgr = mgr
        for chip in (self._res_lbl, self.lo_btn, self.hi_btn):   # one result serves both resolutions
            chip.setVisible(mgr.METHOD.BY_RESOLUTION)
        mgr.completed.connect(lambda *_: self.done.emit())
        mgr.queue.status_changed.connect(lambda text: self.set_running(text.startswith(mgr.LABEL)))

    def _outline_button(self, label: str, slot) -> QPushButton:
        button = QPushButton(label)
        button.setStyleSheet(self._OUTLINE_STYLE)
        button.clicked.connect(slot)
        return button

    def set_running(self, running: bool):
        self._run_btn.setText(f"Queue {self.label}" if running else f"Run {self.label}")

    def _run_btn_clicked(self):
        if self.mgr is None or self.nav.current_pair_inds is None or self.nav.ccg_data is None:
            return
        run_hi = self.hi_btn.isChecked()
        self.mgr.run(self.nav.get_complete_key(), run_lo=self.lo_btn.isChecked() or not run_hi, run_hi=run_hi,
                     **self.run_opts())

    def _clear_btn_clicked(self):
        if self.mgr is not None and self.nav.current_pair_inds is not None:
            self.mgr.clear(self.nav.get_complete_key())
            self.done.emit()


class PairBatchDialog(QDialog):
    """Run a pair method over sessions x conn-types x segments, optionally limited to pair groups."""

    def __init__(self, nav, method: type[PairMethod], parent=None):
        super().__init__(parent)
        self.nav = nav
        self.method = method
        self.setWindowTitle(f"Run {method.LABEL} Batch")
        self.resize(520, 300)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Results key on (session, conn-type, segment); running another "
                             "group later merges into the same store."))

        self._sess = self._picker(lay, "Sessions", self._sessions(), "sessions",
                                  [nav.current_session_str])
        self._ct   = self._picker(lay, "Conn types", self._conn_types(), "conn types",
                                  [nav.key.type_label()])
        self._seg  = self._picker(lay, "Segments", nav.cd.available_segments(nav.key),
                                  "segments", [_ALL_SEGS])
        self._grp  = self._picker(lay, "Groups", nav.sd.groups.pickable_groups(), "groups", [],
                                  select_all_when_empty=False, display=group_display)
        lay.addWidget(QLabel("No group selected = every screened pair."))

        row = QHBoxLayout()
        self._opts = {}
        for name, (choices, default) in method.BATCH_OPTIONS.items():
            row.addWidget(QLabel(f"{name}:"))
            combo = self._opts[name] = QComboBox()
            combo.addItems([str(c) for c in choices])
            combo.setCurrentText(str(default))
            row.addWidget(combo)
        self._hi = QCheckBox("High resolution")
        self._hi.setVisible(method.BY_RESOLUTION)
        row.addWidget(self._hi)
        row.addStretch()
        lay.addLayout(row)

        btns = QHBoxLayout()
        run = QPushButton("Run"); run.clicked.connect(self._run_btn)
        close = QPushButton("Close"); close.clicked.connect(self.reject)
        btns.addStretch(); btns.addWidget(run); btns.addWidget(close)
        lay.addLayout(btns)

    def _picker(self, lay, title: str, items: list, plural: str, selected: list,
                select_all_when_empty: bool = True, display=None) -> ListPickerButton:
        """A batch has no row above it, so nothing to follow: followable stays off."""
        p = ListPickerButton(title, [str(i) for i in items], plural=plural,
                             select_all_when_empty=select_all_when_empty, display=display)
        if selected:
            p.set_selected([str(s) for s in selected])
        lay.addWidget(p)
        return p

    def _sessions(self) -> list:
        return sorted({str(k.session) for k in self.nav.cd.ptr})

    def _conn_types(self) -> list:
        return sorted({k.type_label() for k in self.nav.cd.ptr})

    def _ptr_keys(self) -> list:
        sessions, cts = set(self._sess.selected), set(self._ct.selected)
        return [k for k in sorted(self.nav.cd.ptr, key=str)
                if str(k.session) in sessions and k.type_label() in cts]

    def _jobs(self) -> list:
        """(ptr_key, segment, group) triples this run covers; group None = all screened."""
        groups = self._grp.selected or [None]
        return [(k, seg, g) for k in self._ptr_keys()
                for seg in self._seg.selected for g in groups]

    def _run_btn(self):
        nav, jobs, label = self.nav, self._jobs(), self.method.LABEL
        if not jobs:
            QMessageBox.information(self, label, "Nothing selected.")
            return
        opts = {name: int(combo.currentText()) for name, combo in self._opts.items()}
        res_key = 'hi' if self._hi.isChecked() else 'lo'
        dlg = QProgressDialog(f"{label}: {len(jobs)} block(s)…", "Stop", 0, len(jobs), self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.show()
        total, failed = 0, []
        for i, (key, seg, grp) in enumerate(jobs):
            if dlg.wasCanceled():
                break
            dlg.setLabelText(f"{key.session} {key.type_label()} {seg}"
                             + (f" [{grp}]" if grp else ""))
            dlg.setValue(i)
            QApplication.processEvents()
            try:
                total += run_and_store(nav.cd, nav.sd, self.method, key, seg, group=grp, res_key=res_key,
                                       progress=lambda s: (print(f"[{self.method.TAG}] {s}", flush=True),
                                                           QApplication.processEvents()), **opts)
            except Exception as exc:
                failed.append(f"{key.session} {key.type_label()} {seg}: {exc}")
        dlg.close()
        lines = [f"Stored {total} pair result(s) over {len(jobs)} block(s).",
                 f"Saved to {self.method.fit_store(nav.cd).dir}"]
        if failed:
            lines += ["", f"{len(failed)} block(s) failed:"] + [f"  {f}" for f in failed]
        ResultsDialog.show_report(f"{label} Batch", "\n".join(lines))
