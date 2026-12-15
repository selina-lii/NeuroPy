#!/usr/bin/env python
"""Standalone CCG Review GUI launcher: python scripts/run_ccg_gui.py [--project P] [--session S] [--data DIR]; a separate process so app.exec() never blocks a Jupyter kernel."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
import PySide6
from neuropy.analyses.ms_connectivity import (build_project, open_project,
                                              projects_on_disk)

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--project', help="project to open (default: the last used), e.g. 'test2'")
ap.add_argument('--session', help="session to show (default: the last used), e.g. 'RatK_Day2'")
ap.add_argument('--data', help='sessions root that notebooks/subjects.py reads (default: ~/Documents/ms_synchrony/bapun)')
# known args only: jitter's spawned workers re-import this file under their own argv
ARGS = ap.parse_known_args()[0]
if ARGS.data:
    os.environ['MS_SYNCHRONY_DATA'] = str(Path(ARGS.data).expanduser().resolve())

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
import subjects  # noqa: E402  notebooks/subjects.py registers the sessions

# Point Qt at PySide6's bundled plugins: a parent kernel can leave QT_* stale or
# empty, and Qt then fails with 'Could not find the Qt platform plugin "cocoa"'.
for var in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_PLUGIN_PATH"):
    os.environ.pop(var, None)
plugins = os.path.join(os.path.dirname(PySide6.__file__), "Qt", "plugins")
if os.path.isdir(plugins):
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugins
    os.environ["QT_PLUGIN_PATH"] = plugins

# Qt-dependent imports must follow the plugin-path fix above.
from pyqtgraph.Qt.QtWidgets import QApplication
from neuropy.ui.ccg_ui import CCGReviewUI, UIStates
from neuropy.ui.dialogs import AddProjectDialog
from neuropy.ui import explore
from placefields_exploratory import export_group_ccgs   # TEMPORARY: stats-test CCG export button

# Guard required: jitter spawns worker processes, and spawn re-imports __main__.
# Without it every jitter task re-runs this file — reloading sessions and a second UI.
if __name__ == '__main__':
    export_group_ccgs.install()
    sess = subjects.nsd.allsess + subjects.sd.allsess
    app = QApplication.instance() or QApplication([])   # the empty-project dialog needs one
    if not projects_on_disk():
        spec = AddProjectDialog.show(None)
        if spec is None:
            raise SystemExit("No project to open.")
        _, cd, _ = build_project(*spec)
    else:
        _, cd, _ = open_project(ARGS.project or UIStates.last_project() or None, sess)
    ui = CCGReviewUI.launch(cd, ARGS.session)
    explore.install(ui)
    ui.raise_()
    app.exec()
