#!/usr/bin/env python
"""Launch neuromap (inspo) — API on :8765, web on :5174 — and open it; it restarts the API when it dies or its code changes; Ctrl-C stops both."""
import argparse
import json
import os
import pathlib
import subprocess
import time
import urllib.request
import webbrowser

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--neuromap', type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2] / 'neuromap', help='neuromap checkout (default: beside NeuroPy)')
ap.add_argument('--neuropy', help='NeuroPy checkout for the API (default: beside neuromap)')
ap.add_argument('--probemaker', help='probemaker checkout, the probe geometry module (default: beside neuromap)')
ap.add_argument('--python', help='Python with NeuroPy installed (default: ~/miniforge3/envs/NeuroPy2/bin/python, else python3)')
ARGS = ap.parse_args()
NEUROMAP = ARGS.neuromap.resolve()
SERVER_ARGS = [a for k in ('neuropy', 'python') if getattr(ARGS, k) for a in (f'--{k}', str(pathlib.Path(getattr(ARGS, k)).resolve()) if k == 'neuropy' else getattr(ARGS, k))]
WEB_PORT = os.environ.get('NEUROMAP_WEB_PORT', '5174')
API = f"http://127.0.0.1:{os.environ.get('NEUROMAP_API_PORT', '8765')}/api"


def up(url):
    try:
        return urllib.request.urlopen(url, timeout=1).status == 200
    except OSError:
        return False


def open_project():
    try:
        return json.load(urllib.request.urlopen(f'{API}/projects', timeout=2))['open']
    except OSError:
        return None


def code_stamp():
    return max(f.stat().st_mtime for f in (NEUROMAP / 'server').glob('*.py'))


def clean():
    """Everything a previous run left: its launcher, API and web server; -9 because a graceful stop waits on fit builds."""
    for pattern in ('run_inspo_gui.py', 'uvicorn server.app:app', f'{NEUROMAP.name}/web/node_modules/.bin/vite'):
        for pid in subprocess.run(['pgrep', '-f', pattern], capture_output=True, text=True).stdout.split():
            if int(pid) != os.getpid():
                os.kill(int(pid), 9)


def start_server(project):
    subprocess.run(['pkill', '-9', '-f', 'uvicorn server.app:app'])
    proc = subprocess.Popen(['./run_server.sh', *SERVER_ARGS], cwd=NEUROMAP, start_new_session=True)
    while not up(f'{API}/projects'):
        if proc.poll() is not None:
            return start_server(project)
        time.sleep(0.5)
    if project:
        # the page asks the open project for everything: reopen the one it had
        urllib.request.urlopen(urllib.request.Request(f'{API}/open/{project}', method='POST'), timeout=600)
    return proc


def stop(proc):
    os.killpg(proc.pid, 9)
    proc.wait()


if __name__ == '__main__':
    clean()
    server = start_server(None)
    if not (NEUROMAP / 'web' / 'node_modules').exists():
        subprocess.run(['npm', 'install'], cwd=NEUROMAP / 'web', check=True)
    web_env = {**os.environ, **{f'{k.upper()}_ROOT': str(pathlib.Path(getattr(ARGS, k)).resolve()) for k in ('neuropy', 'probemaker') if getattr(ARGS, k)}}
    web = subprocess.Popen(['npm', 'run', 'dev'], cwd=NEUROMAP / 'web', start_new_session=True, env=web_env)
    try:
        while not up(f'http://localhost:{WEB_PORT}'):
            time.sleep(0.5)
        webbrowser.open(f'http://localhost:{WEB_PORT}')
        stamp, project = code_stamp(), None
        while web.poll() is None:
            time.sleep(2)
            project = open_project() or project
            if server.poll() is not None or code_stamp() != stamp:
                print(f'[inspo] restarting the API ({"code changed" if server.poll() is None else "it stopped"})', flush=True)
                if server.poll() is None:
                    stop(server)
                stamp, server = code_stamp(), start_server(project)
    except KeyboardInterrupt:
        pass
    finally:
        stop(server)
        stop(web)
