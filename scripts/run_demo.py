#!/usr/bin/env python3
"""Safe one-command local demo runner for LearnAIWithTung (port 5700)."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / ".runtime"
STATE_FILE = RUNTIME_DIR / "demo_state.json"
LOG_FILE = RUNTIME_DIR / "demo.log"
HOST = "127.0.0.1"
PORT = 5700
CANONICAL_URL = f"http://localhost:{PORT}"
APP_MARKER = "Học AI cùng Tùng"


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def check_app_identity(url: str) -> tuple[bool, int]:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
            return (APP_MARKER in body or "Learn AI with Tung" in body), resp.status
    except Exception:
        return False, 0


def get_windows_process_cmdline(pid: int) -> str | None:
    if os.name != "nt":
        proc_file = Path(f"/proc/{pid}/cmdline")
        if proc_file.exists():
            return proc_file.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        return None
    ps = (
        f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}' -ErrorAction SilentlyContinue; "
        "if ($p) { $p.CommandLine }"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    cmd = res.stdout.strip()
    return cmd if cmd else None


def is_owned_process(state: dict[str, object]) -> bool:
    pid = state.get("pid")
    marker = str(state.get("marker", ""))
    if not isinstance(pid, int) or pid <= 0:
        return False
    cmdline = get_windows_process_cmdline(pid)
    if not cmdline:
        return False
    return marker in cmdline or str(ROOT) in cmdline or "run_demo.py" in cmdline


def read_state() -> dict[str, object] | None:
    if not STATE_FILE.exists():
        return None
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def clear_state() -> None:
    if STATE_FILE.exists():
        STATE_FILE.unlink()


def terminate_pid(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def cmd_status() -> int:
    state = read_state()
    port_busy = is_port_open(HOST, PORT)
    if state and is_owned_process(state) and port_busy:
        ok, code = check_app_identity(f"http://{HOST}:{PORT}")
        print(
            json.dumps(
                {
                    "status": "RUNNING" if ok else "UNHEALTHY",
                    "pid": state["pid"],
                    "mode": state.get("mode"),
                    "port": PORT,
                    "url": CANONICAL_URL,
                    "httpStatus": code,
                    "startedAt": state.get("startedAt"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if ok else 1

    if state and not is_owned_process(state):
        clear_state()

    if port_busy:
        print(f"STATUS: Port {PORT} is occupied by an external process NOT managed by run_demo.py.")
        return 1

    print(f"STATUS: STOPPED (port {PORT} is free).")
    return 0


def cmd_stop() -> int:
    state = read_state()
    if not state:
        if is_port_open(HOST, PORT):
            print(f"REFUSED: Port {PORT} is occupied by an unrelated process. Not killing it.")
            return 1
        print("STOPPED: No managed demo server is running.")
        return 0

    if not is_owned_process(state):
        clear_state()
        print("CLEANED: Removed stale state file (process no longer owned or no longer exists).")
        return 0

    pid = int(state["pid"])  # type: ignore[arg-type]
    terminate_pid(pid)
    deadline = time.time() + 6.0
    while time.time() < deadline and is_port_open(HOST, PORT):
        time.sleep(0.2)
    clear_state()
    print(f"STOPPED: Gracefully terminated managed server (PID {pid}) on port {PORT}.")
    return 0


def ensure_node_and_deps(rebuild: bool, dev_mode: bool) -> None:
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
    node_cmd = shutil.which("node")
    if not node_cmd or not npm_cmd:
        raise RuntimeError("Không tìm thấy Node.js hoặc npm trong PATH.")

    if not (ROOT / "node_modules").exists():
        print("Đang cài đặt frontend dependencies (npm ci)...")
        subprocess.run([npm_cmd, "ci"], cwd=str(ROOT), check=True)

    dist_index = ROOT / "dist" / "index.html"
    search_idx = ROOT / "src" / "generated" / "search-index.json"
    stale_dist = (
        dist_index.exists()
        and search_idx.exists()
        and search_idx.stat().st_mtime > dist_index.stat().st_mtime
    )
    if not dev_mode and (rebuild or not dist_index.exists() or stale_dist):
        print("Đang build phiên bản production (npm run build)...")
        subprocess.run([npm_cmd, "run", "build"], cwd=str(ROOT), check=True)


def serve_static_forever(dist_dir: Path) -> None:
    """Internal static HTTP server on 127.0.0.1:5700."""
    os.chdir(str(dist_dir))

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer((HOST, PORT), QuietHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def cmd_start(rebuild: bool, dev_mode: bool, no_open: bool) -> int:
    state = read_state()
    if state and is_owned_process(state) and is_port_open(HOST, PORT):
        ok, _ = check_app_identity(f"http://{HOST}:{PORT}")
        if ok:
            print(f"Demo server đang chạy sẵn tại {CANONICAL_URL} (PID {state['pid']}).")
            if not no_open:
                webbrowser.open(CANONICAL_URL)
            return 0

    if is_port_open(HOST, PORT):
        print(
            f"ERROR: Cổng {PORT} đang được tiến trình khác sử dụng. "
            "run_demo.py sẽ không tự động dừng tiến trình ngoài dự án.",
            file=sys.stderr,
        )
        return 1

    clear_state()
    ensure_node_and_deps(rebuild=rebuild, dev_mode=dev_mode)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

    marker = "learnaiwithtung-demo-server"
    log_fh = open(LOG_FILE, "w", encoding="utf-8")

    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS

    if dev_mode:
        npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
        cmd = [npm_cmd, "run", "dev"]
        mode_name = "dev"
    else:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--_serve-dist", marker]
        mode_name = "production-static"

    proc = subprocess.Popen(
        cmd,  # type: ignore[arg-type]
        cwd=str(ROOT),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )

    deadline = time.time() + 15.0
    ready = False
    while time.time() < deadline:
        if is_port_open(HOST, PORT):
            ok, _ = check_app_identity(f"http://{HOST}:{PORT}")
            if ok:
                ready = True
                break
        if proc.poll() is not None:
            break
        time.sleep(0.25)

    if not ready:
        terminate_pid(proc.pid)
        print(f"ERROR: Server không thể khởi động trên cổng {PORT}. Xem log tại {LOG_FILE}", file=sys.stderr)
        return 1

    STATE_FILE.write_text(
        json.dumps(
            {
                "pid": proc.pid,
                "port": PORT,
                "mode": mode_name,
                "marker": marker if not dev_mode else str(ROOT),
                "url": CANONICAL_URL,
                "startedAt": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"LearnAIWithTung đang chạy tại: {CANONICAL_URL} (PID {proc.pid}, mode={mode_name})")
    if not no_open:
        webbrowser.open(CANONICAL_URL)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe local demo runner for LearnAIWithTung (port 5700).")
    parser.add_argument("--status", action="store_true", help="Check demo server status.")
    parser.add_argument("--stop", action="store_true", help="Stop managed demo server.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild production bundle before starting.")
    parser.add_argument("--dev", action="store_true", help="Run Vite dev server on port 5700.")
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically.")
    parser.add_argument("--_serve-dist", nargs="?", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._serve_dist is not None:
        serve_static_forever(ROOT / "dist")
        return 0
    if args.status:
        return cmd_status()
    if args.stop:
        return cmd_stop()
    return cmd_start(rebuild=args.rebuild, dev_mode=args.dev, no_open=args.no_open)


if __name__ == "__main__":
    sys.exit(main())
