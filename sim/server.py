"""Live viewer server (stdlib only).

    uv run python -m sim.server                 # then open http://localhost:8765
    uv run python -m sim.server --load runs/x.npz --set ecology.capacity=300

The ecosystem runs in one background thread. Browsers receive ~30 snapshots/s
over Server-Sent Events and send commands with POST /control; commands are
queued and applied by the sim thread between frames, so nothing races it.

Endpoints:
    GET  /            viewer (static files from web/)
    GET  /init        static world + sensor layout (rebuilt on restart)
    GET  /schema      every setting with its current value
    GET  /stream      snapshots
    POST /control     {cmd: pause|speed|turbo|select|settings|reset|save, ...}
"""

import argparse
import copy
import json
import queue
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import SimConfig, apply, schema
from .ecology import Ecosystem
from .run import parse_overrides

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
FPS = 30
WEIGHTS_EVERY = 10   # frames between full weight snapshots of the selected brain
CHART_EVERY = 10
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}


class SimHost:
    def __init__(self, eco: Ecosystem):
        self.commands = queue.Queue()
        self.cond = threading.Condition()
        self.frame, self.frame_id = b"{}", 0
        self.paused, self.speed, self.turbo = False, 1, False
        self.msg = ""
        self.wv = 0
        self._install(eco)

    def _install(self, eco):
        self.eco = eco
        self.cfg = eco.cfg
        self.sel_slot = self.sel_uid = None
        self._weights_due = True
        self.wv += 1
        info = eco.static_info()
        info["wv"] = self.wv
        self.init_bytes = json.dumps(info).encode()
        self.schema_bytes = json.dumps(schema(self.cfg)).encode()

    # ---------------------------------------------------------------- commands
    def _apply(self, c):
        cmd = c.get("cmd")
        if cmd == "pause":
            self.paused = bool(c.get("value", not self.paused))
        elif cmd == "speed":
            self.speed = max(1, min(int(c.get("value", 1)), 64))
            self.turbo = False
        elif cmd == "turbo":
            self.turbo = bool(c.get("value", not self.turbo))
        elif cmd == "select":
            slot = c.get("slot")
            self.sel_slot = None if slot is None else int(slot)
            self.sel_uid = int(self.eco.uid[self.sel_slot]) if slot is not None else None
            self._weights_due = True
        elif cmd == "settings":
            changed = apply(self.cfg, c.get("values", {}), live_only=True)
            self.schema_bytes = json.dumps(schema(self.cfg)).encode()
            self.msg = f"applied {len(changed)} live setting(s)" if changed else "no live changes"
        elif cmd == "reset":
            cfg = copy.deepcopy(self.cfg)   # keep current settings, then apply pending ones
            apply(cfg, c.get("values", {}))
            self._install(Ecosystem(cfg))
            self.msg = "restarted with current settings"
        elif cmd == "save":
            path = ROOT / "runs" / f"{self.eco.name}-t{self.eco.world.tick}.npz"
            path.parent.mkdir(exist_ok=True)
            self.eco.save(path)
            self.msg = f"saved runs/{path.name}"

    # ---------------------------------------------------------------- loop
    def run(self):
        period = 1 / FPS
        n = 0
        while True:
            t0 = time.perf_counter()
            try:
                while not self.commands.empty():
                    self._apply(self.commands.get_nowait())
                if not self.paused:
                    if self.turbo:
                        while time.perf_counter() - t0 < period * 0.9:
                            self.eco.step()
                    else:
                        for _ in range(self.speed):
                            self.eco.step()
                self._publish(n)
            except Exception:
                traceback.print_exc()
                self.msg = "error - see server log"
                self.paused = True
            n += 1
            dt = time.perf_counter() - t0
            if dt < period:
                time.sleep(period - dt)

    def _selected(self):
        """Slot of the selected individual, or None once it has died (slots get reused)."""
        s = self.sel_slot
        if s is None or not self.eco.world.alive[s] or self.eco.uid[s] != self.sel_uid:
            self.sel_slot = self.sel_uid = None
            return None
        return s

    def _publish(self, n):
        eco = self.eco
        snap = {"wv": self.wv, "paused": self.paused, "speed": self.speed, "turbo": self.turbo,
                "tick": eco.world.tick, "msg": self.msg, "status": eco.status(),
                **eco.world.dynamic_info()}
        s = self._selected()
        if s is not None:
            weights = self._weights_due or n % WEIGHTS_EVERY == 0
            snap["sel"] = eco.agent_info(s)
            snap["brain"] = eco.inspect(s, weights=weights)
            self._weights_due = False
        if n % CHART_EVERY == 0:
            snap["chart"] = eco.chart()
        data = json.dumps(snap, default=str).encode()
        with self.cond:
            self.frame, self.frame_id = data, self.frame_id + 1
            self.cond.notify_all()


def make_handler(host: SimHost):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/stream":
                return self._stream()
            if path == "/init":
                return self._send(host.init_bytes, "application/json")
            if path == "/schema":
                return self._send(host.schema_bytes, "application/json")
            f = (WEB / (path.lstrip("/") or "index.html")).resolve()
            if f.parent == WEB and f.suffix in TYPES and f.is_file():
                return self._send(f.read_bytes(), TYPES[f.suffix] + "; charset=utf-8")
            self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path != "/control":
                return self._send(b"not found", "text/plain", 404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                host.commands.put(json.loads(self.rfile.read(n) or b"{}"))
            except json.JSONDecodeError:
                return self._send(b'{"ok":false}', "application/json", 400)
            self._send(b'{"ok":true}', "application/json")

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            while True:
                with host.cond:
                    host.cond.wait_for(lambda: host.frame_id != last, timeout=5)
                    data, last = host.frame, host.frame_id
                try:
                    self.wfile.write(b"data: " + data + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", action="append", metavar="GROUP.FIELD=VALUE")
    p.add_argument("--load")
    a = p.parse_args()

    if a.load:
        eco = Ecosystem.load(a.load)
        apply(eco.cfg, parse_overrides(a.set), live_only=True)
    else:
        cfg = SimConfig(seed=a.seed)
        apply(cfg, parse_overrides(a.set))
        eco = Ecosystem(cfg)
    host = SimHost(eco)
    threading.Thread(target=host.run, daemon=True).start()
    server = ThreadingHTTPServer((a.host, a.port), make_handler(host))
    server.daemon_threads = True
    print(f"viewer: http://localhost:{a.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
