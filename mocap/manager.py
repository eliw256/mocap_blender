"""Mocap control panel: every live server and webcam on this machine, in one page.

  .venv/bin/python -m mocap.manager                 http://127.0.0.1:8760

- Servers: finds every running `mocap.live` process (any checkout or worktree), shows its port,
  body mode, checkout and branch, session status, rate, delay, person and whether Blender is
  connected, and links to its viewer. Start a new server (port, body=pipeline|student, which
  checkout, optionally straight onto a webcam) or stop one (SIGTERM, then SIGKILL after 10 s).
- Sessions: start a webcam or video session on any server, or stop it, through that server's own
  HTTP API (/session/start, /session/stop; this page proxies them, the servers send no CORS headers).
- Webcams: every /dev/video* capture node with its name and the process holding it; "Find webcams"
  also asks each idle server to look again (GET /cameras/rescan, on servers that have it).

Servers started here log to <checkout>/reviews/live/servers/<port>.log (tail it from the page).
Only processes whose command line is `-m mocap.live` can be stopped from here.

  GET /state.json                         servers, webcams, checkouts
  GET /server/start?port=&body=&checkout=&camera=&fps=
  GET /server/stop?port=
  GET /server/log?port=&n=80
  GET /proxy?port=&path=/session/start%3Fsource%3Dcamera...   forward a GET to a server
  GET /webcams/rescan
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VIEWPORT_PORT = 8770                  # Blender's live link default: stopping it asks twice


class ApiError(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


# ------------------------------------------------------------------ discovery
def _cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
    except OSError:
        return []


def _is_live(argv):
    return any(argv[i] == "-m" and argv[i + 1] == "mocap.live" for i in range(len(argv) - 1))


def _arg(argv, name, default=None):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def _branch(path):
    try:
        return subprocess.run(["git", "-C", path, "branch", "--show-current"], capture_output=True, text=True,
                              timeout=2).stdout.strip() or "(detached)"
    except Exception:
        return "?"


def live_processes():
    """[{pid, port, body, checkout, argv}] for every mocap.live process."""
    out = []
    for d in glob.glob("/proc/[0-9]*"):
        pid = int(os.path.basename(d))
        argv = _cmdline(pid)
        if not _is_live(argv):
            continue
        try:
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            cwd = "?"
        out.append({"pid": pid, "port": int(_arg(argv, "--port", 8770)), "body": _arg(argv, "--body", "pipeline"),
                    "checkout": cwd, "argv": argv})
    return sorted(out, key=lambda p: p["port"])


def webcams():
    """Capture nodes (/sys/class/video4linux/videoN with index 0) and who holds them."""
    holders = {}
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            t = os.readlink(fd)
        except OSError:
            continue
        if t.startswith("/dev/video"):
            holders.setdefault(t, int(fd.split("/")[2]))
    cams = []
    for d in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda p: int(p.rsplit("video", 1)[1])):
        try:
            if open(os.path.join(d, "index")).read().strip() != "0":   # metadata node next to a camera
                continue
            name = open(os.path.join(d, "name")).read().strip()
        except OSError:
            continue
        dev = "/dev/" + os.path.basename(d)
        usb = os.path.basename(os.path.realpath(os.path.join(d, "device"))).split(":")[0]
        pid = holders.get(dev)
        argv = _cmdline(pid) if pid else []
        cams.append({"dev": dev, "index": int(dev.rsplit("video", 1)[1]), "name": name, "usb": usb,
                     "held_by": {"pid": pid, "cmd": " ".join(argv[:4])[:80],
                                 "port": int(_arg(argv, "--port", 8770)) if _is_live(argv) else None} if pid else None})
    return cams


def checkouts():
    """The main checkout and every worktree that has mocap/live.py, with its branch."""
    main = ROOT
    git_dir = os.path.join(ROOT, ".git")
    if os.path.isfile(git_dir):                   # we run from a worktree: find the main checkout
        common = subprocess.run(["git", "-C", ROOT, "rev-parse", "--git-common-dir"], capture_output=True,
                                text=True).stdout.strip()
        main = os.path.dirname(os.path.abspath(os.path.join(ROOT, common)))
    paths = [main] + sorted(glob.glob(os.path.join(main, ".claude", "worktrees", "*")))
    out = []
    for p in paths:
        if os.path.isfile(os.path.join(p, "mocap", "live.py")):
            has_student = "--body" in open(os.path.join(p, "mocap", "live.py")).read()
            out.append({"path": p, "name": "main checkout" if p == main else os.path.basename(p),
                        "branch": _branch(p), "student": has_student, "venv": os.path.exists(os.path.join(p, ".venv"))})
    return out


def _get(port, path, timeout=0.8):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return r.status, json.loads(r.read() or b"null")


def _port_free(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


# ------------------------------------------------------------------ the panel
class Panel:
    def __init__(self):
        self.lock = threading.Lock()
        self.started = {}                         # port -> {"proc", "log", "checkout", "t"}
        self.branches = {}

    def _branch(self, path):
        if path not in self.branches:
            self.branches[path] = _branch(path)
        return self.branches[path]

    def server_info(self, p):
        port = p["port"]
        info = {**{k: p[k] for k in ("pid", "port", "body", "checkout")}, "branch": self._branch(p["checkout"]),
                "url": f"http://127.0.0.1:{port}/", "viewport": port == VIEWPORT_PORT, "reachable": False,
                "managed": port in self.started, "log": os.path.exists(self._log_path(p["checkout"], port))}
        try:
            _, st = _get(port, "/session.json")
            info.update(reachable=True, status=st.get("status"), session=st.get("session"), last=st.get("last"),
                        cameras=st.get("cameras", []), videos=st.get("videos", []), defaults=st.get("defaults", {}))
            if st.get("status") in ("running", "starting"):
                try:
                    code, fr = _get(port, "/frame.json")
                    if code == 200 and fr:
                        av = fr.get("avatar")
                        info["frame"] = {"fps": fr.get("fps"), "latency_ms": fr.get("latency_ms"),
                                         "person": fr.get("person"), "dropped": fr.get("dropped"),
                                         "blender": bool(av and av.get("age_ms", 1e9) < 2000),
                                         "blender_behind": av.get("frames_behind") if av else None}
                except Exception:
                    pass
        except Exception as e:
            info["error"] = "starting up…" if p["pid"] and time.time() - self._start_t(port) < 60 else str(e)[:120]
        return info

    def _start_t(self, port):
        return self.started.get(port, {}).get("t", 0)

    @staticmethod
    def _log_path(checkout, port):
        return os.path.join(checkout, "reviews", "live", "servers", f"{port}.log")

    def state(self):
        procs = live_processes()
        with cf.ThreadPoolExecutor(8) as ex:
            servers = list(ex.map(self.server_info, procs))
        with self.lock:                           # forget servers we started that have exited
            for port, s in list(self.started.items()):
                if s["proc"].poll() is not None and not any(p["port"] == port for p in procs):
                    s["exit"] = s["proc"].returncode
        exited = [{"port": port, "exit": s["exit"], "checkout": s["checkout"]}
                  for port, s in self.started.items() if "exit" in s]
        used = {s["port"] for s in servers}
        nxt = next(p for p in range(8771, 8900) if p not in used and _port_free(p))
        return {"servers": servers, "exited": exited, "webcams": webcams(), "checkouts": checkouts(),
                "next_port": nxt, "viewport_port": VIEWPORT_PORT, "time": time.time()}

    def start_server(self, q):
        g = lambda k, d=None: (q.get(k) or [d])[0]
        try:
            port = int(g("port"))
        except (TypeError, ValueError):
            raise ApiError("port must be a number")
        if not 1024 <= port <= 65535:
            raise ApiError("port must be in 1024-65535")
        if not _port_free(port):
            raise ApiError(f"port {port} is in use", 409)
        body = g("body", "student")
        if body not in ("student", "pipeline"):
            raise ApiError("body must be student or pipeline")
        checkout = os.path.abspath(g("checkout") or ROOT)
        known = {c["path"]: c for c in checkouts()}
        if checkout not in known:
            raise ApiError("unknown checkout")
        if body == "student" and not known[checkout]["student"]:
            raise ApiError(f"{known[checkout]['name']} ({known[checkout]['branch']}) has no student mode: pick another checkout")
        py = os.path.join(checkout, ".venv", "bin", "python")
        if not os.path.exists(py):
            raise ApiError(f"no .venv in {checkout}")
        args = [py, "-m", "mocap.live", "--port", str(port)]
        if known[checkout]["student"]:
            args += ["--body", body]
        args += ["--fps", str(float(g("fps", "30")))]
        cam = g("camera")
        if cam not in (None, ""):
            args += ["--camera", str(int(cam))]
        log = self._log_path(checkout, port)
        os.makedirs(os.path.dirname(log), exist_ok=True)
        f = open(log, "a")
        f.write(f"\n==== {time.strftime('%F %T')} {' '.join(args[1:])}\n")
        f.flush()
        proc = subprocess.Popen(args, cwd=checkout, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        with self.lock:
            self.started[port] = {"proc": proc, "log": log, "checkout": checkout, "t": time.time()}
        return {"port": port, "pid": proc.pid, "log": log, "args": args[1:]}

    def stop_server(self, q):
        try:
            port = int((q.get("port") or [""])[0])
        except ValueError:
            raise ApiError("port must be a number")
        procs = [p for p in live_processes() if p["port"] == port]
        if not procs:
            raise ApiError(f"no mocap.live server on port {port}", 404)
        pid = procs[0]["pid"]
        if not _is_live(_cmdline(pid)):          # re-check just before signalling
            raise ApiError("that process is not mocap.live", 409)
        os.kill(pid, signal.SIGINT)              # mocap.live shuts its session down on KeyboardInterrupt
        t_end = time.time() + 10
        while time.time() < t_end and os.path.exists(f"/proc/{pid}") and _is_live(_cmdline(pid)):
            time.sleep(0.2)
        killed = False
        if os.path.exists(f"/proc/{pid}") and _is_live(_cmdline(pid)):
            os.kill(pid, signal.SIGTERM)
            time.sleep(2)
            if os.path.exists(f"/proc/{pid}") and _is_live(_cmdline(pid)):
                os.kill(pid, signal.SIGKILL)
                killed = True
        with self.lock:
            s = self.started.pop(port, None)
        if s is not None:
            s["proc"].wait(timeout=5)
        return {"port": port, "pid": pid, "stopped": True, "forced": killed}

    def log_tail(self, q):
        port = int((q.get("port") or ["0"])[0])
        n = min(int((q.get("n") or ["80"])[0]), 500)
        paths = [self.started[port]["log"]] if port in self.started else []
        paths += [self._log_path(p["checkout"], port) for p in live_processes() if p["port"] == port]
        paths += [self._log_path(c["path"], port) for c in checkouts()]
        for path in paths:
            if os.path.exists(path):
                with open(path, "rb") as f:
                    f.seek(max(0, os.path.getsize(path) - 200_000))
                    lines = f.read().decode(errors="replace").splitlines()
                keep = [l for l in lines if not l.startswith(("W0000", "I0000", "INFO: ", "\x1b[0;93m"))]
                return {"port": port, "path": path, "lines": keep[-n:]}
        raise ApiError("no log for that port (only servers started from this panel log to a file)", 404)

    def proxy(self, q):
        port = int((q.get("port") or ["0"])[0])
        path = (q.get("path") or [""])[0]
        allowed = ("/session/start", "/session/stop", "/session.json", "/cameras/rescan", "/control")
        if not path.startswith(allowed):
            raise ApiError("path not allowed")
        if not any(p["port"] == port for p in live_processes()):
            raise ApiError(f"no mocap.live server on port {port}", 404)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def rescan(self):
        asked = {}
        for p in live_processes():
            try:
                _, st = _get(p["port"], "/cameras/rescan", timeout=10)
                asked[p["port"]] = st.get("cameras")
            except Exception as e:
                asked[p["port"]] = None             # an older server without /cameras/rescan
        return {"servers": asked, "webcams": webcams()}


def make_handler(panel):
    page = os.path.join(HERE, "manager.html")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj).encode(), code=code)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    return self._send(open(page, "rb").read(), "text/html; charset=utf-8")
                if u.path == "/state.json":
                    return self._json(panel.state())
                if u.path == "/server/start":
                    return self._json(panel.start_server(q))
                if u.path == "/server/stop":
                    return self._json(panel.stop_server(q))
                if u.path == "/server/log":
                    return self._json(panel.log_tail(q))
                if u.path == "/proxy":
                    code, body = panel.proxy(q)
                    return self._send(body, code=code)
                if u.path == "/webcams/rescan":
                    return self._json(panel.rescan())
                return self._json({"error": "not found"}, 404)
            except ApiError as e:
                return self._json({"error": str(e)}, e.code)
            except Exception as e:
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mocap.manager", description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8760)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    panel = Panel()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(panel))
    print(f"[manager] http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
