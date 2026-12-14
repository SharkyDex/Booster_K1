"""Run the Booster K1 velocity playground on a local browser."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic

WEB = Path(__file__).parent / "web"
UPSTREAM = Path(__file__).resolve().parents[2] / "booster_deploy"
LIMITS = ((-0.3, 1.6), (-0.3, 0.3), (-1.8, 1.8))
ZERO = (0.0, 0.0, 0.0)


class Simulation:
    def __init__(self):
        self.lock = Lock()
        self.ready = Event()
        self.closed = Event()
        self.command = ZERO
        self.updated = 0.0
        self.paused = False
        self.reset_pending = False
        self.frame = b""
        self.state = {}

    def request(self, body):
        with self.lock:
            if "command" in body:
                command = body["command"]
                if not isinstance(command, list) or len(command) != 3:
                    raise ValueError("Expected three velocity components")
                if any(type(v) not in (int, float) or not math.isfinite(v) for v in command):
                    raise ValueError("Velocity components must be finite numbers")
                self.command = tuple(max(lo, min(hi, v)) for v, (lo, hi) in zip(command, LIMITS))
                self.updated = monotonic()
            elif body.get("action") == "stop":
                self.command = ZERO
            elif body.get("action") == "pause":
                self.paused = not self.paused
                self.command = ZERO
            elif body.get("action") == "reset":
                self.command = ZERO
                self.reset_pending = True
            else:
                raise ValueError("Unknown command")

    def run(self, deploy):
        try:
            self.loop(deploy)
        except Exception as error:
            with self.lock:
                self.state = {"status": "error", "error": str(error)}
            self.ready.set()
            if not self.closed.is_set():
                import traceback
                traceback.print_exc()

    def loop(self, deploy):
        sys.path.insert(0, str(deploy))
        import mujoco
        from PIL import Image
        from booster_deploy.controllers.mujoco_controller import MujocoController
        from tasks.locomotion.robots.k1 import K1WalkTaskCfg

        cfg = K1WalkTaskCfg()
        cfg.policy.device = "cpu"
        controller = MujocoController(cfg)
        # The browser provides velocity commands in place of the terminal input.
        controller.update_vel_command = lambda: None
        model, data = controller.mj_model, controller.mj_data
        initial_pose = data.qpos.copy()
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation, camera.distance = 125, -21, 3.3
        model.vis.global_.offwidth = max(960, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(540, model.vis.global_.offheight)
        deadline = next_frame = monotonic()
        controller.update_state()
        controller.start()

        with mujoco.Renderer(model, height=540, width=960) as renderer:
            while not self.closed.is_set():
                now = monotonic()
                with self.lock:
                    if now - self.updated > 0.75:
                        self.command = ZERO
                    command, paused = self.command, self.paused
                    reset = self.reset_pending
                    self.reset_pending = False

                if reset:
                    mujoco.mj_resetData(model, data)
                    data.qpos[:] = initial_pose
                    mujoco.mj_forward(model, data)
                    controller.update_state()
                    controller.start()

                if controller.is_running and not paused:
                    velocity = controller.vel_command
                    velocity.lin_vel_x, velocity.lin_vel_y, velocity.ang_vel_yaw = command
                    controller.update_state()
                    targets = controller.policy_step()
                    if controller.is_running:
                        controller.ctrl_step(targets)

                if now >= next_frame or reset:
                    camera.lookat[:] = (*data.qpos[:2], 0.40)
                    renderer.update_scene(data, camera=camera)
                    output = BytesIO()
                    Image.fromarray(renderer.render()).save(output, "JPEG", quality=78)
                    status = "fallen" if not controller.is_running else "paused" if paused else "running"
                    state = {
                        "status": status,
                        "time": float(data.time),
                        "speed": math.hypot(*data.qvel[:2]),
                        "x": float(data.qpos[0]),
                        "y": float(data.qpos[1]),
                    }
                    with self.lock:
                        self.frame, self.state = output.getvalue(), state
                    self.ready.set()
                    next_frame = monotonic() + 1 / 15

                deadline = max(deadline + cfg.policy_dt, monotonic())
                self.closed.wait(max(0, deadline - monotonic()))


def make_handler(simulation):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, content_type, content):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json(self, status, value):
            self.reply(status, "application/json", json.dumps(value).encode())

        def local_request(self):
            host = self.headers.get("Host")
            port = self.server.server_port
            allowed_hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
            origin = self.headers.get("Origin")
            if host in allowed_hosts and (origin is None or origin == f"http://{host}"):
                return True
            self.json(403, {"error": "Use the local application address"})
            return False

        def do_GET(self):
            if not self.local_request():
                return
            path = self.path.split("?", 1)[0]
            if path == "/state":
                with simulation.lock:
                    state = simulation.state.copy()
                self.json(200, state)
                return
            if path == "/frame":
                with simulation.lock:
                    frame = simulation.frame
                if frame:
                    self.reply(200, "image/jpeg", frame)
                else:
                    self.json(503, {"error": "Waiting for the renderer"})
                return

            files = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/style.css": ("style.css", "text/css; charset=utf-8"),
                "/controls.js": ("controls.js", "text/javascript; charset=utf-8"),
            }
            if path in files:
                name, mime = files[path]
                self.reply(200, mime, (WEB / name).read_bytes())
            else:
                self.json(404, {"error": "Page not found"})

        def do_POST(self):
            if not self.local_request():
                return
            if self.path != "/control":
                self.json(404, {"error": "Unknown endpoint"})
                return
            if self.headers.get_content_type() != "application/json":
                self.json(415, {"error": "Expected application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 1024:
                    raise ValueError("Invalid message size")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                simulation.request(body)
            except (ValueError, OverflowError) as error:
                self.json(400, {"error": str(error)})
                return
            self.json(200, {"ok": True})

        def log_message(self, *_args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--booster-deploy", type=Path, default=UPSTREAM)
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    deploy = options.booster_deploy.expanduser().resolve()
    if not (deploy / "scripts" / "deploy.py").is_file():
        parser.error(f"Booster Deploy was not found in {deploy}. Pass --booster-deploy PATH.")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LP_NUM_THREADS", "4")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    simulation = Simulation()
    with ThreadingHTTPServer(("127.0.0.1", options.port), make_handler(simulation)) as server:
        worker = Thread(target=simulation.run, args=(deploy,), daemon=True)
        worker.start()
        try:
            print(f"Starting K1 simulation at http://127.0.0.1:{server.server_port}", flush=True)
            print("Leave this terminal open. Ctrl+C shuts down the simulator.", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            simulation.closed.set()
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
