"""Serve any policy over HTTP on this machine, so the evaluator can use it from a DIFFERENT Python environment.

Why: the real walk policy needs booster_deploy's environment, SmolVLA needs lerobot's, and installing one into the
other could break the walker. So the model stays where it lives and the evaluator asks it questions.

    # terminal A: lerobot_venv, serves SmolVLA
    python policy_server.py --policy-class smol_vla.policy_smolvla:SmolVLAPolicyAdapter \\
        --ckpt ~/k1_runs/smolvla_full/checkpoints/last/pretrained_model
    # terminal B: booster_deploy's venv, drives the real walker
    python eval_policy.py --policy remote --walker booster --split val --n 20 --out ~/k1_eval/smolvla_real

Protocol (JSON over HTTP, no pickling, so numpy / torch versions on the two sides do not matter):
    GET  /health  -> {"name", "chunk"}
    POST /reset   -> {"ok": true}
    POST /act     {"instruction", "shape": [H, W, 3], "rgb": base64 of the raw uint8 bytes} -> {"chunk": [[vx, wz] x 5], "stop": [x 5]}
It listens on 127.0.0.1 only: nothing outside this machine can reach it. Errors come back with the server's traceback.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from policy_api import Policy  # noqa: E402


def make_handler(policy: Policy):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send({"name": policy.name, "chunk": int(getattr(policy, "chunk", 5))})
            else:
                self._send({"error": f"unknown path {self.path}"}, 404)

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    if self.path == "/reset":
                        policy.reset()
                        self._send({"ok": True})
                    elif self.path == "/act":
                        rgb = np.frombuffer(base64.b64decode(data["rgb"]), np.uint8).reshape(data["shape"]).copy()
                        out = policy.act(rgb, data["instruction"])
                        self._send({"chunk": np.asarray(out.chunk, np.float64).tolist(),
                                    "stop": np.asarray(out.stop, np.float64).tolist()})
                    else:
                        self._send({"error": f"unknown path {self.path}"}, 404)
            except Exception:
                tb = traceback.format_exc()
                print(tb, file=sys.stderr, flush=True)
                self._send({"error": tb}, 500)

        def log_message(self, *args):  # one line per request would drown the useful output
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-class", required=True, help="module:ClassName implementing policy_api.Policy")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    mod_name, cls_name = args.policy_class.split(":")
    policy = getattr(importlib.import_module(mod_name), cls_name)(ckpt=os.path.expanduser(args.ckpt), device=args.device)
    if not isinstance(policy, Policy):
        sys.exit(f"{args.policy_class} must subclass policy_api.Policy")
    server = HTTPServer(("127.0.0.1", args.port), make_handler(policy))
    print(f"serving '{policy.name}' on http://127.0.0.1:{args.port}  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
