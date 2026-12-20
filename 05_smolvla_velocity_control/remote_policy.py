"""A Policy that forwards every question to a policy_server.py running in another Python environment.

Needs only the standard library and numpy, so it runs inside booster_deploy's venv next to the real walker.
The evaluator uses it with  --policy remote  (and --server-url if the port is not 8765).
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request

import numpy as np

from policy_api import Policy, PolicyOut


class RemotePolicy(Policy):
    def __init__(self, url: str = "http://127.0.0.1:8765", timeout: float = 120.0):
        self.url, self.timeout = url.rstrip("/"), timeout
        try:
            info = self._call("GET", "/health")
        except urllib.error.URLError as e:
            raise SystemExit(f"cannot reach the policy server at {self.url} ({e.reason}). "
                             f"Start policy_server.py first and wait for its 'serving ...' line.")
        self.name = info["name"]
        self.chunk = info["chunk"]

    def _call(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:  # the server answered with an error: show ITS traceback
            raise RuntimeError(f"policy server error on {path}:\n{json.loads(e.read()).get('error', '')}") from None

    def reset(self) -> None:
        self._call("POST", "/reset", {})

    def act(self, rgb: np.ndarray, instruction: str) -> PolicyOut:
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        out = self._call("POST", "/act", {"instruction": instruction, "shape": list(rgb.shape),
                                          "rgb": base64.b64encode(rgb.tobytes()).decode()})
        return PolicyOut(np.asarray(out["chunk"], np.float64), np.asarray(out["stop"], np.float64))  # float64: JSON round-trips it exactly
