"""SmolVLA policy adapter for the K1 evaluator.

Implements policy_api.Policy: act(rgb, instruction) -> PolicyOut(chunk, stop)
    chunk: float32 array (5, 2)  -> per step (vx m/s, wz rad/s), physical units
    stop:  float32 array (5,)    -> per step, clipped to [0, 1]; the evaluator thresholds at 0.5
reset() is called by the evaluator at the start of every episode. Run inside lerobot_venv
(needs mujoco and pillow there too, because policy_api imports the project's simulator modules).

Smoke test (no simulator needed):
    python policy_smolvla.py --ckpt ~/k1_runs/smolvla_pilot/checkpoints/last/pretrained_model
"""
import argparse
import time

import numpy as np
import torch

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # K1_VLA/, where policy_api.py lives
from policy_api import CHUNK, Policy, PolicyOut

CAMERA_KEY = "observation.images.camera1"  # must match the key used in convert_to_lerobot.py
STATE_KEY = "observation.state"


class SmolVLAPolicyAdapter(Policy):
    name = "smolvla"

    def __init__(self, ckpt, device="cuda", seed=0, state_dim=2):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.state_dim = state_dim  # OUR dataset's state size (2), not the 6 the config inherited
        self.policy = SmolVLAPolicy.from_pretrained(ckpt).to(self.device).eval()
        self.chunk = self.policy.config.chunk_size
        assert self.chunk == CHUNK, f"the evaluator expects chunks of {CHUNK}, this checkpoint has {self.chunk}"
        # Preprocessor/postprocessor come from the checkpoint, so they carry OUR dataset's statistics.
        self.pre, self.post = make_pre_post_processors(
            self.policy.config,
            ckpt,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        # Flow matching starts from random noise. Seeding once makes a whole evaluation reproducible;
        # episodes still differ from each other because the generator advances.
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

    def reset(self) -> None:
        # We call predict_action_chunk, which has no cache, but clear the policy's queue anyway.
        self.policy.reset()

    def _to_tensor(self, rgb):
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected an (H, W, 3) RGB image, got shape {arr.shape}")
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = arr.astype(np.float32)  # assumed already in [0, 1]
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W), channels-first
        return t

    @torch.inference_mode()
    def act(self, rgb, instruction) -> PolicyOut:
        raw = {
            CAMERA_KEY: self._to_tensor(rgb),
            STATE_KEY: torch.zeros(1, self.state_dim),
            "task": [instruction],
        }
        chunk = self.policy.predict_action_chunk(self.pre(raw))  # (1, chunk, action_dim), normalised
        # The postprocessor was only exercised on 2-D tensors, so flatten to (chunk, dim) and restore.
        flat = chunk[0]  # (chunk, action_dim)
        phys = self.post(flat)
        phys = phys.detach().float().cpu().numpy().reshape(self.chunk, -1)
        cmds = phys[:, :2].astype(np.float32)
        stop = np.clip(phys[:, 2], 0.0, 1.0).astype(np.float32)
        return PolicyOut(cmds, stop)


def _smoke_test(ckpt, device):
    pol = SmolVLAPolicyAdapter(ckpt, device=device, seed=0)
    rgb = (np.random.default_rng(0).random((192, 256, 3)) * 255).astype(np.uint8)
    pol.act(rgb, "go to the red box")  # warm-up
    t0 = time.time()
    out = pol.act(rgb, "go to the red box")
    cmds, stop = out.chunk, out.stop
    if pol.device.type == "cuda":
        torch.cuda.synchronize()
    print(f"one chunk: {1000 * (time.time() - t0):.0f} ms")
    print("cmds shape", cmds.shape, "| stop shape", stop.shape)
    print("cmds:\n", np.round(cmds, 3))
    print("stop:", np.round(stop, 3))
    assert cmds.shape == (5, 2) and stop.shape == (5,)
    assert np.isfinite(cmds).all() and np.isfinite(stop).all()
    # Seed check: re-seeding must reproduce the same chunk; consecutive calls differ (noise).
    pol2 = SmolVLAPolicyAdapter(ckpt, device=device, seed=0)
    pol2.act(rgb, "go to the red box")
    c2 = pol2.act(rgb, "go to the red box").chunk
    print("same seed reproduces:", bool(np.allclose(cmds, c2, atol=1e-3)))
    print("consecutive calls differ by (mean abs):", float(np.abs(cmds - pol.act(rgb, 'go to the red box').chunk).mean()))
    print("smoke test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    _smoke_test(args.ckpt, args.device)
