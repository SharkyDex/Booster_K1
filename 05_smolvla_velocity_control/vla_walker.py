"""One interface for "the thing that walks", so the data generator and the evaluator do not care whether
they are driving the real k1_walk policy or a stand-in.

    walker.mjcf                  path of the robot MJCF the scene is built on
    walker.reset(model, yaw, head_yaw, head_pitch)   place the robot at the origin with heading `yaw`
    walker.step(vx, wz, head_yaw, head_pitch) -> bool   advance ONE policy step (0.02 s); False = fell
    walker.sync()                make walker.data consistent with the walker's state before rendering
    walker.pose() -> (x, y, yaw)
    walker.model, walker.data    the MuJoCo model and data used for rendering

FakeWalker   kinematic stand-in fitted to your calibrate_walk.py table (used for the tests in this chat).
BoosterWalker  the real k1_walk policy through booster_deploy. Written from run_demo.py / calibrate_walk.py but
               NOT run in the authoring environment: run it once with  python gen_data.py --walker booster --n 1
               and paste any traceback.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

import mujoco
from vla_common import POLICY_DT, SETTLE_SECONDS

# ---- calibrate_walk.py results (cmd -> achieved)
_VX_CMD = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0]
_VX_GOT = [0.0, 0.0, 0.04, 0.17, 0.29, 0.55, 0.94]
_WZ_CMD = [0.0, 0.2, 0.4, 0.6, 0.8, 1.2]
_WZ_GOT = [0.0, 0.25, 0.47, 0.65, 0.83, 1.22]  # 0.8 and 1.2 are the unwrapped values (see the chat)


def yaw_of_quat(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class FakeWalker:
    name = "fake"

    def __init__(self, mjcf: str, tau: float = 0.4, crouch: float = 0.07, lean: float = 0.09):
        """crouch (m) and lean (rad, forward, assumed) are applied while the robot is moving. They mimic what the
        real k1_walk showed in an episode log: trunk height 0.55 -> 0.48 m and tilt of about 5 deg. The lean
        DIRECTION is an assumption (forward); the camera looks further down when leaning forward."""
        self.mjcf = mjcf
        self.tau = tau
        self.crouch, self.lean = crouch, lean
        self.model = self.data = None

    def reset(self, model, yaw, head_yaw, head_pitch) -> None:
        self.model, self.data = model, mujoco.MjData(model)
        self.x = self.y = 0.0
        self.yaw = float(yaw)
        self.v = self.w = 0.0
        self.moving = 0.0  # 0 = standing, 1 = fully in the moving posture
        self.head = (head_yaw, head_pitch)
        self.sync()

    def step(self, vx, wz, head_yaw, head_pitch) -> bool:
        tv = float(np.interp(vx, _VX_CMD, _VX_GOT))
        tw = math.copysign(float(np.interp(abs(wz), _WZ_CMD, _WZ_GOT)), wz)
        tv *= max(0.3, 1.0 - 0.7 * abs(self.w))  # walking while turning is slower (0.29 -> 0.21 at 0.4 rad/s)
        a = POLICY_DT / self.tau
        self.v += (tv - self.v) * a
        self.w += (tw - self.w) * a
        self.x += self.v * math.cos(self.yaw) * POLICY_DT
        self.y += self.v * math.sin(self.yaw) * POLICY_DT
        self.yaw += self.w * POLICY_DT
        self.head = (head_yaw, head_pitch)
        self.moving += ((1.0 if (abs(vx) > 0.05 or abs(wz) > 0.05) else 0.0) - self.moving) * (POLICY_DT / 0.5)
        return True

    def sync(self) -> None:
        q = self.data.qpos
        q[0:3] = (self.x, self.y, 0.57 - self.crouch * self.moving)
        cz, sz = math.cos(self.yaw / 2), math.sin(self.yaw / 2)
        cy, sy = math.cos(self.lean * self.moving / 2), math.sin(self.lean * self.moving / 2)
        q[3:7] = (cz * cy, -sz * sy, cz * sy, sz * cy)  # yaw about z, then lean (pitch) about y
        q[7], q[8] = self.head
        mujoco.mj_forward(self.model, self.data)

    def pose(self):
        return self.x, self.y, self.yaw


def _load_task(name: str):
    import pkgutil

    import tasks as tasks_pkg  # booster_deploy's `tasks` package

    for mod in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod.name)
    from booster_deploy.utils.registry import get_task, list_tasks

    try:
        return get_task(name)
    except KeyError:
        sys.exit(f"unknown task '{name}'; available: {list(list_tasks())}")


class BoosterWalker:
    name = "booster"
    HEAD_YAW, HEAD_PITCH = 0, 1  # indices in booster_deploy's joint order (same as run_demo.py)

    def __init__(self, task: str = "k1_walk", device: str = "cpu", root: str = "~/booster_deploy"):
        root = os.path.abspath(os.path.expanduser(root))
        if not os.path.isdir(root):
            sys.exit(f"booster_deploy not found at {root}; pass --booster-root")
        os.chdir(root)  # booster_deploy resolves its configs and asset paths relative to its own folder
        if root not in sys.path:
            sys.path.append(root)  # appended, so this project's own scene.py etc. still win
        from booster_deploy.controllers.mujoco_controller import MujocoController

        class _Ctl(MujocoController):
            def update_vel_command(self):  # replaces the typed 'x y yaw' prompt, as in run_demo.py
                c = self.vel_command
                c.lin_vel_x = c.clamp_vx(self._cmd[0])
                c.lin_vel_y = 0.0
                c.ang_vel_yaw = self._cmd[1]

        cfg = _load_task(task)
        cfg.policy.device = device
        self.ctl = _Ctl(cfg)
        self.ctl._cmd = (0.0, 0.0)
        self.mjcf = self.ctl._expand_assets_placeholder(self.ctl.robot.cfg.mjcf_path)

    @property
    def model(self):
        return self.ctl.mj_model

    @property
    def data(self):
        return self.ctl.mj_data

    def reset(self, model, yaw, head_yaw, head_pitch) -> None:
        ctl = self.ctl
        model.opt.timestep = ctl.cfg.mujoco.physics_dt
        ctl.mj_model = model
        ctl.mj_data = mujoco.MjData(model)
        ctl._ghost_mj_data = mujoco.MjData(model)
        q0 = np.asarray(ctl.cfg.mujoco.init_quat, dtype=float)
        qz = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, qz, q0)  # heading = yaw, composed with the configured initial orientation
        pos = np.asarray(ctl.cfg.mujoco.init_pos, dtype=float).copy()
        pos[0:2] = 0.0
        ctl.mj_data.qpos[:] = np.concatenate([pos, q, ctl.robot.default_joint_pos.numpy()])
        mujoco.mj_forward(model, ctl.mj_data)
        ctl._cmd = (0.0, 0.0)
        ctl.start()  # same order as calibrate_walk.py: reset the state, then start()
        for _ in range(round(SETTLE_SECONDS / POLICY_DT)):  # stand still first, as calibrate_walk.py does
            if not self.step(0.0, 0.0, head_yaw, head_pitch):
                break

    def step(self, vx, wz, head_yaw, head_pitch) -> bool:
        ctl = self.ctl
        if not ctl.is_running:
            return False
        ctl._cmd = (vx, wz)
        ctl.update_vel_command()
        ctl.update_state()
        targets = ctl.policy_step().clone()
        targets[self.HEAD_YAW] = float(head_yaw)  # the walk policy leaves the head joints alone
        targets[self.HEAD_PITCH] = float(head_pitch)
        ctl.ctrl_step(targets)
        return bool(ctl.is_running)

    def sync(self) -> None:
        pass  # the controller keeps data current

    def pose(self):
        q = self.ctl.mj_data.qpos
        return float(q[0]), float(q[1]), yaw_of_quat(q[3:7])
