"""Closed-loop check of the perception + steering code WITHOUT the walk policy or torch.

A kinematic "fake walker" stands in for the robot: it integrates the commanded velocity (with a first-order
lag) and moves the head joints toward their targets. Everything else is the real code path: the MuJoCo
scene, head camera rendering, detection, depth back-projection, steering and head servo.

This proves the geometry and the sign conventions. It does NOT prove the real walk policy follows the
commands: that needs `run_demo.py` with booster_deploy.

    MUJOCO_GL=egl python selftest.py --xml ~/booster_assets/robots/K1/K1_22dof.xml
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception  # noqa: E402
import scene  # noqa: E402
from navigator import Navigator, NavCfg, State  # noqa: E402

DEFAULT_POSE = [0, 0, 0.2, -1.25, 0, -0.5, 0.2, 1.25, 0, 0.5, -0.15, 0, 0, 0.3, -0.15, 0, -0.15, 0, 0, 0.3, -0.15, 0]


def run_one(model, cam, objects, query, max_time=60.0, start_yaw=0.0, verbose=True):
    data = mujoco.MjData(model)
    pose = np.array([0.0, 0.0, start_yaw])  # x, y, yaw of the trunk
    head = np.array([0.0, 0.10])
    vel = np.zeros(2)  # lagged (vx, wz)
    nav = Navigator(NavCfg())
    renderer = mujoco.Renderer(model, cam.height, cam.width)
    det = perception.OracleDetector()
    det.bind(model, data, renderer, scene.HEAD_CAM_NAME, objects)
    dt, perc_dt = 0.02, 0.2
    t, next_perc = 0.0, 0.0
    nav.set_target(query, t)
    last_state = None

    def apply():
        data.qpos[:] = np.concatenate(
            [[pose[0], pose[1], 0.57], [math.cos(pose[2] / 2), 0, 0, math.sin(pose[2] / 2)], DEFAULT_POSE]
        )
        data.qpos[7] = head[0]
        data.qpos[8] = head[1]
        mujoco.mj_forward(model, data)

    apply()
    while t < max_time and not nav.done:
        if t >= next_perc:
            next_perc += perc_dt
            renderer.update_scene(data, camera=scene.HEAD_CAM_NAME)
            rgb = renderer.render().copy()
            dets = det.detect(rgb, query)
            if dets:
                renderer.enable_depth_rendering()
                renderer.update_scene(data, camera=scene.HEAD_CAM_NAME)
                depth = renderer.render().copy()
                renderer.disable_depth_rendering()
                z = perception.box_depth(depth, dets[0].box)
                if z is not None:
                    p = perception.target_in_body_frame(model, data, scene.HEAD_CAM_NAME, cam, dets[0].center, z)
                    nav.observe(t, (p[0], p[1]), perception.pixel_angles(cam, dets[0].center))
        vx, _, wz = nav.step(t)
        vel += (np.array([vx, wz]) - vel) * (dt / 0.3)
        pose[0] += vel[0] * math.cos(pose[2]) * dt
        pose[1] += vel[0] * math.sin(pose[2]) * dt
        pose[2] += vel[1] * dt
        head[0] += np.clip(nav.head_yaw - head[0], -1.5 * dt, 1.5 * dt)
        head[1] += np.clip(nav.head_pitch - head[1], -1.5 * dt, 1.5 * dt)
        apply()
        t += dt
        if verbose and nav.state != last_state:
            print(f"  t={t:5.1f}s  state={nav.state.value:8s}  {nav.message}")
            last_state = nav.state

    obj = scene.find_object(objects, query)
    # distance from the trunk to the nearest point of the object's footprint (~ centre distance - radius)
    d_centre = math.hypot(obj.xy[0] - pose[0], obj.xy[1] - pose[1])
    heading_err = math.degrees(
        math.atan2(obj.xy[1] - pose[1], obj.xy[0] - pose[0]) - pose[2]
    )
    heading_err = (heading_err + 180) % 360 - 180
    return nav.state, t, d_centre, heading_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True, help="path to booster_assets/robots/K1/K1_22dof.xml")
    ap.add_argument("--queries", nargs="*", default=["chair", "water bottle", "potted plant", "backpack"])
    args = ap.parse_args()

    cam = scene.CameraCfg(width=320, height=240)
    objects = scene.default_objects()
    model = scene.build_model(args.xml, objects, cam)
    ok = True
    for q in args.queries:
        print(f"== '{q}'")
        state, t, d, herr = run_one(model, cam, objects, q)
        print(f"  -> {state.value} after {t:.1f}s, centre distance {d:.2f} m, heading error {herr:+.1f} deg")
        ok &= state == State.ARRIVED
    print("ALL ARRIVED" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
