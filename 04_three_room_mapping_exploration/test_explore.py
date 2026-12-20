"""Closed-loop test of the autonomous policy. No walk policy, no GL context, no booster_deploy.

What is real: the MuJoCo scene (walls, objects, head camera with working head joints), depth and
object detections obtained by ray-casting into that scene, the occupancy mapper, the object memory, the
planner and the explorer. What is fake: the walking. A kinematic stand-in moves the robot with the
response measured on the real k1_walk policy (commands below ~0.2 m/s do nothing: command 0.3 gives about
0.17 m/s, 0.4 gives 0.29, 0.6 gives 0.55), plus a little yaw noise.

The robot's true body is checked against the true layout every step, so a "collision" here means the
robot's footprint overlapped a wall or an object. Passing means: zero collisions, the three rooms mapped,
every object found and remembered close to where it really is, and "go to the chair" ending next to the
chair after exploring to find it.

    python 04_three_room_mapping_exploration/test_explore.py                  # explore all three rooms
    python 04_three_room_mapping_exploration/test_explore.py --goto chair     # find and walk to the chair
    python 04_three_room_mapping_exploration/test_explore.py --save /tmp/explored.png
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapping  # noqa: E402
import scene  # noqa: E402
from explorer import Explorer, ExplorerCfg, State  # noqa: E402

# A robot reduced to what the camera needs: a trunk with a free joint, a yaw hinge and a pitch hinge at
# the K1's head offsets (joints.txt), and the optical-frame camera body the real K1 XML has.
STUB = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="30 30 0.1"/>
    <body name="trunk" pos="0 0 0.57">
      <freejoint/>
      <geom type="box" size="0.05 0.1 0.2" contype="0" conaffinity="0"/>
      <body name="head_yaw_link" pos="0.0056 0 0.2149">
        <inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>
        <joint name="head_yaw" type="hinge" axis="0 0 1" range="-1.0 1.0"/>
        <body name="head_pitch_link" pos="0 0 0.033">
          <inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>
          <joint name="head_pitch" type="hinge" axis="0 1 0" range="-0.3 0.8"/>
          <body name="head_realsense_rgb_link" pos="0.08 0 0.03" xyaxes="0 -1 0 -0.259 0 -0.966"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

ROBOT_RADIUS = 0.20  # footprint used for the collision check (the planner keeps 0.30 clear)


def walk_response(cmd_vx: float) -> float:
    """Measured k1_walk behaviour: command -> achieved forward speed."""
    return max(0.0, 1.1 * cmd_vx - 0.16)


class RayCam:
    """Depth image and per-pixel geom ids from MuJoCo rays, in the same frame as the real camera."""

    def __init__(self, model, data, cam, trunk_id):
        self.m, self.d, self.cam, self.trunk = model, data, cam, trunk_id
        uu, vv = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
        self.dcam = np.stack([(uu - cam.cx) / cam.fx, -(vv - cam.cy) / cam.fy, -np.ones(uu.shape)], -1).reshape(-1, 3)
        self.norm = np.linalg.norm(self.dcam, axis=1)

    def render(self, R, t):
        dirs = (self.dcam @ R.T) / self.norm[:, None]
        n = len(dirs)
        dist = np.zeros(n)
        gid = np.full(n, -1, np.int32)
        mujoco.mj_multiRay(self.m, self.d, t, dirs.flatten(), None, 1, self.trunk, gid, dist, None, n, 100.0)
        z = np.where(dist >= 0, dist / self.norm, 100.0)
        shape = (self.cam.height, self.cam.width)
        return z.reshape(shape), gid.reshape(shape)


def detections(gid_img, geom_to_obj, objects, min_pixels=12):
    oi = np.full(gid_img.shape, -1, np.int32)
    ok = gid_img >= 0
    oi[ok] = np.array([geom_to_obj.get(int(g), -1) for g in gid_img[ok]], np.int32) if ok.any() else oi[ok]
    out = []
    for k, o in enumerate(objects):
        ys, xs = np.nonzero(oi == k)
        if len(xs) >= min_pixels:
            out.append((o.name, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))))
    return out


def run(mission: str, goto_label: str | None, max_time: float, verbose: bool, save: str | None,
        grid=None, memory=None, start_pose=(0.0, 0.0, 0.0), freeze_map=False, head_sweep=True):
    world = scene.three_room_world()
    cam = scene.CameraCfg(width=160, height=120)
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
        f.write(STUB)
        xml = f.name
    model = scene.build_model(xml, world.objects, cam, world)
    os.unlink(xml)
    data = mujoco.MjData(model)
    trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, scene.HEAD_CAM_NAME)
    ray = RayCam(model, data, cam, trunk)

    geom_to_obj = {}
    for k, o in enumerate(world.objects):
        for i in range(len(o.parts)):
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, o.geom_name(i))
            geom_to_obj[g] = k

    grid = grid or mapping.OccupancyGrid(world.bounds)
    truth = mapping.rasterize_truth(grid, world.footprints(), [(r.x0, r.y0, r.x1, r.y1) for r in world.rooms])
    memory = memory or mapping.ObjectMemory()
    ex = Explorer(ExplorerCfg(walk_head_sweep=head_sweep))

    # collision check: true obstacle cells, finer than the planner needs
    xs = grid.x0 + (np.arange(grid.nx) + 0.5) * grid.res
    ys = grid.y0 + (np.arange(grid.ny) + 0.5) * grid.res
    X, Y = np.meshgrid(xs, ys)

    pose = np.array(start_pose, float)  # x, y, yaw (ground truth; the explorer is handed this as its pose)
    traj, head_log, state_log = [], [], []
    head = np.array([0.0, 0.15])
    vel = 0.0
    rng = np.random.default_rng(1)
    dt, t = 0.02, 0.0
    t_map, t_sem = 0.0, 0.0
    collisions = 0
    path_len = 0.0
    last_msg = None

    if mission == "explore":
        ex.start_explore(t)
    else:
        ex.start_goto(goto_label, t)

    while t < max_time and not ex.done:
        # --- sense (5 Hz)
        if t >= t_map and not freeze_map:
            t_map = t + 0.2
            data.qpos[:3] = [pose[0], pose[1], 0.57]
            data.qpos[3:7] = [math.cos(pose[2] / 2), 0, 0, math.sin(pose[2] / 2)]
            data.qpos[7], data.qpos[8] = head
            mujoco.mj_forward(model, data)
            R = data.cam_xmat[cid].reshape(3, 3).copy()
            tc = data.cam_xpos[cid].copy()
            depth, gid = ray.render(R, tc)
            grid.integrate(tc, mapping.depth_to_points(depth, cam, R, tc, stride=(4, 4)))
            grid.clear_unknown(pose[0], pose[1])
            if t >= t_sem:
                t_sem = t + 0.4
                for label, box in detections(gid, geom_to_obj, world.objects):
                    res = memory.observe(t, label, box, depth, cam, R, tc, grid)
                    if res and res[1] and verbose:
                        o = res[0]
                        print(f"  t={t:6.1f}s  mapped {o.label:13s} at ({o.x:5.2f}, {o.y:5.2f}) r={o.radius:.2f}"
                              f"  [{world.room_at(o.x, o.y)}]")
        # --- decide
        vx_c, wz_c = ex.step(t, (pose[0], pose[1], pose[2]), grid, memory)
        if verbose and (ex.state, ex.message) != last_msg and ex.message:
            last_msg = (ex.state, ex.message)
            print(f"  t={t:6.1f}s  [{ex.state.value:16s}] {ex.message}")
        # --- act (fake walker)
        v_target = walk_response(vx_c)
        vel += (v_target - vel) * (dt / 0.3)
        yaw_rate = 0.92 * wz_c + rng.normal(0, 0.03)
        pose[2] += yaw_rate * dt
        nx_, ny_ = pose[0] + vel * math.cos(pose[2]) * dt, pose[1] + vel * math.sin(pose[2]) * dt
        # collision: does the footprint at the new position overlap anything solid?
        near = (np.abs(X - nx_) < 0.5) & (np.abs(Y - ny_) < 0.5)
        hit = (truth.occ & near & ((X - nx_) ** 2 + (Y - ny_) ** 2 <= ROBOT_RADIUS ** 2)).any()
        if hit:
            collisions += 1
            vel = 0.0  # a wall stops the robot
        else:
            path_len += math.hypot(nx_ - pose[0], ny_ - pose[1])
            pose[0], pose[1] = nx_, ny_
        head += np.clip(np.array([ex.head_yaw, ex.head_pitch]) - head, -1.5 * dt, 1.5 * dt)
        traj.append((pose[0], pose[1], pose[2]))
        head_log.append(head[0])
        state_log.append(ex.state)
        t += dt

    sc = grid.score(truth)
    print(f"finished: {ex.state.value} after {t:.0f}s sim, {path_len:.1f} m walked | {ex.message}")
    print(f"map: walls found {sc['recall'] * 100:.0f}%  free floor {sc['free'] * 100:.0f}%  precision {sc['precision'] * 100:.0f}%")
    print(f"collisions (steps in contact): {collisions}")

    errs = {}
    for o in memory.confirmed():
        true = next(w for w in world.objects if w.name == o.label)
        errs[o.label] = math.hypot(o.x - true.xy[0], o.y - true.xy[1])
    print("objects remembered: %d / %d  (plus %d unconfirmed sightings ignored)" % (
        len(memory.confirmed()), len(world.objects), len(memory.items) - len(memory.confirmed())))
    for k, v in sorted(errs.items()):
        print(f"    {k:13s} position error {v:.2f} m")

    if save:
        pose_t = (pose[0], pose[1], pose[2])
        grid.save_png(save, scale=3, robot=pose_t, objects=memory.confirmed(), path=ex.path or None, goal=ex.goal,
                      truth=truth)
        print("saved", save)
    return dict(state=ex.state, sc=sc, collisions=collisions, errs=errs, pose=pose, world=world, memory=memory, t=t,
                grid=grid, ex=ex, traj=np.array(traj), head_log=np.array(head_log),
                state_log=state_log)


def check_known_object(explored) -> bool:
    """The area is already mapped and the object is in memory: no scanning, no exploring, straight there."""
    label = "chair"
    a = run("goto", label, 400.0, False, None, grid=explored["grid"], memory=explored["memory"],
            freeze_map=True)
    chair = next(o for o in a["world"].objects if o.name == label)
    d_end = math.hypot(a["pose"][0] - chair.xy[0], a["pose"][1] - chair.xy[1])
    print(f"known-object case: arrived in {a['t']:.0f} s, {d_end:.2f} m from the chair's centre, "
          f"{a['collisions']} collisions")
    return a["state"] == State.DONE and d_end < 1.5 and a["collisions"] == 0


def check_head_independence() -> bool:
    """Same mission, same frozen half-built map, same walker noise; once with the head sweeping while the
    robot travels to a frontier and once with the head still. If the head influenced the body, the two
    trajectories would differ."""
    part = run("explore", None, 13.0, False, None)  # just the first scan: room A mapped, a view into B
    a = run("explore", None, 30.0, False, None, grid=part["grid"], memory=part["memory"], freeze_map=True,
            head_sweep=True)
    b = run("explore", None, 30.0, False, None, grid=part["grid"], memory=part["memory"], freeze_map=True,
            head_sweep=False)
    n = min(len(a["traj"]), len(b["traj"]))
    diff = float(np.abs(a["traj"][:n] - b["traj"][:n]).max()) if n else 0.0
    moved = float(np.hypot(*(a["traj"][-1][:2] - a["traj"][0][:2]))) if n else 0.0
    walking = np.array([st == State.FOLLOW for st in a["state_log"]])
    swept = float(np.abs(a["head_log"][:len(walking)][walking]).max())  # head angle while the robot is walking
    still = float(np.abs(b["head_log"][:len(walking)][walking]).max())
    print(f"head independence: while walking the head swung up to {swept:.2f} rad in one run and {still:.2f} rad "
          f"in the other; robot walked {moved:.1f} m; max trajectory difference between the runs {diff:.9f} m")
    return n > 0 and moved > 2.0 and swept > 0.3 and still < 0.05 and len(a["traj"]) == len(b["traj"]) and diff < 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goto", default=None, help="object to find and walk to (default: explore everything)")
    ap.add_argument("--max-time", type=float, default=900.0)
    ap.add_argument("--save", default=None)
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()

    r = run("goto" if a.goto else "explore", a.goto, a.max_time, not a.quiet, a.save)
    ok = r["collisions"] == 0
    print(f"  [{'ok' if ok else 'FAIL'}] no collisions")
    if a.goto:
        obj = next(o for o in r["world"].objects if o.name == a.goto)
        d = math.hypot(r["pose"][0] - obj.xy[0], r["pose"][1] - obj.xy[1])
        good = r["state"] == State.DONE and d < 1.5
        ok &= good
        print(f"  [{'ok' if good else 'FAIL'}] ended near the {a.goto} ({d:.2f} m from its centre)")
    else:
        good = r["state"] == State.DONE and r["sc"]["free"] > 0.85 and r["sc"]["recall"] > 0.75
        ok &= good
        print(f"  [{'ok' if good else 'FAIL'}] exploration finished with most of the floor mapped")
        found = len(r["memory"].confirmed()) == len(r["world"].objects)
        ok &= found
        print(f"  [{'ok' if found else 'FAIL'}] every object found")
        close = all(v < 0.5 for v in r["errs"].values())
        ok &= close
        print(f"  [{'ok' if close else 'FAIL'}] remembered positions within 0.5 m")
        kn = check_known_object(r)
        ok &= kn
        print(f"  [{'ok' if kn else 'FAIL'}] already-mapped area: goes straight to the remembered object")
        ind = check_head_independence()
        ok &= ind
        print(f"  [{'ok' if ind else 'FAIL'}] head sweeping while walking does not change the body's path")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
