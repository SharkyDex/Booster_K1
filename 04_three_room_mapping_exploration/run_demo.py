"""K1 walk-to-object demo on top of booster_deploy's MuJoCo controller.

    # From the repository root, with the Module 03 environment active:
    python 04_three_room_mapping_exploration/run_demo.py --viewer                       # a small window opens for typing commands
    python 04_three_room_mapping_exploration/run_demo.py --command "walk to the red ball"  # one-shot, exits when it arrives

Mapping (new): the head depth camera feeds an occupancy grid (mapping.py), shown live in the window.
Drive with the arrow keys while the command box is empty, or type a command. The map uses ground-truth pose
for now; localisation comes next.

Pipeline (all local):
    typed command --(Ollama LLM or rules)--> target phrase
    head camera frame --(detector)--> box --(depth)--> target in the body frame
    Navigator --> walk command (vx, vyaw) --> Booster's k1_walk policy  (unchanged)
                  +--> head yaw/pitch targets --> overrides the head joints (the walk policy leaves them alone)
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

module_dir = Path(__file__).resolve().parent
# Use this module's room and perception code, then locate the shared navigator and command window.
sys.path[:0] = [str(module_dir), str(module_dir.parent / "02_oracle_walk_to_object")]
sys.path.append(".")  # booster_deploy root (for `tasks`), same as scripts/deploy.py

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen camera rendering; see --help if this fails

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

import language  # noqa: E402
import mapping  # noqa: E402
import perception  # noqa: E402
import popup  # noqa: E402
import scene  # noqa: E402
from explorer import Explorer, ExplorerCfg  # noqa: E402
from explorer import State as ExState  # noqa: E402
from navigator import NavCfg, Navigator, State, _slew  # noqa: E402

from booster_deploy.controllers.mujoco_controller import MujocoController  # noqa: E402


def load_task(name: str):
    import pkgutil

    import tasks as tasks_pkg

    for mod in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod.name)
    from booster_deploy.utils.registry import get_task, list_tasks

    try:
        return get_task(name)
    except KeyError:
        sys.exit(f"unknown task '{name}'; available: {list(list_tasks())}")


class DemoController(MujocoController):
    HEAD_YAW, HEAD_PITCH = 0, 1  # indices in booster_deploy's real-robot joint order (K1_CFG.joint_names)

    def __init__(self, cfg, objects, cam, detector, nav, perceive_hz=10.0, llm_model=None, save_dir=None,
                 world=None, map_hz=5.0, save_map=None):
        super().__init__(cfg)
        # Rebuild the MuJoCo model with the camera and the objects, then restore the initial state
        # exactly as MujocoController.__init__ does.
        mjcf = self._expand_assets_placeholder(self.robot.cfg.mjcf_path)
        self.objects, self.cam = objects, cam
        self.world = world
        self.mj_model = scene.build_model(mjcf, objects, cam, world)
        self.mj_model.opt.timestep = self.cfg.mujoco.physics_dt
        self.mj_data = mujoco.MjData(self.mj_model)
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.mj_data.qpos[:] = np.concatenate(
            [self.cfg.mujoco.init_pos, self.cfg.mujoco.init_quat, self.robot.default_joint_pos.numpy()]
        )
        mujoco.mj_forward(self.mj_model, self.mj_data)
        self._ghost_mj_data = mujoco.MjData(self.mj_model)

        self.detector, self.nav = detector, nav
        self.perceive_dt = 1.0 / perceive_hz
        self.llm_model = llm_model
        self.save_dir = save_dir
        self._cmd = (0.0, 0.0, 0.0)
        self._inbox: queue.Queue = queue.Queue()
        self.popup = None
        self.gui = None
        self._stop = threading.Event()
        self._last_det = None  # (sim time, box) of the latest detection, for the head-camera overlay
        self._last_status = None
        self.renderer = None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        # mapping: the mapper only ever sees depth images and a camera pose (see _map_update)
        self.mapper = self.truth = None
        if world is not None:
            self.mapper = mapping.OccupancyGrid(world.bounds)
            self.truth = mapping.rasterize_truth(
                self.mapper, world.footprints(), [(r.x0, r.y0, r.x1, r.y1) for r in world.rooms])
        self.map_dt = 1.0 / map_hz
        self.save_map = save_map
        self.show_truth = False
        # Object memory + the autonomous policy. Nothing runs until a command arrives: the robot stands
        # still with its head forward.
        self.memory = mapping.ObjectMemory()
        self.explorer = None
        if world is not None:
            self.explorer = Explorer(ExplorerCfg(vx_cruise=nav.cfg.vx_max, vx_min=nav.cfg.vx_min,
                                                 stop_distance=nav.cfg.stop_distance))
        self.head_pan = False  # optional: sweep the head while you drive by hand (never while idle)
        self._head = [0.0, 0.15]  # head yaw / pitch actually commanded
        self.sim_speed = 1.0  # 1 = real time; 0 = as fast as possible
        self._t_sem = 0.0
        self._sem = None  # (time, [(label, box)]) of the latest detections, for the head-camera overlay
        self._last_ex_status = None
        self._manual = (0.0, 0.0)  # joystick / keyboard command (vx, wz), hold-to-move
        self._manual_cmd = (0.0, 0.0)  # the same, slew-limited
        self._map_cid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, scene.HEAD_CAM_NAME)

    # ------------------------------------------------------------------ command plumbing
    def update_vel_command(self):
        """Replaces the typed 'x y yaw' prompt: the navigator is the source of the walk command."""
        c = self.vel_command
        c.lin_vel_x = c.clamp_vx(self._cmd[0])
        c.lin_vel_y = self._cmd[1]
        c.ang_vel_yaw = self._cmd[2]

    def set_manual(self, fwd: float, turn: float) -> None:
        """Joystick. fwd 0..1 (stick up), turn -1..1 (+ = left). Hold-to-move: the GUI sends (0, 0) when
        the stick is released. Any motion cancels autonomous driving."""
        v = max(self.nav.cfg.vx_max, self.nav.cfg.vx_min)  # below vx_min the walk policy does nothing
        vx = 0.0 if fwd < 0.15 else max(self.nav.cfg.vx_min, min(fwd, 1.0) * v)
        wz = 0.0 if abs(turn) < 0.15 else max(-1.0, min(1.0, turn)) * 0.8
        self._manual = (vx, wz)
        if vx or wz:
            self._cancel_autonomy()

    def _cancel_autonomy(self) -> None:
        if self.explorer is not None and self.explorer.active:
            self.explorer.cancel()
        if self.nav.state != State.IDLE:
            self.nav.cancel()

    def _pose(self) -> tuple:
        """(x, y, yaw) of the body. TODO(localisation): ground truth today, an estimate later."""
        q = self.mj_data.qpos
        return float(q[0]), float(q[1]), mapping.yaw_of_quat(q[3:7])

    def _choose_cmd(self, t: float) -> tuple:
        """Walk command. Priority: the explorer while it has a mission, then the navigator, then the
        joystick (slew-limited). The head plays no part in this: see _head_targets."""
        if self.explorer is not None and self.explorer.active:
            vx, wz = self.explorer.step(t, self._pose(), self.mapper, self.memory)
            self._manual_cmd = (vx, wz)
            return (vx, 0.0, wz)
        nav_cmd = self.nav.step(t)
        if self.nav.state != State.IDLE:
            self._manual_cmd = (nav_cmd[0], nav_cmd[2])
            return nav_cmd
        dt = self.cfg.policy_dt
        vx = _slew(self._manual_cmd[0], self._manual[0], self.nav.cfg.max_accel * dt)
        wz = _slew(self._manual_cmd[1], self._manual[1], self.nav.cfg.max_yaw_accel * dt)
        self._manual_cmd = (vx, wz)
        return (vx, 0.0, wz)

    def _head_targets(self, t: float) -> tuple:
        """Where the head should look. Separate from the walk command on purpose: the head can sweep
        while the robot walks and the walking direction does not change. At rest the head faces forward;
        nothing pans it when the robot is idle."""
        if self.explorer is not None and self.explorer.active:
            want = (self.explorer.head_yaw, self.explorer.head_pitch)
        elif self.nav.state != State.IDLE:
            want = (self.nav.head_yaw, self.nav.head_pitch)
        elif self.head_pan and self._manual != (0.0, 0.0):
            want = (0.7 * math.sin(2 * math.pi * t / 7.0), 0.15)
        else:
            want = (0.0, 0.15)
        dt = self.cfg.policy_dt
        for k in (0, 1):
            self._head[k] += max(-1.5 * dt, min(1.5 * dt, want[k] - self._head[k]))
        return self._head[0], self._head[1]

    def submit_text(self, text: str) -> None:
        """Parse in the caller's thread (the LLM can take seconds); the control loop never blocks."""
        cmd = language.parse_command(text, self.llm_model)
        self._inbox.put((text, cmd))

    def request_stop(self) -> None:
        self._stop.set()

    def _say(self, text: str) -> None:
        print(text)
        if self.popup is not None:
            self.popup.say(text)
        if self.gui is not None:
            self.gui.say(text)

    def start_popup(self) -> None:
        """Command window in its own process; falls back to the terminal if it cannot open."""

        def unavailable(reason: str) -> None:
            print(f"(command window unavailable: {reason})\n"
                  "For the window: sudo apt install python3-tk  (needs WSLg or an X display). "
                  "Typing commands in this terminal instead.")
            self.popup = None
            self.start_stdin_thread()

        self.popup = popup.PopupWindow(self.submit_text, unavailable, [o.name for o in self.objects])

    def start_stdin_thread(self) -> None:
        def loop():
            for line in sys.stdin:
                if line.strip():
                    self.submit_text(line.strip())

        threading.Thread(target=loop, daemon=True).start()

    def _drain_inbox(self, t: float) -> None:
        while True:
            try:
                text, cmd = self._inbox.get_nowait()
            except queue.Empty:
                return
            self._say(f'> "{text}"  ->  {cmd.action} {cmd.target or ""}'
                      f'{"" if cmd.stop_distance is None else f" (stop {cmd.stop_distance} m)"}  [{cmd.source}]')
            if cmd.action == "go_to" and scene.find_object(self.objects, cmd.target) is None:
                self._say(f"  note: nothing called '{cmd.target}' is in this scene "
                          f"({', '.join(o.name for o in self.objects)})")
            self._manual = (0.0, 0.0)
            if cmd.action == "explore" and self.explorer is None:
                self._say("  exploring needs the three-room world (run without --world open)")
            elif self.explorer is not None:
                if self.nav.state != State.IDLE:
                    self.nav.cancel()
                if cmd.action == "stop":
                    self.explorer.cancel()
                elif cmd.action == "explore":
                    self.explorer.start_explore(t)
                else:
                    obj = scene.find_object(self.objects, cmd.target)
                    self.explorer.start_goto(obj.name if obj is not None else cmd.target, t, cmd.stop_distance)
            elif cmd.action == "stop":
                self.nav.cancel()
            else:
                self.nav.set_target(cmd.target, t, cmd.stop_distance)

    # ------------------------------------------------------------------ perception
    def _perceive(self, t: float) -> None:
        query = self.nav.target
        if query is None or self.nav.state not in (State.SEARCH, State.APPROACH):
            return
        r = self.renderer
        r.update_scene(self.mj_data, camera=scene.HEAD_CAM_NAME)
        rgb = r.render().copy()
        dets = self.detector.detect(rgb, query)
        if self.save_dir:
            self._save_frame(rgb, dets, t)
        self._last_det = (t, dets[0].box) if dets else None
        if not dets:
            return
        r.enable_depth_rendering()
        r.update_scene(self.mj_data, camera=scene.HEAD_CAM_NAME)
        depth = r.render().copy()
        r.disable_depth_rendering()
        z = perception.box_depth(depth, dets[0].box)
        if z is None:
            return
        p = perception.target_in_body_frame(
            self.mj_model, self.mj_data, scene.HEAD_CAM_NAME, self.cam, dets[0].center, z
        )
        self.nav.observe(t, (float(p[0]), float(p[1])), perception.pixel_angles(self.cam, dets[0].center))

    # ------------------------------------------------------------------ mapping
    def _camera_pose(self):
        """Camera pose handed to the mapper. TODO(localisation): today this is the simulator's ground
        truth. Replace it with the estimated pose and nothing in mapping.py has to change."""
        R = self.mj_data.cam_xmat[self._map_cid].reshape(3, 3).copy()
        t = self.mj_data.cam_xpos[self._map_cid].copy()
        return R, t

    def _map_update(self, t: float) -> None:
        r = self.renderer
        r.enable_depth_rendering()
        r.update_scene(self.mj_data, camera=scene.HEAD_CAM_NAME)
        depth = r.render().copy()
        r.disable_depth_rendering()
        R, tc = self._camera_pose()
        x, y, _ = self._pose()
        self.mapper.integrate(tc, mapping.depth_to_points(depth, self.cam, R, tc))
        self.mapper.clear_unknown(x, y)  # the ground at the robot's feet is below the camera's view
        if self.detector is not None and t >= self._t_sem:
            self._t_sem = t + 0.4
            self._semantic_update(t, depth, R, tc)

    def _semantic_update(self, t: float, depth: np.ndarray, R, tc) -> None:
        """Detect every known object kind in view and fold the sightings into the object memory."""
        rgb = None
        if not isinstance(self.detector, perception.OracleDetector):
            self.renderer.update_scene(self.mj_data, camera=scene.HEAD_CAM_NAME)
            rgb = self.renderer.render().copy()
        dets = perception.detect_all(self.detector, rgb, [o.name for o in self.objects])
        self._sem = (t, [(d.label, d.box) for d in dets])
        for d in dets:
            res = self.memory.observe(t, d.label, d.box, depth, self.cam, R, tc, self.mapper)
            if res is not None and res[1]:  # first time this object has been seen often enough to count
                o = res[0]
                self._say(f"[{t:5.1f}s] mapped {o.label} at ({o.x:.1f}, {o.y:.1f}) in "
                          f"{self.world.room_at(o.x, o.y) or 'a doorway'}")

    def _map_image(self) -> np.ndarray:
        R, t = self._camera_pose()
        fwd = -R[:, 2]  # the camera looks along its -z axis
        half = math.atan((self.cam.width / 2) / self.cam.fx)
        robot = (*self._pose()[:2], self._pose()[2])
        ex = self.explorer
        live = ex is not None and ex.active
        return self.mapper.to_image(
            scale=2, robot=robot, fov=(math.atan2(fwd[1], fwd[0]), half, 1.6),
            truth=self.truth if self.show_truth else None, objects=self.memory.confirmed(),
            path=ex.path if live else None, goal=ex.goal if live else None,
            frontiers=ex.frontier_pts if live else None)

    def _save_frame(self, rgb, dets, t) -> None:
        from PIL import Image, ImageDraw

        im = Image.fromarray(rgb)
        dr = ImageDraw.Draw(im)
        for d in dets[:3]:
            dr.rectangle(d.box, outline=(255, 255, 0), width=3)
            dr.text((d.box[0] + 3, max(d.box[1] - 12, 0)), f"{d.label} {d.score:.2f}", fill=(255, 255, 0))
        im.save(os.path.join(self.save_dir, f"{t:07.2f}.png"))

    # ------------------------------------------------------------------ main loop
    def run_demo(self, viewer=False, duration=120.0, realtime=False, exit_on_done=True, gui=None):
        with contextlib.ExitStack() as renderers:
            self._run_demo(renderers, viewer, duration, realtime, exit_on_done, gui)

    def _run_demo(self, renderers, viewer, duration, realtime, exit_on_done, gui):
        self.gui = gui
        try:
            self.renderer = renderers.enter_context(
                mujoco.Renderer(self.mj_model, self.cam.height, self.cam.width)
            )
        except Exception as e:  # GL context problems are the usual cause
            sys.exit(
                f"Could not create the offscreen renderer ({e}).\n"
                "Try a different backend:  MUJOCO_GL=glfw (needs a display / WSLg)  or  MUJOCO_GL=osmesa "
                "(sudo apt install libosmesa6; slow but always works)."
            )
        if isinstance(self.detector, perception.OracleDetector):
            self.detector.bind(self.mj_model, self.mj_data, self.renderer, scene.HEAD_CAM_NAME, self.objects)
        world_r = None
        if gui is not None:
            world_cam = mujoco.MjvCamera()
            if self.world is not None:
                # fixed overhead view (walls would block a chase camera): +x to the right, +y up on screen,
                # the same orientation as the map
                world_r = renderers.enter_context(mujoco.Renderer(self.mj_model, 360, 480))
                b = self.world.bounds
                world_cam.lookat[:] = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.0]
                world_cam.distance, world_cam.elevation, world_cam.azimuth = 12.0, -90.0, 90.0
            else:
                world_r = renderers.enter_context(mujoco.Renderer(self.mj_model, 480, 640))
                world_cam.distance, world_cam.elevation, world_cam.azimuth = 4.2, -28.0, 0.0
            realtime = True  # a window should show the robot at real-time speed
            wall0, sim0, t_frame = time.perf_counter(), float(self.mj_data.time), 0.0
        cm = (
            mujoco.viewer.launch_passive(self.mj_model, self.mj_data, show_left_ui=False, show_right_ui=False)
            if viewer
            else contextlib.nullcontext()
        )
        step_dt = self.cfg.mujoco.physics_dt * self.cfg.mujoco.decimation
        t_perc, t_print, t_map, done_since = 0.0, 0.0, 0.0, None
        with cm as v:
            if v is not None:
                v.cam.elevation = -20
                v.cam.distance = 3.5
            self.update_state()
            self.start()
            while self.is_running and not self._stop.is_set():
                if v is not None and not v.is_running():
                    break
                t = float(self.mj_data.time)
                if t > duration:
                    print(f"\nreached --duration {duration:.0f}s, stopping")
                    break

                self._drain_inbox(t)
                if t >= t_perc:
                    t_perc = t + self.perceive_dt
                    self._perceive(t)
                if self.mapper is not None and t >= t_map:
                    t_map = t + self.map_dt
                    self._map_update(t)
                self._cmd = self._choose_cmd(t)
                self.update_vel_command()
                status = (self.nav.state, self.nav.message)
                if status != self._last_status and self.nav.state != State.IDLE:
                    self._last_status = status
                    self._say(f"[{t:5.1f}s] {self.nav.state.value}: {self.nav.message}")
                if self.explorer is not None:
                    est = (self.explorer.state, self.explorer.message)
                    if est != self._last_ex_status and self.explorer.state != ExState.IDLE:
                        self._last_ex_status = est
                        self._say(f"[{t:5.1f}s] {self.explorer.state.value}: {self.explorer.message}")

                self.update_state()
                targets = self.policy_step().clone()
                hy, hp = self._head_targets(t)  # the head is driven separately from the walk command
                targets[self.HEAD_YAW] = float(hy)
                targets[self.HEAD_PITCH] = float(hp)
                self.ctrl_step(targets)

                if t >= t_print:
                    t_print = t + 1.0
                    self._print_status(t)
                if v is not None:
                    v.cam.lookat[:] = self.mj_data.qpos[0:3]
                    v.sync()
                if realtime and v is not None:
                    time.sleep(step_dt)
                if gui is not None:
                    if t >= t_frame:
                        t_frame = t + 1 / 12
                        gui.push_frame(*self._gui_frames(world_r, world_cam, t))
                    if self.sim_speed > 0:  # pace the sim to the wall clock (scaled by --sim-speed)
                        ahead = (t - sim0) / self.sim_speed - (time.perf_counter() - wall0)
                        if ahead > 0:
                            time.sleep(min(ahead, 0.05))
                if exit_on_done and (self.nav.done or (self.explorer is not None and self.explorer.done)):
                    done_since = done_since if done_since is not None else t
                    if t - done_since > 2.0:  # let it settle before reporting
                        break
        self._report()
        if self.popup is not None:
            self.popup.close()

    def _gui_frames(self, world_r, world_cam, t: float):
        if self.world is None:
            world_cam.lookat[:] = self.mj_data.qpos[0:3] + np.array([1.0, 0.0, 0.3])
        world_r.update_scene(self.mj_data, camera=world_cam)
        world = world_r.render().copy()
        self.renderer.update_scene(self.mj_data, camera=scene.HEAD_CAM_NAME)
        head = self.renderer.render().copy()
        def outline(box, color):
            x0, y0, x1, y1 = (int(round(v)) for v in box)
            h, w = head.shape[:2]
            x0, x1 = max(x0, 0), min(x1, w - 1)
            y0, y1 = max(y0, 0), min(y1, h - 1)
            for sl in ((slice(y0, y1 + 1), slice(x0, x0 + 3)), (slice(y0, y1 + 1), slice(x1 - 2, x1 + 1)),
                       (slice(y0, y0 + 3), slice(x0, x1 + 1)), (slice(y1 - 2, y1 + 1), slice(x0, x1 + 1))):
                head[sl] = color

        if self._sem is not None and t - self._sem[0] < 0.6:
            for _, box in self._sem[1]:
                outline(box, (0, 255, 255))  # cyan: any object the robot recognises
        if self._last_det is not None and t - self._last_det[0] < 0.6:
            outline(self._last_det[1], (255, 255, 0))  # yellow: the target the navigator is chasing
        if head.shape[1] >= 640:
            head = np.ascontiguousarray(head[::2, ::2])  # show it at half size so three panels fit on screen
        return world, head, (self._map_image() if self.mapper is not None else None)

    def _print_status(self, t: float) -> None:
        est = self.nav.estimate
        x, y = self.mj_data.qpos[0], self.mj_data.qpos[1]
        if self.explorer is not None:
            mode = self.explorer.state.value if self.explorer.state != ExState.IDLE else (
                "manual" if self._manual != (0.0, 0.0) else "idle")
            e = f"{self.explorer.mission or '-'}{' ' + self.explorer.label if self.explorer.label else ''}"
            line = (f"t={t:6.1f}s {mode:16s} {e:18s} cmd vx={self._cmd[0]:.2f} wz={self._cmd[2]:+.2f} "
                    f"base=({x:.2f},{y:.2f})")
            if self.gui is not None:
                known = ", ".join(f"{o.label} [{self.world.room_at(o.x, o.y) or 'door'}]"
                                  for o in self.memory.confirmed())
                self.gui.set_known("Known objects: " + (known or "none yet"))
        else:
            e = f"dist {est[0]:.2f} m bearing {math.degrees(est[1]):+5.1f} deg" if est else "no estimate"
            line = (f"t={t:6.1f}s {self.nav.state.value:8s} {e:34s} cmd vx={self._cmd[0]:.2f} wz={self._cmd[2]:+.2f} "
                    f"base=({x:.2f},{y:.2f}) z={self.mj_data.qpos[2]:.2f}")
        if self.mapper is not None:
            sc = self.mapper.score(self.truth)
            room = self.world.room_at(x, y) or "doorway"
            line += (f" | {room} | map: walls {sc['recall'] * 100:.0f}%  free floor {sc['free'] * 100:.0f}%  "
                     f"precision {sc['precision'] * 100:.0f}%")
        if self.gui is not None:
            self.gui.set_status(line)
        else:
            print(line)

    def _report(self) -> None:
        ex = self.explorer
        if ex is not None and ex.mission:
            print(f"\nresult: {ex.state.value} - {ex.message}")
            obj = next((o for o in self.objects if o.name == ex.label), None) if ex.label else None
        else:
            print(f"\nresult: {self.nav.state.value} - {self.nav.message}")
            obj = scene.find_object(self.objects, self.nav.target) if self.nav.target else None
        if obj is not None:
            x, y = self.mj_data.qpos[0], self.mj_data.qpos[1]
            print(f"ground truth: robot is {math.hypot(obj.xy[0] - x, obj.xy[1] - y):.2f} m from the "
                  f"centre of the {obj.name}")
        if not self.is_running and not self.nav.done and not (ex is not None and ex.done):
            print("(the walk policy's fall detector stopped the run)")
        for o in self.memory.confirmed():
            true = next((w for w in self.objects if w.name == o.label), None)
            if true is not None:
                print(f"  remembered {o.label:13s} at ({o.x:5.2f}, {o.y:5.2f}), true ({true.xy[0]:5.2f}, "
                      f"{true.xy[1]:5.2f}), error {math.hypot(o.x - true.xy[0], o.y - true.xy[1]):.2f} m")
        if self.mapper is not None:
            sc = self.mapper.score(self.truth)
            print(f"map after {self.mapper.n_scans} scans: walls found {sc['recall'] * 100:.0f}%, "
                  f"free floor found {sc['free'] * 100:.0f}%, precision {sc['precision'] * 100:.0f}%")
            if self.save_map:
                np.save(self.save_map + ".npy", self.mapper.L)
                try:
                    self.mapper.save_png(self.save_map + ".png", scale=3, truth=self.truth)
                    print(f"map saved to {self.save_map}.png and .npy")
                except ImportError:
                    print(f"map log-odds saved to {self.save_map}.npy (pip install pillow for the PNG)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="k1_walk")
    ap.add_argument("--command", help="run one command and exit when done (otherwise: interactive prompt)")
    ap.add_argument("--detector", default="oracle", choices=["oracle", "yoloworld", "color"],
                    help="'oracle' = simulator ground truth, no model (tests navigation); 'yoloworld' = open-vocabulary "
                         "model; 'color' = colour threshold (only for plain coloured objects)")
    ap.add_argument("--yolo-weights", default="yolov8s-worldv2.pt",
                    help="YOLO-World checkpoint name or local path")
    ap.add_argument("--terminal", action="store_true", help="type commands in this terminal instead of a window")
    ap.add_argument("--llm-model", default=None, help="Ollama model for command parsing, e.g. qwen2.5:3b (default: rules)")
    ap.add_argument("--viewer", action="store_true",
                    help="use the native MuJoCo viewer (plus a separate command window) instead of the single-window GUI")
    ap.add_argument("--duration", type=float, default=None, help="max simulated seconds (default: 120, or 3600 in the window)")
    ap.add_argument("--realtime", action="store_true", help="pace the viewer at real time")
    ap.add_argument("--keep-running", action="store_true", help="do not exit after arriving")
    ap.add_argument("--stop-distance", type=float, default=0.6)
    ap.add_argument("--max-speed", type=float, default=0.35, help="forward speed cap in m/s")
    ap.add_argument("--perceive-hz", type=float, default=10.0)
    ap.add_argument("--cam-size", default="640x480")
    ap.add_argument("--save-frames", default=None, help="directory for annotated camera frames")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--world", default="rooms", choices=["rooms", "open"],
                    help="'rooms' = three walled rooms with live mapping (default); 'open' = the original open floor")
    ap.add_argument("--sim-speed", type=float, default=1.0,
                    help="window mode: 1 = real time, 2 = twice as fast, 0 = as fast as the computer allows")
    ap.add_argument("--map-hz", type=float, default=5.0, help="depth frames integrated into the map per second")
    ap.add_argument("--save-map", default=None, help="path prefix; writes <prefix>.png and <prefix>.npy at the end")
    args = ap.parse_args()

    if args.duration is None:
        args.duration = 120.0 if (args.command or args.viewer) else 3600.0
    w, h = (int(x) for x in args.cam_size.lower().split("x"))
    cam = scene.CameraCfg(width=w, height=h)
    cfg = load_task(args.task)
    cfg.policy.device = args.device
    nav = Navigator(NavCfg(stop_distance=args.stop_distance, vx_max=args.max_speed))
    world = scene.three_room_world() if args.world == "rooms" else None
    ctl = DemoController(
        cfg, world.objects if world else scene.default_objects(), cam, perception.make_detector(args.detector, weights=args.yolo_weights), nav,
        perceive_hz=args.perceive_hz, llm_model=args.llm_model, save_dir=args.save_frames,
        world=world, map_hz=args.map_hz, save_map=args.save_map,
    )
    ctl.sim_speed = args.sim_speed
    interactive = args.command is None
    if interactive:
        print("Objects in the scene: " + ", ".join(o.name for o in ctl.objects))
        if args.terminal:
            print('Type a command (e.g. "walk to the chair", "stop"), then Enter.')
            ctl.start_stdin_thread()
        elif args.viewer:
            print("Opening the command window...")
            ctl.start_popup()
        else:
            try:
                import gui as gui_mod
                window = gui_mod.DemoGui(ctl, [o.name for o in ctl.objects])
            except Exception as e:  # tkinter missing, no display
                print(f"(single-window mode unavailable: {e})\nFor it: sudo apt install python3-tk. "
                      "Falling back to terminal input, no window.")
                window = None
            if window is not None:
                window.run(duration=args.duration, exit_on_done=False)
                return
            ctl.start_stdin_thread()
    else:
        ctl.submit_text(args.command)
    ctl.run_demo(viewer=args.viewer, duration=args.duration, realtime=args.realtime,
                 exit_on_done=not (interactive or args.keep_running))


if __name__ == "__main__":
    main()
