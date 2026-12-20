"""K1 walk-to-object with YOLO-World and an optional local Ollama model.

From the repository root, with the Module 02 environment active:
    python 03_yoloworld_local_llm/run_demo.py --command "walk to the chair"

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
# Prefer this module's parser and detector, then use Module 02's shared files.
sys.path[:0] = [str(module_dir), str(module_dir.parent / "02_oracle_walk_to_object")]
sys.path.append(".")  # booster_deploy root (for `tasks`), same as scripts/deploy.py

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen camera rendering; see --help if this fails

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

import language  # noqa: E402
import perception  # noqa: E402
import popup  # noqa: E402
import scene  # noqa: E402
from navigator import NavCfg, Navigator, State  # noqa: E402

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

    def __init__(self, cfg, objects, cam, detector, nav, perceive_hz=10.0, llm_model=None, save_dir=None):
        super().__init__(cfg)
        # Rebuild the MuJoCo model with the camera and the objects, then restore the initial state
        # exactly as MujocoController.__init__ does.
        mjcf = self._expand_assets_placeholder(self.robot.cfg.mjcf_path)
        self.objects, self.cam = objects, cam
        self.mj_model = scene.build_model(mjcf, objects, cam)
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

    # ------------------------------------------------------------------ command plumbing
    def update_vel_command(self):
        """Replaces the typed 'x y yaw' prompt: the navigator is the source of the walk command."""
        c = self.vel_command
        c.lin_vel_x = c.clamp_vx(self._cmd[0])
        c.lin_vel_y = self._cmd[1]
        c.ang_vel_yaw = self._cmd[2]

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
            if cmd.action == "stop":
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
            world_r = renderers.enter_context(mujoco.Renderer(self.mj_model, 480, 640))
            world_cam = mujoco.MjvCamera()
            world_cam.distance, world_cam.elevation, world_cam.azimuth = 4.2, -28.0, 0.0
            realtime = True  # a window should show the robot at real-time speed
            wall0, sim0, t_frame = time.perf_counter(), float(self.mj_data.time), 0.0
        cm = (
            mujoco.viewer.launch_passive(self.mj_model, self.mj_data, show_left_ui=False, show_right_ui=False)
            if viewer
            else contextlib.nullcontext()
        )
        step_dt = self.cfg.mujoco.physics_dt * self.cfg.mujoco.decimation
        t_perc, t_print, done_since = 0.0, 0.0, None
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
                self._cmd = self.nav.step(t)
                self.update_vel_command()
                status = (self.nav.state, self.nav.message)
                if status != self._last_status and self.nav.state != State.IDLE:
                    self._last_status = status
                    self._say(f"[{t:5.1f}s] {self.nav.state.value}: {self.nav.message}")

                self.update_state()
                targets = self.policy_step().clone()
                targets[self.HEAD_YAW] = float(self.nav.head_yaw)
                targets[self.HEAD_PITCH] = float(self.nav.head_pitch)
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
                    ahead = (t - sim0) - (time.perf_counter() - wall0)  # pace the sim to the wall clock
                    if ahead > 0:
                        time.sleep(min(ahead, 0.05))
                if exit_on_done and self.nav.done:
                    done_since = done_since if done_since is not None else t
                    if t - done_since > 2.0:  # let it settle before reporting
                        break
        self._report()
        if self.popup is not None:
            self.popup.close()

    def _gui_frames(self, world_r, world_cam, t: float):
        world_cam.lookat[:] = self.mj_data.qpos[0:3] + np.array([1.0, 0.0, 0.3])
        world_r.update_scene(self.mj_data, camera=world_cam)
        world = world_r.render().copy()
        self.renderer.update_scene(self.mj_data, camera=scene.HEAD_CAM_NAME)
        head = self.renderer.render().copy()
        if self._last_det is not None and t - self._last_det[0] < 0.6:
            x0, y0, x1, y1 = (int(round(v)) for v in self._last_det[1])
            h, w = head.shape[:2]
            x0, x1 = max(x0, 0), min(x1, w - 1)
            y0, y1 = max(y0, 0), min(y1, h - 1)
            for sl in ((slice(y0, y1 + 1), slice(x0, x0 + 3)), (slice(y0, y1 + 1), slice(x1 - 2, x1 + 1)),
                       (slice(y0, y0 + 3), slice(x0, x1 + 1)), (slice(y1 - 2, y1 + 1), slice(x0, x1 + 1))):
                head[sl] = (255, 255, 0)
        return world, head

    def _print_status(self, t: float) -> None:
        est = self.nav.estimate
        e = f"dist {est[0]:.2f} m bearing {math.degrees(est[1]):+5.1f} deg" if est else "no estimate"
        x, y = self.mj_data.qpos[0], self.mj_data.qpos[1]
        line = (f"t={t:6.1f}s {self.nav.state.value:8s} {e:34s} cmd vx={self._cmd[0]:.2f} wz={self._cmd[2]:+.2f} "
                f"base=({x:.2f},{y:.2f}) z={self.mj_data.qpos[2]:.2f}")
        if self.gui is not None:
            self.gui.set_status(line)
        else:
            print(line)

    def _report(self) -> None:
        print(f"\nresult: {self.nav.state.value} - {self.nav.message}")
        obj = scene.find_object(self.objects, self.nav.target) if self.nav.target else None
        if obj is not None:
            x, y = self.mj_data.qpos[0], self.mj_data.qpos[1]
            print(f"ground truth: robot is {math.hypot(obj.xy[0] - x, obj.xy[1] - y):.2f} m from the "
                  f"centre of the {obj.name}")
        if not self.is_running and not self.nav.done:
            print("(the walk policy's fall detector stopped the run)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="k1_walk")
    ap.add_argument("--command", help="run one command and exit when done (otherwise: interactive prompt)")
    ap.add_argument("--detector", default="yoloworld", choices=["oracle", "yoloworld", "color"],
                    help="'yoloworld' = open-vocabulary model (default in this set); 'oracle' = simulator ground "
                         "truth, no model; 'color' = colour threshold (only for plain coloured objects)")
    ap.add_argument("--yolo-weights", default="yolov8s-worldv2.pt",
                    help="YOLO-World checkpoint name or local path")
    ap.add_argument("--terminal", action="store_true", help="type commands in this terminal instead of a window")
    ap.add_argument("--llm-model", default="qwen2.5:3b",
                    help="Ollama model for command parsing (default qwen2.5:3b; falls back to rules if Ollama is not "
                         "running; pass '' to use rules only)")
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
    args = ap.parse_args()

    if args.duration is None:
        args.duration = 120.0 if (args.command or args.viewer) else 3600.0
    w, h = (int(x) for x in args.cam_size.lower().split("x"))
    cam = scene.CameraCfg(width=w, height=h)
    cfg = load_task(args.task)
    cfg.policy.device = args.device
    nav = Navigator(NavCfg(stop_distance=args.stop_distance, vx_max=args.max_speed))
    ctl = DemoController(
        cfg, scene.default_objects(), cam, perception.make_detector(args.detector, weights=args.yolo_weights), nav,
        perceive_hz=args.perceive_hz, llm_model=(args.llm_model or None), save_dir=args.save_frames,
    )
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
