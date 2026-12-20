"""The live demo, minus the window: a persistent scene, a walker, a policy, a world camera and the logic that ties them.

Three threads:
  * simulation thread  steps the walker in (scaled) real time and renders both cameras. It owns every GL context.
  * inference thread   asks the policy for action chunks in the background (mode "realtime"), so the robot keeps moving
                       while a 0.5 s model query is in flight. A chunk predicted from the image at time t0 covers
                       t0 .. t0+0.8 s, and when it arrives late the step that matches "now" is used, so the delay
                       is covered by the chunk. This is how real-robot VLAs are run.
  * the caller's thread (the window) sends commands and reads frames.
mode "sync" stops the simulation during every query instead, exactly like eval_policy.py: choppy on screen, but the
conditions the policy was measured under.

The robot has no obstacle avoidance and was never trained with objects in its path, so a command is refused when the
straight line to the object passes close to another object (--allow-blocked overrides).
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import scene  # noqa: E402
import vla_common as C  # noqa: E402
from gen_data import robot_health  # noqa: E402
from policy_api import Policy, jpeg_roundtrip  # noqa: E402
from unknown_objects import (MODES, NOVEL_COLORS, NOVEL_SHAPES, is_unknown, kind_of, radius_of, scene_object,  # noqa: E402
                             unknown_combos)
from vla_episode import COLORS, CORRIDOR, SHAPES, TRAIN_COMBOS, ObjSpec, _obj, build_world, make_customize, sample_episode  # noqa: E402

STOP_THRESHOLD = 0.5
STOP_CONFIRM = 2  # consecutive ticks (0.2 s apart) above the threshold, like the evaluator
STALE_LIMIT = 1.6  # s: a chunk older than this is not trusted; the robot stands still instead
GRID_GROUP = 5  # geom group for the floor grid: off by default, so the head camera (and the model) never see it
WORLD_FPS_STEPS = 2  # render the world view every 2nd policy step = 25 frames per second of sim time
STOP_WORDS = ("stop", "halt", "cancel", "freeze")
COLOR_WORDS = set(COLORS) | set(NOVEL_COLORS)  # words for which the demo can build an object
SHAPE_WORDS = set(SHAPES) | set(NOVEL_SHAPES)
FILLER_WORDS = {"go", "to", "the", "a", "an", "walk", "move", "head", "towards", "toward", "up", "over", "please", "and", "near",
                "next", "find", "get", "reach", "thing", "one", "object", "item", "at", "for", "me", "robot", "now", "then",
                "k1", "can", "you", "could", "would", "i", "want", "it", "that", "this"}  # words that name no object


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # very old Pillow
        return ImageFont.load_default()


def demo_layout(seed: int, n: int = 5, unknown: str = "none", k_unknown: int = 2):
    """n objects around the robot's start, evenly spread in direction so that the straight path to every object is
    clear. Starts from a set that always includes a pair sharing a color and a pair sharing a shape (the audience can
    see the model telling look-alikes apart), all from training combinations. With unknown != "none", k_unknown of them
    are then replaced by objects the model has never seen (see unknown_objects.py)."""
    assert 3 <= n <= 8 and unknown in MODES and 0 <= k_unknown < n
    # "none" keeps the original random stream, so scenes without unknown objects are unchanged
    rng = np.random.default_rng([4242, int(seed)] + ([] if unknown == "none" else [1 + MODES.index(unknown)]))
    for _ in range(500):
        c0 = TRAIN_COMBOS[rng.integers(len(TRAIN_COMBOS))]
        combos = [c0]
        same_color = [c for c in TRAIN_COMBOS if c[0] == c0[0] and c not in combos]
        combos.append(same_color[rng.integers(len(same_color))])
        same_shape = [c for c in TRAIN_COMBOS if c[1] == c0[1] and c not in combos]
        combos.append(same_shape[rng.integers(len(same_shape))])
        while len(combos) < n:
            c = TRAIN_COMBOS[rng.integers(len(TRAIN_COMBOS))]
            if c not in combos:
                combos.append(c)
        order = rng.permutation(len(combos))
        combos = [combos[i] for i in order]
        if unknown != "none" and k_unknown:  # swap some of them for objects the model has never seen
            new = unknown_combos(unknown, rng, k_unknown, exclude=combos)
            for slot, c in zip(rng.choice(len(combos), k_unknown, replace=False), new):
                combos[slot] = c
        step, a0 = 2 * math.pi / n, rng.uniform(0, 2 * math.pi)
        objs = []
        for i, c in enumerate(combos):
            a, d = a0 + i * step + rng.uniform(-0.15, 0.15) * step, rng.uniform(2.0, 4.0)
            objs.append(_obj(rng, c, d * math.cos(a), d * math.sin(a)))
        if all(math.hypot(p.x - q.x, p.y - q.y) >= 0.8 for i, p in enumerate(objs) for q in objs[i + 1:]):
            return objs, float(rng.uniform(-math.pi, math.pi))
    raise RuntimeError("could not lay out the demo scene")


@dataclass
class _Active:
    id: int
    spec: ObjSpec | None  # the one object that fits the request, or None if zero or several fit
    instruction: str
    t_start: float
    matches: list = field(default_factory=list)  # every object in the room that fits the request
    colors: frozenset = frozenset()
    shapes: frozenset = frozenset()


@dataclass
class _Chunk:
    cmd_id: int
    t_obs: float
    chunk: np.ndarray
    stop: np.ndarray
    latency: float


class DemoEngine:
    def __init__(self, walker, policy: Policy, *, seed: int = 0, n_objects: int = 5, mode: str = "realtime",
                 speed: float = 1.0, world_size=(640, 480), raw_text: bool = False, allow_blocked: bool = False,
                 time_limit: float = C.TIME_LIMIT, render_world: bool = True, fovy: float = 58.0, grid: bool = True,
                 unknown: str = "none", n_unknown: int = 2, log_path: str | None = None, free_text: bool = False, say=print):
        assert mode in ("realtime", "sync")
        self.walker, self.policy, self.mode, self.speed = walker, policy, mode, speed
        self.seed, self.n_objects, self.world_size = seed, n_objects, tuple(world_size)
        self.raw_text, self.allow_blocked, self.time_limit = raw_text, allow_blocked, time_limit
        self.render_world, self.fovy, self.grid, self.say = render_world, fovy, grid, say
        self.unknown, self.n_unknown, self.log_path, self.free_text = unknown, n_unknown, log_path, free_text
        self.unknown_names: list = []
        self._lock = threading.Lock()
        self._requests: list = []
        self._quit = False
        self._frames = {"world": None, "head": None, "id": 0}
        self.status = {"state": "starting", "latency_ms": None, "stop_prob": None, "cmd": (0.0, 0.0), "speed": None,
                       "instruction": None}
        self.objects: list = []
        self.scene_id = 0
        self._chunk: _Chunk | None = None
        self._obs = None
        self._obs_seq = 0
        self._need_reset = False
        self._abort_msg: str | None = None
        self.active: _Active | None = None
        self.phase = "idle"  # idle | running | holding
        self._cmd_id = 0
        self.view_az, self.view_dist, self.view_el = 150.0, 5.6, -32.0
        self._threads: list = []
        self._ready = threading.Event()
        self.error: str | None = None
        self.head_r = self.world_r = None
        self.t = 0.0

    # ------------------------------------------------------------------ public API (any thread)
    def start(self):
        t = threading.Thread(target=self._run, daemon=True)
        t.start()
        self._threads.append(t)
        if self.mode == "realtime":
            t2 = threading.Thread(target=self._infer_loop, daemon=True)
            t2.start()
            self._threads.append(t2)

    def wait_ready(self, timeout=120.0) -> bool:
        return self._ready.wait(timeout)

    def quit(self):
        self._quit = True
        for t in self._threads:
            t.join(timeout=5)

    def _post(self, kind, payload=None):
        with self._lock:
            self._requests.append((kind, payload))

    def submit_command(self, text: str):
        self._post("command", text)

    def stop(self):
        self._post("stop")

    def reset_robot(self):
        self._post("reset")

    def new_scene(self):
        self._post("new_scene")

    def set_free_text(self, on: bool):
        self.free_text = bool(on)

    def set_unknown(self, mode: str):
        self._post("unknown", mode)

    def rotate_view(self, d_az: float):
        self.view_az = (self.view_az + d_az) % 360

    def zoom(self, factor: float):
        self.view_dist = float(np.clip(self.view_dist * factor, 2.0, 12.0))

    def snapshot(self) -> dict:
        with self._lock:
            return {"world": self._frames["world"], "head": self._frames["head"], "id": self._frames["id"],
                    "status": dict(self.status), "objects": list(self.objects), "scene_id": self.scene_id,
                    "unknown_names": list(self.unknown_names), "unknown_mode": self.unknown}

    # ------------------------------------------------------------------ scene
    def _build_scene(self):
        self._close_renderers()
        base = sample_episode("val", self.seed)  # floor, walls and lighting come from the sampler
        specs, yaw = demo_layout(self.seed, self.n_objects, self.unknown, self.n_unknown)
        floor = base.floor_rgb
        brightness = sum(floor) / 3
        names = [s.color for s in specs]
        if "white" in names and brightness > 0.7:
            floor = (0.30, 0.30, 0.32)  # a white object on a white floor would be invisible
        if "black" in names and brightness < 0.4:
            floor = (0.68, 0.68, 0.70)
        # `base` already holds valid known objects, which build_world needs; they are replaced just below
        ep = dataclasses.replace(base, start_yaw=yaw, head_yaw_off=0.0, head_pitch_off=0.0, floor_rgb=floor)
        self.ep, self.specs, self.start_yaw = ep, specs, yaw
        self.world = dataclasses.replace(build_world(ep), objects=[scene_object(s) for s in specs])
        ww, wh = self.world_size
        cfg = scene.CameraCfg(width=max(256, ww), height=max(192, wh), fovy_deg=self.fovy)
        lighting = make_customize(ep)

        def customize(spec):
            lighting(spec)
            if self.grid:
                _add_floor_grid(spec, ep.floor_rgb)

        model = scene.build_model(self.walker.mjcf, self.world.objects, cfg, self.world, customize=customize)
        self.head_yaw, self.head_pitch = C.HEAD_YAW, C.HEAD_PITCH
        self.walker.reset(model, yaw, self.head_yaw, self.head_pitch)
        self.model = self.walker.model
        self.head_r = mujoco.Renderer(self.model, 192, 256)
        self.world_r = mujoco.Renderer(self.model, wh, ww)
        self._world_opt = mujoco.MjvOption()
        self._world_opt.geomgroup[GRID_GROUP] = 1  # the floor grid is visible to the world camera only
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._look = np.array([0.0, 0.0, 0.5])
        self.filt = C.SafetyFilter()
        self.t, self.next_tick, self._steps = 0.0, 0.0, 0
        self._wall0 = time.perf_counter()
        self.phase, self.active, self._chunk, self._obs = "idle", None, None, None
        self.stop_run, self.hold_until = 0, 0.0
        self._last_head = None
        with self._lock:
            self.objects = [o.name for o in self.world.objects]
            self.unknown_names = [s.name for s in specs if is_unknown(s)]
            self.scene_id += 1
            self.status.update(state="idle", instruction=None)
        self.say(f"New scene: {', '.join(self.objects)}")
        if self.unknown_names:
            self.say(f"   never seen in training: {', '.join(self.unknown_names)}")

    def _close_renderers(self):
        for r in (self.head_r, self.world_r):
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass
        self.head_r = self.world_r = None

    # ------------------------------------------------------------------ simulation thread
    def _run(self):
        try:
            self._build_scene()
            self._ready.set()
            while not self._quit:
                self._service_requests()
                self._step_once()
        except Exception:
            self.error = traceback.format_exc()
            print(self.error, file=sys.stderr, flush=True)
            self.say("ERROR in the simulation thread; see the terminal")
            with self._lock:
                self.status["state"] = "error"
            self._ready.set()
        finally:
            self._close_renderers()

    def _service_requests(self):
        with self._lock:
            reqs, self._requests = self._requests, []
        for kind, payload in reqs:
            if kind == "command":
                self._do_command(payload)
            elif kind == "stop":
                self._abort("Stopped.")
            elif kind == "reset":
                self._abort(None)
                self.walker.reset(self.model, self.start_yaw, self.head_yaw, self.head_pitch)
                self.filt.reset()
                self.t, self.next_tick = 0.0, 0.0
                self._wall0 = time.perf_counter()
                self.say("Robot reset to its starting position.")
            elif kind == "new_scene":
                self._abort(None)
                self.seed += 1
                self._build_scene()
            elif kind == "unknown":
                self._abort(None)
                self.unknown = payload
                self._build_scene()
        if self._abort_msg:
            msg, self._abort_msg = self._abort_msg, None
            self._abort(msg)

    def _abort(self, msg):
        was = self.phase != "idle"
        self.phase, self.active, self._chunk, self._obs = "idle", None, None, None
        self.stop_run = 0
        with self._lock:
            self.status.update(state="idle", instruction=None)
        if msg and (was or msg == "Stopped."):
            self.say(msg)

    def _blocker(self, x, y, target: ObjSpec):
        tx, ty = target.x, target.y
        L = math.hypot(tx - x, ty - y)
        ux, uy = (tx - x) / L, (ty - y) / L
        for o in self.specs:
            if o is target:
                continue
            proj = (o.x - x) * ux + (o.y - y) * uy
            perp = abs((o.x - x) * uy - (o.y - y) * ux)
            if 0.2 < proj < L and perp < CORRIDOR:
                return o
        return None

    def _do_command(self, text: str):
        text = (text or "").strip()
        if not text:
            return
        if text.lower() in STOP_WORDS:
            self._abort("Stopped.")
            return
        if self.free_text:
            self._do_free_command(text)
            return
        obj = scene.find_object(self.world.objects, text)
        names = ", ".join(self.objects)
        if obj is None:
            self.say(f"I don't see that object here. In this room: {names}")
            return
        spec = next(s for s in self.specs if s.name == obj.name)
        x, y, _ = self.walker.pose()
        if math.hypot(spec.x - x, spec.y - y) - radius_of(spec) < 0.8:
            self.say(f"The robot is already next to the {spec.name}. Ask for another object.")
            return
        blocker = self._blocker(x, y, spec)
        if blocker is not None and not self.allow_blocked:
            self.say(f"The straight path to the {spec.name} passes close to the {blocker.name}, and the robot has no "
                     f"obstacle avoidance. Press 'Reset robot' or ask for another object.")
            return
        instruction = text if self.raw_text else f"go to the {spec.name}"
        self._start(spec, [spec], instruction)

    def _start(self, spec, matches, instruction, colors=frozenset(), shapes=frozenset()):
        self._cmd_id += 1
        self.active = _Active(self._cmd_id, spec, instruction, self.t, list(matches), frozenset(colors), frozenset(shapes))
        self._chunk, self._obs, self.stop_run, self.phase = None, None, 0, "running"
        if self.mode == "sync":
            self.policy.reset()
        else:
            self._need_reset = True
        with self._lock:
            self.status.update(state="running", instruction=instruction)
        self.say(f"Command: {instruction}")

    def _parse_request(self, text: str):
        """Which color and shape words the text contains, and which objects in the room satisfy ALL of them."""
        def norm(w, vocab):
            for cand in (w, w[:-1] if w.endswith("s") else None, w[:-2] if w.endswith("es") else None):
                if cand and cand in vocab:
                    return cand
            return None
        words = re.findall(r"[a-z]+", text.lower())
        colors = {c for c in (norm(w, COLOR_WORDS) for w in words) if c}
        shapes = {sh for sh in (norm(w, SHAPE_WORDS) for w in words) if sh}
        # words that are neither a color, a shape nor filler ("cat", "crimson", "sphere"): the engine cannot tell whether an
        # object fits them, so it judges nothing, rather than score a walk to a purple box as right for "purple cat"
        unknown = [w for w in words if norm(w, COLOR_WORDS) is None and norm(w, SHAPE_WORDS) is None and w not in FILLER_WORDS]
        if unknown or (not colors and not shapes):
            return colors, shapes, [], unknown
        return colors, shapes, [o for o in self.specs if (not colors or o.color in colors) and (not shapes or o.shape in shapes)], []

    def _do_free_command(self, text: str):
        """Any text goes to the model exactly as typed. The engine only works out what would count as a right answer."""
        colors, shapes, matches, unknown = self._parse_request(text)
        spec = matches[0] if len(matches) == 1 else None
        if spec is not None:  # one definite target: the same safety checks as the strict mode
            x, y, _ = self.walker.pose()
            if math.hypot(spec.x - x, spec.y - y) - radius_of(spec) < 0.8:
                self.say(f"The robot is already next to the {spec.name}. Ask for another object.")
                return
            blocker = self._blocker(x, y, spec)
            if blocker is not None and not self.allow_blocked:
                self.say(f"The straight path to the {spec.name} passes close to the {blocker.name}, and the robot has no "
                         f"obstacle avoidance. Press 'Reset robot' or ask for another object.")
                return
        elif unknown:
            self.say(f"Note: I don't recognize {', '.join(repr(w) for w in unknown)}, so I cannot tell which object would be right. "
                     f"Sending it to the model anyway; I will report what it did.")
        elif not matches:
            self.say(f"Note: nothing in this room fits '{text}'. Sending it to the model anyway, to see what it does.")
        else:
            self.say(f"Note: {len(matches)} objects fit '{text}' ({', '.join(m.name for m in matches)}). Reaching any counts.")
        self._start(spec, matches, text, colors, shapes)

    # ---- one 50 Hz step
    def _step_once(self):
        if self.t + 1e-9 >= self.next_tick:
            self.next_tick += C.LOG_DT
            self._on_tick()
        vx, wz = self.filt.step(*self._current_command())
        alive = self.walker.step(vx, wz, self.head_yaw, self.head_pitch)
        self.t += C.POLICY_DT
        self._steps += 1
        z, tilt = robot_health(self.walker.data)
        if not alive or tilt > C.FALL_TILT or z < C.FALL_HEIGHT:
            if self.active is not None:
                self._record("fell")
            self._abort("The robot fell. Press 'Reset robot'.")
            with self._lock:
                self.status["state"] = "fell"
            self.walker.sync()
            self._push_frames(force_world=True)
            time.sleep(0.05)
            return
        if self.phase == "holding" and self.t >= self.hold_until:
            self._finish()
        if self.render_world and self._steps % WORLD_FPS_STEPS == 0:
            self._push_frames()
        self._pace()

    def _pace(self):
        target = self._wall0 + self.t / self.speed
        now = time.perf_counter()
        if now < target:
            time.sleep(min(target - now, 0.05))
        elif now - target > 0.25:  # cannot keep up (or the sim was blocked): do not try to catch up
            self._wall0 = now - self.t / self.speed
        if self._steps % 50 == 0:
            with self._lock:
                self.status["speed"] = self.t / max(time.perf_counter() - self._wall0, 1e-6)

    def _current_command(self):
        if self.phase != "running" or self.active is None:
            return (0.0, 0.0)
        ch = self._chunk
        if ch is None or ch.cmd_id != self.active.id:
            return (0.0, 0.0)  # waiting for the first answer
        age = self.t - ch.t_obs
        if age > STALE_LIMIT:
            return (0.0, 0.0)
        k = min(int(age / C.LOG_DT + 1e-6), len(ch.chunk) - 1)
        return float(ch.chunk[k][0]), float(ch.chunk[k][1])

    def _current_stop_prob(self):
        ch = self._chunk
        if ch is None or self.active is None or ch.cmd_id != self.active.id:
            return 0.0
        k = min(int(max(self.t - ch.t_obs, 0.0) / C.LOG_DT + 1e-6), len(ch.stop) - 1)
        return float(ch.stop[k])

    def _on_tick(self):
        self.walker.sync()
        self.head_r.update_scene(self.walker.data, camera=scene.HEAD_CAM_NAME)
        rgb = jpeg_roundtrip(self.head_r.render().copy())  # exactly what the model sees
        self._last_head = rgb
        if self.phase == "running" and self.active is not None:
            if self._abort_msg is None and self.error is None:
                if self.mode == "sync":
                    t0 = time.perf_counter()
                    try:
                        out = self.policy.act(rgb, self.active.instruction)
                    except Exception as e:  # a model hiccup must stop the command, not the demo
                        print(traceback.format_exc(), file=sys.stderr, flush=True)
                        self._abort_msg = f"Model error: {str(e).splitlines()[0] if str(e) else type(e).__name__}"
                        out = None
                    lat = time.perf_counter() - t0
                    if out is not None:
                        self._chunk = _Chunk(self.active.id, self.t, np.asarray(out.chunk), np.asarray(out.stop), lat)
                    self._wall0 = time.perf_counter() - self.t / self.speed  # the pause does not count as sim time
                else:
                    self._obs_seq += 1
                    with self._lock:
                        self._obs = (self.active.id, self._obs_seq, self.t, rgb, self.active.instruction)
            sp = self._current_stop_prob()
            self.stop_run = self.stop_run + 1 if sp > STOP_THRESHOLD else 0
            ch = self._chunk
            with self._lock:
                self.status.update(stop_prob=sp, latency_ms=None if ch is None else 1000 * ch.latency,
                                   cmd=self._current_command())
            if self.stop_run >= STOP_CONFIRM:
                self.phase, self.hold_until = "holding", self.t + C.HOLD_SECONDS
                with self._lock:
                    self.status["state"] = "stopping"
            elif self.t - self.active.t_start > self.time_limit:
                a = self.active
                label = f"the {a.spec.name}" if a.spec is not None else f"'{a.instruction}'"
                self._record("timeout")
                self._abort(f"Gave up looking for {label} after {self.time_limit:.0f} s.")
        else:
            with self._lock:
                self.status.update(stop_prob=None, cmd=(0.0, 0.0))
        if not self.render_world:
            self._push_frames()

    def _judge(self, spec, nearest, ns, surface, bearing):
        """The original verdict for one definite target: (message, success, outcome)."""
        if nearest is not spec and ns <= 0.8:
            return f"Stopped at the {nearest.name}, not the {spec.name}: wrong object.", False, "wrong_object"
        if surface > C.SUCCESS_SURFACE:
            return f"Stopped {surface:.1f} m from the {spec.name}: too far.", False, "stopped_far"
        if abs(bearing) > C.SUCCESS_BEARING:
            return f"Stopped by the {spec.name} but not facing it ({math.degrees(bearing):+.0f} deg).", False, "misaligned"
        if surface < C.TOO_CLOSE_SURFACE:
            return f"Reached the {spec.name} but stopped only {surface:.2f} m from it: too close, it bumped into it.", False, "bump"
        return f"Reached the {spec.name}: stopped {surface:.2f} m away, facing it.", True, "success"

    def _finish(self):
        """The policy said stop, the robot has been still for a moment: say what happened, using ground truth."""
        a = self.active
        x, y, yaw = self.walker.pose()
        surf = lambda o: math.hypot(o.x - x, o.y - y) - radius_of(o)  # noqa: E731
        brg = lambda o: C.wrap(math.atan2(o.y - y, o.x - x) - yaw)  # noqa: E731
        nearest = min(self.specs, key=surf)
        ns, nb = surf(nearest), brg(nearest)
        if not a.matches:  # nothing in the room fits the request: there is no right answer, so say what it did instead
            parts = []
            if a.colors:
                parts.append("same color" if nearest.color in a.colors else "different color")
            if a.shapes:
                parts.append("same shape" if nearest.shape in a.shapes else "different shape")
            rel = f" ({', '.join(parts)} as asked)" if parts else ""
            where = (f"next to the {nearest.name}{rel}, {ns:.2f} m from it" if ns <= 1.0
                     else f"on open floor, {ns:.1f} m from the nearest object ({nearest.name})")
            msg, ok, outcome, surface, bearing = f"No object here is a verifiable fit for '{a.instruction}'. The robot stopped {where}.", None, "no_target", ns, nb
        elif len(a.matches) == 1:
            spec = a.spec
            surface, bearing = surf(spec), brg(spec)
            msg, ok, outcome = self._judge(spec, nearest, ns, surface, bearing)
        else:  # several objects fit: reaching any of them counts
            spec = nearest if nearest in a.matches else min(a.matches, key=surf)
            surface, bearing = surf(spec), brg(spec)
            msg, ok, outcome = self._judge(spec, nearest, ns, surface, bearing)
            if outcome == "success":
                msg, outcome = (f"Reached the {spec.name}, one of {len(a.matches)} that fit '{a.instruction}': "
                                f"stopped {surface:.2f} m away, facing it."), "success_ambiguous"
            elif outcome == "wrong_object":
                msg = (f"Stopped at the {nearest.name}, which does not fit '{a.instruction}' "
                       f"(fits: {', '.join(m.name for m in a.matches)}): wrong object.")
        self.last_result = ok
        self._record(outcome, surface, math.degrees(bearing), nearest.name, msg)
        self.phase, self.active, self._chunk = "idle", None, None
        with self._lock:
            self.status.update(state="idle", instruction=None)
        self.say(("SUCCESS - " if ok else "NO MATCH - " if ok is None else "MISSED - ") + msg)

    def _record(self, outcome, surface=None, bearing_deg=None, nearest=None, message=None):
        """Append one line per finished command to the results file, so manual tests become numbers for a report."""
        if not self.log_path or self.active is None:
            return
        import datetime
        import json
        a = self.active
        kind = kind_of(a.spec) if a.spec is not None else ("ambiguous" if a.matches else "no object")
        row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "seed": self.seed, "unknown_mode": self.unknown,
               "scene_objects": list(self.objects), "policy": getattr(self.policy, "name", "?"), "mode": self.mode,
               "instruction": a.instruction, "target": a.spec.name if a.spec is not None else None, "target_kind": kind,
               "matches": [m.name for m in a.matches], "free_text": self.free_text,
               "outcome": outcome, "final_surface": surface, "final_bearing_deg": bearing_deg, "nearest": nearest,
               "message": message}
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        except OSError as e:
            print(f"could not write {self.log_path}: {e}", file=sys.stderr)

    # ------------------------------------------------------------------ inference thread
    def _infer_loop(self):
        last = (-1, -1)
        while not self._quit:
            if self._need_reset:
                self._need_reset = False
                try:
                    self.policy.reset()
                except Exception as e:
                    self._abort_msg = f"Model error on reset: {e}"
            with self._lock:
                obs = self._obs
            if obs is None or (obs[0], obs[1]) == last:
                time.sleep(0.005)
                continue
            last = (obs[0], obs[1])
            t0 = time.perf_counter()
            try:
                out = self.policy.act(obs[3], obs[4])
            except Exception as e:
                print(traceback.format_exc(), file=sys.stderr, flush=True)
                self._abort_msg = f"Model error: {str(e).splitlines()[0] if str(e) else type(e).__name__}"
                continue
            lat = time.perf_counter() - t0
            if self.active is not None and obs[0] == self.active.id:  # drop answers to an old command
                self._chunk = _Chunk(obs[0], obs[2], np.asarray(out.chunk), np.asarray(out.stop), lat)

    # ------------------------------------------------------------------ pictures
    def _project(self, p, W, H):
        cam = self.world_r.scene.camera[0]
        pos, f, up = np.array(cam.pos), np.array(cam.forward), np.array(cam.up)
        right = np.cross(f, up)
        d = np.asarray(p) - pos
        z = float(d @ f)
        if z < 0.2:
            return None
        s = (H / 2) / math.tan(math.radians(self.model.vis.global_.fovy) / 2)
        return W / 2 + s * float(d @ right) / z, H / 2 - s * float(d @ up) / z

    def _render_world(self) -> np.ndarray:
        x, y, _ = self.walker.pose()
        self._look += 0.12 * (np.array([x, y, 0.5]) - self._look)  # smooth follow
        self._cam.lookat[:] = self._look
        self._cam.distance, self._cam.azimuth, self._cam.elevation = self.view_dist, self.view_az, self.view_el
        self.world_r.update_scene(self.walker.data, camera=self._cam, scene_option=self._world_opt)
        img = Image.fromarray(self.world_r.render().copy())
        W, H = img.size
        dr = ImageDraw.Draw(img)
        f_lab, f_ban = _font(15), _font(17)
        targets = {m.name for m in self.active.matches} if self.active else set()
        for o in self.world.objects:
            spec = next(s for s in self.specs if s.name == o.name)
            top = max(_zspan(p)[1] for p in o.parts)
            uv = self._project((spec.x, spec.y, top + 0.12), W, H)
            if uv is None:
                continue
            is_t = o.name in targets
            label = ("> " if is_t else "") + o.name + ("  (new)" if o.name in self.unknown_names else "")
            tw = dr.textlength(label, font=f_lab)
            if not (0 <= uv[0] <= W and 0 <= uv[1] <= H):
                continue  # the object is outside this view: no label
            u, v = min(max(uv[0] - tw / 2, 6), W - tw - 6), uv[1] - 9
            dr.rectangle([u - 4, v - 2, u + tw + 4, v + 19], fill=(20, 110, 40) if is_t else (25, 25, 30))
            dr.text((u, v), label, fill=(255, 255, 255), font=f_lab)
        with self._lock:
            st = dict(self.status)
        banner = f"Command: {st['instruction']}" if st.get("instruction") else "Waiting for a command"
        dr.rectangle([8, 8, 8 + dr.textlength(banner, font=f_ban) + 16, 36], fill=(25, 25, 30))
        dr.text((16, 12), banner, fill=(255, 255, 255), font=f_ban)
        return np.asarray(img)

    def _push_frames(self, force_world=False):
        world = self._render_world() if (self.render_world or force_world) else None
        head = self._last_head
        with self._lock:
            if world is not None:
                self._frames["world"] = world
            if head is not None:
                self._frames["head"] = head
            self._frames["id"] += 1


def _add_floor_grid(spec, floor_rgb):
    """Thin lines every metre on top of the floor tint, in GRID_GROUP. They exist only for the audience: the world
    camera shows group 5, the head camera does not, so the model's input is exactly what it was in training."""
    b = sum(floor_rgb) / 3
    rgb = [c * 0.72 for c in floor_rgb] if b > 0.5 else [min(c + 0.16, 1.0) for c in floor_rgb]
    for i in range(-8, 9):
        for name, size, pos in ((f"gridx{i}", [8.2, 0.012, 0.0005], [0, i, 0.0105]),
                                (f"gridy{i}", [0.012, 8.2, 0.0005], [i, 0, 0.0105])):
            spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=rgb + [1.0],
                                    contype=0, conaffinity=0, group=GRID_GROUP)


def _zspan(p):
    return scene._part_zspan(p)
