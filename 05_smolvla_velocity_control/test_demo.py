"""Headless tests of the demo engine (no window, no model server): fake walker + stand-in policies whose behaviour is known.

    python test_demo.py            # about 2-4 minutes
What is tested: commands run to a verdict in both modes, refusals (unknown object, blocked path, already there), Stop, Reset
robot, New scene, giving up, a model that raises, a robot that falls, real-time pacing, stale answers, and the frames.
"""

from __future__ import annotations

import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

import scene  # noqa: E402
import vla_common as C  # noqa: E402
from demo_engine import STALE_LIMIT, DemoEngine, _Chunk, demo_layout  # noqa: E402
from policy_api import CHUNK, Policy, PolicyOut  # noqa: E402
from unknown_objects import MODES, NOVEL_COLORS, NOVEL_SHAPES, kind_of, parts_of, radius_of  # noqa: E402
from vla_episode import ObjSpec  # noqa: E402
from vla_expert import Expert  # noqa: E402
from vla_walker import FakeWalker  # noqa: E402

XML = os.path.join(HERE, "stub_k1.xml")
ok = True
VERDICTS = ("SUCCESS", "MISSED", "NO MATCH", "Gave up", "Stopped.", "Model error", "The robot fell")


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {detail}")


class Peek(Policy):
    """TEST ONLY: reads the simulator and behaves like the expert, with optional latency (in SIM seconds)."""
    name = "peek"

    def __init__(self, latency=0.0, speed=1.0):
        self.engine, self.lat, self.speed, self.expert = None, latency, speed, Expert(0.5)

    def reset(self):
        self.expert.reset()

    def act(self, rgb, instruction):
        if self.lat:
            time.sleep(self.lat / self.speed)
        e = self.engine
        o = scene.find_object(e.world.objects, instruction)
        s = next(s for s in e.specs if s.name == o.name)
        x, y, yaw = e.walker.pose()
        vis = abs(C.wrap(math.atan2(s.y - y, s.x - x) - yaw)) < 0.55
        r = self.expert.command(x, y, yaw, s.x, s.y, radius_of(s), vis)
        return PolicyOut(np.tile([[r.vx, r.wz]], (CHUNK, 1)), np.full(CHUNK, float(r.stop)))


class Const(Policy):
    name = "const"

    def __init__(self, vx=0.0, wz=0.6, stop=0.0):
        self.out = PolicyOut(np.tile([[vx, wz]], (CHUNK, 1)), np.full(CHUNK, stop))

    def act(self, rgb, instruction):
        return self.out


class Boom(Policy):
    name = "boom"

    def act(self, rgb, instruction):
        raise ValueError("deliberate failure inside the model")


class FallWalker(FakeWalker):
    """Reports a fall after `fall_after` steps while armed."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.armed, self.n = False, 0

    def step(self, *a, **k):
        self.n += 1 if self.armed else 0
        return not (self.armed and self.n > 25)


class GoTo(Policy):
    """TEST ONLY: ignores the words and walks to the object whose name it is given (so the test controls what 'the model' does)."""
    name = "goto"

    def __init__(self):
        self.engine, self.target, self.expert, self.seen = None, None, Expert(0.5), []

    def reset(self):
        self.expert.reset()

    def act(self, rgb, instruction):
        self.seen.append(instruction)
        e = self.engine
        s = next(s for s in e.specs if s.name == self.target)
        x, y, yaw = e.walker.pose()
        vis = abs(C.wrap(math.atan2(s.y - y, s.x - x) - yaw)) < 0.55
        r = self.expert.command(x, y, yaw, s.x, s.y, radius_of(s), vis)
        return PolicyOut(np.tile([[r.vx, r.wz]], (CHUNK, 1)), np.full(CHUNK, float(r.stop)))


def make(policy, mode="sync", speed=40.0, render_world=False, walker=None, seed=0, **kw):
    log = []
    eng = DemoEngine(walker or FakeWalker(XML), policy, seed=seed, mode=mode, speed=speed, render_world=render_world,
                     say=log.append, **kw)
    if hasattr(policy, "engine"):
        policy.engine = eng
    eng.start()
    assert eng.wait_ready(60), eng.error
    return eng, log


def run(eng, log, text, timeout=60.0):
    """Send a command and wait for its verdict; returns the new log lines."""
    n0 = len(log)
    eng.submit_command(text)
    t0 = time.time()
    while time.time() - t0 < timeout:
        new = log[n0:]
        if any(m.startswith(VERDICTS) or "don't see" in m or "already next" in m or "passes close" in m for m in new):
            time.sleep(0.15)
            return log[n0:]
        time.sleep(0.05)
    return log[n0:]


def settle(eng, secs=0.4):
    time.sleep(secs)


def test_sync_success():
    print("sync mode: every object, from the start position, with a stand-in that behaves like the expert")
    pol = Peek()
    eng, log = make(pol, mode="sync")
    names = list(eng.objects)
    wins, dist = 0, []
    for n in names:
        eng.reset_robot()
        settle(eng)
        msgs = run(eng, log, f"go to the {n}")
        v = [m for m in msgs if m.startswith(("SUCCESS", "MISSED"))]
        wins += bool(v) and v[0].startswith("SUCCESS")
        if v:
            dist += [float(w) for w in v[0].replace(":", " ").split() if w.replace(".", "").isdigit() and "." in w][:1]
        print(f"      {n:12s} -> {v[0] if v else msgs}")
    check("at least 4 of the 5 objects are reached", wins >= 4, f"({wins}/{len(names)})")
    check("stop distances are inside the success window", all(0.25 <= d <= 0.6 for d in dist), f"({dist})")
    eng.quit()


def test_realtime_with_latency():
    speed = 8.0
    print(f"realtime mode with a 0.5 s model delay (stand-in answers 0.5 sim-seconds late, sim at {speed}x)")
    pol = Peek(latency=0.5, speed=speed)
    eng, log = make(pol, mode="realtime", speed=speed)
    wins, finals = 0, []
    for n in list(eng.objects)[:3]:
        eng.reset_robot()
        settle(eng)
        msgs = run(eng, log, f"go to the {n}", timeout=90)
        v = [m for m in msgs if m.startswith(("SUCCESS", "MISSED"))]
        wins += bool(v) and v[0].startswith("SUCCESS")
        print(f"      {n:12s} -> {v[0] if v else msgs}")
    check("with the delay, at least 2 of 3 are still reached", wins >= 2, f"({wins}/3)")
    print("      (this stand-in repeats ONE command for the whole chunk; a real model also predicts the stop ahead of time)")
    eng.quit()


def test_refusals_and_controls():
    print("refusals and controls")
    pol = Peek()
    eng, log = make(pol, mode="sync")
    m = run(eng, log, "go to the green dragon")
    check("an object that is not in the room is refused with the list of what is", any("don't see" in x and eng.objects[0] in x for x in m))
    check("nothing moved", eng.phase == "idle")

    # blocked path: unit-test the rule on a crafted layout
    tgt = ObjSpec("red", "ball", 3.0, 0.0, 0, (1, 1, 1), (0, 0, 0))
    mk = lambda x, y: ObjSpec("blue", "box", x, y, 0, (1, 1, 1), (0, 0, 0))  # noqa: E731
    saved = eng.specs
    eng.specs = [tgt, mk(1.5, 0.3)]
    check("an object right on the path blocks it", eng._blocker(0, 0, tgt) is eng.specs[1])
    eng.specs = [tgt, mk(1.5, 1.5)]
    check("an object well to the side does not", eng._blocker(0, 0, tgt) is None)
    eng.specs = [tgt, mk(-1.0, 0.0)]
    check("an object behind the robot does not", eng._blocker(0, 0, tgt) is None)
    eng.specs = [tgt, mk(0.1, 0.45)]
    check("a neighbour level with the robot (it is walking away from) does not", eng._blocker(0, 0, tgt) is None)
    eng.specs = [tgt, mk(0.4, 0.45)]
    check("a tight squeeze (0.45 m off the path, just ahead) is refused as a precaution", eng._blocker(0, 0, tgt) is not None)
    eng.specs = saved

    eng.reset_robot()
    settle(eng)
    n = eng.objects[0]
    run(eng, log, f"go to the {n}")
    m = run(eng, log, f"go to the {n}")
    check("asking for the object it is standing next to is declined", any("already next to" in x for x in m))

    eng.reset_robot()
    settle(eng)
    x0, y0, _ = eng.walker.pose()
    check("Reset robot puts it back at the start", abs(x0) < 1e-6 and abs(y0) < 1e-6, f"({x0:.2f}, {y0:.2f})")

    n_log = len(log)
    far = max(eng.specs, key=lambda s: math.hypot(s.x, s.y)).name
    eng.submit_command(f"go to the {far}")
    t0 = time.time()
    while eng.t < 3.0 and time.time() - t0 < 20:
        time.sleep(0.05)
    eng.stop()
    time.sleep(0.5)
    check("Stop ends the command", eng.phase == "idle" and any(x == "Stopped." for x in log[n_log:]))
    eng.quit()

    eng, log = make(Peek(), mode="sync", seed=0)
    s0, ids0 = list(eng.objects), eng.snapshot()["scene_id"]
    eng.new_scene()
    time.sleep(2.0)
    snap = eng.snapshot()
    check("New scene builds a different room", snap["objects"] != s0 and snap["scene_id"] == ids0 + 1, f"({snap['objects']})")
    eng.quit()


def test_failure_modes():
    print("failure modes: giving up, model errors, falls, stale answers")
    eng, log = make(Const(0.0, 0.6, 0.0), mode="sync", time_limit=6.0)
    m = run(eng, log, f"go to the {eng.objects[0]}", timeout=40)
    check("a robot that never finds the object gives up", any(x.startswith("Gave up") for x in m), f"({m[-1] if m else ''})")
    eng.quit()

    for mode in ("sync", "realtime"):
        eng, log = make(Boom(), mode=mode)
        m = run(eng, log, f"go to the {eng.objects[0]}", timeout=20)
        check(f"a model that raises stops the command, not the demo ({mode})", any(x.startswith("Model error") for x in m) and eng.error is None,
              f"({m[-1] if m else ''})")
        time.sleep(0.3)
        check(f"   and the simulation keeps running afterwards ({mode})", eng._steps > 0 and eng.phase == "idle")
        eng.quit()

    w = FallWalker(XML)
    eng, log = make(Const(0.5, 0.0, 0.0), mode="sync", walker=w)
    w.armed = True
    m = run(eng, log, f"go to the {eng.objects[0]}", timeout=30)
    check("a fall is reported and the state says so", any("fell" in x for x in m) and eng.snapshot()["status"]["state"] == "fell")
    w.armed, w.n = False, 0
    eng.reset_robot()
    time.sleep(0.5)
    check("Reset robot recovers from a fall", eng.snapshot()["status"]["state"] == "idle")
    eng.quit()

    eng, log = make(Const(0.0, 0.0, 0.0), mode="realtime")
    eng.phase, eng.active = "running", type("A", (), {"id": 1})()
    eng._chunk = _Chunk(1, eng.t - (STALE_LIMIT + 0.5), np.tile([[0.5, 0.3]], (CHUNK, 1)), np.zeros(CHUNK), 0.5)
    check("an answer older than the stale limit is not trusted: the robot stands still", eng._current_command() == (0.0, 0.0))
    eng._chunk = _Chunk(1, eng.t - 0.45, np.array([[0.1 * k, 0.0] for k in range(CHUNK)]), np.zeros(CHUNK), 0.5)
    check("a late answer is read at the step that matches 'now' (0.45 s late -> step 2)", abs(eng._current_command()[0] - 0.2) < 1e-9)
    eng.phase, eng.active = "idle", None
    eng.quit()


def test_pacing_and_frames():
    print("pacing and frames")
    eng, log = make(Const(0.0, 0.0, 0.0), mode="realtime", speed=1.0, render_world=False)
    t0, s0 = time.time(), eng.t
    time.sleep(3.0)
    ratio = (eng.t - s0) / (time.time() - t0)
    check("at speed 1 the simulation runs in real time (+-20%)", 0.8 <= ratio <= 1.2, f"({ratio:.2f}x)")
    snap = eng.snapshot()
    check("the head camera frame is the 256x192 image the model sees", snap["head"] is not None and snap["head"].shape == (192, 256, 3))
    eng.quit()

    eng, log = make(Const(0.0, 0.0, 0.0), mode="realtime", speed=2.0, render_world=True)
    time.sleep(2.5)
    snap = eng.snapshot()
    check("the world frame is 640x480", snap["world"] is not None and snap["world"].shape == (480, 640, 3))
    id0 = snap["id"]
    time.sleep(1.0)
    check("frames keep arriving", eng.snapshot()["id"] > id0)
    from PIL import Image
    Image.fromarray(snap["world"]).save("/tmp/test_demo_world.png")
    eng.quit()




def test_unknown_objects():
    print("unknown objects")
    want = {"pairs": {"unseen pair"}, "colors": {"new color"}, "shapes": {"new shape"}, "both": {"new color+shape"},
            "mixed": {"unseen pair", "new color", "new shape", "new color+shape"}}
    bad = []
    for mode in MODES:
        for seed in range(12):
            specs, _ = demo_layout(seed, 5, mode, 2)
            kinds = [kind_of(s) for s in specs]
            names = [s.name for s in specs]
            n_new = sum(k != "known" for k in kinds)
            sep = min(math.hypot(a.x - b.x, a.y - b.y) for i, a in enumerate(specs) for b in specs[i + 1:])
            ok_mode = (n_new == 0) if mode == "none" else (n_new == 2 and {k for k in kinds if k != "known"} <= want[mode])
            if not (ok_mode and len(set(names)) == 5 and sep >= 0.8):
                bad.append((mode, seed, kinds))
    check("every mode gives the right number and kind of unknown objects, unique names, spacing >= 0.8 m", not bad, f"({bad[:2]})")
    a, _ = demo_layout(3, 5, "none")
    b, _ = demo_layout(3, 5)
    check("scenes without unknown objects are unchanged by the new option", [(s.name, s.x, s.y) for s in a] == [(s.name, s.x, s.y) for s in b])
    check("the held-out pairs and the new colors and shapes really are outside training",
          kind_of(ObjSpec("red", "box", 0, 0, 0, (1, 1, 1), (0, 0, 0))) == "unseen pair" and "orange" not in __import__("vla_episode").COLORS)

    # geometry and visibility of every new shape and color, in a real compiled scene. The engine is NOT started: its
    # simulation thread owns the GL contexts, so this thread builds the scene itself and renders from it.
    import mujoco
    low, seen = [], {}
    for combo_seed in (5, 6, 7, 8):
        eng = DemoEngine(FakeWalker(XML), Peek(), seed=combo_seed, mode="sync", unknown="both", n_unknown=2, say=lambda m: None)
        eng._build_scene()
        eng.walker.sync()
        for spec, obj in zip(eng.specs, eng.world.objects):
            gids = [mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_GEOM, obj.geom_name(i)) for i in range(len(obj.parts))]
            low.append((spec.name, min(eng.model.geom_pos[g][2] + eng.model.geom_aabb[g][2] - eng.model.geom_aabb[g][5] for g in gids)))
            if kind_of(spec) == "known":
                continue
            ang = math.atan2(spec.y, spec.x)  # robot 2 m from the object, facing it
            eng.walker.x, eng.walker.y, eng.walker.yaw = spec.x - 2.0 * math.cos(ang), spec.y - 2.0 * math.sin(ang), ang
            eng.walker.sync()
            eng.head_r.enable_segmentation_rendering()
            eng.head_r.update_scene(eng.walker.data, camera=scene.HEAD_CAM_NAME)
            seg = eng.head_r.render().copy()
            eng.head_r.disable_segmentation_rendering()
            seen[f"{spec.name}"] = int(((seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], gids)).sum())
        eng._close_renderers()
    check("every object, old and new, rests on the floor (lowest point z = 0)", all(abs(z) < 1e-6 for _, z in low), f"({[x for x in low if abs(x[1]) > 1e-6]})")
    check("every new object is visible to the head camera from 2 m (>= 30 pixels)", all(p >= 30 for p in seen.values()), f"({seen})")

    # a white object must not be placed on a white floor; a black one not on a charcoal floor
    for color, lo_hi in (("white", "light"), ("black", "dark")):
        found = None
        for seed in range(60):
            for mode in ("colors", "both"):
                specs, _ = demo_layout(seed, 5, mode, 2)
                if color in [s.color for s in specs]:
                    found = (seed, mode)
                    break
            if found:
                break
        if found:
            e, _ = make(Peek(), mode="sync", unknown=found[1], seed=found[0])
            b = sum(e.ep.floor_rgb) / 3
            check(f"a {color} object gets a floor it can be seen against", (b <= 0.7) if color == "white" else (b >= 0.4), f"(floor brightness {b:.2f}, seed {found})")
            e.quit()

    # commands to unknown targets run through, and the results log records them
    import json, tempfile
    path = os.path.join(tempfile.mkdtemp(), "res.jsonl")
    pol = Peek()
    eng, log = make(pol, mode="sync", unknown="mixed", n_unknown=2, seed=2, log_path=path)
    pol.engine = eng
    targets = list(eng.unknown_names) + [n for n in eng.objects if n not in eng.unknown_names][:1]
    for n in targets:
        eng.reset_robot()
        settle(eng)
        run(eng, log, f"go to the {n}")
    time.sleep(0.3)
    rows = [json.loads(l) for l in open(path)]
    check("one log line per finished command, with the target's kind", len(rows) == len(targets) and all("target_kind" in r and "outcome" in r for r in rows),
          f"({[(r['target'], r['target_kind'], r['outcome']) for r in rows]})")
    check("the log marks unknown targets as unknown and known ones as known",
          [r["target_kind"] != "known" for r in rows] == [True] * len(eng.unknown_names) + [False])
    check("the stand-in reaches the unknown objects too (engine mechanics, not the model)", sum(r["outcome"] == "success" for r in rows) >= len(rows) - 1)
    check("the room announcement names the unknown objects", any("never seen in training" in m for m in log))
    eng.set_unknown("shapes")
    time.sleep(2.0)
    snap = eng.snapshot()
    check("changing the mode rebuilds the room with that kind of object", snap["unknown_mode"] == "shapes" and all(kind_of(next(s for s in eng.specs if s.name == n)) == "new shape" for n in snap["unknown_names"]) and len(snap["unknown_names"]) == 2,
          f"({snap['unknown_names']})")
    eng.quit()


def test_free_text():
    print("free-text mode: any command goes to the model, the engine only says what would have been right")
    import json, tempfile
    path = os.path.join(tempfile.mkdtemp(), "ft.jsonl")
    pol = GoTo()
    eng, log = make(pol, mode="sync", free_text=False, log_path=path)
    pol.engine = eng
    specs = eng.specs
    m = run(eng, log, "go to the purple cat")
    check("strict mode still refuses a command that names nothing in the room", any("don't see" in x for x in m))
    eng.set_free_text(True)

    names = {s.name: s for s in specs}
    A = specs[0]
    pol.target = A.name
    eng.reset_robot(); settle(eng)
    m = run(eng, log, f"please walk to the {A.name}!")
    check("raw text reaches the model unchanged", pol.seen and pol.seen[-1] == f"please walk to the {A.name}!")
    check("one definite target is scored as before", any(x.startswith("SUCCESS") for x in m), f"({m[-1] if m else ''})")

    # a request nothing fits: color of one object + shape of another
    pair = next(((p.color, q.shape) for p in specs for q in specs if p is not q and not any(o.color == p.color and o.shape == q.shape for o in specs)))
    went = next(o for o in specs if o.color == pair[0])
    pol.target = went.name
    eng.reset_robot(); settle(eng)
    m = run(eng, log, f"go to the {pair[0]} {pair[1]}")
    msg = next((x for x in m if x.startswith("NO MATCH")), "")
    check("a request nothing in the room fits is reported as 'no match', with what the robot did instead", bool(msg) and went.name in msg, f"({msg})")
    check("   and says the object matched the color but not the shape", "same color" in msg and "different shape" in msg, f"({msg})")

    # words the engine cannot judge
    pol.target = went.name
    eng.reset_robot(); settle(eng)
    m = run(eng, log, f"go to the {went.color} cat")
    check("a word it does not recognise is called out, and nothing is scored as right",
          any("don't recognize 'cat'" in x for x in m) and any(x.startswith("NO MATCH") for x in m), f"({[x for x in m][:2]})")

    # several objects fit: any one counts
    color = next(c for c in {s.color for s in specs} if sum(s.color == c for s in specs) >= 2)
    fits = [s for s in specs if s.color == color]
    pol.target = fits[1].name
    eng.reset_robot(); settle(eng)
    m = run(eng, log, f"go to the {color} thing")
    check("when several objects fit, reaching any one is a success", any(x.startswith("SUCCESS") and "one of" in x for x in m), f"({m[-1] if m else ''})")
    other = next(s for s in specs if s.color != color)
    pol.target = other.name
    eng.reset_robot(); settle(eng)
    m = run(eng, log, f"go to the {color} thing")
    check("   and walking to an object that does not fit is a miss", any(x.startswith("MISSED") and "wrong object" in x for x in m), f"({m[-1] if m else ''})")

    time.sleep(0.3)
    rows = [json.loads(l) for l in open(path)]
    kinds = [r["target_kind"] for r in rows]
    check("the log records the target kind for each case (known, no object, no object, ambiguous, ambiguous)",
          kinds == ["known", "no object", "no object", "ambiguous", "ambiguous"], f"({kinds})")
    check("the log keeps the raw text, the free-text flag and the verdict message", all(r["free_text"] and r["message"] and r["instruction"] for r in rows))
    eng.set_free_text(False)
    m = run(eng, log, "go to the purple cat")
    check("switching free text off restores the check", any("don't see" in x for x in m))
    eng.quit()


def main():
    t0 = time.time()
    test_sync_success()
    test_realtime_with_latency()
    test_refusals_and_controls()
    test_failure_modes()
    test_pacing_and_frames()
    test_unknown_objects()
    test_free_text()
    print(f"\n{'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f}s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
