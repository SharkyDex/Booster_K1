"""Live demo: type (or click) "go to the red ball" and watch the K1 walk to it. One window:

    left   world camera: a third-person view that follows the robot, with every object labelled
    right  the robot's head camera: exactly the image the model sees
           status, a button per object in the room, and a log
    bottom the command box, Stop, Reset robot, New scene, and view controls

Two terminals (the model and the real walk policy live in different Python environments):
    A  (lerobot_venv)          python policy_server.py --policy-class smol_vla.policy_smolvla:SmolVLAPolicyAdapter \\
                                   --ckpt ~/k1_models/smolvla_k1_walk_v1
    B  (booster_deploy venv)   python demo_vla.py --walker booster

Without a model server, to try the window:  python demo_vla.py --walker fake --policy blob
Needs tkinter (sudo apt install python3-tk) and a display (WSLg is fine).

The robot is the real k1_walk policy inside MuJoCo (--walker booster). It has no obstacle avoidance, so a command whose
straight path passes close to another object is refused with an explanation. After each command the log says, using
the simulator's ground truth, whether the robot really reached the object you named.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

import scene  # noqa: E402
from demo_engine import DemoEngine  # noqa: E402
from unknown_objects import MODE_LABELS, MODES  # noqa: E402


def _photo(rgb: np.ndarray, zoom: int = 1) -> tk.PhotoImage:
    h, w = rgb.shape[:2]
    img = tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + np.ascontiguousarray(rgb).tobytes(), format="PPM")
    return img.zoom(zoom) if zoom > 1 else img


class DemoApp:
    def __init__(self, engine: DemoEngine, title: str, head_zoom: int = 2):
        self.engine, self.head_zoom = engine, head_zoom
        self._log, self._log_lock = [], threading.Lock()
        self._last_frame, self._last_scene = -1, -1
        self._world_img = self._head_img = None
        self.root = root = tk.Tk()
        root.title(title)
        root.protocol("WM_DELETE_WINDOW", self.close)

        top = ttk.Frame(root, padding=6)
        top.pack(fill="both", expand=True)
        views = ttk.Frame(top)
        views.pack(anchor="w")
        leftcol = ttk.Frame(views)
        leftcol.grid(row=0, column=0, padx=(0, 8), sticky="n")
        wf = ttk.LabelFrame(leftcol, text="World (follows the robot)")
        wf.pack()
        self.world_lbl = ttk.Label(wf)
        self.world_lbl.pack()
        self.log = tk.Text(leftcol, height=9, state="disabled", wrap="word", font=("TkFixedFont", 10))
        self.log.pack(fill="x", pady=(6, 0))
        right = ttk.Frame(views)
        right.grid(row=0, column=1, sticky="n")
        hf = ttk.LabelFrame(right, text="What the robot sees (model input)")
        hf.pack(anchor="w")
        self.head_lbl = ttk.Label(hf)
        self.head_lbl.pack()
        self.state_var, self.model_var, self.cmd_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
        st = ttk.Frame(right)
        st.pack(anchor="w", pady=(8, 0), fill="x")
        ttk.Label(st, textvariable=self.state_var, font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        ttk.Label(st, textvariable=self.model_var).pack(anchor="w")
        ttk.Label(st, textvariable=self.cmd_var).pack(anchor="w")
        self.obj_frame = ttk.LabelFrame(right, text="Objects in the room: click to send the robot")
        self.obj_frame.pack(anchor="w", pady=(8, 0), fill="x")
        self.free_var = tk.BooleanVar(value=engine.free_text)
        ttk.Checkbutton(right, text="Free text: send ANY command to the model (no checks)", variable=self.free_var,
                        command=lambda: engine.set_free_text(self.free_var.get())).pack(anchor="w", pady=(8, 0))
        ttk.Label(right, text="Off: only objects in the room are accepted.\nOn: try 'go to the red thing', 'the purple cat', "
                              "paraphrases...\nThe log says what the robot did and whether it fit.", foreground="#555").pack(anchor="w")

        self.log.tag_configure("good", foreground="#0a7a2a")
        self.log.tag_configure("bad", foreground="#b3261e")
        self.log.tag_configure("new", foreground="#8a5a00")

        row = ttk.Frame(top)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Command:").pack(side="left")
        self.entry = ttk.Entry(row, font=("TkDefaultFont", 12))
        self.entry.pack(side="left", fill="x", expand=True, padx=6)
        self.entry.bind("<Return>", lambda e: self.send())
        self.entry.bind("<Escape>", lambda e: engine.stop())
        ttk.Button(row, text="Go", width=6, command=self.send).pack(side="left")
        ttk.Button(row, text="Stop", width=6, command=engine.stop).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Reset robot", command=engine.reset_robot).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="New scene", command=engine.new_scene).pack(side="left", padx=(6, 0))
        ttk.Label(row, text="  Unknown objects:").pack(side="left")
        self.mode_labels = [MODE_LABELS[m] for m in MODES]
        self.unknown_box = ttk.Combobox(row, values=self.mode_labels, state="readonly", width=34)
        self.unknown_box.set(MODE_LABELS[engine.unknown])
        self.unknown_box.pack(side="left", padx=(2, 0))
        self.unknown_box.bind("<<ComboboxSelected>>", self._unknown_chosen)
        ttk.Label(row, text="  View:").pack(side="left")
        for text, cmd in (("<", lambda: engine.rotate_view(-30)), (">", lambda: engine.rotate_view(30)),
                          ("+", lambda: engine.zoom(0.85)), ("-", lambda: engine.zoom(1.18))):
            ttk.Button(row, text=text, width=3, command=cmd).pack(side="left", padx=(2, 0))
        self.entry.focus_set()
        self.state_var.set("starting the simulation...")

    # called from any thread
    def say(self, text: str):
        with self._log_lock:
            self._log.append(text)

    def send(self, text: str | None = None):
        t = (text if text is not None else self.entry.get()).strip()
        if not t:
            return
        self.entry.delete(0, "end")
        self.engine.submit_command(t)

    def _unknown_chosen(self, _=None):
        mode = MODES[self.mode_labels.index(self.unknown_box.get())]
        self.entry.focus_set()
        self.engine.set_unknown(mode)  # rebuilds the room with the new kind of object

    def _append(self, text: str):
        tag = "good" if text.startswith("SUCCESS") else "bad" if text.startswith(("MISSED", "ERROR", "The robot fell")) else \
            "new" if text.startswith(("   never seen", "NO MATCH", "Note:")) else ""
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _rebuild_objects(self, names, unknown=()):
        for w in self.obj_frame.winfo_children():
            w.destroy()
        for i, n in enumerate(names):
            ttk.Button(self.obj_frame, text=n + ("  (new)" if n in unknown else ""),
                       command=lambda n=n: self.send(f"go to the {n}")).grid(
                row=i // 2, column=i % 2, padx=2, pady=2, sticky="ew")
        self.obj_frame.columnconfigure((0, 1), weight=1)

    def _tick(self):
        try:
            self._update()
        except Exception:
            import traceback
            traceback.print_exc()  # show it, but keep the window alive
        self.root.after(33, self._tick)

    def _update(self):
        snap = self.engine.snapshot()
        if snap["scene_id"] != self._last_scene and snap["objects"]:
            self._last_scene = snap["scene_id"]
            self._rebuild_objects(snap["objects"], snap["unknown_names"])
        if snap["id"] != self._last_frame and snap["world"] is not None and snap["head"] is not None:
            self._last_frame = snap["id"]
            self._world_img, self._head_img = _photo(snap["world"]), _photo(snap["head"], self.head_zoom)
            self.world_lbl.configure(image=self._world_img)
            self.head_lbl.configure(image=self._head_img)
        st = snap["status"]
        label = {"idle": "Ready: give a command", "running": f"Running: {st.get('instruction')}",
                 "stopping": "Stopping...", "fell": "The robot fell: press Reset robot", "error": "Error: see the terminal",
                 "starting": "Starting..."}.get(st["state"], st["state"])
        self.state_var.set(label)
        lat, sp = st.get("latency_ms"), st.get("stop_prob")
        if st["state"] in ("running", "stopping"):
            model = "waiting for the first answer" if lat is None else \
                f"{lat:.0f} ms per query, stop signal {sp if sp is not None else 0.0:.2f}"
        else:
            model = "idle" if lat is None else f"idle (last query {lat:.0f} ms)"
        self.model_var.set("Model: " + model)
        vx, wz = st.get("cmd", (0.0, 0.0))
        self.cmd_var.set(f"Walk command: {vx:.2f} m/s forward, {wz:+.2f} rad/s turn" +
                         (f"   |   simulation at {st['speed']:.1f}x real time" if st.get("speed") else ""))
        with self._log_lock:
            lines, self._log = self._log, []
        for ln in lines:
            self._append(ln)

    def close(self):
        self.engine.quit()
        self.root.destroy()

    def run(self):
        self.root.after(33, self._tick)
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walker", choices=["booster", "fake"], default="booster")
    ap.add_argument("--xml", default=os.path.join(HERE, "stub_k1.xml"), help="robot MJCF for --walker fake")
    ap.add_argument("--booster-root", default="~/booster_deploy")
    ap.add_argument("--task", default="k1_walk")
    ap.add_argument("--policy", choices=["remote", "blob"], default="remote", help="remote = the model server; blob = a simple color heuristic, to try the window")
    ap.add_argument("--server-url", default="http://127.0.0.1:8765")
    ap.add_argument("--mode", choices=["realtime", "sync"], default="realtime",
                    help="realtime: the robot keeps moving while the model thinks. sync: the simulation pauses for every query, "
                         "like the evaluator (choppy, but the conditions the model was measured under)")
    ap.add_argument("--speed", type=float, default=1.0, help="simulation speed relative to real time")
    ap.add_argument("--seed", type=int, default=0, help="which scene; 'New scene' advances it")
    ap.add_argument("--objects", type=int, default=5, help="objects in the room (3-8); the model was trained with 3-5")
    ap.add_argument("--world-size", default="640x480")
    ap.add_argument("--head-zoom", type=int, default=2)
    ap.add_argument("--raw-text", action="store_true", help="send exactly what you typed instead of 'go to the <object>'")
    ap.add_argument("--allow-blocked", action="store_true", help="do not refuse commands whose straight path is blocked")
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--unknown", choices=MODES, default="none",
                    help="put objects the model has never seen into the room (also selectable in the window)")
    ap.add_argument("--n-unknown", type=int, default=2, help="how many of the objects are unknown")
    ap.add_argument("--free-text", action="store_true", help="accept any command and send it to the model as typed (also a checkbox in the window)")
    ap.add_argument("--log", default=os.path.join(HERE, "demo_results.jsonl"), help="one line per finished command is appended here")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--selftest", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--selftest-png", default="/tmp/demo_selftest.png", help=argparse.SUPPRESS)
    args = ap.parse_args()

    ww, wh = (int(v) for v in args.world_size.lower().split("x"))
    if args.walker == "fake":
        from vla_walker import FakeWalker
        walker = FakeWalker(os.path.expanduser(args.xml))
    else:
        from vla_walker import BoosterWalker
        walker = BoosterWalker(args.task, "cpu", args.booster_root)
    if args.policy == "blob":
        from policies import ColorBlobPolicy
        policy = ColorBlobPolicy(scene.CameraCfg(width=256, height=192))
        policy.name = "color heuristic (demo of the window only)"
    else:
        from remote_policy import RemotePolicy
        policy = RemotePolicy(args.server_url)
    print(f"policy: {policy.name} | walker: {args.walker} | mode: {args.mode} | unknown objects: {args.unknown}"
          + ("" if args.no_log else f" | results log: {args.log}"))

    holder = {}
    engine = DemoEngine(walker, policy, seed=args.seed, n_objects=args.objects, mode=args.mode, speed=args.speed,
                        world_size=(ww, wh), raw_text=args.raw_text, allow_blocked=args.allow_blocked,
                        grid=not args.no_grid, unknown=args.unknown, n_unknown=args.n_unknown, free_text=args.free_text,
                        log_path=None if args.no_log else os.path.expanduser(args.log), say=lambda m: holder["app"].say(m))
    app = DemoApp(engine, f"K1 walk-to-object demo  |  {policy.name}  |  {args.mode}", args.head_zoom)
    holder["app"] = app
    engine.start()
    if args.selftest:
        _selftest(app, engine, args)
    app.run()


def _selftest(app: DemoApp, engine: DemoEngine, args):
    """Headless smoke test: wait for the scene, command the first object, wait for a verdict, screenshot, exit."""
    state = {"sent": False, "t0": time.time()}

    def step():
        snap = engine.snapshot()
        if not state["sent"] and snap["objects"] and snap["world"] is not None:
            state["sent"] = True
            state["name"] = snap["objects"][0]
            app.send(f"go to the {state['name']}")
        done = state["sent"] and snap["status"]["state"] == "idle" and state.get("saw_run")
        if snap["status"]["state"] in ("running", "stopping"):
            state["saw_run"] = True
        if done or time.time() - state["t0"] > args.selftest:
            app.root.update()
            try:
                from PIL import ImageGrab
                ImageGrab.grab(xdisplay=os.environ.get("DISPLAY")).save(args.selftest_png)
                print("screenshot:", args.selftest_png)
            except Exception as e:
                print("could not take a screenshot:", e)
            print("selftest:", "finished" if done else "timed out", "| state:", snap["status"]["state"])
            app.close()
            return
        app.root.after(300, step)

    app.root.after(1000, step)


if __name__ == "__main__":
    main()
