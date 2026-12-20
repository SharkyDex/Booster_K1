"""One window with everything: the simulated world, the map the robot is building, its head-camera view, a
status line, the objects it knows about, a log, a joystick and the command box. No MuJoCo viewer, so there
is only one window to open (handy under WSLg).

The simulation runs in a worker thread (it owns the GL contexts that render the views); tkinter runs in the
main thread. Frames go from the worker to the window through push_frame(); text goes both ways through
say() (worker -> log) and the entry box (-> ctl.submit_text); the joystick calls ctl.set_manual().

Driving by hand: drag the on-screen stick (up = walk, left/right = turn; let go and the robot stops), or
hold the arrow keys while the command box is empty. Typing a command ("walk to the red ball", "explore")
or pressing Stop hands control back to the robot's own planner or stops it.

Needs tkinter:  sudo apt install python3-tk
"""

from __future__ import annotations

import math
import threading
import traceback
import tkinter as tk
from tkinter import ttk

import numpy as np


def _photo(rgb: np.ndarray) -> tk.PhotoImage:
    h, w = rgb.shape[:2]
    return tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + np.ascontiguousarray(rgb).tobytes(), format="PPM")


class DemoGui:
    JS_SIZE, JS_RADIUS = 150, 58

    def __init__(self, ctl, object_names: list[str], title: str = "K1 explore-and-find demo"):
        self.ctl = ctl
        self._lock = threading.Lock()
        self._frames = None
        self._world_img = self._head_img = self._map_img = None
        self._status = ""
        self._known = ""
        self._log: list[str] = []
        self._worker_done = False
        self._keys: set = set()
        self._key_release: dict = {}

        self.root = root = tk.Tk()
        root.title(title)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        top = ttk.Frame(root, padding=6)
        top.pack(fill="both", expand=True)
        views = ttk.Frame(top)
        views.pack()
        wf = ttk.LabelFrame(views, text="World (overhead)")
        wf.grid(row=0, column=0, padx=(0, 6), sticky="n")
        mf = ttk.LabelFrame(views, text="Map the robot has built")
        mf.grid(row=0, column=1, padx=(0, 6), sticky="n")
        right = ttk.Frame(views)
        right.grid(row=0, column=2, sticky="n")
        hf = ttk.LabelFrame(right, text="Robot's head camera")
        hf.pack()
        jf = ttk.LabelFrame(right, text="Joystick")
        jf.pack(pady=(6, 0), fill="x")

        self.world_lbl = ttk.Label(wf)
        self.world_lbl.pack()
        self.map_lbl = ttk.Label(mf)
        self.map_lbl.pack()
        self.head_lbl = ttk.Label(hf)
        self.head_lbl.pack()

        opts = ttk.Frame(mf)
        opts.pack(anchor="w")
        self.truth_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="show walls not yet found (pink)", variable=self.truth_var,
                        command=lambda: setattr(self.ctl, "show_truth", self.truth_var.get())).pack(side="left")
        self.pan_var = tk.BooleanVar(value=bool(getattr(ctl, "head_pan", False)))
        ttk.Checkbutton(opts, text="sweep head while I drive", variable=self.pan_var,
                        command=lambda: setattr(self.ctl, "head_pan", self.pan_var.get())).pack(side="left", padx=(8, 0))
        ttk.Label(mf, text="green line = planned path, orange dots = unexplored edges, circles = remembered objects",
                  foreground="#555", font=("TkDefaultFont", 8)).pack(anchor="w")

        self._build_joystick(jf)

        self.status_var = tk.StringVar(value="starting...")
        ttk.Label(top, textvariable=self.status_var, font=("TkFixedFont", 9)).pack(anchor="w", pady=(6, 0))
        self.known_var = tk.StringVar(value="Known objects: none yet")
        ttk.Label(top, textvariable=self.known_var, foreground="#235", wraplength=1100).pack(anchor="w")
        ttk.Label(top, text="Things it can find: " + ", ".join(object_names), foreground="#555",
                  wraplength=1100).pack(anchor="w")

        self.log = tk.Text(top, height=8, state="disabled", wrap="word", font=("TkFixedFont", 9))
        self.log.pack(fill="x", pady=(6, 0))

        row = ttk.Frame(top)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Command:").pack(side="left")
        self.entry = ttk.Entry(row)
        self.entry.pack(side="left", fill="x", expand=True, padx=6)
        self.entry.bind("<Return>", self._send)
        ttk.Button(row, text="Send", command=self._send).pack(side="left")
        ttk.Button(row, text="Explore", command=lambda: self._send(text="explore")).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Stop", command=lambda: self._send(text="stop")).pack(side="left", padx=(6, 0))
        for name in ("Up", "Left", "Right"):
            self.entry.bind(f"<KeyPress-{name}>", lambda e, n=name: self._key_down(n))
            self.entry.bind(f"<KeyRelease-{name}>", lambda e, n=name: self._key_up(n))
        self.entry.bind("<KeyPress-Down>", lambda e: self._key_stop())
        self.entry.focus_set()

    # ------------------------------------------------------------------ joystick
    def _build_joystick(self, parent) -> None:
        s, r = self.JS_SIZE, self.JS_RADIUS
        c = s // 2
        self.js = tk.Canvas(parent, width=s, height=s, bg="#ececec", highlightthickness=0, cursor="hand2")
        self.js.pack(padx=6, pady=6)
        self.js.create_oval(c - r, c - r, c + r, c + r, fill="#d8d8d8", outline="#999")
        self.js.create_line(c, c - r, c, c + r, fill="#bbb")
        self.js.create_line(c - r, c, c + r, c, fill="#bbb")
        self.js.create_text(c, c - r - 2, text="walk", fill="#777", anchor="s", font=("TkDefaultFont", 8))
        self._knob = self.js.create_oval(c - 14, c - 14, c + 14, c + 14, fill="#4a7bd0", outline="#234")
        self.js.bind("<Button-1>", self._js_move)
        self.js.bind("<B1-Motion>", self._js_move)
        self.js.bind("<ButtonRelease-1>", self._js_release)

    def _js_move(self, e) -> None:
        c, r = self.JS_SIZE // 2, self.JS_RADIUS
        dx, dy = e.x - c, e.y - c
        d = math.hypot(dx, dy)
        if d > r:
            dx, dy = dx * r / d, dy * r / d
        self.js.coords(self._knob, c + dx - 14, c + dy - 14, c + dx + 14, c + dy + 14)
        # up = forward (backwards is not offered: the walk policy was only calibrated going forward);
        # left = turn left
        self.ctl.set_manual(max(0.0, -dy) / r, -dx / r)

    def _js_release(self, _=None) -> None:
        c = self.JS_SIZE // 2
        self.js.coords(self._knob, c - 14, c - 14, c + 14, c + 14)
        self.ctl.set_manual(0.0, 0.0)

    # ------------------------------------------------------------------ arrow keys (hold to move)
    def _key_down(self, name: str):
        if self.entry.get():
            return None  # the box has text: arrows edit it as usual
        pending = self._key_release.pop(name, None)
        if pending is not None:
            self.root.after_cancel(pending)  # auto-repeat sends release+press pairs: this is a continuing hold
        self._keys.add(name)
        self._apply_keys()
        return "break"

    def _key_up(self, name: str):
        if name in self._key_release:
            self.root.after_cancel(self._key_release[name])
        # wait a moment before believing a release: key auto-repeat produces fake ones
        self._key_release[name] = self.root.after(90, lambda: self._key_done(name))

    def _key_done(self, name: str) -> None:
        self._key_release.pop(name, None)
        self._keys.discard(name)
        self._apply_keys()

    def _key_stop(self):
        if self.entry.get():
            return None
        self._keys.clear()
        self._send(text="stop")
        return "break"

    def _apply_keys(self) -> None:
        turn = (1.0 if "Left" in self._keys else 0.0) - (1.0 if "Right" in self._keys else 0.0)
        self.ctl.set_manual(1.0 if "Up" in self._keys else 0.0, turn)

    # ------------------------------------------------------------------ called from the worker thread
    def push_frame(self, world: np.ndarray, head: np.ndarray, map_img: np.ndarray | None = None) -> None:
        with self._lock:
            self._frames = (world, head, map_img)

    def say(self, text: str) -> None:
        with self._lock:
            self._log.append(text)

    def set_status(self, text: str) -> None:
        with self._lock:
            self._status = text

    def set_known(self, text: str) -> None:
        with self._lock:
            self._known = text

    # ------------------------------------------------------------------ main thread
    def _send(self, _=None, text: str | None = None) -> None:
        t = (text if text is not None else self.entry.get()).strip()
        if not t:
            return
        self.entry.delete(0, "end")
        self._append(f"you: {t}")
        # parsing may call a local LLM for seconds; keep the window responsive
        threading.Thread(target=self.ctl.submit_text, args=(t,), daemon=True).start()

    def _append(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _tick(self) -> None:
        with self._lock:
            frames, self._frames = self._frames, None
            lines, self._log = self._log, []
            status, known = self._status, self._known
        if frames is not None:
            self._world_img, self._head_img = _photo(frames[0]), _photo(frames[1])  # keep references
            self.world_lbl.configure(image=self._world_img)
            self.head_lbl.configure(image=self._head_img)
            if frames[2] is not None:
                self._map_img = _photo(frames[2])
                self.map_lbl.configure(image=self._map_img)
        for ln in lines:
            self._append(ln)
        if status:
            self.status_var.set(status)
        if known:
            self.known_var.set(known)
        if self._worker_done:
            self.root.destroy()
            return
        self.root.after(30, self._tick)

    def _on_close(self) -> None:
        self.ctl.request_stop()
        self._worker_done = True  # the worker may be mid-step; the window can go now

    def run(self, **run_kwargs) -> None:
        def work():
            try:
                self.ctl.run_demo(gui=self, **run_kwargs)
            except Exception:
                self.say("ERROR in the simulation thread, see the terminal")
                traceback.print_exc()
            finally:
                if not self._worker_done:
                    self.say("(simulation ended; close the window)")

        th = threading.Thread(target=work, daemon=True)
        th.start()
        self.root.after(30, self._tick)
        self.root.mainloop()
        self.ctl.request_stop()
        th.join(timeout=5)
