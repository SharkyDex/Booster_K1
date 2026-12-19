"""One window with everything: the simulated world, the robot's head-camera view, a status line, a log
and the command box. No MuJoCo viewer, so there is only one window to open (handy under WSLg).

The simulation runs in a worker thread (it owns the GL contexts that render the two views); tkinter runs in
the main thread. Frames go from the worker to the window through push_frame(); text goes both ways through
say() (worker -> log) and the entry box (-> ctl.submit_text).

Needs tkinter:  sudo apt install python3-tk
"""

from __future__ import annotations

import threading
import traceback
import tkinter as tk
from tkinter import ttk

import numpy as np


def _photo(rgb: np.ndarray) -> tk.PhotoImage:
    h, w = rgb.shape[:2]
    return tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + np.ascontiguousarray(rgb).tobytes(), format="PPM")


class DemoGui:
    def __init__(self, ctl, object_names: list[str], title: str = "K1 walk-to-object demo"):
        self.ctl = ctl
        self._lock = threading.Lock()
        self._frames = None
        self._status = ""
        self._log: list[str] = []
        self._worker_done = False

        self.root = root = tk.Tk()
        root.title(title)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        top = ttk.Frame(root, padding=6)
        top.pack(fill="both", expand=True)
        views = ttk.Frame(top)
        views.pack()
        wf = ttk.LabelFrame(views, text="World")
        wf.grid(row=0, column=0, padx=(0, 6))
        hf = ttk.LabelFrame(views, text="Robot's head camera")
        hf.grid(row=0, column=1, sticky="n")
        self.world_lbl = ttk.Label(wf)
        self.world_lbl.pack()
        self.head_lbl = ttk.Label(hf)
        self.head_lbl.pack()

        self.status_var = tk.StringVar(value="starting...")
        ttk.Label(top, textvariable=self.status_var, font=("TkFixedFont", 9)).pack(anchor="w", pady=(6, 0))
        ttk.Label(top, text="Objects: " + ", ".join(object_names), foreground="#555").pack(anchor="w")

        self.log = tk.Text(top, height=7, state="disabled", wrap="word", font=("TkFixedFont", 9))
        self.log.pack(fill="x", pady=(6, 0))

        row = ttk.Frame(top)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Command:").pack(side="left")
        self.entry = ttk.Entry(row)
        self.entry.pack(side="left", fill="x", expand=True, padx=6)
        self.entry.bind("<Return>", self._send)
        ttk.Button(row, text="Send", command=self._send).pack(side="left")
        ttk.Button(row, text="Stop", command=lambda: self._send(text="stop")).pack(side="left", padx=(6, 0))
        self.entry.focus_set()

    # ------------------------------------------------------------------ called from the worker thread
    def push_frame(self, world: np.ndarray, head: np.ndarray) -> None:
        with self._lock:
            self._frames = (world, head)

    def say(self, text: str) -> None:
        with self._lock:
            self._log.append(text)

    def set_status(self, text: str) -> None:
        with self._lock:
            self._status = text

    # ------------------------------------------------------------------ main thread
    def _send(self, _=None, text: str | None = None) -> None:
        t = (text if text is not None else self.entry.get()).strip()
        if not t:
            return
        self.entry.delete(0, "end")
        self._append(f"you: {t}")
        # keep the window responsive while the command is parsed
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
            status = self._status
        if frames is not None:
            self._world_img, self._head_img = _photo(frames[0]), _photo(frames[1])  # keep references
            self.world_lbl.configure(image=self._world_img)
            self.head_lbl.configure(image=self._head_img)
        for ln in lines:
            self._append(ln)
        if status:
            self.status_var.set(status)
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
