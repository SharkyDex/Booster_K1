"""A small separate window for typing commands to the robot.

The window runs in its own process (tkinter wants its own main loop, and the demo's main thread is busy
driving the simulation). Protocol over the pipes, one line each:
    window -> demo (stdout):  "READY" once the window is up, then "CMD <text>" for every command typed
    demo -> window (stdin):   any text; it is appended to the log in the window

    python popup.py "chair, table, water bottle"      # standalone preview of the window

Needs tkinter:  sudo apt install python3-tk   (WSLg provides the display on Windows 11).
"""

from __future__ import annotations

import subprocess
import sys
import threading


# --------------------------------------------------------------------------- demo side
class PopupWindow:
    def __init__(self, on_text, on_unavailable, objects: list[str]):
        """on_text(str) is called (from a reader thread) for every typed command.
        on_unavailable(reason) is called once if the window could not be shown."""
        self.on_text, self.on_unavailable = on_text, on_unavailable
        self.ready = False
        self.closed = False
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(
            [sys.executable, __file__, ", ".join(objects)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if line == "READY":
                self.ready = True
            elif line.startswith("CMD "):
                self.on_text(line[4:])
        self.closed = True
        if not self.ready:
            err = (self.proc.stderr.read() or "").strip().splitlines()
            self.on_unavailable(err[-1] if err else "the window process exited")

    def say(self, text: str) -> None:
        if self.closed:
            return
        try:
            with self._lock:
                self.proc.stdin.write(text.replace("\n", " ") + "\n")
                self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            self.closed = True

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.terminate()
        except Exception:
            pass


# --------------------------------------------------------------------------- window side
def _window(objects: str) -> None:
    import queue
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("K1 command")
    root.geometry("520x360")
    root.attributes("-topmost", True)  # stay above the viewer; click the title bar's pin to change if unwanted

    frm = ttk.Frame(root, padding=8)
    frm.pack(fill="both", expand=True)
    ttk.Label(frm, text="Tell the robot what to do, e.g. \"walk to the chair\"  /  \"stop\"").pack(anchor="w")
    ttk.Label(frm, text=f"Objects: {objects}", foreground="#555", wraplength=500).pack(anchor="w", pady=(0, 6))

    row = ttk.Frame(frm)
    row.pack(fill="x")
    entry = ttk.Entry(row)
    entry.pack(side="left", fill="x", expand=True)
    entry.focus_set()

    log = tk.Text(frm, height=12, state="disabled", wrap="word", font=("TkFixedFont", 9))
    log.pack(fill="both", expand=True, pady=(8, 0))

    def add(text: str) -> None:
        log.configure(state="normal")
        log.insert("end", text + "\n")
        log.see("end")
        log.configure(state="disabled")

    def send(_=None, text: str | None = None) -> None:
        t = (text if text is not None else entry.get()).strip()
        if not t:
            return
        entry.delete(0, "end")
        add(f"you: {t}")
        print("CMD " + t, flush=True)

    ttk.Button(row, text="Send", command=send).pack(side="left", padx=(6, 0))
    ttk.Button(row, text="Stop", command=lambda: send(text="stop")).pack(side="left", padx=(6, 0))
    entry.bind("<Return>", send)

    q: queue.Queue = queue.Queue()

    def reader() -> None:
        for line in sys.stdin:
            q.put(line.rstrip("\n"))
        q.put(None)  # the demo went away

    threading.Thread(target=reader, daemon=True).start()

    def poll() -> None:
        try:
            while True:
                m = q.get_nowait()
                if m is None:
                    root.destroy()
                    return
                add(m)
        except queue.Empty:
            pass
        root.after(100, poll)

    root.after(100, poll)

    def raise_window() -> None:  # the MuJoCo viewer opens after us and can cover this window
        try:
            root.lift()
            root.attributes("-topmost", True)
            entry.focus_force()
        except Exception:
            pass

    for ms in (1000, 3000, 6000):
        root.after(ms, raise_window)
    print("READY", flush=True)
    root.mainloop()


if __name__ == "__main__":
    try:
        _window(sys.argv[1] if len(sys.argv) > 1 else "")
    except Exception as e:  # no tkinter, no display, ...
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
