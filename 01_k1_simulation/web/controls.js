"use strict";

const byId = id => document.getElementById(id);
const sliders = ["vx", "vy", "yaw"].map(byId);
const status = byId("status");
const stick = byId("stick");
const frame = byId("frame");
const arrows = new Set(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]);
const pressed = new Set();
const actions = [];
let statusValue = "connecting";
let pointer = null;
let controlPending = false;
let frameUrl;

function setCommand(values) {
  for (const [index, slider] of sliders.entries()) {
    slider.value = values[index].toFixed(2);
    showCommand(slider, index);
  }
}

function showCommand(slider, index) {
  const unit = index === 2 ? "rad/s" : "m/s";
  byId(slider.id + "-value").textContent = Number(slider.value).toFixed(2) + " " + unit;
}

function centerStick() {
  pointer = null;
  pressed.clear();
  byId("knob").style.transform = "";
  setCommand([0, 0, 0]);
}

function joystick(x, y) {
  const magnitude = Math.max(1, Math.hypot(x, y));
  x /= magnitude;
  y /= magnitude;
  const radius = (stick.clientWidth - byId("knob").clientWidth) / 2;
  byId("knob").style.transform = "translate(" + x * radius + "px," + y * radius + "px)";
  setCommand([-y * (y < 0 ? 0.8 : 0.3), 0, -x * 1.4]);
}

function moveStick(event) {
  const bounds = stick.getBoundingClientRect();
  const half = bounds.width / 2;
  joystick((event.clientX - bounds.left - half) / half, (event.clientY - bounds.top - half) / half);
}

stick.addEventListener("pointerdown", event => {
  if (pointer !== null || event.button !== 0 || statusValue !== "running") return;
  pointer = event.pointerId;
  stick.setPointerCapture(pointer);
  moveStick(event);
  sendControls();
});
stick.addEventListener("pointermove", event => {
  if (event.pointerId === pointer) moveStick(event);
});
for (const eventName of ["pointerup", "pointercancel", "lostpointercapture"]) {
  stick.addEventListener(eventName, event => {
    if (event.pointerId === pointer) queueAction("stop");
  });
}

function readKeys() {
  joystick(Number(pressed.has("ArrowRight")) - Number(pressed.has("ArrowLeft")),
    Number(pressed.has("ArrowDown")) - Number(pressed.has("ArrowUp")));
}
stick.addEventListener("keydown", event => {
  if (!arrows.has(event.key) || statusValue !== "running" || pointer !== null) return;
  event.preventDefault();
  pressed.add(event.key);
  readKeys();
  sendControls();
});
stick.addEventListener("keyup", event => {
  if (!pressed.delete(event.key)) return;
  event.preventDefault();
  if (pressed.size) readKeys();
  else queueAction("stop");
});
stick.addEventListener("blur", () => {
  if (pressed.size) queueAction("stop");
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) queueAction("stop");
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && statusValue === "running") queueAction("stop");
});

sliders.forEach((slider, index) => slider.addEventListener("input", () => {
  showCommand(slider, index);
  sendControls();
}));

function queueAction(action) {
  centerStick();
  actions.push(action);
  sendControls();
}

for (const action of ["pause", "reset", "stop"]) {
  byId(action).addEventListener("click", () => queueAction(action));
}

function showStatus(value) {
  const previous = statusValue;
  statusValue = value.status || "connecting";
  const labels = {running: "Running", paused: "Paused", fallen: "Fallen · reset to restart",
    connecting: "Connecting", error: "Disconnected"};
  status.textContent = labels[statusValue] || statusValue;
  status.dataset.state = statusValue;
  const running = statusValue === "running";
  byId("inputs").disabled = !running;
  byId("stop").disabled = !running;
  byId("pause").disabled = !running && statusValue !== "paused";
  byId("pause").textContent = statusValue === "paused" ? "Resume" : "Pause";
  byId("reset").disabled = !["running", "paused", "fallen"].includes(statusValue);
  if (!running && previous === "running") centerStick();
  if (typeof value.time === "number") {
    byId("time").textContent = value.time.toFixed(1);
    byId("speed").textContent = value.speed.toFixed(2);
    byId("position").textContent = value.x.toFixed(2) + ", " + value.y.toFixed(2);
  }
  if (value.error) {
    byId("loading").textContent = value.error;
    byId("loading").hidden = false;
    frame.hidden = true;
  }
}

async function sendControls() {
  if (controlPending || (!actions.length && statusValue !== "running")) return;
  controlPending = true;
  const action = actions.shift();
  const command = document.hidden ? [0, 0, 0] : sliders.map(slider => Number(slider.value));
  try {
    const reply = await fetch("/control", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(action ? {action} : {command}),
      signal: AbortSignal.timeout(500)
    });
    if (!reply.ok) throw Error("Command was rejected");
  } catch {
    centerStick();
    actions.length = 0;
    showStatus({status: "error", error: "Control connection lost. Reconnecting…"});
  } finally {
    controlPending = false;
    if (actions.length) sendControls();
  }
}

async function pollState() {
  try {
    const reply = await fetch("/state", {signal: AbortSignal.timeout(1000)});
    if (!reply.ok) throw Error("No state received");
    showStatus(await reply.json());
  } catch {
    showStatus({status: "error", error: "Connection lost. Reconnecting…"});
  } finally {
    setTimeout(pollState, 225);
  }
}

async function pollFrame() {
  try {
    if (["running", "paused", "fallen"].includes(statusValue)) {
      const reply = await fetch("/frame", {signal: AbortSignal.timeout(1000)});
      if (reply.ok) {
        const next = URL.createObjectURL(await reply.blob());
        frame.src = next;
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        frameUrl = next;
        frame.hidden = false;
        byId("loading").hidden = true;
      }
    }
  } catch {
    // State polling reports a connection loss independently of the preview.
  } finally {
    setTimeout(pollFrame, 65);
  }
}

setInterval(sendControls, 100);
pollState();
pollFrame();
