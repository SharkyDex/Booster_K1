"""Turn a typed natural-language command into {"action", "target", "stop_distance"}.

Primary path: a small local LLM served by Ollama (http://localhost:11434), asked for strict JSON.
Fallback: a rule-based parser, used when Ollama is not running or its answer fails validation.
Nothing leaves your machine.

    ollama pull qwen2.5:3b        # any small instruct model works; pass it with --llm-model
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass


@dataclass
class Command:
    action: str  # "go_to" | "explore" | "stop"
    target: str | None = None  # noun phrase for the detector, e.g. "red box"
    stop_distance: float | None = None  # metres from the object, None = use the default
    source: str = "rules"  # which parser produced it


_PROMPT = """You convert a command for a walking humanoid robot into JSON.
Reply with ONLY a JSON object with these keys:
  "action": "go_to" if the robot should walk to an object, "explore" if it should explore and map the area
            without a particular object in mind, "stop" if it should stop or cancel.
  "target": the object as a short noun phrase with its colour/attributes, e.g. "red box" (null for stop).
  "stop_distance_m": distance in metres the robot should stop from the object, or null if not stated.
Examples:
  "please walk over to the blue cylinder" -> {{"action":"go_to","target":"blue cylinder","stop_distance_m":null}}
  "go to the green ball and stop one meter away" -> {{"action":"go_to","target":"green ball","stop_distance_m":1.0}}
  "explore the rooms" -> {{"action":"explore","target":null,"stop_distance_m":null}}
  "stop" -> {{"action":"stop","target":null,"stop_distance_m":null}}
Command: {text}
JSON:"""

_FILLER = re.compile(
    r"^(please|can you|could you|would you|hey robot|robot|k1)[, ]+|"
    r"\b(walk|go|move|head|run|come|navigate|approach|find|get|look|locate|search|seek)\b( over)?( up)?( around)?( to| towards| toward| for)?\b|"
    r"\b(the|a|an|that|this|my|me|at)\b|[.!?]",
    re.I,
)
_STOP_WORDS = {"stop", "halt", "cancel", "freeze", "wait", "abort"}
# "explore", "map the rooms", "look around" (but not "look around for the chair": that names a target)
_EXPLORE = re.compile(r"\b(explore|exploring|map (?:the|this|all|everything|out)|scan (?:the|this)? ?(?:area|rooms?|space|place)"
                      r"|look around)\b")


def parse_rules(text: str) -> Command:
    t = text.strip().lower()
    if _EXPLORE.search(t) and not re.search(r"\b(for|to|at)\b", t.split("around", 1)[-1] if "around" in t else ""):
        if not re.search(r"\b(for)\b", t):
            return Command("explore", source="rules")
    dist = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m\b|meters?|metres?)", t)
    if m:
        dist = float(m.group(1))
        t = t[: m.start()] + " " + t[m.end():]
    # only the first clause names the goal: "walk to X and stop there" -> "walk to X"
    main = re.split(r"\b(?:and|then)\b", t)[0]
    words = re.findall(r"[a-z']+", main)
    if not words or words[0] in _STOP_WORDS or (len(words) <= 3 and set(words) & _STOP_WORDS):
        return Command("stop", source="rules")
    main = re.sub(r"\b(away|from it|near|next)\b", " ", main)
    for _ in range(3):
        main = _FILLER.sub(" ", main)
    target = re.sub(r"\s+", " ", main).strip(" ,")
    if not target:
        return Command("stop", source="rules")
    return Command("go_to", target, dist, source="rules")


def parse_llm(text: str, model: str, host: str = "http://localhost:11434", timeout: float = 20.0) -> Command | None:
    body = json.dumps(
        {"model": model, "prompt": _PROMPT.format(text=text), "stream": False, "format": "json",
         "options": {"temperature": 0}}
    ).encode()
    req = urllib.request.Request(f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read())["response"]
        obj = json.loads(raw)
    except Exception:
        return None
    return _validate(obj)


def _validate(obj) -> Command | None:
    if not isinstance(obj, dict):
        return None
    action = obj.get("action")
    if action == "stop":
        return Command("stop", source="llm")
    if action == "explore":
        return Command("explore", source="llm")
    if action != "go_to":
        return None
    target = obj.get("target")
    if not isinstance(target, str) or not (0 < len(target.strip()) <= 60):
        return None
    dist = obj.get("stop_distance_m")
    if isinstance(dist, (int, float)) and not isinstance(dist, bool):
        dist = min(max(float(dist), 0.4), 3.0)  # never let a model pick an unsafe stopping distance
    else:
        dist = None
    return Command("go_to", target.strip().lower(), dist, source="llm")


def parse_command(text: str, llm_model: str | None = None, host: str = "http://localhost:11434") -> Command:
    if llm_model:
        cmd = parse_llm(text, llm_model, host)
        if cmd is not None:
            return cmd
    return parse_rules(text)
