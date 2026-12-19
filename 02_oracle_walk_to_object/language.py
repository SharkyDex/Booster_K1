"""Turn a typed natural-language command into {"action", "target", "stop_distance"} with simple rules.

No model and no network: a keyword parser. It understands things like
    "walk to the chair"                       -> go_to chair
    "go to the trash can and stop 1 meter away" -> go_to trash can, 1.0 m
    "look around for the backpack"            -> go_to backpack
    "stop"                                    -> stop
(The other experiment set replaces this with a local LLM served by Ollama.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Command:
    action: str  # "go_to" | "stop"
    target: str | None = None  # noun phrase for the detector, e.g. "red box"
    stop_distance: float | None = None  # metres from the object, None = use the default
    source: str = "rules"  # which parser produced it


_FILLER = re.compile(
    r"^(please|can you|could you|would you|hey robot|robot|k1)[, ]+|"
    r"\b(walk|go|move|head|run|come|navigate|approach|find|get|look|locate|search|seek)\b( over)?( up)?( around)?( to| towards| toward| for)?\b|"
    r"\b(the|a|an|that|this|my|me|at)\b|[.!?]",
    re.I,
)
_STOP_WORDS = {"stop", "halt", "cancel", "freeze", "wait", "abort"}


def parse_rules(text: str) -> Command:
    t = text.strip().lower()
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


def parse_command(text: str) -> Command:
    return parse_rules(text)
