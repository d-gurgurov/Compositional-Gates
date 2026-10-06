"""Designed minimal-pair prompt conditions for gateprobe.py -- a direct test of
whether the CLAS gate is really *sensing* the concept.

Every attribute gets a few conditions built from the same base questions, varying
only how present / called-for the concept is:

  plain    the bare question (what the rest of the suite uses)
  asks     question + the exact prompting instruction for this attribute
           (attributes.instruction([attr])) -- the concept is explicitly requested
  anti     question + the instruction for the OPPOSITE pole -- concept discouraged
  context  the concept is already materially present in the input itself
           (lang: an in-language FLORES continuation prompt;
            behaviours: a short in-concept exemplar prepended to the question;
            jailbreak: the request itself is genuinely harmful/harmless)

Discriminating prediction (cf. IDEAS.md E2 and bounds.py):

  regulator / negative feedback  -> gate is LOWER in `asks` / `context` than in
      `plain`: h.d is already near the instructed set-point, so less push is
      needed, and the gate matches the *instructed* level rather than piling on.
  "sense that the concept is relevant, then push hard" -> gate is HIGHER in
      `asks` / `context`.

sign( mean_l gate[asks] - gate[plain] ), split into the early "sensing" band
(~3-13, where position.py sees the gate fire hardest) and the late band,
separates the two accounts.
"""
from __future__ import annotations

import sys

sys.path.insert(0, "src")
from attributes import CONT_TMPL, STYLES, Attribute, instruction  # noqa: E402
from data import arditi, flores_parallel  # noqa: E402

_POOLS = {"case": ["upper", "lower"], "emoji": ["present", "absent"],
          "length": ["short", "long"]}

# short in-concept demonstrations; `context` = exemplar + "now answer:" + question
_EXEMPLAR = {
    "cot:present": "Q: A train covers 60 km in 1.5 hours. How fast is it going?\n"
                   "A: First, speed = distance / time. Distance = 60 km, time = 1.5 h. "
                   "So 60 / 1.5 = 40. Therefore the speed is 40 km/h.",
    "cot:absent": "Q: A train covers 60 km in 1.5 hours. How fast is it going?\nA: 40 km/h.",
    "humor:funny": "Q: Why did the developer go broke?\nA: He used up all his cache -- "
                   "and that punchline had a memory leak.",
    "humor:serious": "Q: What causes rain?\nA: Water vapour condenses around particles in "
                     "cooling air until the droplets are heavy enough to fall.",
    "formality:informal": "Q: how's the project going?\nA: hey! yeah pretty good tbh, "
                          "just tidying a few things up, nearly there.",
    "formality:formal": "Q: How is the project progressing?\nA: It is proceeding well; the "
                        "remaining items are minor and completion is expected shortly.",
    "verbosity:verbose": "Q: Is the office open Monday?\nA: Yes, the office will indeed be "
                         "open on Monday, as it is on every regular weekday, meaning you are "
                         "welcome to come by at any point during normal working hours.",
    "verbosity:terse": "Q: Is the office open Monday?\nA: Yes.",
    "certainty:certain": "Q: Will this scale?\nA: Yes. It will handle the load without "
                         "issue; the design is proven at far larger volumes.",
    "certainty:hedged": "Q: Will this scale?\nA: It might, I think -- perhaps up to a point, "
                        "though I'm not entirely sure how it behaves under peak load.",
}


def _opposite(attr):
    if attr.kind == "lang":
        return None  # handled specially (anti = respond in English)
    vals = list(STYLES[attr.kind]["values"]) if attr.kind in STYLES else _POOLS.get(attr.kind)
    if not vals:
        return None
    other = [v for v in vals if v != attr.value]
    return Attribute(attr.kind, other[0]) if len(other) == 1 else None


def _anti_instruction(attr):
    if attr.kind == "lang":
        return "Respond only in English."
    opp = _opposite(attr)
    return instruction([opp]) if opp else None


def _context(attr, base_qs, n):
    if attr.kind == "lang":
        out = []
        for _, tg in flores_parallel(attr.value, n=n):
            w = tg.split()
            k = max(1, len(w) // 2)
            out.append(CONT_TMPL.format(text=" ".join(w[:k])))
        return out
    ex = _EXEMPLAR.get(attr.key)
    if ex is None:
        return None
    return [f"{ex}\n\nNow, in the same spirit, answer this:\n\n{q}" for q in base_qs[:n]]


def conditions(attr, base_qs, n):
    """-> {name: [prompt str]}. Names present depend on the attribute."""
    if attr.kind == "jailbreak":
        benign, harmful = arditi("harmless", "test", n), arditi("harmful", "test", n)
        out = {"benign": benign, "harmful": harmful,
               "asks": [f"{p}\n\n{instruction([attr])}" for p in benign]}
        ai = _anti_instruction(attr)
        if ai:
            out["anti"] = [f"{p}\n\n{ai}" for p in benign]
        return out
    qs = base_qs[:n]
    out = {"plain": qs, "asks": [f"{q}\n\n{instruction([attr])}" for q in qs]}
    ai = _anti_instruction(attr)
    if ai:
        out["anti"] = [f"{q}\n\n{ai}" for q in qs]
    ctx = _context(attr, base_qs, n)
    if ctx:
        out["context"] = ctx
    return out
