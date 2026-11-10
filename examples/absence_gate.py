"""Wiring template for the absence gate.

Absence rules count minutes; they can't hear "I'm going back to sleep" or
"off to work, talk later". The gate lets the engine ask, once per silence,
what the user said on the way out:

    engine.absence_judge = absence_judge   # last_input_ts -> "asleep" | "busy" | "other" | None

It runs on a background thread, so a slow LLM call is fine. Return None (or
raise) when you can't tell — the engine then fires its rules as usual.

Below: an honest, boring implementation against a plain chat log. Replace
`ask_llm` with whatever small, cheap model you already call.
"""
import json
from pathlib import Path

# Wherever your chat history lives, one JSON per line:
#   {"ts": 1787465706.0, "role": "user" | "character", "text": "..."}
CHAT_LOG = Path("data/chat_log.jsonl")

PROMPT = """Below is the end of a conversation. After the user's last message they went quiet.
Classify how they left:
S = they said they were going to sleep (goodnight, back to sleep, a nap, lying down)
W = they said they were going to be busy (work, class, a meeting, driving, cooking, a shower)
N = neither (no reason given, or they vanished mid-conversation)
Judge only by what their last few lines mean. Answer with one letter: S, W or N.

"""

# A message the user wrote earlier that is delivered on a timer is not them
# being here. Label such lines (or leave them out) so the judge isn't fooled.
SCHEDULED_PREFIX = "[scheduled]"


def ask_llm(prompt):
    """Call your model here and return its text, or None on failure."""
    raise NotImplementedError


def absence_judge(last_input_ts, n=10):
    try:
        rows = [json.loads(l) for l in CHAT_LOG.read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        return None
    # include the character's reply right after the user left ("sleep well")
    tail = [r for r in rows if r.get("ts", 0) <= last_input_ts + 600][-n:]
    if not tail:
        return None
    lines = []
    for r in tail:
        text = (r.get("text") or "").replace("\n", " ")[:200]
        if r.get("role") != "user":
            lines.append(f"Character: {text}")
        elif text.startswith(SCHEDULED_PREFIX):
            lines.append(f"(a message the user wrote in advance, delivered on a timer): {text}")
        else:
            lines.append(f"User: {text}")
    out = (ask_llm(PROMPT + "\n".join(lines)) or "").strip().upper()
    return {"S": "asleep", "W": "busy", "N": "other"}.get(out[:1])
