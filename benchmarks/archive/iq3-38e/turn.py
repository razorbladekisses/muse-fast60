"""Keep only the last visible assistant answer from a long follow-up."""
import re

FINAL = "to=user<|message|>"
SELF = "to=self<|message|>"
END = re.compile(r"<\|(?:eot|end|start)\|>")


def visible(raw, opened):
    """Return answer text and a format tag. Never persist a private channel."""
    before, marker, text = raw.rpartition(FINAL)
    if not marker:
        if opened or SELF in raw or "to=commentary" in raw:
            return "", "no_final"
        text, label = raw, "direct"
    elif opened:
        label = "reasoned" if SELF in before else "immediate"
    else:
        label = "restarted"
    text = END.split(text, maxsplit=1)[0]
    if any(word in text for word in ("<|message|>", "to=self", "to=commentary")) or not text.strip():
        return "", "no_final"
    return text, label
