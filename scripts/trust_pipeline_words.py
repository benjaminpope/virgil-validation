"""Why a pipeline that reads "failing" does so, in words. Display only: no status or verdict is decided here.

``trust.py`` marks a pipeline ``failing`` when a check of its own fails, when a step (or something the step relies on) is
failing, or when every reference its checks go through is broken. Only the first is a disagreement with the reference, so the
card, the flow diagram, the chains and the cone panel ask :func:`blame` which it is.
"""

FAILING = "relies on a failing part"
KNOWN_BUG = "relies on a part with a known bug"
NEUTRAL = "held back by what it relies on"


def blame(pipeline, nodes):
    """``None`` unless ``pipeline`` is failing although no check of its own fails; else ``(phrase, parts)``.

    ``parts`` names what is responsible, as ``"oifits.read_oifits (F37)"``, among the pipeline's ``steps`` and
    ``unverified`` parts (which hold the ``via`` references) and what those rely on (``because``). A failing part
    outranks a known bug. ``NEUTRAL``, with no parts, if the model shows neither.
    """
    if pipeline.get("status") != "failing" or pipeline.get("failing_checks"):
        return None
    seen = {}
    for name in [*pipeline.get("steps", []), *pipeline.get("unverified", [])]:
        node = nodes.get(name)
        if not node:
            continue
        found = [(name, node.get("verdict"), node.get("findings"))]
        found += [(b["id"], b.get("status"), b.get("findings")) for b in node.get("because", [])]
        for part, state, findings in found:
            seen[part, state] = findings or []
    for state, phrase in (("failing", FAILING), ("bug", KNOWN_BUG)):
        parts = []
        for (part, s), findings in seen.items():
            if s == state:
                label = nodes.get(part, {}).get("label") or part
                parts.append(label + (f" ({', '.join(findings)})" if findings else ""))
        if parts:
            return phrase, parts
    return NEUTRAL, []
