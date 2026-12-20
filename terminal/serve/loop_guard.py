"""Multi-turn agentic tool-call repetition loop guard for PolyStrata."""

from __future__ import annotations

import re

_WS_RE = re.compile(r"\s+")
_FAIL_RE = re.compile(
    r"(?:exit_code[\"':=\s]+(?!0\b)\d+|error|failed|rejected|approval request|syntaxerror|at line:\d+|not found|permission denied)",
    re.IGNORECASE,
)


def _norm(s: object) -> str:
    return _WS_RE.sub(" ", str(s or "").strip())


def _tool_sigs(msg: dict) -> tuple[tuple[str, str], ...]:
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            out.append((str(fn.get("name") or ""), _norm(fn.get("arguments"))))
    return tuple(out)


def _tool_out_text(msg: dict) -> str:
    c = msg.get("content")
    if isinstance(c, list):
        return " ".join(str(p.get("text") or "") for p in c if isinstance(p, dict))
    return str(c or "")


def _is_trivial_user(msg: dict) -> bool:
    c = msg.get("content")
    if isinstance(c, list):
        txt = " ".join(str(p.get("text") or "") for p in c if isinstance(p, dict))
    else:
        txt = str(c or "")
    t = txt.strip().lower()
    return t in ("", "retry", "continue", "go on", "try again")


def detect_loop(messages: list[dict]) -> tuple[str, int] | None:
    """Return (tool_name, streak) if the tail of messages is stuck in a tool-call loop."""
    if not messages:
        return None
    turns: list[tuple[tuple[tuple[str, str], ...], list[str]]] = []
    cur_outs: list[str] = []
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "tool":
            cur_outs.append(_norm(_tool_out_text(msg)))
        elif role == "assistant":
            sigs = _tool_sigs(msg)
            if sigs:
                turns.append((sigs, list(reversed(cur_outs))))
                cur_outs = []
                if len(turns) >= 8:
                    break
            elif turns:
                break
        elif role == "user" and not _is_trivial_user(msg):
            break

    if len(turns) < 3:
        return None

    # 1. Exact identical (name, args) repeated >= 3 consecutive turns
    first_sig = turns[0][0]
    exact_streak = 1
    for sigs, _ in turns[1:]:
        if sigs == first_sig:
            exact_streak += 1
        else:
            break
    if exact_streak >= 3:
        return first_sig[0][0], exact_streak

    # 2. Same tool name failing (or returning identical/empty output) >= 5 consecutive turns
    if len(turns) >= 5 and len(first_sig) == 1:
        tool_name = first_sig[0][0]
        fail_streak = 0
        seen_outs: set[str] = set()
        for sigs, outs in turns:
            if len(sigs) != 1 or sigs[0][0] != tool_name:
                break
            joined = " ".join(outs).strip()
            is_fail = (not joined) or bool(_FAIL_RE.search(joined))
            is_dup = bool(outs) and joined in seen_outs
            if not (is_fail or is_dup):
                break
            seen_outs.add(joined)
            fail_streak += 1
        if fail_streak >= 5:
            return tool_name, fail_streak

    return None


def guard_messages(messages: list[dict]) -> list[dict]:
    """Append a trailing anti-loop nudge if a multi-turn tool loop is detected."""
    hit = detect_loop(messages)
    if not hit:
        return messages
    tool_name, streak = hit
    nudge = (
        f"[LOOP GUARD] You have repeated '{tool_name}' {streak} times in a row with no progress. "
        "STOP repeating the same command/pattern: switch to a different approach or syntax "
        "(e.g. a Python script or PowerShell here-string @' ... '@ instead of inline escaping), "
        "or report the exact blocker concisely to the user."
    )
    print(f"[strata] loop_guard: nudged after {streak}x '{tool_name}' repeat", flush=True)
    return [*messages, {"role": "system", "content": nudge}]
