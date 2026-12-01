"""Where the time goes when the window opens.

The app's code, the plan and the version lists all come off the share, and a
slow start could be any of them (or the Python packages loading from the PC's
own disk). Guessing which was how the browser app's slowness took five rounds
to fix; so the window says. Shown once, in the footer, after it opens."""
from __future__ import annotations

import time

_marks: list[tuple[str, float]] = []
_last = [time.perf_counter()]


def mark(label: str, since: float | None = None) -> None:
    """Record the time since the previous mark (or since `since`) as `label`."""
    now = time.perf_counter()
    _marks.append((label, now - (since if since is not None else _last[0])))
    _last[0] = now


def reset() -> None:
    _marks.clear()
    _last[0] = time.perf_counter()


def summary() -> str:
    if not _marks:
        return ""
    total = sum(sec for _label, sec in _marks)
    return (f"Opened in {total:.1f} s — "
            + " · ".join(f"{label} {sec:.1f}" for label, sec in _marks))
