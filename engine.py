"""The planning engine — every number the Capacity Planner produces, and the
plan's file format, with NO user-interface code (split out of
capacity_planner.py on 2026-11-25).

Two front ends share this module: the Streamlit app (capacity_planner.py) and
the desktop editor (see DESKTOP_APP_PLAN.md). The rule it exists to enforce:
a number, a migration or a payload that only one front end can produce is a
bug. So nothing here may import streamlit, brand or any widget toolkit —
`publish_github.py` refuses a build where it does.

What the engine needs from whichever front end is running comes through
three hooks, set with `bind()`:

  state  -> the session's state: a mapping that also allows attribute access
            (Streamlit's session_state; a plain object in the desktop app).
            Reached in this file as `_S()`.
  live   -> True inside a real user session. False for a bare import (a
            check script): `compute_plan` then uses no closures instead of
            asking a session that does not exist. Reached as `_live()`.
  scen   -> the scenarios folder in use. A hook, not a constant, because the
            demo build gives every browser session its own. Reached as
            `_scen()`.

Two more hooks are conveniences with working defaults:

  cache  -> how to memoize (`_cache`). Streamlit supplies its own caches;
            with none bound, a plain in-process cache with the same contract.
  busy   -> a "working…" indicator (`_busy`), a context manager. Default: none.

The hooks must resolve PER SESSION (the Streamlit ones read session state),
because one server process runs many sessions on threads and this module is
shared by all of them. For the same reason: no per-session data in module
globals here. `_BS_MEMO` is the one cache, guarded by object identity and
dropped by `new_run()`.
"""
import copy
import json
import functools
import os
import re
import time
from io import StringIO
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import sources as sx
import collab

import contextlib
import inspect
import threading
from collections import OrderedDict

pd.set_option("mode.string_storage", "python")
_HOST = {"state": None, "live": None, "scen": None, "cache": None, "busy": None}


def bind(state, live=None, scen=None, cache=None, busy=None) -> None:
    """Attach a front end. Called by the front end at the start of every run
    (Streamlit) or once at startup (desktop)."""
    _HOST.update(state=state, live=live, scen=scen, cache=cache, busy=busy)


def _busy(message: str):
    """`with _busy("Loading…"):` — the front end's progress indicator."""
    return _HOST["busy"](message) if _HOST["busy"] is not None else contextlib.nullcontext()


def _plain_cache(kind: str, fn, opts: dict):
    """The default memo, with the contract the engine was written against
    (Streamlit's): "data" hands every caller its OWN copy, "resource" hands
    out the shared object; a raised exception is not cached; a parameter
    whose name starts with "_" is not part of the key; oldest entry dropped
    past `max_entries`."""
    params = list(inspect.signature(fn).parameters)
    store, lock = OrderedDict(), threading.Lock()
    limit = opts.get("max_entries")

    def cached(*args, **kwargs):
        bound = dict(zip(params, args)); bound.update(kwargs)
        key = tuple((k, bound[k]) for k in params if k in bound and not k.startswith("_"))
        with lock:
            hit = key in store
            if hit:
                store.move_to_end(key)
                val = store[key]
        if not hit:
            val = fn(*args, **kwargs)
            with lock:
                store[key] = val
                while limit and len(store) > limit:
                    store.popitem(last=False)
        return copy.deepcopy(val) if kind == "data" else val

    cached.clear = store.clear
    return cached


def _cache(kind: str, **opts):
    """Decorator: memoize through the front end's cache (`kind` = "data" or
    "resource"). Resolved on FIRST CALL, not at import — the engine is
    imported before any front end has bound."""
    def deco(fn):
        impl = {}

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            f = impl.get("f")
            if f is None:
                maker = _HOST["cache"]
                f = impl["f"] = (maker(kind, fn, opts) if maker is not None
                                 else _plain_cache(kind, fn, opts))
            return f(*args, **kwargs)

        def clear():
            if "f" in impl:
                impl["f"].clear()
        wrapper.clear = clear
        return wrapper
    return deco


def _S():
    if _HOST["state"] is None:
        raise RuntimeError("engine.bind() has not been called — no front end "
                           "has attached its session state.")
    return _HOST["state"]()


def _live() -> bool:
    return bool(_HOST["live"]()) if _HOST["live"] is not None else False


def _scen() -> Path:
    return _HOST["scen"]() if _HOST["scen"] is not None else collab.TEAM_DIR / "scenarios"


def new_run() -> None:
    """Start of a front-end run: drop the per-run memo (see `_bench_series`)."""
    _BS_MEMO.clear()


# ----------------------------------------------------------------------
# Snapshot (de)serialization — the plan's business data as a plain dict.
# Collaboration mechanics (lock / pointer / versioning) live in collab.py.
# ----------------------------------------------------------------------
def _serialize_lobs() -> dict:
    """The current working plan as a JSON-ready payload (no collab metadata)."""
    lobs_payload = {}
    for lob, d in _S().lobs.items():
        lobs_payload[lob] = {
            "demand": d["demand"].to_json(orient="split"),
            "roster": d["roster"].to_json(orient="split"),
            "nh": d["nh"].to_json(orient="split"),
            "assumptions": d["assumptions"],
        }
    _ma = _S().get("members_actual")
    # Keep in step with PLAN_PAYLOAD_KEYS (restore_payload_check pins it).
    return {
        "n_weeks": _S().n_weeks,
        "plan_year": plan_year(),
        "members_start": float(_S().get("members_start", 0.0) or 0.0),
        "members_end": float(_S().get("members_end", 0.0) or 0.0),
        "members_actual": ([None if v is None or (isinstance(v, float) and np.isnan(v))
                            else float(v) for v in _ma]
                           if _ma is not None else None),
        "members_monthly": _monthly_or_none(_S().get(MEMBERS_MONTHLY_KEY)),
        "lobs": lobs_payload,
    }


# The only genuinely textual grid columns; everything else is a number.
# New-hire class columns added 2026-12-14 (user): a revised size that replaces
# the original when filled, and the date the class really ended.
CLASS_REVISED_COL = "Revised Class Size"
CLASS_END_COL = "Actual End Date"
DATE_GRID_COLS = (CLASS_END_COL,)
TEXT_GRID_COLS = ("Week", "Class Start Week", CLASS_END_COL)
NH_COLUMNS = ["Class Start Week", "Class Size", CLASS_REVISED_COL, "Training Wks",
              "Coaching Wks", "Training Attr %", "Coaching Attr %", CLASS_END_COL,
              "Actual Grads"]
_CLASS_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%Y/%m/%d", "%m-%d-%Y")
CLASS_DATE_HINT = "a date such as 2026-03-27 or 3/27/2026"


def class_frame(nh: pd.DataFrame) -> pd.DataFrame:
    """A class table with every column the engine knows, in grid order. A plan
    saved before a column existed gets it blank; unknown columns stay, last."""
    if nh is None:
        return nh
    out = nh
    if CLASS_REVISED_COL not in out.columns or CLASS_END_COL not in out.columns \
            or "Actual Grads" not in out.columns:
        out = out.copy()
        for c in (CLASS_REVISED_COL, "Actual Grads"):
            if c not in out.columns:
                out[c] = np.nan
        if CLASS_END_COL not in out.columns:
            out[CLASS_END_COL] = pd.Series([None] * len(out), index=out.index, dtype="object")
    # A text column with nothing in it reads back from JSON as NUMBERS. The
    # browser grid then throws away whatever is picked or typed in it — the
    # first class on a line that had none lost its start week (found
    # 2026-12-14, typing in the grid; it predates the new columns).
    for c in ("Class Start Week", CLASS_END_COL):
        if c in out.columns and pd.api.types.is_numeric_dtype(out[c].dtype):
            if out is nh:
                out = out.copy()
            out[c] = pd.Series(
                [None if (v is None or (isinstance(v, float) and np.isnan(v))) else v
                 for v in out[c].tolist()], index=out.index, dtype="object")
    order = [c for c in NH_COLUMNS if c in out.columns] \
        + [c for c in out.columns if c not in NH_COLUMNS]
    return out if list(out.columns) == order else out[order]


def parse_class_date(value) -> tuple[bool, str | None]:
    """(ok, ISO date or None) for a typed class date. Blank is a valid blank;
    only the listed formats are read — a date is never guessed."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return True, None
    if isinstance(value, (datetime, date)):
        return True, (value.date() if isinstance(value, datetime) else value).isoformat()
    t = str(value).strip()
    if t.lower() in ("", "—", "-", "nan", "none", "null", "nat"):
        return True, None
    for f in _CLASS_DATE_FORMATS:
        try:
            return True, datetime.strptime(t[:10] if f == "%Y-%m-%d" else t, f).date().isoformat()
        except ValueError:
            continue
    return False, None


def class_size(r) -> float:
    """The size a class counts with: its Revised Class Size when one is typed
    (0 included — a cancelled class), otherwise its Class Size. NaN when neither."""
    rev = pd.to_numeric(r.get(CLASS_REVISED_COL), errors="coerce")
    if pd.notna(rev) and np.isfinite(rev):
        return float(rev)
    x = pd.to_numeric(r.get("Class Size"), errors="coerce")
    return float(x) if pd.notna(x) and np.isfinite(x) else float("nan")


def class_end_week(r, weeks: list[str], idx: dict) -> int | None:
    """Index of the week a class with a usable Actual End Date reaches
    production: the first plan week that starts AFTER that date (len(weeks)
    when it ends after the plan year). None when no date is typed, it cannot
    be read, or it falls before the class starts — the stage weeks then apply."""
    ok, iso = parse_class_date(r.get(CLASS_END_COL))
    start = r.get("Class Start Week")
    if not ok or iso is None or start not in idx or iso < str(start):
        return None
    n = int(sum(1 for w in weeks if str(w) <= iso))
    if n == len(weeks) and weeks:           # ends after the plan year: keep counting weeks
        try:
            n += max(0, (date.fromisoformat(iso) - date.fromisoformat(str(weeks[-1])[:10])).days // 7)
        except ValueError:
            pass
    return n


def class_nesting_size(r, size: float | None = None) -> float:
    """How many of a class are in NESTING: what the training rate leaves —
    but never fewer than its recorded Actual Grads, because nobody graduates
    who was not there (audit 2026-12-16: 20 seats at 10% is 18 modelled, 19
    graduated, so 19 were in nesting). Never more than the class itself. The
    ONE figure for the pipeline headcount, the weekly pipeline and the year-end
    carry, so a class reads the same whether or not a rollover splits it."""
    size = class_size(r) if size is None else size
    if pd.isna(size) or float(size) <= 0:
        return 0.0
    tr = pd.to_numeric(r.get("Training Attr %"), errors="coerce")
    left = float(size) * (1 - (0.0 if pd.isna(tr) else float(tr)) / 100)
    grads = pd.to_numeric(r.get("Actual Grads"), errors="coerce")
    if pd.notna(grads) and np.isfinite(grads):
        left = max(left, min(float(grads), float(size)))
    return left


def class_stage_weeks(r, weeks: list[str], idx: dict) -> tuple[int, int, int] | None:
    """(start, first nesting week, first production week) as week indexes, or
    None for a row the engine does not count (no start week on the calendar,
    or both stage lengths blank). An Actual End Date moves the production week
    and stretches or cuts the stages to meet it."""
    start = r.get("Class Start Week")
    if start not in idx:
        return None
    tr = pd.to_numeric(r.get("Training Wks"), errors="coerce")
    co = pd.to_numeric(r.get("Coaching Wks"), errors="coerce")
    if pd.isna(tr) and pd.isna(co):
        return None
    s0 = idx[start]
    tr_i = int(0 if pd.isna(tr) else tr)
    grad = s0 + tr_i + int(0 if pd.isna(co) else co)
    end = class_end_week(r, weeks, idx)
    if end is not None:
        grad = end
    return s0, min(s0 + tr_i, grad), grad


def _class_label(r, idx: dict | None = None) -> str:
    start = r.get("Class Start Week")
    if start is None or (isinstance(start, float) and pd.isna(start)) or str(start).strip() == "":
        return "no start week"
    return week_words(start) if (idx is None or start in idx) else str(start)


def class_contradiction(r) -> str | None:
    """Why a class row contradicts itself, or None. These are records that
    cannot both be true, so no figure is taken from the pair: a cancelled
    class that graduated people, more graduates than the class had, a
    negative size or graduate count. Nothing is rewritten — the planner
    reconciles it, and Publish waits (`plan_input_problems`)."""
    raw = pd.to_numeric(r.get("Class Size"), errors="coerce")
    rev = pd.to_numeric(r.get(CLASS_REVISED_COL), errors="coerce")
    grads = pd.to_numeric(r.get("Actual Grads"), errors="coerce")
    for name, v in (("Class Size", raw), (CLASS_REVISED_COL, rev), ("Actual Grads", grads)):
        if pd.notna(v) and float(v) < 0:
            return f"{name} is {float(v):g} — it cannot be negative"
    size = class_size(r)
    if pd.notna(grads) and float(grads) > 0:
        if pd.notna(rev) and float(rev) == 0:
            return (f"it is cancelled (Revised Class Size 0) but records {float(grads):g} "
                    "graduate(s) — clear one of the two")
        if pd.notna(size) and float(grads) > float(size) + 1e-9:
            return (f"{float(grads):g} graduates recorded from a class of {float(size):g} — "
                    "raise Revised Class Size or correct Actual Grads")
    return None


def class_record_problems(nh: pd.DataFrame, weeks: list[str] | None = None) -> list[str]:
    """Class rows that contradict themselves (see `class_contradiction`), one
    line each, in the words both apps show."""
    out = []
    if nh is None or nh.empty:
        return out
    idx = {w: i for i, w in enumerate(weeks)} if weeks is not None else None
    for _, r in nh.iterrows():
        why = class_contradiction(r)
        if why:
            out.append(f"**{_class_label(r, idx)}** class: {why}")
    return out


def class_date_notice(problems) -> str:
    """The sentence both apps show for `class_date_problems`; "" if none."""
    problems = list(problems or [])
    if not problems:
        return ""
    waits = any("waits on" in p for p in problems)
    other = any("waits on" not in p for p in problems)
    tail = []
    if other:
        tail.append("A class whose date cannot be used graduates after its training and "
                    "nesting weeks")
    if waits:
        tail.append("A row that waits on other cells is not in the plan until they are filled")
    return (f"**{len(problems)} Actual End Date(s) are not being used** — "
            + "; ".join(problems[:4]) + ("; …" if len(problems) > 4 else "") + ". "
            + ". ".join(tail) + ".")


def class_record_notice(problems: list[str]) -> str:
    """The one sentence both apps show above contradictory class rows."""
    return (f"**{len(problems)} class record(s) contradict themselves — Publish waits until "
            "they are reconciled** — " + "; ".join(problems[:4])
            + ("; …" if len(problems) > 4 else "")
            + ". Nothing was changed for you; such a class is left out of the washout rate.")


def class_date_problems(nh: pd.DataFrame, weeks: list[str]) -> list[str]:
    """Actual End Dates the engine is NOT using, each with why."""
    out = []
    if nh is None or nh.empty or CLASS_END_COL not in nh.columns:
        return out
    idx = {w: i for i, w in enumerate(weeks)}
    for _, r in nh.iterrows():
        v = r.get(CLASS_END_COL)
        ok, iso = parse_class_date(v)
        start = r.get("Class Start Week")
        if ok and iso is None:
            continue
        label = week_words(start) if start in idx else "no start week"
        if not ok:
            out.append(f"**{label}** class: \"{v}\" is not {CLASS_DATE_HINT}")
        elif start in idx and iso < str(start):
            out.append(f"**{label}** class: {iso} is before the class starts")
        else:                             # a good date on a row that is not a class yet
            size = class_size(r)
            missing = []
            if start not in idx:
                missing.append("a start week")
            if pd.isna(size):
                missing.append("a class size")
            if pd.isna(pd.to_numeric(r.get("Training Wks"), errors="coerce")) and \
                    pd.isna(pd.to_numeric(r.get("Coaching Wks"), errors="coerce")):
                missing.append("training or nesting weeks")
            if missing:
                out.append(f"**{label}** class: {iso} waits on {' and '.join(missing)}")
    return out


def class_date_step(prev: pd.DataFrame, edited: pd.DataFrame) -> tuple[bool, list[str]]:
    """The Streamlit class grid's half of the date entry rule (the desktop's
    is `parse_grid_value`): rewrite each typed Actual End Date as an ISO date,
    in place, and put back anything that is not a date. (changed, refusals)."""
    if CLASS_END_COL not in edited.columns:
        return False, []
    changed, bad = False, []
    vals = edited[CLASS_END_COL].astype("object").tolist()
    old = prev[CLASS_END_COL].astype("object").tolist() \
        if prev is not None and CLASS_END_COL in prev.columns and len(prev) == len(edited) else None
    for i, v in enumerate(vals):
        ok, iso = parse_class_date(v)
        if not ok:
            bad.append(f"\"{v}\" (row {i + 1}) is not {CLASS_DATE_HINT}")
            iso = None
            if old is not None:
                _ok, iso = parse_class_date(old[i])
        same = (v is None and iso is None) or (isinstance(v, str) and v == iso)
        if not same and not (iso is None and isinstance(v, float) and np.isnan(v)):
            changed = True
        vals[i] = iso
    if changed or bad:
        edited[CLASS_END_COL] = pd.Series(vals, index=edited.index, dtype="object")
    return bool(changed or bad), bad


def _float_cols(df: pd.DataFrame, keep_text) -> pd.DataFrame:
    """Force every non-text grid column to float64.

    The SECOND half of the read_json inference bug (field report 2026-08-03:
    "I can't paste AHT into the weekly inputs"). The index half was fixed in
    July; dtypes were not. `pd.read_json` infers a column's type from its
    VALUES, so a column that happens to hold only whole numbers — AHT in whole
    seconds, CPM 0 on a blank line, Seasonality all 1.0 — comes back as int64.
    Streamlit then renders an INTEGER column, and the grid refuses anything
    fractional: no 412.5 AHT, no 1.15 seasonality, and pasting a column of
    decimals fails silently.

    It bites only AFTER a publish/reload, which is every session after the
    first, and it depends on the VALUES rather than the code — which is why it
    survived so long and why it must be forced here rather than trusted."""
    for c in df.columns:
        if c in keep_text:
            continue
        if df[c].dtype != "float64":
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df


# The sidebar's fallback for every assumption it writes — kept identical to
# the defaults in make_lob / make_blank_lob and to each widget's
# `a.get(k, default)`. `replace_rescue_check` holds them in step.
# ----------------------------------------------------------------------
# Build identity (2026-12-09). Two different questions, two different answers:
#  * BUILD — "are we running the same code?" A short hash of the shared
#    modules' own text, so it needs no release step, cannot be forgotten, and
#    is the same on every PC running the same files (line endings normalized:
#    a ZIP or git checkout may rewrite them). Both apps hash the same files.
#  * MODEL_REV — "does this code READ a stored plan the same way?" A hash has
#    no order; this integer does. BUMP IT, and add a note, whenever a change
#    makes an older build compute a different figure from the same saved plan
#    (a new stored input the old code ignores, a changed rule). Never for a
#    change old plans are inert to and old code cannot be handed.
# Both are stamped on every published version and what-if (collab.BUILD_STAMP)
# so "two people see different FTE" has an answer: `build_status()`.
MODEL_REV = 5
MODEL_REV_NOTES = {
    5: "Volume Capacity counts the workload margin, and on an Erlang line it is "
       "the most contacts the staffing answers at the service level",
    4: "membership can be forecast and recorded by month (month-end counts, "
       "held for every week of that month) instead of a straight line from "
       "start to year-end",
    3: "a new-hire class can carry a Revised Class Size that replaces its "
       "original size, and an Actual End Date that sets the week it reaches "
       "production",
    2: "a line can plan on a generated seasonality curve instead of the typed "
       "column, and the Erlang service-level target stops at 99.9%",
}
_BUILD_FILES = ("engine.py", "collab.py", "sources.py", "palette.py")
_BUILD_ID: list = []


def _real_data(page: bool = True) -> str:
    """How to name the Real Data page to the planner — the same in both apps
    since the desktop gained the page (2026-12-12)."""
    return "the Real Data page" if page else "Real Data"


# ----------------------------------------------------------------------
# Display labels (2026-12-10, user: "change the label for Attrition and
# Transfers to be Productive Exits and Productive Transfers").
# The STORED names do not change — they are the keys of every saved plan,
# of the plan frame and of every check, and an older build still reads them.
# Both apps print a column or row through `display_label`, so the wording is
# one list. A new place that SHOWS one of these names must go through it.
# ----------------------------------------------------------------------
DISPLAY_LABELS = {
    "Attrition": "Productive Exits",
    "Attrition (actual)": "Productive Exits (actual)",
    "Attrition (modelled)": "Productive Exits (modelled)",
    "Attrition — PT": "Productive Exits — PT",
    "PT Attrition (actual)": "PT Productive Exits (actual)",
    "Attrition — PT (modelled)": "Productive Exits — PT (modelled)",
    "Transfers +/-": "Productive Transfers +/-",
    # A class's second stage is called NESTING on screen (user 2026-12-16);
    # the stored columns keep their names.
    "Coaching Wks": "Nesting Wks",
    "Coaching Attr %": "Nesting Attr %",
}
# Longest first, and never the RATE ("Attrition %/yr" keeps its name).
_RELABEL_RE = re.compile("|".join(
    re.escape(k) + (r"(?! %)" if k == "Attrition" else "")
    for k in sorted(DISPLAY_LABELS, key=len, reverse=True)))


def display_label(name) -> str:
    """What a stored column / plan-row name is CALLED on screen and in exports."""
    return DISPLAY_LABELS.get(name, name)


def relabel(text: str) -> str:
    """A sentence that names stored columns (a row's formula, a hint), with
    each name replaced by its display label."""
    return _RELABEL_RE.sub(lambda m: DISPLAY_LABELS[m.group(0)], text or "")


def week_words(iso_week) -> str:
    """"Feb 9" for a plan week's Monday (no %-d: Windows has none)."""
    try:
        d = date.fromisoformat(str(iso_week)[:10])
    except ValueError:
        return str(iso_week)
    return f"{d:%b} {d.day}"


# ---- week notes --------------------------------------------------------------
# A planner's note pinned to one week of one line ("outage", "class moved to
# March"). Stored in the line's assumptions as {week: text}, so it travels in
# drafts and published versions and the change log shows it. Nothing in the
# plan's arithmetic reads it. The dict is always REPLACED, never edited in
# place: baselines and undo steps hold copies of the assumptions.
WEEK_NOTES_KEY = "week_notes"
WEEK_NOTE_MAX = 300


def _clean_note(text) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return " ".join(str(text).split())[:WEEK_NOTE_MAX]


def week_notes(lob_d: dict, weeks=None) -> dict:
    """{week: note} for one line, in week order. With `weeks`, only the notes
    on those weeks (a note whose week left the plan is kept but not shown)."""
    raw = (lob_d.get("assumptions") or {}).get(WEEK_NOTES_KEY)
    if not isinstance(raw, dict):
        return {}
    notes = {str(w)[:10]: _clean_note(t) for w, t in raw.items()}
    notes = {w: t for w, t in notes.items() if t}
    if weeks is not None:
        return {str(w)[:10]: notes[str(w)[:10]] for w in weeks if str(w)[:10] in notes}
    return dict(sorted(notes.items()))


def set_week_notes(lob_d: dict, changes: dict) -> bool:
    """Set or clear notes: {week: text}; blank text removes the note. True
    when something changed."""
    a = lob_d["assumptions"]
    before = week_notes(lob_d)
    after = dict(before)
    for w, t in (changes or {}).items():
        w, t = str(w)[:10], _clean_note(t)
        if t:
            after[w] = t
        else:
            after.pop(w, None)
    if after == before:
        return False
    if after:
        a[WEEK_NOTES_KEY] = dict(sorted(after.items()))
    else:
        a.pop(WEEK_NOTES_KEY, None)      # no notes = the key absent, as before
    return True


def week_notes_view(lobs: dict, lob, weeks) -> dict:
    """The notes to show beside a plan: one line's, or every line's (each
    prefixed with its name) when `lob` is None. `by_week` = {week: text} for
    the table's week headers; `lines` = Markdown, one per note, in week order;
    `frame` = Week / Note for every plan week (the editing grid)."""
    names = [lob] if lob else list(lobs)
    weeks = [str(w)[:10] for w in weeks]
    rows = []
    for name in names:
        if name not in lobs:
            continue
        for w, t in week_notes(lobs[name], weeks).items():
            rows.append((w, name, t))
    rows.sort(key=lambda r: (weeks.index(r[0]), names.index(r[1])))
    by_week: dict = {}
    for w, name, t in rows:
        by_week.setdefault(w, []).append(t if lob else f"{name}: {t}")
    own = week_notes(lobs[lob], weeks) if lob and lob in lobs else {}
    return {
        "by_week": {w: "\n".join(v) for w, v in by_week.items()},
        "lines": [f"**{week_words(w)}** — " + (t if lob else f"{name}: {t}")
                  for w, name, t in rows],
        "count": len(rows),
        "frame": pd.DataFrame({"Week": weeks,
                               "Note": [own.get(w, "") for w in weeks]}),
    }


def build_id() -> str:
    """Seven hex characters identifying the code this process runs."""
    if not _BUILD_ID:
        import hashlib
        h = hashlib.sha1()
        here = Path(__file__).resolve().parent
        for name in _BUILD_FILES:
            try:
                h.update((here / name).read_bytes().replace(b"\r\n", b"\n"))
            except OSError:
                h.update(b"?" + name.encode())
        _BUILD_ID.append(h.hexdigest()[:7])
    return _BUILD_ID[0]


def build_stamp() -> dict:
    return {"build": build_id(), "model_rev": MODEL_REV,
            "model_notes": {str(k): v for k, v in MODEL_REV_NOTES.items()}}


collab.BUILD_STAMP = build_stamp


def build_status() -> dict:
    """{"build", "model_rev", "label", "plan", "warning"} — this session's
    build, a quiet line on which build published the year's plan, and a
    warning ("" when none) when that build reads plans in a way this one does
    not. Reads the year's pointer only (already cached per run)."""
    mine = build_id()
    out = {"build": mine, "model_rev": MODEL_REV,
           "label": f"Build {mine} · model {MODEL_REV}", "plan": "", "warning": ""}
    try:
        act = collab.read_active(_scen(), plan_year()) or {}
    except Exception:                       # noqa: BLE001
        return out
    pb, pr, ver = act.get("build"), act.get("model_rev"), act.get("version")
    unread = _S().get("_unread_active")
    if unread and _S().get("loaded_version") is None and not _S().get("sandbox"):
        out["unread"] = True
        which = f"v{unread[0]}" if unread[0] != "?" else "the published version"
        out["plan"] = f"{which} was not loaded."
        out["warning"] = (
            f"⚠️ **The published {plan_year()} plan could not be loaded** — {unread[1]}. "
            "What this window shows is NOT the published plan. Check the share is "
            "reachable, then close the app and start it again; do not type into this one.")
        return out
    dmg = _S().get("_damaged_active")
    if dmg and dmg[0] == ver:
        gone = dmg[1] == LIVE_FILE_MISSING
        out["damaged"] = True
        out["plan"] = f"v{ver} is {'missing' if gone else 'damaged'} and was not loaded."
        out["warning"] = (
            f"⚠️ **The published {plan_year()} plan (v{ver}) is "
            f"{'missing' if gone else 'damaged'} and could "
            f"not be loaded** — {dmg[1]}. What this window shows is NOT the "
            "published plan. To repair it, restore an earlier version from the "
            "version history, or take control and publish a corrected plan.")
        return out
    if not pb:
        if ver is not None:
            out["plan"] = f"v{ver} was published before builds were recorded."
        return out
    out["plan"] = (f"v{ver} was published with this build." if pb == mine else
                   f"v{ver} was published with build {pb} (model {pr}).")
    if isinstance(pr, (int, float)) and pr > MODEL_REV:
        notes = act.get("model_notes") or {}
        new = [str(notes[k]) for k in sorted(notes, key=lambda x: int(x))
               if int(k) > MODEL_REV]
        out["warning"] = (
            f"⚠️ v{ver} of the {plan_year()} plan was published with a **newer "
            f"version of this app** (build {pb}, model {int(pr)}) than this "
            f"window is running (build {mine}, model {MODEL_REV}). Figures here "
            "can differ from what the publisher sees"
            + (": since this version, " + "; ".join(new) + "." if new else ".")
            + " **Close the app and start it again** to update; do not publish "
              "from this window.")
    return out


# Seasonality has TWO curves since 2026-12-09: the `Seasonality` column the
# planner types, and SEAS_GEN_COL written by the generate tools (week-of-month
# profile, derive from history). The per-LOB assumption SEAS_SOURCE_KEY says
# which one the plan USES; every reader goes through `effective_seasonality`.
SEAS_GEN_COL = "Seasonality (generated)"
SEAS_SOURCE_KEY = "seasonality_source"
SEAS_SOURCES = ("manual", "generated")


def effective_seasonality(dem: pd.DataFrame, a: dict | None) -> pd.Series:
    """The index the plan uses, week by week (blank -> 1.0). On "generated" a
    week the generated curve leaves blank falls back to the typed value."""
    n = len(dem)
    man = (pd.to_numeric(dem["Seasonality"], errors="coerce")
           if "Seasonality" in dem.columns else pd.Series(np.nan, index=dem.index))
    if (a or {}).get(SEAS_SOURCE_KEY) == "generated" and SEAS_GEN_COL in dem.columns:
        man = pd.to_numeric(dem[SEAS_GEN_COL], errors="coerce").fillna(man)
    assert len(man) == n
    return man.fillna(1.0)


# Every NEW line staffs on Erlang C (user 2026-12-22: "All lines should be
# Erlang by default"). ASSUMPTION_DEFAULTS below stays "workload" on purpose:
# it is what a saved plan that never said which basis it used WAS computed
# with, and a saved plan is never moved silently (`use_erlang` is the switch).
NEW_LINE_BASIS = "erlang"

ASSUMPTION_DEFAULTS = {
    SEAS_SOURCE_KEY: "manual",
    "channel": "phone",
    "starting_hc_pt": 0.0, "annual_attrition_pct_pt": 0.0,
    "members_own": False, "members_start_own": 0.0, "members_end_own": 0.0,
    "lab_productivity_pct": 50.0, "workload_margin_pct": 5.0,
    "req_basis": "workload", "sl_target_pct": 80.0, "sl_threshold_sec": 40.0,
    "open_hrs_week": 60.0, "ramp_weeks": 0, "ramp_start_pct": 60.0,
    "transfer_ramp_weeks": 2, "transfer_ramp_start_pct": 75.0,
    "class_gap_weeks": 4, "class_min_size": 1, "class_max_size": 12,
    "one_class_at_a_time": False,
}


def _payload_lobs(p: dict) -> dict:
    """Parse a snapshot payload's LOB frames into the {lob: {demand, roster, nh,
    assumptions}} shape compute_plan takes, applying every legacy-column
    migration. Pure — never touches session state — so read-only consumers
    (scenario compare) share ONE migration path with plan loading."""
    _migrate_week_anchor(p)
    return _parse_lobs(p)


def _legacy_anchored(p: dict) -> bool:
    """True for a payload whose weeks start at the OLD week 1 of the year it
    claims (the week containing Jan 1) in a year where the Wednesday rule
    starts a week later."""
    try:
        y = int(p.get("plan_year", DEFAULT_PLAN_YEAR) or DEFAULT_PLAN_YEAR)
        old = _legacy_week0(y)
        if old == week_starts(1, y)[0]:
            return False
        first = next(iter((p.get("lobs") or {}).values()), None)
        if not first:
            return False
        j = json.loads(first["demand"])
        wk0 = str(j["data"][0][j["columns"].index("Week")])[:10]
        return wk0 == old.isoformat()
    except Exception:
        return False


# A blank cell MEANS something in these columns (model / forecast applies),
# so the week a migration adds must be blank there, never 0.
_BLANK_MEANS_MODEL = ("Members (actual)", "Fcst Override", "Attrition (actual)",
                      "PT Attrition (actual)")
# Columns the added week takes from the week before it. The step-change
# columns by their own rule; Members is re-spread on load anyway; Seasonality
# because a neutral 1.0 beside a low late-December week would draw a spike.
_CARRY_INTO_ADDED_WEEK = ("Members", "CPM", "Seasonality", "Seasonality (generated)",
                          "AHT (sec)",
                          "Shrinkage %", "LOA", "Supervisors", "Leads/Project")


def _shift_grid_one_week(df: pd.DataFrame) -> pd.DataFrame:
    """Drop a weekly grid's first week and add one after its last."""
    last = df.iloc[-1]
    row = {}
    for c in df.columns:
        if c == "Week":
            row[c] = (date.fromisoformat(str(last[c])[:10])
                      + timedelta(weeks=1)).isoformat()
        elif c in _CARRY_INTO_ADDED_WEEK:
            row[c] = last[c]
        elif c in _BLANK_MEANS_MODEL:
            row[c] = np.nan
        else:
            row[c] = 0.0
    return pd.concat([df.iloc[1:], pd.DataFrame([row], columns=df.columns)],
                     ignore_index=True)


def _shift_class_row(r: dict, old_week0: str, new_week0: str) -> dict | None:
    """A class that started in the dropped week, restated from the new week 1
    with one week of its pipeline already served (None: it graduated in the
    dropped week, so its people are in the new starting headcount). Same
    remaining-weeks rule as `straddling_class_rows`; attrition untouched."""
    if str(r.get("Class Start Week")) != old_week0:
        return r
    r = dict(r)
    r["Class Start Week"] = new_week0
    tr = pd.to_numeric(r.get("Training Wks"), errors="coerce")
    co = pd.to_numeric(r.get("Coaching Wks"), errors="coerce")
    if pd.isna(tr) and pd.isna(co):
        return r                      # incomplete row: nothing to restate
    tr = 0 if pd.isna(tr) else int(tr)
    co = 0 if pd.isna(co) else int(co)
    rem = tr + co - 1
    if rem < 0:
        return None
    rem_tr = max(0, tr - 1)
    r["Training Wks"], r["Coaching Wks"] = float(rem_tr), float(rem - rem_tr)
    # Stage attrition is left EXACTLY as typed: graduates are size ×
    # (1 − training%) × (1 − coaching%) whatever the week counts are, and the
    # class size here is still the size it STARTED with — so zeroing a
    # finished stage (as rollover does for a class whose size it cannot
    # restate either) would hand back the people training already lost.
    return r


def _migrate_week_anchor(p: dict) -> dict:
    """Move a plan saved under the old year boundary onto the Wednesday rule,
    IN PLACE (frames, assumptions and `members_actual`), once.

    Until 2026-12-01 week 1 was the week containing Jan 1. Now a week belongs
    to the year its Wednesday is in, so for a year whose Jan 1 is Thu–Sun the
    old first week belongs to the year before and the year gains the week
    after its old last one (2026: Dec 29 2025 leaves, Dec 28 2026 arrives).
    User decisions: the old first week is DROPPED, and the added week carries
    the plan's own held assumptions forward.

    - Starting headcount (FT and PT) becomes the END of the dropped week's
      walk, so every later week keeps the headcount it had.
    - A class that started in the dropped week restarts at the new week 1
      with one pipeline week served; `carried_classes` moves the same way or
      a later sync would read every carried class as planner-edited.
    - `members_start` is left as typed: it now describes the new first week,
      and the derived Members column is re-spread across the new weeks.

    Every reader goes through here (`_payload_lobs`, `_apply_payload`,
    `diff_payloads`, `_payload_year_mismatch`), so both sides of a change log
    or budget comparison move together and show no spurious edit. Detection
    is the frames' own first week, which the rewrite changes — idempotent."""
    if not isinstance(p, dict) or not _legacy_anchored(p):
        return p
    y = int(p.get("plan_year", DEFAULT_PLAN_YEAR) or DEFAULT_PLAN_YEAR)
    old0, new0 = _legacy_week0(y).isoformat(), week_starts(1, y)[0].isoformat()
    for name, d in _parse_lobs(p).items():
        dem, ros, nh, a = d["demand"], d["roster"], d["nh"], d["assumptions"]
        if len(dem) < 2 or str(dem["Week"].iloc[0])[:10] != old0:
            continue
        try:
            plan = compute_plan(d, closures=({}, (DEFAULT_WEEKDAY_HOURS,
                                                  DEFAULT_SATURDAY_HOURS)))
            a["starting_hc"] = float(plan["Prod HC — FT"].iloc[0])
            a["starting_hc_pt"] = float(plan["Prod HC — PT"].iloc[0])
        except Exception:
            pass                      # an uncomputable plan keeps its start
        rows = [_shift_class_row(r, old0, new0) for r in nh.to_dict("records")]
        nh = pd.DataFrame([r for r in rows if r is not None], columns=list(nh.columns))
        if isinstance(a.get("carried_classes"), list):
            kept = [_shift_class_row(r, old0, new0) for r in a["carried_classes"]
                    if isinstance(r, dict)]
            a["carried_classes"] = _stored_rows([r for r in kept if r is not None])
        if isinstance(a.get(WEEK_NOTES_KEY), dict):
            a[WEEK_NOTES_KEY] = {w: t for w, t in a[WEEK_NOTES_KEY].items()
                                 if str(w)[:10] != old0}
        raw = p["lobs"][name]
        dem = _shift_grid_one_week(dem)
        # Members is DERIVED: the app re-spreads start → year-end across the
        # plan's weeks on every run. Spread it here by the same rule, or the
        # loaded session differs from the version it was loaded from in
        # every week and each start offers "unsaved changes" nobody typed.
        own = _lob_owns_members(a)
        ms = a.get("members_start_own") if own else p.get("members_start")
        me = a.get("members_end_own") if own else p.get("members_end")
        if ms is not None and me is not None and "Members" in dem.columns:
            dem["Members"] = np.round(np.linspace(float(ms or 0.0), float(me or 0.0),
                                                  len(dem)), 0)
        raw["demand"] = dem.to_json(orient="split")
        raw["roster"] = _shift_grid_one_week(ros).to_json(orient="split")
        raw["nh"] = nh.to_json(orient="split")
        raw["assumptions"] = a
    ma = p.get("members_actual")
    if ma:
        p["members_actual"] = list(ma[1:]) + [None]
    return p


def _parse_lobs(p: dict) -> dict:
    """The body of `_payload_lobs`: parse + column migrations, no week move."""
    lobs = {}
    for lob, d in p["lobs"].items():
        dem = pd.read_json(StringIO(d["demand"]), orient="split")
        if "Seasonality" not in dem.columns:   # plan saved before seasonality existed
            dem.insert(dem.columns.get_loc("CPM") + 1, "Seasonality", 1.0)
        if "Members (actual)" not in dem.columns:   # pre-actual-members plans
            dem.insert(dem.columns.get_loc("Members") + 1, "Members (actual)", np.nan)
        _as = d["assumptions"]
        if float(_as.get("sl_target_pct") or 0) > SL_TARGET_MAX:
            _as["sl_target_pct"] = SL_TARGET_MAX      # 100% has no Erlang answer
        if "pt_hours_per_week" not in _as:
            # Seed EQUAL to full-time hours: a plan saved before this existed
            # counted part-timers as whole FTE, so that is what it must keep
            # computing until someone enters the real number.
            _as["pt_hours_per_week"] = float(_as.get("paid_hours_per_week", 40.0) or 40.0)
        if "members_own" not in _as:
            # Per-LOB membership base (2026-08-24). Every plan before it
            # shared the org series, so the flag seeds OFF — numerically
            # inert, and both sides of every changelog/budget diff migrate
            # through this same path.
            _as["members_own"] = False
            _as["members_start_own"] = 0.0
            _as["members_end_own"] = 0.0
        if "starting_hc_pt" not in _as:
            # FT/PT became typed COUNTS 2026-08-13 (`starting_hc` = full-time,
            # `starting_hc_pt` = part-time; the `ft_pct` percentage retired).
            # Split the old single headcount by the percentage the plan was
            # saved with — the planner's own number, not a guess — unrounded so
            # the total is preserved exactly. NOT numerically inert on purpose:
            # part-timers leave the attrition walk, which is the requested fix
            # ("part-time barely ever has any attrition"). ft_pct stays in the
            # dict untouched so historical changelog diffs of it remain real.
            _share = min(1.0, max(0.0, float(_as.get("ft_pct", 100.0) or 100.0) / 100))
            _tot = float(_as.get("starting_hc", 0.0) or 0.0)
            _as["starting_hc"] = _tot * _share
            _as["starting_hc_pt"] = _tot * (1 - _share)
        if "Shrinkage %" not in dem.columns:        # pre-weekly-shrinkage plans
            # Seed every week from the scalar the plan was built with, so a
            # migrated plan computes IDENTICALLY to before — the column is new,
            # the numbers are not.
            dem["Shrinkage %"] = float(d["assumptions"].get("shrinkage_pct", 32.0) or 0.0)
        if SEAS_GEN_COL not in dem.columns:    # pre-2026-12-09: nothing generated
            # LAST in the grid, deliberately: between Seasonality and Fcst
            # Override it would split a block planners paste from Excel.
            dem[SEAS_GEN_COL] = np.nan
        ros = pd.read_json(StringIO(d["roster"]), orient="split")
        for _col, _legacy in (("Supervisors", "supervisors"), ("Leads/Project", "leads")):
            if _col not in ros.columns:   # plan saved before support columns existed
                ros[_col] = float(d["assumptions"].get(_legacy, 0.0) or 0.0)
        if "Attrition (actual)" not in ros.columns:   # pre-actualized-attrition plans
            ros["Attrition (actual)"] = np.nan
        if "Mentors" not in ros.columns:              # pre-mentors plans
            ros["Mentors"] = 0.0
        if "NH Lab HC" not in ros.columns:            # pre-coaching-lab plans
            ros["NH Lab HC"] = 0.0
        # Part-time became a WALK 2026-09-04 (user: "I need part time
        # attrition so that it affects them differently for actuals ... when
        # we hire new part time people, how can I add that mid-year?").
        # Seeded inert: no hires, no recorded departures, rate 0 → the line
        # is exactly the flat count it was.
        if "PT Hires +/-" not in ros.columns:
            ros["PT Hires +/-"] = 0.0
        if "PT Attrition (actual)" not in ros.columns:
            ros["PT Attrition (actual)"] = np.nan
        if "annual_attrition_pct_pt" not in _as:
            _as["annual_attrition_pct_pt"] = 0.0
        for _col in ("Attrition (actual)", "PT Attrition (actual)"):
            # a count of leavers: a negative saved before 2026-12-10 reads as
            # its size (inline, GRID_ABS_COLS is defined further down)
            ros[_col] = pd.to_numeric(ros[_col], errors="coerce").abs()
        _nh = pd.read_json(StringIO(d["nh"]), orient="split")
        _nh = class_frame(_nh)       # columns added since the plan was saved
        # JSON round-trips rebuild indexes as Int64/object, NOT RangeIndex. On
        # a num_rows="dynamic" editor that is fatal: Streamlit shows the index
        # as a required editable column and NEVER COMMITS a typed row until it
        # is filled — the planner's new NH class stayed a client-side phantom
        # and vanished on navigation (diagnosed live 2026-07-14). Grid rows
        # are positional; the index carries nothing — normalize it at load.
        # Every assumption the sidebar writes, seeded with EXACTLY the value
        # the sidebar would write for a missing key (its own `a.get(k, default)`
        # fallback), so this is numerically inert. Without it, a version saved
        # before a setting existed differs from the same plan one render later
        # — phantom "unsaved changes" on boot, and a junk "before …" what-if on
        # every click (auditor, 2026-10-14). LAST, so the specific migrations
        # above (PT split, PT hours) win.
        for _k, _v in ASSUMPTION_DEFAULTS.items():
            d["assumptions"].setdefault(_k, _v)
        lobs[lob] = {
            "demand": _float_cols(dem.reset_index(drop=True), TEXT_GRID_COLS),
            "roster": _float_cols(ros.reset_index(drop=True), TEXT_GRID_COLS),
            "nh": class_frame(_float_cols(_nh.reset_index(drop=True), TEXT_GRID_COLS)),
            "assumptions": d["assumptions"],
        }
    return lobs


ASSUMPTION_LABELS = {
    SEAS_SOURCE_KEY: "Seasonality in use",
    "starting_hc": "Starting HC — full-time",
    "starting_hc_pt": "Starting HC — part-time",
    "channel": "Channel",
    "members_own": "Own membership base (on/off)",
    "members_start_own": "Members start (own base)",
    "members_end_own": "Members year-end (own base)",
    "annual_attrition_pct": "Attrition %/yr",
    "annual_attrition_pct_pt": "Attrition %/yr — part-time",
    # Vestigial for a migrated plan — the weekly column drives the engine —
    # but it still seeds a new plan and still drives a pre-column snapshot,
    # so a change to it is real and belongs in the audit trail.
    "shrinkage_pct": "Shrinkage % (seed)",
    "occupancy_pct": "Target occupancy %",
    "paid_hours_per_week": "Paid hours/week",
    "pt_hours_per_week": "Part-time hours/week",
    "lab_productivity_pct": "Coaching-lab productivity %",
    "workload_margin_pct": "Workload margin %",
    # Retired 2026-08-13 (split into the FT/PT counts above) but kept so
    # historical diffs of it still read as what they were.
    "ft_pct": "Full-time % (retired)",
    "req_basis": "Requirement basis",
    "sl_target_pct": "Service level target %",
    "sl_threshold_sec": "SL threshold (sec)",
    "open_hrs_week": "Open hours/week",
    "ramp_weeks": "NH ramp weeks",
    "ramp_start_pct": "NH ramp start %",
    "transfer_ramp_weeks": "Transfer ramp weeks",
    "transfer_ramp_start_pct": "Transfer ramp start %",
    "class_gap_weeks": "Hiring cadence gap (weeks)",
    "class_min_size": "Min class size",
    "class_max_size": "Max class size",
    "one_class_at_a_time": "One class at a time",
    "members_start": "Members — start",
    "members_end": "Members — year-end",
    "start_sync_year": "Start synced from (year)",
    "start_sync_version": "Start synced from (version)",
    "carried_classes": "Classes carried from the prior year",
    "supervisors": "Supervisors (legacy flat)",
    "leads": "Leads/Project (legacy flat)",
}


DIFF_COLS = ["LOB", "Area", "Field", "Week", "Was", "Now"]


def _is_blank(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    return isinstance(v, str) and not v.strip()


def _cells_equal(a, b) -> bool:
    """Blank-insensitive, float-noise-tolerant cell comparison. A JSON round
    trip can turn 5 into 5.0 and None into NaN; neither is a planner edit, and
    a change log full of those is a change log nobody reads."""
    if _is_blank(a) and _is_blank(b):
        return True
    if _is_blank(a) or _is_blank(b):
        return False
    try:
        return bool(abs(float(a) - float(b)) < 5e-7)
    except (TypeError, ValueError):
        return str(a) == str(b)


def _fmt_cell(v) -> str:
    """Display form: blank for empty, thousands-separated, no fake precision."""
    if _is_blank(v):
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(f - round(f)) < 5e-7:
        return f"{int(round(f)):,}"
    return f"{f:,.2f}"


def _diff_grid(lob: str, area: str, o: pd.DataFrame, n: pd.DataFrame) -> list[dict]:
    """Cell-level diff of two weekly grids, aligned on the Week column."""
    out = []
    keyed = ("Week" in o.columns and "Week" in n.columns
             and o["Week"].is_unique and n["Week"].is_unique)
    ow = o.set_index("Week") if keyed else o.reset_index(drop=True)
    nw = n.set_index("Week") if keyed else n.reset_index(drop=True)
    for c in nw.columns:
        if c not in ow.columns:
            out.append({"LOB": lob, "Area": area, "Field": c, "Week": "",
                        "Was": "", "Now": "(column added)"})
    for c in ow.columns:
        if c not in nw.columns:
            out.append({"LOB": lob, "Area": area, "Field": c, "Week": "",
                        "Was": "(column removed)", "Now": ""})
    shared = [c for c in nw.columns if c in ow.columns]
    for wk in nw.index:
        if wk not in ow.index:
            out.append({"LOB": lob, "Area": area, "Field": "(row)",
                        "Week": str(wk), "Was": "", "Now": "(week added)"})
            continue
        for c in shared:
            a, b = ow.at[wk, c], nw.at[wk, c]
            if not _cells_equal(a, b):
                out.append({"LOB": lob, "Area": area, "Field": c,
                            "Week": str(wk) if keyed else "",
                            "Was": _fmt_cell(a), "Now": _fmt_cell(b)})
    return out


def _diff_nh(lob: str, o: pd.DataFrame, n: pd.DataFrame) -> list[dict]:
    """New-hire classes have no stable key — they are rows a planner adds and
    deletes. Group by start week (the one thing that identifies a class to a
    human), then compare within the week and report the count difference as an
    added/removed class rather than as a wall of shifted cells."""
    out, area = [], "New-hire classes"

    def by_week(df):
        g = {}
        for _, r in df.iterrows():
            g.setdefault(str(r.get("Class Start Week", "")), []).append(r)
        return g

    og, ng = by_week(o), by_week(n)
    fields = [c for c in n.columns if c != "Class Start Week"]
    for wk in sorted(set(og) | set(ng)):
        orows, nrows = og.get(wk, []), ng.get(wk, [])
        for i in range(max(len(orows), len(nrows))):
            if i >= len(orows):
                size = _fmt_cell(class_size(nrows[i]))
                out.append({"LOB": lob, "Area": area, "Field": "Class",
                            "Week": wk, "Was": "", "Now": f"added — {size} seats"})
                continue
            if i >= len(nrows):
                size = _fmt_cell(class_size(orows[i]))
                out.append({"LOB": lob, "Area": area, "Field": "Class",
                            "Week": wk, "Was": f"removed — {size} seats", "Now": ""})
                continue
            for c in fields:
                a, b = orows[i].get(c), nrows[i].get(c)
                if not _cells_equal(a, b):
                    out.append({"LOB": lob, "Area": area, "Field": c, "Week": wk,
                                "Was": _fmt_cell(a), "Now": _fmt_cell(b)})
    return out


def _diff_assumptions(lob: str, o: dict, n: dict) -> list[dict]:
    out = []
    for k in sorted(set(o) | set(n)):
        a, b = o.get(k), n.get(k)
        if k == MEMBERS_MONTHLY_OWN:
            out += _diff_monthly(lob, "Assumptions", a, b)
            continue
        if k == WEEK_NOTES_KEY:
            was = week_notes({"assumptions": o})
            now = week_notes({"assumptions": n})
            for w in sorted(set(was) | set(now)):
                if was.get(w, "") != now.get(w, ""):
                    out.append({"LOB": lob, "Area": "Notes", "Field": "Week note",
                                "Week": w, "Was": was.get(w, ""), "Now": now.get(w, "")})
            continue
        if _cells_equal(a, b):
            continue
        out.append({"LOB": lob, "Area": "Assumptions",
                    "Field": ASSUMPTION_LABELS.get(k, k.replace("_", " ").capitalize()),
                    "Week": "", "Was": _fmt_cell(a), "Now": _fmt_cell(b)})
    return out


def diff_payloads(old: dict, new: dict) -> list[dict]:
    """Every field-level difference between two published snapshots.

    Both sides go through `_payload_lobs`, so legacy-column migrations are
    applied to BOTH before comparing — otherwise every column added since the
    older version would read as a planner edit on the day the code shipped."""
    rows: list[dict] = []
    _migrate_week_anchor(old)
    _migrate_week_anchor(new)
    for key, label in (("n_weeks", "Planning horizon (weeks)"),
                       ("plan_year", "Plan year"),
                       ("members_start", "Members — start"),
                       ("members_end", "Members — year-end")):
        if not _cells_equal(old.get(key), new.get(key)):
            rows.append({"LOB": "(plan)", "Area": "Plan", "Field": label,
                         "Week": "", "Was": _fmt_cell(old.get(key)),
                         "Now": _fmt_cell(new.get(key))})
    oa, na = old.get("members_actual") or [], new.get("members_actual") or []
    moved = sum(1 for i in range(max(len(oa), len(na)))
                if not _cells_equal(oa[i] if i < len(oa) else None,
                                    na[i] if i < len(na) else None))
    if moved:
        rows.append({"LOB": "(plan)", "Area": "Plan", "Field": "Members (actual)",
                     "Week": "", "Was": "", "Now": f"{moved} week(s) recorded/changed"})

    rows += _diff_monthly("(plan)", "Plan", old.get(MEMBERS_MONTHLY_KEY),
                          new.get(MEMBERS_MONTHLY_KEY))

    old_lobs, new_lobs = _payload_lobs(old), _payload_lobs(new)
    for lob in sorted(set(old_lobs) | set(new_lobs)):
        if lob not in old_lobs:
            rows.append({"LOB": lob, "Area": "Plan", "Field": "Line of business",
                         "Week": "", "Was": "", "Now": "added"})
            continue
        if lob not in new_lobs:
            rows.append({"LOB": lob, "Area": "Plan", "Field": "Line of business",
                         "Week": "", "Was": "removed", "Now": ""})
            continue
        o, n = old_lobs[lob], new_lobs[lob]
        rows += _diff_grid(lob, "Demand", o["demand"], n["demand"])
        rows += _diff_grid(lob, "Roster", o["roster"], n["roster"])
        rows += _diff_nh(lob, o["nh"], n["nh"])
        rows += _diff_assumptions(lob, o["assumptions"], n["assumptions"])
    return rows


# Every key that IS the plan in a payload (everything else on a snapshot is
# metadata: version, author, note…). Anything that rebuilds a plan payload from
# a snapshot copies THIS list — Restore used a hand-written list that predated
# members_actual and dropped it (audit 2026-10-14).
PLAN_PAYLOAD_KEYS = ("n_weeks", "plan_year", "members_start", "members_end",
                     "members_actual", "members_monthly", "lobs")


def _members_actual_from_lobs(lobs: dict) -> np.ndarray | None:
    """The org-wide actual-membership series as the LOB grids hold it: the
    first LOB on the org-wide base whose "Members (actual)" has any value.
    Used to HEAL a payload that lost the key while its grids kept the column
    — exactly what the pre-2026-10-14 Restore produced."""
    for d in lobs.values():
        if _lob_owns_members(d.get("assumptions") or {}):
            continue
        dem = d.get("demand")
        if dem is None or "Members (actual)" not in dem.columns:
            continue
        arr = pd.to_numeric(dem["Members (actual)"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(arr).any():
            return arr
    return None


def _set_safe(payload: dict) -> None:
    """The session now equals `payload`, which is stored safely elsewhere — a
    published version or a what-if file (immutable), or what was just
    published. Taken from the STORED copy, not from the session, and DEEP-
    copied: `_serialize_lobs` hands back the live assumptions dicts the
    sidebar writes into, so a shallow baseline silently tracked every
    assumption edit and never saw it as a change (auditor, 2026-10-14).
    `diff_payloads` is migration- and float-tolerant, so a stored snapshot
    compares equal to the session it was loaded into."""
    _S()["_safe_payload"] = copy.deepcopy(payload)
    _S()["_capture_safe"] = False


def _mark_safe() -> None:
    """Only for a fresh `init_state` scaffold, which has no stored copy: the
    baseline is captured (deep-copied) at the END of the next run, after the
    org-wide membership spread, so the untouched scaffold compares equal."""
    _S()["_capture_safe"] = True


def _rescue_unsaved(reason: str) -> bool:
    """Before a button REPLACES the working plan, save unpublished edits as a
    personal what-if named "before <reason>" (audit 2026-10-14, high #3).
    Take control always did this; Reload, Exit sandbox, a version's Sandbox,
    Load what-if and Restore did not, and the next autosave then overwrote
    the draft too. "Unpublished" = differs from the last SAFE copy (see
    `_mark_safe`); a resumed draft is not safe, because the draft file is
    overwritten by the next autosave. Clean sessions save nothing.
    Returns False only if the edits exist and could NOT be saved — the caller
    must then not replace anything."""
    try:
        cur = _serialize_lobs()
    except Exception:                       # noqa: BLE001 — can't preserve it: refuse
        return False
    base = _S().get("_safe_payload")
    try:
        clean = base is not None and not diff_payloads(base, cur)
    except Exception:                       # noqa: BLE001 — can't tell: save it
        clean = False
    if clean:
        return True
    try:
        name = f"before {reason}"
        collab.save_personal(_scen(), cur, name, _S().user)
        _S()["_rescued_whatif"] = name
        # The what-if now holds exactly this — a second click must not save it
        # again (e.g. Exit sandbox on a year with nothing published, which
        # rescues but cannot replace).
        _set_safe(cur)
        return True
    except Exception:                       # noqa: BLE001 — refuse rather than lose
        return False


_RESCUE_FAILED = ("Your unpublished changes could not be saved first, so nothing "
                  "was replaced. Check the share is reachable, or use Sandbox → "
                  "Save as personal what-if, then try again.")


STAGED_MAX_AGE_S = 15.0


def _stage_replace(kind: str, **kw) -> None:
    """A button that REPLACES the working plan does not act on the click —
    it stages the action, and `_run_staged_replace()` performs it at the END
    of the run. Streamlit delivers a pending widget edit (a number typed in
    the sidebar, a grid cell) in the SAME run as the next click, and the
    sidebar status panel runs before the assumption widgets and grids have
    copied that run's edits into the plan — so a rescue taken on the click
    missed the very edit the planner just made (auditor, 2026-10-14). At
    the end of the run every edit has landed."""
    _S()["_staged_replace"] = (kind, kw, time.monotonic(),
                                           _S().get("_run_seq", 0))


class PayloadError(ValueError):
    """A stored payload that cannot be turned into a working plan; the
    message says which part, in words a planner can act on."""


def _payload_number(v, what: str) -> float:
    """One stored number -> float; None and NaN are an intentional blank.
    Refuses rather than guesses: text that is not a number is not 0."""
    if v is None:
        return float("nan")
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise PayloadError(f"{what} is not a number ({str(v)[:30]!r})")
    try:
        return float(v)
    except (TypeError, ValueError):
        raise PayloadError(f"{what} is not a number ({str(v)[:30]!r})") from None


def _payload_year(p: dict) -> int:
    """A stored payload's plan year, read the way `prepare_payload` accepts
    it (None = the default year, "2026.0" = 2026) — a bare int() on the raw
    label raises on values the validator has already passed."""
    raw = p.get("plan_year", DEFAULT_PLAN_YEAR)
    y = _payload_number(DEFAULT_PLAN_YEAR if raw is None else raw, "its plan year")
    if not (np.isfinite(y) and float(y).is_integer() and 2000 <= y <= 2100):
        raise PayloadError(f"its plan year is not a year ({raw!r})")
    return int(y)


def prepare_payload(p: dict) -> dict:
    """EVERYTHING loading a stored payload converts, done up front and
    returned — nothing in the session is read or written. `_apply_payload`
    assigns exactly what this returns and `payload_damage` calls it too, so
    "it validated" and "it loads" cannot drift apart (final hardening
    2026-12-11: `members_actual[0] = "corrupt"` validated, was published by a
    restore, and then failed to load in every fresh session).

    Like the loader always has, it moves an old-boundary plan onto the
    Wednesday calendar IN PLACE on `p`; pass a copy to keep the original.
    Raises PayloadError naming the part that is wrong."""
    if not isinstance(p, dict):
        raise PayloadError("it is not a plan file")
    raw_n = p.get("n_weeks")
    n = _payload_number(raw_n, "its number of weeks")
    if not (np.isfinite(n) and n > 0 and float(n).is_integer()):
        raise PayloadError(f"its number of weeks is not a whole number above 0 ({raw_n!r})")
    n = int(n)
    year = _payload_year(p)
    if not isinstance(p.get("lobs"), dict):
        raise PayloadError("it holds no lines of business")
    try:
        _migrate_week_anchor(p)       # before members_actual is read below
        lobs = _parse_lobs(p)
    except PayloadError:
        raise
    except Exception as e:            # noqa: BLE001
        raise PayloadError(f"its tables cannot be read as a plan ({type(e).__name__})") from None
    ma_raw = p.get("members_actual")
    if ma_raw is None or (isinstance(ma_raw, list) and not ma_raw):
        ma = None
    elif not isinstance(ma_raw, list):
        raise PayloadError("its recorded membership is not a list of weekly values")
    else:
        ma = np.array([_payload_number(v, f"its recorded membership for week {i + 1}")
                       for i, v in enumerate(ma_raw)], dtype=float)
    ms, me = p.get("members_start"), p.get("members_end")
    if ms is not None:
        ms = _payload_number(ms, "its starting membership")
    if me is not None:
        me = _payload_number(me, "its year-end membership")
    if ma is None:
        # Heal: a payload without the series but whose grids still carry it.
        # Without this the org-wide mirror would overwrite those grids with
        # NaN on the very next run.
        ma = _members_actual_from_lobs(lobs)
    if ms is None or me is None:
        first = next(iter(lobs.values()), None)
        if first is not None:
            try:
                m = first["demand"]["Members"]
                ms, me = float(m.iloc[0]), float(m.iloc[-1])
            except Exception:         # noqa: BLE001
                raise PayloadError("its membership cannot be read from its "
                                   "weekly inputs") from None
    mm = _clean_monthly(p.get(MEMBERS_MONTHLY_KEY), "its monthly membership")
    for name, d in lobs.items():
        a = d.get("assumptions")
        if isinstance(a, dict) and a.get(MEMBERS_MONTHLY_OWN) is not None:
            a[MEMBERS_MONTHLY_OWN] = _clean_monthly(
                a.get(MEMBERS_MONTHLY_OWN), f"{name}'s monthly membership")
    return {"n_weeks": n, "plan_year": year, "members_actual": ma,
            "members_start": ms, "members_end": me, "members_monthly": mm,
            "lobs": lobs}


def _apply_payload(p: dict):
    """Load a snapshot payload into session as the working plan."""
    # Every conversion that can fail happens in `prepare_payload`, BEFORE the
    # first session value is replaced: a payload that cannot be loaded leaves
    # the working plan exactly as it was.
    prep = prepare_payload(p)
    # Not safe by default: a resumed draft or a fresh rollover lives only in
    # the draft file. Callers loading a stored version call _mark_safe().
    _S()["_safe_payload"] = None
    _S()["_capture_safe"] = False
    _S().n_weeks = prep["n_weeks"]
    _S().plan_year = prep["plan_year"]
    _S()["members_actual"] = prep["members_actual"]
    _S().members_start = prep["members_start"]
    _S().members_end = prep["members_end"]
    _S()[MEMBERS_MONTHLY_KEY] = prep["members_monthly"]
    _S().lobs = prep["lobs"]
    _purge_assumption_widgets()


def _plan_year() -> int:
    """The plan year this session is working in.

    Every pointer and lock is scoped to a year (collab.active_path /
    lock_path), so this is what all collab calls must be given. Defaults
    defensively: the draft helpers run before init_state has necessarily
    written plan_year."""
    return int(_S().get("plan_year", DEFAULT_PLAN_YEAR))


def _draft_path(year=None) -> Path:
    y = _plan_year() if year is None else int(year)
    return _scen() / "drafts" / f"{_S().user}-{y}.json"


def _resume_path(year=None) -> Path:
    """Where an OFFERED draft is parked while the planner decides. Separate
    from the live draft so autosave can keep protecting new work without
    overwriting the offer — see _startup_draft_check."""
    y = _plan_year() if year is None else int(year)
    return _scen() / "drafts" / f"{_S().user}-{y}.resume.json"


def _live_draft_path() -> Path:
    """The draft file to READ. Falls back to the pre-per-year name (no year
    suffix) for the legacy year, so the first launch after the update still
    offers a resume instead of silently abandoning someone's work."""
    # An un-answered offer outranks the live draft: it is the older, unpublished
    # work, and the live draft may since have been overwritten with the active
    # plan by an ordinary session.
    rp = _resume_path()
    if rp.exists():
        return rp
    p = _draft_path()
    if not p.exists() and _plan_year() == DEFAULT_PLAN_YEAR:
        legacy = _scen() / "drafts" / f"{_S().user}.json"
        if legacy.exists():
            return legacy
    return p


def _autosave_draft(write: bool = True):
    """Trust net for spreadsheet-minded planners: the working plan auto-saves to a
    per-user draft file on every change, so a closed browser tab never loses
    work. Runs at the end of every rerun; a failed write must never take the
    app down (share offline → planner keeps working, just unprotected).

    `write=False` does the bookkeeping (the safe-baseline capture) without
    touching the file. The desktop app passes it for a CLEAN read-only
    session, so a window that is only looking never overwrites the draft of
    the same person's editing session in the other app."""
    if "lobs" not in _S():
        return
    try:
        t0 = time.perf_counter()
        payload = _serialize_lobs()
        if _S().pop("_capture_safe", False):
            _S()["_safe_payload"] = copy.deepcopy(payload)   # see _mark_safe
        if not write:
            return
        if _S().get("_damaged_active") or _S().get("_unread_active"):
            # A blank stand-in for a plan that could not be loaded is nobody's
            # work: saving it would offer it back as "unsaved changes".
            # Only until something IS saved: after that the file follows every
            # edit, or an edit taken back would stay in it.
            base = _S().get("_safe_payload")
            if (_S().get("_draft_blob") is None and base is not None
                    and not diff_payloads(base, payload)):
                return
        blob = json.dumps(payload, sort_keys=True)
        _S()["_perf_draft_ser"] = time.perf_counter() - t0
        if _S().get("_draft_blob") == blob:
            # Unchanged — unless the background write of it FAILED. The worker
            # cannot clear `_draft_blob` (it has no session), so without this
            # a failed write was never retried and the edit stayed unprotected
            # until the planner changed something else (audit 2026-10-14 #15).
            last = collab.async_last_write(_draft_path())
            if not (last and last[1]):
                return
            _S()["_draft_dir_ready"] = False   # folder may be gone
        # mkdir once per session, not per change — exist_ok on SMB still costs
        # a round trip every autosave. The except below clears the flag, so a
        # drafts folder deleted mid-session is recreated on the next change.
        if not _S().get("_draft_dir_ready"):
            _draft_path().parent.mkdir(parents=True, exist_ok=True)
            _S()["_draft_dir_ready"] = True
        # Handed to the background writer — the rerun does NOT wait on the
        # share (2026-08-13, "still took like 15 seconds"). Latest wins;
        # _read_draft flushes first; the discard/cleanup paths cancel first.
        collab.async_write(_draft_path(), json.dumps({
            "user": _S().user,
            "build": build_id(),
            # Which front end wrote it — information for a person reading the
            # file, never a condition: either app may resume either's draft.
            "app": _S().get("_app_name", "streamlit"),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            # UTC twin, for ORDERING two drafts: the local stamp above is
            # wall-clock text and cannot be compared across PCs in different
            # time zones, or across the autumn clock change.
            "saved_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "sandbox": bool(_S().get("sandbox")),
            "base_version": _S().get("loaded_version"),
            "payload": payload,
        }))
        _S()["_draft_blob"] = blob
    except OSError:
        _S()["_draft_dir_ready"] = False


def _payload_year_mismatch(p: dict) -> int | None:
    """The year a payload's frames are actually anchored to, when that
    disagrees with the year the payload CLAIMS — None when coherent, or when
    there is nothing to judge (unjudgeable is not evidence of mislabeling).

    Why the label cannot be trusted (found 2026-08-25, via the Hiring Advisor
    "recommending 2026 classes" inside the 2027 plan): before the 2026-08-10
    year-switch fix, switching to an unpublished year kept the OLD year's
    frames on screen, and the autosave wrote them into the NEW year's draft
    file — a payload that says plan_year 2027 carrying 2026's weeks. The fix
    stopped the creation; the files written during that window survive on
    shares, and every loader trusted their label. The frames' own first week
    is the ground truth: every plan this app writes starts at week 1 of its
    year (`week_starts`: the first week whose Wednesday is in the year;
    before 2026-12-01, the week containing Jan 1)."""
    _migrate_week_anchor(p)   # a correctly labelled old-boundary plan is fine
    try:
        claimed = int(p.get("plan_year", DEFAULT_PLAN_YEAR) or DEFAULT_PLAN_YEAR)
        first = next(iter((p.get("lobs") or {}).values()), None)
        if not first:
            return None
        dem = pd.read_json(StringIO(first["demand"]), orient="split")
        wk0 = date.fromisoformat(str(dem["Week"].iloc[0]))
    except Exception:
        return None
    if wk0 == week_starts(1, claimed)[0]:
        return None
    # Which year's week 1 is this? Under the Wednesday rule it is the year
    # its Wednesday is in; under the old rule (frames written before
    # 2026-12-01 and never migrated BECAUSE their label is wrong) the year six
    # days in. A first week that is no year's week 1 (hand-edited file) is
    # not this bug class — leave it alone.
    for anchor, week0 in (((wk0 + timedelta(days=WEEK_OWNER_WEEKDAY)).year, week_starts),
                          ((wk0 + timedelta(days=6)).year,
                           lambda _n, y: [_legacy_week0(y)])):
        if anchor != claimed and wk0 == week0(1, anchor)[0]:
            return anchor
    return None


def _read_draft(src: Path) -> dict | None:
    """One reader for draft files. A missing or half-written draft must never
    take the app down — the share can vanish mid-read. Drains the background
    writer first, so a read can never race the write it is looking for.

    A draft whose plan_year label disagrees with its frames' own weeks is
    QUARANTINED — set aside as `<name>.mislabeled-<stamp>` (evidence
    preserved, same pattern as the corrupt edit.lock) and never loaded or
    offered: loading it re-creates the fixed 2026-08-10 switch bug on every
    visit, and the year's real plan is never in it (see
    _payload_year_mismatch). A draft too malformed to JUDGE still comes back
    as-is — _startup_draft_check deliberately offers those."""
    collab.async_flush()
    try:
        d = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    wrong = _payload_year_mismatch(d.get("payload") or {})
    if wrong is not None:
        claimed = (d.get("payload") or {}).get("plan_year")
        try:
            collab.async_cancel(src)   # a queued write must not resurrect it
            dest = src.with_name(
                src.name + f".mislabeled-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
            os.replace(src, dest)
            fname = dest.name
        except OSError:
            fname = src.name           # couldn't set it aside; still refuse it
        _S()["_mislabeled_draft"] = (fname, claimed, wrong)
        return None
    return d


def _purge_assumption_widgets():
    """Sidebar assumption widgets are keyed ('as_*') so their identity is
    stable across reruns — without keys, Streamlit derives widget identity
    from the default value, and a default that the widget itself updates
    means every other edit is sent under a stale identity and dropped (the
    'takes two tries' bug). The cost of stable keys: after a plan load or
    replacement the keys still hold pre-load values, so drop them and let
    the widgets re-seed from the loaded assumptions."""
    for k in list(_S().keys()):
        if isinstance(k, str) and k.startswith("as_"):
            del _S()[k]


def _available_years() -> list[int]:
    """Plan years this session can switch between.

    Every year with a published version, plus the year the working plan is on,
    plus any year this user has an auto-saved draft for. That last one matters:
    roll into 2027, don't publish yet, switch to 2026 to answer a question —
    without it 2027 would vanish from the list and the only way back to that
    work would be the resume prompt on the next boot."""
    yrs = set()
    for j in collab.changelog(_scen()):
        try:                          # a damaged header's label is not a year
            yrs.add(int(j.get("plan_year", DEFAULT_PLAN_YEAR)))
        except (TypeError, ValueError):
            pass
    yrs.add(_plan_year())
    try:
        user = _S().user
        for _n in collab.list_names(_scen() / "drafts"):
            if not (_n.startswith(f"{user}-") and _n.endswith(".json")):
                continue
            p = Path(_n)
            tail = p.stem.rsplit("-", 1)[-1]
            if tail.isdigit():
                yrs.add(int(tail))
    except OSError:
        pass
    return sorted(yrs)


# ----------------------------------------------------------------------
# Dummy-data initialization
# ----------------------------------------------------------------------
DEFAULT_PLAN_YEAR = 2026  # first year the team planned in the app


def plan_year() -> int:
    return int(_S().get("plan_year", DEFAULT_PLAN_YEAR))


WEEKS_PER_YEAR = 52  # annual Members×CPM ÷ 52 → weekly volume (fixed, not the horizon)


# The weekday that decides which month — and which YEAR — a week belongs to
# (director's rule, 2026-12-01: "wherever the Wednesday lands"). Weeks are
# still Monday–Sunday; only their ownership changed. Monday = 0.
WEEK_OWNER_WEEKDAY = 2


def week_owner_date(iso_week) -> date:
    """The day of a Monday-anchored week that decides its month and year."""
    d = iso_week if isinstance(iso_week, date) else date.fromisoformat(str(iso_week)[:10])
    return d + timedelta(days=WEEK_OWNER_WEEKDAY)


def _legacy_week0(year: int) -> date:
    """Week 1 under the rule every plan used before 2026-12-01: the Monday of
    the week containing Jan 1. Kept only to recognise and migrate those plans."""
    jan1 = date(int(year), 1, 1)
    return jan1 - timedelta(days=jan1.weekday())


def week_starts(n: int, year: int | None = None):
    # Week 1 is the first Monday-anchored week whose WEDNESDAY is in the year.
    # The week holding Jan 1 belongs to the new year only when Jan 1 is a
    # Monday, Tuesday or Wednesday; otherwise its Wednesday is in December and
    # the year starts the Monday after. Still Mondays, so plan weeks keep
    # lining up with the way sources.py buckets ACD rows.
    jan1 = date(year if year is not None else plan_year(), 1, 1)
    wd = jan1.weekday()
    anchor = (jan1 - timedelta(days=wd) if wd <= WEEK_OWNER_WEEKDAY
              else jan1 + timedelta(days=7 - wd))
    return [anchor + timedelta(weeks=i) for i in range(n)]


def make_lob(n_weeks: int, seed: int, members0: float, cpm: float,
             aht: float, hc: float) -> dict:
    """Create one LOB's input tables with slight variation per seed."""
    weeks = [w.isoformat() for w in week_starts(n_weeks)]
    rng = np.random.default_rng(seed)
    # Placeholder Members column; the real value is the org-wide member base
    # written by apply_global_members() before compute (only CPM differs per LOB).
    members_start = float(members0)
    members_end = float(round(members0 * 1.02))
    members = np.round(np.linspace(members_start, members_end, n_weeks), 0)

    demand = pd.DataFrame(
        {
            "Week": weeks,
            "Members": members,
            "Members (actual)": [np.nan] * n_weeks,   # blank = use the forecast
            # CPM = Calls Per Member (annual): weekly calls = Members × CPM ÷ 52.
            "CPM": np.round(rng.normal(cpm, cpm * 0.02, n_weeks), 2),
            # Seasonality index (1.0 = average week) reshapes the flat spread.
            "Seasonality": [1.0] * n_weeks,
            "Fcst Override": [np.nan] * n_weeks,
            "AHT (sec)": np.round(rng.normal(aht, 6, n_weeks), 0),
            "Shrinkage %": [32.0] * n_weeks,
            SEAS_GEN_COL: [np.nan] * n_weeks,         # blank until a tool writes it
        }
    )
    roster = pd.DataFrame(
        {"Week": weeks, "LOA": [0.0] * n_weeks,      # leave is in Shrinkage %
         "Mentors": [0.0] * n_weeks,
         "NH Lab HC": [0.0] * n_weeks,
         "Transfers +/-": [0.0] * n_weeks,
         "Attrition (actual)": [np.nan] * n_weeks,
         "PT Hires +/-": [0.0] * n_weeks,
         "PT Attrition (actual)": [np.nan] * n_weeks,
         "Supervisors": [float(max(1, round(hc / 15)))] * n_weeks,
         "Leads/Project": [float(max(1, round(hc / 20)))] * n_weeks}
    )
    nh = pd.DataFrame(
        {
            "Class Start Week": [weeks[2]],
            "Class Size": [max(6, round(hc * 0.12))],
            CLASS_REVISED_COL: [np.nan],
            "Training Wks": [4],
            "Coaching Wks": [2],
            "Training Attr %": [8.0],
            "Coaching Attr %": [4.0],
            CLASS_END_COL: pd.Series([None], dtype="object"),
            "Actual Grads": [np.nan],   # blank = use stage attrition
        }
    )
    assumptions = {
        "channel": "phone",
        "starting_hc": hc,          # full-time; PT is its own count below
        "starting_hc_pt": 0.0,
        "annual_attrition_pct_pt": 0.0,
        "members_own": False, "members_start_own": 0.0, "members_end_own": 0.0,
        "annual_attrition_pct": 28.0,
        "shrinkage_pct": 32.0,
        "occupancy_pct": 85.0,
        "paid_hours_per_week": 40.0,
        "pt_hours_per_week": 40.0,
        "lab_productivity_pct": 50.0,
        "workload_margin_pct": 5.0,
        SEAS_SOURCE_KEY: "manual",
        "req_basis": NEW_LINE_BASIS, "sl_target_pct": 80.0,
        "sl_threshold_sec": 40.0, "open_hrs_week": 60.0,
        "ramp_weeks": 0, "ramp_start_pct": 60.0,
        "transfer_ramp_weeks": 2, "transfer_ramp_start_pct": 75.0,
        "class_gap_weeks": 4, "class_min_size": 1, "class_max_size": 12,
        "one_class_at_a_time": False,
        "members_start": members_start,
        "members_end": members_end,
    }
    return {"demand": demand, "roster": roster, "nh": nh, "assumptions": assumptions}


def make_blank_lob(n_weeks: int, aht: float = 400.0) -> dict:
    """A real LOB scaffold: zeroed demand for the planner to fill with actual
    Members / contacts-per-member. AHT can be pre-seeded from measured data."""
    weeks = [w.isoformat() for w in week_starts(n_weeks)]
    demand = pd.DataFrame({
        "Week": weeks, "Members": [0.0] * n_weeks,
        "Members (actual)": [np.nan] * n_weeks,   # blank = use the forecast
        "CPM": [0.0] * n_weeks,
        "Seasonality": [1.0] * n_weeks,
        "Fcst Override": [np.nan] * n_weeks, "AHT (sec)": [float(aht)] * n_weeks,
        "Shrinkage %": [32.0] * n_weeks,
        SEAS_GEN_COL: [np.nan] * n_weeks,
    })
    roster = pd.DataFrame(
        {"Week": weeks, "LOA": [0.0] * n_weeks, "Mentors": [0.0] * n_weeks,
         "NH Lab HC": [0.0] * n_weeks, "Transfers +/-": [0.0] * n_weeks,
         "Attrition (actual)": [np.nan] * n_weeks,
         "PT Hires +/-": [0.0] * n_weeks,
         "PT Attrition (actual)": [np.nan] * n_weeks,
         "Supervisors": [0.0] * n_weeks, "Leads/Project": [0.0] * n_weeks})
    nh = pd.DataFrame({
        "Class Start Week": pd.Series(dtype="object"),
        "Class Size": pd.Series(dtype="float"),
        CLASS_REVISED_COL: pd.Series(dtype="float"),   # filled = replaces Class Size
        "Training Wks": pd.Series(dtype="float"),
        "Coaching Wks": pd.Series(dtype="float"), "Training Attr %": pd.Series(dtype="float"),
        "Coaching Attr %": pd.Series(dtype="float"),
        CLASS_END_COL: pd.Series(dtype="object"),   # filled = when it really ended
        "Actual Grads": pd.Series(dtype="float"),   # blank = use stage attrition
    })
    assumptions = {
        "channel": "phone",
        "starting_hc": 0.0, "starting_hc_pt": 0.0, "annual_attrition_pct_pt": 0.0,
        "members_own": False, "members_start_own": 0.0, "members_end_own": 0.0,
        "annual_attrition_pct": 28.0, "shrinkage_pct": 32.0,
        "occupancy_pct": 85.0, "paid_hours_per_week": 40.0,
        "pt_hours_per_week": 40.0, "lab_productivity_pct": 50.0,
        "workload_margin_pct": 5.0,
        SEAS_SOURCE_KEY: "manual",
        "req_basis": NEW_LINE_BASIS, "sl_target_pct": 80.0,
        "sl_threshold_sec": 40.0, "open_hrs_week": 60.0,
        "ramp_weeks": 0, "ramp_start_pct": 60.0,
        "transfer_ramp_weeks": 2, "transfer_ramp_start_pct": 75.0,
        "class_gap_weeks": 4, "class_min_size": 1, "class_max_size": 12,
        "one_class_at_a_time": False,
        "members_start": 0.0, "members_end": 0.0,
    }
    return {"demand": demand, "roster": roster, "nh": nh, "assumptions": assumptions}


# ----------------------------------------------------------------------
# The calculation engine
# ----------------------------------------------------------------------
def _nesting_by_week(nh: pd.DataFrame, weeks: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(people in nesting, the most that may be TYPED for them) per week. The
    second rounds each class up: 20.7 modelled people are typed as 21."""
    heads, typed = np.zeros(len(weeks)), np.zeros(len(weeks))
    idx = {w: i for i, w in enumerate(weeks)}
    if nh is None or nh.empty or "Class Start Week" not in nh.columns:
        return heads, typed
    for _, r in nh.iterrows():
        stg = class_stage_weeks(r, weeks, idx)
        size = class_nesting_size(r)
        if stg is None or size <= 0:
            continue
        heads[stg[1]:max(stg[1], stg[2])] += size
        typed[stg[1]:max(stg[1], stg[2])] += np.ceil(size - 1e-9)
    return heads, typed


def _lab_hc(roster: pd.DataFrame, n: int) -> np.ndarray:
    """The NH Lab HC column as numbers, one per week (0 where blank or absent)."""
    out = np.zeros(n)
    if roster is not None and "NH Lab HC" in roster.columns:
        v = pd.to_numeric(roster["NH Lab HC"], errors="coerce").fillna(0).to_numpy(dtype=float)[:n]
        out[:len(v)] = v
    return out


def _lab_overlap_weeks(roster: pd.DataFrame, nh: pd.DataFrame,
                       weeks: list[str]) -> list[str]:
    """Weeks where NH Lab HC holds more people than are in nesting, once a
    class has reached production.

    The lab column is a SEPARATE headcount that adds to Staffed FTE; the class
    adds the same people to Production HC when it graduates. Overlap is the one
    way to count a cohort twice, so it is named rather than left to be noticed.
    Judged against the classes nesting THAT week (audit 2026-12-22, F34): it
    used to name every filled week after the first graduation, so a second
    class's correct entries read as double counting and clearing them, as the
    warning said, took about 9 FTE of real capacity out of each week."""
    lab = _lab_hc(roster, len(weeks))
    if nh is None or nh.empty or not (lab > 0).any():
        return []
    landed = np.cumsum(nh_production_adds(weeks, nh)) > 0
    _heads, typed = _nesting_by_week(nh, weeks)
    return [w for w, over in zip(weeks, landed & (lab > typed + 1e-9)) if over]


def lab_overlap_note(lob: dict) -> str:
    """The warning for `_lab_overlap_weeks`, for both apps ("" = nothing to say).
    Worded softly: a cohort from last year has no row in this grid, so its lab
    weeks can be right."""
    weeks = lob["demand"]["Week"].astype(str).tolist()
    over = _lab_overlap_weeks(lob.get("roster"), lob.get("nh"), weeks)
    if not over:
        return ""
    lab = _lab_hc(lob["roster"], len(weeks))
    heads, _t = _nesting_by_week(lob["nh"], weeks)

    def named(which: list[str]) -> str:
        return (", ".join(f"week of {week_words(w)} ({lab[weeks.index(w)]:g} typed, "
                          f"{heads[weeks.index(w)]:g} in nesting)" for w in which[:4])
                + (f"; and {len(which) - 4} more" if len(which) > 4 else ""))
    # Nobody in nesting: the figure was left in. Somebody is: it is only too
    # high, and "clear" would take real people out of the plan.
    left_in = [w for w in over if heads[weeks.index(w)] <= 0]
    too_high = [w for w in over if heads[weeks.index(w)] > 0]
    said = []
    if left_in:
        said.append("**NH Lab HC is still filled after a class graduated** — " + named(left_in)
                    + ". A class is in Production HC from the week it graduates, so leaving it in "
                      "the lab column counts it twice. Clear those weeks, unless these people "
                      "belong to a class that is not in this grid.")
    if too_high:
        said.append("**NH Lab HC is higher than the people in nesting** — " + named(too_high)
                    + ". Anyone who has graduated is already in Production HC. Lower it to the "
                      "people in nesting, unless the rest belong to a class that is not in this "
                      "grid.")
    return " ".join(said)


def lab_missing_note(lob: dict) -> str:
    """A neutral note when a class is in nesting and NH Lab HC is empty: those
    people take calls, and the plan does not know it. Never filled in — how many
    are in the lab is typed. Weeks already past are left out."""
    pct = float((lob.get("assumptions") or {}).get("lab_productivity_pct", 50.0) or 0.0)
    weeks = lob["demand"]["Week"].astype(str).tolist()
    heads, _t = _nesting_by_week(lob.get("nh"), weeks)
    hit = np.flatnonzero((heads > 0) & (_lab_hc(lob.get("roster"), len(weeks)) <= 0)
                         & ~_weeks_passed(weeks))
    if pct <= 0 or not len(hit):
        return ""
    return (f"**{len(hit)} week(s) have a class in nesting and no NH Lab HC** (first: the week of "
            f"{week_words(weeks[hit[0]])}). If those new hires take calls, type them on the roster "
            f"grid: at {pct:g}% productivity that is up to {heads[hit].max() * pct / 100:.1f} FTE a "
            "week not counted in Staffed FTE.")


# ---- light notes: an input left at a value that quietly flatters the plan ----
# Audit 2026-12-22 (F31, F35, F36). Notes only: nothing is changed, nothing is
# held, and the user settled that a flat curve with closures is never an alarm.
def _flat_curve_closures(lob: dict) -> str:
    """Closure weeks still ahead whose forecast is a full week's. Volume and CPM
    normally carry last year's holidays (user 2026-12-22); a flat season curve
    with no dip typed for that week carries none."""
    d, a = lob["demand"], lob.get("assumptions") or {}
    seas = effective_seasonality(d, a).to_numpy(dtype=float)
    if not len(seas) or float(np.ptp(seas)) > 1e-6:
        return ""
    weeks = d["Week"].astype(str).tolist()
    lost = closure_hours_lost(weeks, float(a.get("open_hrs_week", 60.0) or 0.0), *_closure_context())
    if not (lost > 0).any():
        return ""

    def col(c):
        return (pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float) if c in d.columns
                else np.full(len(d), np.nan))
    cpm, members, typed = col("CPM"), col("Members"), col("Fcst Override")
    open_wk = np.flatnonzero(lost <= 0)
    hit = []
    for i in np.flatnonzero((lost > 0) & ~_weeks_passed(weeks)):
        if not (cpm[i] > 0 and members[i] > 0) or np.isfinite(typed[i]):
            continue                       # no forecast, or one typed for this very week
        beside = [cpm[j] for j in (*open_wk[open_wk < i][-1:], *open_wk[open_wk > i][:1])]
        if beside and cpm[i] < np.nanmin(beside) * 0.995:
            continue                       # the dip is in CPM
        hit.append(int(i))
    if not hit:
        return ""
    return (f"**{len(hit)} closure week(s) carry a full week's calls** (first: the week of "
            f"{week_words(weeks[hit[0]])}): this line's season curve is flat, so Required FTE does "
            "not dip while Staffed FTE loses the closed hours. If calls drop in those weeks, type "
            "or derive a season curve.")


def _classes_without_ramp(lob: dict) -> str:
    a, nh = lob.get("assumptions") or {}, lob.get("nh")
    if int(a.get("ramp_weeks", 0) or 0) > 0 or nh is None or nh.empty:
        return ""
    weeks = lob["demand"]["Week"].astype(str).tolist()
    adds = np.where(_weeks_passed(weeks), 0.0, nh_production_adds(weeks, nh))
    hit = np.flatnonzero(adds > 0)
    if not len(hit):
        return ""
    return (f"**New hires reach production with no ramp**: {adds.sum():.1f} people from the week of "
            f"{week_words(weeks[hit[0]])} count as a full FTE each from their first week. If they "
            "take time to get up to speed, set NH ramp in the assumptions.")


def _part_time_as_full(lob: dict) -> str:
    a, ros = lob.get("assumptions") or {}, lob.get("roster")
    paid = float(a.get("paid_hours_per_week", 40.0) or 0.0)
    if paid <= 0 or pt_fte_ratio(a) < 1.0:
        return ""
    # The most there will be in a week still ahead: hires in, cuts and recorded
    # exits out. The modelled exits are left out, hence "up to".
    walk = np.full(len(lob["demand"]), float(a.get("starting_hc_pt", 0.0) or 0.0))
    if ros is not None and len(ros) == len(walk):
        def col(c):
            return (pd.to_numeric(ros[c], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    if c in ros.columns else np.zeros(len(walk)))
        walk = walk + np.cumsum(col("PT Hires +/-") - np.abs(col("PT Attrition (actual)")))
    left = walk[~_weeks_passed(lob["demand"]["Week"].astype(str).tolist())]
    heads = float(left.max()) if len(left) else 0.0
    if heads <= 0:
        return ""
    return (f"**Up to {heads:g} part-time agent(s) count as a full FTE each**: Part-time hours/week is "
            f"{float(a.get('pt_hours_per_week', paid) or 0.0):g} and Paid hours/week is {paid:g}. "
            "Set their real hours in the assumptions.")


# (what finds it, how it reads beside Publish)
LINE_NOTES = ((_classes_without_ramp, "new hires reach production with no ramp"),
              (_part_time_as_full, "part-time agents count as a full FTE each"),
              (_flat_curve_closures, "closure weeks carry a full week's calls"))


def line_notes(lob: dict) -> list[str]:
    """What one line's Capacity Plan mentions under its tiles, for both apps."""
    return [t for t in (find(lob) for find, _short in LINE_NOTES) if t]


def publish_notes(lobs: dict | None = None) -> str:
    """The same points for the whole plan, one line of text beside Publish: each
    point once, with the lines it applies to. "" when there is nothing. It holds
    nothing back — `plan_input_problems` is what does."""
    lobs = _S().lobs if lobs is None else lobs
    bits = []
    for find, short in LINE_NOTES:
        names = [n for n, d in lobs.items() if find(d)]
        if names:
            bits.append(f"{short} ({', '.join(names)})")
    return ("**Worth a look before you publish** — " + "; ".join(bits) + "." if bits else "")


CLASS_STATUSES = ("Incomplete", "Cancelled", "Planned", "Training", "Nesting",
                  "Awaiting graduation confirmation", "Graduated")
CLASS_STATUS_COLUMNS = ["Class starts", "Seats", "Status", "Production week", "Graduates"]


def class_status_view(nh: pd.DataFrame, weeks: list[str], today: date | None = None,
                      budget: dict | None = None) -> dict:
    """Read-only facts about a line's classes, for both apps: {"table" (one
    row per class: where it stands today, the week it reaches production,
    its graduates), "summary" (one sentence of totals)}.

    Everything comes from the rules the plan itself uses (`class_size`,
    `class_stage_weeks`, Actual Grads over the modelled survivors) and the one
    clock. "Graduated" needs a RECORDED Actual Grads: a class whose production
    week has passed without one is "Awaiting graduation confirmation" — the
    plan is counting modelled survivors, nobody has confirmed them."""
    today = today or _today()
    idx = {w: i for i, w in enumerate(weeks)}
    w0 = date.fromisoformat(str(weeks[0])[:10]) if weeks else today

    def monday(i: int) -> date:
        return w0 + timedelta(days=7 * int(i))

    def num(v):
        x = pd.to_numeric(v, errors="coerce")
        return 0.0 if pd.isna(x) else float(x)

    rows = []
    tot = {"planned": 0.0, "effective": 0.0, "expected": 0.0, "recorded": 0.0,
           "projected": 0.0, "n": 0}
    for _, r in (nh.iterrows() if nh is not None and len(nh) else []):
        start = r.get("Class Start Week")
        if start is None or (isinstance(start, float) and pd.isna(start)) or str(start).strip() == "":
            continue                                    # the empty add-row
        raw = pd.to_numeric(r.get("Class Size"), errors="coerce")
        rev = pd.to_numeric(r.get(CLASS_REVISED_COL), errors="coerce")
        size = class_size(r)
        grads = pd.to_numeric(r.get("Actual Grads"), errors="coerce")
        stg = class_stage_weeks(r, weeks, idx)
        tot["n"] += 1
        if pd.notna(raw) and float(raw) > 0:
            tot["planned"] += float(raw)
        prod, grad_txt = "—", "—"
        if pd.notna(rev) and float(rev) == 0:
            status = "Cancelled"
        elif stg is None or pd.isna(size) or float(size) <= 0:
            status = "Incomplete"
        else:
            s0, nest, grad = stg
            tot["effective"] += float(size)
            modelled = float(size) * (1 - num(r.get("Training Attr %")) / 100) \
                * (1 - num(r.get("Coaching Attr %")) / 100)
            if pd.notna(grads):
                tot["recorded"] += float(grads)
                tot["expected"] += float(grads)
                grad_txt = f"{float(grads):g} recorded"
            else:
                tot["projected"] += modelled
                tot["expected"] += modelled
                grad_txt = f"{modelled:,.1f} modelled"
            gd = monday(grad)
            prod = f"{gd:%b} {gd.day}, {gd.year}" + (
                " — after this plan year" if grad >= len(weeks) else "")
            if today < monday(s0):
                status = "Planned"
            elif today < monday(nest):
                status = "Training"
            elif today < gd:
                status = "Nesting"
            else:
                status = "Graduated" if pd.notna(grads) else "Awaiting graduation confirmation"
        rows.append({"Class starts": week_words(start) if start in idx else str(start),
                     "Seats": (f"{float(size):g}" if pd.notna(size) else "—")
                     + (f" (was {float(raw):g})" if pd.notna(rev) and pd.notna(raw)
                        and float(rev) != float(raw) else ""),
                     "Status": status, "Production week": prod, "Graduates": grad_txt})
    table = pd.DataFrame(rows, columns=CLASS_STATUS_COLUMNS)
    if not tot["n"]:
        summary = ""
    else:
        summary = (f"**This line, classes starting in this plan year:** "
                   f"{tot['planned']:g} seats originally planned · "
                   f"**{tot['effective']:g} after revisions** · "
                   f"{tot['expected']:,.1f} expected graduates "
                   f"({tot['recorded']:g} recorded + {tot['projected']:,.1f} still modelled)")
        if budget and budget.get("has_budget"):
            d = pd.to_numeric(budget["table"].loc[budget["signed_row"]]
                              .drop(labels="Year avg", errors="ignore"), errors="coerce").dropna()
            if len(d):
                summary += (f" · {'all lines' if budget.get('complete', True) else 'budgeted lines'}"
                            f" against budget, widest month: "
                            f"**{float(d.max()):+,.1f}** in {d.idxmax()}")
        summary += "."
    return {"table": table, "summary": summary, "totals": tot}


def _incomplete_classes(nh: pd.DataFrame) -> list[str]:
    """Human-readable reasons the engine is skipping a new-hire row.

    Mirrors exactly what `nh_production_adds` skips, so the warning cannot
    claim a row counts when it does not (or vice versa)."""
    out = []
    if nh is None or nh.empty:
        return out
    for i, r in nh.iterrows():
        wk = r.get("Class Start Week")
        if wk is None or (isinstance(wk, float) and pd.isna(wk)) or str(wk).strip() == "":
            continue                      # a wholly blank row is just the add-row
        size = class_size(r)
        tr = pd.to_numeric(r.get("Training Wks"), errors="coerce")
        co = pd.to_numeric(r.get("Coaching Wks"), errors="coerce")
        why = []
        if pd.notna(pd.to_numeric(r.get(CLASS_REVISED_COL), errors="coerce")) and size == 0:
            continue                      # revised to 0: a cancelled class, on purpose
        if pd.isna(size) or float(size) <= 0:
            why.append("no class size")
        if pd.isna(tr) and pd.isna(co):
            why.append("no training/nesting weeks")
        if why:
            out.append(f"**{wk}** ({', '.join(why)})")
    return out


def nh_production_adds(weeks: list[str], nh: pd.DataFrame) -> np.ndarray:
    """Production adds per week from new-hire classes. `Actual Grads`, when
    filled, REPLACES the modelled survivor calculation for that class (same
    rule as roster `Attrition (actual)`): a class that started 10 and graduated
    7 lands 7, whatever the stage-attrition assumptions predicted."""
    adds = np.zeros(len(weeks))
    idx = {w: i for i, w in enumerate(weeks)}

    def _num(v, default=0.0):
        """A row the planner is still typing has blank cells. Coerce, don't
        crash: a half-entered class simply contributes nothing until it has a
        size. (Adding a class row and picking only its start week used to raise
        ValueError: cannot convert float NaN to integer — 2026-07-13.)"""
        x = pd.to_numeric(v, errors="coerce")
        return float(default) if pd.isna(x) else float(x)

    for _, r in nh.dropna(subset=["Class Start Week"]).iterrows():
        if r["Class Start Week"] not in idx:
            continue
        size = _num(class_size(r))        # Revised Class Size replaces the original
        if size <= 0:
            continue                      # row not filled in yet — nothing to add
        # A class with NO pipeline length entered is INCOMPLETE, not instant
        # (audit 2026-08-12). `_num` defaults blanks to 0 so a half-typed row
        # cannot crash the engine — but that made blank stage weeks mean
        # "graduates the week it starts", so the bodies landed in Production HC
        # AND Staffed FTE immediately. A planner mid-typing saw headcount jump;
        # a row pasted without stage weeks inflated staffing from its start
        # week to year end, silently. Blank is not zero here: an explicitly
        # typed 0 still means "no training stage", which is a real thing to
        # say, and is distinguishable because it is not NaN.
        _tr_raw = pd.to_numeric(r.get("Training Wks"), errors="coerce")
        _co_raw = pd.to_numeric(r.get("Coaching Wks"), errors="coerce")
        if pd.isna(_tr_raw) and pd.isna(_co_raw):
            continue                      # no pipeline entered yet — not a class
        actual = pd.to_numeric(r.get("Actual Grads"), errors="coerce")
        if pd.notna(actual):
            survived = float(actual)      # actuals replace the modelled survivors
        else:
            survived = (size
                        * (1 - _num(r.get("Training Attr %")) / 100)
                        * (1 - _num(r.get("Coaching Attr %")) / 100))
        # An Actual End Date, when typed, says when the class really reached
        # production; otherwise it is start + training + coaching weeks.
        grad_wk = class_stage_weeks(r, weeks, idx)[2]
        if 0 <= grad_wk < len(weeks):
            adds[grad_wk] += survived
    return adds


def _lob_owns_members(a: dict | None) -> bool:
    """True when this LOB runs on ITS OWN membership base (user 2026-08-24:
    "SMB has its own specific membership number") — the org-wide series and
    the org-wide actuals then never touch its frame."""
    return bool((a or {}).get("members_own"))


# ---- membership by month (2026-12-15) -------------------------------------------------
# Membership is handed to the team as MONTH-END counts — a forecast built on
# marketing's growth initiatives, and later the actual — never weekly. A month's
# figure is held for every week of that month (the week's Wednesday decides the
# month, the rule every other monthly figure in the app uses), so weekly calls
# per member divides by the count the month is expected to land on.
MEMBERS_MONTHLY_KEY = "members_monthly"          # plan level: the org-wide base
MEMBERS_MONTHLY_OWN = "members_monthly_own"      # a line with its own base (assumption)
MEMBERS_ORG = "(org)"
MEMBERS_ORG_LABEL = "Org-wide"
MEMBERS_KINDS = ("forecast", "actual")
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MEMBERS_MAX = 50_000_000.0


def _blank_monthly() -> dict:
    return {k: [None] * 12 for k in MEMBERS_KINDS}


def _clean_monthly(raw, what: str = "its monthly membership") -> dict | None:
    """A stored monthly table as {forecast: [12], actual: [12]} of float or
    None. None when there is none. Text is refused and named, never guessed."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise PayloadError(f"{what} is not a table of months")
    out = _blank_monthly()
    for kind in MEMBERS_KINDS:
        vals = raw.get(kind)
        if vals is None:
            continue
        if not isinstance(vals, (list, tuple)) or len(vals) != 12:
            raise PayloadError(f"{what} does not hold twelve {kind} months")
        for i, v in enumerate(vals):
            if v is None:
                continue
            f = _payload_number(v, f"{what} ({kind}, {MONTH_NAMES[i]})")
            if np.isinf(f):
                raise PayloadError(f"{what} ({kind}, {MONTH_NAMES[i]}) is not a count")
            out[kind][i] = None if np.isnan(f) else float(f)
    return out


def _monthly_or_none(raw) -> dict | None:
    """As the payload stores it: None when no month is filled."""
    try:
        m = _clean_monthly(raw)
    except PayloadError:
        return None
    if m is None or not any(v is not None for k in MEMBERS_KINDS for v in m[k]):
        return None
    return m


def members_monthly(base: str = MEMBERS_ORG) -> dict:
    """The monthly table of one membership base (a detached copy): the
    org-wide one, or a line's own."""
    if base == MEMBERS_ORG:
        raw = _S().get(MEMBERS_MONTHLY_KEY)
    else:
        raw = ((_S().lobs.get(base) or {}).get("assumptions") or {}).get(MEMBERS_MONTHLY_OWN)
    return _monthly_or_none(raw) or _blank_monthly()


def week_months(weeks) -> np.ndarray:
    """0..11 for each plan week: the month its Wednesday is in."""
    return np.array([week_owner_date(w).month - 1 for w in weeks], dtype=int)


def monthly_forecast_weeks(fc12, start: float, months: np.ndarray) -> np.ndarray | None:
    """Weekly forecast membership from month-end figures: each week carries
    its month's figure. A blank month carries the last month typed before it;
    months before the first one typed carry `start`. None when no month is
    typed at all (the caller keeps the start → year-end line)."""
    if fc12 is None or not any(v is not None for v in fc12):
        return None
    filled, last = [], float(start or 0.0)
    for v in fc12:
        if v is not None:
            last = float(v)
        filled.append(last)
    return np.round(np.asarray(filled, dtype=float)[months], 0)


def monthly_actual_weeks(act12, months: np.ndarray, weekly) -> np.ndarray:
    """The recorded weekly series with each month's recorded month-end count
    laid over its weeks. Weeks of a month with no monthly actual keep what
    they held."""
    out = np.asarray(weekly, dtype=float).copy()
    if act12 is not None:
        for m, v in enumerate(act12):
            if v is not None:
                out[months == m] = float(v)
    return out


def members_year_end(base: str = MEMBERS_ORG) -> float:
    """What the plan expects to end the year on: December's forecast when
    months are typed (the last one typed, carried), else the year-end figure."""
    if base == MEMBERS_ORG:
        start, end = _S().get("members_start", 0.0), _S().get("members_end", 0.0)
    else:
        a = (_S().lobs.get(base) or {}).get("assumptions") or {}
        start, end = a.get("members_start_own", 0.0), a.get("members_end_own", 0.0)
    return _year_end_of(start, end, members_monthly(base))


def _year_end_of(start, end, monthly) -> float:
    """Year-end forecast of any stored base: December's month-end figure when
    months are typed (the last one typed, carried), else the year-end figure."""
    m = _monthly_or_none(monthly) or _blank_monthly()
    w = monthly_forecast_weeks(m["forecast"], float(start or 0.0), np.array([11]))
    return float(end or 0.0) if w is None else float(w[0])


def _diff_monthly(lob: str, area: str, old, new) -> list[dict]:
    """One change-log row per month whose forecast or recorded count moved."""
    o = _monthly_or_none(old) or _blank_monthly()
    n = _monthly_or_none(new) or _blank_monthly()
    return [{"LOB": lob, "Area": area, "Field": f"Members ({kind}) — {MONTH_NAMES[i]}",
             "Week": "", "Was": _fmt_cell(o[kind][i]), "Now": _fmt_cell(n[kind][i])}
            for kind in MEMBERS_KINDS for i in range(12)
            if not _cells_equal(o[kind][i], n[kind][i])]


def apply_global_members() -> None:
    """Membership is org-wide BY DEFAULT: one series shared by every LOB, so
    per-LOB CPM is the only demand differentiator between lines of business.

    The forecast is the MONTHLY table when any month is typed (month-end
    counts, each held for its month's weeks — `monthly_forecast_weeks`), else
    the start (actual) → year-end (forecast) line it always was, so a plan
    with no monthly figures computes exactly what it did.

    A LOB can OPT OUT (`members_own`, 2026-08-24 — SMB runs on its own
    business-membership count): its Members column comes from its OWN monthly
    table or start/end, and its "Members (actual)" column is its own history —
    never mirrored in, never mirrored out.

    For sharing LOBs, "Members (actual)" is org-wide too: mirrored into every
    sharing LOB here, so the model always sees ONE membership history. A
    month's recorded count is laid over that month's weeks."""
    n = _S().n_weeks
    ms = float(_S().get("members_start", 0.0) or 0.0)
    me = float(_S().get("members_end", 0.0) or 0.0)
    actual = _S().get("members_actual")
    if actual is None or len(actual) != n:
        actual = np.full(n, np.nan)
    months = members = None
    for d in _S().lobs.values():
        dem = d["demand"]
        if len(dem) != n:
            continue
        if months is None:
            months = week_months(dem["Week"].tolist())
            org = members_monthly()
            members = monthly_forecast_weeks(org["forecast"], ms, months)
            if members is None:
                members = np.round(np.linspace(ms, me, n), 0)
            actual = monthly_actual_weeks(org["actual"], months, actual)
        a = d.get("assumptions") or {}
        if _lob_owns_members(a):
            own = _monthly_or_none(a.get(MEMBERS_MONTHLY_OWN)) or _blank_monthly()
            os_ = float(a.get("members_start_own", 0.0) or 0.0)
            w = monthly_forecast_weeks(own["forecast"], os_, months)
            dem["Members"] = (w if w is not None else np.round(np.linspace(
                os_, float(a.get("members_end_own", 0.0) or 0.0), n), 0))
            if "Members (actual)" in dem.columns and any(v is not None for v in own["actual"]):
                dem["Members (actual)"] = monthly_actual_weeks(
                    own["actual"], months,
                    pd.to_numeric(dem["Members (actual)"], errors="coerce").to_numpy(dtype=float))
            continue                       # its actuals column stays ITS OWN
        dem["Members"] = members
        dem["Members (actual)"] = actual
    _S()["members_actual"] = actual


MEMBERSHIP_HELP = (
    "Type or paste the **month-end** membership counts you are given. Each "
    "figure is used for every week of its month (a week belongs to the month "
    "its Wednesday is in). **Forecast** drives the plan; an **actual** replaces "
    "the forecast for its month and is what measured calls per member divides by.")
MEMBERSHIP_SIDE_NOTE = (
    "One org-wide member base; each LOB applies its own CPM to it. Month-end "
    "counts go on Capacity Plan → Membership. These two figures are used only "
    "where no month is typed: a straight line from start to year-end.")
MEMBERSHIP_OWN_HELP = (
    "A line appears here with its own columns when **Own membership base** is "
    "ticked in its assumptions; every other line uses Org-wide.")


def membership_bases() -> list[tuple[str, str]]:
    """(key, label): the org-wide base, then each line with its own count."""
    return [(MEMBERS_ORG, MEMBERS_ORG_LABEL)] + [
        (name, name) for name, d in _S().lobs.items()
        if _lob_owns_members(d.get("assumptions"))]


def membership_view() -> dict:
    """The Membership table both apps draw: months down, a forecast and an
    actual column per base. `columns` maps each column to (base, kind)."""
    cols, data, notes = [], {}, []
    for key, label in membership_bases():
        m = members_monthly(key)
        for kind in MEMBERS_KINDS:
            name = f"{label} — {kind}"
            cols.append((name, key, kind))
            data[name] = [np.nan if v is None else float(v) for v in m[kind]]
        if key == MEMBERS_ORG:
            start, end = _S().get("members_start", 0.0), _S().get("members_end", 0.0)
        else:
            a = _S().lobs[key]["assumptions"]
            start, end = a.get("members_start_own", 0.0), a.get("members_end_own", 0.0)
        start, end = float(start or 0.0), float(end or 0.0)
        typed = [i for i, v in enumerate(m["forecast"]) if v is not None]
        if not typed:
            notes.append(f"**{label}**: no monthly forecast yet — the plan runs a straight "
                         f"line from the start figure ({start:,.0f}) to the year-end "
                         f"figure ({end:,.0f}) in the assumptions.")
        elif len(typed) < 12:
            bits = []
            if typed[0] > 0:
                bits.append(f"the months before {MONTH_NAMES[typed[0]]} use the start "
                            f"figure ({start:,.0f})")
            if any(i not in typed for i in range(typed[0], 12)):
                bits.append("a blank month carries the last month typed before it")
            notes.append(f"**{label}**: " + "; ".join(bits) + ".")
    frame = pd.DataFrame(data, index=MONTH_NAMES, dtype=float)
    return {"frame": frame, "columns": cols, "notes": notes,
            "help": MEMBERSHIP_HELP, "own_help": MEMBERSHIP_OWN_HELP}


def parse_members_value(text) -> tuple[bool, float | None]:
    """A typed or pasted month-end count → (accepted, value). Blank clears.
    A negative, text or an impossible size is refused, never turned positive."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return True, None
    if isinstance(text, str):
        t = text.strip().replace(",", "")
        if t == "":
            return True, None
        try:
            v = float(t)
        except ValueError:
            return False, None
    else:
        try:
            v = float(text)
        except (TypeError, ValueError):
            return False, None
    if not np.isfinite(v) or v < 0 or v > MEMBERS_MAX:
        return False, None
    return True, v


def set_membership_cells(cells) -> tuple[int, int, int]:
    """[(base, kind, month 0..11, value or text)] → (changed, refused,
    replaced). The weekly series are rebuilt once. Clearing a month's actual
    also clears the weeks it had filled, so the forecast is used for them
    again. `replaced` counts weekly figures (typed on Weekly Inputs before)
    that a month's actual has just taken the place of — said, never silent."""
    changed = refused = replaced = 0
    months = None
    for base, kind, month, value in cells:
        ok, v = parse_members_value(value)
        if not ok or kind not in MEMBERS_KINDS or not (0 <= int(month) < 12):
            refused += 1
            continue
        if base == MEMBERS_ORG:
            holder, key = _S(), MEMBERS_MONTHLY_KEY
            cur = _monthly_or_none(holder.get(key)) or _blank_monthly()
        elif base in _S().lobs:
            holder, key = _S().lobs[base]["assumptions"], MEMBERS_MONTHLY_OWN
            cur = _monthly_or_none(holder.get(key)) or _blank_monthly()
        else:
            refused += 1
            continue
        if _cells_equal(cur[kind][int(month)], v):
            continue
        cur[kind][int(month)] = v
        holder[key] = cur
        changed += 1
        if kind == "actual":
            first = next(iter(_S().lobs.values()), None)
            if first is None:
                continue
            if months is None:
                months = week_months(first["demand"]["Week"].tolist())
            hit = months == int(month)
            if v is not None:
                held = (_S().get("members_actual") if base == MEMBERS_ORG else
                        pd.to_numeric(_S().lobs[base]["demand"].get("Members (actual)"),
                                      errors="coerce").to_numpy(dtype=float)
                        if "Members (actual)" in _S().lobs[base]["demand"].columns else None)
                if held is not None and len(held) == len(hit):
                    h = np.asarray(held, dtype=float)[hit]
                    replaced += int((~np.isnan(h) & (h != float(v))).sum())
                continue
            if base == MEMBERS_ORG:
                ma = _S().get("members_actual")
                if ma is not None and len(ma) == len(hit):
                    ma = np.asarray(ma, dtype=float).copy()
                    ma[hit] = np.nan
                    _S()["members_actual"] = ma
            else:
                dem = _S().lobs[base]["demand"]
                if "Members (actual)" in dem.columns and len(dem) == len(hit):
                    col = pd.to_numeric(dem["Members (actual)"], errors="coerce").to_numpy(dtype=float).copy()
                    col[hit] = np.nan
                    dem["Members (actual)"] = col
    if changed:
        apply_global_members()
    return changed, refused, replaced


def membership_refusal(refused: int, replaced: int = 0) -> str:
    """What to tell the planner after a membership edit. "" when nothing."""
    bits = []
    if refused:
        bits.append(f"{refused} cell(s) were not a count between 0 and {MEMBERS_MAX:,.0f} "
                    "and were left as they were.")
    if replaced:
        bits.append(f"The month-end actual took the place of {replaced} weekly figure(s) "
                    "typed on Weekly Inputs; clearing the month leaves those weeks blank.")
    return " ".join(bits)


MONTH_ACTUAL_WHY = "this month's actual is set on the Membership tab"


def month_actual_locked(lob_d: dict) -> np.ndarray:
    """True for each week whose month has a recorded month-end count in this
    line's membership base: the monthly figure is the one used there, so a
    weekly figure cannot be typed over it."""
    dem = lob_d["demand"]
    own = _lob_owns_members(lob_d.get("assumptions"))
    raw = ((lob_d.get("assumptions") or {}).get(MEMBERS_MONTHLY_OWN) if own
           else _S().get(MEMBERS_MONTHLY_KEY))
    m = _monthly_or_none(raw)
    if m is None or not any(v is not None for v in m["actual"]):
        return np.zeros(len(dem), dtype=bool)
    months = week_months(dem["Week"].tolist())
    return np.array([m["actual"][k] is not None for k in months], dtype=bool)


def reject_month_actuals(prev: pd.DataFrame, edited: pd.DataFrame, lob_d: dict) -> list:
    """The browser grid's half of that rule (the desktop's is in
    `apply_grid_edits`): a changed `Members (actual)` cell in a locked week is
    put back, in place. Returns `reject_step`'s shape."""
    col = "Members (actual)"
    if col not in edited.columns or col not in prev.columns or len(prev) != len(edited):
        return []
    locked = month_actual_locked(lob_d)
    if len(locked) != len(edited) or not locked.any():
        return []
    new = pd.to_numeric(edited[col], errors="coerce").to_numpy(dtype=float).copy()
    old = pd.to_numeric(prev[col], errors="coerce").to_numpy(dtype=float)
    bad = locked & ~((new == old) | (np.isnan(new) & np.isnan(old)))
    out = [(int(i), col, float(new[i]), MONTH_ACTUAL_WHY) for i in np.flatnonzero(bad)]
    if out:
        new[bad] = old[bad]
        edited[col] = new
    return out


def membership_problems(payload_or_none=None) -> list[str]:
    """Months ALREADY stored outside 0..MEMBERS_MAX (a hand-edited or damaged
    file — entry refuses them). Named, never rewritten; Publish is held."""
    if payload_or_none is None:
        tables = [(MEMBERS_ORG_LABEL, _S().get(MEMBERS_MONTHLY_KEY))] + [
            (n, (d.get("assumptions") or {}).get(MEMBERS_MONTHLY_OWN)) for n, d in _S().lobs.items()]
    else:
        tables = [(MEMBERS_ORG_LABEL, payload_or_none.get(MEMBERS_MONTHLY_KEY))] + [
            (n, ((d or {}).get("assumptions") or {}).get(MEMBERS_MONTHLY_OWN))
            for n, d in (payload_or_none.get("lobs") or {}).items()]
    out = []
    for label, raw in tables:
        m = _monthly_or_none(raw)
        if m is None:
            continue
        for kind in MEMBERS_KINDS:
            bad = [MONTH_NAMES[i] for i, v in enumerate(m[kind])
                   if v is not None and not (0 <= v <= MEMBERS_MAX)]
            if bad:
                out.append(f"{label}: monthly membership ({kind}) is below 0 or impossibly "
                           f"large in {', '.join(bad)} — correct it on the Membership tab")
    return out


def capture_members_actual(edited: pd.DataFrame) -> bool:
    """Pull the org-wide actual-membership series out of whichever LOB grid was
    edited. True when it changed (caller reruns so every LOB shows the same
    series)."""
    if "Members (actual)" not in edited.columns:
        return False
    new = pd.to_numeric(edited["Members (actual)"], errors="coerce").to_numpy(dtype=float)
    cur = _S().get("members_actual")
    if cur is not None and len(cur) == len(new) and np.array_equal(
            np.nan_to_num(cur, nan=-1.0), np.nan_to_num(new, nan=-1.0)):
        return False
    _S()["members_actual"] = new
    return True


def forward_fill_step(prev: pd.DataFrame, edited: pd.DataFrame, col: str) -> bool:
    """Step-change columns (CPM, LOA): editing a week carries the new value
    forward to every later week, until a later week is itself edited. Compares
    the edited grid to its pre-edit state, forward-fills from each changed cell
    (mutating `edited`), and returns True if anything changed (caller reruns to
    redraw the grid)."""
    if col not in edited.columns or len(prev) != len(edited):
        return False
    oc = pd.to_numeric(prev[col], errors="coerce").to_numpy(dtype=float)
    nc = pd.to_numeric(edited[col], errors="coerce").to_numpy(dtype=float)
    changed = np.where(~np.isclose(oc, nc, equal_nan=True))[0]
    if len(changed) == 0:
        return False
    filled = nc.copy()
    for i in sorted(changed):  # later edits win the tail they overlap
        filled[i:] = nc[i]
    edited[col] = filled
    return True


def week_of_month(iso_week: str) -> int:
    """Which week of its month this plan week is (1–5), by the day-of-month
    of its WEDNESDAY — the day that decides which month a week belongs to, so
    "week 1" is the first week that month owns. Days 1–7 → 1, 8–14 → 2, …"""
    return (week_owner_date(iso_week).day - 1) // 7 + 1


def wom_seasonality(weeks: list[str], uplift: dict[int, float]) -> np.ndarray:
    """Build a weekly Seasonality index from a week-of-month profile: each week
    gets 1 + uplift%/100 for its WoM position (missing positions → 1.0). The
    engine normalizes the column afterward, so these are RELATIVE lifts (a peak
    week pulls volume from the rest; the annual total is preserved)."""
    return np.array([1.0 + uplift.get(week_of_month(w), 0.0) / 100.0 for w in weeks])


def derive_seasonality_from_history(bench: pd.DataFrame | None, lob: str,
                                    weeks: list[str], min_weeks: int = 8):
    """Derive a weekly Seasonality index from ACD actual contacts.

    Each full history week's volume is bucketed by ISO week-of-year (averaging
    across years when more than one is loaded; a holiday week goes to the plan
    week with the same holiday instead) and divided by the overall mean,
    so 1.0 = an average week — the same convention as the hand-entered column.
    Plan weeks with no matching history stay 1.0 and the engine's normalization
    keeps the annual total fixed either way.

    Returns (index_array, message). index_array is None when there isn't enough
    trustworthy history. "Full week" is judged against THIS QUEUE'S normal
    operating pattern (the modal Days Covered), not a hard-coded 7: a Mon-Fri
    queue's complete weeks show Days Covered = 5, and demanding 7 rejected an
    entire real history as partial (found in production, 2026-07-13). Truncated
    boundary weeks (below the queue's norm) are still excluded."""
    if bench is None or bench.empty or "Actual Contacts" not in bench.columns:
        return None, (f"No ACD history with volume loaded — open {_real_data()} "
                      "first so actuals are available.")
    b = bench[bench["LOB"] == lob]
    full = 7
    if "Days Covered" in b.columns and not b.empty:
        dc = pd.to_numeric(b["Days Covered"], errors="coerce").dropna()
        if not dc.empty:
            full = min(int(dc.mode().max()), 7)   # the queue's normal week
        # Configured holiday closures lower the bar for their weeks — the
        # recurring holiday dip is a REAL seasonal shape worth learning.
        _exp = full - _holiday_allowance(b["Week"])
        b = b[pd.to_numeric(b["Days Covered"], errors="coerce") >= _exp]
    vol = b.groupby("Week")["Actual Contacts"].sum(min_count=1).dropna()
    vol = vol[vol > 0]
    if len(vol) < min_weeks:
        return None, (f"Only {len(vol)} full week(s) of ACD history for "
                      f"**{lob}** (full = {full} operating day(s)/week for this "
                      f"queue) — need at least {min_weeks} to derive a curve "
                      "worth trusting. Export more history and reload.")
    def iso(w) -> int:
        return date.fromisoformat(str(w)).isocalendar()[1]

    # HOLIDAYS MOVE (audit 2026-12-22). Matching by ISO week alone put 2026's
    # Labor Day, Thanksgiving and Christmas dips into 2027 one week late. So a
    # week holding a closure is taken OUT of the week-by-week curve and lined
    # up with the plan week holding the same holiday: the closure date nearest
    # to it a whole number of years away, within a week.
    closures = _closure_context()[0]
    plan_cl = _closure_days_by_week(weeks, closures)
    hist_cl = _closure_days_by_week([str(w) for w in vol.index], closures)
    level = vol.groupby(vol.index.map(iso)).mean().mean()
    normal = vol[[str(w) not in hist_cl for w in vol.index]]
    by_week = (normal.groupby(normal.index.map(iso)).mean() / level).to_dict()
    seen = {iso(w) for w in vol.index}

    def ordinary(w):
        """The index of a week with no holiday in it; None = no history."""
        i = iso(w)
        if i in by_week:
            return by_week[i]
        if i not in seen:
            return None
        # All its history is holiday weeks: read across from its neighbours.
        near = []
        for step in (-1, 1):
            for k in range(1, 5):
                j = (i - 1 + step * k) % 52 + 1
                if j in by_week:
                    near.append(by_week[j])
                    break
        return float(np.mean(near)) if near else None

    out, matched, lined, unmatched, used = [], 0, 0, [], set()
    for w in weeks:
        v = None
        if w in plan_cl:
            hits = set()
            for day in plan_cl[w]:
                for hw, days in hist_cl.items():
                    if any(_same_holiday(day, h) for h in days):
                        hits.add(hw)
            if hits:
                v = float(np.mean([vol[h] for h in vol.index if str(h) in hits]) / level)
                used |= hits
                lined += 1
            else:
                unmatched.append(plan_cl[w][0])
        if v is None:
            v = ordinary(w)
        matched += v is not None
        out.append(1.0 if v is None else v)
    msg = (f"Derived from **{len(vol)}** full history week(s) "
           f"(full = {full} operating day(s)/week for this queue) — matched "
           f"**{matched}/{len(weeks)}** plan weeks by week-of-year "
           "(unmatched weeks stay 1.0).")
    words = lambda ds: (", ".join(week_words(x.isoformat()) for x in sorted(ds)[:4])
                        + (f" and {len(ds) - 4} more" if len(ds) > 4 else ""))
    if lined:
        msg += (f" **{lined}** holiday week(s) were lined up by the holiday's date, "
                "not its week number.")
    left = [hist_cl[h][0] for h in hist_cl if h not in used]
    if left and not plan_cl:
        yr = week_owner_date(weeks[len(weeks) // 2]).year
        msg += (f" ⚠️ **No closure dates are saved for {yr}**, so the holiday weeks in the "
                f"history ({words(left)}) were left out of the curve. Add {yr}'s dates under "
                f"the holiday closures on {_real_data()}, then derive again.")
    elif left:
        msg += (f" ⚠️ Holiday weeks in the history with no matching closure date in this "
                f"plan were left out of the curve: {words(left)}.")
    if unmatched:
        msg += (f" ⚠️ No history for the holiday week(s) of {words(unmatched)} — they are "
                "shaped as ordinary weeks. Set those by hand.")
    return np.array(out, dtype=float).round(3), msg


def _closure_days_by_week(weeks, closures: dict) -> dict[str, list[date]]:
    """{week: [closure dates in it]} for the weeks given. Sundays are left
    out — the center is never open, so nothing dips."""
    want, out = {str(w) for w in weeks}, {}
    for raw in closures or {}:
        try:
            d = date.fromisoformat(str(raw))
        except ValueError:
            continue
        monday = (d - timedelta(days=d.weekday())).isoformat()
        if d.weekday() < 6 and monday in want:
            out.setdefault(monday, []).append(d)
    return {w: sorted(ds) for w, ds in out.items()}


def _same_holiday(a: date, b: date) -> bool:
    """The same holiday in two years: close together once the whole years
    between them are taken off. "Last Monday of May" moves by up to six days.
    Around the year end only FIXED dates close a center, and those move by two
    or three days at most (observed) — while Christmas and New Year's are six
    or seven apart, so there the limit is three."""
    near_year_end = any((d.month, d.day) >= (12, 20) or (d.month, d.day) <= (1, 5)
                        for d in (a, b))
    for y in (a.year - 1, a.year, a.year + 1):
        shifted = b.replace(year=y, day=min(b.day, 28) if b.month == 2 else b.day)
        if abs((a - shifted).days) <= (3 if near_year_end else 6):
            return True
    return False


# Erlang C always leaves SOME chance of waiting past the threshold, so 100%
# has no finite answer; floating point rounded the service level to 1.0 and
# returned one anyway (32 agents for 60 calls/h at 300 s — audit 2026-12-09).
# The supported ceiling, enforced in the solver, the plan and both inputs.
SL_TARGET_MAX = 99.9


@functools.lru_cache(maxsize=8192)
def erlang_c_agents(calls_per_hr: float, aht_sec: float, sl_target_pct: float,
                    threshold_sec: float, max_occ_pct: float | None = None) -> int:
    """Minimum concurrent agents to answer `sl_target_pct`% of calls within
    `threshold_sec`, via Erlang C (no abandonment). `max_occ_pct` additionally
    caps agent occupancy (a/s) — the planner's occupancy assumption acts as a
    floor on staffing, not a divisor, because Erlang already prices the idle
    time needed to hit the SL. Iterative Erlang B keeps it numerically stable
    at any traffic volume (no factorials).

    Perf (2026-10-28): B(s) is carried forward from B(s-1) — one recursion
    step per extra agent instead of recomputing from k=1 every time, which was
    O(s²) per interval. Same float operations in the same order, so the
    answer is bit-identical (20k random inputs, 0 mismatches); ~19× faster.
    Memoized per run: the same interval inputs recur across weeks and LOBs."""
    a = calls_per_hr * aht_sec / 3600.0          # offered load in erlangs
    if a <= 0 or aht_sec <= 0:
        return 0
    sl_target_pct = min(float(sl_target_pct), SL_TARGET_MAX)
    s = max(1, int(np.ceil(a)))
    b = 1.0                                       # Erlang B, recursively
    for k in range(1, s + 1):
        b = a * b / (k + a * b)
    while True:
        if s > a:
            pw = b / (1 - (a / s) * (1 - b))      # Erlang C: P(wait > 0)
            sl = 1 - pw * np.exp(-(s - a) * threshold_sec / aht_sec)
        else:
            sl = 0.0                              # unstable queue: SL 0
        if sl >= sl_target_pct / 100 and (
                max_occ_pct is None or s == 0 or a / s <= max_occ_pct / 100):
            return s
        s += 1
        b = a * b / (s + a * b)                   # B(s) from B(s-1)


@functools.lru_cache(maxsize=8192)
def erlang_c_capacity(agents: int, aht_sec: float, sl_target_pct: float,
                      threshold_sec: float, max_occ_pct: float | None = None) -> float:
    """The most calls per hour `agents` can take and still meet the service
    level and the occupancy cap — `erlang_c_agents` read the other way round,
    so a forecast at or under this needs no more than `agents`."""
    s = int(agents)
    if s <= 0 or aht_sec <= 0:
        return 0.0
    target = min(float(sl_target_pct), SL_TARGET_MAX) / 100
    lo, hi = 0.0, float(s)
    if max_occ_pct is not None:
        hi = min(hi, s * float(max_occ_pct) / 100)

    def ok(a: float) -> bool:
        if a >= s:
            return False
        b = 1.0
        for k in range(1, s + 1):
            b = a * b / (k + a * b)
        pw = b / (1 - (a / s) * (1 - b))
        return 1 - pw * np.exp(-(s - a) * threshold_sec / aht_sec) >= target

    if ok(hi):
        return hi * 3600.0 / aht_sec
    for _ in range(34):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo * 3600.0 / aht_sec


def _weekly_assumption(d: pd.DataFrame, col: str, scalar, n: int) -> np.ndarray:
    """A per-week assumption column, falling back to the scalar assumption.

    Blank cells fall back too, not to zero: a planner clearing one cell means
    "unchanged", and a 0% shrinkage would silently understate Required FTE for
    that week — the one direction a staffing model must never guess in."""
    if col not in d.columns:
        return np.full(n, float(scalar))
    v = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isnan(v), float(scalar), v)


def compute_plan(lob_data: dict, closures=None, today: date | None = None) -> pd.DataFrame:
    """`closures` = (closure dict, hours pattern) — see `closure_hours_lost`.
    None → the session's configured closures (none in bare mode).
    `today` = work the plan out as it read on that day (None → the app's clock):
    an approved budget has no departures recorded, so every week that passes
    would otherwise count as nobody leaving and its staffing would creep up."""
    d = lob_data["demand"].copy()
    roster, nh, a = lob_data["roster"], lob_data["nh"], lob_data["assumptions"]
    weeks = d["Week"].tolist()
    n = len(weeks)
    _cl, _pat = closures if closures is not None else _closure_context()

    # CPM = Calls Per Member per year. Annual contacts = Members × CPM, so the
    # flat weekly base is Members × CPM ÷ 52. (Blank LOB has CPM=0 → base 0.)
    # Members: the org-wide forecast spread, but a filled "Members (actual)" cell
    # REPLACES it for that week (same rule as Attrition (actual) / Actual Grads),
    # so past weeks hindcast against the membership you really had — which is what
    # makes measured CPM, and next year's CPM trend, honest.
    members = pd.to_numeric(d["Members"], errors="coerce")
    if "Members (actual)" in d.columns:
        m_act = pd.to_numeric(d["Members (actual)"], errors="coerce")
        members = m_act.where(m_act.notna(), members)
    cpm = pd.to_numeric(d["CPM"], errors="coerce")
    base = pd.Series(
        np.where(cpm > 0, members * cpm / WEEKS_PER_YEAR, 0.0), index=d.index)

    # Seasonality index reshapes the flat spread WITHOUT changing the annual
    # total: scale the indices by k so Σ(base × index) == Σ(base). A peak week
    # thus pulls volume from the rest of the year rather than inflating it.
    # (All-1.0 → k=1 → no change; missing column → treated as 1.0 for old plans.)
    seas = effective_seasonality(d, a).clip(lower=0)
    weighted = float((base * seas).sum())
    if weighted <= 0 < float(base.sum()):
        # A curve with NO usable weight (every demand week 0) cannot be
        # normalized: base × 0 erased the whole year's modelled demand while
        # the page said the annual total was unchanged (audit 2026-12-09). A
        # zero in individual weeks stays valid; a curve that is zero wherever
        # there is demand falls back to the neutral 1.0, and
        # `seasonality_unusable` makes both apps say so.
        seas = pd.Series(1.0, index=d.index)
        weighted = float(base.sum())
    k = float(base.sum()) / weighted if weighted > 0 else 1.0
    model_fcst = base * seas * k
    forecast = d["Fcst Override"].fillna(model_fcst)
    workload_hrs = forecast * d["AHT (sec)"] / 3600 * (1 + a["workload_margin_pct"] / 100)

    # Shrinkage is PER WEEK (user 2026-08-11: "we keep the previous weeks with
    # the old numbers and update future weeks with the new numbers" — a step
    # change held until revised, exactly like CPM and AHT). The scalar
    # assumption remains the seed and the fallback for plans saved before the
    # column existed.
    #
    # Why not just average it: shrinkage sits in the DENOMINATOR, so Required
    # FTE is convex in it and an average always understates slightly (~0.1% at
    # a realistic spread — ignorable). The real cost is per WEEK. Modelled
    # against a 32/35.5/38% trended year, a single average was within 0.11% on
    # the annual figure but individual weeks landed between -10.6 and +12.8
    # FTE out — so the heatmap and the worst-week verdict, which are the whole
    # point of the page, pointed at the wrong weeks.
    shr_arr = _weekly_assumption(d, "Shrinkage %", a["shrinkage_pct"], n)
    prod_hrs_per_fte_arr = (
        a["paid_hours_per_week"] * (1 - shr_arr / 100) * (a["occupancy_pct"] / 100))
    # A 100% shrinkage entry would divide by zero; treat it as "no productive
    # time" and let Required FTE go NaN rather than infinite.
    workload_req = workload_hrs / np.where(prod_hrs_per_fte_arr > 0,
                                           prod_hrs_per_fte_arr, np.nan)
    # The displayed "Available Hrs/FTE" row follows the same weekly series.
    prod_hrs_per_fte = prod_hrs_per_fte_arr

    # Erlang C basis: concurrent agents to hit the SL target during open hours,
    # converted to on-roll FTE. Occupancy is NOT re-applied as a divisor here —
    # Erlang's s already includes the idle time the SL demands; the occupancy
    # assumption only caps a/s. Margin is applied to volume, as in workload.
    open_hrs = float(a.get("open_hrs_week", 60.0))
    # Holiday closures (2026-09-08): a closed day takes its normal open hours
    # out of the week — Erlang spreads the volume over what is left, and the
    # same hours come out of Staffed FTE below. Required on the workload basis
    # is untouched: the demand side already dips in a holiday week.
    closed_hrs = closure_hours_lost(weeks, open_hrs, _cl, _pat)
    open_wk = np.maximum(open_hrs - closed_hrs, 0.0)
    sl_t = min(float(a.get("sl_target_pct", 80.0)), SL_TARGET_MAX)
    sl_sec = float(a.get("sl_threshold_sec", 40.0))
    seat_hrs_arr = a["paid_hours_per_week"] * (1 - shr_arr / 100)
    aht_arr = pd.to_numeric(d["AHT (sec)"], errors="coerce").fillna(0).to_numpy()
    fcst_arr = pd.to_numeric(forecast, errors="coerce").fillna(0).to_numpy()
    erlang_req = np.zeros(n)
    if open_hrs > 0:
        for i in range(n):
            if seat_hrs_arr[i] <= 0:
                erlang_req[i] = np.nan
                continue
            if open_wk[i] <= 0:          # closed every day it would have run
                erlang_req[i] = 0.0
                continue
            cph = fcst_arr[i] * (1 + a["workload_margin_pct"] / 100) / open_wk[i]
            agents = erlang_c_agents(cph, aht_arr[i], sl_t, sl_sec,
                                     max_occ_pct=a["occupancy_pct"])
            erlang_req[i] = agents * open_wk[i] / seat_hrs_arr[i]

    required_fte = (pd.Series(erlang_req, index=d.index)
                    if a.get("req_basis", "workload") == "erlang" else workload_req)

    wk_attr_rate = a["annual_attrition_pct"] / 100 / 52
    adds = nh_production_adds(weeks, nh)
    # Actualized attrition: a filled "Attrition (actual)" cell REPLACES the
    # modeled rate for that week (user decision 2026-07-12) — past weeks become
    # truth, future weeks stay forecast, and the walk self-corrects. Blank/NaN
    # in a FUTURE week = use the rate. Does NOT forward-fill: departures are
    # one-time events.
    # A blank week that has fully ELAPSED means nobody left (0, user decision
    # 2026-07-14): real weeks lose 0 or 1-2 people, never the modelled 0.54
    # average, so once departures are recorded as they happen the walk is an
    # actual headcount ledger. The weekly checklist counts these assumed-zero
    # weeks (a recording lapse must be visible, never a silent guess), and
    # measured_attrition_pct deliberately ignores them — entered weeks only —
    # so Adopt can't learn a falsely low rate from missing data.
    attr_actual = (pd.to_numeric(roster["Attrition (actual)"], errors="coerce")
                   .to_numpy(dtype=float)
                   if "Attrition (actual)" in roster.columns
                   else np.full(n, np.nan))
    attr_actual = np.abs(attr_actual)      # a count of leavers, never negative
    attr_actual = np.where(_weeks_passed(weeks, today) & np.isnan(attr_actual),
                           0.0, attr_actual)
    # Roster columns are planner-typed: a cell left blank is "none", not
    # "unknown". Transfers has always been coerced this way; LOA and the walk's
    # own transfer read were not, so ONE blank LOA cell produced a NaN week in
    # Staffed FTE (field report 2026-07-30). Same rule as the half-typed
    # new-hire rows: never read a grid cell raw.
    loa_arr = pd.to_numeric(roster["LOA"], errors="coerce").fillna(0).to_numpy(dtype=float)
    xfer_arr = pd.to_numeric(roster["Transfers +/-"], errors="coerce") \
                 .fillna(0).to_numpy(dtype=float)
    # Mentors: agents on roll but off the phones coaching new-hire classes.
    # Learning & Development says how many they are taking; the planner types
    # that number. Deliberately NOT derived from the NH grid — how many mentors
    # a class needs is L&D's call, varies by class, and modelling it from class
    # size would replace a measured input with a guess (backlog 2026-07-31).
    ment_arr = (pd.to_numeric(roster["Mentors"], errors="coerce").fillna(0)
                  .to_numpy(dtype=float)
                if "Mentors" in roster.columns else np.zeros(n))
    # The walk is FULL-TIME ONLY (user 2026-08-13: "part-time barely ever has
    # any attrition"). `starting_hc` is the FT count and `starting_hc_pt` the
    # PT count — typed COUNTS, not a percentage split; the old `ft_pct` model
    # attrited part-timers with everyone else and put drift into Staffed FTE.
    # Transfers and graduating classes are full-time hires, so they land in
    # the FT walk too; part-time rides flat until the planner changes it.
    hc_ft = np.zeros(n)
    attrition = np.zeros(n)
    # The MODELLED figure for every week — rate × start-of-week FT — kept even
    # where a recorded actual replaced it in the walk (2026-09-16, user: "where
    # can I see actual attrition trend vs projected"). It runs on the REAL
    # walk's base, so cumulative actual − cumulative modelled is rate error
    # alone, not headcount drift compounding on top of it.
    attrition_model = np.zeros(n)
    prev = float(a["starting_hc"] or 0)
    for i in range(n):
        attrition_model[i] = prev * wk_attr_rate
        attrition[i] = (float(attr_actual[i]) if not np.isnan(attr_actual[i])
                        else attrition_model[i])
        prev = prev - attrition[i] + xfer_arr[i] + adds[i]
        hc_ft[i] = prev
    # Part-time is its OWN walk since 2026-09-04 (user: "I need part time
    # attrition so that it affects them differently for actuals" and "when we
    # hire new part time people ... I can't adjust the starting headcount if
    # it's in the middle of the year"). Same shape as the FT walk, separately
    # parameterised: its own rate (`annual_attrition_pct_pt`, default 0 — the
    # 08-13 finding that part-time barely attrites still holds as the
    # DEFAULT, it is just no longer hard-wired), its own recorded departures
    # (`PT Attrition (actual)`, replaces the modelled figure that week; blank
    # elapsed week = 0, like the FT rule), and `PT Hires +/-` for mid-year
    # adds or reductions (a bounded event that lands in its week — no fill).
    # Classes and transfers still land in FT: they are full-time hires.
    wk_attr_rate_pt = float(a.get("annual_attrition_pct_pt", 0.0) or 0.0) / 100 / 52
    pt_actual = (pd.to_numeric(roster["PT Attrition (actual)"], errors="coerce")
                 .to_numpy(dtype=float)
                 if "PT Attrition (actual)" in roster.columns else np.full(n, np.nan))
    pt_actual = np.abs(pt_actual)
    pt_actual = np.where(_weeks_passed(weeks, today) & np.isnan(pt_actual), 0.0, pt_actual)
    pt_hires = (pd.to_numeric(roster["PT Hires +/-"], errors="coerce").fillna(0)
                .to_numpy(dtype=float)
                if "PT Hires +/-" in roster.columns else np.zeros(n))
    pt_hc = np.zeros(n)
    attrition_pt = np.zeros(n)
    attrition_pt_model = np.zeros(n)
    prev_pt = float(a.get("starting_hc_pt", 0.0) or 0.0)
    for i in range(n):
        attrition_pt_model[i] = prev_pt * wk_attr_rate_pt
        attrition_pt[i] = (float(pt_actual[i]) if not np.isnan(pt_actual[i])
                           else attrition_pt_model[i])
        prev_pt = prev_pt - attrition_pt[i] + pt_hires[i]
        pt_hc[i] = prev_pt
    hc = hc_ft + pt_hc

    # NH ramp: grads count as bodies (hc, attrition) but deliver partial FTE
    # for their first ramp_weeks in production — linear from ramp_start_pct to
    # 100%. Cohorts decay at the weekly attrition rate while ramping so the
    # discount tracks survivors, not the original class size. ramp_weeks=0 → off.
    ramp_w = int(a.get("ramp_weeks", 0) or 0)
    ramp_start = float(a.get("ramp_start_pct", 60.0))
    ramp_discount = np.zeros(n)

    def _ramp_cohort(j: int, size: float, weeks_to_full: int, start_pct: float):
        for k in range(min(weeks_to_full, n - j)):
            prod = (start_pct + (100 - start_pct) * k / weeks_to_full) / 100
            surviving = size * (1 - wk_attr_rate) ** k
            ramp_discount[j + k] += surviving * (1 - prod)

    if ramp_w > 0:
        for j in range(n):                       # NH cohort graduating week j
            if adds[j] > 0:
                _ramp_cohort(j, adds[j], ramp_w, ramp_start)

    # Transfer ramp (interims): agents arriving on a line they don't know
    # deliver partial FTE briefly. Only FRESH inflows ramp — an inflow that
    # reverses this LOB's own earlier outflow is a returning agent coming
    # home at full weight (the interim round-trip on the donor side).
    t_ramp_w = int(a.get("transfer_ramp_weeks", 2) or 0)
    t_start = float(a.get("transfer_ramp_start_pct", 75.0))
    if t_ramp_w > 0:
        tr_arr = xfer_arr
        out_bal = 0.0
        for j in range(n):
            if tr_arr[j] < 0:
                out_bal += -tr_arr[j]
            elif tr_arr[j] > 0:
                fresh = tr_arr[j] - min(tr_arr[j], out_bal)
                out_bal -= min(tr_arr[j], out_bal)
                if fresh > 0:
                    _ramp_cohort(j, fresh, t_ramp_w, t_start)

    # Mentors are bodies on roll (they stay in Production HC and keep attriting)
    # but deliver no phone capacity while they mentor — same shape as LOA.
    # Part-time heads deliver less than an FTE (user confirmed 2026-08-12 that
    # starting headcount is PEOPLE, not FTE). Since 2026-08-13 the split is
    # typed COUNTS, not a percentage: `starting_hc_pt` part-timers sit outside
    # the attrition walk and each contributes pt-hours ÷ paid-hours of an FTE.
    # LOA and Mentors come out of the FULL-TIME line — mentors are experienced
    # agents by definition, and a percentage allocation of leave against a
    # non-attriting flat PT count would be precision the inputs don't have.
    #
    # Ratio is CLAMPED at 1.0. The migration seeds pt hours equal to full-time
    # so existing plans are unchanged, and a later cut to `paid_hours_per_week`
    # must not leave part-timers worth MORE than a full-timer.
    _pt_ratio = pt_fte_ratio(a)
    _available = hc - loa_arr - ment_arr
    pt_discount = pt_hc * (1 - _pt_ratio)

    # Coaching-lab new hires TAKE CALLS at partial productivity (user
    # 2026-08-13). Until now trainees were invisible until graduation, so the
    # coaching weeks understated capacity — the opposite direction from every
    # other correction here, and worth saying so.
    #
    # A TYPED weekly headcount rather than something derived from the class
    # grid, and that is the point: it also represents cohorts that started
    # LAST year and are still in the lab in January. Those classes are not in
    # this year's grid at all, so nothing derived could see them, and the user
    # reports exactly that bleed-in wrecking early-year reconciliation.
    #
    # Deliberately NOT in Production HC: the class adds those people on its
    # graduation week, and counting them here as well would double them. It IS
    # in Overall HC, because the org is paying them — and the supervisor and
    # lead ratios divide by the walking agent count, not Overall HC, so those
    # rows are untouched.
    lab_arr = (pd.to_numeric(roster["NH Lab HC"], errors="coerce").fillna(0)
                 .to_numpy(dtype=float)
               if "NH Lab HC" in roster.columns else np.zeros(n))
    lab_pct = float(a.get("lab_productivity_pct", 50.0) or 0.0) / 100
    lab_fte = lab_arr * lab_pct
    staffed_open = _available - pt_discount - ramp_discount + lab_fte
    # Closure Discount (user 2026-09-08): everything productive that week
    # loses the same share of its hours as the center did — Thanksgiving week
    # on a 64-hour queue is 52/64 of a normal week. A SUPPLY fact, not a
    # shrinkage assumption: shrinkage sits in the Required denominator and
    # forward-fills, both wrong for a one-week closure.
    closure_share = (closed_hrs / open_hrs) if open_hrs > 0 else np.zeros(n)
    closure_discount = staffed_open * np.clip(closure_share, 0.0, 1.0)
    staffed = staffed_open - closure_discount
    net = staffed - required_fte
    # A cleared AHT (0) is a legitimate state — it is what a fresh rollover
    # leaves behind — so guard the division rather than emitting NaN and a
    # RuntimeWarning into the planner's console on every rerun.
    _aht_v = pd.to_numeric(d["AHT (sec)"], errors="coerce").to_numpy(dtype=float)
    # The forecast this staffing could carry — the same rules as Required FTE,
    # read backwards, so capacity below the forecast and a negative Net FTE are
    # the same statement (audit 2026-12-22: the margin was missing, and an
    # Erlang line showed the workload figure, so a short week read as covered).
    _margin = 1 + a["workload_margin_pct"] / 100
    if a.get("req_basis", "workload") == "erlang":
        capacity_calls = np.full(n, np.nan)
        _st = np.asarray(staffed, dtype=float)
        for i in range(n):
            if not _aht_v[i] > 0 or not np.isfinite(_aht_v[i]) or not np.isfinite(_st[i]):
                continue
            if open_wk[i] <= 0 or seat_hrs_arr[i] <= 0:
                capacity_calls[i] = 0.0
                continue
            seats = int(np.floor(max(_st[i], 0.0) * seat_hrs_arr[i] / open_wk[i] + 1e-6))
            capacity_calls[i] = (erlang_c_capacity(seats, float(_aht_v[i]), sl_t, sl_sec,
                                                   a["occupancy_pct"])
                                 * open_wk[i] / _margin)
    else:
        capacity_calls = np.where(
            _aht_v > 0, staffed * prod_hrs_per_fte * 3600
            / np.where(_aht_v > 0, _aht_v, 1.0) / _margin, np.nan)

    # Support staff (the legacy plan rows): flat per-LOB counts the planner enters; the
    # RATIO rows are computed (walking agents ÷ count) so drift stays visible
    # as attrition/hiring moves headcount. Informational — sups/leads take no
    # calls, so Staffed/Net are untouched; Overall HC = what the org pays for.
    def _ros_col(col, legacy_key):
        if col in roster.columns:
            return pd.to_numeric(roster[col], errors="coerce").fillna(0).to_numpy(dtype=float)
        return np.full(n, float(a.get(legacy_key, 0.0) or 0.0))  # pre-column snapshots
    sups = _ros_col("Supervisors", "supervisors")
    leads = _ros_col("Leads/Project", "leads")
    support = sups + leads
    sup_ratio = np.where(sups > 0, hc / np.where(sups > 0, sups, 1.0), 0.0)
    lead_ratio = np.where(leads > 0, hc / np.where(leads > 0, leads, 1.0), 0.0)

    # Available Hours = productive hours one FTE delivers per week (the Required-FTE
    # denominator). FT/PT split mirrors the legacy model's Full-time/Part-time rows.
    return pd.DataFrame(
        {
            "Week": weeks,
            "Model Forecast": model_fcst.round(0),
            "Forecast (final)": forecast.round(0),
            "Workload (hrs)": workload_hrs.round(1),
            "Available Hrs/FTE": np.round(prod_hrs_per_fte_arr, 1),
            "Required FTE": pd.Series(required_fte).round(1).to_numpy(),
            "Workload Req FTE": workload_req.round(1),
            "Erlang Req FTE": np.round(erlang_req, 1),
            # END-of-week headcount: that week's departures are already out.
            "Production HC": hc.round(1),
            # START-of-week headcount — the SAME walk, reported one step
            # earlier. Many spreadsheets (ours included) carry headcount at the
            # start of the week, which made every week look ~1 week of
            # attrition apart from this one for no reason either side was
            # wrong (field report 2026-08-13). Both are now on the page, so a
            # comparison lines up without anyone re-deriving the convention.
            # Informational: nothing downstream reads it.
            "Production HC (start)": np.round(
                np.concatenate(([float(a["starting_hc"] or 0)
                                 + float(a.get("starting_hc_pt", 0.0) or 0.0)],
                                hc[:-1])), 1),
            # Real walks now, not a percentage split of the total: FT is the
            # attrition walk, PT is the flat typed count. FT gets BOTH
            # conventions like the total does — the team's workbook carries
            # start-of-week FULL-TIME headcount, and without this row the
            # comparison forced mental arithmetic that double-deducted a
            # leaver (2026-08-13: "shouldn't Jan 5 be 234?" — no: 235,
            # because Dec-29's end-of-week 235 already excludes them).
            "Prod HC — FT (start)": np.round(
                np.concatenate(([float(a["starting_hc"] or 0)],
                                hc_ft[:-1])), 1),
            "Prod HC — FT": hc_ft.round(1),
            "Prod HC — PT": pt_hc.round(1),
            "Supervisors": sups,
            "Supervisor Ratios": np.round(sup_ratio, 1),
            "Leads/Project": leads,
            "Leads/Project Ratios": np.round(lead_ratio, 1),
            "Support Staff": support,
            "Overall HC": (hc + support + lab_arr).round(1),
            "Attrition": attrition.round(2),
            "Attrition (actual)": np.round(attr_actual, 2),   # blank where modelled
            "Attrition (modelled)": np.round(attrition_model, 2),   # rate × start, every week
            # The remaining walk term, surfaced so the whole identity
            # (start − attrition + transfers + grads = end) is auditable from
            # ONE table — the user chased a 4-FTE week-over-week drop with
            # this row invisible (2026-08-13). Echo of the roster input.
            "Transfers +/-": xfer_arr.round(1),
            "NH Grads": adds.round(1),
            # The part-time walk's own terms, so PT (start − attrition +
            # hires = end) is auditable from the same table as FT.
            "Attrition — PT": attrition_pt.round(2),
            "PT Attrition (actual)": np.round(pt_actual, 2),   # blank where modelled
            "Attrition — PT (modelled)": np.round(attrition_pt_model, 2),
            "PT Hires +/-": pt_hires.round(1),
            "Ramp Discount": np.round(ramp_discount, 1),
            "PT Discount": np.round(pt_discount, 1),
            "Closure Discount": np.round(closure_discount, 1),
            "NH Lab HC": lab_arr,
            "Lab FTE": np.round(lab_fte, 1),
            "LOA": loa_arr,
            "Mentors": ment_arr,
            "Staffed FTE": staffed.round(1),
            "Net FTE": net.round(1),
            "Volume Capacity": capacity_calls.round(0),
        }
    )


# Rows of one line's plan that are NOT a count of contacts, hours or people and
# so cannot be added across lines. The two ratios are worked out again from
# the summed counts; hours per FTE has no all-lines meaning and is left out.
CONSOLIDATED_RATIO_ROWS = {"Supervisor Ratios": "Supervisors",
                           "Leads/Project Ratios": "Leads/Project"}
CONSOLIDATED_OMITTED_ROWS = ("Available Hrs/FTE",)
# Recorded figures: blank means "not recorded", so a week adds up whatever
# lines did record it and stays blank only when none did.
CONSOLIDATED_RECORDED_ROWS = ("Attrition (actual)", "PT Attrition (actual)")
# Rows that need every line's requirement. In a week where ANY line forecasts
# contacts with no usable AHT (`aht_gap_mask`) that line computes as needing
# nobody, so these are UNKNOWN for the total — blank, never a sum that reads
# as a surplus (audit 2026-12-14: Net −64.2 became +94.8 on a zero AHT).
CONSOLIDATED_DEMAND_ROWS = ("Workload (hrs)", "Required FTE", "Workload Req FTE",
                            "Erlang Req FTE", "Net FTE", "Volume Capacity")
# Staffing exposure, all-lines grid only: FTE is not fungible between lines,
# so the summed Net hides who is short. Shortage adds the lines below their
# requirement, surplus the lines above it; Net FTE is the two together.
EXPOSURE_SHORT_ROW = "Shortage — lines short"
EXPOSURE_OVER_ROW = "Surplus — lines over"
EXPOSURE_COUNT_ROW = "Lines short"


# ---- channels: phones and chat are never added together by default ------------
# (2026-12-16, user: "toggle an LOB as chat (rest will default to phones) ...
# it's mixing headcount for chat with phones ... making our staff HC look way
# higher when looking at it consolidated".) A line's channel is the assumption
# `channel`. Nothing in `compute_plan` reads it: it only decides which lines an
# ALL-LINES view adds up. With every line on one channel there is nothing to
# choose and every view is exactly what it was.
CHANNELS = (("phone", "Phones"), ("chat", "Chat"))
CHANNEL_HELP = ("Phones or chat. It changes no figure on this line. It decides which lines "
                "the all-lines views add together: chat headcount is kept out of the phone "
                "totals unless you ask for both.")
CHANNEL_SCOPE_LABEL = "Lines added together"
CHANNEL_SCOPES = ("Phones", "Chat", "Phones and chat")
CHANNEL_SCOPE_DEFAULT = "Phones"
_CHANNEL_OF_SCOPE = {"Phones": "phone", "Chat": "chat"}
_CHANNEL_WORDS = {"Phones": "phone LOBs", "Chat": "chat LOBs"}


def line_channel(lob_d: dict) -> str:
    """"chat" or "phone" — anything else stored (or nothing) reads as phones,
    so every plan saved before the setting existed is all phones."""
    return "chat" if ((lob_d or {}).get("assumptions") or {}).get("channel") == "chat" else "phone"


def channel_scopes(lobs: dict | None = None) -> list[str]:
    """What an all-lines view can add up: `CHANNEL_SCOPES` when the plan has
    BOTH phone and chat lines, else [] (no picker — there is only one answer)."""
    lobs = _S().lobs if lobs is None else lobs
    kinds = {line_channel(d) for d in lobs.values()}
    return list(CHANNEL_SCOPES) if len(kinds) > 1 else []


def channel_names(scope: str | None = None, lobs: dict | None = None) -> list[str]:
    """The lines an all-lines view adds up for `scope`, in plan order. A plan
    on one channel, or "Phones and chat", is every line. An unknown or missing
    scope on a mixed plan is the default — phones — never everything."""
    lobs = _S().lobs if lobs is None else lobs
    if not channel_scopes(lobs) or scope == CHANNEL_SCOPES[2]:
        return list(lobs)
    kind = _CHANNEL_OF_SCOPE.get(scope, _CHANNEL_OF_SCOPE[CHANNEL_SCOPE_DEFAULT])
    return [n for n, d in lobs.items() if line_channel(d) == kind]


def channel_words(scope: str | None = None, lobs: dict | None = None) -> str:
    """"LOBs", "phone LOBs" or "chat LOBs" — how a view names what it added up."""
    lobs = _S().lobs if lobs is None else lobs
    if not channel_scopes(lobs) or scope == CHANNEL_SCOPES[2]:
        return "LOBs"
    return _CHANNEL_WORDS.get(scope, _CHANNEL_WORDS[CHANNEL_SCOPE_DEFAULT])


_CHANNEL_SCOPE_NAME = {CHANNEL_SCOPES[0]: "Phones", CHANNEL_SCOPES[1]: "Chat",
                       CHANNEL_SCOPES[2]: "All channels"}
_CHANNEL_FILE_TAG = {CHANNEL_SCOPES[0]: "Phones", CHANNEL_SCOPES[1]: "Chat",
                     CHANNEL_SCOPES[2]: "All_Channels"}


def channel_scope_label(scope: str | None = None, lobs: dict | None = None,
                        year=None) -> str:
    """What an all-lines view is showing, in one line: "2027 Capacity Plan ·
    Phones · 6 of 7 LOBs". A plan on one channel has no channel to name:
    "2027 Capacity Plan · all 7 LOBs"."""
    lobs = _S().lobs if lobs is None else lobs
    head = f"{year} Capacity Plan · " if year is not None else ""
    if not channel_scopes(lobs):
        return f"{head}all {len(lobs)} LOBs"
    if scope not in _CHANNEL_SCOPE_NAME:
        scope = CHANNEL_SCOPE_DEFAULT
    return (f"{head}{_CHANNEL_SCOPE_NAME[scope]} · "
            f"{len(channel_names(scope, lobs))} of {len(lobs)} LOBs")


def channel_note(scope: str | None = None, lobs: dict | None = None) -> str:
    """One sentence saying which lines are NOT in the totals on screen ("" when
    every line is)."""
    lobs = _S().lobs if lobs is None else lobs
    names = channel_names(scope, lobs)
    out = [n for n in lobs if n not in names]
    if not out:
        return ""
    w = channel_words(scope, lobs)
    return (f"**{w[0].upper() + w[1:]} only** — not in these totals: "
            + ", ".join(out) + ".")


def channel_pick(scope: str | None, lobs: dict, plans: dict | None = None) -> tuple[dict, dict | None]:
    """(`lobs`, `plans`) cut down to the lines `scope` adds up."""
    names = channel_names(scope, lobs)
    return ({n: lobs[n] for n in names},
            None if plans is None else {n: plans[n] for n in names if n in plans})


def headline_figures(plan: pd.DataFrame) -> dict:
    """The four Capacity Plan tiles as numbers (NaN = unknown), for one line's
    shown plan or the all-lines grid. The averages are the year's; the worst
    week and the weeks short are judged from this week on (`outlook_mask`), and
    `note` says so and counts the short weeks already past. Weeks whose
    requirement is unknown are left out."""
    req = pd.to_numeric(plan["Required FTE"], errors="coerce")
    net = pd.to_numeric(plan["Net FTE"], errors="coerce").to_numpy(dtype=float)
    stf = pd.to_numeric(plan["Staffed FTE"], errors="coerce")
    ahead = outlook_mask(plan["Week"].astype(str).tolist())
    known = np.isfinite(net) & ahead
    past = int((net[~ahead] < 0).sum())
    note = ""
    if not ahead.all():
        note = ("Worst week and weeks understaffed count **" + OUTLOOK_WORDS + "**"
                + (f"; {past_short_words(past)}." if past else ".") + " Averages are the whole year's.")
    return {"avg_required": float(req.mean()), "avg_staffed": float(stf.mean()),
            "worst_net": float(net[known].min()) if known.any() else float("nan"),
            "weeks_short": int((net[known] < 0).sum()), "past_short": past,
            "unknown_weeks": int(np.isnan(net).sum()), "note": note}


def consolidated_headline(plan: pd.DataFrame) -> dict:
    """`headline_figures` as text: a figure with no known week reads "—", never 0."""
    h = headline_figures(plan)
    known = h["worst_net"] == h["worst_net"]
    return {"avg_required": f"{h['avg_required']:.1f}" if h["avg_required"] == h["avg_required"] else "—",
            "avg_staffed": f"{h['avg_staffed']:.1f}",
            "worst_net": f"{h['worst_net']:+.1f}" if known else "—",
            "weeks_short": str(h["weeks_short"]) if known else "—", "note": h["note"]}


def plan_known(plan: pd.DataFrame, lob: dict) -> pd.DataFrame:
    """One line's plan as it may be SHOWN (2026-12-15): in a week with
    forecast contacts and no usable AHT the engine computes a requirement of
    0, which reads as fully covered — so the demand rows are blank there.
    `compute_plan` itself is unchanged; this is what grids, tiles and exports
    draw. The same frame comes back when there is no such week."""
    try:
        m = aht_gap_mask(lob, plan)
    except Exception:                     # noqa: BLE001 — cannot tell: show what was computed
        return plan
    if len(m) != len(plan) or not m.any():
        return plan
    out = plan.copy()
    for c in CONSOLIDATED_DEMAND_ROWS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float).where(~m)
    return out


def line_gap_note(name: str, lob: dict, plan: pd.DataFrame | None = None) -> str:
    """The sentence above one line's plan when some weeks are unknown; "" if none."""
    try:
        m = aht_gap_mask(lob, plan)
    except Exception:                     # noqa: BLE001
        return ""
    if not m.any():
        return ""
    wk = lob["demand"]["Week"].astype(str).tolist()
    return (f"**Required FTE, Net FTE, workload and volume capacity are blank for "
            f"{int(m.sum())} week(s)** of {name}: it forecasts contacts there with no "
            f"{display_label('AHT (sec)')} (blank or 0), so what it needs is unknown — not "
            f"zero. First the week of {week_words(wk[int(np.flatnonzero(m)[0])])}. Type the "
            "AHT on Weekly Inputs. The tiles cover only the weeks that are known.")


BREAKDOWN_COLUMNS = ["LOB", "Forecast contacts", "Required FTE", "Staffed FTE", "Net FTE",
                     "Position"]
BREAKDOWN_TOTAL = "All lines"
BREAKDOWN_LABEL = "Line by line for the week of"


def consolidated_breakdown(lobs: dict, plans: dict | None = None, week: str | None = None) -> dict:
    """What is behind one week of the all-lines grid: each line's forecast,
    required, staffed and net, and a word for its position. A line that
    forecasts contacts with no usable AHT is Unknown and blank, and the total
    is blank with it. `week` defaults to the worst known week from this week on."""
    plans = plans or {n: compute_plan(d) for n, d in lobs.items()}
    cons = consolidated_plan(lobs, plans)
    weeks = cons["Week"].astype(str).tolist()
    if week not in weeks:
        net_all = pd.to_numeric(cons["Net FTE"], errors="coerce").to_numpy(dtype=float)
        ahead = np.where(outlook_mask(weeks), net_all, np.nan)
        pick = ahead if np.isfinite(ahead).any() else net_all
        week = weeks[_argmin_finite(pick)]
    i = weeks.index(week)
    gaps = consolidated_gaps(lobs, plans)
    rows = []
    for name, p in plans.items():
        def at(c):
            return float(pd.to_numeric(p[c], errors="coerce").iloc[i]) if c in p else np.nan
        fc, req, stf, net = at("Forecast (final)"), at("Required FTE"), at("Staffed FTE"), at("Net FTE")
        if name in gaps and bool(gaps[name][i]):
            req = net = np.nan
            word = "Unknown"
        else:
            if np.isnan(req) and not fc > 0:      # a legal no-forecast week: needs nobody
                req, net = 0.0, stf
            # the grid's own rule (`< 0`, as "Lines short" counts it)
            word = "Unknown" if np.isnan(net) else "Short" if net < 0 else "Covered"
        rows.append({"LOB": name, "Forecast contacts": fc, "Required FTE": req,
                     "Staffed FTE": stf, "Net FTE": net, "Position": word})
    f = pd.DataFrame(rows, columns=BREAKDOWN_COLUMNS)
    unknown = f["Position"].eq("Unknown")
    tot = {"LOB": BREAKDOWN_TOTAL,
           "Forecast contacts": f["Forecast contacts"].sum(min_count=1),
           "Required FTE": np.nan if unknown.any() else f["Required FTE"].sum(),
           "Staffed FTE": f["Staffed FTE"].sum(min_count=1),
           "Net FTE": np.nan if unknown.any() else f["Net FTE"].sum(),
           "Position": ""}
    short, over = f[f["Position"] == "Short"], f[(f["Position"] == "Covered") & (f["Net FTE"] > 0)]
    tot["Position"] = (f"{int(unknown.sum())} unknown" if unknown.any() else
                       f"{len(short)} short" if len(short) else "Covered")
    table = pd.concat([f, pd.DataFrame([tot])], ignore_index=True)

    def txt(v, fmt):
        return "—" if pd.isna(v) else fmt.format(v)
    shown = pd.DataFrame({
        "LOB": table["LOB"],
        "Forecast contacts": [txt(v, "{:,.0f}") for v in table["Forecast contacts"]],
        "Required FTE": [txt(v, "{:,.1f}") for v in table["Required FTE"]],
        "Staffed FTE": [txt(v, "{:,.1f}") for v in table["Staffed FTE"]],
        "Net FTE": [txt(v, "{:+,.1f}") for v in table["Net FTE"]],
        "Position": table["Position"]})
    bits = []
    if len(short):
        bits.append(f"**{len(short)} line(s) short by {abs(float(short['Net FTE'].sum())):,.1f} "
                    "FTE** in total")
    if len(over):
        bits.append(f"{len(over)} line(s) over by {float(over['Net FTE'].sum()):,.1f}")
    if unknown.any():
        bits.append(f"{int(unknown.sum())} unknown (forecast with no AHT): "
                    + ", ".join(f.loc[unknown, "LOB"]))
    text = ("; ".join(bits) if bits else "Every line is covered") + "."
    if len(short) and len(over):
        text += " One line's surplus does not cover another's shortage."
    return {"weeks": weeks, "week": week, "table": table, "shown": shown, "text": text,
            "label": BREAKDOWN_LABEL, "title": f"{BREAKDOWN_LABEL} {week_words(week)}"}


def consolidated_gaps(lobs: dict, plans: dict | None = None) -> dict:
    """{line: mask of weeks with forecast contacts and no usable AHT}, only
    for lines that have any."""
    out = {}
    for name, d in lobs.items():
        try:
            m = aht_gap_mask(d, (plans or {}).get(name))
        except Exception:               # noqa: BLE001 — cannot judge = unknown everywhere
            m = np.ones(len(d["demand"]), dtype=bool)
        if m.any():
            out[name] = m
    return out


def consolidated_notes(lobs: dict, plans: dict | None = None) -> dict:
    """What both apps say beside the all-lines grid: `warning` (weeks whose
    requirement is unknown, by line, and what to type) and `exposure` (the
    week the lines are furthest short, shortage and surplus kept apart)."""
    plans = plans or {n: compute_plan(d) for n, d in lobs.items()}
    gaps = consolidated_gaps(lobs, plans)
    weeks = next(iter(plans.values()))["Week"].astype(str).tolist() if plans else []
    warning = ""
    if gaps:
        n = len(weeks)
        unknown = np.zeros(n, dtype=bool)
        bits = []
        for name, m in gaps.items():
            if len(m) == n:
                unknown |= m
            first = int(np.flatnonzero(m)[0])
            bits.append(f"**{name}** — {int(m.sum())} week(s), first the week of "
                        f"{week_words(weeks[first]) if first < n else first + 1}")
        warning = (f"**Required FTE, Net FTE, workload and volume capacity are blank for "
                   f"{int(unknown.sum())} week(s)**: a line forecasts contacts there with no "
                   f"{display_label('AHT (sec)')} (blank or 0), so what it needs is unknown — "
                   "not zero. " + "; ".join(bits) + ". Type the AHT for those weeks on that "
                   "line's Weekly Inputs. The tiles above cover only the weeks that are known.")
    exposure = ""
    cons = consolidated_plan(lobs, plans) if plans else None
    if cons is not None and EXPOSURE_SHORT_ROW in cons.columns:
        sh_all = pd.to_numeric(cons[EXPOSURE_SHORT_ROW], errors="coerce")
        ahead = outlook_mask(weeks)
        sh = sh_all.where(ahead)             # a week already past is not where to look
        past = past_short_words(int((sh_all[~ahead] < 0).sum()), any_line=len(plans) > 1)
        if sh.notna().any() and float(sh.min()) < 0:
            i = int(sh.idxmin())
            k = int(cons[EXPOSURE_COUNT_ROW].iloc[i])
            exposure = (f"**Furthest short: week of {week_words(weeks[i])}** — "
                        f"{k} line(s) short by **{abs(float(sh.iloc[i])):,.1f} FTE** in total, "
                        f"the others over by {float(cons[EXPOSURE_OVER_ROW].iloc[i]):,.1f}; "
                        f"net {float(cons['Net FTE'].iloc[i]):+,.1f}. A surplus on one line "
                        "does not staff another." + (f" Plus {past}." if past else ""))
        elif sh.notna().any():
            exposure = ("No line is short in any week whose requirement is known"
                        + ("." if ahead.all() else f" {OUTLOOK_WORDS}")
                        + ("" if ahead.all() else f" ({past})." if past else "."))
    return {"warning": warning, "exposure": exposure}


CONSOLIDATED_NOTE = (
    "Every line of business added up, row for row. Supervisor and Leads/Project "
    "ratios are worked out from the totals. Not shown, because they do not add "
    "across lines: Available Hrs/FTE and the CPM rows — pick a line to see them. "
    "Actual Offered shows only the weeks the feed covers every line. Pick a line "
    "of business to edit its inputs.")


def consolidated_plan(lobs: dict, plans: dict | None = None) -> pd.DataFrame:
    """Every line's plan added up, row for row (2026-12-14, the director: the
    all-lines view showed five rows where one line shows the whole grid).
    Counts are summed; the two support ratios are recomputed from the summed
    counts; `Available Hrs/FTE` is a per-line rate and is not shown. A week
    one line cannot work out (no AHT against a forecast) is blank in the
    total too — never a partial sum."""
    plans = plans or {lob: compute_plan(d) for lob, d in lobs.items()}
    first = next(iter(plans.values()))
    out = pd.DataFrame({"Week": first["Week"]})
    skip = set(CONSOLIDATED_OMITTED_ROWS) | {"Week"}
    gaps = consolidated_gaps(lobs, plans)

    def _line_row(name: str, col: str) -> np.ndarray:
        """One line's row. A week with NO forecast and no AHT is legal (a
        closed week, a new line): the line needs nobody there, so its blank
        requirement counts as 0 and its Net as its Staffed FTE — it must not
        blank the whole organization's week the way a missing AHT does."""
        p = plans[name]
        v = pd.to_numeric(p[col], errors="coerce").to_numpy(dtype=float).copy()
        if col in ("Workload (hrs)", "Required FTE", "Workload Req FTE", "Erlang Req FTE",
                   "Net FTE"):
            fc = pd.to_numeric(p["Forecast (final)"], errors="coerce").to_numpy(dtype=float)
            idle = np.isnan(v) & ~(fc > 0)
            g = gaps.get(name)
            if g is not None and len(g) == len(v):
                idle &= ~g
            if idle.any():
                v[idle] = (pd.to_numeric(p["Staffed FTE"], errors="coerce")
                           .to_numpy(dtype=float)[idle] if col == "Net FTE" else 0.0)
        return v
    for col in first.columns:
        if col in skip or not all(col in p.columns for p in plans.values()):
            continue
        if col in CONSOLIDATED_RATIO_ROWS:
            den = out[CONSOLIDATED_RATIO_ROWS[col]].to_numpy(dtype=float)
            hc = out["Production HC"].to_numpy(dtype=float)
            out[col] = np.round(np.where(den > 0, hc / np.where(den > 0, den, 1.0), 0.0), 1)
            continue
        stack = np.vstack([_line_row(n, col) for n in plans])
        if col in CONSOLIDATED_RECORDED_ROWS:
            tot = np.where(np.isnan(stack).all(axis=0), np.nan, np.nansum(stack, axis=0))
        else:
            tot = stack.sum(axis=0)
        out[col] = np.round(tot, 1)
    # staffing exposure: who is short and who is over, kept apart
    if "Net FTE" in out.columns:
        nets = np.vstack([_line_row(n, "Net FTE") for n in plans])
        at = list(out.columns).index("Net FTE") + 1
        out.insert(at, EXPOSURE_SHORT_ROW, np.round(np.where(nets < 0, nets, 0.0).sum(axis=0), 1))
        out.insert(at + 1, EXPOSURE_OVER_ROW, np.round(np.where(nets > 0, nets, 0.0).sum(axis=0), 1))
        out.insert(at + 2, EXPOSURE_COUNT_ROW, (nets < 0).sum(axis=0).astype(float))
    # a week any line cannot work out is unknown for the total
    unknown = np.zeros(len(out), dtype=bool)
    for m in gaps.values():
        if len(m) == len(out):
            unknown |= m
        else:
            unknown[:] = True
    if unknown.any():
        for col in CONSOLIDATED_DEMAND_ROWS + (EXPOSURE_SHORT_ROW, EXPOSURE_OVER_ROW,
                                               EXPOSURE_COUNT_ROW):
            if col in out.columns:
                out[col] = out[col].astype(float).where(~unknown)
    return out


def consolidated_actual_offered(plans: dict, weeks) -> np.ndarray | None:
    """Measured contacts for all lines, per plan week. A week counts only when
    EVERY line that forecasts contacts that week has its actual — a partial
    sum beside the full forecast would read as a shortfall in demand."""
    n = len(weeks)
    tot, ok, seen = np.zeros(n), np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    for lob, p in plans.items():
        a = _bench_series("acd_weekly", "Actual Contacts", lob, weeks)
        av = np.full(n, np.nan) if a is None else a.to_numpy(dtype=float)
        has = ~np.isnan(av)
        fc = pd.to_numeric(p["Forecast (final)"], errors="coerce").fillna(0).to_numpy()
        ok &= has | ~(fc > 0)
        seen |= has
        tot += np.where(has, av, 0.0)
    out = np.where(ok & seen, tot, np.nan)
    return None if np.isnan(out).all() else out


def consolidated_view(lobs: dict, plans: dict | None = None) -> pd.DataFrame:
    """The all-lines plan as the Capacity Plan page shows it: the summed grid
    plus measured contacts where the feed covers every line. CPM rows are a
    single line's (each line has its own rate) and are not shown."""
    plans = plans or {lob: compute_plan(d) for lob, d in lobs.items()}
    return plan_with_demand_benchmarks(consolidated_plan(lobs, plans), None, plans)


def measured_nh_washout(nh: pd.DataFrame, carried=None) -> tuple[float, float, int, float] | None:
    """(actual washout %, planned washout %, classes, hired) across classes that
    have an `Actual Grads` figure. Actual = 1 − Σgrads ÷ Σsize; planned = the
    same classes' stage-attrition prediction. Calibrates the stage assumptions
    WITHOUT pretending to know which stage lost people — grads alone can't say,
    so this is a readout, not an auto-adopt."""
    if nh is None or nh.empty or "Actual Grads" not in nh.columns:
        return None
    d = nh.dropna(subset=["Class Start Week"]).copy()
    act = pd.to_numeric(d.get("Actual Grads"), errors="coerce")
    d = d[act.notna()]
    if carried and len(d):
        # A class carried from the prior year was measured THERE, against the
        # seats it started with; its carried copy holds only who training left.
        own = [not any(_row_matches(r, c) for c in carried if isinstance(c, dict))
               for _, r in d.iterrows()]
        d = d[pd.Series(own, index=d.index, dtype=bool)]
    if d.empty:
        return None
    # A cancelled class hired nobody, and a row that contradicts itself (more
    # graduates than seats) measures nothing: neither goes into the rate. A
    # cancelled class with graduates used to add 8 to the graduates and 0 to
    # the hires — a washout of −70% (audit 2026-12-14).
    size = pd.Series([class_size(r) for _, r in d.iterrows()], index=d.index, dtype=float)
    ok = pd.Series([class_contradiction(r) is None for _, r in d.iterrows()],
                   index=d.index, dtype=bool) & (size.fillna(0) > 0)
    d, size = d[ok], size[ok]
    if d.empty:
        return None
    grads = pd.to_numeric(d["Actual Grads"], errors="coerce").fillna(0)
    tot = float(size.sum())
    if tot <= 0:
        return None
    planned = float((size
                     * (1 - pd.to_numeric(d["Training Attr %"], errors="coerce").fillna(0) / 100)
                     * (1 - pd.to_numeric(d["Coaching Attr %"], errors="coerce").fillna(0) / 100)
                     ).sum())
    return ((1 - float(grads.sum()) / tot) * 100,
            (1 - planned / tot) * 100, int(len(d)), tot)


HOLIDAYS_FILE_NAME = "holidays.json"


def _holidays_path() -> Path:
    return collab.TEAM_DIR / HOLIDAYS_FILE_NAME      # team config: the share


# The org's normal day: Mon-Fri 07:00-19:00 and Saturday 09:00-13:00 for every
# queue but Wires (user 2026-07-13). A closure is worth the hours that day would
# normally have been open, so these two numbers are what a closure costs.
DEFAULT_WEEKDAY_HOURS = 12.0


DEFAULT_SATURDAY_HOURS = 4.0


def _parse_holidays_file(raw) -> tuple[dict[str, float], tuple[float, float]]:
    """`holidays.json` → ({ISO date: hours OPEN that day}, (weekday hrs, Saturday
    hrs)). Two shapes on disk: the ORIGINAL list of dates (every entry a full
    closure, default pattern) and the dict form written since 2026-09-08 —
    {"closures": ["2026-11-26", {"date": "2026-12-24", "open_hours": 7}],
    "weekday_hours": 12, "saturday_hours": 4}. 0 hours open = closed all day;
    Christmas Eve at 7 is a partial day. Unreadable entries are skipped, never
    guessed."""
    closures: dict[str, float] = {}
    pattern = (DEFAULT_WEEKDAY_HOURS, DEFAULT_SATURDAY_HOURS)
    if isinstance(raw, dict):
        items = raw.get("closures", [])
        try:
            pattern = (float(raw.get("weekday_hours", DEFAULT_WEEKDAY_HOURS)),
                       float(raw.get("saturday_hours", DEFAULT_SATURDAY_HOURS)))
        except (TypeError, ValueError):
            pass
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    for it in items:
        try:
            if isinstance(it, dict):
                dt = date.fromisoformat(str(it.get("date"))).isoformat()
                hrs = float(it.get("open_hours", 0.0) or 0.0)
            else:
                dt = date.fromisoformat(str(it)).isoformat()
                hrs = 0.0
        except (TypeError, ValueError):
            continue
        closures[dt] = max(0.0, hrs)
    return closures, pattern


def _parse_closure_lines(text: str) -> tuple[dict[str, float], list[str]]:
    """The expander's typed lines: `YYYY-MM-DD` (closed all day) or
    `YYYY-MM-DD 7` / `YYYY-MM-DD, 7` (open that many hours). Returns
    (closures, bad lines) — a bad line is NAMED, never silently dropped."""
    good: dict[str, float] = {}
    bad: list[str] = []
    for ln in text.splitlines():
        t = ln.strip()
        if not t:
            continue
        parts = [x for x in re.split(r"[\s,;]+", t) if x]
        try:
            dt = date.fromisoformat(parts[0]).isoformat()
            hrs = float(parts[1]) if len(parts) > 1 else 0.0
            if len(parts) > 2 or hrs < 0 or hrs > 24:
                raise ValueError
        except (ValueError, IndexError):
            bad.append(t)
            continue
        good[dt] = hrs
    return good, bad


def _format_closure_lines(closures: dict[str, float]) -> str:
    """Inverse of `_parse_closure_lines`: one line per closure, a full closure as
    the bare date (what the file always held), a partial day as `date hours`."""
    return "\n".join(f"{d} {h:g}" if h > 0 else d for d, h in sorted(closures.items()))


def _ensure_closures_loaded() -> None:
    if "closures" in _S() and "hours_pattern" in _S():
        return
    try:
        raw = json.loads(_holidays_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = None
    closures, pattern = _parse_holidays_file(raw)
    _S()["closures"] = closures
    _S()["hours_pattern"] = pattern


def load_closures() -> dict[str, float]:
    """Org-wide closures, team-shared next to the app: {ISO date: hours the
    center was OPEN that day} (0 = closed). Since 2026-09-08 a closure is also
    a SUPPLY fact — its lost open hours come out of Staffed FTE for that week
    (`closure_hours_lost`), so a holiday week no longer reads as surplus."""
    _ensure_closures_loaded()
    return _S()["closures"]


def load_hours_pattern() -> tuple[float, float]:
    """(weekday open hours, Saturday open hours) for the org — what a closure on
    that weekday costs. Sunday is never open."""
    _ensure_closures_loaded()
    wd, sat = _S()["hours_pattern"]
    return float(wd), float(sat)


def load_holidays() -> list[str]:
    """FULL closure dates (ISO) — the Days Covered view of the closures. A
    closed holiday makes a week legitimately one day short of the queue's norm,
    and the partial-week logic must not treat it as a truncated export (field
    finding 2026-07-16: 'for holidays it freaks out because we are closed').
    A PARTIAL day (Christmas Eve open 7 hours) is deliberately NOT here: the
    queue was open, the ACD export covers the day, so the week's day count is
    not short — only its hours are, and that is the engine's business."""
    return sorted(d for d, h in load_closures().items() if h <= 0)


def closure_hours_lost(weeks, open_hrs_week: float, closures: dict[str, float],
                       pattern: tuple[float, float]) -> np.ndarray:
    """Per plan week: open hours the LOB LOSES to configured closures.

    Each closure costs (that weekday's normal hours − hours open), clamped at
    0: a weekday is worth the org's weekday hours, Saturday its Saturday
    hours, Sunday nothing. The LOB's own `open_hrs_week` says which of those
    days it runs — 64 = five weekdays plus the 4-hour Saturday, 60 = Mon-Fri
    only (Wires) — so a Saturday closure costs a 60-hour queue nothing, and a
    LOB entered below 5 × weekday hours is treated as shorter weekdays with no
    Saturday rather than as impossible. Pure: no session, no clock."""
    n = len(weeks)
    out = np.zeros(n)
    if not closures or open_hrs_week <= 0:
        return out
    wd_org, sat_org = float(pattern[0]), float(pattern[1])
    if open_hrs_week >= 5 * wd_org:
        wd_lob, sat_lob = wd_org, min(sat_org, max(0.0, open_hrs_week - 5 * wd_org))
    else:
        wd_lob, sat_lob = open_hrs_week / 5, 0.0
    day_hours = [wd_lob] * 5 + [sat_lob, 0.0]          # Mon..Sun
    parsed = []
    for dt, open_hrs in closures.items():
        try:
            parsed.append((date.fromisoformat(str(dt)), float(open_hrs or 0.0)))
        except (TypeError, ValueError):
            continue
    if not parsed:
        return out
    for i, w in enumerate(weeks):
        try:
            monday = date.fromisoformat(str(w))
        except (TypeError, ValueError):
            continue
        sunday = monday + timedelta(days=6)
        for dt, open_hrs in parsed:
            if monday <= dt <= sunday:
                out[i] += max(0.0, day_hours[dt.weekday()] - open_hrs)
    return out


def _closure_context() -> tuple[dict[str, float], tuple[float, float]]:
    """What `compute_plan` uses when the caller passes nothing: the session's
    closures inside a Streamlit run, and NO closures in bare mode (a check
    script or a plain import — session state does not exist there, and the
    engine must not spam the console asking for it)."""
    if (not _live()):
        return {}, (DEFAULT_WEEKDAY_HOURS, DEFAULT_SATURDAY_HOURS)
    return load_closures(), load_hours_pattern()


def _holidays_in_week(week_iso) -> int:
    """How many configured closure dates fall inside this Mon-anchored week."""
    hols = load_holidays()
    if not hols:
        return 0
    try:
        monday = date.fromisoformat(str(week_iso))
    except ValueError:
        return 0
    return sum(1 for h in hols
               if monday <= date.fromisoformat(h) <= monday + timedelta(days=6))


def _holiday_allowance(weeks: pd.Series) -> pd.Series:
    """Per-row day allowance: a week containing N closures expects N fewer
    covered days. Approximation: a closure on a day a queue doesn't operate
    (Saturday holiday vs a Mon-Fri queue) still grants the allowance — that
    errs toward INCLUDING a week, never excluding a legitimate one."""
    if not load_holidays():
        return pd.Series(0, index=weeks.index)
    return weeks.map(_holidays_in_week)


def _drop_partial_weeks(b: pd.DataFrame) -> pd.DataFrame:
    """Benchmark rows below the queue's normal week (modal Days Covered, per
    LOB — the same norm seasonality-derive and the Real Data warning use) are
    truncated exports or the in-progress week. Comparing them against a full
    plan week fabricates variance — the overlay line plummets and Var explodes
    (user 2026-07-14) — so every benchmark consumer drops them here, at the
    one choke point. The Real Data page still shows and flags them."""
    if b.empty or "Days Covered" not in b.columns:
        return b
    dc = pd.to_numeric(b["Days Covered"], errors="coerce")
    norm = dc.groupby(b["LOB"]).transform(lambda x: x.mode().max())
    norm = norm - _holiday_allowance(b["Week"])   # closures aren't truncation
    return b[dc >= norm]


CARD_RECENT_WEEKS = 4      # smooth enough that one quiet week on a thin queue


def _plan_vs_actual(lob: str, plan: pd.DataFrame) -> dict | None:
    """Volume / AHT / SL — actual against plan, over the last
    `CARD_RECENT_WEEKS` complete weeks AND year to date (user ask 2026-08-04:
    both, so a card shows drift and the running position together).

    Only COMPLETE weeks count, through `_drop_partial_weeks` — the one choke
    point that judges a week against its own queue's operating pattern minus
    holiday closures. A truncated export week compared against a full plan week
    manufactures a volume miss that never happened.

    SL is measured against the LOB's TARGET, not a plan: the plan carries no
    forecast service level, and the target is the thing the team actually
    commits to. Volume and AHT are against the plan's own numbers for the SAME
    weeks, weighted by the SAME contacts, so neither side is an average of a
    different set of weeks.

    None when there is no usable history — the card must print an em dash
    rather than a fabricated 0%."""
    sw = _S().get("acd_weekly")
    if sw is None or sw.empty or "Actual Contacts" not in sw.columns:
        return None
    b = _drop_partial_weeks(sw[sw["LOB"] == lob])
    if b.empty:
        return None
    pf = plan.set_index("Week")
    d = (_S().lobs.get(lob) or {}).get("demand")
    if d is None or "AHT (sec)" not in d.columns:
        return None
    dem = d.set_index("Week")
    b = b[b["Week"].isin(pf.index)]
    if b.empty:
        return None
    b = b.groupby("Week", as_index=False).sum(numeric_only=True) \
         if b["Week"].duplicated().any() else b
    b = b.sort_values("Week")
    tgt = float((_S().lobs[lob]["assumptions"] or {})
                .get("sl_target_pct") or 0) or np.nan

    def _w(vals, wts):
        v = pd.to_numeric(pd.Series(list(vals)), errors="coerce")
        w = pd.to_numeric(pd.Series(list(wts)), errors="coerce").fillna(0)
        m = v.notna() & (w > 0)
        return float((v[m] * w[m]).sum() / w[m].sum()) if m.any() else np.nan

    def agg(rows):
        wks = rows["Week"].tolist()
        if not wks:
            return None
        wt = pd.to_numeric(rows["Actual Contacts"], errors="coerce").fillna(0)
        act_vol = float(pd.to_numeric(rows["Actual Contacts"],
                                      errors="coerce").sum(min_count=1))
        plan_vol = float(pd.to_numeric(pf.loc[wks, "Forecast (final)"],
                                       errors="coerce").sum())
        aht_a = _w(rows.get("Actual AHT (sec)", []), wt)
        aht_p = _w(dem.loc[wks, "AHT (sec)"], wt)
        return {
            "weeks": len(wks),
            "vol_pct": ((act_vol - plan_vol) / plan_vol * 100
                        if plan_vol else np.nan),
            "aht_d": aht_a - aht_p if pd.notna(aht_a) and pd.notna(aht_p) else np.nan,
            "sl": _w(rows.get("Actual SL %", []), wt),
        }

    return {"recent": agg(b.tail(CARD_RECENT_WEEKS)), "ytd": agg(b),
            "sl_target": tgt}


def _partial_bench_weeks(lob: str | None) -> list[str]:
    """The distinct partial feed weeks _drop_partial_weeks is hiding for this
    LOB (or all LOBs) — so pages can SAY they excluded them, never silently."""
    out: set[str] = set()
    for key in ("acd_weekly",):
        bench = _S().get(key)
        if bench is None or bench.empty or "Days Covered" not in bench.columns:
            continue
        b = bench if lob is None else bench[bench["LOB"] == lob]
        if b.empty:
            continue
        dc = pd.to_numeric(b["Days Covered"], errors="coerce")
        norm = dc.groupby(b["LOB"]).transform(lambda x: x.mode().max())
        norm = norm - _holiday_allowance(b["Week"])
        out.update(str(w) for w in b.loc[dc < norm, "Week"])
    return sorted(out)


# Per-run memo for `_bench_series` (perf 2026-10-28: the Executive View asked
# for the same series ~40 times a run, each a filter + a groupby mode). The
# main script re-executes every run, so this dict is fresh every run. A hit
# also requires the SAME frame object (`is`, with the frame held in the memo
# so its id cannot be reused): `refresh_acd_rollup` or a Real Data visit can
# swap `acd_weekly` mid-run, and a stale series must never be served.
_BS_MEMO: dict = {}


def _bench_series(key: str, col: str, lob: str | None, weeks) -> pd.Series | None:
    if (not _live()):
        # Bare mode (a check importing the module): no run boundary to scope
        # the memo to, and frames are mutated in place between calls.
        return _bench_series_uncached(key, col, lob, weeks)
    bench = _S().get(key)
    mk = (key, col, lob, tuple(weeks))
    hit = _BS_MEMO.get(mk)
    if hit is None or hit[0] is not bench:
        hit = _BS_MEMO[mk] = (bench, _bench_series_uncached(key, col, lob, weeks))
    return None if hit[1] is None else hit[1].copy()


def _bench_series_uncached(key: str, col: str, lob: str | None, weeks
                           ) -> pd.Series | None:
    """Pull a persisted ACD benchmark column, aligned to the plan weeks.

    `lob=None` sums across all LOBs (for the consolidated view). Returns None if
    the benchmark isn't loaded or has no weeks overlapping the plan horizon.
    Partial feed weeks are excluded (see _drop_partial_weeks).
    """
    bench = _S().get(key)
    if bench is None or bench.empty or col not in bench.columns:
        return None
    # `lob` may be one line, None (every line) or a tuple of lines (a channel).
    b = (bench if lob is None else bench[bench["LOB"].isin(list(lob))]
         if isinstance(lob, (tuple, list)) else bench[bench["LOB"] == lob])
    b = _drop_partial_weeks(b)
    if b.empty:
        return None
    s = b.groupby("Week")[col].sum(min_count=1)  # all-NaN week stays NaN, not 0
    aligned = s.reindex(weeks)
    return aligned if aligned.notna().any() else None


def demand_supply_fte(lob_names: list[str], weeks: list[str],
                      plans: dict | None = None) -> dict:
    """Required and Staffing, planned and actual, summed over `lob_names` —
    all in the PLAN'S OWN FTE, the numbers on the Capacity Plan grid.

    Basis (changed 2026-11-12, user: "the values showing on the graph are
    nowhere to be found on the capacity plan grid"). From 2026-10-14 this
    chart showed every series × (1 − shrinkage), "FTE available to take
    calls", so the measured ACD side needed no assumption. But nobody could
    tie a point on the chart to a row on the grid, and it read as shrinkage
    applied twice. Now the PLANNED series are the grid, untouched:
        required planned = Required FTE
        staffing planned = Staffed FTE
        required actual  = Required FTE with the plan recomputed on ACTUAL
                           contacts and AHT, every other assumption unchanged
        staffing actual  = (ACD staffed time − AUX time) ÷ paid hours
                           ÷ (1 − that week's planned Shrinkage %)
    The last line is the one conversion left: the ACD only sees people logged
    in, so the measured on-the-phones FTE is grossed up by the PLANNED
    shrinkage into the payroll heads it stands for — the same gross-up
    Required FTE carries. Without it actual staffing sat below plan every
    week by the out-of-office share even when nothing was wrong (the first
    cut, 2026-10-14).

    A summed actual week needs EVERY LOB that plans demand that week to have
    its actual (else blank — a partial sum would read as good news). Partial
    feed weeks are excluded (`_bench_series`)."""
    lobs = _S().get("lobs") or {}
    n = len(weeks)
    out = {k: np.zeros(n) for k in ("req_plan", "stf_plan", "req_act", "stf_act")}
    req_ok, stf_ok = np.ones(n, dtype=bool), np.ones(n, dtype=bool)
    any_req, any_stf = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    plan_gap = np.zeros(n, dtype=bool)     # a LOB's planned figure is NaN
    for name in lob_names:
        d = lobs.get(name)
        if d is None or len(d["demand"]) != n:
            continue
        a = d["assumptions"]
        avail = 1 - _weekly_assumption(d["demand"], "Shrinkage %",
                                       a.get("shrinkage_pct", 32.0), n) / 100
        pf = (plans or {}).get(name)
        if pf is None:
            pf = compute_plan(d)
        planned = pf["Required FTE"].to_numpy(dtype=float)
        # Forecast contacts and no usable AHT: the engine computes 0, which
        # the grid shows as BLANK (`plan_known`). The chart drew the 0 — a
        # requirement line on the floor under a full staffing area (audit
        # 2026-12-16). Unknown here too; staffing is a fact and stays.
        try:
            _gap = aht_gap_mask(d, pf)
        except Exception:                 # noqa: BLE001 — cannot tell: draw what was computed
            _gap = np.zeros(n, dtype=bool)
        if len(_gap) == n and _gap.any():
            planned = np.where(_gap, np.nan, planned)
        # A NaN week is a hole in the plan, not "this LOB needs nobody":
        # zeroing it would drop the LOB from the summed line and let the
        # actual-coverage gate pass that week (auditor 2026-10-28).
        plan_gap |= ~np.isfinite(planned)
        out["req_plan"] += np.nan_to_num(planned)
        out["stf_plan"] += np.nan_to_num(pf["Staffed FTE"].to_numpy(dtype=float))
        needs = (planned > 0) | ~np.isfinite(planned)
        c = _bench_series("acd_weekly", "Actual Contacts", name, weeks)
        h = _bench_series("acd_weekly", "Actual AHT (sec)", name, weeks)
        if c is not None and h is not None:
            c, h = c.to_numpy(dtype=float), h.to_numpy(dtype=float)
            have = np.isfinite(c) & np.isfinite(h) & (h > 0)
            dem = d["demand"].copy()
            # Float first: a whole-number grid column is int64, and pandas 3
            # refuses a fractional actual AHT into it — which crashed both
            # pages on every rerun (auditor 2026-10-28).
            for _col in ("Fcst Override", "AHT (sec)"):
                if _col in dem.columns:
                    dem[_col] = pd.to_numeric(dem[_col], errors="coerce").astype(float)
            dem.loc[have, "Fcst Override"] = c[have]
            dem.loc[have, "AHT (sec)"] = h[have]
            act = compute_plan({**d, "demand": dem})["Required FTE"].to_numpy(dtype=float)
            out["req_act"] += np.where(have, act, 0.0)
            any_req |= have
            req_ok &= have | ~needs
        else:
            req_ok &= ~needs
        sa = _bench_series("acd_weekly", "Actual Staffed FTE", name, weeks)
        io = _bench_series("acd_weekly", "In-Office Shrink %", name, weeks)
        if sa is not None and io is not None:
            # Measured on-the-phones FTE, grossed up by the planned shrinkage
            # into payroll heads. A week planned at 100% shrinkage has no
            # payroll equivalent — blank, not infinity.
            av = (sa.to_numpy(dtype=float) * (1 - io.to_numpy(dtype=float) / 100)
                  / np.where(avail > 0, avail, np.nan))
            out["stf_act"] += np.nan_to_num(av, nan=0.0)
            any_stf |= np.isfinite(av)
            stf_ok &= np.isfinite(av) | ~needs
        else:
            stf_ok &= ~needs
    out["req_act"] = np.where(req_ok & any_req, out["req_act"], np.nan)
    out["stf_act"] = np.where(stf_ok & any_stf, out["stf_act"], np.nan)
    out["req_plan"] = np.where(plan_gap, np.nan, out["req_plan"])
    return out


PLAN_BASIS_NOTE = (
    "**Required — planned** and **Staffing — planned** are the Capacity Plan's "
    "Required FTE and Staffed FTE rows, unchanged. **Required — actual** is the "
    "plan's own math on the calls and handle time that actually arrived. "
    "**Staffing — actual** is what the ACD measured on the phones (staffed time "
    "minus AUX), divided by (1 − that week's planned shrinkage) so it is in the "
    "same heads as the plan.")


CPM_MIN_WEEKS = 8    # same discipline as attrition/seasonality: few weeks = noise


def measured_cpm(lob: str) -> tuple[float, int] | None:
    """(annualized actual CPM, weeks used) for one LOB, from the weeks that have
    BOTH an actual membership figure and actual contacts from the WFM feed:

        CPM_actual = Σ actual contacts × 52 ÷ Σ actual members (per week)

    That is the same definition the model uses in reverse (weekly calls =
    Members × CPM ÷ 52), so it is a like-for-like check on the entered CPM.
    None when the inputs aren't there. Caller must respect CPM_MIN_WEEKS."""
    lobs = _S().get("lobs") or {}
    if lob not in lobs:
        return None
    dem = lobs[lob]["demand"]
    weeks = dem["Week"].tolist()
    # An own-base LOB measures against ITS OWN actual membership — the org
    # series is the wrong denominator for it by definition.
    _sess = (None if _lob_owns_members(lobs[lob].get("assumptions"))
             else _S().get("members_actual"))
    if _sess is not None and len(_sess) == len(weeks):
        m_act = pd.Series(np.asarray(_sess, dtype=float), index=dem.index)
    elif "Members (actual)" in dem.columns:
        m_act = pd.to_numeric(dem["Members (actual)"], errors="coerce")
    else:
        return None
    contacts = _bench_series("acd_weekly", "Actual Contacts", lob, weeks)
    if contacts is None:
        return None
    c = pd.to_numeric(pd.Series(contacts.values, index=dem.index), errors="coerce")
    mask = m_act.notna() & c.notna() & (m_act > 0) & (c > 0)
    if not mask.any():
        return None
    tot_m = float(m_act[mask].sum())
    if tot_m <= 0:
        return None
    return (float(c[mask].sum()) * WEEKS_PER_YEAR / tot_m, int(mask.sum()))


CPM_TREND_MIN_WEEKS = 26   # a trend needs ~half a year; 8 weeks is noise, not drift


CPM_TREND_DAMPING = 0.98   # Holt-style φ: projected week k moves by slope × Σφ^j (j≤k).


def cpm_weekly_actuals(lob: str) -> pd.DataFrame | None:
    """Per-week measured CPM for one LOB, DESEASONALIZED.

    measured CPM(w) = actual contacts(w) × 52 ÷ actual members(w), then divided
    by that week's seasonality index — otherwise a linear fit would mistake the
    seasonal shape ("December runs hot") for a genuine drift in calls-per-member.
    Returns columns [i, Week, cpm, cpm_deseas]; None when there is nothing to
    measure."""
    lobs = _S().get("lobs") or {}
    if lob not in lobs:
        return None
    dem = lobs[lob]["demand"]
    weeks = dem["Week"].tolist()
    contacts = _bench_series("acd_weekly", "Actual Contacts", lob, weeks)
    if contacts is None:
        return None
    # Org-wide series is the source of truth: the sidebar (which fits the trend
    # for the rollover panel) renders BEFORE apply_global_members() mirrors it
    # into the demand frames, so reading session state avoids a stale-frame
    # miss. An own-base LOB reads its OWN column instead — the org series is
    # the wrong denominator for it by definition.
    _sess = (None if _lob_owns_members(lobs[lob].get("assumptions"))
             else _S().get("members_actual"))
    if _sess is not None and len(_sess) == len(weeks):
        m = np.asarray(_sess, dtype=float)
    elif "Members (actual)" in dem.columns:
        m = pd.to_numeric(dem["Members (actual)"], errors="coerce").to_numpy(dtype=float)
    else:
        return None
    c = pd.to_numeric(pd.Series(contacts.values), errors="coerce").to_numpy(dtype=float)
    seas = (effective_seasonality(dem, lobs[lob].get("assumptions"))
            .replace(0, np.nan).to_numpy(dtype=float))
    ok = (~np.isnan(m)) & (~np.isnan(c)) & (m > 0) & (c > 0)
    if not ok.any():
        return None
    idx = np.arange(len(weeks))
    cpm = np.full(len(weeks), np.nan)
    cpm[ok] = c[ok] * WEEKS_PER_YEAR / m[ok]
    out = pd.DataFrame({"i": idx[ok], "Week": np.array(weeks)[ok],
                        "cpm": cpm[ok], "cpm_deseas": cpm[ok] / seas[ok]})
    return out if not out.empty else None


def fit_cpm_trend(lob: str) -> dict | None:
    """Least-squares linear fit on DESEASONALIZED weekly measured CPM.

    Returns {level, slope_per_week, slope_per_year, pct_per_year, weeks, r2,
    last_fitted} — a description of what HAS been happening, not a forecast.
    None when there is nothing to fit. Caller must respect
    CPM_TREND_MIN_WEEKS; a slope from a handful of weeks is noise."""
    d = cpm_weekly_actuals(lob)
    if d is None or len(d) < 3:
        return None
    x = d["i"].to_numpy(dtype=float)
    y = d["cpm_deseas"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res = float(((y - fitted) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    level = float(y.mean())
    return {"level": level,
            "slope_per_week": float(slope),
            "slope_per_year": float(slope) * WEEKS_PER_YEAR,
            "pct_per_year": (float(slope) * WEEKS_PER_YEAR / level * 100
                             if level > 0 else 0.0),
            "weeks": int(len(d)),
            "r2": float(r2),
            "last_fitted": float(slope * x[-1] + intercept),
            "last_i": int(x[-1])}


def project_cpm(trend: dict, n_weeks: int) -> np.ndarray:
    """Project next year's per-week CPM from a fitted trend, with **damped**
    slope (φ = CPM_TREND_DAMPING): week k gets level + slope × Σφ^j, j<k. The
    damping means a steep short-run slope flattens out instead of running away
    over 52 weeks — the projection continues the drift with decreasing
    confidence, which is the honest shape for a driver forecast.

    Starts from the trend's LAST FITTED value (where the drift has got to), not
    the raw last observation (which carries that week's noise)."""
    phi, start, slope = CPM_TREND_DAMPING, trend["last_fitted"], trend["slope_per_week"]
    out = np.empty(n_weeks, dtype=float)
    cum = 0.0
    for k in range(n_weeks):
        cum += phi ** (k + 1)
        out[k] = max(0.0, start + slope * cum)
    return np.round(out, 3)


ATTR_MIN_WEEKS = 8   # below this, annualizing a few weeks is noise, not signal


def _today() -> date:
    """The ONE clock read. `CP_TODAY=YYYY-MM-DD` overrides it — a test hook
    (2026-09-04), because the Hiring Advisor now plans from today and its
    hand-predicted fixtures would otherwise change answer every week."""
    env = os.environ.get("CP_TODAY")
    return date.fromisoformat(env) if env else date.today()


def _weeks_passed(weeks: list[str], today: date | None = None) -> np.ndarray:
    """True for plan weeks that have fully elapsed (their Sunday is behind
    today) — the boundary where forecast becomes history. Deliberately makes
    compute_plan clock-dependent: hindcasting past weeks on facts is the
    point (Members (actual) does the same via entered data)."""
    today = today or _today()
    return np.array([date.fromisoformat(w) + timedelta(days=7) <= today
                     for w in weeks], dtype=bool)


def outlook_mask(weeks: list[str], today: date | None = None) -> np.ndarray:
    """The weeks a STAFFING POSITION is judged on: this week through year-end
    (audit 2026-12-22, F38: on 1 September the Executive View led with a
    shortage in February). A shortage already past cannot be acted on; it is
    counted apart (`past_short_words`). A plan year that is over has nothing
    ahead, so all of it is judged — it is a record then. The ONE window for the
    verdict, the tiles, the cards, the weekly review and the published-version
    baseline they are compared with. Charts and tables keep the whole year."""
    ahead = ~_weeks_passed(list(weeks), today)
    return ahead if ahead.any() else np.ones(len(ahead), dtype=bool)


OUTLOOK_WORDS = "from this week on"


def past_short_words(n: int, any_line: bool = False) -> str:
    """"" or "4 short week(s) already past". `any_line`: the weeks were counted
    line by line, which is more than the weeks the lines TOGETHER were short, so
    the two counts are not told in the same words."""
    if not n:
        return ""
    return f"{int(n)} week(s) with a line short already past" if any_line else \
        f"{int(n)} short week(s) already past"


def _first_future(weeks: list[str], today: date | None = None) -> int:
    """Index of the first week that has NOT elapsed — the earliest week any
    plan can still act on. len(weeks) when the whole horizon is history."""
    passed = _weeks_passed(weeks, today)
    return int(np.argmax(~passed)) if (~passed).any() else len(weeks)


def measured_attrition_pct(lob_data: dict, line: str = "ft") -> tuple[float, int] | None:
    """(annualized %, weeks used) implied by the weeks where the planner entered
    an actual: Σ departures ÷ Σ headcount-at-risk × 52 × 100, against the same
    walking headcount the engine uses. None when nothing is entered.

    `line` picks the walk: "ft" reads `Attrition (actual)` against the FT
    walk, "pt" reads `PT Attrition (actual)` against the PT walk (2026-09-04).
    Each line learns from its OWN departures over its OWN base — counting
    the other line in the denominator would dilute the rate.

    Caller must respect ATTR_MIN_WEEKS: annualizing 1-2 weeks produces absurd
    figures (4 leavers out of 99 in one week annualizes to 210%). Same
    discipline as derive-seasonality, which refuses below 8 full weeks."""
    ros = lob_data["roster"]
    col, row, start_key = (("PT Attrition (actual)", "Prod HC — PT", "starting_hc_pt")
                           if line == "pt"
                           else ("Attrition (actual)", "Prod HC — FT", "starting_hc"))
    if col not in ros.columns:
        return None
    act = pd.to_numeric(ros[col], errors="coerce").to_numpy(dtype=float)
    weeks_with = ~np.isnan(act)
    if not weeks_with.any():
        return None
    hc = compute_plan(lob_data)[row].to_numpy(dtype=float)
    start_hc = np.concatenate(([float(lob_data["assumptions"].get(start_key, 0.0) or 0.0)],
                               hc[:-1]))
    at_risk = start_hc[weeks_with].sum()
    if at_risk <= 0:
        return None
    return (float(act[weeks_with].sum() / at_risk * 52 * 100), int(weeks_with.sum()))


def straddling_class_rows(nh: pd.DataFrame, weeks: list[str], new_week0: str) -> list[dict]:
    """NH classes that have NOT reached production by the end of this year's
    horizon, re-entered at the new year's week 1 with what is left of them.
    Shared by rollover and the sync-start panel so the two can never disagree.
    Each row carries `src_start` (the class's start week in the OLD year) as
    its identity.

    The carried row is the class AS IT STANDS at the boundary, read from the
    one stage rule (`class_stage_weeks`), so a plan split by rollover adds up
    to the same people as the unsplit one (audit 2026-12-14):
    - a class whose production week is the new year's FIRST week is carried
      with no weeks left (it used to be dropped: its people were in neither
      year — not in December's production, not in the new starting count);
    - a class past training is carried at the size training LEFT, with the
      training rate cleared, so that loss is neither handed back nor taken
      twice (it used to come back at its starting size);
    - a recorded Actual Grads stays with the class: it still replaces the
      modelled survivors the week the class reaches production."""
    idx = {w: i for i, w in enumerate(weeks)}
    n = len(idx)

    def _n(v, default=0.0):
        x = pd.to_numeric(v, errors="coerce")
        return float(default) if pd.isna(x) else float(x)

    rows = []
    if nh is None or nh.empty or "Class Start Week" not in nh.columns:
        return rows
    for _, r in nh.dropna(subset=["Class Start Week"]).iterrows():
        if r["Class Start Week"] not in idx:
            continue
        size = _n(class_size(r))
        if size <= 0:
            continue                  # half-typed or cancelled: nothing to carry
        stg = class_stage_weeks(r, weeks, idx)
        if stg is None:
            continue                  # no stage weeks: not a class this year either
        _start, nest, grad = stg
        if grad < n:
            continue                  # reached production inside the old year
        rem = grad - n                # 0 = production in the new year's first week
        rem_tr = max(0, nest - n)
        tr_attr = _n(r.get("Training Attr %"))
        actual = pd.to_numeric(r.get("Actual Grads"), errors="coerce")
        if rem_tr == 0:
            # training is over: carry who is in nesting — what training left,
            # or the recorded graduates when more of them made it (the same
            # figure the unsplit year counts, `class_nesting_size`)
            size, tr_attr = class_nesting_size(r, size), 0.0
        if pd.notna(actual) and float(actual) > size:
            size = float(actual)      # a record above its own seats: named elsewhere
        rows.append({
            "src_start": str(r["Class Start Week"]),
            "Class Start Week": new_week0,
            # the size the class counts with; the remaining weeks already
            # carry its Actual End Date, so neither of those columns is carried
            "Class Size": round(float(size), 4),
            "Training Wks": float(rem_tr),
            "Coaching Wks": float(rem - rem_tr),
            "Training Attr %": tr_attr,
            "Coaching Attr %": _n(r.get("Coaching Attr %")),
            "Actual Grads": float(actual) if pd.notna(actual) else np.nan,
        })
    return rows


def _stored_rows(rows: list[dict]) -> list[dict]:
    """JSON-safe copy of carried rows (NaN → None) for the assumptions dict."""
    return [{k: (None if _is_blank(v) else v) for k, v in r.items()} for r in rows]


def _row_matches(row, stored: dict) -> bool:
    """A grid row equals a stored carried row on every grid field (blank- and
    float-tolerant). `src_start` is identity, not a grid field."""
    if not all(_cells_equal(row.get(k), v) for k, v in stored.items() if k != "src_start"):
        return False
    # A carried row is stored without the two columns added 2026-12-14; a
    # value typed in either one makes the row the planner's, not an untouched
    # carry that sync may replace.
    return all(_is_blank(row.get(c)) for c in (CLASS_REVISED_COL, CLASS_END_COL)
               if c not in stored)


def _start_from_walk(value: float, line: str, word: str, prior: int, notes: list) -> float:
    """A new year's starting count from the prior year's last week. A walk
    that ends BELOW ZERO (more recorded departures than people) starts at 0,
    and says so: a negative start broke the browser page outright."""
    if value >= 0:
        return float(value)
    notes.append(f"**{line}** ends {prior} at {value:.1f} {word} agents, so it starts at 0 — "
                 f"check its departures and transfers in {prior}")
    return 0.0


def roll_over_plan(cpm_seed: dict | None = None) -> list[str]:
    """Seed next year's working plan from the current one. Carry rules:
    ending production HC → starting HC; year-end members → starting members
    (planner enters the new year-end target); last CPM/AHT carry everywhere
    (step-change semantics, same as their forward-fill); the seasonality shape
    copies positionally (both years start at their own week 1); the final
    LOA level stays out until edited back down; Transfers and Fcst Override
    reset; NH classes whose grads land beyond this year's horizon re-enter at
    week 1 with their remaining training/coaching weeks (stage attrition kept
    only for stages with weeks remaining — survivors of a finished stage
    aren't attrited twice). Touches only the working plan — published
    snapshots are untouched until the new year is itself published.
    Returns what the planner must be told (a start that had to be floored)."""
    notes: list[str] = []
    # A new year is always a FULL year — never a legacy short horizon carried
    # forward, which nothing could fix once the slider was retired (auditor
    # 2026-10-28).
    yr, n = plan_year(), WEEKS_PER_YEAR
    new_weeks = [w.isoformat() for w in week_starts(n, yr + 1)]
    new_lobs = {}
    for name, d in _S().lobs.items():
        plan = compute_plan(d)
        dem, ros, nh = d["demand"], d["roster"], d["nh"]

        def last(col, df=dem, blank=0.0):
            v = pd.to_numeric(df[col], errors="coerce").iloc[-1]
            return float(v) if pd.notna(v) else blank

        _seed = (cpm_seed or {}).get(name)
        # DEMAND DRIVERS START CLEAN (user decision 2026-08-10: "I want it to
        # start as mostly a clean slate"). Carrying last year's CPM, AHT and
        # seasonality forward made the new year LOOK planned before anyone had
        # thought about it — a full set of numbers nobody chose, which is worse
        # than an obviously empty one. Supply is different and still carries:
        # ending headcount, supervisors/leads and in-flight classes are FACTS
        # about January, not assumptions to revisit.
        #
        # CPM 0 is the app's own "no demand yet" signal — compute_plan guards
        # CPM <= 0 to a zero forecast and the Budget page says so in words.
        # Seasonality resets to the neutral 1.0; "Derive from ACD actuals"
        # rebuilds a real curve in one click, from more history than last year
        # had. The measured CPM TREND seed still wins when the planner opts in,
        # because that is evidence rather than habit.
        new_dem = pd.DataFrame({
            "Week": new_weeks,
            "Members": [last("Members")] * n,   # apply_global_members re-spreads
            "Members (actual)": [np.nan] * n,   # last year's membership is history
            "CPM": (list(np.resize(_seed, n)) if _seed is not None
                    else [0.0] * n),
            "Seasonality": [1.0] * n,
            "Fcst Override": [np.nan] * n,
            "AHT (sec)": [0.0] * n,
            # Shrinkage CARRIES, unlike the volume drivers. Clearing it has no
            # safe empty value: 0% would silently understate Required FTE all
            # year, which is the one direction a staffing model must never
            # guess in. It is also an operating reality that does not reset on
            # Jan 1 — closer to the LOA level than to next year's CPM.
            # A blank final week carries what the engine actually used for it
            # (the scalar fallback in `_weekly_assumption`), never 0%.
            "Shrinkage %": [last("Shrinkage %", blank=float(
                d["assumptions"].get("shrinkage_pct", 32.0)))] * n,
            SEAS_GEN_COL: [np.nan] * n,       # last year's curve does not carry
        })
        new_ros = pd.DataFrame({
            "Week": new_weeks,
            "LOA": [last("LOA", ros)] * n,
            # Mentors RESET, like Transfers — they no longer forward-fill
            # (2026-08-02), so carrying December's level would spread one week's
            # value across all 52 of the new year, which is the very filling
            # that was just removed. Classes straddling Dec 31 do re-enter at
            # week 1 below, so their mentor weeks are re-entered with them.
            "Mentors": [0.0] * n,
            "NH Lab HC": [0.0] * n,               # typed per week, like Mentors
            "Transfers +/-": [0.0] * n,
            "Attrition (actual)": [np.nan] * n,   # last year's departures are history
            "PT Hires +/-": [0.0] * n,            # bounded events reset with Transfers
            "PT Attrition (actual)": [np.nan] * n,

            "Supervisors": [last("Supervisors", ros)
                            if "Supervisors" in ros.columns else 0.0] * n,
            "Leads/Project": [last("Leads/Project", ros)
                              if "Leads/Project" in ros.columns else 0.0] * n,
        })
        nh_rows = straddling_class_rows(nh, dem["Week"].tolist(), new_weeks[0])
        a = dict(d["assumptions"])
        a[SEAS_SOURCE_KEY] = "manual"         # the generated curve was cleared
        a.pop(WEEK_NOTES_KEY, None)           # last year's week notes stay there
        # The rows carried in, remembered so a later sync can tell an
        # untouched carried class (replace) from one the planner edited (keep).
        a["carried_classes"] = _stored_rows(nh_rows)
        # Ending FULL-TIME walk seeds the new year's FT count; the flat PT
        # count rides along unchanged in the assumptions copy.
        a["starting_hc"] = _start_from_walk(float(plan["Prod HC — FT"].iloc[-1]), name,
                                            "full-time", yr, notes)
        # Remember WHERE the start came from, so the new year can say when the
        # old one has moved on (sync-start panel, 2026-09-15). The version the
        # session had loaded — None if this plan was never published, in which
        # case there is nothing to compare against later.
        a["start_sync_year"] = yr
        a["start_sync_version"] = (int(_S().loaded_version)
                                   if _S().get("loaded_version") is not None
                                   else None)
        # PT walks too (2026-09-04): its ending count seeds the new year, the
        # way the FT walk's does — identical to the old carry when inert.
        a["starting_hc_pt"] = _start_from_walk(float(plan["Prod HC — PT"].iloc[-1]), name,
                                               "part-time", yr, notes)
        if _lob_owns_members(a):
            # Same carry rule as the org-wide pair: year-end becomes the new
            # start, and the planner enters the new year-end target.
            a["members_start_own"] = members_year_end(name)
            a["members_end_own"] = a["members_start_own"]
        a.pop(MEMBERS_MONTHLY_OWN, None)           # months belong to their year,
        #                                            whether or not the line uses them now
        new_lobs[name] = {
            "demand": new_dem, "roster": new_ros,
            "nh": pd.DataFrame(nh_rows, columns=list(nh.columns)),
            "assumptions": a,
        }
    _S().lobs = new_lobs
    _S().plan_year = yr + 1
    _S().n_weeks = n
    me = members_year_end()          # December's forecast when months were typed
    _S().members_start = me
    _S().members_end = me   # planner enters the new year-end forecast
    _S()[MEMBERS_MONTHLY_KEY] = None   # months belong to their year
    _S().loaded_version = None   # unpublished until the team publishes it
    _S()["members_actual"] = None   # new year: no actuals yet
    _purge_assumption_widgets()
    return notes


# ----------------------------------------------------------------------
# Hiring Advisor — greedy solvers over compute_plan
# ----------------------------------------------------------------------
def recommend_classes(lob_data: dict, template: dict, today: date | None = None
                      ) -> tuple[list[dict], list[dict]]:
    """Greedy class plan: find the first red week, back a class start up by the
    pipeline lead time (training + coaching), size it net of stage attrition
    AND ramp-start productivity (a grad's week-one contribution, not their
    eventual one), simulate, repeat until green or infeasible.

    Class starts respect the LOB's hiring cadence (`class_gap_weeks`, per-LOB —
    trainers/facilitators run monthly-ish cohorts, not a class every week; user
    2026-07-14): starts sit at least `gap` weeks from every other class on the
    calendar (including classes already in the plan), so each class is sized to
    carry EVERY red week until the next slot can land grads. A start that has
    to slide later than a red week makes that week uncoverable-at-cadence —
    reported, never quietly covered by an unsustainable extra class. gap=0
    reproduces the unconstrained per-week behavior.

    A class below the LOB's minimum size (`class_min_size`, default 1 = off)
    is never recommended — a cohort has facilitator/classroom economics (user
    2026-07-14): a sub-minimum need FOLDS into the previous recommended class
    when the max allows (same bodies, earlier landing, one fewer trainer
    event, exact seats), otherwise the stretch is DEFERRED — reported
    why="min" for OT/interims — until the accumulated need justifies a cohort.

    `one_class_at_a_time` (per-LOB, default off; user 2026-07-14 — the main
    line has ONE training team): a new class cannot start until the previous
    one has fully graduated (training + nesting), so starts space by the
    class's whole pipeline length — tracked from the template/each planned
    row's own weeks, so a longer curriculum automatically stretches the
    calendar. Class size limits come from `class_max_size` (per-LOB, default
    12) with `class_min_size` clamped under it.

    Plans from TODAY (2026-09-04, user: "the hiring advisor suggests classes
    for dates that have already passed"): no start is ever placed in an
    elapsed week, so a red week whose class would have had to start already
    is reported why="lead" — the lead time now runs from today, not from
    week 1 — and a red week that has itself elapsed is why="past": history
    the page names, never something to cover.

    Returns (recommended class rows, uncoverable shortfalls). Uncoverable
    entries carry why="lead" (inside the pipeline lead time), why="cadence"
    (no calendar-legal start lands grads in time), why="min" (need too
    small for a cohort), or why="past" (already happened); the first three
    need interims or OT."""
    work = {"demand": lob_data["demand"], "roster": lob_data["roster"],
            "nh": lob_data["nh"].copy(), "assumptions": dict(lob_data["assumptions"])}
    a = work["assumptions"]
    gap = int(a.get("class_gap_weeks", 4) or 0)
    one_at_a_time = bool(a.get("one_class_at_a_time", False))
    tr, co = int(template["training_wks"]), int(template["coaching_wks"])
    lead = tr + co
    survival = ((1 - template["training_attr"] / 100)
                * (1 - template["coaching_attr"] / 100))
    prod0 = (float(a.get("ramp_start_pct", 60.0)) / 100
             if int(a.get("ramp_weeks", 0) or 0) > 0 else 1.0)
    eff = max(survival * prod0, 1e-6)   # effective week-one FTE per seat hired
    max_size = float(a.get("class_max_size", 12) or 12)
    min_size = min(max(1, int(a.get("class_min_size", 1) or 1)), int(max_size))
    # The stretch a class must carry alone: until the next legal start's grads
    # can land — one-at-a-time pushes that to a full pipeline length away.
    eff_gap = max(gap, lead) if one_at_a_time else gap
    weeks = work["demand"]["Week"].tolist()
    idx = {w: i for i, w in enumerate(weeks)}
    # Classes already in the plan occupy the training calendar too — each with
    # its OWN pipeline length (coerced: dynamic-editor rows may be half-typed).
    starts, occupied = [], []
    for _, r0 in work["nh"].iterrows():
        w0 = str(r0.get("Class Start Week"))
        if w0 in idx:
            ln = pd.to_numeric(pd.Series([r0.get("Training Wks"),
                                          r0.get("Coaching Wks")]),
                               errors="coerce").fillna(0).sum()
            starts.append(idx[w0])
            occupied.append((idx[w0], idx[w0] + max(int(ln), 1)))
    starts.sort()

    def _legal(x: int) -> bool:
        if gap and any(abs(x - p) < gap for p in starts):
            return False
        if one_at_a_time and any(x + lead > o_s and x < o_e
                                 for o_s, o_e in occupied):
            return False
        return True

    recs, uncoverable = [], []
    earliest = _first_future(weeks, today)   # no class starts in the past
    net0 = compute_plan(work)["Net FTE"].to_numpy()
    for i in range(min(earliest, len(net0))):
        if net0[i] < -0.05:
            uncoverable.append({"week": weeks[i], "short": round(float(-net0[i]), 1),
                                "why": "past"})
    scan_from = earliest
    for _ in range(60):                 # backstop, not a real bound
        net = compute_plan(work)["Net FTE"].to_numpy()
        red = [i for i in range(scan_from, len(net)) if net[i] < -0.05]
        if not red:
            break
        i = red[0]
        s = i - lead                    # latest start whose grads land by week i
        if s < earliest:
            uncoverable.append({"week": weeks[i], "short": round(float(-net[i]), 1),
                                "why": "lead"})
            scan_from = i + 1
            continue
        while not _legal(s):            # slide later until the calendar is legal
            s += 1
        land = s + lead
        if land >= len(net):            # no legal start lands inside the horizon
            for j in red:
                uncoverable.append({"week": weeks[j], "short": round(float(-net[j]), 1),
                                    "why": "cadence"})
            break
        for j in red:                   # red weeks this class can no longer reach
            if j < land:
                uncoverable.append({"week": weeks[j], "short": round(float(-net[j]), 1),
                                    "why": "cadence"})
        # Size for the deepest shortfall in the stretch this class carries alone
        # (until the next calendar-legal slot could land grads).
        carry_end = min(land + eff_gap, len(net)) if eff_gap else land + 1
        window_red = [j for j in range(land, carry_end) if net[j] < -0.05]
        if not window_red:
            scan_from = land            # its stretch is green — no class needed yet
            continue
        depth = max(float(-net[j]) for j in window_red)
        need = float(np.ceil(depth / eff))
        if need < min_size:
            prev = recs[-1] if recs else None
            if prev is not None and prev["Class Size"] + need <= max_size:
                # Fold the sliver into the previous cohort: same bodies land
                # earlier, one fewer trainer event, exact seats.
                prev["Class Size"] += need
                work["nh"].loc[prev["_nh_i"], "Class Size"] = prev["Class Size"]
                prev["carries_to"] = weeks[window_red[-1]]
                scan_from = land
                continue
            for j in window_red:    # defer until the need justifies a cohort
                uncoverable.append({"week": weeks[j], "short": round(float(-net[j]), 1),
                                    "why": "min"})
            scan_from = carry_end
            continue
        size = float(min(max_size, need))
        row = {"Class Start Week": weeks[s], "Class Size": size,
               "Training Wks": float(tr), "Coaching Wks": float(co),
               "Training Attr %": float(template["training_attr"]),
               "Coaching Attr %": float(template["coaching_attr"]),
               "Actual Grads": np.nan}
        work["nh"] = pd.concat([work["nh"], pd.DataFrame([row])], ignore_index=True)
        starts.append(s)
        occupied.append((s, s + max(lead, 1)))
        recs.append({**row, "_nh_i": len(work["nh"]) - 1, "lands": weeks[land],
                     "covers": weeks[window_red[0]],
                     "carries_to": weeks[window_red[-1]]})
        scan_from = land
    return recs, uncoverable


def shortfall_windows(lob_data: dict, today: date | None = None) -> list[dict]:
    """Contiguous red-week windows for one LOB: start/end, deepest shortfall,
    whole-agent cover size, and whether the window overlaps LOA weeks (the
    'someone went out — do we need an interim?' case).

    Future weeks only (2026-09-04): an interim cannot be booked for a week
    that has passed, so a window is clipped to start at the first future
    week and one entirely in the past is not a window at all. The page
    counts elapsed short weeks separately, as history."""
    plan = compute_plan(lob_data)
    net = plan["Net FTE"].to_numpy()
    weeks = plan["Week"].tolist()
    earliest = _first_future(weeks, today)
    loa = pd.to_numeric(lob_data["roster"]["LOA"], errors="coerce").fillna(0).to_numpy()
    a = lob_data["assumptions"]
    # An arriving interim ramps on this line — size the pull so even week-one
    # (starting-productivity) coverage fills the hole.
    t_prod0 = (float(a.get("transfer_ramp_start_pct", 75.0)) / 100
               if int(a.get("transfer_ramp_weeks", 2) or 0) > 0 else 1.0)
    out, i = [], earliest
    while i < len(net):
        if net[i] < -0.05:
            j = i
            while j + 1 < len(net) and net[j + 1] < -0.05:
                j += 1
            depth = float(-net[i:j + 1].min())
            out.append({"start_i": i, "end_i": j, "start": weeks[i], "end": weeks[j],
                        "depth": round(depth, 1),
                        "agents": int(np.ceil(depth / t_prod0 - 1e-9)),
                        "loa_linked": bool((loa[i:j + 1] > 0).any())})
            i = j + 1
        else:
            i += 1
    return out


def donor_after_pull(donor_data: dict, start_i: int, end_i: int, n_agents: int
                     ) -> float:
    """Donor LOB's worst-week Net if `n_agents` are pulled for the window
    (temporary transfer out at start, back the week after end)."""
    ros = donor_data["roster"].copy()
    t = pd.to_numeric(ros["Transfers +/-"], errors="coerce").fillna(0) \
          .to_numpy(dtype=float).copy()   # to_numpy can be a read-only view (CoW)
    t[start_i] -= n_agents
    if end_i + 1 < len(t):
        t[end_i + 1] += n_agents
    ros["Transfers +/-"] = t
    sim = dict(donor_data); sim["roster"] = ros
    return float(compute_plan(sim)["Net FTE"].min())


def apply_interim(spec_lob: str, donor_lob: str, start_i: int, end_i: int,
                  n_agents: int, lobs: dict | None = None) -> None:
    """Book the temporary transfer on both LOBs' rosters (working plan only)."""
    lobs = lobs if lobs is not None else _S().lobs
    for name, sign in ((spec_lob, +1), (donor_lob, -1)):
        ros = lobs[name]["roster"]
        t = pd.to_numeric(ros["Transfers +/-"], errors="coerce").fillna(0) \
              .to_numpy(dtype=float).copy()   # CoW: to_numpy may be read-only
        t[start_i] += sign * n_agents
        if end_i + 1 < len(t):
            t[end_i + 1] -= sign * n_agents
        ros["Transfers +/-"] = t


# ---- the Hiring Advisor PAGE: data and wording for both apps -------------------
ADVISOR_INTRO = (
    "Answers two questions from the current working plan. **Specialty queues:** "
    "cover a shortfall (often an LOA) with an **interim pulled from the donor "
    "LOB** — shown with what the pull does to the donor, because interims "
    "aren't free. **Donor LOB:** when must classes start, and how big, to keep "
    "every week green — accounting for training + coaching lead time, stage "
    "attrition, and the ramp (a class is sized so even week-one grads cover "
    "the hole). Apply buttons only touch the working plan.")
# The engine grew two supply inputs while this page was hidden — the solver
# sizes against the Net FTE they produce, but two judgment calls stay with
# the planner, so the page says them rather than let them surprise.
ADVISOR_CAVEATS = (
    "ℹ️ Two things the solver deliberately leaves to you: a shortfall "
    "caused by **Mentors** weeks is a bounded coaching window — cover it "
    "with an interim, not a permanent class. And if a recommended class "
    "will also be typed into **NH Lab HC** while nesting, remember the "
    "lab column already adds partial capacity for those weeks — sizing "
    "was computed without it, so keep the two in view together.")
ADVISOR_DONOR_LABEL = "Donor / hiring LOB"
ADVISOR_DONOR_HELP = "Interims transfer out of here; new-hire classes are planned here."
ADVISOR_CLASS_NOTE = ("Recommendations reflect the plan as it stands — apply interims "
                      "first and these update to cover the backfill too.")
# The class template: (key, label, min, max, step, fallback, the class-grid
# column whose last typed value seeds it).
ADVISOR_TEMPLATE_FIELDS = [
    dict(key="training_wks", label="Training wks", kind="int", min=1, max=20, step=1,
         default=6, column="Training Wks"),
    dict(key="coaching_wks", label="Coaching wks", kind="int", min=0, max=20, step=1,
         default=2, column="Coaching Wks"),
    dict(key="training_attr", label="Training attr %", kind="float", min=0.0, max=50.0,
         step=1.0, default=10.0, column="Training Attr %"),
    dict(key="coaching_attr", label="Coaching attr %", kind="float", min=0.0, max=50.0,
         step=1.0, default=5.0, column="Coaching Attr %"),
]
_REC_ONLY_KEYS = ("covers", "lands", "carries_to", "_nh_i")


def advisor_template(donor: str, lobs: dict | None = None) -> dict:
    """The class template the page opens with: the donor's LAST typed class
    for each field, else the fallback — clamped to the field's range."""
    lobs = lobs if lobs is not None else _S().lobs
    nh = lobs[donor]["nh"]
    out = {}
    for f in ADVISOR_TEMPLATE_FIELDS:
        v = (pd.to_numeric(nh[f["column"]], errors="coerce").dropna()
             if f["column"] in nh else [])
        val = float(v.iloc[-1]) if len(v) else float(f["default"])
        val = min(max(val, f["min"]), f["max"])
        out[f["key"]] = int(val) if f["kind"] == "int" else val
    return out


def advisor_view(donor: str | None = None, template: dict | None = None,
                 lobs: dict | None = None) -> dict:
    """Everything the Hiring Advisor page shows, for one donor line: interim
    proposals with what each pull does to the donor, and the class plan with
    every reason a short week could not be covered. Both apps draw this;
    neither words or computes any of it. Pure — nothing in the plan changes."""
    lobs = lobs if lobs is not None else _S().lobs
    names = list(lobs)
    if not names:
        return {"status": "empty", "message": "There are no lines of business in this plan."}
    if donor not in lobs:
        donor = _default_lob(names)
    tmpl = dict(advisor_template(donor, lobs))
    tmpl.update({k: v for k, v in (template or {}).items() if k in tmpl})

    # ---- interims for the specialty queues ------------------------------------
    interims, past_short = [], []
    for name in names:
        if name == donor:
            continue
        # Elapsed short weeks are history — named, never proposed for an
        # interim (user 2026-09-04: "interims for dates that already passed").
        pl = compute_plan(lobs[name])
        n_past = int(((pl["Net FTE"].to_numpy() < -0.05)
                      & _weeks_passed(pl["Week"].tolist())).sum())
        if n_past:
            past_short.append(f"{name} ({n_past})")
        for w, win in enumerate(shortfall_windows(lobs[name])):
            donor_worst = donor_after_pull(lobs[donor], win["start_i"],
                                           win["end_i"], win["agents"])
            ok = donor_worst >= 0
            tag = " · overlaps LOA" if win["loa_linked"] else ""
            interims.append({
                "lob": name, "n": w, "start_i": win["start_i"], "end_i": win["end_i"],
                "agents": win["agents"], "affordable": ok, "donor_worst": donor_worst,
                "text": (f"**{name}** — short **{win['depth']}** FTE, {win['start'][5:]} → "
                         f"{win['end'][5:]}{tag}. Interim: **{win['agents']} agent(s)** from "
                         f"{donor} for the window → {donor} worst-week Net becomes "
                         f"**{donor_worst:+.1f}** "
                         + ("(pull is affordable at the current plan)." if ok else
                            f"(**{donor} goes short** — pair the pull with the class "
                            "plan below).")),
                "button": (f"Apply interim: {win['agents']} → {name} "
                           f"({win['start'][5:]}–{win['end'][5:]})")})

    # ---- class plan for the donor LOB ---------------------------------------------
    da = lobs[donor]["assumptions"]
    gap = int(da.get("class_gap_weeks", 4) or 0)
    min_sz = int(da.get("class_min_size", 1) or 1)
    max_sz = int(da.get("class_max_size", 12) or 12)
    one_att = bool(da.get("one_class_at_a_time", False))
    lead = int(tmpl["training_wks"]) + int(tmpl["coaching_wks"])
    eff_sp = max(gap, lead) if one_att else gap
    cadence = f"≥ {gap} weeks between class starts" if gap else "unconstrained"
    cadence_text = (
        f"Hiring cadence: **{cadence}**"
        + (f" · **one class at a time** (pipeline {lead} wks, so starts "
           f"effectively ≥ {eff_sp} apart)" if one_att else "")
        + f" · **class size {min_sz}–{max_sz} seats**"
        + " — set per LOB in the assumptions (external-hire pipelines and short "
        "internal ramp-ups run on different calendars). Each class is sized "
        "to carry every red week until the next slot can land grads; "
        "sub-minimum needs fold into the previous class or wait for a "
        "justifiable cohort.")
    recs, uncoverable = recommend_classes(lobs[donor], tmpl)

    def _weeks(why):
        return ", ".join(f"{u['week'][5:]} ({u['short']} FTE)"
                         for u in uncoverable if u.get("why") == why)

    n_past_u = sum(u.get("why") == "past" for u in uncoverable)
    warnings = []
    if _weeks("lead"):
        warnings.append("Shortfalls **inside the pipeline lead time from today** — a "
                        "class would have had to start already; cover with interims/OT: "
                        + _weeks("lead"))
    if _weeks("cadence"):
        warnings.append(f"Shortfalls **between cadence slots** — at ≥ {eff_sp} weeks "
                        "between class starts"
                        + (" (one class at a time)" if one_att else "")
                        + ", no class can land grads in time; cover with interims/OT "
                        "(or shorten the cadence in the assumptions): " + _weeks("cadence"))
    if _weeks("min"):
        warnings.append(f"Shortfalls **below the minimum class size** ({min_sz} seats) "
                        "— not enough need for a cohort yet (slivers fold into an "
                        "earlier class when the max allows); cover with interims/OT, "
                        "or lower the minimum in the assumptions: " + _weeks("min"))
    frame = pd.DataFrame([{
        "Start": r["Class Start Week"], "Size": r["Class Size"],
        "Grads land": r.get("lands", r["covers"]),
        "First red covered": r["covers"][5:],
        "Carries through": r.get("carries_to", r["covers"])[5:],
    } for r in recs])
    total = sum(r["Class Size"] for r in recs)
    return {
        "status": "ok", "title": "Hiring Advisor", "intro": ADVISOR_INTRO,
        "caveats": ADVISOR_CAVEATS, "donor": donor, "donor_options": names,
        "interim_title": "Interim coverage — specialty queues",
        "interims": interims,
        "interims_none": ("" if interims else
                          "No upcoming specialty shortfalls — nothing to cover."),
        "past_short": ("Short weeks already elapsed — history, not planned here: "
                       + ", ".join(past_short) + "." if past_short else ""),
        "class_title": f"New-hire class plan — {donor}", "class_note": ADVISOR_CLASS_NOTE,
        "template": tmpl, "cadence": cadence_text,
        "past_note": (f"{n_past_u} short week(s) already elapsed — history, not "
                      "planned here (classes are only recommended from this week on)."
                      if n_past_u else ""),
        "warnings": warnings, "frame": frame, "recs": recs, "uncoverable": uncoverable,
        "summary": (f"**{len(recs)} class(es), {total:.0f} seats** "
                    f"(lead time {lead} wks + ramp priced in)." if recs else ""),
        "apply_label": f"Apply class plan to {donor}",
        "none": ("" if recs else f"{donor} stays green for the rest of the horizon — "
                                 "no classes needed."),
    }


def apply_class_plan(donor: str, recs: list, lobs: dict | None = None) -> str:
    """Add the recommended classes to the donor's class grid (working plan
    only). Returns what to say; '' when there was nothing to add."""
    lobs = lobs if lobs is not None else _S().lobs
    if not recs or donor not in lobs:
        return ""
    rows = pd.DataFrame([{k: v for k, v in r.items() if k not in _REC_ONLY_KEYS}
                         for r in recs])
    lobs[donor]["nh"] = pd.concat([lobs[donor]["nh"], rows], ignore_index=True)
    return (f"{len(recs)} class(es) added to {donor} — review on the "
            "Capacity Plan page, then publish.")


# ---- Hiring Scenarios: try class changes against staffing and the headcount budget ----
# The page that replaced the Hiring Advisor (user, 2026-12-12): no solver. A
# planner edits a COPY of one line's classes and both apps show what that does
# to staffing and to the headcount budget. Nothing here changes the plan until
# `apply_hiring_scenario`; `compute_plan` is the only arithmetic.
HIRING_SCENARIOS_PAGE = "Hiring Scenarios"
HIRING_SCENARIOS_INTRO = (
    "Try a hiring change before you make it. Edit the classes below — make one bigger, add "
    "one, move its start week — and see what it does to staffing and to the headcount "
    "budget. Nothing changes in the plan until you apply the scenario.")
SCENARIO_HC_DEFINITION = (
    "Headcount here = **agents in production + new hires in training or nesting**, averaged "
    "over the month's weeks (a week belongs to the month its Wednesday is in). Leads, "
    "supervisors and other support roles are **not** counted. Difference = headcount − "
    "budget: positive means more people than budgeted.")
SCENARIO_CLASSES_NOTE = (
    "This is a copy of the line's classes. **Class Size** is how many people start; change it, "
    "change the start week, add a row or remove one. A class with **Actual Grads** typed has "
    "already graduated, so its size no longer moves the plan.")
SCENARIO_ADD_LABEL = "Add to every class that has not started"
SCENARIO_ADD_HELP = ("Adds this many seats (or removes them, if negative) to each class whose "
                     "start week has not passed. Classes already running are left alone.")
SCENARIO_NEW_CLASS_LABEL = "Add a class"
SCENARIO_RESET_LABEL = "Reset to the plan's classes"
SCENARIO_APPLY_LABEL = "Apply scenario to the working plan"
SCENARIO_FACT_COLS = ["Measure", "Plan now", "Scenario", "Change"]
SCENARIO_BUDGET_COLS = ["Budget HC", "Plan HC", "Scenario HC", "Plan − budget",
                        "Scenario − budget", "Scenario − plan"]
SCENARIO_BUDGET_FORMATS = {"Approved budget": "{:,.1f}", "Leads in budget": "{:,.1f}",
                           "Budget HC": "{:,.1f}", "Plan HC": "{:,.1f}", "Scenario HC": "{:,.1f}",
                           "Plan − budget": "{:+,.1f}", "Scenario − budget": "{:+,.1f}",
                           "Scenario − plan": "{:+,.1f}"}
SCENARIO_WEEKLY_FORMATS = {"Required FTE": "{:,.1f}", "Staffed FTE — plan": "{:,.1f}",
                           "Staffed FTE — scenario": "{:,.1f}", "Net FTE — plan": "{:+,.1f}",
                           "Net FTE — scenario": "{:+,.1f}", "Headcount — plan": "{:,.1f}",
                           "Headcount — scenario": "{:,.1f}",
                           "In training or nesting — scenario": "{:,.1f}"}
SCENARIO_OVER_EPS = 0.05          # headcount: a smaller overage is rounding


def scenario_classes(lob: str, lobs: dict | None = None) -> pd.DataFrame:
    """A detached copy of one line's classes — what a scenario starts from."""
    lobs = lobs if lobs is not None else _S().lobs
    return _scenario_clean(lobs[lob]["nh"], lobs[lob]["nh"].columns)


def _scenario_clean(classes: pd.DataFrame, columns, keep_blank: bool = False) -> pd.DataFrame:
    """An edited class table in the plan's own shape: the plan's columns in
    order, numbers as floats, wholly blank rows dropped, a RangeIndex."""
    df = pd.DataFrame(classes).copy().reindex(columns=list(columns))
    for c in df.columns:
        if c in TEXT_GRID_COLS:
            df[c] = [None if (v is None or (isinstance(v, float) and pd.isna(v))
                              or str(v).strip() == "") else str(v) for v in df[c]]
            df[c] = df[c].astype("object")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    if keep_blank:                      # row numbers as the planner sees them
        return df.reset_index(drop=True)
    return df.dropna(how="all").reset_index(drop=True)


def _scenario_open(classes: pd.DataFrame, weeks: list[str]) -> np.ndarray:
    """True for classes a planner can still change the size of: the start week
    is on the calendar and has not passed, and no Actual Grads is typed."""
    # Hiring's OWN rule, not `_weeks_passed`: that one calls a week history
    # only once its Sunday is behind us, so on a Wednesday the class that
    # started Monday still read as "not started" (audit 2026-12-12, 1.4).
    ahead = set(_weeks_ahead(weeks))
    grads = pd.to_numeric(classes.get("Actual Grads"), errors="coerce") \
        if "Actual Grads" in classes else pd.Series(np.nan, index=classes.index)
    return np.array([(w in ahead) and pd.isna(g)
                     for w, g in zip(classes["Class Start Week"], grads)], dtype=bool)


def _weeks_ahead(weeks: list[str]) -> list[str]:
    """Plan weeks whose Monday is AFTER today: the weeks a class can still be
    scheduled to start in. The week in progress is not one of them."""
    today = _today()
    return [w for w in weeks if date.fromisoformat(w) > today]


SCENARIO_NUMBER_COLS = ("Class Size", "Training Wks", "Coaching Wks", "Training Attr %",
                        "Coaching Attr %", "Actual Grads")


def scenario_problems(lob: str, classes: pd.DataFrame, lobs: dict | None = None) -> list[str]:
    """Why a scenario cannot be applied, one sentence per class, by row. A
    wholly blank row is the add-row and is no problem; any other row must be a
    class the engine would count: a start week ON this plan's calendar, a size
    above 0, at least one stage length, and finite numbers. A planner may keep
    building with problems on screen — only Apply is refused."""
    lobs = lobs if lobs is not None else _S().lobs
    weeks = set(lobs[lob]["demand"]["Week"].astype(str))
    out = []
    df = _scenario_clean(classes, lobs[lob]["nh"].columns, keep_blank=True)
    for i, r in df.iterrows():
        if r.isna().all():
            continue                    # the add-row
        why = []
        wk = r.get("Class Start Week")
        wk = None if (wk is None or pd.isna(wk) or not str(wk).strip()) else str(wk)
        nums = {c: pd.to_numeric(r.get(c), errors="coerce") for c in SCENARIO_NUMBER_COLS
                if c in df.columns}
        bad = [c for c, v in nums.items() if pd.notna(v) and not np.isfinite(float(v))]
        if wk is None:
            why.append("has no start week")
        elif wk not in weeks:
            why.append(f"starts {wk}, which is not a week of the {plan_year()} plan")
        if bad:
            why.append("has a value that is not a number in " + ", ".join(bad))
        size = nums.get("Class Size")
        if "Class Size" not in bad and pd.isna(size):
            why.append("has no class size")
        elif "Class Size" not in bad and float(size) < 0:
            why.append("has a negative class size")
        if pd.isna(nums.get("Training Wks")) and pd.isna(nums.get("Coaching Wks")):
            why.append("has no training or nesting weeks")
        if why:
            out.append(f"Row {i + 1}: the class " + ", ".join(why) + ".")
    return out


def scenario_add_seats(classes: pd.DataFrame, seats: float, lob: str,
                       lobs: dict | None = None) -> tuple[pd.DataFrame, str]:
    """`seats` added to every class that has not started (never below 0).
    Returns (the new table, what to say)."""
    lobs = lobs if lobs is not None else _S().lobs
    df = _scenario_clean(classes, lobs[lob]["nh"].columns)
    seats = float(pd.to_numeric(seats, errors="coerce"))
    if not len(df) or pd.isna(seats) or seats == 0:
        return df, "Nothing to add — enter a number of seats other than 0."
    is_open = _scenario_open(df, lobs[lob]["demand"]["Week"].astype(str).tolist())
    size = pd.to_numeric(df["Class Size"], errors="coerce")
    hit = is_open & size.notna().to_numpy()
    if not hit.any():
        return df, ("No class starts after today, so nothing was changed. "
                    f"Use “{SCENARIO_NEW_CLASS_LABEL}” to add one.")
    df.loc[hit, "Class Size"] = np.maximum(size[hit] + seats, 0.0)
    left = int(len(df) - hit.sum())
    return df, (f"{seats:+g} seat(s) on {int(hit.sum())} class(es) that have not started"
                + (f" · {left} already running or finished left alone" if left else "") + ".")


def scenario_new_class(classes: pd.DataFrame, lob: str,
                       lobs: dict | None = None) -> tuple[pd.DataFrame, str]:
    """The table with one more class: the first week still AHEAD (never the
    week in progress), the last class's size and stage lengths. Returns (the
    table, what to say); unchanged when no week of the year is still ahead."""
    lobs = lobs if lobs is not None else _S().lobs
    df = _scenario_clean(classes, lobs[lob]["nh"].columns)
    weeks = lobs[lob]["demand"]["Week"].astype(str).tolist()
    tpl = advisor_template(lob, {lob: {**lobs[lob], "nh": df}})
    size = pd.to_numeric(df["Class Size"], errors="coerce").dropna()
    ahead = _weeks_ahead(weeks)
    if not ahead:
        return df, (f"No week of the {plan_year()} plan is still ahead of today, so no class "
                    "was added.")
    row = {"Class Start Week": ahead[0],
           "Class Size": float(size.iloc[-1]) if len(size) else 10.0}
    for f in ADVISOR_TEMPLATE_FIELDS:
        row[f["column"]] = float(tpl[f["key"]])
    return (pd.concat([df, pd.DataFrame([row]).reindex(columns=df.columns)], ignore_index=True),
            f"Class added at the bottom of the table, starting the week of "
            f"{week_words(ahead[0])} — set its start week and size.")


def _scenario_seats(classes: pd.DataFrame, weeks: list[str]) -> float:
    """Seats in the classes the engine counts (same skip rules it uses)."""
    if not len(classes):
        return 0.0
    size = pd.Series([class_size(r) for _, r in classes.iterrows()], index=classes.index,
                     dtype=float)
    tr = pd.to_numeric(classes["Training Wks"], errors="coerce")
    co = pd.to_numeric(classes["Coaching Wks"], errors="coerce")
    ok = classes["Class Start Week"].isin(weeks) & (size > 0) & ~(tr.isna() & co.isna())
    return float(size[ok].sum())


SCENARIO_WINDOWS = (("remaining", "Rest of the plan year"), ("next13", "Next 13 weeks"),
                    ("next26", "Next 26 weeks"), ("full", "Full plan year"))
SCENARIO_WINDOW_LABEL = "Staffing figures cover"
SCENARIO_WINDOW_HELP = ("Hiring cannot fix a week that is already behind us, so the staffing "
                        "figures default to the weeks still ahead. The whole plan is always "
                        "computed; this only chooses which weeks are reported. The budget table "
                        "is always the full year.")
SCENARIO_MOVE_LABEL = "Move selected classes"
SCENARIO_DUP_LABEL = "Duplicate selected classes"
SCENARIO_MOVE_HELP = ("Weeks to move by: positive is later, negative is earlier. Classes that "
                      "have started or have actual graduates are left alone.")
SCENARIO_TIMELINE_NOTE = ("When each class reaches the floor, on the plan's own rules. "
                          "**Graduates** are the class's Actual Grads when recorded, otherwise "
                          "seats less training and nesting attrition. Trainees are never counted "
                          "in production before the production week.")


def scenario_window(weeks: list[str], key: str = "auto") -> dict:
    """Which plan weeks the staffing figures report: {"key", "label", "start",
    "end" (exclusive), "note"}. "auto" is the rest of the year while the year
    is under way, the full year for a year not started or already over. A VIEW
    filter only — the plan is always computed whole."""
    n = len(weeks)
    now = _first_future(weeks)              # the week in progress, or the first ahead
    under_way = 0 < now < n
    if key not in dict(SCENARIO_WINDOWS):
        key = "remaining" if under_way else "full"
    start = 0 if key == "full" or now >= n else now
    end = n if key in ("full", "remaining") else min(n, start + (13 if key == "next13" else 26))
    if now >= n and key != "full":
        key, start, end = "full", 0, n      # nothing is ahead: only the full year means anything
    label = dict(SCENARIO_WINDOWS)[key]
    span = (f"{week_words(weeks[start])} to {week_words(weeks[end - 1])} · {end - start} week(s)"
            if n else "")
    return {"key": key, "label": label, "start": start, "end": end,
            "note": f"**{label}**: {span}." + (
                "" if start == 0 else " It starts at the week in progress; earlier weeks are "
                                      "history and are left out.")}


def scenario_timeline(lob: str, classes: pd.DataFrame | None = None,
                      lobs: dict | None = None) -> pd.DataFrame:
    """One row per countable class: when it starts, moves to nesting, reaches
    production and is fully productive, with the bodies at each step. The same
    rules as `nh_production_adds` / `nh_pipeline_hc` — this only lays them out."""
    lobs = lobs if lobs is not None else _S().lobs
    d = lobs[lob]
    df = scenario_classes(lob, lobs) if classes is None else _scenario_clean(classes, d["nh"].columns)
    weeks = d["demand"]["Week"].astype(str).tolist()
    idx = {w: i for i, w in enumerate(weeks)}
    a = d["assumptions"]
    ramp_w = int(a.get("ramp_weeks", 0) or 0)
    ramp0 = float(a.get("ramp_start_pct", 60.0)) / 100 if ramp_w > 0 else 1.0

    def num(v):
        x = pd.to_numeric(v, errors="coerce")
        return 0.0 if (pd.isna(x) or not np.isfinite(x)) else float(x)

    def wk(i):
        return week_words(weeks[i]) if 0 <= i < len(weeks) else "after year-end"

    rows = []
    for _, r in df.iterrows():
        w = r.get("Class Start Week")
        tr_raw = pd.to_numeric(r.get("Training Wks"), errors="coerce")
        co_raw = pd.to_numeric(r.get("Coaching Wks"), errors="coerce")
        size = num(class_size(r))
        if w not in idx or size <= 0 or (pd.isna(tr_raw) and pd.isna(co_raw)):
            continue                                  # not a class the engine counts
        s0, _nest, _grad = class_stage_weeks(r, weeks, idx)
        tr, co = _nest - s0, _grad - _nest            # stage lengths as they count
        into_nest = class_nesting_size(r, size)       # never below the recorded graduates
        actual = pd.to_numeric(r.get("Actual Grads"), errors="coerce")
        grads = float(actual) if pd.notna(actual) else into_nest * (1 - num(r.get("Coaching Attr %")) / 100)
        rows.append({
            "Class start": week_words(w), "Seats": size,
            "Nesting starts": wk(s0 + tr) if co > 0 else "—",
            "Into nesting": into_nest if co > 0 else np.nan,
            "In production": wk(s0 + tr + co), "Graduates": grads,
            "Graduates are": "actual" if pd.notna(actual) else "forecast",
            "FTE on arrival": grads * ramp0,
            "Fully productive": wk(s0 + tr + co + ramp_w),
            "_order": s0})
    out = pd.DataFrame(rows, columns=["Class start", "Seats", "Nesting starts", "Into nesting",
                                      "In production", "Graduates", "Graduates are",
                                      "FTE on arrival", "Fully productive", "_order"])
    return out.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)


SCENARIO_TIMELINE_FORMATS = {"Seats": "{:,.0f}", "Into nesting": "{:,.1f}",
                             "Graduates": "{:,.1f}", "FTE on arrival": "{:,.1f}"}


def _scenario_rows(df: pd.DataFrame, rows) -> list[int]:
    """The picked row numbers that are real rows — a wholly blank row is the
    add-row, never a class to move or copy."""
    return sorted({int(i) for i in (rows or [])
                   if 0 <= int(i) < len(df) and not df.iloc[int(i)].isna().all()})


def scenario_shift(classes: pd.DataFrame, rows, n_weeks: int, lob: str,
                   lobs: dict | None = None) -> tuple[pd.DataFrame, str]:
    """The selected classes moved `n_weeks` later (negative: earlier). A class
    that has started or has actual graduates is left alone, and so is one the
    move would take outside the plan year or to a week not still ahead."""
    lobs = lobs if lobs is not None else _S().lobs
    df = _scenario_clean(classes, lobs[lob]["nh"].columns, keep_blank=True)
    weeks = lobs[lob]["demand"]["Week"].astype(str).tolist()
    _n = pd.to_numeric(n_weeks, errors="coerce")
    pick, n = _scenario_rows(df, rows), (0 if pd.isna(_n) else int(_n))
    if not pick:
        return df, "Select one or more classes first."
    if n == 0:
        return df, "Enter a number of weeks other than 0 to move by."
    idx, ahead = {w: i for i, w in enumerate(weeks)}, set(_weeks_ahead(weeks))
    is_open = _scenario_open(df, weeks)
    moved, started, off, no_week = 0, 0, 0, 0
    for i in pick:
        if df.at[i, "Class Start Week"] not in idx:
            no_week += 1
            continue
        if not is_open[i]:
            started += 1
            continue
        j = idx[df.at[i, "Class Start Week"]] + n
        if not (0 <= j < len(weeks)) or weeks[j] not in ahead:
            off += 1
            continue
        df.at[i, "Class Start Week"] = weeks[j]
        moved += 1
    way = f"{abs(n)} week(s) " + ("later" if n > 0 else "earlier")
    bits = [f"{moved} class(es) moved {way}" if moved else "No class was moved"]
    if started:
        bits.append(f"{started} already started or with actual graduates left alone")
    if no_week:
        bits.append(f"{no_week} with no valid start week left alone")
    if off:
        bits.append(f"{off} left alone because the move would put them outside the weeks "
                    f"still ahead in {plan_year()}")
    return df, " · ".join(bits) + "."


def scenario_duplicate(classes: pd.DataFrame, rows, lob: str,
                       lobs: dict | None = None) -> tuple[pd.DataFrame, str]:
    """A copy of each selected class added at the bottom, without its Actual
    Grads. A copy of a class that has started lands on the first week ahead."""
    lobs = lobs if lobs is not None else _S().lobs
    df = _scenario_clean(classes, lobs[lob]["nh"].columns, keep_blank=True)
    weeks = lobs[lob]["demand"]["Week"].astype(str).tolist()
    pick = _scenario_rows(df, rows)
    if not pick:
        return df, "Select one or more classes first."
    ahead = _weeks_ahead(weeks)
    if not ahead:
        return df, (f"No week of the {plan_year()} plan is still ahead of today, so nothing "
                    "was duplicated.")
    copies = df.iloc[pick].copy()
    if "Actual Grads" in copies:
        copies["Actual Grads"] = np.nan
    copies["Class Start Week"] = [w if w in set(ahead) else ahead[0]
                                  for w in copies["Class Start Week"]]
    out = pd.concat([df, copies], ignore_index=True)
    return out, (f"{len(copies)} class(es) duplicated at the bottom of the table — set the "
                 "start week of each copy.")


def hiring_scenario_view(lob: str, classes: pd.DataFrame | None = None,
                         lobs: dict | None = None, window: str = "auto") -> dict:
    """Everything the Hiring Scenarios page shows for one line: the plan as it
    stands beside the plan with `classes` in place of the line's own. Both apps
    draw this; neither computes or words any of it. Pure — nothing changes.

    Headcount is agents in production plus new hires in training or nesting
    (`hc_budget_weekly` with leads off): never leads, supervisors or support."""
    lobs = lobs if lobs is not None else _S().lobs
    d = lobs[lob]
    base = scenario_classes(lob, lobs)
    scen = base if classes is None else _scenario_clean(classes, d["nh"].columns)
    problems = scenario_problems(lob, scen if classes is None else classes, lobs)
    # Compute on finite numbers only: a named problem must not also crash the page.
    calc = scen.copy()
    for c in SCENARIO_NUMBER_COLS:
        if c in calc:
            calc[c] = calc[c].where(np.isfinite(calc[c]))
    d0, d1 = {**d, "nh": base}, {**d, "nh": calc}
    p0, p1 = compute_plan(d0), compute_plan(d1)
    weeks = p0["Week"].astype(str).tolist()

    def col(p, c):
        return pd.to_numeric(p[c], errors="coerce").to_numpy(dtype=float).copy()

    req, st0, st1 = col(p0, "Required FTE"), col(p0, "Staffed FTE"), col(p1, "Staffed FTE")
    n0, n1 = col(p0, "Net FTE"), col(p1, "Net FTE")
    # A week with forecast contacts and no usable AHT has NO requirement — the
    # arithmetic returns 0 (Erlang, or AHT typed as 0) and the week then reads
    # as a surplus. Same rule as Publish and the Executive View (`aht_gap_mask`):
    # unknown, in every figure here. A zero-demand week stays a real 0.
    gap = aht_gap_mask(d, p0)
    req[gap], n0[gap], n1[gap] = np.nan, np.nan, np.nan
    _fte = hc_budget_fte(None)      # same basis as the Budget page, or the two disagree
    hc0, hc1 = hc_budget_weekly(d0, p0, False, _fte), hc_budget_weekly(d1, p1, False, _fte)
    pipe1 = nh_pipeline_hc(weeks, calc)
    changed = not base.equals(scen)

    # ---- staffing: the same three facts the Change log reports ----
    win = scenario_window(weeks, window)
    in_win = np.zeros(len(weeks), dtype=bool)
    in_win[win["start"]:win["end"]] = True
    known = np.isfinite(n0) & np.isfinite(n1) & in_win
    kw = [w for w, k in zip(weeks, known) if k]
    a = _position_facts({"weeks": kw, "net": n0[known]})
    b = _position_facts({"weeks": kw, "net": n1[known]})
    # "moved N weeks" is CALENDAR weeks: positions in the plan's own week list,
    # not in the list with the unknown weeks taken out.
    for f in (a, b):
        if f is not None and f["first"] is not None:
            f["first_i"] = weeks.index(f["first"])
    moved = float(np.max(np.abs(n1[known] - n0[known]))) if known.any() else 0.0

    def first(f):
        return IMPACT_NONE if f is None or not f["first"] else week_words(f["first"])

    def worst(f):
        return "—" if f is None else f"{f['worst']:+.1f} (week of {week_words(f['worst_week'])})"

    def delta(x, y, fmt="{:+,.1f}"):
        return "—" if abs(y - x) < 1e-9 else fmt.format(y - x)

    seats0, seats1 = _scenario_seats(base, weeks), _scenario_seats(calc, weeks)
    # Shortage in FTE-weeks: one FTE short for one week = 1. Unknown weeks are
    # left out of it, never counted as covered.
    sh0 = float(np.maximum(-n0[known], 0).sum()) if known.any() else np.nan
    sh1 = float(np.maximum(-n1[known], 0).sum()) if known.any() else np.nan
    # The period's END is its last week. If that week is unknown the position
    # is unknown — never an earlier week standing in for it.
    last = win["end"] - 1
    end_ok = 0 <= last < len(weeks) and bool(known[last])
    end0 = float(n0[last]) if end_ok else np.nan
    end1 = float(n1[last]) if end_ok else np.nan

    def f1(x, fmt="{:,.1f}"):
        return "—" if not np.isfinite(x) else fmt.format(x)

    if a is None or b is None:
        first_chg = "—"
    elif a["first"] == b["first"]:
        first_chg = "—"
    elif a["first"] is None:
        first_chg = "now runs short"
    elif b["first"] is None:
        first_chg = "no longer runs short"
    else:
        n = b["first_i"] - a["first_i"]
        first_chg = f"{-n} week(s) earlier" if n < 0 else f"{n} week(s) later"
    facts = pd.DataFrame([
        ["First short week", first(a), first(b), first_chg],
        ["Worst Net FTE", worst(a), worst(b),
         "—" if a is None or b is None else delta(a["worst"], b["worst"])],
        ["Weeks short", "—" if a is None else str(a["short"]), "—" if b is None else str(b["short"]),
         "—" if a is None or b is None else delta(a["short"], b["short"], "{:+,.0f}")],
        ["Shortage (FTE-weeks)", f1(sh0), f1(sh1),
         "—" if not np.isfinite(sh0) else delta(sh0, sh1)],
        ["Net FTE at the end of the period", f1(end0, "{:+,.1f}"), f1(end1, "{:+,.1f}"),
         "—" if not np.isfinite(end0) else delta(end0, end1)],
        ["Seats in classes", f"{seats0:,.0f}", f"{seats1:,.0f}", delta(seats0, seats1, "{:+,.0f}")],
        ["Year-end headcount (agents + trainees)", f"{hc0[-1]:,.1f}", f"{hc1[-1]:,.1f}",
         delta(hc0[-1], hc1[-1])],
    ], columns=SCENARIO_FACT_COLS)
    if not changed:
        headline = ("The scenario matches the plan's classes — change a class to see what it "
                    "does.")
    elif a is None or b is None or moved < IMPACT_EPS:
        headline = f"**{lob}**: no change to the staffing position."
    else:
        headline = f"**{lob}**: {_impact_words(a, b, True, moved)}"
    if changed and np.isfinite(sh0) and abs(sh1 - sh0) >= IMPACT_EPS:
        headline = headline.rstrip(".") + (f". Shortage over the period: {sh0:,.1f} → {sh1:,.1f} FTE-weeks "
                     f"({sh1 - sh0:+,.1f}).")
    gaps = int((in_win & ~(np.isfinite(n0) & np.isfinite(n1))).sum())
    gap_weeks = [w for w, g, i in zip(weeks, ~(np.isfinite(n0) & np.isfinite(n1)), in_win)
                 if g and i]
    wsl = slice(win["start"], win["end"])

    weekly = pd.DataFrame({
        "Week": weeks, "Required FTE": req, "Staffed FTE — plan": st0,
        "Staffed FTE — scenario": st1, "Net FTE — plan": n0, "Net FTE — scenario": n1,
        "Headcount — plan": hc0, "Headcount — scenario": hc1,
        "In training or nesting — scenario": pipe1}).round(2).iloc[wsl].reset_index(drop=True)

    # ---- headcount against the typed budget ----
    month = [week_owner_date(w).month for w in weeks]

    def monthly(hc):
        ser = pd.Series(hc).groupby(month).mean()
        return np.array([float(ser.get(m, np.nan)) for m in range(1, 13)])

    approved = hc_budget_frame(None, lobs)[lob].to_numpy(dtype=float)
    m0, m1 = monthly(hc0), monthly(hc1)
    # A budget typed WITH leads is compared like for like (audit 2026-12-12,
    # 1.2): take the plan's own leads out of it. Then plan − budget here is the
    # Budget page's difference exactly — (agents + leads) − budget — and the
    # two pages cannot give opposite verdicts. Leads/Project only: supervisors
    # and other support are in neither page's budget figure.
    with_leads = lob in hc_budget_leads(None, lobs)
    leads_m = monthly(pd.to_numeric(p0["Leads/Project"], errors="coerce").fillna(0.0)
                      .to_numpy(dtype=float)) if with_leads and "Leads/Project" in p0 \
        else np.zeros(12)
    typed = approved - leads_m
    cols = {"Approved budget": approved, "Leads in budget": leads_m} if with_leads else {}
    bud = pd.DataFrame({**cols, "Budget HC": typed, "Plan HC": m0, "Scenario HC": m1,
                        "Plan − budget": m0 - typed, "Scenario − budget": m1 - typed,
                        "Scenario − plan": m1 - m0},
                       index=pd.Index(HC_BUDGET_MONTHS, name="Month"))
    has = np.isfinite(typed) & np.isfinite(m1)
    avg = {c: (float(bud[c][has].mean()) if has.any() else np.nan)
           if "udget" in c else float(np.nanmean(bud[c]))
           for c in bud.columns}
    bud.loc["Year avg"] = avg
    over = [(HC_BUDGET_MONTHS[i], float(m1[i] - typed[i])) for i in range(12)
            if has[i] and m1[i] - typed[i] > SCENARIO_OVER_EPS]
    over0 = [HC_BUDGET_MONTHS[i] for i in range(12)
             if has[i] and m0[i] - typed[i] > SCENARIO_OVER_EPS]
    notes = []
    if not np.isfinite(typed).any():
        status = "none"
        budget_line = (f"No headcount budget is typed for {lob} in {plan_year()} — enter one on "
                       "the Budget page to compare. Plan and scenario headcount are shown "
                       "without it.")
    else:
        status = "over" if over else "ok"
        if over:
            pk = max(over, key=lambda x: x[1])
            budget_line = (f"**Over budget** in {len(over)} month(s): "
                           + ", ".join(m for m, _v in over)
                           + f" — most in {pk[0]} ({pk[1]:+.1f})."
                           + (f" The plan as it stands is already over in {len(over0)}."
                              if over0 else " The plan as it stands is within budget."))
        else:
            budget_line = ("**Within budget** in every month that has one."
                           + (f" The plan as it stands is over in {len(over0)} month(s)."
                              if over0 else ""))
        if not np.isfinite(typed).all():
            notes.append("Some months have no budget typed; they show no difference.")
        if with_leads:
            notes.append("This line's approved budget includes leads. **Budget HC** here is "
                         "what is left for agents and trainees: the approved budget minus the "
                         "plan's leads that month — so the difference matches the Budget page.")
    return {
        "lob": lob, "title": HIRING_SCENARIOS_PAGE, "intro": HIRING_SCENARIOS_INTRO,
        "classes": scen, "changed": changed, "problems": problems, "skipped": problems,
        "can_apply": bool(changed and not problems),
        "headline": headline, "facts": facts,
        "gaps_note": (f"{gaps} week(s) have forecast contacts but no usable AHT ("
                      + ", ".join(week_words(w) for w in gap_weeks[:6])
                      + (", …" if gaps > 6 else "")
                      + "), so their requirement is unknown. They are left out of every "
                        "staffing figure here and shown as blanks — not as covered."
                      + ("" if end_ok or not in_win.any() else
                         " The period ends on one of them, so its end position is unknown.")
                      if gaps else ""),
        "gap_weeks": gap_weeks,
        "weekly": weekly, "weekly_formats": SCENARIO_WEEKLY_FORMATS,
        "chart": {"weeks": weeks[wsl], "required": req[wsl], "staffed_plan": st0[wsl],
                  "staffed_scenario": st1[wsl]},
        "window": {**win, "options": list(SCENARIO_WINDOWS), "label_text": SCENARIO_WINDOW_LABEL,
                   "help": SCENARIO_WINDOW_HELP},
        "shortage": {"plan": sh0, "scenario": sh1},
        "timeline": scenario_timeline(lob, calc, lobs),
        "timeline_formats": SCENARIO_TIMELINE_FORMATS, "timeline_note": SCENARIO_TIMELINE_NOTE,
        "budget": bud.round(2), "budget_formats": SCENARIO_BUDGET_FORMATS,
        "budget_status": status, "budget_line": budget_line, "budget_notes": notes,
        "over_months": [m for m, _v in over], "definition": SCENARIO_HC_DEFINITION,
    }


SCENARIO_MAX_SAVED = 4
SCENARIO_NAME_MAX = 40
SCENARIO_WORKING = "Working plan"
SCENARIO_ON_SCREEN = "On screen (not saved)"
SCENARIO_COMPARE_TITLE = "Compare saved scenarios"
SCENARIO_COMPARE_NOTE = (
    f"Keep up to {SCENARIO_MAX_SAVED} named alternatives for this line and read them side by "
    "side. Every column is computed against the working plan **as it is now**, over the "
    "reporting window chosen above — so the alternatives differ only in their classes. They "
    "are private and last until you close the app; nothing changes in the plan until you load "
    "one and apply it.")
SCENARIO_SAVE_LABEL, SCENARIO_LOAD_LABEL, SCENARIO_DELETE_LABEL = "Save as", "Load", "Delete"
SCENARIO_NAME_LABEL = "Scenario name (an existing name is updated)"
SCENARIO_COMPARE_MEASURES = (
    "Seats in classes", "Expected graduates", "First short week", "Worst Net FTE",
    "Weeks short", "Shortage (FTE-weeks)", "Net FTE at the end of the period",
    "Months over budget", "Year-end headcount (agents + trainees)")


def scenario_save(saved: list, name, classes: pd.DataFrame,
                  base: pd.DataFrame | None = None) -> tuple[list, str, bool]:
    """`saved` with the class table kept under `name` → (new list, what
    happened, ok). A name already there is UPDATED; a fifth is refused. Pure:
    the list handed in is not changed, and the table is copied."""
    saved = list(saved or [])
    name = " ".join(str(name or "").split())[:SCENARIO_NAME_MAX]
    if not name:
        return saved, "Not saved — give the scenario a name first.", False
    if name.casefold() in (SCENARIO_WORKING.casefold(), SCENARIO_ON_SCREEN.casefold(),
                           "measure"):          # every column header of the comparison
        return saved, f"Not saved — '{name}' is the name of a column here; pick another.", False
    df = pd.DataFrame(classes).copy().reset_index(drop=True)
    # `base`: the plan's own classes at the moment of saving. It is what lets
    # a later Apply see that the plan has moved on since (2026-12-12).
    base = None if base is None else pd.DataFrame(base).copy().reset_index(drop=True)
    for i, sc in enumerate(saved):
        if sc["name"].casefold() == name.casefold():
            saved[i] = {"name": sc["name"], "classes": df, "base": base}
            return saved, f"'{sc['name']}' updated with the classes on screen.", True
    if len(saved) >= SCENARIO_MAX_SAVED:
        return saved, (f"Not saved — {SCENARIO_MAX_SAVED} scenarios are kept at most. Delete "
                       "one, or save under an existing name to update it."), False
    return (saved + [{"name": name, "classes": df, "base": base}],
            f"Scenario '{name}' saved.", True)


def scenario_delete(saved: list, name) -> tuple[list, str]:
    keep = [sc for sc in (saved or []) if sc["name"] != name]
    return keep, (f"Scenario '{name}' deleted." if len(keep) < len(saved or [])
                  else "No saved scenario is selected.")


# ---- saved scenarios on disk (2026-12-13) -------------------------------------------
# One private file per user and plan year (`collab.hiring_path`). It is NOT a
# plan: nothing in `PLAN_PAYLOAD_KEYS`, no listing, pointer or change log reads
# it, and an older build simply never opens it. Both apps call these two
# functions; each keeps the result in its own session and reads the file once.
def _frame_out(df) -> dict | None:
    if df is None:
        return None
    df = pd.DataFrame(df)

    def cell(v):
        if isinstance(v, str):
            return v
        if v is None or pd.isna(v):
            return None
        f = float(v)                      # numpy scalars of any width → a plain number
        return f if np.isfinite(f) else None

    return {"columns": [str(c) for c in df.columns],
            "rows": [[cell(v) for v in r] for r in df.itertuples(index=False, name=None)]}


def _frame_in(j, columns) -> pd.DataFrame | None:
    """A stored class table in the plan's shape. Raises ValueError for
    anything that is not what `_frame_out` writes — a text where a number
    belongs is refused, never coerced to a blank."""
    if j is None:
        return None
    if not isinstance(j, dict) or not isinstance(j.get("columns"), list) \
            or not isinstance(j.get("rows"), list):
        raise ValueError("not a class table")
    cols = j["columns"]
    for r in j["rows"]:
        if not isinstance(r, list) or len(r) != len(cols):
            raise ValueError("a row does not match the columns")
        for c, v in zip(cols, r):
            if v is None:
                continue
            if c in TEXT_GRID_COLS:
                if not isinstance(v, str):
                    raise ValueError(f"{c} holds a non-text value")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ValueError(f"{c} holds {v!r}, not a number")
    return _scenario_clean(pd.DataFrame(j["rows"], columns=cols), columns)


def _hiring_split(entries, cols) -> tuple[list, list, list, list]:
    """One line's stored entries → (shown, hidden raw entries, names left out
    as unusable, names left out as beyond the limit). Unusable = cannot be read
    back exactly, a repeated name, or a name that is a column of the
    comparison. Hidden entries are never dropped from the file by a save."""
    shown, hidden, bad, over, seen = [], [], [], [], set()
    reserved = {SCENARIO_WORKING.casefold(), SCENARIO_ON_SCREEN.casefold(), "measure"}
    for e in entries:
        label = str(e.get("name", "?"))[:SCENARIO_NAME_MAX] if isinstance(e, dict) \
            else "(unreadable entry)"
        try:
            name = " ".join(str(e["name"]).split())[:SCENARIO_NAME_MAX]
            if not name or name.casefold() in reserved or name.casefold() in seen:
                raise ValueError("name")
            classes, base = _frame_in(e["classes"], cols), _frame_in(e.get("base"), cols)
            if classes is None:
                raise ValueError("no classes")
        except Exception:                            # noqa: BLE001 — named, never guessed
            hidden.append(e)
            bad.append(label)
            continue
        if len(shown) >= SCENARIO_MAX_SAVED:
            hidden.append(e)
            over.append(name)
            continue
        seen.add(name.casefold())
        shown.append({"name": name, "classes": classes, "base": base})
    return shown, hidden, bad, over


HIRING_UNREACHABLE = ("Your saved hiring scenarios could not be reached, so none are shown yet. "
                      "Nothing was changed. Until the file can be read, scenarios saved now are "
                      "kept for this session only.")
HIRING_INVALID = ("Your saved hiring scenarios could not be read: the file is not valid, so none "
                  "are shown. It is left as it is; saving a scenario now keeps it under a new "
                  "name and starts a fresh file.")


def hiring_saved_read(year: int | None = None, lobs: dict | None = None) -> dict:
    """This user's saved hiring scenarios for one plan year, as the session
    keeps them: {"state", "lines": {line: [{name, classes, base}]}, "note"}.
    `state` is collab's: ok / none / invalid / unreachable — after
    `unreachable` the caller has NOT loaded anything and must try again before
    it writes. An entry that cannot be used is LEFT OUT and named in the note
    (it stays in the file); lines no longer in the plan are not returned and
    are not removed from the file either."""
    lobs = lobs if lobs is not None else _S().lobs
    year = int(year if year is not None else plan_year())
    state, stored = collab.read_hiring(_scen(), _S().user, year)
    if state in ("unreachable", "invalid"):
        return {"state": state, "lines": {},
                "note": HIRING_UNREACHABLE if state == "unreachable" else HIRING_INVALID}
    out, bad, over = {}, [], []
    for line, entries in (stored or {}).items():
        if line not in lobs:
            continue
        shown, _hidden, b, o = _hiring_split(entries, lobs[line]["nh"].columns)
        bad += [f"{line}: {n}" for n in b]
        over += [f"{line}: {n}" for n in o]
        if shown:
            out[line] = shown
    note = []
    if bad:
        note.append("Left out because the saved copy is damaged, repeats a name or uses a "
                    "reserved one: " + "; ".join(bad) + ".")
    if over:
        note.append(f"Not shown because more than {SCENARIO_MAX_SAVED} are saved for the line: "
                    + "; ".join(over) + ".")
    return {"state": state, "lines": out, "note": " ".join(note)}


def hiring_saved_merge(have: list, disk: list) -> list:
    """What the session holds plus what the file holds, by name — the
    session's copy wins. Used when the file is read AFTER scenarios were
    already saved in the session (a first read that failed): neither side may
    replace the other."""
    names = {e["name"].casefold() for e in (have or [])}
    return list(have or []) + [e for e in (disk or []) if e["name"].casefold() not in names]


def hiring_saved_write(lob: str, entries: list, year: int | None = None) -> str:
    """Store `entries` as this line's saved scenarios → "" when written, else
    the sentence to add to the page's message. Call it only from a session
    that has READ the file for this year (`hiring_saved_read` not
    `unreachable`): what the session shows for the line replaces what the file
    shows for it. The file is read FRESH so other lines, lines no longer in
    the plan and this line's hidden entries are carried, never dropped. A file
    whose CONTENT is invalid is set aside under a new name; a read that fails
    writes nothing and moves nothing."""
    year = int(year if year is not None else plan_year())
    user = _S().user
    try:
        state, stored = collab.read_hiring(_scen(), user, year)
        if state == "unreachable":
            return SCENARIO_NOT_KEPT.format(what="read")
        aside = ""
        if state == "invalid":
            moved = collab.set_aside_hiring(_scen(), user, year)
            if not moved:
                return SCENARIO_NOT_KEPT.format(what="read")
            aside = f" The previous file was not valid and was kept as {moved}."
        lines = dict(stored or {})
        names = {e["name"].casefold() for e in entries}
        _shown, hidden, _b, _o = _hiring_split(lines.get(lob, []), _S().lobs[lob]["nh"].columns)
        hidden = [e for e in hidden
                  if not (isinstance(e, dict) and str(e.get("name", "")).casefold() in names)]
        lines[lob] = [{"name": e["name"], "classes": _frame_out(e["classes"]),
                       "base": _frame_out(e.get("base"))} for e in entries] + hidden
        if not lines[lob]:
            lines.pop(lob)
        collab.write_hiring(_scen(), user, year, lines)
        return aside
    except (OSError, TypeError, ValueError):
        return SCENARIO_NOT_KEPT.format(what="written")


def hiring_scenario_compare(lob: str, saved: list, current: pd.DataFrame | None = None,
                            lobs: dict | None = None, window: str = "auto") -> dict:
    """The saved alternatives for one line side by side: one column per
    scenario, the working plan first, and the table on screen when it is
    neither the plan nor one of the saved. Each column is `hiring_scenario_view`
    for that class table against the SAME working plan and window — a common
    baseline, so nothing here is a second calculation. Pure."""
    lobs = lobs if lobs is not None else _S().lobs
    cols_of = lobs[lob]["nh"].columns
    base = scenario_classes(lob, lobs)
    entries = [(SCENARIO_WORKING, None)] + [(sc["name"], sc["classes"]) for sc in (saved or [])]
    on_screen = None
    if current is not None:
        cur = _scenario_clean(current, cols_of)
        same = [n for n, c in entries[1:] if _scenario_clean(c, cols_of).equals(cur)]
        on_screen = SCENARIO_WORKING if cur.equals(base) else (same[0] if same else None)
        if on_screen is None:
            entries.append((SCENARIO_ON_SCREEN, current))
    table, notes, win, stale_names = {"Measure": list(SCENARIO_COMPARE_MEASURES)}, [], None, []
    for name, classes in entries:
        v = hiring_scenario_view(lob, classes, lobs, window)
        win = v["window"]
        f = dict(zip(v["facts"]["Measure"], v["facts"]["Scenario"]))
        grads = pd.to_numeric(v["timeline"]["Graduates"], errors="coerce") \
            if len(v["timeline"]) else pd.Series(dtype=float)
        f["Expected graduates"] = f"{float(grads.sum()):,.1f}" if grads.notna().any() else "0.0"
        f["Months over budget"] = ("—" if v["budget_status"] == "none"
                                   else str(len(v["over_months"])))
        table[name] = [f.get(m, "—") for m in SCENARIO_COMPARE_MEASURES]
        sc = next((x for x in (saved or []) if x["name"] == name), None)
        if sc is not None and sc.get("base") is not None \
                and not _scenario_clean(sc["base"], cols_of).equals(base):
            stale_names.append(name)
        if v["problems"] and classes is not None:
            notes.append(f"**{name}** has {len(v['problems'])} class(es) that are incomplete "
                         "or off this plan's calendar; its figures leave them out, and it "
                         "cannot be applied until they are fixed.")
    frame = pd.DataFrame(table)
    if stale_names:
        notes.append("The plan's classes have changed since these were saved: **"
                     + ", ".join(stale_names) + "**. They are still compared against the plan "
                     "as it is now; loading one and applying it will show what it replaces and "
                     "ask first.")
    yr = plan_year()
    return {"title": SCENARIO_COMPARE_TITLE, "note": SCENARIO_COMPARE_NOTE, "frame": frame,
            "names": [sc["name"] for sc in (saved or [])], "notes": notes,
            "on_screen": on_screen, "full": len(saved or []) >= SCENARIO_MAX_SAVED,
            "stale": stale_names, "session_note": SCENARIO_SESSION_NOTE,
            "window_note": (win or {}).get("note", ""),
            "status": (f"On screen: **{on_screen}**." if on_screen else
                       "On screen: classes that are not saved yet.") + " " + SCENARIO_SESSION_NOTE,
            # the line name goes into a FILE name: nothing Windows refuses
            "export": ("hiring_scenarios_{}_{}.csv".format(
                yr, "".join("_" if ch in ' \\/:*?"<>|' else ch for ch in str(lob))), frame)}


SCENARIO_REVIEW_TITLE = "The plan's classes changed since this scenario was saved"
SCENARIO_CONFIRM_LABEL = "I have read the changes above — replace the plan's classes"
SCENARIO_SESSION_NOTE = ("Saved scenarios are **private to you** and kept between sessions, "
                         "per plan year.")
SCENARIO_NOT_KEPT = (" It is kept for this session only: the file that holds your saved "
                     "scenarios could not be {what}.")


def _class_rows(df: pd.DataFrame) -> dict:
    """{(start week, nth class that week): row} — how one class is told from
    another when two tables are compared."""
    out, seen = {}, {}
    for _i, r in df.iterrows():
        w = r["Class Start Week"]
        w = "" if w is None or (isinstance(w, float) and pd.isna(w)) else str(w)
        seen[w] = seen.get(w, 0) + 1
        out[(w, seen[w])] = r
    return out


def _class_same(x, y) -> bool:
    for c in x.index:
        a, b = x[c], y[c]
        an, bn = (a is None or (isinstance(a, float) and pd.isna(a))), \
                 (b is None or (isinstance(b, float) and pd.isna(b)))
        if an != bn or (not an and a != b):
            return False
    return True


def scenario_apply_review(lob: str, classes: pd.DataFrame, base: pd.DataFrame | None = None,
                          lobs: dict | None = None) -> dict:
    """What applying `classes` would do to the plan's classes AS THEY ARE NOW,
    class by class: added, removed, modified. `base` is the plan's classes when
    the scenario was saved; when the plan has moved since, the scenario is
    STALE — each row says whether it would undo something the plan gained or
    changed in the meantime, and Apply needs a confirmation. Classes with
    recorded graduates, or already started, are named as such. Pure."""
    lobs = lobs if lobs is not None else _S().lobs
    cols = lobs[lob]["nh"].columns
    now = scenario_classes(lob, lobs)
    scen = _scenario_clean(classes, cols)
    weeks = lobs[lob]["demand"]["Week"].astype(str).tolist()
    ahead = set(_weeks_ahead(weeks))
    stale = base is not None and not _scenario_clean(base, cols).equals(now)
    P, S = _class_rows(now), _class_rows(scen)
    B = _class_rows(_scenario_clean(base, cols)) if stale else {}

    def label(k):
        return (week_words(k[0]) if k[0] else "no start week") + (f" (#{k[1]})" if k[1] > 1 else "")

    def flags(r):
        f = []
        if pd.notna(r.get("Actual Grads", np.nan)):
            f.append("recorded graduates")
        w = r["Class Start Week"]
        if w is not None and str(w) in weeks and str(w) not in ahead:
            f.append("already started")
        return ", ".join(f)

    def newer(k):                # did the plan gain or change this class since the save?
        return stale and (k not in B or not _class_same(P[k], B[k]))

    rows = []
    for k in sorted(set(P) | set(S)):
        if k in P and k in S:
            if _class_same(P[k], S[k]):
                continue
            what = "; ".join(
                f"{c} {_fmt_cell(P[k][c]) or '—'} → {_fmt_cell(S[k][c]) or '—'}"
                for c in cols if c != "Class Start Week"
                and not _class_same(P[k][[c]], S[k][[c]]))
            rows.append(["Modified", label(k), what, flags(P[k]),
                         "yes" if newer(k) else ""])
        elif k in P:
            sz = P[k]["Class Size"]
            rows.append(["Removed", label(k),
                         "a class with no size leaves the plan" if pd.isna(sz)
                         else f"{sz:g} seat(s) leave the plan",
                         flags(P[k]), "yes" if newer(k) else ""])
        else:
            sz = S[k]["Class Size"]
            rows.append(["Added", label(k), f"{0 if pd.isna(sz) else sz:g} seat(s)", "", ""])
    frame = pd.DataFrame(rows, columns=["Change", "Class", "What", "In the plan this class has",
                                        "Changed in the plan since saving"])
    undo = int((frame["Changed in the plan since saving"] == "yes").sum())
    touched = int((frame["In the plan this class has"] != "").sum())
    if not stale:
        text = ""
    else:
        text = (f"**{SCENARIO_REVIEW_TITLE}.** Applying replaces the plan's classes for {lob} "
                f"with the scenario's: {len(frame)} class(es) would be added, removed or "
                f"modified"
                + (f", **{undo} of them changed in the plan after the scenario was saved** — "
                   "that newer work would be overwritten" if undo else "")
                + (f"; {touched} involve a class that has recorded graduates or has already "
                   "started" if touched else "") + ". Undo reverses an apply.")
    import hashlib
    # identifies THIS review (line + every row): a confirmation given for one
    # review is never a confirmation of another line's or another scenario's
    rid = hashlib.sha1(repr((lob, frame.values.tolist())).encode()).hexdigest()[:10]
    return {"stale": bool(stale), "frame": frame, "text": text, "newer": undo, "id": rid,
            "touched": touched, "title": SCENARIO_REVIEW_TITLE,
            "confirm_label": SCENARIO_CONFIRM_LABEL, "needs_confirm": bool(stale and len(frame))}


def apply_hiring_scenario(lob: str, classes: pd.DataFrame, lobs: dict | None = None,
                          base: pd.DataFrame | None = None, confirmed: bool = False) -> dict:
    """Replace one line's classes with the scenario's (working plan only).
    Returns {"ok", "message"}. Refused — nothing changes — while any class is
    incomplete or off this plan's calendar (`scenario_problems`): a scenario
    built on one plan year must never land in another. A scenario saved against
    OLDER plan classes (`base`) is refused until `confirmed`."""
    lobs = lobs if lobs is not None else _S().lobs
    if lob not in lobs:
        return {"ok": False, "message": f"{lob} is not a line of this plan."}
    scen = _scenario_clean(classes, lobs[lob]["nh"].columns)
    problems = scenario_problems(lob, scen, lobs)
    if problems:
        return {"ok": False, "message": "Not applied — fix or remove these first. "
                                        + " ".join(problems)}
    if scenario_classes(lob, lobs).equals(scen):
        return {"ok": False, "message": "The scenario matches the plan's classes — nothing "
                                        "to apply."}
    review = scenario_apply_review(lob, scen, base, lobs)
    if review["needs_confirm"] and not confirmed:
        return {"ok": False, "needs_confirm": True, "review": review,
                "message": "Not applied — the plan's classes changed since this scenario was "
                           "saved. Read what applying would replace, then confirm."}
    weeks = lobs[lob]["demand"]["Week"].astype(str).tolist()
    lobs[lob]["nh"] = scen
    return {"ok": True,
            "message": (f"Scenario applied to {lob}: {len(scen)} class(es), "
                        f"{_scenario_seats(scen, weeks):,.0f} seat(s) — review on the Capacity "
                        "Plan page, then publish.")}


UNMAPPED_LOB = "— unmapped —"


FIELD_MAPS_FILE_NAME = "field_maps.json"   # {feed: {canonical: source column}}


def _field_maps_path():
    return collab.TEAM_DIR / FIELD_MAPS_FILE_NAME    # team config: the share


def load_field_maps() -> dict:
    """Remembered column mapping per feed — how THIS vendor's headers map onto
    the app's canonical fields. Empty until a planner maps a non-standard
    export (the ACD sample resolves by name or alias with no map at all)."""
    try:
        return json.loads(_field_maps_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_field_maps(maps: dict):
    collab._atomic_write(_field_maps_path(), json.dumps(
        {f: {k: v for k, v in m.items() if v} for f, m in maps.items()}, indent=2))


ACD_MAPS_FILE_NAME = "acd_maps.json"   # team config: lives in collab.TEAM_DIR


def _acd_maps_path():
    return collab.TEAM_DIR / ACD_MAPS_FILE_NAME


def load_acd_maps() -> dict:
    """Team-remembered AUX names + split→LOB choices ({} when unconfigured)."""
    try:
        return json.loads(_acd_maps_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def apply_acd_toggles(sdf: pd.DataFrame) -> pd.DataFrame:
    """One shrinkage truth: the Shrinkage page's remembered choices govern
    EVERY ACD-derived number, including the Real Data weekly rollup and the
    calibrate-the-model path. Drops splits unticked there, honors split→LOB
    reassignments, and subtracts AUX codes unticked 'Count as In-Office
    Shrink' from i_auxtime. No-op when nothing is configured yet (reads the
    session tables, falling back to acd_maps.json)."""
    sm = _S().get("split_map")
    am = _S().get("aux_map")
    if sm is None or am is None:
        saved = load_acd_maps()
        if sm is None and saved.get("splits"):
            sm = pd.DataFrame(saved["splits"])
        if am is None and saved.get("aux"):
            am = pd.DataFrame(saved["aux"])
    out = sdf
    if sm is not None and len(sm):
        s_ids = pd.to_numeric(sm["Split"], errors="coerce")
        excluded = {int(s) for s, inc in zip(s_ids, sm["Include"])
                    if pd.notna(s) and not bool(inc)}
        if excluded:
            out = out[~out["split"].isin(excluded)].copy()
        remap = {int(s): l for s, l in zip(s_ids, sm["LOB"])
                 if pd.notna(s) and isinstance(l, str) and l and l != UNMAPPED_LOB}
        if remap:
            out = out.copy()
            out["LOB"] = out["split"].map(remap).fillna(out["LOB"])
    if am is not None and len(am):
        codes = pd.to_numeric(am["Code"], errors="coerce")
        off = [int(c) for c, t in zip(codes, am["Count as In-Office Shrink"])
               if pd.notna(c) and not bool(t)]
        drop_cols = [f"i_auxtime{c}" for c in off if f"i_auxtime{c}" in out.columns]
        if drop_cols:
            out = out.copy()
            sub = sum(pd.to_numeric(out[c], errors="coerce").fillna(0)
                      for c in drop_cols)
            out["i_auxtime"] = (out["i_auxtime"] - sub).clip(lower=0)
    return out


# ----------------------------------------------------------------------
# Real-data page — ACD actuals + calibration
# ----------------------------------------------------------------------
APP_DIR = Path(__file__).parent       # the CODE's folder — may be a local copy


def _autoload(name: str):
    """A file of this name dropped in the team folder, else shipped beside the
    code (the zero-click samples). Team folder first, so a file placed on the
    share still wins when the code runs from a local copy."""
    for d in (collab.TEAM_DIR, APP_DIR):
        p = d / name
        if p.exists():
            return p
    return None


# Remembered feed locations — the exports always live in the same place on the
# share, so nobody should re-attach them. Stored in the TEAM folder (one config
# for the whole team), keys: mapping / acd.
DATA_PATHS_FILE = collab.TEAM_DIR / "data_paths.json"


def load_data_paths() -> dict:
    try:
        return json.loads(DATA_PATHS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _team_relative(spec: str) -> str:
    """Store a location RELATIVE to the team folder when it is on the same
    drive/share, so it works on every PC. `pushd` maps the share to whatever
    drive letter is free, so a Z: path saved on one PC can be Y: on the next;
    a path like ../exports is the same everywhere. Different drive or share
    (relpath raises), or already relative: kept exactly as typed."""
    spec = str(spec or "").strip()
    p = Path(spec).expanduser()
    if not spec or not p.is_absolute():
        return spec
    # abspath, NOT resolve(): on Windows resolve() turns the pushd drive
    # letter back into its UNC (server/share) form, which would make every
    # drive-letter path look like "another drive" and defeat the point.
    try:
        return os.path.relpath(os.path.abspath(p),
                               os.path.abspath(collab.TEAM_DIR))
    except ValueError:                     # another drive / UNC share
        return spec


def save_data_paths(paths: dict):
    collab._atomic_write(DATA_PATHS_FILE, json.dumps(
        {k: _team_relative(v) for k, v in paths.items() if v}, indent=2))


def resolve_data_path(key: str, saved: dict) -> list[Path]:
    """A remembered location -> existing CSV file(s). Accepts a single file, a
    folder (all *.csv inside), or a glob pattern (e.g. …/acd/2026-*.csv).
    [] when nothing matches (share offline, typo) — callers warn about that
    loudly instead of silently falling back."""
    spec = str(saved.get(key, "") or "").strip()
    if not spec:
        return []
    p = Path(spec).expanduser()
    if not p.is_absolute():
        # A remembered RELATIVE path means "relative to the TEAM folder" (the
        # share), the same folder data_paths.json itself lives in — so it
        # works on every PC whatever drive letter pushd picked.
        cand = (collab.TEAM_DIR / p)
        if cand.exists() or not p.exists():
            p = cand
    if p.is_dir():
        return sorted(p.glob("*.csv"))
    if p.is_file():
        return [p]
    import glob
    hits = sorted(Path(h) for h in glob.glob(str(p)) if Path(h).is_file())
    if not hits and not Path(spec).expanduser().is_absolute():
        hits = sorted(Path(h) for h in glob.glob(str(collab.TEAM_DIR / spec))
                      if Path(h).is_file())
    return hits


def _load_split_safe(files, mapping, fmap):
    """`sources.load_split` that cannot take a page down: an exception becomes
    an import ERROR in the report (empty frame), which every caller already
    shows. Known bad cells are handled inside sources; this is the boundary
    for the one nobody has seen yet (audit 2026-10-14) — above all on Real
    Data, the page that fixes a bad file and so must always open."""
    try:
        return sx.load_split(files, mapping, fmap)
    except Exception as e:                  # noqa: BLE001 — see docstring
        rep = sx.ImportReport()
        rep.errors.append(f"The ACD export could not be read ({type(e).__name__}: "
                          f"{str(e)[:200]}). Check the file, or its Column "
                          "mapping above.")
        return pd.DataFrame(), rep


def _feed_sources_from_saved(saved: dict) -> tuple:
    """The page's source precedence WITHOUT uploads: the remembered location;
    the app-folder sample ONLY when no location is saved for that feed. A
    saved location that matches no file loads nothing (audit 2026-12-12, 1.6:
    the sample used to load in its place and the page read as healthy).
    (map_files, acd_files)."""
    return _feed_source("mapping", saved)[0], _feed_source("acd", saved)[0]


_SAMPLE_FILES = {"mapping": "Skill_Mapping.csv", "acd": "split.csv"}


def _feed_source(kind: str, saved: dict) -> tuple[list, str]:
    """(files, state) for one feed: "configured" (the saved location loaded),
    "unavailable" (a location is saved and matches no file), "sample" (nothing
    saved; the app-folder example), or "none"."""
    found = resolve_data_path(kind, saved)
    if found:
        return found, "configured"
    if str(saved.get(kind) or "").strip():
        return [], "unavailable"
    sample = _autoload(_SAMPLE_FILES[kind])
    return ([sample], "sample") if sample else ([], "none")


def data_locations_result(saved: dict | None = None) -> str:
    """What to say after the data locations are saved: saving is not loading."""
    saved = load_data_paths() if saved is None else saved
    lost = [label for key, label in DATA_LOCATION_FIELDS
            if _feed_source(key, saved)[1] == "unavailable"]
    if lost:
        return ("Saved, but " + " and ".join(lost) + " could not be found at the saved "
                "location — nothing is loaded from there. Check the path, or that the share "
                "is connected.")
    if any(_feed_source(key, saved)[1] == "configured" for key, _l in DATA_LOCATION_FIELDS):
        return "Saved — these feeds now load automatically every session."
    return "Saved — no location is set, so nothing of your own will load."


def _rollup_inputs_sig() -> str:
    """Everything the weekly ACD rollup reads besides the raw frame: each
    LOB's paid hours (the FTE divisor) and the Shrinkage page's split / AUX
    toggles. Small — cheap enough to compare on every rerun."""
    paid = sorted((l, d["assumptions"].get("paid_hours_per_week"))
                  for l, d in _S().get("lobs", {}).items())
    maps = [_S().get(k) for k in ("split_map", "aux_map")]
    return json.dumps([paid] + [m.to_json() if m is not None else None
                                for m in maps], default=str)


def _remember_acd_raw(sraw):
    """Keep the raw frame the current rollup came from (a shared cache
    reference, not a copy) and the inputs it was built with, so
    `refresh_acd_rollup` can rebuild it when those inputs move."""
    _S()["_acd_raw"] = sraw
    _S()["_acd_roll_sig"] = _rollup_inputs_sig()


def refresh_acd_rollup():
    """Keep `acd_weekly` LIVE (audit 2026-10-14 #20). It used to be built at
    boot and on Real Data only, so a paid-hours change or a Shrinkage-page
    toggle left every actuals overlay and the reconciliation on the old
    numbers until the planner happened to visit Real Data. Rebuilt only when
    the inputs actually moved — the rollup walks the whole interval frame,
    which is too slow to redo on every keystroke."""
    raw = _S().get("_acd_raw")
    if raw is None or _S().get("acd_weekly") is None:
        return
    sig = _rollup_inputs_sig()
    if sig == _S().get("_acd_roll_sig"):
        return
    _S()["_acd_roll_sig"] = sig
    try:
        _S()["acd_weekly"] = _rollups_from_raw(raw)
    except Exception as e:                  # noqa: BLE001 — never take a page down
        _S()["_feed_errors"] = (
            list(_S().get("_feed_errors") or [])
            + [f"ACD rollup could not be refreshed ({type(e).__name__}) — "
               f"showing the last good one. Open {_real_data(False)} to check."])


def _rollups_from_raw(sraw):
    """Weekly rollup from the cached raw ACD frame — recomputed live because it
    depends on per-LOB assumptions and the shrinkage toggles."""
    assume = {lob: d["assumptions"] for lob, d in _S().lobs.items()}
    if sraw is None or sraw.empty:
        return None
    sdf = apply_acd_toggles(sraw)
    return sx.split_weekly(sdf, assume) if not sdf.empty else None


def _feed_perf_line():
    """One-line boot-load timing for captions/bands, or None."""
    perf = _S().get("_feed_perf")
    if not perf:
        return None
    bits = []
    for label in ("WFM", "ACD"):
        if label in perf:
            e = perf[label]
            cached = e["wall_s"] < max(0.2, e["parse_s"] * 0.5)
            bits.append(f"{label} {e['mb']:.0f} MB in "
                        + (f"{e['wall_s']:.1f}s (cache)" if cached
                           else f"{e['parse_s']:.1f}s"))
    if not bits:
        return None
    return (" · ".join(bits)
            + f" · boot load {perf.get('total_s', 0):.1f}s")


# ----------------------------------------------------------------------
# Collaboration — team plan status, edit control, publish, history
# ----------------------------------------------------------------------
def _when(iso: str) -> str:
    """A stored stamp (`YYYY-MM-DD HH:MM:SS`) as `YYYY-MM-DD HH:MM`. It printed
    the clock time alone until 2026-09-08 (user: "change log only has a time and
    not a date") — fine for a lock taken this morning, useless for a version
    published three weeks ago, and the change log is exactly the surface where
    someone asks WHEN. Every published/locked/acquired stamp routes through
    here, so the date shows everywhere at once."""
    return iso[:16] if iso and len(iso) >= 16 else iso


def _default_lob(names: list[str]) -> str:
    """The LOB a session should open on: the largest line by starting HC (the
    org's main queue — historically the interim donor and default view). Data-
    driven so no LOB name is hard-coded (2026-07-16, public-shell build)."""
    lobs = _S().get("lobs") or {}
    best, best_hc = names[0] if names else "", -1.0
    for n in names:
        _a = (lobs.get(n, {}).get("assumptions") or {})
        hc = (float(_a.get("starting_hc", 0) or 0)
              + float(_a.get("starting_hc_pt", 0) or 0))
        if hc > best_hc:
            best, best_hc = n, hc
    return best


# Count rows print as whole numbers with thousands separators; everything else
# is FTE and keeps a decimal. "43,269" is a contact volume you can read at a
# glance; "43,269.0" is the same number pretending to a precision the forecast
# does not have.
_PLAN_COUNT_ROWS = frozenset({
    "Model Forecast", "Forecast (final)",
    "Actual Offered", "Actual Variance", "Volume Capacity", "Lines short",
})


# Hairlines that group the frame into demand / requirement / supply.
_PLAN_RULES = frozenset({"Workload (hrs)", "Production HC", "Staffed FTE"})


# CPM lives in its decimals — ~1.45 for the main line, and a drift worth acting
# on is hundredths. At the table's default 1dp every plausible value prints
# "1.4" or "1.5", which is not a readout.
CPM_DESEAS_ROW = "CPM (actual, seasonality removed)"
_PLAN_PRECISION = {"CPM (plan)": 2, "CPM (actual)": 2, CPM_DESEAS_ROW: 2}


# Hover text per row: what makes up the count, in the row names on the same
# table (user ask 2026-08-13, straight after auditing the headcount walk cell
# by cell). These MIRROR the engine — a formula here that drifts from
# compute_plan is worse than no formula, so keep them in the engine's terms.
_PLAN_ROW_FORMULAS = {
    "Model Forecast": "Members × CPM ÷ 52 × Seasonality (curve normalized so "
                      "a uniform index keeps the annual total)",
    "Forecast (final)": "Fcst Override where filled, else Model Forecast",
    "Workload (hrs)": "Forecast (final) × AHT ÷ 3600 × (1 + Workload margin %)",
    "Available Hrs/FTE": "Paid hrs/week × (1 − Shrinkage %) × Occupancy %",
    "Workload Req FTE": "Workload (hrs) ÷ Available Hrs/FTE",
    "Erlang Req FTE": "Fewest agents hitting the SL target (Erlang C, "
                      "occupancy as a cap) over open hours; on-roll = agents "
                      "× open hrs ÷ (paid hrs × (1 − shrinkage)). Weekly "
                      "estimate using average open-hour demand — peaks "
                      "within a day or week are not modelled.",
    "Required FTE": "Workload Req FTE or Erlang Req FTE, per this LOB's "
                    "Requirement basis",
    "Production HC (start)": "Previous week's Production HC "
                             "(week 1: entered FT + PT counts)",
    "Production HC": "Prod HC — FT + Prod HC — PT (end of week — this week's "
                     "departures are already out)",
    "Prod HC — FT (start)": "Previous week's Prod HC — FT "
                            "(week 1: the entered full-time count)",
    "Prod HC — FT": "FT (start) − Attrition + Transfers +/- + NH Grads. "
                    "The walk is full-time only",
    "Prod HC — PT": "Previous week's Prod HC — PT − Attrition — PT + "
                    "PT Hires +/- (week 1 starts from the entered part-time "
                    "count). Its own walk since 2026-09-04",
    "Attrition (modelled)": "Attrition %/yr ÷ 52 × start-of-week Prod HC — FT, "
                            "for EVERY week — what the rate would have taken, "
                            "even where a recorded actual replaced it",
    "Attrition — PT (modelled)": "Attrition %/yr — part-time ÷ 52 × start-of-week "
                                 "Prod HC — PT, for every week",
    "Attrition — PT": "PT Attrition (actual) where entered; blank FUTURE "
                      "week = part-time Attrition %/yr ÷ 52 × PT "
                      "start-of-week; blank ELAPSED week = 0",
    "PT Attrition (actual)": "Roster entry: recorded part-time departures. "
                             "0 means 'nobody left'; blank means 'use the "
                             "part-time rate'",
    "PT Hires +/-": "Roster entry: part-timers added (or cut) that week — "
                    "lands in Prod HC — PT immediately, never fills forward",
    "Supervisors": "Roster entry (forward-fills)",
    "Supervisor Ratios": "Production HC ÷ Supervisors",
    "Leads/Project": "Roster entry (forward-fills)",
    "Leads/Project Ratios": "Production HC ÷ Leads/Project",
    "Support Staff": "Supervisors + Leads/Project",
    "Overall HC": "Production HC + Support Staff + NH Lab HC",
    "Attrition": "Full-time departures: Attrition (actual) where entered; "
                 "blank FUTURE week = Attrition %/yr ÷ 52 × FT start-of-week; "
                 "blank ELAPSED week = 0 (nobody left)",
    "Attrition (actual)": "Roster entry: recorded departures. 0 means "
                          "'nobody left'; blank means 'use the model'",
    "Transfers +/-": "Roster entry: agents moved between LOBs that week "
                     "(one-week event, never fills forward)",
    "NH Grads": "Class Size × stage survival — or Actual Grads where entered "
                "— landing training + nesting weeks after the class start",
    "Ramp Discount": "Ramping grads × (1 − productivity) across the ramp "
                     "weeks, decaying at the weekly attrition rate",
    "PT Discount": "Prod HC — PT × (1 − PT hours ÷ paid hours)",
    "Closure Discount": "Staffed (before this row) × open hours lost to "
                        "holiday closures that week ÷ Open hours/week",
    "NH Lab HC": "Roster entry: new hires in the coaching lab taking calls — "
                 "not in Production HC until their class graduates",
    "Lab FTE": "NH Lab HC × Coaching-lab productivity %",
    "LOA": "Roster entry: on leave — stays in Production HC, comes out of "
           "Staffed FTE (full-time pull). Leave blank when Shrinkage % already includes leave",
    "Mentors": "Roster entry: coaching a class — stays in Production HC, "
               "comes out of Staffed FTE (full-time pull)",
    "Staffed FTE": "(Prod HC — FT − LOA − Mentors) − PT Discount − "
                   "Ramp Discount + Lab FTE − Closure Discount",
    "Net FTE": "Staffed FTE − Required FTE",
    EXPOSURE_SHORT_ROW: "Net FTE added over the lines that are SHORT that week",
    EXPOSURE_OVER_ROW: "Net FTE added over the lines that are OVER that week — it does not staff another line",
    EXPOSURE_COUNT_ROW: "How many lines are below their Required FTE that week",
    "Volume Capacity": "The most contacts this staffing can carry. Workload: Staffed FTE "
                       "× Available Hrs/FTE × 3600 ÷ AHT ÷ (1 + workload margin). Erlang: the "
                       "volume at which Required FTE reaches Staffed FTE",
    "Actual Offered": "ACD actual contacts for the week",
    "Actual Variance": "Actual Offered − Forecast (final)",
    "CPM (actual)": "Actual Offered × 52 ÷ the membership the model used "
                    "that week",
    "CPM (plan)": "The CPM the demand grid planned for that week",
    CPM_DESEAS_ROW: "CPM (actual) ÷ that week's seasonal factor (the index in use × "
                    "the factor that keeps the annual total) — the level to compare "
                    "with CPM (plan): equal when actual contacts match the forecast",
}
_PLAN_ROW_FORMULAS = {k: relabel(v) for k, v in _PLAN_ROW_FORMULAS.items()}


def attrition_trend_frame(plan: pd.DataFrame, roster: pd.DataFrame,
                          line: str = "all") -> pd.DataFrame | None:
    """Cumulative recorded vs modelled departures for one line, through the
    LAST week with a recorded figure. None when nothing was ever recorded.
    Cumulative on purpose: weekly counts of 0, 1 and 2 are too lumpy to read
    as a trend, while a running total pulling away from the modelled line is
    exactly "the rate is wrong", and the gap at the last recorded week is how
    many people you are ahead of or behind plan. The modelled series runs to
    the horizon (dashed beyond the last actual on the chart); the actual stops
    where the record does — elapsed blank weeks count as 0 in the walk, but
    plotting them as recorded zeros would dress a lapse up as evidence.
    Recorded figures come from the ROSTER, not the plan row: the engine
    writes 0 into the plan's actual row for elapsed blank weeks (its
    blank-elapsed-is-0 rule), which would make every elapsed week look
    recorded.
    Since 2026-09-17 the recorded series INCLUDES transfers out of the line
    (negative `Transfers +/-`) — see `_attrition_weekly`."""
    w = _attrition_weekly(plan, roster, line)
    if w is None:
        return None
    act, mod, _hc, last, xo = w
    cum_act = np.cumsum(act + xo)
    cum_mod = np.cumsum(mod)
    return pd.DataFrame({"Week": plan["Week"].tolist(),
                         "Modelled": cum_mod.round(2),
                         "Recorded": np.where(np.arange(len(act)) <= last, cum_act, np.nan).round(2),
                         "recorded_through": last})


def _line_arrays(plan: pd.DataFrame, roster: pd.DataFrame, line: str):
    """(recorded with NaN where blank, modelled, start-of-week HC, transfers
    out) for one line — no 'nothing recorded' judgement, so lines can be
    summed before that call is made."""
    act_col, mod_col = (("Attrition (actual)", "Attrition (modelled)") if line == "ft"
                        else ("PT Attrition (actual)", "Attrition — PT (modelled)"))
    if act_col not in roster.columns or mod_col not in plan.columns or len(roster) != len(plan):
        return None
    act = pd.to_numeric(roster[act_col], errors="coerce").to_numpy(dtype=float)
    mod = pd.to_numeric(plan[mod_col], errors="coerce").fillna(0).to_numpy(dtype=float)
    if line == "ft":
        start = pd.to_numeric(plan["Prod HC — FT (start)"], errors="coerce").fillna(0).to_numpy(dtype=float)
        xo = (np.clip(-pd.to_numeric(roster["Transfers +/-"], errors="coerce")
                      .fillna(0).to_numpy(dtype=float), 0.0, None)
              if "Transfers +/-" in roster.columns else np.zeros(len(act)))
    else:   # start-of-week PT = end + departures − hires; PT has no transfers
        start = (pd.to_numeric(plan["Prod HC — PT"], errors="coerce").fillna(0).to_numpy(dtype=float)
                 + pd.to_numeric(plan["Attrition — PT"], errors="coerce").fillna(0).to_numpy(dtype=float)
                 - pd.to_numeric(plan["PT Hires +/-"], errors="coerce").fillna(0).to_numpy(dtype=float))
        xo = np.zeros(len(act))
    return act, mod, start, xo


def _attrition_weekly(plan: pd.DataFrame, roster: pd.DataFrame, line: str = "all"):
    """(recorded, modelled, start-of-week HC, last recorded index, transfers
    out) — or None when nothing was recorded. `line` is "ft", "pt" or "all".
    **"all" is what the pages show (user 2026-09-18: "combine PT and FT, PT
    attrition is not modelled")**: one series, departures from both lines
    against the modelled figure of both (PT's is 0 at the default PT rate),
    on the combined start-of-week headcount. A week counts as recorded when
    EITHER line has a figure."""
    if line == "all":
        parts = [x for x in (_line_arrays(plan, roster, "ft"), _line_arrays(plan, roster, "pt"))
                 if x is not None]
        if not parts:
            return None
        acts = np.vstack([x[0] for x in parts])
        any_rec = np.isfinite(acts).any(axis=0)
        if not any_rec.any():
            return None
        last = int(np.flatnonzero(any_rec).max())
        act = np.where(any_rec, np.nansum(acts, axis=0), 0.0)
        mod = sum(x[1] for x in parts)
        start = sum(x[2] for x in parts)
        xo = sum(x[3] for x in parts)
        return act, mod, start, last, xo
    arr = _line_arrays(plan, roster, line)
    if arr is None:
        return None
    act, mod, start, xo = arr
    if not np.isfinite(act).any():
        return None
    last = int(np.flatnonzero(np.isfinite(act)).max())
    return np.nan_to_num(act, nan=0.0), mod, start, last, xo


def _monthly_rows(weeks: list[str], rec: np.ndarray, mod: np.ndarray, hc: np.ndarray,
                  last: int, xo: np.ndarray | None = None,
                  proj_mod: np.ndarray | None = None,
                  proj_hc: np.ndarray | None = None) -> pd.DataFrame:
    """Month-over-month to date. A week belongs to the month its WEDNESDAY is in
    (`period_key`, the Budget page's calendar — one calendar for contacts and
    attrition). "To date" = through the last recorded week; the modelled
    figure is summed over the SAME weeks, so a month with two of four weeks
    recorded compares two against two and says so. Rates are Σ departures ×
    52 ÷ Σ start-of-week headcount over the counted weeks — the sidebar's
    measured definition, so the two agree. Assumed %/yr is derived the same
    way from the modelled departures, which makes the consolidated figure a
    headcount-weighted blend of the LOBs' assumptions for free.

    `proj_mod`/`proj_hc` (default: `mod`/`hc`) feed the whole-year
    `Projected` columns. The consolidated view passes them UNMASKED: its
    `mod`/`hc` stop at each LOB's last record, which is right for the
    like-for-like comparison and wrong for a projection."""
    months = [period_key(w, "Monthly") for w in weeks]
    proj_mod = mod if proj_mod is None else proj_mod
    proj_hc = hc if proj_hc is None else proj_hc
    order = list(dict.fromkeys(months))
    xo = np.zeros(len(rec)) if xo is None else xo
    rows, ytd_r, ytd_m, cum_proj = [], 0.0, 0.0, 0.0
    for m in order:
        idx_all = [i for i, k in enumerate(months) if k == m]
        idx = [i for i in idx_all if i <= last]
        # The WHOLE year (user 2026-09-18: "show me the rest of the months
        # with just projected"): every month gets a row. `Projected` is the
        # modelled figure over ALL of the month's weeks; `Modelled` stays the
        # like-for-like figure over the weeks actually recorded, so a partial
        # month's Δ still compares two weeks against two. Months past the
        # last record carry Projected only — Recorded and Δ blank, never 0.
        proj = float(proj_mod[idx_all].sum())
        h_all = float(proj_hc[idx_all].sum())
        cum_proj += proj
        if not idx:
            rows.append({
                "Month": m, "Weeks": f"{len(idx_all)} (projected)",
                "Departures": np.nan, "Transfers out": np.nan,
                "Recorded": np.nan, "Modelled": np.nan, "Δ": np.nan,
                "Recorded %/yr": np.nan,
                "Assumed %/yr": (round(proj * 52 / h_all * 100, 1) if h_all > 0 else np.nan),
                "Projected": round(proj, 1),
                "YTD recorded": np.nan, "YTD modelled": np.nan, "YTD Δ": np.nan,
                "Year projected (cum.)": round(cum_proj, 1),
            })
            continue
        dep, x, md, h = (float(rec[idx].sum()), float(xo[idx].sum()),
                         float(mod[idx].sum()), float(hc[idx].sum()))
        r = dep + x                    # recorded = departures + transfers out
        ytd_r += r
        ytd_m += md
        rows.append({
            "Month": m,
            "Weeks": (f"{len(idx)} of {len(idx_all)}" if len(idx) < len(idx_all) else str(len(idx))),
            "Departures": round(dep, 1), "Transfers out": round(x, 1),
            "Recorded": round(r, 1), "Modelled": round(md, 1), "Δ": round(r - md, 1),
            "Recorded %/yr": (round(r * 52 / h * 100, 1) if h > 0 else np.nan),
            "Assumed %/yr": (round(md * 52 / h * 100, 1) if h > 0 else np.nan),
            "Projected": round(proj, 1),
            "YTD recorded": round(ytd_r, 1), "YTD modelled": round(ytd_m, 1),
            "YTD Δ": round(ytd_r - ytd_m, 1),
            "Year projected (cum.)": round(cum_proj, 1),
        })
    return pd.DataFrame(rows)


def attrition_by_month(plan: pd.DataFrame, roster: pd.DataFrame,
                       line: str = "all") -> pd.DataFrame | None:
    """One LOB's month-over-month recorded vs modelled departures to date."""
    w = _attrition_weekly(plan, roster, line)
    if w is None:
        return None
    rec, mod, hc, last, xo = w
    return _monthly_rows(plan["Week"].tolist(), rec, mod, hc, last, xo)


def attrition_by_month_consolidated(lobs: dict, line: str = "all") -> pd.DataFrame | None:
    """Org-wide: departures and headcount summed across LOBs week by week,
    each LOB counted through ITS OWN last recorded week (a line that stopped
    recording in June contributes nothing to August rather than zeros)."""
    n = None
    tot_r = tot_m = tot_h = None
    weeks = None
    last_any = -1
    proj = []          # (modelled, start HC) of EVERY line, recorded or not
    for d in lobs.values():
        plan = compute_plan(d)
        lines = ("ft", "pt") if line == "all" else (line,)
        parts = [x for x in (_line_arrays(plan, d["roster"], ln) for ln in lines)
                 if x is not None]
        if parts:
            proj.append((sum(x[1] for x in parts), sum(x[2] for x in parts)))
        w = _attrition_weekly(plan, d["roster"], line)
        if w is None:
            continue
        rec, mod, hc, last, xo = w
        if tot_r is None:
            n = len(rec)
            weeks = plan["Week"].tolist()
            tot_r, tot_m, tot_h, tot_x = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        if len(rec) != n:
            continue
        mask = np.arange(n) <= last
        tot_r += np.where(mask, rec, 0.0)
        tot_m += np.where(mask, mod, 0.0)
        tot_h += np.where(mask, hc, 0.0)
        tot_x += np.where(mask, xo, 0.0)
        last_any = max(last_any, last)
    if tot_r is None:
        return None
    # The projection is the whole org's modelled year — every line through
    # every week, including a line that has recorded nothing yet.
    proj = [(m, h) for m, h in proj if len(m) == n]
    p_mod = sum((m for m, _ in proj), np.zeros(n))
    p_hc = sum((h for _, h in proj), np.zeros(n))
    return _monthly_rows(weeks, tot_r, tot_m, tot_h, last_any, tot_x,
                         proj_mod=p_mod, proj_hc=p_hc)


def _safe_name(x) -> str:
    """Filename-safe LOB name for an export."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(x or "plan")).strip("-") or "plan"


# ---- exports: one shape and one file name for both front ends ----------------
# WEEKS DOWN, metrics across — the orientation a spreadsheet (or an assistant
# reading one) can line up against a workbook. The on-screen tables are
# weeks-across because that reads better; a file that has to be JOINED wants
# the week as a key column, one row per week. Rounded to 3 decimals rather
# than the 1 shown on screen, so a comparison is not chasing display rounding.
EXPORT_WORKING = "working plan"


def plan_export(plan: pd.DataFrame, lob, year, scope: str | None = None,
                lobs: dict | None = None, all_lines: bool = False) -> tuple[str, pd.DataFrame]:
    """(file name, frame) for the Capacity Plan export: every computed row
    for every week, as shown on the page (actual rows included when loaded).

    `all_lines`: the frame is several lines added up. On a plan with phone
    AND chat lines the file name and the "Line of business" column then say
    WHICH were added (2026-12-16: phones, chat and both exported under one
    name with three different headcounts). A one-channel plan keeps the name
    it always had. The columns are the same either way — the scope, the
    lines and the plan version go in the existing first column, so nothing
    that reads these files by column breaks."""
    flat = plan.copy().rename(columns=display_label)      # the names on screen
    if not all_lines:
        flat.insert(0, "Line of business", str(lob or ""))
        return f"plan_{year}_{_safe_name(lob)}.csv", flat.round(3)
    lobs = _S().lobs if lobs is None else lobs
    names = channel_names(scope, lobs)
    try:
        base = _S().get("loaded_version")
    except Exception:                     # noqa: BLE001 — no session bound: just say working
        base = None
    which = EXPORT_WORKING + (f" (opened from published v{base})" if base else "")
    if channel_scopes(lobs):
        if scope not in _CHANNEL_FILE_TAG:
            scope = CHANNEL_SCOPE_DEFAULT
        label = (f"All LOBs — {_CHANNEL_SCOPE_NAME[scope]} ({len(names)} of {len(lobs)}: "
                 f"{', '.join(names)}) — {year} {which}")
        fname = f"plan_{year}_Consolidated_{_CHANNEL_FILE_TAG[scope]}.csv"
    else:
        # one channel: there is only one thing "all LOBs" can mean — the file
        # name and the first column stay exactly as they always were
        label, fname = str(lob or ""), f"plan_{year}_{_safe_name(lob)}.csv"
    flat.insert(0, "Line of business", label)
    return fname, flat.round(3)


def reconciliation_export(recon: pd.DataFrame, lob, year) -> tuple[str, pd.DataFrame]:
    """(file name, frame) for the reconciliation export: one row per week
    the actuals cover, a column per Plan / Actual / Var row."""
    flat = recon.T.copy()
    flat.columns = [str(c) for c in flat.columns]
    flat.insert(0, "Week", [str(w) for w in recon.columns])
    flat.insert(0, "Line of business", str(lob or ""))
    return (f"reconciliation_{year}_{_safe_name(lob)}.csv",
            flat.reset_index(drop=True).round(3))


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """An export as bytes. UTF-8 WITH a byte-order mark: the row names carry
    dashes ("Contacts — Plan") and Excel reads a mark-less UTF-8 file as the
    Windows code page, turning each into three junk characters."""
    return frame.to_csv(index=False).encode("utf-8-sig")


def _model_members(lob: str | None, weeks) -> np.ndarray | None:
    """The membership series the MODEL used, week by week: the org-wide
    forecast spread with `Members (actual)` REPLACING it wherever a real figure
    was entered — exactly the rule compute_plan applies.

    Using the model's own series (rather than requiring actual membership, as
    the aggregate measured_cpm() does) is what makes a per-week CPM readable
    today: no team has entered actual membership yet, and a column that is
    blank in every row teaches nobody anything. Membership is org-wide, so any
    SHARING LOB's frame answers for all of them — that is what
    apply_global_members guarantees — which is why the consolidated view can
    use the first. Once any LOB owns its own base that stops being true, so
    the consolidated readout is OMITTED rather than divided by the wrong
    denominator (honest omission over a silent guess)."""
    lobs = _S().get("lobs") or {}
    if lob is None and any(_lob_owns_members(v.get("assumptions"))
                           for v in lobs.values()):
        return None
    d = lobs.get(lob) if lob else next(iter(lobs.values()), None)
    if d is None:
        return None
    dem = d["demand"]
    if len(dem) != len(weeks) or "Members" not in dem.columns:
        return None
    m = pd.to_numeric(dem["Members"], errors="coerce").to_numpy(dtype=float)
    if "Members (actual)" in dem.columns:
        ma = pd.to_numeric(dem["Members (actual)"], errors="coerce").to_numpy(dtype=float)
        m = np.where(np.isnan(ma), m, ma)
    return m


def _planned_cpm(lob: str | None, weeks) -> np.ndarray | None:
    """The CPM sitting in the demand grid, for the row above. Consolidated view
    has no single CPM — each LOB applies its own to the shared member base —
    so it returns None rather than an average that means nothing."""
    lobs = _S().get("lobs") or {}
    if lob is None or lob not in lobs:
        return None
    dem = lobs[lob]["demand"]
    if len(dem) != len(weeks) or "CPM" not in dem.columns:
        return None
    return pd.to_numeric(dem["CPM"], errors="coerce").to_numpy(dtype=float)


def _seasonal_factor(lob: str | None, weeks) -> np.ndarray | None:
    """What the plan multiplied each week's flat demand by: the seasonality
    index in use × k, the factor that keeps the annual total — exactly
    `compute_plan`'s `seas * k`, so Model Forecast = Members × CPM ÷ 52 × this.
    None for the consolidated view (each line has its own curve)."""
    lobs = _S().get("lobs") or {}
    if lob is None or lob not in lobs:
        return None
    d, a = lobs[lob]["demand"], lobs[lob].get("assumptions") or {}
    if len(d) != len(weeks) or "CPM" not in d.columns or "Members" not in d.columns:
        return None
    members = pd.to_numeric(d["Members"], errors="coerce")
    if "Members (actual)" in d.columns:
        m_act = pd.to_numeric(d["Members (actual)"], errors="coerce")
        members = m_act.where(m_act.notna(), members)
    cpm = pd.to_numeric(d["CPM"], errors="coerce")
    base = pd.Series(np.where(cpm > 0, members * cpm / WEEKS_PER_YEAR, 0.0), index=d.index)
    seas = effective_seasonality(d, a).clip(lower=0)
    weighted = float((base * seas).sum())
    if weighted <= 0 < float(base.sum()):          # unusable curve: the plan used 1.0
        seas = pd.Series(1.0, index=d.index)
        weighted = float(base.sum())
    k = float(base.sum()) / weighted if weighted > 0 else 1.0
    return (seas * k).to_numpy(dtype=float)


def plan_with_demand_benchmarks(plan: pd.DataFrame, lob: str | None,
                                plans: dict | None = None) -> pd.DataFrame:
    """Append Actual Offered rows (+ variance vs the plan forecast) for weeks
    that overlap the loaded ACD data. Rows are omitted entirely when no weeks
    overlap, so the grid never shows a wall of blanks.

    The WFM feed's own forecast rows were removed with that feed
    (2026-07-31): a second forecast beside the plan's answered a question
    nobody was asking, and this grid now compares the plan against MEASURED
    contacts only.

    Variance convention: actual − plan forecast (positive = more contacts
    arrived than the planner forecast, i.e. we under-forecast)."""
    weeks = plan["Week"].tolist()
    df = plan.copy()
    fcst = plan["Forecast (final)"].to_numpy()

    if lob is None:                       # all lines: complete weeks only, no CPM
        av = consolidated_actual_offered(plans, weeks) if plans else None
        if av is not None:
            df["Actual Offered"] = av
            df["Actual Variance"] = (av - fcst).round(0)
        a = None
    else:
        a = _bench_series("acd_weekly", "Actual Contacts", lob, weeks)
    if a is not None:
        av = a.to_numpy()
        df["Actual Offered"] = av
        df["Actual Variance"] = (av - fcst).round(0)

        # Measured CPM per week, alongside the CPM that was planned. Derived,
        # never entered: actual contacts × 52 ÷ the membership the model used
        # that week. Same definition as measured_cpm(), just not aggregated —
        # so it is a like-for-like check on the assumption sitting in the
        # demand grid rather than a second, differently-defined number.
        mem = _model_members(lob, weeks)
        if mem is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                cpm_act = np.where(mem > 0, av * WEEKS_PER_YEAR / mem, np.nan)
            df["CPM (actual)"] = np.round(cpm_act, 2)
            planned = _planned_cpm(lob, weeks)
            if planned is not None:
                df["CPM (plan)"] = np.round(planned, 2)
            # The same measured CPM with the seasonal shape taken out (user
            # 2026-12-10). CPM (actual) rises and falls with the season, so
            # against the flat CPM (plan) a peak week always looks like a miss.
            # Dividing by the factor the PLAN applied that week leaves the
            # level: it equals CPM (plan) when actual contacts match the
            # forecast, so a gap is a real difference in contact rate. A week
            # the curve sets to 0 has no level to recover — blank.
            fac = _seasonal_factor(lob, weeks)
            if fac is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    df[CPM_DESEAS_ROW] = np.round(
                        np.where(fac > 0, cpm_act / fac, np.nan), 2)

    order = ["Week", "Model Forecast", "Forecast (final)",
             "Actual Offered", "Actual Variance",
             "CPM (plan)", "CPM (actual)", CPM_DESEAS_ROW,
             "Workload (hrs)", "Available Hrs/FTE", "Required FTE",
             "Workload Req FTE", "Erlang Req FTE",
             "Production HC (start)", "Production HC",
             "Prod HC — FT (start)", "Prod HC — FT", "Prod HC — PT",
             "Supervisors", "Supervisor Ratios", "Leads/Project", "Leads/Project Ratios", "Support Staff", "Overall HC",
             "Attrition", "Attrition (actual)", "Attrition (modelled)",
             "Transfers +/-", "NH Grads",
             "Attrition — PT", "PT Attrition (actual)", "Attrition — PT (modelled)",
             "PT Hires +/-",
             "Ramp Discount",
             "PT Discount", "Closure Discount", "NH Lab HC", "Lab FTE",
             "LOA", "Mentors", "Staffed FTE", "Net FTE",
             EXPOSURE_SHORT_ROW, EXPOSURE_OVER_ROW, EXPOSURE_COUNT_ROW,
             "Volume Capacity"]
    return df[[c for c in order if c in df.columns]]


def build_reconciliation(plan: pd.DataFrame, lob_data: dict, lob: str) -> pd.DataFrame | None:
    """Plan vs. measured-actual reconciliation for one LOB, weeks-as-columns.

    Each reconcilable metric contributes a Plan / Actual / Variance triple
    (Variance = Actual − Plan); service metrics with no plan target show actual
    only. Weeks with no overlapping actuals are dropped, so the table appears
    only where real data exists."""
    weeks = plan["Week"].tolist()
    a = lob_data["assumptions"]
    pf = plan.set_index("Week")
    dem = lob_data["demand"].set_index("Week")
    rows: dict[str, pd.Series] = {}

    def const(v):
        return pd.Series([v] * len(weeks), index=weeks, dtype="float")

    def triple(name, plan_s, act_s):
        rows[f"{name} — Plan"] = plan_s.reindex(weeks)
        rows[f"{name} — Actual"] = act_s
        rows[f"{name} — Var"] = act_s - plan_s.reindex(weeks)

    # Every actual now comes from the ACD feed (2026-07-31). It measures all
    # of these directly, and the plan reconciles against MEASURED reality —
    # never against another system's forecast.
    off = _bench_series("acd_weekly", "Actual Contacts", lob, weeks)
    if off is not None:
        triple("Contacts", pf["Forecast (final)"], off)
    aht = _bench_series("acd_weekly", "Actual AHT (sec)", lob, weeks)
    if aht is not None:
        triple("AHT (sec)", dem["AHT (sec)"], aht)
    # SL% reconciles against the LOB's own target assumption. It used to
    # reconcile against the WFM forecast's SL, which made this row a
    # forecast-vs-forecast comparison the plan had no stake in; the target is
    # policy the team actually sets and is answerable for.
    sla = _bench_series("acd_weekly", "Actual SL %", lob, weeks)
    if sla is not None:
        triple("SL %", const(a.get("sl_target_pct")), sla)
    stf = _bench_series("acd_weekly", "Actual Staffed FTE", lob, weeks)
    shr = _bench_series("acd_weekly", "In-Office Shrink %", lob, weeks)
    if stf is not None and shr is not None:
        # Both sides in FTE AVAILABLE TO TAKE CALLS (this row only — the
        # chart is in the plan's own FTE, see demand_supply_fte):
        # payroll Required × (1 − planned shrinkage) vs logged-in time minus
        # AUX. Comparing payroll Required with logged-in time read "short" by
        # the out-of-office share every week.
        _av = 1 - _weekly_assumption(dem, "Shrinkage %",
                                     a.get("shrinkage_pct", 32.0), len(weeks)) / 100
        triple("Available FTE (req vs staffed)",
               pd.Series(pf["Required FTE"].to_numpy(dtype=float) * _av, index=pf.index).round(1),
               stf * (1 - shr / 100))
    if shr is not None:
        # Plan side is the weekly column now, not one scalar for the year.
        triple("Shrink %", dem.get("Shrinkage %",
                                   const(a.get("shrinkage_pct"))), shr)
    occ = _bench_series("acd_weekly", "Occupancy % (actual)", lob, weeks)
    if occ is not None:
        triple("Occupancy %", const(a.get("occupancy_pct")), occ)
    asa = _bench_series("acd_weekly", "Actual ASA (sec)", lob, weeks)
    if asa is not None:
        rows["ASA (sec) — Actual"] = asa
    # Abandon is a RATE now, and correct for the first time. The WFM feed's
    # Actual_Abandonment is a per-interval COUNT (0-16 on the sample) which
    # wfm_weekly ran a volume-weighted AVERAGE over — so the old
    # "Abandon — Actual" was neither a rate nor a total. ARC read 0.70 where
    # the truth is 19 abandons on 126 offered = 15.1%.
    ab = _bench_series("acd_weekly", "Abandon %", lob, weeks)
    if ab is not None:
        rows["Abandon % — Actual"] = ab

    if not rows:
        return None
    wide = pd.DataFrame(rows, index=weeks)
    actual_cols = [c for c in wide.columns if c.endswith("Actual")]
    wide = wide.dropna(how="all", subset=actual_cols)  # keep only weeks with actuals
    return wide.T if not wide.empty else None


def _org_actual_aht(lobs: list[str], weeks: list[str]) -> tuple[float, int] | None:
    """(org-wide actual AHT in seconds, weeks covered), CONTACT-WEIGHTED.

    Weighted, not averaged. A plain mean over LOBs would let Wires — a few
    hundred contacts a week — pull the org number as hard as Customer Support at
    forty thousand, and the result would not be the AHT of any real call.
    `_bench_series` sums its column, which is right for contacts and nonsense
    for a rate, so the per-LOB series are combined here instead of asking it
    for a consolidated one. Partial feed weeks are already excluded inside it.
    """
    num = den = 0.0
    covered: set = set()
    for lob in lobs:
        a = _bench_series("acd_weekly", "Actual AHT (sec)", lob, weeks)
        c = _bench_series("acd_weekly", "Actual Contacts", lob, weeks)
        if a is None or c is None:
            continue
        a = pd.to_numeric(a, errors="coerce")
        c = pd.to_numeric(c, errors="coerce")
        m = a.notna() & c.notna() & (c > 0)
        if not m.any():
            continue
        num += float((a[m] * c[m]).sum())
        den += float(c[m].sum())
        covered |= set(a.index[m])
    return (num / den, len(covered)) if den > 0 else None


def _org_measured_attrition(plans: dict) -> dict | None:
    """Annualized attrition across every LOB, from the weeks a planner actually
    entered an Attrition (actual) figure.

    Returns the INPUTS as well as the answer — pct, weeks, departures,
    avg_at_risk, blank_elapsed — so the tile can show its own arithmetic
    instead of asking anyone to take 42.6% on faith.

    Aggregated from the numerator and denominator — Σ departures ÷ Σ
    headcount-at-risk × 52 — NOT by averaging the per-LOB percentages, which
    would weigh a 12-person specialty line the same as the main group.
    Deliberately counts ENTERED weeks only, the same discipline as
    measured_attrition_pct: a week nobody recorded is missing data, and letting
    it read as zero departures would teach the org a falsely low rate.
    Caller must respect ATTR_MIN_WEEKS before presenting it as fact."""
    dep = risk = 0.0
    weeks_recorded = blanks = 0
    for name, d in _S().lobs.items():
        ros = d["roster"]
        if "Attrition (actual)" not in ros.columns or name not in plans:
            continue
        act = pd.to_numeric(ros["Attrition (actual)"], errors="coerce").to_numpy(dtype=float)
        m = ~np.isnan(act)
        if not m.any():
            continue
        hc = plans[name]["Prod HC — FT"].to_numpy(dtype=float)   # PT never attrites
        start = np.concatenate(([float(d["assumptions"]["starting_hc"])], hc[:-1]))
        dep += float(act[m].sum())
        risk += float(start[m].sum())
        weeks_recorded = max(weeks_recorded, int(m.sum()))
        # Elapsed weeks with NOTHING entered are the inflation risk: they are
        # excluded from the denominator, so recording only the weeks where
        # someone LEFT divides by the bad weeks alone and annualizes from
        # them. The walk already reads a blank elapsed week as zero
        # departures; the measurement deliberately does not, to stop Adopt
        # learning a falsely LOW rate from missing data. That asymmetry is
        # correct but it has a mirror image, so it has to be visible.
        blanks += int((_weeks_passed(d["demand"]["Week"].tolist()) & ~m).sum())
    if risk <= 0:
        return None
    return {"pct": float(dep / risk * 52 * 100), "weeks": weeks_recorded,
            "departures": dep, "avg_at_risk": risk / max(weeks_recorded, 1),
            "blank_elapsed": blanks}


def _compact(v: float) -> str:
    """2,175,004 → "2.18M". Contact volumes run to seven digits and five tiles
    across is not seven digits of room; the exact figure goes in the sub line."""
    if abs(v) >= 1_000_000:
        return f"{v / 1_000_000:,.2f}M"
    if abs(v) >= 10_000:
        return f"{v / 1_000:,.1f}k"
    return f"{v:,.0f}"


def period_key(iso_week: str, grain: str) -> str:
    """Which month/quarter a plan week belongs to. Convention (director's
    rule, 2026-12-01): a week belongs to the period its WEDNESDAY is in, so a
    week straddling a month boundary counts once — the same rule that decides
    which plan year a week is in (`week_starts`). It was the Monday until
    then. Stated plainly on the page — leadership will ask."""
    d = week_owner_date(iso_week)
    if grain == "Quarterly":
        return f"{d.year} Q{(d.month - 1) // 3 + 1}"
    return f"{d.year}-{d.month:02d} {d.strftime('%b')}"


def budget_table(grain: str, lobs: dict | None = None) -> tuple[pd.DataFrame, list]:
    """(long table, period order) — the budget artifact. See `_budget_tables`."""
    return _budget_tables(grain, lobs)[:2]


def published_day(snap: dict) -> date | None:
    """The day a stored version was published; None when it carries no date. An
    approved budget is worked out as of this day (`compute_plan(today=)`): with
    today's clock every passed week with no recorded attrition loses the
    leavers the budget expected, and its staffing reads too high. Never later
    than today: a PC with a wrong clock can stamp a day that has not come."""
    try:
        return min(date.fromisoformat(str(snap.get("published_at") or "")[:10]), _today())
    except ValueError:
        return None


def _budget_tables(grain: str, lobs: dict | None = None, today: date | None = None
                   ) -> tuple[pd.DataFrame, list, pd.Series]:
    """(long table, period order, the all-lines peak per period).

    The peak for every line TOGETHER is the period's busiest single week: the
    lines are added up week by week first, then the highest week is taken. It
    is not the sum of the lines' own peaks, which fall in different weeks — no
    week needs that many people (audit 2026-12-22, F24: 141.2 shown against a
    true 121.1).

    Per LOB per period: contacts are SUMMED (a volume budget), FTE figures are
    AVERAGED across the period's weeks (headcount is a level, not a flow), and
    peak required FTE is the MAX (the week the period has to survive).
    `lobs` defaults to the working plan; scenario compare passes parsed
    snapshot payloads instead. `today` is for a budget: see `published_day`."""
    rows, order = [], []
    together: dict = {}                    # week -> Required FTE of every line
    for lob, d in (_S().lobs if lobs is None else lobs).items():
        plan = compute_plan(d, today=today)
        weeks = plan["Week"].tolist()
        for w, r in zip(weeks, pd.to_numeric(plan["Required FTE"], errors="coerce").fillna(0.0)):
            together[w] = together.get(w, 0.0) + float(r)
        keys = [period_key(w, grain) for w in weeks]
        for k in keys:
            if k not in order:
                order.append(k)
        g = plan.assign(_p=keys).groupby("_p", sort=False)
        for per, sub in g:
            rows.append({
                "LOB": lob, "Period": per, "Weeks": int(len(sub)),
                "Contacts": float(sub["Forecast (final)"].sum()),
                "Avg Required FTE": float(sub["Required FTE"].mean()),
                "Peak Required FTE": float(sub["Required FTE"].max()),
                "Avg Staffed FTE": float(sub["Staffed FTE"].mean()),
                "Worst Net FTE": float(sub["Net FTE"].min()),
                "Avg Overall HC": float(sub["Overall HC"].mean())
                if "Overall HC" in sub.columns else np.nan,
            })
    long = pd.DataFrame(rows)
    peak: dict = {}
    for w, r in together.items():
        k = period_key(w, grain)
        peak[k] = max(peak.get(k, r), r)
    return long, order, pd.Series(peak, dtype=float).reindex(order)


# ---- headcount budget: typed monthly figures vs. the plan's monthly average --
# User 2026-12-03: "input by month the budget monthly average headcount by LOB
# across the top and the month on the rows … compare to the current monthly
# average based on the inputs in the plan". The budget is TYPED (Finance's
# number) and kept in its own file per year (`collab.write_hc_budget`), never
# in a plan. The plan side counts people the way that budget does:
#   Production HC + new hires from the day they start (+ Leads/Project for the
#   lines whose budget includes leads — the smaller specialty lines).
# NH Lab HC is NOT added: those are the same new hires, already counted here.
HC_BUDGET_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
HC_BUDGET_TOTAL = "Total"
HC_BUDGET_LIMITS = (0.0, 100000.0)


def nh_pipeline_hc(weeks: list[str], nh: pd.DataFrame) -> np.ndarray:
    """New hires on the payroll but not yet in Production HC, per week: the
    class size through training, then what the training-stage attrition
    leaves through coaching. From graduation on they are in Production HC
    (`nh_production_adds`), so the two never count the same person. Same
    skip rules as that function — a half-typed row counts for nothing."""
    out = np.zeros(len(weeks))
    if nh is None or len(nh) == 0 or "Class Start Week" not in nh.columns:
        return out
    idx = {w: i for i, w in enumerate(weeks)}

    def num(v):
        x = pd.to_numeric(v, errors="coerce")
        return 0.0 if pd.isna(x) else float(x)

    for _, r in nh.dropna(subset=["Class Start Week"]).iterrows():
        if r["Class Start Week"] not in idx:
            continue
        size = num(class_size(r))
        stg = class_stage_weeks(r, weeks, idx)
        if size <= 0 or stg is None:
            continue
        start, nest, grad = stg
        out[start:nest] += size
        out[nest:max(nest, grad)] += class_nesting_size(r, size)
    return out


def pt_fte_ratio(a: dict) -> float:
    """What one part-time agent is worth beside a full-timer: Part-time
    hours/week ÷ Paid hours/week, never more than 1.0. The ONE ratio —
    `compute_plan` discounts Staffed FTE with it and the FTE-basis headcount
    budget counts part-timers with it."""
    paid = float(a.get("paid_hours_per_week", 40.0) or 0.0)
    pt = float(a.get("pt_hours_per_week", paid) or 0.0)
    return min(1.0, pt / paid) if paid > 0 else 1.0


HC_BUDGET_FTE_LABEL = "Budget is in FTE — count part-time agents by their hours"
HC_BUDGET_FTE_HELP = ("Tick this when the approved figures are FTE, not people. A part-time "
                      "agent then counts as Part-time hours/week ÷ Paid hours/week (set per "
                      "line in the assumptions) on the plan side. Full-time agents, new hires "
                      "in training and leads count 1.0 each either way. Saved with the budget.")


def hc_budget_fte(year: int | None = None) -> bool:
    """True when the year's saved budget is compared on an FTE basis. A file
    saved before the option existed has no `basis` and reads as headcount."""
    return (hc_budget_saved(year) or {}).get("basis") == "fte"


def hc_budget_weekly(lob_data: dict, plan: pd.DataFrame, leads: bool = False,
                     fte: bool = False) -> np.ndarray:
    """One line's weekly headcount on the budget's own definition. `fte`
    counts each part-time agent as `pt_fte_ratio` of a person; everyone else
    (full-time, trainees, leads) is 1.0 on either basis."""
    hc = pd.to_numeric(plan["Production HC"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if fte and "Prod HC — PT" in plan.columns:
        pt = pd.to_numeric(plan["Prod HC — PT"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        hc = hc - pt * (1.0 - pt_fte_ratio(lob_data.get("assumptions") or {}))
    hc = hc + nh_pipeline_hc(plan["Week"].tolist(), lob_data.get("nh"))
    if leads and "Leads/Project" in plan.columns:
        hc = hc + pd.to_numeric(plan["Leads/Project"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return hc


def hc_budget_saved(year: int | None = None) -> dict | None:
    """The saved budget record for `year` (None when nothing is saved)."""
    return collab.read_hc_budget(_scen(), plan_year() if year is None else year)


def hc_budget_frame(year: int | None = None, lobs: dict | None = None) -> pd.DataFrame:
    """The typed budget as the input grid: months down, one column per line of
    the plan, blank where nothing was typed. A saved line that is no longer in
    the plan is left out here and kept in the file."""
    names = list((_S().lobs if lobs is None else lobs).keys())
    saved = (hc_budget_saved(year) or {}).get("values") or {}
    cols = {}
    for n in names:
        v = list(saved.get(n) or [])[:12]
        v = v + [None] * (12 - len(v))
        cols[n] = pd.to_numeric(pd.Series(v, dtype="object"), errors="coerce").to_numpy(dtype=float)
    return pd.DataFrame(cols, index=pd.Index(HC_BUDGET_MONTHS, name="Month"),
                        columns=names, dtype=float)


def hc_budget_leads(year: int | None = None, lobs: dict | None = None) -> list[str]:
    """Lines whose budget figure includes leads, in plan order."""
    names = list((_S().lobs if lobs is None else lobs).keys())
    inc = set((hc_budget_saved(year) or {}).get("include_leads") or [])
    return [n for n in names if n in inc]


def hc_plan_monthly(leads=None, lobs: dict | None = None,
                    plans: dict | None = None, fte: bool = False) -> pd.DataFrame:
    """The plan's monthly average headcount, months down × lines across. A
    week belongs to the month its Wednesday is in (`period_key`); a month with
    no plan week is blank. `fte` counts part-timers by their hours."""
    src = _S().lobs if lobs is None else lobs
    leads = set(leads or [])
    out = pd.DataFrame(index=pd.Index(HC_BUDGET_MONTHS, name="Month"),
                       columns=list(src.keys()), dtype=float)
    for name, d in src.items():
        plan = plans[name] if plans is not None and name in plans else compute_plan(d)
        month = [week_owner_date(w).month for w in plan["Week"]]
        ser = pd.Series(hc_budget_weekly(d, plan, name in leads, fte)).groupby(month).mean()
        for m, v in ser.items():
            out.loc[HC_BUDGET_MONTHS[int(m) - 1], name] = float(v)
    return out


def hc_budget_compare(budget: pd.DataFrame | None = None, leads=None,
                      year: int | None = None, lobs: dict | None = None,
                      plans: dict | None = None, fte: bool | None = None) -> dict:
    """Budget vs. the working plan, month by month. `budget`/`leads` default
    to what is saved; a front end passes its unsaved grid to preview it.

    Returns {"budget", "plan", "delta"} (months down, lines across, a Total
    column and a "Year avg" row), "long" (one row per month and line, for the
    export), "missing" (lines with no budget typed) and "note".
    Δ = plan − budget: positive means the plan carries more people than the
    budget allows. A blank budget cell gives a blank Δ, never a 0, and the
    Total Δ adds up only the lines that HAVE a budget that month.

    `fte` (default: what is saved) compares on an FTE basis: the plan side
    counts a part-time agent by their hours. "fte" in the result says which."""
    src = _S().lobs if lobs is None else lobs
    names = list(src.keys())
    if budget is None:
        budget = hc_budget_frame(year, src)
    if leads is None:
        leads = hc_budget_leads(year, src)
    fte = hc_budget_fte(year) if fte is None else bool(fte)
    budget = budget.reindex(index=HC_BUDGET_MONTHS, columns=names).astype(float)
    plans = {n: (plans[n] if plans is not None and n in plans else compute_plan(d))
             for n, d in src.items()}
    plan = hc_plan_monthly(leads, src, plans, fte)
    delta = plan - budget
    b, p, dl = budget.copy(), plan.copy(), delta.copy()
    b[HC_BUDGET_TOTAL] = budget.sum(axis=1, min_count=1)
    p[HC_BUDGET_TOTAL] = plan.sum(axis=1, min_count=1)
    dl[HC_BUDGET_TOTAL] = delta.sum(axis=1, min_count=1)
    for f in (b, p, dl):
        f.loc["Year avg"] = f.mean(axis=0, skipna=True)
    # the year's Δ compares like with like: only months that have a budget
    both = budget.notna()
    for n in names:
        dl.loc["Year avg", n] = (float(delta[n][both[n]].mean())
                                 if both[n].any() else np.nan)
    tot = delta.sum(axis=1, min_count=1)
    dl.loc["Year avg", HC_BUDGET_TOTAL] = float(tot.mean()) if tot.notna().any() else np.nan
    rows = []
    for n in names:
        for m in HC_BUDGET_MONTHS:
            rows.append({"Month": m, "Line of business": n,
                         "Budget HC": budget.at[m, n], "Plan HC": plan.at[m, n],
                         "Plan minus budget": delta.at[m, n],
                         "Counts leads": "yes" if n in set(leads) else "no",
                         "Basis": "FTE" if fte else "Headcount"})
    missing = [n for n in names if not budget[n].notna().any()]
    partial = [n for n in names if budget[n].notna().any() and not budget[n].notna().all()]
    bits = []
    if missing:
        bits.append("No budget typed for " + ", ".join(missing) + ".")
    if partial:
        bits.append("Some months are blank for " + ", ".join(partial) + ".")
    if missing or partial:
        bits.append("The Total difference adds up only the lines that have a budget in that "
                    "month, and the Year avg difference covers only the months that have one.")
    if fte:
        # Honest about where the option does nothing: part-timers whose hours
        # are set equal to full-time (the default) still count 1.0 each.
        flat = [n for n, d in src.items()
                if pt_fte_ratio(d.get("assumptions") or {}) >= 1.0 and "Prod HC — PT" in plans[n]
                and float(pd.to_numeric(plans[n]["Prod HC — PT"], errors="coerce").fillna(0.0).max()) > 0]
        if flat:
            bits.append("Part-time agents on " + ", ".join(flat) + " still count 1.0 each: "
                        "that line's Part-time hours/week equals its Paid hours/week. Set "
                        "their real hours in the line's assumptions.")
    return {"budget": b, "plan": p, "delta": dl, "long": pd.DataFrame(rows).round(3),
            "missing": missing, "leads": list(leads), "fte": fte, "note": " ".join(bits)}


HC_BUDGET_DEFINITION = (
    "Plan headcount here = **Production HC + new hires from the week they "
    "start** (a class counts before it graduates), averaged over the month's "
    "weeks. Lines ticked below also add **Leads/Project**. A week belongs to "
    "the month its Wednesday is in. Difference = plan − budget: positive "
    "means the plan carries more people than budgeted.")
HC_BUDGET_DEFINITION_FTE = (
    " **Compared in FTE:** a part-time agent counts as Part-time hours/week ÷ "
    "Paid hours/week of a person; full-time agents, new hires in training and "
    "leads count 1.0 each.")


def hc_budget_definition(fte: bool = False) -> str:
    """The sentence above the budget grid, for the basis in use."""
    return HC_BUDGET_DEFINITION + (HC_BUDGET_DEFINITION_FTE if fte else "")


# ---- the new-hire pipeline, week by week -----------------------------------
# The plan grid starts counting a new hire the week they reach production
# ("NH Grads"). This is the stretch before that: the same weeks across, the
# people who have started and are not in Production HC yet.
PIPELINE_TITLE = "New-hire pipeline by week"
PIPELINE_CARRIED = "Carried in from last year"
PIPELINE_ADJUST = "Graduation adjustment"
PIPELINE_ROWS = (PIPELINE_CARRIED, "Class starts", "In training", "In nesting",
                 "Not yet in production", "Left before production", PIPELINE_ADJUST,
                 "Reaching production")
# shown only when they hold something: most plans have neither
PIPELINE_OPTIONAL = (PIPELINE_CARRIED, PIPELINE_ADJUST)
_PIPELINE_RECORDED = "_recorded"          # reaching production from RECORDED grads
PIPELINE_HELP = (
    "Follows every class from its start week until it reaches production. "
    "**Not yet in production** is In training + In nesting — the new hires the "
    "headcount budget counts beside Production HC. **Reaching production** is the "
    "plan's own NH Grads row: from that week they are in Production HC and leave "
    "this table. **Left before production** is people lost on the way: training's "
    "loss the week nesting starts, nesting's the week the class lands — from the "
    "recorded Actual Grads where there is one, the attrition rates otherwise. "
    f"**{PIPELINE_CARRIED}** is a class that started in the prior plan year and is "
    "still in training or nesting: opening headcount, not new hiring, so it is not "
    f"in Class starts. **{PIPELINE_ADJUST}** appears only when a class records more "
    "graduates than it has seats (the class is also named for correction). Each "
    "week: last week's Not yet in production + Carried in + Class starts − Left + "
    "Adjustment − Reaching production.")
CARRIED_MATCH_FIELDS = ("Class Size", "Training Wks", "Coaching Wks", "Training Attr %",
                        "Coaching Attr %", "Actual Grads")
CARRIED_MATCH_MIN = 4     # of the six: an edited carried class still reads as carried


def carried_class_mask(nh: pd.DataFrame, carried, week0: str | None) -> np.ndarray:
    """Which class rows came across from the prior plan year (rollover or
    sync start), by POSITION in `nh`. A row equal to a stored carried row is
    one. So is the best remaining first-week row that still agrees with an
    unclaimed stored row on most fields: a planner who records its graduates
    or stretches its nesting has edited the class, not hired a new one. Each
    stored row claims at most one class."""
    n = 0 if nh is None else len(nh)
    out = np.zeros(n, dtype=bool)
    stored = [c for c in (carried or []) if isinstance(c, dict)]
    if not n or not stored or "Class Start Week" not in nh.columns:
        return out
    rows = [r for _, r in nh.iterrows()]
    open_c = []
    for c in stored:
        hit = next((i for i, r in enumerate(rows) if not out[i] and _row_matches(r, c)), None)
        if hit is None:
            open_c.append(c)
        else:
            out[hit] = True
    for c in open_c:
        best, best_n = None, CARRIED_MATCH_MIN - 1
        for i, r in enumerate(rows):
            if out[i] or week0 is None or str(r.get("Class Start Week")) != str(week0):
                continue
            # a cell blank on BOTH sides says nothing (reviewer 2026-12-16: a
            # new class matched a carried one on two blanks)
            agree = sum(_cells_equal(r.get(k), c.get(k)) for k in CARRIED_MATCH_FIELDS
                        if not (_is_blank(r.get(k)) and _is_blank(c.get(k))))
            if agree > best_n:
                best, best_n = i, agree
        if best is not None:
            out[best] = True
    return out


def pipeline_weekly(weeks: list[str], nh: pd.DataFrame, carried=None) -> pd.DataFrame:
    """One line's classes as a weekly frame (Week + PIPELINE_ROWS), on the
    rules the plan uses: `class_size`, `class_stage_weeks`, `class_nesting_size`,
    Actual Grads over the modelled survivors. In training + In nesting is
    `nh_pipeline_hc` and Reaching production is `nh_production_adds`, week for
    week. `carried`: the line's stored carried classes — those rows open the
    year as inventory instead of counting as new starts."""
    n = len(weeks)
    carry, starts, train, nest_hc, left, adj, rec = (np.zeros(n) for _ in range(7))
    idx = {w: i for i, w in enumerate(weeks)}

    def num(v):
        x = pd.to_numeric(v, errors="coerce")
        return 0.0 if pd.isna(x) else float(x)

    has = nh is not None and len(nh) and "Class Start Week" in nh.columns
    if has:
        was = carried_class_mask(nh, carried, weeks[0] if weeks else None)
        for pos, (_, r) in enumerate(nh.iterrows()):
            if r.get("Class Start Week") is None or pd.isna(r.get("Class Start Week")):
                continue
            size = num(class_size(r))
            stg = class_stage_weeks(r, weeks, idx)
            if size <= 0 or stg is None:
                continue
            s0, nest, grad = stg
            actual = pd.to_numeric(r.get("Actual Grads"), errors="coerce")
            in_nest = class_nesting_size(r, size) if nest < grad else size
            survived = float(actual) if pd.notna(actual) else \
                size * (1 - num(r.get("Training Attr %")) / 100) \
                * (1 - num(r.get("Coaching Attr %")) / 100)
            (carry if was[pos] else starts)[s0] += size
            train[s0:nest] += size
            nest_hc[nest:max(nest, grad)] += in_nest
            if nest < grad and nest < n:
                left[nest] += size - in_nest               # never negative
            if grad < n:
                last = in_nest - survived                  # lost in the final stage
                left[grad] += max(last, 0.0)
                adj[grad] += max(-last, 0.0)               # more graduates than seats
                if pd.notna(actual):
                    rec[grad] += survived
    reach = nh_production_adds(weeks, nh) if has else np.zeros(n)
    return pd.DataFrame({"Week": list(weeks), PIPELINE_CARRIED: carry, "Class starts": starts,
                         "In training": train, "In nesting": nest_hc,
                         "Not yet in production": train + nest_hc,
                         "Left before production": left, PIPELINE_ADJUST: adj,
                         "Reaching production": reach, _PIPELINE_RECORDED: rec})


def pipeline_view(lobs: dict, today: date | None = None) -> dict:
    """The new-hire pipeline for the lines given (one, or several added up):
    {"table" (Week + the rows that hold something), "text", "title", "help",
    "empty", "facts"}. Both apps draw it; every row is a count, so lines add."""
    cols = [*PIPELINE_ROWS, _PIPELINE_RECORDED]
    frames = [pipeline_weekly(d["demand"]["Week"].astype(str).tolist(), class_frame(d["nh"]),
                              d["assumptions"].get("carried_classes"))
              for d in lobs.values()]
    frames = [f for f in frames if len(f)]
    if not frames:
        return {"table": pd.DataFrame(columns=["Week", *PIPELINE_ROWS]), "text": "",
                "title": PIPELINE_TITLE, "help": PIPELINE_HELP, "empty": True, "facts": {}}
    tab = frames[0].copy()
    for f in frames[1:]:
        if f["Week"].tolist() == tab["Week"].tolist():
            tab[cols] = tab[cols].to_numpy() + f[cols].to_numpy()
    weeks = tab["Week"].tolist()
    n = len(weeks)
    empty = not bool((tab[[PIPELINE_CARRIED, "Class starts", "Not yet in production",
                           "Reaching production"]].to_numpy() != 0).any())
    done = _weeks_passed(weeks, today)
    over = bool(done.all())                           # a finished plan year
    now = min(int(done.sum()), n - 1)                 # the week under way
    reach = tab["Reaching production"].to_numpy(dtype=float)
    rec = tab[_PIPELINE_RECORDED].to_numpy(dtype=float)
    left = tab["Left before production"].to_numpy(dtype=float)
    pos = np.arange(n)
    nxt = next((i for i in range(now, n) if reach[i] > 0), None) if not over else None
    facts = {
        "week": weeks[now], "over": over,
        "in_training": float(tab["In training"].iloc[now]),
        "in_nesting": float(tab["In nesting"].iloc[now]),
        "not_in_production": float(tab["Not yet in production"].iloc[now]),
        "next4": float(reach[(pos >= now) & (pos < now + 4)].sum()),
        "next13": float(reach[(pos >= now) & (pos < now + 13)].sum()),
        "next_week": None if nxt is None else weeks[nxt],
        "next_count": 0.0 if nxt is None else float(reach[nxt]),
        "losses_ahead": float(left[pos >= now].sum()),
        "starts": float(tab["Class starts"].sum()),
        "carried": float(tab[PIPELINE_CARRIED].sum()),
        "reached": float(reach.sum()), "recorded": float(rec.sum()),
        "after_year": float(tab["Not yet in production"].iloc[-1]),
    }
    whose = "" if len(lobs) == 1 else f" across {len(lobs)} lines"
    carried_txt = (f", plus **{facts['carried']:,.1f}** carried in from last year"
                   if facts["carried"] else "")
    year_txt = (f"**{facts['reached']:,.1f}** reach production this plan year "
                f"({facts['recorded']:,.1f} recorded, "
                f"{facts['reached'] - facts['recorded']:,.1f} modelled) from "
                f"**{facts['starts']:,.1f}** starting seats{carried_txt}"
                + (f"; {facts['after_year']:,.1f} are still in the pipeline at year end"
                   if facts["after_year"] else "") + ".")
    if empty:
        text = ""
    elif over:
        text = f"This plan year is over{whose}. " + year_txt[0].upper() + year_txt[1:]
    else:
        text = (
            f"Week of {week_words(weeks[now])}{whose}: "
            f"**{facts['not_in_production']:,.1f}** new hires not yet in production "
            f"({facts['in_training']:,.1f} in training, {facts['in_nesting']:,.1f} in nesting). "
            + (f"Next to reach production: **{facts['next_count']:,.1f}** the week of "
               f"{week_words(facts['next_week'])}; {facts['next4']:,.1f} in the next 4 weeks, "
               f"{facts['next13']:,.1f} in the next 13. "
               if nxt is not None else "Nobody else reaches production this plan year. ")
            + (f"{facts['losses_ahead']:,.1f} more are expected to leave before production. "
               if facts["losses_ahead"] >= 0.05 else "")
            + year_txt[0].upper() + year_txt[1:])
    show = ["Week"] + [c for c in PIPELINE_ROWS
                       if c not in PIPELINE_OPTIONAL or bool((tab[c].to_numpy() != 0).any())]
    tab = tab[show].copy()
    tab[show[1:]] = tab[show[1:]].round(1)        # the sentence adds first
    return {"table": tab, "text": text, "title": PIPELINE_TITLE, "help": PIPELINE_HELP,
            "empty": empty, "facts": facts}


CLASS_BUDGET_TITLE = "Headcount against the budget — all lines of business"
CLASS_BUDGET_ROWS = ("Budget HC", "Plan HC", "Plan minus budget")
CLASS_BUDGET_ROWS_PARTIAL = ("Budget HC", "Plan HC — budgeted lines", "Plan minus budget",
                             "Plan HC — lines with no budget", "Plan HC — all lines")
CLASS_BUDGET_NO_BUDGET = ("No headcount budget is saved for {year} yet — type one on the Budget "
                          "page. Plan HC is shown on its own.")


def class_budget_view(year: int | None = None, lobs: dict | None = None,
                      plans: dict | None = None) -> dict:
    """The New-hire classes section's budget strip: the saved headcount budget
    against the working plan for ALL lines added up, months across. It is the
    Budget page's own comparison (`hc_budget_compare`), so the two can never
    disagree, and it moves as classes are added, removed or resized.

    Three rows when every line has a budget in every month. When some do not,
    FIVE (`CLASS_BUDGET_ROWS_PARTIAL`), so the figures reconcile: the budget,
    the plan on the lines that HAVE one, their difference, the plan on the
    lines that do not, and the whole plan. (Three rows used to show a budget
    of 100, a plan of 127 and a difference of −5.) A blank budget is unknown,
    never 0; a typed 0 is a budget of 0."""
    yr = plan_year() if year is None else int(year)
    cmp = hc_budget_compare(year=yr, lobs=lobs, plans=plans)
    T = HC_BUDGET_TOTAL
    months = HC_BUDGET_MONTHS
    names = [c for c in cmp["budget"].columns if c != T]
    bud = cmp["budget"].loc[months, names].astype(float)
    pln = cmp["plan"].loc[months, names].astype(float)
    has_cell = bud.notna()
    has = bool(has_cell.any().any())
    complete = bool(has_cell.all().all())
    d = cmp["delta"][T].drop(index="Year avg")
    if not has or complete:
        rows = CLASS_BUDGET_ROWS
        table = pd.DataFrame({rows[0]: cmp["budget"][T], rows[1]: cmp["plan"][T],
                              rows[2]: cmp["delta"][T]}).T.astype(float).round(1)
        signed = rows[2]
    else:
        rows = CLASS_BUDGET_ROWS_PARTIAL
        covered = pln.where(has_cell).sum(axis=1, min_count=1)
        rest = pln.where(~has_cell).sum(axis=1)          # 0 in a month every line is budgeted
        frame = pd.DataFrame({rows[0]: bud.sum(axis=1, min_count=1), rows[1]: covered,
                              rows[2]: d.astype(float), rows[3]: rest,
                              rows[4]: pln.sum(axis=1, min_count=1)})
        frame.loc["Year avg"] = frame.mean(axis=0, skipna=True)
        frame.loc["Year avg", rows[2]] = cmp["delta"].loc["Year avg", T]
        if covered.isna().any():
            # a month with no budget at all: the budgeted rows would average
            # over fewer months than the others and the column would not add up
            frame.loc["Year avg", [rows[1], rows[3]]] = np.nan
        table = frame.T.astype(float).round(1)
        signed = rows[2]
    table.columns.name = None
    over = [m for m in months if pd.notna(d.get(m)) and float(d[m]) > 0.05]
    no_budget = [n for n in names if not has_cell[n].any()]
    some_months = [n for n in names if has_cell[n].any() and not has_cell[n].all()]
    scope = ""
    if has and not complete:
        bits = []
        if no_budget:
            bits.append("no budget for " + ", ".join(no_budget))
        if some_months:
            bits.append("some months blank for " + ", ".join(some_months))
        scope = (" **Not the whole organization** — " + "; ".join(bits)
                 + ": their plan headcount is shown on its own row and is in no difference.")
    if not has:
        text = CLASS_BUDGET_NO_BUDGET.format(year=yr)
    elif over:
        worst = max(over, key=lambda m: float(d[m]))
        text = (f"**Over budget** in {', '.join(over)} — by up to "
                f"**{float(d[worst]):+,.1f}** in {worst}"
                + (" (budgeted lines only)." if not complete else ".") + scope)
    else:
        room = d.dropna()
        lead = ("**Within budget every month**" if complete
                else "**Within budget on the lines and months that have one**")
        text = (lead + (f" — the tightest is {room.idxmax()} at {float(room.max()):+,.1f}."
                        if len(room) else ".") + scope)
    return {"title": CLASS_BUDGET_TITLE, "table": table, "signed_row": signed,
            "over": over, "has_budget": has, "complete": complete,
            "no_budget": no_budget, "partial_months": some_months,
            "text": text, "note": cmp["note"],
            "definition": ("Plan HC = agents in production + new hires from the week their "
                           "class starts, plus leads on the lines whose budget includes them — "
                           "every line added up, averaged over each month's weeks. It moves as "
                           "you add, remove or resize a class on any line."
                           + (" Compared in FTE: a part-time agent counts by their hours."
                              if cmp["fte"] else ""))}


HC_BUDGET_VIEWS = ["Plan minus budget", "Budget and plan side by side",
                   "Budget", "Plan monthly average"]
HC_BUDGET_DELTA = "Δ"


def hc_budget_view(cmp: dict, view: str) -> tuple[pd.DataFrame, bool]:
    """(table, signed) for one of HC_BUDGET_VIEWS — the same table in both
    apps. Side by side has two-level columns (line, Budget / Plan / Δ);
    `signed` says the whole table is a difference (show the sign)."""
    if view == "Budget and plan side by side":
        parts = {}
        for n in list(cmp["budget"].columns):
            parts[(n, "Budget")] = cmp["budget"][n]
            parts[(n, "Plan")] = cmp["plan"][n]
            parts[(n, HC_BUDGET_DELTA)] = cmp["delta"][n]
        return pd.DataFrame(parts), False
    if view == "Budget":
        return cmp["budget"], False
    if view == "Plan monthly average":
        return cmp["plan"], False
    return cmp["delta"], True


def hc_budget_export(cmp: dict, year) -> tuple[str, pd.DataFrame]:
    """(file name, frame) for the comparison's CSV — one row per month and line."""
    return f"headcount_budget_{int(year)}.csv", cmp["long"]


def parse_hc_budget_value(text) -> tuple[bool, float | None]:
    """A typed or pasted budget cell → (ok, value). Blank clears; thousands
    separators accepted; negatives and non-numbers refused."""
    t = str("" if text is None else text).strip().replace(",", "")
    if t in ("", "—", "-", "nan", "None"):
        return True, None
    try:
        v = float(t)
    except ValueError:
        return False, None
    if not np.isfinite(v) or not (HC_BUDGET_LIMITS[0] <= v <= HC_BUDGET_LIMITS[1]):
        return False, None
    return True, v


def save_hc_budget(frame: pd.DataFrame, leads=None,
                   fte: bool | None = None) -> tuple[dict | None, str | None]:
    """Save the typed budget for the plan year. Returns (record, None) or
    (None, why it was refused). `fte` sets the comparison basis; None keeps
    what the file says. The file is shared by the team, so it needs
    edit control of the year — a Sandbox is private and may not write it.
    Lines saved earlier that are not in this plan are kept."""
    year, user = _plan_year(), _S().user
    if control_refusal(year, "the budget was not saved"):
        return None, (f"Take edit control of {year} to save its headcount "
                      "budget — it is shared by the whole team.")
    names = list(_S().lobs.keys())
    # Read past the few-second liveness cache: what is kept below (lines not
    # in this plan) must come from the file as it is NOW, not a recent copy.
    collab._invalidate(collab.hc_budget_path(_scen(), year))
    prev = (collab.read_hc_budget(_scen(), year) or {})
    values = {k: v for k, v in (prev.get("values") or {}).items() if k not in names}
    f = frame.reindex(index=HC_BUDGET_MONTHS, columns=names)
    for n in names:
        col = pd.to_numeric(f[n], errors="coerce")
        if ((col < HC_BUDGET_LIMITS[0]) | (col > HC_BUDGET_LIMITS[1])).any():
            return None, f"{n}: a budget figure must be between 0 and {HC_BUDGET_LIMITS[1]:,.0f}."
        values[n] = [None if pd.isna(x) else float(x) for x in col]
    keep = [x for x in (prev.get("include_leads") or []) if x not in names]
    inc = keep + [n for n in names if n in set(leads or [])]
    try:
        rec = collab.write_hc_budget(_scen(), year, values, inc, user,
                                     None if fte is None else ("fte" if fte else "heads"))
    except OSError as exc:
        return None, f"Not saved: {exc}"
    return rec, None


# ---- budget baseline: the locked-in plan, and how far we have drifted -------
# `active` is the latest published truth; `budget` is what was committed to
# before the year started. Both point at immutable snapshots, so "drift" is a
# recomputation of two payloads through ONE engine — never a stored number that
# could disagree with the plan it claims to describe.
BUDGET_DRIFT_COLS = ["Contacts", "Avg Required FTE", "Peak Required FTE",
                     "Avg Staffed FTE", "Worst Net FTE", "Avg Overall HC"]


def budget_baseline(year: int | None = None) -> dict | None:
    """The locked budget pointer for `year`, or None if nothing is locked."""
    return collab.read_budget(_scen(), plan_year() if year is None else year)


# Weekly DRIVERS live in the grids, not the assumptions dict, but a planner
# calls them assumptions all the same — "we planned AHT 400" is a demand-grid
# column. They are summarised as the mean across the horizon, with a count of
# how many weeks actually moved, because a single number cannot say whether a
# change was one week or the whole year.
BUDGET_DRIVER_COLS = [("demand", "CPM"), ("demand", "AHT (sec)"),
                      ("demand", "Shrinkage %"),
                      ("demand", "Seasonality"), ("demand", "Members"),
                      ("roster", "LOA"), ("roster", "Mentors"),
                      ("roster", "PT Hires +/-"),
                      ("roster", "Supervisors"), ("roster", "Leads/Project")]


def _num(v):
    try:
        f = float(v)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _serialize_plan_scalar(key: str):
    """Plan-level scalars as the payload serializer would write them, without
    paying to serialize every LOB frame just to read three numbers."""
    if key == "n_weeks":
        return int(_S().n_weeks)
    return _S().get(key)


def _member_variant_payload(me_new: float) -> dict:
    """The working plan with ONLY the year-end member target changed. Members
    re-spread with the SAME linear rule as apply_global_members (org-wide,
    settled); Members (actual) is untouched — actuals are facts, not scenario
    inputs. Round-trips through the payload serializer so the variant mutates
    copies, never the live working frames."""
    p = _serialize_lobs()
    n = int(p["n_weeks"])
    ms = float(p["members_start"] or 0.0)
    members = np.round(np.linspace(ms, float(me_new), n), 0)
    lobs = _payload_lobs(p)
    mm = _monthly_or_none(p.get(MEMBERS_MONTHLY_KEY))
    first = next(iter(lobs.values()), None)
    if mm is not None and any(v is not None for v in mm["forecast"]) and first is not None:
        # Monthly figures keep their SHAPE: the growth above the start figure
        # is scaled so December lands on the new target.
        cur = _year_end_of(ms, p.get("members_end"), mm)
        span = cur - ms
        mm["forecast"] = [None if v is None else float(max(0.0, round(
            ms + (v - ms) * (float(me_new) - ms) / span if abs(span) > 1e-9
            else v + (float(me_new) - cur)))) for v in mm["forecast"]]
        p[MEMBERS_MONTHLY_KEY] = mm
        members = monthly_forecast_weeks(
            mm["forecast"], ms, week_months(first["demand"]["Week"].tolist()))
    for d in lobs.values():
        # An own-base LOB is untouched by an ORG-membership what-if — its
        # demand runs on its own count, which this scenario does not vary.
        if len(d["demand"]) == n and not _lob_owns_members(d.get("assumptions")):
            d["demand"]["Members"] = members
    p["members_end"] = float(me_new)
    p["lobs"] = {lob: {"demand": d["demand"].to_json(orient="split"),
                       "roster": d["roster"].to_json(orient="split"),
                       "nh": d["nh"].to_json(orient="split"),
                       "assumptions": d["assumptions"]}
                 for lob, d in lobs.items()}
    return p


def _scenario_candidates() -> dict:
    """Label → payload for everything comparable: the working plan (None), my
    personal what-ifs, published versions. Snapshot payloads come back whole
    from collab (lobs included), so no extra file reads."""
    cands = {"▶ Working plan": None}

    def add(label, j):
        base, i = label, 2
        while label in cands:          # same name saved twice in one minute
            label, i = f"{base} ({i})", i + 1
        cands[label] = j

    for j in collab.personal_snapshots(_scen(), _S().user):
        add(f"{j.get('name', 'what-if')} · {_when(j.get('published_at', ''))}", j)
    # The locked budget is just a published version, but it is the one people
    # come here to compare against — mark it so it is findable in a long list.
    _b = collab.read_budget(_scen(), plan_year()) or {}
    _bver = _b.get("version")
    for j in collab.changelog(_scen()):
        _star = "★ Budget · " if j["version"] == _bver else ""
        add(f"{_star}v{j['version']} {j.get('name', '')} · "
            f"{j.get('plan_year', DEFAULT_PLAN_YEAR)}", j)
    return cands


def _scenario_frames(payload) -> tuple[dict, dict]:
    """(lobs dict for budget_table, scenario meta). None = the working plan.

    Accepts either a full payload or a listing entry — `_scenario_candidates`
    holds METADATA now, so the plan is fetched here, for the two-to-four
    scenarios actually picked, rather than for every version on every rerun."""
    _from = payload.get("_file") if payload is not None else None
    if payload is not None and "lobs" not in payload and _from:
        payload = collab.load_snapshot(_scen(), _from) or payload
    if payload is not None and "lobs" in payload:
        # A stored file's verdict is remembered, so a compare page does not
        # re-validate its picks on every rerun.
        why = (_judge_content(_file_key(_scen(), _from), payload) if _from
               else payload_damage(payload, strict=False))
        if why:
            raise _SnapshotUnreadable(why)
    if payload is None or "lobs" not in payload:
        return _S().lobs, {
            "plan_year": plan_year(),
            "n_weeks": int(_S().n_weeks),
            "members_start": float(_S().get("members_start", 0.0) or 0.0),
            "members_end": members_year_end()}
    lobs = _payload_lobs(payload)
    ms, me = payload.get("members_start"), payload.get("members_end")
    if ms is None or me is None:       # pre-members-driver snapshots
        first = next(iter(lobs.values()), None)
        m = first["demand"]["Members"] if first is not None else None
        ms = float(m.iloc[0]) if m is not None else 0.0
        me = float(m.iloc[-1]) if m is not None else 0.0
    return lobs, {"plan_year": _payload_year(payload),
                  "n_weeks": int(payload["n_weeks"]),
                  "members_start": float(ms or 0.0),
                  "members_end": _year_end_of(ms, me, payload.get(MEMBERS_MONTHLY_KEY))}


def _budget_headline(long: pd.DataFrame, order: list, peak: pd.Series) -> dict:
    """One scenario's headline figures, aggregated exactly like the page's
    stat row (mean of per-period sums; `peak` = the all-lines peak per period
    from `_budget_tables`; worst Net = worst LOB-period)."""
    avg = long.groupby("Period", sort=False)["Avg Required FTE"].sum().reindex(order)
    return {"Contacts": float(long["Contacts"].sum()),
            "Avg Required FTE": float(avg.mean()),
            "Peak Required FTE": float(peak.max()),
            "Worst Net FTE": float(long["Worst Net FTE"].min())}


# ---- the Budget page as DATA: both front ends draw these, neither computes ---
# Same rule as `executive_view`: wording with emphasis is Markdown bold,
# colours are ROLES, tables come with the format strings to print them with.
BUDGET_GRAINS = ["Monthly", "Quarterly"]
BUDGET_METRICS = ["Contacts", "Avg Required FTE", "Peak Required FTE",
                  "Avg Staffed FTE", "Worst Net FTE", "Avg Overall HC"]
BUDGET_COUNT_METRICS = ("Contacts", "Avg Overall HC")
BUDGET_TOTAL_ROW = "— TOTAL —"
BUDGET_PEAK_NOTE = ("The TOTAL is the busiest single week for every line together. It can be lower "
                    "than the rows added up, because the lines do not all peak in the same week.")
BUDGET_CHANNEL_NOTE = (" This page adds up every line, **phones and chat together** — the "
                       "phones / chat choice on the other pages does not apply here.")
BUDGET_PAGE_CAPTION = (
    "The plan as leadership consumes it: **how many contacts** we expect in "
    "{yr} and **how many people** it takes to serve them, by month or quarter. "
    "Contacts are summed across the period; FTE is averaged (headcount is a "
    "level, not a flow) with the peak week shown alongside. A week belongs to "
    "the period its Wednesday falls in.")


def _metric_format(metric: str) -> str:
    return "{:,.0f}" if metric in BUDGET_COUNT_METRICS else "{:,.1f}"


def budget_rollup(grain: str, metric: str) -> dict | None:
    """The volume-and-FTE rollup of the WORKING plan. None = no lines yet."""
    yr = plan_year()
    long, order, peak = _budget_tables(grain)
    if long.empty:
        return None
    S = _S()
    ms = float(S.get("members_start", 0.0) or 0.0)
    me = members_year_end()
    cpm_bits = []
    for lob, d in S.lobs.items():
        c = pd.to_numeric(d["demand"]["CPM"], errors="coerce")
        if float(c.mean() or 0) <= 0:
            continue
        trend = ("→" if abs(float(c.iloc[-1]) - float(c.iloc[0])) < 0.005
                 else ("↓" if float(c.iloc[-1]) < float(c.iloc[0]) else "↑"))
        cpm_bits.append(f"{lob} **{float(c.mean()):.2f}**{trend}")
    growth = f"({(me / ms - 1) * 100:+.1f}%)" if ms > 0 else "(no member base entered)"
    drivers = (f"**Drivers** — Members **{ms:,.0f} → {me:,.0f}** {growth} · "
               "CPM (avg, direction): " + " · ".join(cpm_bits or ["none entered"])
               + f" · contacts = Members × CPM ÷ {WEEKS_PER_YEAR} × seasonality")

    per = long.groupby("Period", sort=False)
    tot_contacts = float(long["Contacts"].sum())
    many = long["LOB"].nunique() > 1
    avg_req = per["Avg Required FTE"].sum().reindex(order)
    worst_p = peak.idxmax() if len(peak) else "—"
    tiles = [
        {"label": f"{yr} contacts", "value": f"{tot_contacts:,.0f}",
         "spark": per["Contacts"].sum().reindex(order).tolist(), "spark_role": "supply"},
        {"label": "Avg required FTE", "value": f"{avg_req.mean():.1f}",
         "spark": avg_req.tolist(), "spark_role": "demand"},
        {"label": "Peak required FTE", "value": f"{peak.max():.1f}",
         "sub": "busiest week, every line together" if many else "",
         "spark": peak.tolist(), "spark_role": "tight"},
        {"label": "Peak period", "value": str(worst_p).split(" ")[-1]},
    ]
    piv = long.pivot_table(index="LOB", columns="Period", values=metric,
                           aggfunc="sum").reindex(columns=order)
    total = piv.sum(axis=0).to_frame().T
    if metric == "Peak Required FTE":
        total = peak.to_frame().T
        total.columns.name = piv.columns.name
    total.index = [BUDGET_TOTAL_ROW]
    chart = ((peak.rename(metric) if metric == "Peak Required FTE"
              else per[metric].sum().reindex(order)).rename_axis("Period").reset_index())
    return {
        "year": yr, "grain": grain, "metric": metric,
        "no_demand": (None if tot_contacts > 0 else
                      "No demand in the plan yet — set **Members** and **CPM** per "
                      "LOB on Capacity Plan, then come back. The budget is derived "
                      "from those drivers; it is never entered separately."),
        "drivers": drivers, "tiles": tiles,
        "grid": pd.concat([piv, total]), "format": _metric_format(metric),
        "note": ("⚠️ The TOTAL row sums each LOB's worst week — a consolidated "
                 "figure hides which line is short. Read the per-LOB rows."
                 if metric == "Worst Net FTE" else
                 BUDGET_PEAK_NOTE if metric == "Peak Required FTE" and many else ""),
        "chart": chart, "chart_role": "supply" if metric == "Contacts" else "demand",
        "export": (f"budget_{yr}_{grain.lower()}.csv",
                   long.assign(**{"Plan year": yr, "Grain": grain})),
        "export_label": f"Download the {yr} budget ({grain.lower()}, all metrics) as CSV",
        "caption": ("Every figure is derived from the published plan's drivers — nothing "
                    "here is entered separately, so the budget cannot drift from the plan."
                    + (BUDGET_CHANNEL_NOTE if channel_scopes(S.lobs) else "")),
    }


def _budget_ptr_line(p: dict) -> str:
    return (f"v{p.get('version')} · {p.get('name', '')} — "
            f"{p.get('locked_by', '?')} {_when(p.get('locked_at', ''))}"
            + (f" · {p['note']}" if p.get("note") else ""))


def _may_change_budget_lock(fresh: bool = False) -> bool:
    """`fresh=True` for the moment of the WRITE (verified on the share); the
    page's enable/disable decision uses the cached read."""
    year = plan_year()
    if _S().get("sandbox"):
        return False
    if fresh:
        return control_refusal(year, "the baseline was not changed") is None
    return bool(collab.holds_lock(
        _scen(), year, _S().user, _S().get(f"lock_token_{year}")))


def budget_lock_view() -> dict:
    """The locked budget of the plan year: what is locked, its history, the
    versions that could be locked, and whether THIS session may change it."""
    yr = plan_year()
    ptr = budget_baseline(yr)
    vers = collab.changelog(_scen(), yr)
    sandbox = bool(_S().get("sandbox"))
    can = bool(vers) and _may_change_budget_lock()
    if not vers:
        why = (f"Nothing published for {yr} yet — publish the approved "
               "plan first, then lock it here.")
    elif sandbox:
        why = ("Sandbox is private — leave it and take control "
               "to lock or change the shared baseline.")
    elif not can:
        why = "Take control to lock or change the baseline."
    else:
        why = ""
    return {
        "year": yr, "ptr": ptr,
        "status": (None if not ptr else
                   f"**Locked: v{ptr.get('version')} · {ptr.get('name', '')}** — "
                   f"locked by {ptr.get('locked_by', '?')} "
                   f"{_when(ptr.get('locked_at', ''))}"
                   + (f" · _{ptr['note']}_" if ptr.get("note") else "")),
        "empty": (f"No {yr} budget locked yet. Pick the published version that "
                  "was approved and lock it — nothing else changes, and the "
                  "version stays editable as the working plan."),
        "history": ["was " + _budget_ptr_line(h) for h in (ptr or {}).get("history") or []],
        "options": {f"v{j['version']} · {j.get('name', '')} · "
                    f"{_when(j.get('published_at', ''))}": j for j in vers},
        "can": can, "why": why,
        "lock_label": "Re-baseline the budget" if ptr else "Lock as the budget",
        "confirm": (f"Yes — replace v{ptr.get('version')} as the {yr} baseline"
                    if ptr else ""),
    }


def lock_budget(j: dict, note: str = "") -> tuple[bool, str]:
    """Point the year's budget at published version `j` (a version-list row).
    Needs edit control; a Sandbox is private and may not move it."""
    yr = plan_year()
    if not _may_change_budget_lock(fresh=True):
        return False, f"Take control of {yr} to lock or change its budget baseline."
    try:
        collab.write_budget(_scen(), yr, {
            "file": j["_file"], "version": j["version"],
            "name": j.get("name", ""), "locked_by": _S().user,
            "locked_at": collab._iso(collab._now()), "note": note or ""})
    except OSError as exc:
        return False, f"Baseline NOT changed — {exc}. Try again in a moment."
    return True, f"v{j['version']} is now the {yr} budget baseline."


def clear_budget_lock() -> tuple[bool, str]:
    yr = plan_year()
    if not _may_change_budget_lock(fresh=True):
        return False, f"Take control of {yr} to lock or change its budget baseline."
    try:
        collab.clear_budget(_scen(), yr)
    except OSError as exc:
        return False, f"Baseline NOT changed — {exc}. Try again in a moment."
    return True, "Baseline cleared — the published version is untouched."


def budget_drift_view(grain: str, by_lob: bool = False) -> dict | None:
    """Working plan vs the locked budget, by period. None = nothing locked;
    {"problem": …} = it cannot be compared (and why)."""
    yr = plan_year()
    if not budget_baseline(yr):
        return None
    got = budget_drift(grain)
    if got is None:
        return {"problem": "The locked budget snapshot could not be read."}
    frame, meta = got
    if meta.get("misaligned"):
        return {"problem": (
            f"The {yr} budget was built on a "
            f"{meta['budget']['n_weeks']}-week horizon and the working plan is "
            f"{meta['working']['n_weeks']} — the periods do not line up, so a "
            "drift table would be misleading. Comparison refused.")}
    tiles = []
    head = budget_drift_headline(grain)
    if head:
        pct = ("" if np.isnan(head["contacts_pct"])
               else f" ({head['contacts_pct']:+.1f}%)")
        tiles = [
            {"label": "Contacts vs budget", "value": f"{head['contacts']:+,.0f}",
             "sub": f"for the year{pct}"},
            {"label": "Avg Required FTE", "value": f"{head['req']:+.1f}",
             "sub": "more people needed" if head["req"] > 0 else "fewer people needed"},
            {"label": "Avg Staffed FTE", "value": f"{head['stf']:+.1f}",
             "sub": "vs the budgeted supply"},
        ]
    dcols = [f"{c} Δ" for c in BUDGET_DRIFT_COLS]
    if by_lob:
        grid = frame[["Period", "LOB"] + dcols]
    else:
        grid = frame.groupby("Period", sort=False).agg({c: "sum" for c in dcols}).reindex(meta["order"])
        grid["Peak Required FTE Δ"] = meta["peak"]
        grid = grid.reset_index()
    return {
        "title": f"Plan vs budget — {yr} drift",
        "note": ("Δ = working plan − budget. Positive Required FTE means "
                 "the year is asking for more people than were budgeted."),
        "tiles": tiles, "grid": grid.round(1).reset_index(drop=True),
        "formats": {c: ("{:+,.0f}" if c in ("Contacts Δ", "Avg Overall HC Δ")
                        else "{:+,.1f}") for c in dcols},
        "export": (f"budget_drift_{yr}_{grain.lower()}.csv", frame.round(2)),
        "export_label": f"Download the {yr} budget drift ({grain.lower()}) as CSV",
        "caption": (f"Budget = v{meta['ptr'].get('version')}, recomputed through the same "
                    "engine as the working plan — so a difference here is a real change "
                    "in drivers or supply, never two systems disagreeing about arithmetic."
                    + ("" if not meta["as_of"] else
                       " The budget is read as it stood when it was published on "
                       f"{meta['as_of']:%b} {meta['as_of'].day}, {meta['as_of'].year}, with the "
                       "leavers it expected. In the working plan a past week with no recorded "
                       "leavers counts as nobody leaving.")
                    + ("" if by_lob else " Peak Required FTE is the busiest single week for "
                       "every line together, so it is not the by-line figures added up.")),
    }


def budget_assumption_view(only_changed: bool = True) -> dict | None:
    """What was planned WITH, budget vs now. None = nothing locked/readable."""
    yr = plan_year()
    got = budget_assumption_drift()
    if got is None:
        return None
    aframe, _ = got
    n = int(aframe["_changed"].sum())
    show = aframe[aframe["_changed"]] if only_changed else aframe
    return {
        "title": f"Assumptions vs budget — {yr}",
        "note": ("What we planned WITH, then and now: shrinkage, occupancy, AHT, "
                 "attrition, ramp, and the weekly drivers. Locked with the version, "
                 "so this is what was actually committed to."),
        "moved": n,
        "headline": (f"**{n} assumption(s) have moved since the budget was locked.**"
                     if n else "Every planning assumption still matches the budget."),
        "grid": show.drop(columns=["_changed"]).reset_index(drop=True),
        "empty": ("Nothing to show — tick off the filter to see every "
                  "assumption the budget locked in."),
        "export": (f"budget_assumptions_{yr}.csv", aframe.drop(columns=["_changed"])),
        "export_label": f"Download the {yr} assumption drift as CSV",
        "caption": ("**Weeks changed** counts how many of the horizon's weeks a weekly "
                    "driver actually moved in — an average alone cannot tell a one-week "
                    "correction from a re-plan of the whole year."),
    }


SCENARIO_MAX = 4
SCENARIO_FORMATS = {
    "Members (year-end)": "{:,.0f}", "Member growth %": "{:+.1f}%",
    "Contacts": "{:,.0f}", "Δ Contacts %": "{:+.1f}%",
    "Avg Required FTE": "{:,.1f}", "Δ Avg FTE": "{:+.1f}",
    "Peak Required FTE": "{:,.1f}", "Δ Peak FTE": "{:+.1f}",
    "Worst Net FTE": "{:,.1f}"}
SCENARIO_CAPTION = (
    "Base / conservative / optimistic — or any saved what-if or published "
    "version — side by side, recomputed through the same engine as the "
    "table above. Δ columns compare against the chosen base scenario. "
    "Uses the Grain and Metric pickers at the top of the page.")
SCENARIO_NEED_TWO = ("Pick at least two scenarios — the builder above can create "
                     "member-growth variants from the working plan.")


def member_variant_seed() -> dict | None:
    """Defaults for the member-growth variant builder. None = no member base
    (or no lines) to vary yet."""
    S = _S()
    ms = float(S.get("members_start", 0.0) or 0.0)
    me = members_year_end()
    if ms <= 0 or not S.get("lobs"):
        return None
    seed = me if me > 0 else ms
    return {
        "caption": (f"Working plan: **{ms:,.0f} → {me:,.0f}** members. Each variant "
                    "keeps everything else (CPM, seasonality, roster, classes) and "
                    "changes only the year-end member target. Saved as **personal "
                    "what-ifs** — nothing shared moves."),
        "variants": [("conservative", float(round(seed * 0.98))),
                     ("optimistic", float(round(seed * 1.02)))],
    }


MEMBER_VARIANT_NEEDS = ("Set **Members** first — variants re-spread the "
                        "org-wide member base toward a different year-end target.")


def save_member_variants(pairs) -> str:
    """Save each (name, year-end members) as a personal what-if of the working
    plan with only the member target changed. Returns what was saved ('' =
    nothing). Never touches a shared file, so it works in any mode."""
    saved = []
    for nm, mv in pairs:
        nm, mv = str(nm or "").strip(), float(mv or 0)
        if nm and mv > 0:
            collab.save_personal(_scen(), _member_variant_payload(mv), nm, _S().user)
            saved.append(f"{nm} ({mv:,.0f})")
    return ("Saved: " + " · ".join(saved) + " — pick them below.") if saved else ""


def scenario_compare(picks, base: str, grain: str, metric: str) -> dict:
    """2–4 scenarios recomputed through one engine, with Δ against `base`.
    A scenario of another plan year or horizon is SKIPPED and named — periods
    would not line up. `ok` False = fewer than two were comparable."""
    cands = _scenario_candidates()
    picks = [x for x in picks if x in cands]
    if base not in picks:
        base = picks[0] if picks else ""
    out = {"ok": False, "skipped": "", "base": base}
    if len(picks) < 2:
        return out
    damaged = []
    try:
        base_lobs, base_meta = _scenario_frames(cands[base])
    except _SnapshotUnreadable as e:
        out["skipped"] = (f"The base scenario ({base}) is damaged and cannot be "
                          f"compared: {e}. Pick another base.")
        return out
    results, skipped = {}, []
    for lbl in picks:
        try:
            lobs, meta = ((base_lobs, base_meta) if lbl == base
                          else _scenario_frames(cands[lbl]))
        except _SnapshotUnreadable as e:
            damaged.append(f"{lbl} ({e})")
            continue
        if (meta["plan_year"], meta["n_weeks"]) != (base_meta["plan_year"],
                                                    base_meta["n_weeks"]):
            skipped.append(f"{lbl} ({meta['plan_year']}, {meta['n_weeks']} wks)")
            continue
        long, order, peak = _budget_tables(grain, lobs=lobs)
        results[lbl] = (long, order, peak, meta)
    if skipped:
        out["skipped"] = ("Skipped — different plan year or horizon than the base, so "
                          "periods wouldn't align: " + "; ".join(skipped))
    if damaged:
        out["skipped"] = ((out["skipped"] + " · " if out["skipped"] else "")
                          + "Skipped — damaged, cannot be read as a plan: "
                          + "; ".join(damaged))
    if len(results) < 2:
        return out
    base_long, base_order, base_peak, _ = results[base]
    bh = _budget_headline(base_long, base_order, base_peak)
    rows = []
    for lbl, (long, order, peak, meta) in results.items():
        h = _budget_headline(long, order, peak)
        growth = ((meta["members_end"] / meta["members_start"] - 1) * 100
                  if meta["members_start"] > 0 else np.nan)
        rows.append({
            "Scenario": lbl,
            "Members (year-end)": meta["members_end"],
            "Member growth %": growth,
            "Contacts": h["Contacts"],
            "Δ Contacts %": ((h["Contacts"] / bh["Contacts"] - 1) * 100
                             if bh["Contacts"] else np.nan),
            "Avg Required FTE": h["Avg Required FTE"],
            "Δ Avg FTE": h["Avg Required FTE"] - bh["Avg Required FTE"],
            "Peak Required FTE": h["Peak Required FTE"],
            "Δ Peak FTE": h["Peak Required FTE"] - bh["Peak Required FTE"],
            "Worst Net FTE": h["Worst Net FTE"],
        })
    per = pd.DataFrame({lbl: (peak if metric == "Peak Required FTE" else
                              long.groupby("Period", sort=False)[metric].sum())
                        .reindex(base_order).rename_axis("Period")
                        for lbl, (long, order, peak, meta) in results.items()})
    yr = plan_year()
    out.update({
        "ok": True, "labels": list(results),
        "headline": pd.DataFrame(rows).set_index("Scenario"),
        "formats": SCENARIO_FORMATS,
        "per": per, "format": _metric_format(metric), "metric": metric,
        "note": ("⚠️ Summed across LOBs — a consolidated figure hides which line "
                 "is short. Use the per-LOB table above for that."
                 if metric == "Worst Net FTE" else
                 "Each period shows the busiest single week for every line together, "
                 "not each line's own peak added up — they do not all peak in the same week."
                 if metric == "Peak Required FTE" else ""),
        "chart": (per.rename_axis("Period").reset_index()
                  .melt("Period", var_name="Scenario", value_name=metric)),
        "export": (f"budget_scenarios_{yr}_{grain.lower()}.csv",
                   pd.concat([long.assign(Scenario=lbl)
                              for lbl, (long, order, peak, meta) in results.items()])),
        "export_label": (f"Download the scenario compare ({grain.lower()}, "
                         "all metrics) as CSV"),
    })
    return out


CHANGELOG_MAX_VERSIONS = 25   # newest N; anything dropped is NAMED, never silent


# One home for "read a published snapshot", and it is CACHED (perf, 2026-08-03).
#
# A `vNNNN` snapshot is immutable, so its filename is a complete cache key — no
# mtime, no invalidation. That matters because several surfaces re-read the
# ACTIVE snapshot on EVERY RERUN: the auto-draft comparison (twice), the
# published-vs-working drift caption, the weekly checklist, the Executive
# View's reference metrics. Each read is the whole plan. Measured on the share
# path: an edit while holding the lock cost 13 reads / 73 KB, most of it the
# same file fetched repeatedly. On a slow network share that is felt as lag on
# every keystroke.
#
# st.cache_data returns a COPY per call, so callers can treat the result as
# theirs without a shared-mutation hazard.
#
# A FAILED read is never cached (audit 2026-10-14 #14). Immutability makes
# the content a safe key, not the outcome: a share hiccup at boot used to be
# remembered as "no snapshot" for the life of the process — a blank plan that
# could be published over the team's, and a change log stuck on "(no field
# changes)". st.cache_data does not cache a raised exception, so the miss is
# raised inside and turned back into None outside.
class _SnapshotUnreadable(Exception):
    pass


@_cache("data", max_entries=64)
def _cached_snapshot_ok(scen_dir: str, fname: str):
    key = _file_key(scen_dir, fname)
    if key in _DAMAGED_FILES:
        raise _SnapshotUnreadable(fname)            # settled; no share read
    snap = collab.load_snapshot(scen_dir, fname)
    if snap is None:
        raise _SnapshotUnreadable(fname)            # not read: no verdict
    # Valid outer JSON is not a valid plan: a damaged table inside used to
    # crash whichever page read it next (Change log, compare, startup).
    if isinstance(snap, dict) and "lobs" in snap and _judge_content(key, snap):
        raise _SnapshotUnreadable(fname)
    return snap


def _cached_snapshot(scen_dir: str, fname: str):
    try:
        return _cached_snapshot_ok(scen_dir, fname)
    except _SnapshotUnreadable:
        return None


def _draft_is_published(payload: dict, snap: dict | None) -> bool:
    """True when a draft holds nothing a planner typed beyond the plan it sits
    on (the active snapshot, or the fresh session when nothing is published)."""
    keys = ("n_weeks", "plan_year", "members_start", "members_end",
            MEMBERS_MONTHLY_KEY, "lobs")
    # Compare against the ACTIVE SNAPSHOT FILE, not a re-serialized session:
    # both draft and snapshot were written from live frames, so they're
    # string-comparable; frames reloaded from JSON re-serialize with dtype
    # drift and would false-positive every boot.
    if snap is not None:
        ref = {k: snap.get(k) for k in keys if k in snap}
    else:   # nothing published yet — compare to the freshly built session
        ref = {k: v for k, v in _serialize_lobs().items() if k in keys}
    mine = {k: payload.get(k) for k in keys if k in payload}
    if json.dumps(mine, sort_keys=True, default=str) == json.dumps(ref, sort_keys=True, default=str):
        return True
    # The string compare assumes draft and snapshot were written by the SAME
    # code. Right after an app update that is exactly false: loading MIGRATES
    # the plan (new assumption keys, normalized dtypes), the autosave writes
    # the migrated form, and the draft can never byte-match an active file
    # published by the older code — so every boot and year switch offered
    # "unsaved changes" nobody typed, and Discard could not stick because the
    # next autosave recreated the mismatch (field report 2026-08-24: "that
    # prompt keeps popping back up"). diff_payloads runs BOTH sides through
    # the one migration path with float/blank-tolerant cells: zero rows means
    # nothing a planner typed differs, however different the bytes are.
    try:
        return not diff_payloads(snap if snap is not None else _serialize_lobs(), payload)
    except Exception:
        return False   # a malformed draft still gets OFFERED — never crash a boot


def _draft_newer(a: dict, b: dict) -> bool | None:
    """Is draft `a` newer than draft `b`? None when it cannot be told (a tie,
    or stamps that are not comparable). UTC stamps when both carry them; the
    local wall-clock text only as a fallback for drafts written before
    2026-12-01."""
    for key in ("saved_at_utc", "saved_at"):
        x, y = a.get(key), b.get(key)
        if x and y:
            return None if x == y else str(x) > str(y)
    return None


def _select_draft(snap: dict | None, drop_published: bool):
    """(file, draft) holding this user's unpublished work for the current
    year, or None.

    There can be TWO files (2026-12-01): the parked offer (`.resume.json`,
    written when an earlier boot offered a draft that was never answered) and
    the live draft (what a session has been autosaving since). With one person
    in both apps that is the ordinary case — the browser app boots, parks the
    desktop's draft as an offer, and the desktop keeps editing. The parked
    copy used to win outright, so the NEWER work was never offered, and
    Resume then let the autosave overwrite it: lost.

    Rule: when the two differ, the newer one is chosen and THE OTHER IS KEPT
    as a personal what-if ("unpublished draft <when>") — whichever way the
    ordering falls, and also when it cannot be told (then the parked offer is
    chosen, as it always was). Nothing unpublished is dropped without a copy."""
    rp, lp = _resume_path(), _draft_path()
    if not lp.exists() and _plan_year() == DEFAULT_PLAN_YEAR:
        legacy = _scen() / "drafts" / f"{_S().user}.json"
        if legacy.exists():
            lp = legacy                # pre-per-year name: still offer it
    found = []
    for src in (rp, lp):
        d = _read_draft(src)
        if d is None:
            continue
        if drop_published and _draft_is_published(d.get("payload", {}), snap):
            collab.async_cancel(src)      # a queued write must not resurrect it
            src.unlink(missing_ok=True)   # everything was published — clean up
            continue
        found.append((src, d))
    if len(found) < 2:
        return found[0] if found else None
    (_, d_parked), (_, d_live) = found
    if json.dumps(d_parked.get("payload"), sort_keys=True, default=str) == \
            json.dumps(d_live.get("payload"), sort_keys=True, default=str):
        return found[0]                # one piece of work, two copies
    keep, lose = (found[1], found[0]) if _draft_newer(d_live, d_parked) else (found[0], found[1])
    name = ("unpublished draft "
            + str(lose[1].get("saved_at", ""))[:16].replace("T", " ")).strip()
    try:
        collab.save_personal(_scen(), lose[1]["payload"], name, _S().user)
    except Exception:                  # noqa: BLE001 — never lose it, never crash a boot
        return found[0]                # could not copy it: both files stay, as before
    _S()["_rescued_whatif"] = name
    try:                               # its work is safe now — or every boot re-copies it
        collab.async_cancel(lose[0])
        lose[0].unlink(missing_ok=True)
    except OSError:
        pass
    return keep


def _startup_draft_check():
    """If a previous session left a draft that differs from the freshly loaded
    plan, offer Resume/Discard (sidebar banner). A draft matching the loaded
    plan means everything was published — silently clean it up. Which file is
    offered when there are two: see `_select_draft`."""
    act = collab.read_active(_scen(), _plan_year())
    snap = _cached_snapshot(str(_scen()), act["file"]) if act else None
    picked = _select_draft(snap, drop_published=True)
    if picked is None:
        return
    src, d = picked
    rp = _resume_path()
    # Park the offered work in its OWN file before anything else can touch it
    # (fixed 2026-08-03). Previously this left the payload in memory only: the
    # session goes on to load the ACTIVE plan, and the first autosave wrote
    # THAT over the draft — so closing the tab without clicking Resume
    # destroyed the work, in the feature whose whole purpose is that closing a
    # tab never loses work.
    #
    # Suppressing the autosave instead was the wrong fix and briefly shipped:
    # it protects the offered draft by leaving NEW edits unprotected, which is
    # the same failure moved. A separate file lets both be true at once — the
    # offer survives, and the live draft keeps saving whatever is typed next.
    try:
        if src != rp:
            rp.parent.mkdir(parents=True, exist_ok=True)
            collab._atomic_write(rp, json.dumps(d))
    except OSError:
        rp = src                       # share hiccup: fall back to the original
    _S()["_draft_pending"] = d
    _S()["_draft_file"] = str(rp)   # discard must delete what we OFFER


LIVE_FILE_MISSING = "its file is no longer in the plan folder"


def _load_active_into_session():
    """Point the working plan at the current shared active version (if any).

    A published version whose frames disagree with its plan_year label still
    LOADS — it is the team's shared truth and refusing the pointer would
    strand the year — but the rail warns loudly (see _payload_year_mismatch;
    publish now refuses to mint one, so the repair is re-roll + republish)."""
    _S()["_mislabeled_active"] = None
    _S()["_damaged_active"] = None
    _S()["_unread_active"] = None
    act = collab.read_active(_scen(), _plan_year())
    if not act:
        # "Nothing published yet" and "could not be read" look the same here,
        # and only one of them may show a blank plan without a word.
        try:
            state, act = collab.pointer_state(_scen(), _plan_year())
        except OSError:
            state = "unreadable"
        if state == "unreadable":
            _S()["_unread_active"] = ("?", "the year's published version could not be read")
    snap = _cached_snapshot(str(_scen()), act["file"]) if act else None
    if act and not snap:
        # Published, and not loadable. If that is settled (the content is
        # damaged, not a share fault) say so for as long as it stays live:
        # whatever the window shows instead is NOT the published plan.
        why = snapshot_damage(_scen(), str(act.get("file", "")))
        if not why and collab.snapshot_state(_scen(), str(act.get("file", ""))) == "missing":
            why = LIVE_FILE_MISSING
        if why:
            _S()["_damaged_active"] = (act.get("version"), why)
        else:
            _S()["_unread_active"] = (act.get("version"), "its file could not be read just now")
    if snap:
        _apply_payload(snap)
        _set_safe(snap)
        _S().loaded_version = act["version"]
        _wrong = _payload_year_mismatch(snap)
        if _wrong is not None:
            _S()["_mislabeled_active"] = (act["version"], _wrong)
        return True
    return False


def _mapped_blank_lobs(n_weeks: int) -> dict | None:
    """Blank scaffolds named for the LOBs in Skill_Mapping.csv (see _autoload),
    seeding AHT from ACD measured AHT where the export is present. Returns
    None if the mapping file is absent or unreadable (caller falls back to demo)."""
    mp_path = _autoload("Skill_Mapping.csv")       # team folder, else beside the code
    if mp_path is None:
        return None
    # Through the parse cache (defined later in the module; resolved at call
    # time from the boot block) — this seeding read must never re-parse an
    # export the session already paid for (2026-07-15).
    _msig = _files_sig([mp_path])
    mapping, rep = _cached_mapping(
        _msig, json.dumps(load_field_maps().get("mapping") or {}))
    if mapping is None:
        return None
    meas_aht: dict = {}
    s_path = _autoload("split.csv")
    if s_path is not None:
        try:
            sdf, r, _secs, _mb = _cached_feed_raw(
                "acd", _files_sig([s_path]), _msig,
                json.dumps(load_field_maps().get("acd") or {}), mapping,
                json.dumps(load_field_maps().get("mapping") or {}))
            if r.ok:
                _sw = sx.split_weekly(sdf)
                if "Actual AHT (sec)" in _sw.columns:
                    meas_aht = (_sw.groupby("LOB")["Actual AHT (sec)"]
                                .mean().dropna().round().to_dict())
        except Exception:  # noqa: BLE001 — seeding is best-effort
            meas_aht = {}
    return {lob: make_blank_lob(n_weeks, float(meas_aht.get(lob, 400.0)))
            for lob in mapping.lobs}


# ----------------------------------------------------------------------
# Sync start from the prior year (user 2026-09-15: "get the 2027 plan to use
# the end staffing from 2026's last week so I don't have to keep going in and
# changing it when actuals occur in 2026 … and all years after do the same").
#
# A BUTTON, not a live link (user's pick over the linked-start design): the
# start counts stay numbers a person chose to put in the plan, with no hidden
# dependency between years. What makes a button good rather than merely cheap:
# every LOB records WHICH prior-year version its start came from, so the app
# can say "2026 moved to v15 since this was synced from v12" — the reminder
# comes from the app, not memory — and the panel previews every delta before
# anything changes. Source is always the prior year's PUBLISHED version: the
# team's truth, never someone's draft.
#
# What it copies, in one click: FT and PT starting counts from the prior
# plan's last week (its ending walks), org-wide membership start (the last
# recorded actual if the final week has one, else the year-end forecast),
# and own-base LOBs' membership start. NOT classes straddling December or the
# LOA level — those are typed rows the planner may have edited since rollover,
# and merging derived rows with typed ones is where this would get messy.
# ----------------------------------------------------------------------
@_cache("data", max_entries=16)
def _prior_year_end_cached(scen_dir: str, fname: str, prior_year: int) -> dict:
    """What a published plan ENDS with, per LOB. Keyed on the version file,
    which is immutable, so this costs one computation per version ever."""
    snap = _cached_snapshot(scen_dir, fname)
    if snap is None:                  # unreadable or damaged: not cached
        raise _SnapshotUnreadable(fname)
    lobs = _payload_lobs(snap)        # also moves snap's members_actual
    n = int(snap.get("n_weeks", 52) or 52)
    new_week0 = week_starts(n, int(prior_year) + 1)[0].isoformat()
    out = {}
    for name, d in lobs.items():
        # Closures do not touch the headcount walk, so an explicit empty
        # context keeps this pure and cacheable.
        plan = compute_plan(d, closures=({}, (DEFAULT_WEEKDAY_HOURS,
                                              DEFAULT_SATURDAY_HOURS)))
        a = d.get("assumptions") or {}
        ros = d["roster"]
        loa_last = pd.to_numeric(ros["LOA"], errors="coerce").iloc[-1] if "LOA" in ros.columns else np.nan
        floored: list[str] = []
        out[name] = {"ft": _start_from_walk(float(plan["Prod HC — FT"].iloc[-1]), name,
                                            "full-time", int(prior_year), floored),
                     "pt": _start_from_walk(float(plan["Prod HC — PT"].iloc[-1]), name,
                                            "part-time", int(prior_year), floored),
                     "notes": floored,
                     "own": _lob_owns_members(a),
                     "members_end_own": _year_end_of(a.get("members_start_own"),
                                                     a.get("members_end_own"),
                                                     a.get(MEMBERS_MONTHLY_OWN)),
                     "loa": float(loa_last) if pd.notna(loa_last) else 0.0,
                     "classes": straddling_class_rows(d["nh"], d["demand"]["Week"].tolist(),
                                                      new_week0)}
    m_end = _year_end_of(snap.get("members_start"), snap.get("members_end"),
                         snap.get(MEMBERS_MONTHLY_KEY))
    ma = snap.get("members_actual") or []
    last_actual = ma[-1] if ma else None
    return {"lobs": out,
            "members_start_next": (float(last_actual) if last_actual is not None
                                   else m_end),
            "members_from_actual": last_actual is not None}


def prior_year_end_state(year: int) -> dict | None:
    """The prior year's published end state for `year` to sync from, or None
    when the prior year has nothing published (nothing to sync from is not an
    error — the panel simply does not render)."""
    py = int(year) - 1
    act = collab.read_active(_scen(), py)
    if not act:
        return None
    try:
        st_ = dict(_prior_year_end_cached(str(_scen()), act["file"], py))
    except _SnapshotUnreadable:
        return None                   # nothing usable to sync from
    st_["year"] = py
    st_["version"] = int(act["version"])
    st_["name"] = act.get("name", "")
    return st_


def start_sync_status(year: int, lobs: dict) -> tuple[str, dict]:
    """('none' | 'never' | 'stale' | 'current', detail). 'none' = the prior
    year has nothing published; 'never' = no LOB carries a sync record;
    'stale' = the prior year has been republished since the (oldest) record."""
    st_ = prior_year_end_state(year)
    if st_ is None:
        return "none", {"prior_year": int(year) - 1}
    recs = [int(d["assumptions"]["start_sync_version"]) for d in lobs.values()
            if (d.get("assumptions") or {}).get("start_sync_version") is not None
            and int((d.get("assumptions") or {}).get("start_sync_year") or 0) == st_["year"]]
    detail = {"prior_year": st_["year"], "current_version": st_["version"],
              "recorded_version": min(recs) if recs else None}
    if not recs or len(recs) < len(lobs):
        return ("never" if not recs else "stale"), detail
    return ("stale" if min(recs) < st_["version"] else "current"), detail


def start_sync_preview(year: int, lobs: dict, members_start_now: float) -> list[dict]:
    """Every number the sync would change, before it changes: one row per
    LOB per line (FT, PT, own membership) plus the org-wide membership row.
    Columns: LOB · Line · Now · From <prior year> · Δ."""
    st_ = prior_year_end_state(year)
    if st_ is None:
        return []
    py = st_["year"]
    col_from = f"From {py}"
    rows = []
    for name, d in lobs.items():
        src = st_["lobs"].get(name)
        if src is None:
            rows.append({"LOB": name, "Line": "FT", "Now": None, col_from: None, "Δ": None})
            continue
        a = d.get("assumptions") or {}
        for line, key, val in (("FT", "starting_hc", src["ft"]),
                               ("PT", "starting_hc_pt", src["pt"])):
            now = float(a.get(key, 0.0) or 0.0)
            rows.append({"LOB": name, "Line": line, "Now": round(now, 1),
                         col_from: round(val, 1), "Δ": round(val - now, 1)})
        if _lob_owns_members(a):
            now = float(a.get("members_start_own", 0.0) or 0.0)
            rows.append({"LOB": name, "Line": "Members (own)", "Now": now,
                         col_from: src["members_end_own"],
                         "Δ": src["members_end_own"] - now})
        ros = d["roster"]
        loa_now = (float(pd.to_numeric(ros["LOA"], errors="coerce").fillna(0).iloc[0])
                   if "LOA" in ros.columns and len(ros) else 0.0)
        rows.append({"LOB": name, "Line": "LOA (week 1 level)", "Now": loa_now,
                     col_from: src["loa"], "Δ": round(src["loa"] - loa_now, 1)})
        carried = a.get("carried_classes") or []
        present = sum(1 for c in carried
                      if any(_row_matches(r, c) for _, r in d["nh"].iterrows()))
        rows.append({"LOB": name, "Line": "Classes straddling Dec 31",
                     "Now": float(present), col_from: float(len(src["classes"])),
                     "Δ": None})
    rows.append({"LOB": "Members (org-wide)",
                 "Line": "actual" if st_["members_from_actual"] else "forecast",
                 "Now": float(members_start_now),
                 col_from: st_["members_start_next"],
                 "Δ": st_["members_start_next"] - float(members_start_now)})
    return rows


def sync_start_from_prior_year() -> dict:
    """Apply the sync to the working plan. Returns {"changed": [LOBs],
    "kept": [(LOB, what)]} — `kept` names carried rows the planner had edited
    here, which the sync leaves alone rather than overwrite or duplicate.

    LOA (2026-09-16): the prior year's final level replaces this plan's
    LEADING run — week 1 up to the first week whose LOA differs from week 1's.
    That run is what rollover seeded; a level the planner typed from week 20
    on is theirs and stays.
    Straddling classes: identity is the class's start week in the prior year
    (`src_start`). A carried row still exactly as carried is REPLACED by the
    fresh derivation (remaining weeks may have changed); one the planner
    edited or deleted is KEPT as they left it and no fresh copy is added; a
    class that no longer straddles (removed in the prior year) is dropped if
    untouched; a newly straddling class is appended."""
    year = plan_year()
    st_ = prior_year_end_state(year)
    if st_ is None:
        return {"changed": [], "kept": [], "notes": []}
    changed, kept, notes = [], [], []
    for name, d in _S().lobs.items():
        src = st_["lobs"].get(name)
        if src is None:
            continue                       # a LOB the prior year never had
        a = d["assumptions"]
        a["starting_hc"] = src["ft"]
        a["starting_hc_pt"] = src["pt"]
        notes += src.get("notes") or []
        if _lob_owns_members(a):
            a["members_start_own"] = src["members_end_own"]
        # LOA: replace the leading constant run only.
        ros = d["roster"]
        if "LOA" in ros.columns and len(ros):
            # .copy(): pandas 3 CoW can hand back a read-only view here.
            loa = pd.to_numeric(ros["LOA"], errors="coerce").fillna(0).to_numpy(dtype=float).copy()
            first = loa[0]
            k = int(np.argmax(loa != first)) if (loa != first).any() else len(loa)
            loa[:k] = src["loa"]
            ros["LOA"] = loa
        # Classes.
        nh = d["nh"]
        carried = {c.get("src_start"): c for c in (a.get("carried_classes") or [])}
        fresh = {r["src_start"]: r for r in src["classes"]}
        keep_mask = np.ones(len(nh), dtype=bool)
        new_rows, new_carried = [], []
        for src_start, c in carried.items():
            hits = [i for i, (_, r) in enumerate(nh.iterrows()) if _row_matches(r, c)]
            if not hits:                   # edited or deleted here → theirs
                if src_start in fresh:
                    kept.append((name, f"class from {src_start}"))
                    new_carried.append(c)  # still remembered so it is not re-added
                continue
            keep_mask[hits[0]] = False     # untouched carried row → replaced/dropped
            if src_start in fresh:
                new_rows.append(fresh[src_start])
                new_carried.append(fresh[src_start])
        for src_start, r in fresh.items():
            if src_start not in carried:   # newly straddling → append
                new_rows.append(r)
                new_carried.append(r)
        cols = list(nh.columns)
        d["nh"] = pd.concat([nh[keep_mask], pd.DataFrame(new_rows, columns=cols)],
                            ignore_index=True) if new_rows else nh[keep_mask].reset_index(drop=True)
        a["carried_classes"] = _stored_rows(new_carried)
        a["start_sync_year"] = st_["year"]
        a["start_sync_version"] = st_["version"]
        changed.append(name)
    _S().members_start = st_["members_start_next"]
    _purge_assumption_widgets()
    return {"changed": changed, "kept": kept, "notes": notes}


# ----------------------------------------------------------------------
# ACD shrinkage — ingest ACD hsplit interval exports
# ----------------------------------------------------------------------
AUX_COLS = [f"i_auxtime{i}" for i in range(100)]


def load_acd(sources) -> tuple[pd.DataFrame, str | None]:
    """(frame, split-code warning or None). Parsed ONCE per file version per
    process (audit 2026-10-14 #23): this page used to re-read the whole
    export — ~100 MB on the share — on every rerun. The frame is a SHARED
    reference; treat it as immutable."""
    return _cached_acd(_files_sig(sources),
                       json.dumps(load_field_maps().get("acd") or {}))


@_cache("resource", max_entries=2)
def _cached_acd(sig: tuple, fmap_json: str) -> tuple[pd.DataFrame, str | None]:
    frames = [pd.read_csv(x[0], encoding="utf-8-sig") for x in sig]
    df = pd.concat(frames, ignore_index=True)
    # Same canonical-field resolution as the Real Data page, so a mapped
    # non-standard export works on BOTH pages (one mapping, one truth).
    df, _, _, _ = sx.resolve_columns(
        df, "acd", json.loads(fmap_json) if fmap_json != "{}" else None)
    keep = ["row_date", "starttime", "split", "i_stafftime", "i_auxtime",
            "i_availtime", "i_acdtime", "i_acwtime", "i_othertime"]
    present = [c for c in keep if c in df.columns]
    aux_present = [c for c in AUX_COLS if c in df.columns]
    df = df[present + aux_present]
    # A "Grand Total" footer used to crash this page in the split sort below;
    # the same whole-number rule as the Real Data import now sets it aside.
    if "split" not in df.columns:
        return df, None
    df, w1 = sx.clean_split_codes(df)
    df, w2 = sx.drop_overlapping_rows(df)
    return df, " ".join(w for w in (w1, w2) if w) or None


def ensure_maps(df: pd.DataFrame, mapping=None):
    """Create / extend the split→LOB and AUX-code→category mapping tables.

    When `Skill_Mapping.csv` is loaded, each split is auto-assigned its LOB via
    Skill_ID → Line_of_Business; splits absent from the mapping (blend / overhead
    skills like 173) are marked unmapped and excluded by default. Without a
    mapping we fall back to the first LOB so the page still works manually.
    Existing rows (and the planner's edits) are preserved across reruns."""
    fallback = list(_S().lobs.keys())[0]
    splits = sorted(df["split"].unique())
    if "split_map" not in _S():
        saved = load_acd_maps().get("splits", [])
        if saved:
            sm0 = pd.DataFrame(saved)[["Split", "LOB", "Include"]]
            # plain int64, not nullable Int64: extension dtypes crossing the
            # pyarrow bridge in st.data_editor have segfaulted on Linux hosts
            sm0["Split"] = pd.to_numeric(sm0["Split"], errors="coerce").fillna(0).astype("int64")
            sm0["Include"] = sm0["Include"].astype(bool)
            _S().split_map = sm0
        else:
            _S().split_map = pd.DataFrame(columns=["Split", "LOB", "Include"])
    sm = _S().split_map
    for s in splits:
        if s in sm["Split"].values:
            continue
        lob = mapping.lob_for_split(s) if mapping else None
        if lob:
            sm.loc[len(sm)] = [s, lob, True]
        elif mapping:                       # mapping present but this split unmapped
            sm.loc[len(sm)] = [s, UNMAPPED_LOB, False]
        else:                               # no mapping at all — legacy manual default
            sm.loc[len(sm)] = [s, fallback, True]
    _S().split_map = sm

    aux_present = [c for c in AUX_COLS if c in df.columns]
    used = [int(c.replace("i_auxtime", "")) for c in aux_present if df[c].sum() > 0]
    if "aux_map" not in _S():
        saved = load_acd_maps().get("aux", [])
        if saved:
            am0 = pd.DataFrame(saved)[["Code", "Category", "Count as In-Office Shrink"]]
            am0["Code"] = pd.to_numeric(am0["Code"], errors="coerce").fillna(0).astype("int64")
            am0["Count as In-Office Shrink"] = am0["Count as In-Office Shrink"].astype(bool)
            _S().aux_map = am0
        else:
            _S().aux_map = pd.DataFrame(
                columns=["Code", "Category", "Count as In-Office Shrink"])
    am = _S().aux_map
    for code in sorted(used):
        if code not in am["Code"].values:
            am.loc[len(am)] = [code, f"AUX {code}", True]
    _S().aux_map = am


def shrinkage_tables(df: pd.DataFrame):
    sm = _S().split_map
    am = _S().aux_map
    inc_splits = sm[sm["Include"]].copy()
    d = df.merge(inc_splits, left_on="split", right_on="Split", how="inner")

    aux_present = [c for c in AUX_COLS if c in d.columns]
    long = d.melt(
        id_vars=["row_date", "starttime", "LOB", "i_stafftime"],
        value_vars=aux_present, var_name="aux_col", value_name="sec")
    long["Code"] = long["aux_col"].str.replace("i_auxtime", "").astype(int)
    long = long.merge(am, on="Code", how="left")
    long = long[long["Count as In-Office Shrink"].fillna(False)]

    staff_by_lob = d.groupby("LOB")["i_stafftime"].sum()
    cat = long.groupby(["LOB", "Category"])["sec"].sum().reset_index()
    cat["% of Staffed"] = (cat["sec"] / cat["LOB"].map(staff_by_lob) * 100).round(2)
    by_lob = (long.groupby("LOB")["sec"].sum() / staff_by_lob * 100).round(2)

    intr = d.groupby("starttime")["i_stafftime"].sum()
    intr_aux = long.groupby("starttime")["sec"].sum()
    intr = intr[intr >= 3 * 900]  # skip intervals with <3 staffed FTE-intervals (overnight noise)
    intraday = (intr_aux / intr * 100).dropna().rename("In-Office Shrink %")
    # ACD starttime is a military-time integer (HHMM: 0, 15, …, 45, 100 = 1:00 AM),
    # already in the center's local clock. Convert to 12-hour AM/PM labels; the
    # series stays in numeric-starttime order (groupby sorts the ints), and the
    # chart must render with sort=None since AM/PM strings don't sort lexically.
    def _clock(t):
        h, m = int(t) // 100, int(t) % 100
        return f"{h % 12 or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"
    intraday.index = [_clock(t) for t in intraday.index]

    staff_sec = d["i_stafftime"].sum(min_count=1)
    overall = (long["sec"].sum() / staff_sec * 100
               if pd.notna(staff_sec) and staff_sec > 0 else np.nan)
    return overall, by_lob, cat, intraday


# ----------------------------------------------------------------------
# The Guide: task recipes and the self-checking weekly review. Single source
# for both apps (moved from the Streamlit front end 2026-12-15, word for word).
# ----------------------------------------------------------------------
GUIDE_SECTIONS = [
    ("Every week — the plan review", """
1. Open **Real Data**. The ACD feed loads from the remembered
   locations automatically — check the notes at the top for warnings.
2. Look at **Days Covered** in the table. A week below that queue's normal
   week (most weeks' Days Covered, less any holiday closures) is partial —
   don't treat its totals as a full week; the app leaves it out of every
   comparison.
3. Go to **Capacity Plan** and open each line of business. The
   **reconciliation table** at the bottom shows Plan / Actual / Variance for
   contacts, AHT, SL%, staffing and shrinkage — red variances are where
   reality disagreed with the plan.
4. Adjust what the actuals justify: edit **CPM** where volume trended (it
   carries forward to later weeks on its own), use **Fcst Override** for
   one-off known events, update **AHT** if it has genuinely moved.
5. Check **Executive View** — the verdict line and heatmap tell you if the
   changes created or closed any shortfall.
6. **Publish** (sidebar) with a one-line note about what changed. That saves
   a new version everyone sees; nothing is ever overwritten.

*If something looks wrong:* variances that make no sense usually mean a
partial week (step 2) or an unmapped split — check the Real Data warnings.
"""),
    ("Someone goes on LOA", """
**Shrinkage % already includes leave**, so ordinary leave needs no entry and the
**LOA** column stays blank. Filling it in as well takes the same people out twice;
the roster shows a warning when it does.

1. Leave running above what your shrinkage allows for? **Capacity Plan** → pick
   the LOB → **demand grid** → raise **Shrinkage %** from the week it starts.
   It carries forward automatically.
2. On the **return week**, set it back down. Done.
3. Check the plan tab: **Net FTE** shows what the absence costs. If it turns
   a small line red, cover it by hand on the **roster grid**: put `+n` in
   **Productive Transfers +/-** on the short line for the weeks it needs the help, and
   `−n` on the line the people come from. Productive Transfers do not carry forward, so
   enter only the weeks the cover actually runs — and the arriving agents
   ramp briefly on the new line, which the plan already prices in.
"""),
    ("Mentors pulled for a new-hire class", """
Training a class costs the floor twice: the class isn't taking calls yet, and
the agents mentoring it aren't either. The first half is already in the model
(classes only add capacity when they graduate). The second half is this row.

1. Ask **Learning & Development** how many agents they are taking, and for
   which weeks. That number is theirs to give — the app does not guess it from
   class size, because how many mentors a class needs varies by class.
2. **Capacity Plan** → pick the LOB → **roster grid** → **Mentors**. Enter the
   count on **each week they are off the phones** — this column does not carry
   forward, so nothing runs on past the class.
3. Pasting a column from Excel is the fast way to do a whole class at once
   (click the first week, Ctrl/Cmd-V).
4. The plan grid gets a **Mentors** row; those FTE come out of **Staffed FTE**
   but stay in **Production HC** — they are still employed, still attriting.
"""),
    ("Covering a specialty shortfall with an interim", """
When a specialty line runs short (an LOA, a leaver), we backfill by borrowing
from Customer Support. The app prices this honestly:

1. Open **Hiring Advisor**.
2. The *Interim coverage* section lists each shortfall window with a
   recommendation — how many agents, for which weeks, **and what the pull
   does to Customer Support**. If MS goes short, the class plan below is the
   other half of the answer.
3. **Apply** books the move on both rosters: out at the start, back after the
   window. Arriving agents ramp briefly on the new line (that's priced in).
4. For a **permanent** backfill, enter it by hand instead: +1 on the specialty
   line's Productive Transfers, −1 on MS, same week.
"""),
    ("Trying a hiring scenario", """
1. Open **Hiring Scenarios** and pick a line of business. The table is a
   **copy** of that line's classes — nothing you do here touches the plan.
2. Change it: make a class bigger or smaller, move its start week, add a
   class, or use *Add to every class that has not started* to add the same
   number of seats across the board.
3. Read the result. **Staffing** shows the first short week, the worst week
   and the number of weeks short, for the plan as it stands and for your
   scenario. **Headcount against budget** shows monthly headcount for both
   beside the typed budget — agents in production plus new hires in training
   or nesting; leads and supervisors are not counted.
4. Happy with it? **Apply scenario to the working plan** (needs edit control
   or a Sandbox), review the classes on Capacity Plan, then publish. Not
   happy? **Reset to the plan's classes**.
"""),
    ("Planning hiring classes", """
1. Open **Hiring Advisor**. The class plan section reads the current plan
   and answers: *when must classes start, and how big, to keep every week
   green* — accounting for training + coaching time, class attrition, and the
   fact that fresh grads aren't at full speed on day one.
2. Check the class template numbers above the table (training weeks, attrition
   %) — they seed from your last class.
3. Class starts respect the LOB's **hiring cadence** (sidebar: *min weeks
   between class starts*, *min/max class size*, and *only one class in the
   pipeline at a time* for a single training team). Set them per LOB — an
   external-hire pipeline runs one 10–20 seat cohort through training +
   nesting at a time; a specialty line cross-training 1–2 agents pulled from
   the main group can turn tiny "classes" around faster. Each class is sized
   to carry every red week until the next slot can land grads; a need too
   small for a cohort folds into the previous class or waits until justified.
4. **Apply** adds the classes to the New-Hire tab; review them there, then
   publish.
5. Red weeks flagged *uncoverable* need interims or overtime, not hiring —
   they're either inside the training lead time (no class can reach them) or
   between cadence slots (no sustainable class calendar lands grads in time).
"""),
    ("Answering \"who changed this, and why?\"", """
**Change log** page. Nothing has to be recorded for this to work — every
published version stores the whole plan, so the app works out what moved.

- **What changed**: a field-by-field diff of each version against the one
  before it — line of business, area, field, week, old value, new value.
- **Who and when**: stamped on the version at publish. Because only one
  person can hold edit control at a time, everything between two versions
  is theirs.
- **Why**: the note written at publish. That is the only part the app cannot
  work out, which is why the note is required.
- **Download as CSV** hands the whole thing to anyone who needs it outside
  the app.
- It is complete for versions published *before* the page existed — the
  diff is computed from the snapshots, not collected as you go.

*Writing a useful note:* say why, not what. "Adopted measured attrition after
the August reconciliation" beats "updated attrition" — the diff already shows
the number moved from 6 to 33.
"""),
    ("Sending leadership a report", """
1. Press **Leadership report** on the Executive View, or beside the plan grid
   on Capacity Plan. It starts on the line on screen and the current month.
2. Tick the **lines** and pick the **dates**: a month, a quarter, a run of
   weeks, the next 13 weeks, the rest of the year or the whole year. Only those
   lines and weeks go into the file.
3. Pick the **plan to report** (published, your draft, a Sandbox or a saved
   what-if) and what to **compare it with**: the weeks before, the approved
   budget or another plan. Anything not published says so at the top.
4. Read the headline it shows you, add a note if you want one, and **export**.
   You get one HTML file to email; it opens in any browser.

*Good to know:* weeks already finished are left out of the figures while weeks
are still ahead. In January the weeks before come from last year's published
plan. A Sandbox is also saved to your what-ifs, so you can open exactly what
leadership saw.
"""),
    ("Trying a what-if safely", """
- **Sandbox** (sidebar) is your private copy. Change anything — nothing the
  team sees is touched until *you* publish. Save it as a personal what-if to
  keep it.
- To look at (or tinker with) an **older version**, open Version history
  (it lists the year you have selected) and press **Sandbox** on that version —
  it opens privately, the team plan stays put.
- **Restore** (editors only) makes an old version the team plan again — as a
  *new* version, so history stays complete.
"""),
    ("Reading the Executive View", """
- **The verdict** (big box) is the worst week's Net FTE from this week on —
  checked per LOB, because a surplus in one line can't cover a shortage in
  another. Short weeks already behind you are counted apart ("plus 4 short
  week(s) already past"); once the plan year is over, the whole year counts.
- **Stat tiles**: the little curve is the year's shape; the **Δ chip** is the
  change vs the last published version — "what did our edits do."
- **Heatmap**: who is short, and when. Red = short, green = covered.
- The dashed **today** line marks where actuals end and plan begins.
- **Service table**: SL% and AHT, actuals vs forecast per LOB — actuals are
  colored against each line's SL target.
- **Ramp Discount** (plan grid): headcount that exists on paper but isn't at
  full productivity yet (new grads, arriving transfers).
- **Closure Discount** (plan grid): the FTE a holiday week loses because the
  center is closed (or open short hours) — Thanksgiving week on a 64-hour
  queue is 52/64 of a normal week. Set the dates and hours under Real Data →
  Holiday closures.
"""),
    ("Data health warnings", """
- **Partial weeks** (Days Covered below the queue's normal week, less holiday
  closures): totals reflect only the days present. Left out of every
  plan-vs-actual comparison; not a real weekly number.
- **Unmapped splits/queues**: surfaced with a warning, excluded by default —
  never silently dropped. Blend/overhead skills belong excluded; a real LOB
  split needs a row in the mapping file.
- **Dead remembered paths** (share offline / folder moved): loud warning, no
  silent fallback. Fix the path on the Real Data page.
- AUX codes you untick on the Shrinkage page stop counting as shrinkage
  **everywhere** — one shrinkage truth on both pages.
"""),
    ("Once a year — rolling into the new year", """
1. Sidebar → **Roll into <next year>** (needs edit control).
2. It seeds the new year from the current plan: ending headcount becomes
   starting headcount, year-end members become the new starting members, CPM
   **the demand drivers start clean**: CPM, AHT and Seasonality reset, so you
   enter next year's assumptions deliberately instead of inheriting this
   year's. Supply carries — people on LOA stay out, supervisors and leads
   carry, mentors reset, and classes still in training graduate into the new
   year.
4. Rebuild seasonality in one click with **Derive from ACD actuals** (Capacity
   Plan) — it now has a full extra year of history to learn from.
3. Enter the new year-end member forecast, review, then publish.
4. **As this year's actuals keep landing**, the new year's start drifts from
   the truth. Sidebar → **Sync start from <this year>** copies the ending walk
   (FT and PT), the final membership, the final LOA level and the classes
   still in training on Dec 31 from this year's *published* plan into the new
   year, with a preview of every delta. Anything you already edited in the
   new year is kept as you left it, never overwritten or duplicated. The
   panel and the weekly checklist say when this year has moved to a newer
   version than the start was synced from, so nothing has to be remembered.
5. **This year keeps running.** Each year is its own plan with its own versions
   and its own edit lock, so publishing next year does not disturb this one —
   and someone else can carry on editing this year while you build next.
   Switch between them with **Plan year** at the top of the sidebar.
5. Nothing published is ever lost. Every prior year's versions stay in that
   year's history — open one in Sandbox any time.
"""),
    ("Working on next year while this year runs", """
Two years can be live at once, each with its own published versions and its own
edit lock.

1. **Plan year** (top of the sidebar) picks the year you are working in. It only
   appears once more than one year exists — roll over to create the next one.
2. Take control of the year you want to change. That leaves the other year
   untouched: a colleague can be editing it at the same time.
3. Your unpublished work is kept **per year**, so switching away and back offers
   your draft for that year — you cannot lose one year's edits by looking at
   another.
4. You can hold both years at once and the sidebar will say so. Release a year
   when you are done with it, otherwise everyone else is read-only on it.
"""),
    ("Building next year's budget", """
The budget answers two questions for leadership: **how many contacts** next year,
and **how many people** to serve them. It is derived from the plan — never typed
separately — so it cannot drift from what the team is actually planning.

1. Make sure the drivers are right, because everything else follows from them:
   **Members** (sidebar — this comes from Finance/org planning, you don't invent
   it) and **CPM** per LOB (Capacity Plan). Enter **Members (actual)** weekly
   as you go: it turns CPM from a guess into a measurement.
2. Roll into the new year (sidebar ). If a LOB has 26+ weeks of measured CPM,
   the panel shows its **trend** — tick the box to seed next year from the
   measured drift instead of carrying last year's number flat. You can always
   overrule any week afterwards.
3. Set the new **year-end member forecast** in the sidebar.
4. Open **Budget** → pick Monthly or Quarterly → read the totals, the peak
   period, and the per-LOB table. Download the CSV for the deck.
5. For a range (base / conservative / optimistic membership growth), use
   **Scenario compare** at the bottom of Budget: the builder saves
   member-growth variants of the working plan as personal what-ifs, and the
   compare table shows them side by side with Δs against your chosen base.
   Nothing shared moves — what-ifs are private to you.

*What to tell leadership:* "X contacts in <year> — that's <members> members from
Finance, times CPM of <cpm>, which is our measured rate <continuing its trend /
held flat>. It needs an average of N FTE, peaking at M in <period>."
"""),
    ("Pasting from Excel", """
Grids accept multi-cell paste (Ctrl/Cmd-V) — the fast way to load a year of
CPM or weekly Members (actual).

1. Paste **one column at a time**: click the first target cell, then paste
   the range. Paste is positional — it will not reorder columns for you.
2. Paste **raw numbers**: strip thousands separators, %, and $ first. A value
   that doesn't fit its column is dropped silently (the console may log a
   scary-looking ValueError — the app is fine; just re-check that cell).
3. Step-change columns (CPM, AHT, LOA, Supervisors, Leads) carry the LAST
   pasted value forward through later weeks. **Seasonality, Mentors and
   Productive Transfers do not** — what you paste is exactly what you get.
4. New-Hire **Class Start Week** must be the ISO Monday exactly
   (2026-01-05) — format Excel date cells as text before copying.
"""),
    ("Five things worth knowing", """
1. **Each plan year is its own shared plan**; what you see is the latest
   published version of the year picked at the top of the sidebar. Next year
   can be built while this year keeps running.
2. **Publish = save & share.** Take control first so two people can't edit the
   same year at once; read-only just means someone else has that year.
3. **Nothing can be lost.** Every published version is permanent; drafts
   auto-save your unsaved edits and offer them back next session.
4. **Step-change columns carry forward** on edit: CPM, AHT, LOA, Supervisors,
   Leads — set once, holds until you change it. **Seasonality, Mentors and
   Productive Transfers don't** — a seasonal index is a different number every week, and
   the other two are bounded events entered for the weeks they cover.
5. **Supervisors/Leads are informational** — they show span-of-control drift
   but never change Staffed or Net FTE.
"""),
]


# Recipe → the page where you actually do it (deep-link targets).
RECIPE_PAGE = {
    "Building next year's budget": "Budget",
    "Every week — the plan review": "Real Data",
    "Someone goes on LOA": "Capacity Plan",
    "Mentors pulled for a new-hire class": "Capacity Plan",
    "Answering \"who changed this, and why?\"": "Change log",
    "Covering a specialty shortfall with an interim": "Hiring Advisor",
    "Planning hiring classes": "Hiring Advisor",
    "Trying a hiring scenario": "Hiring Scenarios",
    "Reading the Executive View": "Executive View",
    "Sending leadership a report": "Executive View",
    "Data health warnings": "Real Data",
    "Pasting from Excel": "Capacity Plan",
}


GUIDE_TITLE = "Guide"
GUIDE_INTRO = ("Task-by-task recipes, in the order they come up. The grids and "
               "sidebars also carry hover help (the small ? icons) for "
               "field-level detail.")
CHECKLIST_TITLE = "This week, right now"
CHECKLIST_NOTE = "Computed from the live plan and feeds — it updates itself."
RECIPES_TITLE = "Task recipes"


def guide_recipes(hidden=()) -> list[tuple[str, str]]:
    """GUIDE_SECTIONS minus recipes whose page the front end does not show: a
    recipe for a page that cannot be opened walks the planner nowhere."""
    return [(t, md) for t, md in GUIDE_SECTIONS if RECIPE_PAGE.get(t) not in hidden]


def weekly_checklist_items(plans: dict | None = None, hidden=()) -> list[tuple[str, str]]:
    """The weekly review as (mark, sentence) pairs, every one COMPUTED from
    live state so it cannot go stale. `hidden` is the pages the front end does
    not show (the fix for a short line is worded for what can be opened)."""
    sw = _S().get("acd_weekly")
    act = collab.read_active(_scen(), _plan_year())
    lock = collab.read_lock(_scen(), _plan_year())
    items = []

    # 1 — actuals loaded? One feed carries all of it now (2026-07-31), so
    # this is one item rather than two.
    if sw is not None and not sw.empty:
        wks = sw["Week"].nunique()
        if "Days Covered" in sw.columns:
            _n = (sw.groupby("LOB")["Days Covered"].transform(lambda x: x.mode().max())
                  - _holiday_allowance(sw["Week"]))
            partial = int(sw[sw["Days Covered"] < _n]["Week"].nunique())
        else:
            partial = 0
        items.append(("✅", f"Actuals loaded — **{wks}** week(s)"
                      + (f", ⚠️ **{partial}** partial (don't read as full weeks)"
                         if partial else ", all full weeks")))
        if "Actual Contacts" not in sw.columns:
            items.append(("⚠️", "The ACD export has **no volume columns** — measured "
                                "CPM, seasonality-derive and reconciliation stay off "
                                "until it includes them (Real Data → Column mapping)"))
    else:
        items.append(("⬜", "**Load actuals** — Real Data page "
                            "(remembered locations load them automatically)"))

    # 2 — does the plan cover the horizon?
    # A caller that already computed every LOB's plan this run passes it in
    # (perf 2026-10-28: the Executive View computed each plan three times).
    if plans is None or set(plans) != set(_S().lobs):
        plans = {l: compute_plan(d) for l, d in _S().lobs.items()}
    # From this week on: a shortage already past is not something to fix
    # (`outlook_mask`); it is mentioned so nobody wonders where it went.
    short, was_short = [], []
    for l, p in plans.items():
        if not float(p["Required FTE"].mean()) > 0:
            continue
        _net = pd.to_numeric(p["Net FTE"], errors="coerce").to_numpy(dtype=float)
        _ahead = outlook_mask(p["Week"].astype(str).tolist())
        if (_net[_ahead] < 0).any():
            short.append(l)
        if (_net[~_ahead] < 0).any():
            was_short.append(f"{l} ({int((_net[~_ahead] < 0).sum())})")
    _was = (" · short week(s) already past: " + ", ".join(was_short)) if was_short else ""
    if not any(float(p["Required FTE"].mean()) > 0 for p in plans.values()):
        items.append(("⬜", "**No demand entered yet** — set Members (sidebar) and "
                            "CPM per LOB on Capacity Plan"))
    elif short:
        # The fix used to be "see Hiring Advisor". With that page hidden the
        # honest instruction is the one the planner can actually follow.
        fix = ("— see Hiring Advisor for the fix"
               if "Hiring Advisor" not in hidden
               else "— add hiring classes or transfers on Capacity Plan")
        items.append(("⚠️", f"**{len(short)} LOB(s) run short**: {', '.join(short)} "
                            f"{fix}{_was}"))
    else:
        items.append(("✅", "Every LOB covered "
                      + (f"{OUTLOOK_WORDS}{_was}" if _was else "across the horizon")))

    # 2b — past weeks hindcast on facts: blank attrition in an elapsed week is
    # "nobody left" (0). A recording lapse must be VISIBLE, never a silent
    # guess — this is the counterweight that makes blank-past=0 honest.
    assumed = []
    for l, d in _S().lobs.items():
        if float(d["assumptions"].get("starting_hc", 0) or 0) <= 0:
            continue
        ros = d["roster"]
        if "Attrition (actual)" not in ros.columns:
            continue
        blank = pd.to_numeric(ros["Attrition (actual)"],
                              errors="coerce").isna().to_numpy()
        _passed = _weeks_passed(ros["Week"].tolist())
        n_ass = int((_passed & blank).sum())
        # The PT walk only GUESSES when it has a rate to guess with: at the
        # default 0, blank-elapsed = 0 is the model too, so nothing is hidden.
        if (float(d["assumptions"].get("annual_attrition_pct_pt", 0.0) or 0.0) > 0
                and "PT Attrition (actual)" in ros.columns):
            n_ass += int((_passed & pd.to_numeric(ros["PT Attrition (actual)"],
                                                  errors="coerce").isna().to_numpy()).sum())
        if n_ass:
            assumed.append(f"{l} ({n_ass})")
    # Start-sync staleness (2026-09-15): the prior year was republished since
    # this plan's start was taken from it — the nudge the button needs.
    _ss, _sd = start_sync_status(_plan_year(), _S().get("lobs") or {})
    if _ss == "stale":
        items.append(("⚠️", f"**{_sd['prior_year']} moved to v{_sd['current_version']}** since "
                            f"this plan's start was synced from v{_sd['recorded_version']} — "
                            f"sidebar → *Sync start from {_sd['prior_year']}*"))
    elif _ss == "never":
        items.append(("ℹ️", f"Start counts never synced from {_sd['prior_year']}'s published "
                            f"plan — sidebar → *Sync start from {_sd['prior_year']}*"))
    if assumed:
        items.append(("ℹ️", "**Past weeks with no recorded attrition — treated as "
                            "0 leavers**: " + ", ".join(assumed)
                            + ". Confirm nobody left, or record the departures "
                            "(roster grid → *Productive Exits (actual)*)"))

    # 3 — edit control / publishing state
    user = _S().user
    if _S().get("sandbox"):
        items.append(("", "You're in **Sandbox** — nothing you change is shared"))
    elif lock and lock.get("user") == user:
        items.append(("", "You hold **edit control** — publish when you're done"))
    elif lock and not collab.lock_is_stale(lock):
        items.append(("", f"**{lock.get('user')}** is editing — you're read-only"))
    else:
        items.append(("⬜", "**Take control** (sidebar) to edit the team plan"))

    # 4 — unpublished work?
    if act:
        lv = _S().get("loaded_version")
        try:
            snap = _cached_snapshot(str(_scen()), act["file"]) or {}
            # Same test the draft offer uses: bytes, then a migration-aware
            # diff, so a version saved by older code is not "unpublished".
            dirty = not _draft_is_published(_serialize_lobs(), snap)
        except Exception:  # noqa: BLE001
            dirty = False
        if dirty:
            items.append(("⚠️", f"**Unpublished changes** vs published v{act['version']}"
                                " — publish (sidebar) to share them"))
        else:
            items.append(("✅", f"Working plan matches published "
                                f"**v{act['version']}** ({act.get('name','')})"))
    else:
        items.append(("⬜", "**Nothing published yet** — publish a first version "
                            "so the team has a shared plan"))

    return items


SHRINKAGE_NO_SPLIT = ("The ACD export has no **split** column, so nothing can be measured "
                      "by line — check Real Data → Column mapping.")
SHRINKAGE_TITLE = "ACD In-Office Shrinkage"
SHRINKAGE_BASIS = ("AUX reason-code time ÷ staffed time = measured in-office shrinkage — "
                   "no assumption required. Splits are mapped to LOBs via **Skill_Mapping.csv**.")
SHRINKAGE_SPLIT_HELP = (
    "Auto-seeded from Skill_Mapping.csv. Untick **Include** for blend/duplicate "
    "skills — a blend split logs the same agents twice and double-counts staffed "
    "time. (Identical staffed-time totals across two splits is the tell.)")
SHRINKAGE_AUX_HELP = (
    "Rename codes to your org's categories (Breaks, Lunch, Coaching, IT Issues, "
    "Prep/Messaging, Outbound…). Untick codes that shouldn't count as in-office "
    "shrinkage (e.g. Outbound if it's productive work in your model).")
SHRINKAGE_SAVED_NOTE = ("Renames and toggles here (and in the split mapping above) are "
                        "**remembered** — saved to `acd_maps.json` next to the app, so "
                        "they persist across sessions and apply to the whole team on "
                        "the share.")
SHRINKAGE_NOTE = (
    "Note: this measures **in-office** shrinkage only — the planner's Shrinkage % "
    "assumption is total (in-office + out-of-office), so update it with OOO layered "
    "on top. Split-level data multi-counts multi-skilled agents across splits; "
    "percentages within a split are sound, but for agent-true LOB totals the ACD "
    "hagent table is the eventual upgrade.")
SHRINKAGE_NO_MAPPING = ("No Skill_Mapping.csv found — splits can't be auto-assigned to LOBs. "
                        "Set its remembered location on the Real Data page; you can "
                        "still assign splits by hand below.")
SHRINKAGE_NO_FEED = ("No ACD export found. Set the remembered data locations on the "
                     "Real Data page (a file, folder, or pattern on the share) — this "
                     "page will pick them up automatically.")
SHRINKAGE_TILES = ("In-Office Shrinkage (all included splits)", "Days loaded", "Splits included")


def shrinkage_sources() -> dict:
    """Where the ACD Shrinkage page reads from — the SAME remembered locations
    as Real Data, the app-folder sample only when none is saved. `messages`
    are (tone, text) in page order; `df` is None when there is no export."""
    saved = load_data_paths()
    msgs, mapping = [], None
    map_cfg = resolve_data_path("mapping", saved)
    mf, _state = _feed_source("mapping", saved)
    if mf:
        mapping, rep = sx.load_mapping(mf[0], load_field_maps().get("mapping"))
        msgs.extend(("error", e) for e in rep.errors)
        msgs.extend(("warning", w) for w in rep.warnings)
        msgs.extend(("note", "ℹ️ " + n) for n in rep.notes)
        if mapping is not None:
            msgs.append(("note", f"Mapping from remembered location: **{map_cfg[0]}**" if map_cfg
                         else "Auto-loaded **Skill_Mapping.csv** from the app folder."))
    else:
        msgs.append(("warning", SHRINKAGE_NO_MAPPING))
    cfg = resolve_data_path("acd", saved)
    sample = False
    if cfg:
        sources = list(cfg)
        msgs.append(("note", f"Loaded **{len(cfg)}** ACD file(s) from the remembered location "
                             "(manage sources on the Real Data page)."))
    elif _feed_source("acd", saved)[1] == "sample":
        sources, sample = [_autoload("split.csv")], True
        msgs.append(("warning", SAMPLE_DATA_NOTE))
    else:
        msgs.append(("info", SHRINKAGE_NO_FEED))
        return {"df": None, "mapping": mapping, "messages": msgs, "sample": False}
    df, warn = load_acd(sources)
    if warn:
        msgs.append(("warning", warn))
    return {"df": df, "mapping": mapping, "messages": msgs, "sample": sample}


def shrinkage_view(figures: bool = True) -> dict:
    """The ACD Shrinkage page: what loaded, the two mapping tables, and every
    figure and table both apps draw. The mapping tables live in the session
    (`split_map`, `aux_map`); `save_acd_maps` remembers them for the team.

    `figures=False` leaves the figures out: the browser page works them out
    AFTER its two editors have run, and the rollup over the whole export is
    not worth paying for twice per run."""
    src = shrinkage_sources()
    df, mapping, msgs = src["df"], src["mapping"], list(src["messages"])
    out = {"title": SHRINKAGE_TITLE, "basis": SHRINKAGE_BASIS, "status": "ok", "df": df,
           "messages": msgs, "sample": src["sample"], "note": SHRINKAGE_NOTE,
           "split_help": SHRINKAGE_SPLIT_HELP, "aux_help": SHRINKAGE_AUX_HELP,
           "saved_note": SHRINKAGE_SAVED_NOTE, "open_splits": mapping is None}
    if df is None or "split" not in df.columns:
        out["status"] = "no_feed"
        if df is not None:
            msgs.append(("warning", SHRINKAGE_NO_SPLIT))
        return out
    ensure_maps(df, mapping)
    if mapping is not None:
        unmapped = sorted(x for x in df["split"].unique() if mapping.lob_for_split(x) is None)
        if unmapped:
            msgs.append(("warning",
                         f"⚠️ {len(unmapped)} split(s) not in Skill_Mapping.csv — excluded by "
                         f"default (untick stays off, or assign an LOB below): "
                         f"{', '.join(map(str, unmapped))}. Blend/overhead skills belong here; a "
                         "real LOB split does not."))
    known = set(_S().lobs) | set(mapping.lobs if mapping else [])
    out["lob_options"] = sorted(known) + [UNMAPPED_LOB]
    if figures:
        out.update(shrinkage_figures(df))
    return out


def shrinkage_figures(df: pd.DataFrame) -> dict:
    """The page's figures from the session's CURRENT mapping tables (call
    again after an edit to either)."""
    overall, by_lob, cat, intraday = shrinkage_tables(df)
    pivot = cat.pivot_table(index="Category", columns="LOB", values="% of Staffed",
                            aggfunc="sum").fillna(0) if len(cat) else pd.DataFrame()
    hours = (cat.groupby("Category")["sec"].sum() / 3600) if len(cat) else pd.Series(dtype=float)
    tiles = [(SHRINKAGE_TILES[0], f"{overall:.1f}%" if pd.notna(overall) else "—"),
             (SHRINKAGE_TILES[1], str(int(df["row_date"].nunique()))),
             (SHRINKAGE_TILES[2], str(int(_S().split_map["Include"].astype(bool).sum())))]
    return {"overall": overall, "tiles": tiles,
            "by_lob": by_lob.rename("In-Office Shrink %").to_frame().T,
            "pivot": pivot, "hours": hours, "intraday": intraday}


def acd_maps_blob() -> str:
    return json.dumps(
        {"aux": _S().aux_map.to_dict(orient="records"),
         "splits": _S().split_map.to_dict(orient="records")},
        indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def save_acd_maps() -> str:
    """Remember the mapping tables when they differ from what was last saved.
    Returns "" or the warning to show. A share that is offline or read-only
    must never take the page down: the choices still apply this session and
    the write is retried on the next call."""
    blob = acd_maps_blob()
    if _S().get("_acd_maps_blob") == blob:
        return ""
    try:
        collab._atomic_write(_acd_maps_path(), blob)
        _S()["_acd_maps_blob"] = blob
        return ""
    except OSError as exc:
        return (f"Couldn't save the shared mapping config "
                f"({exc.__class__.__name__}: {exc}). Your choices still "
                "apply in this session and saving will retry — check "
                "the share connection/permissions.")


def set_acd_map_cell(which: str, row: int, col: str, value) -> bool:
    """One edit to the split ("splits") or AUX ("aux") mapping table, from a
    front end without a grid of its own. True if anything changed."""
    key = "split_map" if which == "splits" else "aux_map"
    t = _S()[key].copy()
    if not (0 <= row < len(t)) or col not in t.columns or col in ("Split", "Code"):
        return False
    if col in ("Include", "Count as In-Office Shrink"):
        value = bool(value)
    else:
        value = str(value).strip()
        if not value:
            return False
    if t[col].iloc[row] == value:
        return False
    t[col] = t[col].astype(object) if col in ("LOB", "Category") else t[col]
    t.iloc[row, t.columns.get_loc(col)] = value
    _S()[key] = t
    return True


# ----------------------------------------------------------------------
# Cached feed loading + boot auto-load
#
# The expensive step is READING + PARSING the exports (the team's real ACD
# file is ~100 MB on a notoriously slow share) — cache THAT per app process,
# keyed on path+mtime+size so any file change busts it. The weekly rollups
# stay live: they depend on per-LOB assumptions and the toggles, and they
# are cheap at weekly grain. st.cache_resource (not cache_data) so the big
# raw frames are SHARED REFERENCES, never per-rerun copies — every consumer
# must treat them as immutable (apply_acd_toggles copies before mutating).
# ----------------------------------------------------------------------
def _files_sig(files) -> tuple:
    """Hashable cache key for feed files: (path, mtime, size) each. ABSOLUTE
    path: the team folder is "." unless CP_TEAM_DIR is set, so a relative
    `split.csv` in two different folders would otherwise share one parse-cache
    entry (caught 2026-10-28 by feed_boot_guard_check, whose per-leg copies
    carry identical files)."""
    out = []
    for f in files:
        fp = Path(f).absolute()
        try:
            stt = fp.stat()
            out.append((str(fp), stt.st_mtime_ns, stt.st_size))
        except OSError:
            out.append((str(fp), 0, 0))
    return tuple(out)


# Bounded (audit 2026-10-14 #24): each new daily export is a new key, and an
# unbounded cache kept every parsed ~100 MB frame for the life of the process.
@_cache("resource", max_entries=4)
def _cached_mapping(sig: tuple, fmap_json: str):
    """(mapping, report) — parsed once per file version per process."""
    return sx.load_mapping(Path(sig[0][0]),
                           json.loads(fmap_json) if fmap_json != "{}" else None)


@_cache("resource", max_entries=4)
def _cached_feed_raw(feed: str, sig: tuple, map_sig: tuple, fmap_json: str,
                     _mapping, map_fmap_json: str = "{}") -> tuple:
    """(raw_df, report, parse_secs, mb) for one interval feed. `_mapping` is
    keyed by `map_sig` + `map_fmap_json` — the mapping file AND its column
    map, which together decide the parsed mapping (the object itself is
    unhashable). The returned frame is a shared reference — NEVER mutate it."""
    files = [Path(x[0]) for x in sig]
    mb = sum(x[2] for x in sig) / 1e6
    t0 = time.perf_counter()
    df, rep = _load_split_safe(files, _mapping,
                               json.loads(fmap_json) if fmap_json != "{}" else None)
    return df, rep, time.perf_counter() - t0, mb


def autoload_feeds():
    """Boot-time feed load (user 2026-07-15): the Executive View must open
    with actuals — visiting Real Data was a hidden per-session toll booth.
    Loads exactly what that page would auto-load; the parse is cached per
    process so a fresh session against unchanged 100 MB exports is instant.
    Perf lands in _feed_perf (MB, parse seconds, wall seconds) so the slow
    share's cost is measured, not guessed; import errors land in _feed_errors
    and surface on the Executive View's data-health band."""
    if "acd_weekly" in _S():
        return
    _S()["acd_weekly"] = None
    # Runs at the top of EVERY page, before anything renders. An exception
    # here used to be a traceback on every page for every planner — and the
    # Column-mapping UI that fixes a bad file sat behind it (audit
    # 2026-10-14). Known bad cells are handled in sources; this guard is for
    # the failure nobody has thought of yet: name it on the data-health band
    # and let the app open without actuals. Set to None ABOVE, so a failure
    # is not retried on every rerun.
    try:
        _autoload_feeds_inner()
    except Exception as e:                  # noqa: BLE001 — see above
        _S()["acd_weekly"] = None
        _S()["_feed_errors"] = [
            f"Feed auto-load failed ({type(e).__name__}: {str(e)[:200]}). "
            f"The app opened without actuals — open {_real_data(False)} to check the "
            "file and its column mapping."]
        _S().setdefault("_feed_perf", {})


def _autoload_feeds_inner():
    saved = load_data_paths()
    m_files, s_files = _feed_sources_from_saved(saved)
    if not m_files or not s_files:
        return                          # nothing to load — page explains
    errors, perf = [], {}
    fmaps = load_field_maps()
    t_all = time.perf_counter()
    with _busy("Loading feeds from remembered locations…"):
        map_sig = _files_sig(m_files)
        mapping, rep = _cached_mapping(map_sig,
                                       json.dumps(fmaps.get("mapping") or {}))
        errors += rep.errors
        if mapping is not None:
            t0 = time.perf_counter()
            df, rep, secs, mb = _cached_feed_raw(
                "acd", _files_sig(s_files), map_sig,
                json.dumps(fmaps.get("acd") or {}), mapping,
                json.dumps(fmaps.get("mapping") or {}))
            errors += rep.errors
            perf["ACD"] = {"mb": mb, "parse_s": secs,
                           "wall_s": time.perf_counter() - t0,
                           "files": len(s_files)}
            _S()["acd_weekly"] = (_rollups_from_raw(df)
                                              if rep.ok else None)
            if rep.ok:
                _remember_acd_raw(df)
    perf["total_s"] = time.perf_counter() - t_all
    _S()["_feed_perf"] = perf
    _S()["_feed_errors"] = errors


# ---- the Real Data PAGE: data, wording and actions for both apps ---------------
REAL_DATA_TITLE = "Real Data — ACD actuals"
REAL_DATA_INTRO = (
    "The ACD export measures what actually happened: contacts offered and "
    "answered, handle time, service level, abandons, staffed time and "
    "shrinkage. This page maps it to your lines of business, checks it "
    "against the planner's model, and lets you replace guessed "
    "AHT/shrinkage with measured values. The WFM forecast feed was retired "
    "on 2026-07-31 — it is an OPERATIONAL plan, and setting it beside a "
    "long-range capacity plan invited comparisons that confused more than "
    "they informed.")
DATA_LOCATIONS_NOTE = (
    "Point each feed at its permanent home — a **file**, a **folder** of "
    "CSVs, or a **pattern** like `/Volumes/ACD/2026-*.csv`. Saved to "
    "`data_paths.json` next to the app, so on the share the whole team gets "
    "them and nobody re-attaches files.")
DATA_LOCATION_FIELDS = [("mapping", "Skill mapping file"),
                        ("acd", "ACD split export — file / folder / pattern")]
CLOSURES_NOTE = (
    "Days the center is CLOSED or open SHORT hours, org-wide. Two "
    "things follow from an entry: the week's supply drops by the hours "
    "lost (the plan's 'Closure Discount' row — a closed Thursday on a "
    "64-hour queue is 12/64 of that week's Staffed FTE), and a full "
    "closure keeps the week counted as COMPLETE in benchmarks, "
    "variance and seasonality instead of excluded as a truncated "
    "export. One entry per line: `YYYY-MM-DD` = closed all day; "
    "`YYYY-MM-DD 7` = open 7 hours that day (Christmas Eve). Paste a "
    "column straight from Excel. Team-shared (`holidays.json` next to "
    "the app).")
CLOSURES_WEEKDAY_HELP = ("A normal Mon-Fri day (07:00-19:00 = 12). "
                         "What a weekday closure costs.")
CLOSURES_SATURDAY_HELP = ("A normal Saturday (09:00-13:00 = 4). A queue "
                          "whose Open hours/week has no Saturday in it "
                          "loses nothing to a Saturday closure.")
COLUMN_MAPPING_NOTE = (
    "The app works in canonical field names. Any export (ACD, "
    "NICE IEX, a hand-built CSV) works once its columns are mapped "
    "here — **map once, remembered for the team** (`field_maps.json`). "
    "Blank = auto-detect by name/alias, which is why the current "
    "exports need no mapping. Extra columns are always ignored.")
ACD_TOGGLES_NOTE = ("ACD numbers here honor the split include/exclude and AUX "
                    "shrink toggles from the Shrinkage page — one shrinkage "
                    "truth everywhere.")
ACD_TRUNCATED_WARNING = (
    "⚠️ Some weeks are **truncated** — fewer days than that queue normally "
    "operates (see *Days Covered*; a 5-day queue's complete week is 5). "
    "Totals for those weeks reflect only the days present.")
PLAN_VS_ACTUALS_CAPTION = (
    "Compared in FTE available to take calls. **Actual Staffed FTE** is "
    "logged-in time ÷ paid hours; **Staffed available** takes the AUX "
    "share out of it (measured). **Required available** is the plan's "
    "Required FTE × (1 − that week's shrinkage) — payroll heads turned "
    "into heads on the phones. Net = available actual − available "
    "required. Weeks outside the plan horizon show a dash.")
MEASURED_SHRINK_NOTE = (
    "In-office shrink is AUX ÷ staffed time — it excludes out-of-office "
    "(PTO, absence). Layer OOO on top before trusting it as total shrinkage.")
APPLY_MEASURED_LABEL = "Apply measured AHT to matching model LOBs"


def save_closures(text: str, weekday_hours: float, saturday_hours: float) -> dict:
    """The closure editor's Save, for both apps: parse, apply to this session,
    write the team file. {ok, tone, message}; a bad line saves NOTHING."""
    good, bad = _parse_closure_lines(text)
    if bad:
        return {"ok": False, "tone": "error", "message":
                "Not `YYYY-MM-DD` or `YYYY-MM-DD hours-open` (0-24): "
                + ", ".join(bad[:5]) + ("…" if len(bad) > 5 else "")
                + " — nothing saved."}
    _S()["closures"] = good
    _S()["hours_pattern"] = (float(weekday_hours), float(saturday_hours))
    try:
        collab._atomic_write(
            _holidays_path(),
            json.dumps({
                "closures": [d if h <= 0 else {"date": d, "open_hours": h}
                             for d, h in sorted(good.items())],
                "weekday_hours": float(weekday_hours),
                "saturday_hours": float(saturday_hours),
            }, indent=2))
    except OSError as exc:
        return {"ok": True, "tone": "warning", "message":
                "Applied this session, but couldn't save to "
                f"the share ({exc.__class__.__name__}) — will "
                "retry when it's back."}
    npart = sum(1 for h in good.values() if h > 0)
    return {"ok": True, "tone": "success", "message":
            f"Saved {len(good)} closure(s)"
            + (f" ({npart} partial day(s))" if npart else "")
            + " — applied everywhere immediately."}


def column_mapping_view(m_files, s_files) -> dict:
    """What the column mapper shows, per feed: each canonical field, whether
    it is required, the source column it resolves to and how. `broken` names
    required fields no column resolves to. Works on headers only, so a file
    that cannot be loaded can still be mapped."""
    fmaps = load_field_maps()
    feeds = []
    broken = []
    for feed, label, files in (("mapping", "Skill-mapping file (split/queue → LOB)", m_files),
                               ("acd", "ACD / actuals feed", s_files)):
        entry = {"feed": feed, "label": label, "loaded": bool(files), "headers": [],
                 "frame": pd.DataFrame(), "canon": {}}
        if files:
            hdrs = sx.peek_headers(files)
            probe = pd.DataFrame(columns=hdrs)
            _, resolved, missing, _auto = sx.resolve_columns(probe, feed, fmaps.get(feed))
            if missing and hdrs:          # an unreadable file is reported by its loader
                broken.append((feed, missing))
            saved = dict(fmaps.get(feed) or {})
            rows = []
            for canon, required, _al in sx.FIELDS[feed]:
                cur = saved.get(canon) or resolved.get(canon) or ""
                how = ("saved" if saved.get(canon) else
                       "auto" if canon in resolved else
                       ("MISSING" if required else "—"))
                # Plain-English field names (user 2026-07-15) — planners
                # shouldn't decode vendor-column jargon like Forecasted_CV.
                entry["canon"][sx.field_label(canon)] = canon
                rows.append({"Field": sx.field_label(canon),
                             "Required": "yes" if required else "no",
                             "Source column": cur, "Status": how})
            entry["headers"], entry["frame"] = hdrs, pd.DataFrame(rows)
        feeds.append(entry)
    return {"feeds": feeds, "note": COLUMN_MAPPING_NOTE,
            "title": "Column mapping — use any system's export",
            "broken": ("Unmapped required field(s): "
                       + " · ".join(f"**{f}** → " + ", ".join(sx.field_label(x) for x in m)
                                    for f, m in broken)
                       + ". Open Column mapping below and point them at this "
                         "file's columns." if broken else "")}


def save_column_mapping(view: dict, picks: dict) -> None:
    """Save the mapper. `picks` = {feed: {field label: source column}}; a
    blank pick means auto-detect. Feeds with no file loaded keep what they had."""
    new_maps = dict(load_field_maps())
    for entry in view["feeds"]:
        if entry["feed"] in picks:
            new_maps[entry["feed"]] = {entry["canon"][lab]: col
                                       for lab, col in picks[entry["feed"]].items()
                                       if col and lab in entry["canon"]}
    save_field_maps(new_maps)


def plan_vs_actuals(weekly: pd.DataFrame, lobs: dict | None = None) -> dict:
    """The Real Data table: the ACD weekly rollup beside the plan's own
    requirement, in FTE AVAILABLE TO TAKE CALLS (the ACD's staffed time is
    logged-in time, the plan's Required FTE is payroll heads, so a raw
    comparison read "short" by the out-of-office share every week). Returns
    the widened frame (`comb`), the table to show with its formats, the
    truncated-weeks warning ('' when none) and the per-line chart frame."""
    lobs = lobs if lobs is not None else _S().lobs
    comb = weekly.copy()
    norm = comb.groupby("LOB")["Days Covered"].transform(
        lambda x: x.mode().max())   # each queue's normal operating days/week
    norm = norm - _holiday_allowance(comb["Week"])   # closures aren't partial
    truncated = bool((comb["Days Covered"] < norm).any())
    plan_req = {}
    for lob, d in lobs.items():
        pf = compute_plan(d)
        av = 1 - _weekly_assumption(d["demand"], "Shrinkage %",
                                    d["assumptions"].get("shrinkage_pct", 32.0),
                                    len(pf)) / 100
        req = pf["Required FTE"].to_numpy(dtype=float)
        try:                              # forecast with no usable AHT: unknown, not 0
            gap = aht_gap_mask(d, pf)
            req = np.where(gap, np.nan, req) if len(gap) == len(req) else req
        except Exception:                 # noqa: BLE001 — cannot tell: show what was computed
            pass
        plan_req[lob] = dict(zip(pf["Week"], req * av))
    comb["Required available (plan)"] = [
        round(plan_req.get(r["LOB"], {}).get(r["Week"], np.nan), 1)
        for _, r in comb.iterrows()]
    comb["Staffed available (actual)"] = (
        comb["Actual Staffed FTE"] * (1 - comb.get("In-Office Shrink %", np.nan) / 100)).round(1)
    comb["Net available (actual − plan)"] = (
        comb["Staffed available (actual)"] - comb["Required available (plan)"]).round(1)
    show_cols = ["LOB", "Week", "Days Covered", "Actual Contacts",
                 "Actual AHT (sec)", "Actual SL %", "Abandon %",
                 "Actual ASA (sec)", "Occupancy % (actual)",
                 "Actual Staffed FTE", "In-Office Shrink %",
                 "Staffed available (actual)", "Required available (plan)",
                 "Net available (actual − plan)"]
    show = comb[[c for c in show_cols if c in comb.columns]]
    fmt = {c: "{:,.0f}" for c in ["Actual Contacts", "Actual AHT (sec)",
                                  "Actual ASA (sec)"] if c in show.columns}
    fmt.update({c: "{:,.1f}" for c in
                ["Actual Staffed FTE", "In-Office Shrink %", "Staffed available (actual)",
                 "Required available (plan)", "Net available (actual − plan)",
                 "Actual SL %", "Abandon %", "Occupancy % (actual)"] if c in show.columns})
    chart = comb.groupby("LOB")[["Required available (plan)",
                                 "Staffed available (actual)"]] \
        .sum(min_count=1)   # all-missing stays a gap, never a 0-height bar
    return {"comb": comb, "frame": show, "formats": fmt, "chart": chart,
            "truncated": ACD_TRUNCATED_WARNING if truncated else "",
            "caption": PLAN_VS_ACTUALS_CAPTION}


CALIBRATION_MIN_WEEKS = 8          # the Adopt buttons' evidence bar; a caution here, not a gate
APPLY_SHRINK_LABEL = "Also set the shrinkage seed to the measured in-office figure"
APPLY_SHRINK_HELP = ("Off by default. The measured figure is IN-OFFICE shrinkage only (AUX "
                     "time): it leaves out PTO, sick time and other out-of-office time, so on "
                     "its own it is lower than the total shrinkage the plan needs. Tick this "
                     "only if you will add the out-of-office share back.")
SAMPLE_DATA_NOTE = ("**Sample data** — this is the app's built-in one-day example, not your "
                    "team's actuals. Set the data locations to load your own export. Sample "
                    "figures cannot be applied to the plan.")


MEASURE_PERIODS = (("last4", "Last 4 complete weeks"), ("last8", "Last 8 complete weeks"),
                   ("last13", "Last 13 complete weeks"), ("last26", "Last 26 complete weeks"),
                   ("all", "All complete weeks loaded"))
MEASURE_PERIOD_DEFAULT = "last8"
MEASURE_PERIOD_LABEL = "Measure over"
MEASURE_PERIOD_HELP = ("Which complete weeks of actuals the measured figures use, counted back "
                       "from each line's latest complete week. Partial weeks never count. The "
                       "weeks measured are independent of the weeks you apply to.")
DATA_QUALITY_TITLE = "Data quality"
PREVIEW_TITLE = "What applying would change"
PREVIEW_NOTE = ("Computed by the planning engine on a copy of the plan — nothing changes until "
                "you apply. Required and Net FTE are over the weeks you are applying to.")
APPLY_RANGE_LABELS = ("Lines", "From week", "Through week")
APPLY_ALL_LINES_LABEL = "Tick every measured line"


def _period_rows(full: pd.DataFrame, period: str) -> pd.DataFrame:
    """Each line's last N complete weeks (all of them for "all")."""
    n = {"last4": 4, "last8": 8, "last13": 13, "last26": 26}.get(period)
    if n is None or full.empty:
        return full
    keep = []
    for _lob, g in full.groupby("LOB"):
        wk = sorted(g["Week"].astype(str).unique())[-n:]
        keep.append(g[g["Week"].astype(str).isin(wk)])
    return pd.concat(keep) if keep else full


def _usable_weeks(g: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Which rows of one line can feed a measured AHT, and which a measured
    shrink — two SEPARATE tests. A week with staffed time and no answered
    contacts measures shrinkage and says nothing about AHT (2026-12-12: eight
    such weeks made a one-week AHT read as settled)."""
    def num(c):
        return pd.to_numeric(g[c], errors="coerce") if c in g else pd.Series(np.nan, index=g.index)

    ans, aht, handle = num("Answered Contacts"), num("Actual AHT (sec)"), num("Handle Sec")
    # A figure that cannot be right is not evidence (2026-12-15): answered
    # contacts with NO handle time is a broken export, not an AHT of zero, and
    # AUX time above staffed time is not a shrinkage of 130%. Such a week is
    # left out and named (`_invalid_weeks`), never averaged in.
    ok = ans.notna() & (ans > 0) & ((handle > 0) if handle.notna().any() else (aht > 0))
    if not ans.notna().any():
        ok = aht > 0                     # an export with AHT and no counts at all
    hrs, aux, shr = num("Staffed Hrs"), num("AUX Hrs"), num("In-Office Shrink %")
    oks = hrs.notna() & (hrs > 0) & (((aux >= 0) & (aux <= hrs)) if aux.notna().any()
                                     else ((shr >= 0) & (shr <= 100)))
    if not hrs.notna().any():
        oks = (shr >= 0) & (shr <= 100)
    return ok.fillna(False), oks.fillna(False)


def _invalid_weeks(g: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The rows `_usable_weeks` refuses because the figure is IMPOSSIBLE, not
    because it is missing: (no handle time against answered contacts, AUX time
    outside 0..staffed time)."""
    def num(c):
        return pd.to_numeric(g[c], errors="coerce") if c in g else pd.Series(np.nan, index=g.index)

    ans, aht, handle = num("Answered Contacts"), num("Actual AHT (sec)"), num("Handle Sec")
    fig = handle if handle.notna().any() else aht
    bad_a = (fig.notna() & (fig <= 0)) & ((ans > 0) | ~ans.notna().any())
    hrs, aux, shr = num("Staffed Hrs"), num("AUX Hrs"), num("In-Office Shrink %")
    if aux.notna().any() and hrs.notna().any():
        bad_s = (hrs > 0) & aux.notna() & ((aux < 0) | (aux > hrs))
    else:
        bad_s = shr.notna() & ((shr < 0) | (shr > 100))
    return bad_a.fillna(False), bad_s.fillna(False)


def measured_aht_ok(v) -> bool:
    """A measured AHT that may be written to a plan: finite and above 0."""
    v = pd.to_numeric(v, errors="coerce")
    return bool(pd.notna(v) and np.isfinite(v) and float(v) > 0)


def measured_shrink_ok(v) -> bool:
    """A measured in-office shrink that may be a seed: 0 up to (not at) 100."""
    v = pd.to_numeric(v, errors="coerce")
    return bool(pd.notna(v) and np.isfinite(v) and 0 <= float(v) < 100)


COVERAGE_MIN_WEEKS = 4


def coverage_norm(comb: pd.DataFrame) -> dict:
    """Per line: the normal operating week the completeness test relies on
    (modal Days Covered) and whether it can be TRUSTED. With under
    `COVERAGE_MIN_WEEKS` weeks loaded, or no clear mode, a "complete" week is a
    guess: a single 2-day export makes 2 days the norm."""
    out = {}
    if comb is None or comb.empty or "Days Covered" not in comb:
        return out
    for lob, g in comb.groupby("LOB"):
        dc = pd.to_numeric(g["Days Covered"], errors="coerce").dropna()
        n = int(g["Week"].nunique())
        if dc.empty:
            out[lob] = {"days": np.nan, "weeks": n, "certain": False,
                        "why": "no days-covered figure in the export"}
            continue
        mode = float(dc.mode().max())
        share = float((dc == mode).mean())
        why = (f"only {n} week(s) loaded" if n < COVERAGE_MIN_WEEKS else
               f"only {share:.0%} of weeks have the usual {mode:g} days" if share < 0.5 else "")
        out[lob] = {"days": mode, "weeks": n, "certain": not why, "why": why}
    return out


def _confidence(n: int) -> str:
    return ("None" if n <= 0 else "Thin" if n < CALIBRATION_MIN_WEEKS else "Reliable")


def data_quality_view(comb: pd.DataFrame, sample: bool = False) -> dict:
    """What the loaded actuals can support, per line: the weeks covered, how
    many are complete, and one status WORD. Nothing here is estimated — a
    figure that cannot be known from the export is left out, not shown as 0."""
    full = _drop_partial_weeks(comb)
    norms = coverage_norm(comb)
    rows = []
    for lob, g in comb.groupby("LOB"):
        f = full[full["LOB"] == lob]
        wk = sorted(g["Week"].astype(str).unique())
        n_full, n_all = int(f["Week"].nunique()), len(wk)
        ans = pd.to_numeric(f["Answered Contacts"], errors="coerce").sum(min_count=1) \
            if "Answered Contacts" in f else np.nan
        ok, oks = _usable_weeks(f)
        n_aht = int(f.loc[ok, "Week"].nunique()) if len(f) else 0
        n_shr = int(f.loc[oks, "Week"].nunique()) if len(f) else 0
        cov = norms.get(lob, {"days": np.nan, "certain": False})
        # the status is about AHT — the figure Apply writes by default. Shrink
        # history never makes a thin AHT read as ready.
        status = ("Sample data" if sample else "No complete week" if n_full == 0 else
                  "Coverage uncertain" if not cov["certain"] else
                  "No usable AHT" if n_aht == 0 else
                  "Insufficient AHT history" if n_aht < CALIBRATION_MIN_WEEKS else "Ready")
        rows.append({"LOB": lob, "Earliest week": week_words(wk[0]),
                     "Latest week": week_words(wk[-1]), "Normal week (days)": cov["days"],
                     "Complete weeks": n_full,
                     "Partial weeks": n_all - n_full, "Weeks with AHT": n_aht,
                     "Weeks with shrink": n_shr, "Answered (complete weeks)": ans,
                     "Status": status})
    frame = pd.DataFrame(rows, columns=["LOB", "Earliest week", "Latest week",
                                        "Normal week (days)", "Complete weeks",
                                        "Partial weeks", "Weeks with AHT", "Weeks with shrink",
                                        "Answered (complete weeks)", "Status"])
    ready = int((frame["Status"] == "Ready").sum()) if len(frame) else 0
    if sample:
        line = "**Sample data** — not your team's actuals; nothing here can be applied."
    elif not len(frame):
        line = "**No usable data** — nothing was loaded."
    elif ready == len(frame):
        line = (f"**Ready** — all {len(frame)} line(s) have {CALIBRATION_MIN_WEEKS}+ complete "
                "weeks with a usable AHT.")
    else:
        line = (f"**Review** — {ready} of {len(frame)} line(s) have {CALIBRATION_MIN_WEEKS}+ "
                "complete weeks with a usable AHT; the others are a first read, not a settled "
                "figure.")
    unsure = [f"{l} ({norms[l]['why']})" for l in frame["LOB"]
              if l in norms and not norms[l]["certain"]] if len(frame) and not sample else []
    if unsure:
        line += (" **Coverage uncertain** for " + ", ".join(unsure) + ": which weeks count as "
                 "complete rests on too little history to trust.")
    if len(frame) and len(full):
        line += f" Latest complete week: {week_words(str(full['Week'].astype(str).max()))}."
    return {"title": DATA_QUALITY_TITLE, "frame": frame, "line": line,
            "formats": {"Complete weeks": "{:,.0f}", "Partial weeks": "{:,.0f}",
                        "Normal week (days)": "{:g}", "Weeks with AHT": "{:,.0f}",
                        "Weeks with shrink": "{:,.0f}",
                        "Answered (complete weeks)": "{:,.0f}"}}


def apply_weeks(lobs: dict | None = None) -> dict:
    """The plan weeks a calibration can be applied to, and the defaults: from
    the first week still ahead (history keeps what it was planned with)
    through the last week of the plan."""
    lobs = lobs if lobs is not None else _S().lobs
    weeks = next((d["demand"]["Week"].astype(str).tolist() for d in lobs.values()), [])
    ahead = _weeks_ahead(weeks)
    # No week ahead (a year that is over, or its last week): the default is an
    # EMPTY range, never the whole year — that would rewrite what every past
    # week was planned with. A planner can still pick past weeks on purpose.
    return {"weeks": weeks, "start": ahead[0] if ahead else "",
            "end": weeks[-1] if weeks else ""}


def _apply_mask(d: dict, start_week, end_week) -> np.ndarray:
    """None = unbounded on that side (the whole-year callers); "" = no bound
    was chosen, which is NO weeks — a missing pick never widens the range."""
    wk = d["demand"]["Week"].astype(str)
    if start_week == "" or end_week == "":
        return np.zeros(len(wk), dtype=bool)
    lo = str(start_week) if start_week else wk.iloc[0]
    hi = str(end_week) if end_week else wk.iloc[-1]
    return ((wk >= lo) & (wk <= hi)).to_numpy()


def calibration_preview(meas: pd.DataFrame, lines=None, start_week=None, end_week=None,
                        shrink: bool = False, lobs: dict | None = None) -> dict:
    """What `apply_measured` with the same arguments WOULD do, per line, from
    the real engine on detached copies: AHT now and proposed, average Required
    FTE and worst Net FTE over the weeks applied to. Pure — the plan is not
    touched."""
    lobs = lobs if lobs is not None else _S().lobs
    names = [l for l in meas.index if l in lobs and (lines is None or l in lines)]
    rows, notes, weeks_n, sig = [], [], 0, []
    for lob in names:
        d = lobs[lob]
        mask = _apply_mask(d, start_week, end_week)
        m_aht = meas.loc[lob].get("Measured AHT (sec)", np.nan)
        m_shr = meas.loc[lob].get("Measured In-Office Shrink %", np.nan)
        if not mask.any() or not measured_aht_ok(m_aht):
            continue
        if shrink and pd.notna(m_shr) and not measured_shrink_ok(m_shr):
            notes.append(f"**{lob}**: a measured in-office shrink of {float(m_shr):,.1f}% is not "
                         "a usable figure — the shrinkage seed is left as it is.")
            m_shr = np.nan
        weeks_n = max(weeks_n, int(mask.sum()))
        cur = pd.to_numeric(d["demand"]["AHT (sec)"], errors="coerce").to_numpy(dtype=float)
        # SELECTED is the range; CHANGED is the weeks whose AHT would actually
        # be different afterwards. A plan already holding the figure changes 0.
        differs = mask & ~(np.isfinite(cur) & (np.round(cur, 1) == round(float(m_aht), 1)))
        seed_now = float(d["assumptions"].get("shrinkage_pct", np.nan))
        seed_moves = bool(shrink and pd.notna(m_shr) and round(float(m_shr), 1) != seed_now)
        sig.append((lob, round(float(m_aht), 1), cur[mask].round(4).tolist(),
                    seed_now, round(float(m_shr), 1) if shrink and pd.notna(m_shr) else None))
        trial = {**d, "demand": d["demand"].copy(), "assumptions": dict(d["assumptions"])}
        trial["demand"].loc[mask, "AHT (sec)"] = round(float(m_aht), 1)
        if shrink and pd.notna(m_shr):
            trial["assumptions"]["shrinkage_pct"] = round(float(m_shr), 1)
        p0, p1 = compute_plan(d), compute_plan(trial)

        def over(p, c, fn):
            x = pd.to_numeric(p[c], errors="coerce").to_numpy(dtype=float)[mask]
            x = x[np.isfinite(x)]
            return float(fn(x)) if len(x) else np.nan

        distinct = int(pd.Series(cur[mask]).dropna().round(1).nunique())
        rows.append({
            "LOB": lob, "AHT now (avg)": float(np.nanmean(cur[mask])) if np.isfinite(cur[mask]).any()
            else np.nan, "AHT proposed": round(float(m_aht), 1),
            "Avg Required FTE now": over(p0, "Required FTE", np.mean),
            "Avg Required FTE proposed": over(p1, "Required FTE", np.mean),
            "Worst Net FTE now": over(p0, "Net FTE", np.min),
            "Worst Net FTE proposed": over(p1, "Net FTE", np.min),
            "Weeks selected": int(mask.sum()), "Weeks changed": int(differs.sum()),
            "_seed": seed_moves})
        # the token covers what the preview SHOWS: anything that moves these
        # staffing figures (occupancy, headcount, CPM…) makes the preview stale
        sig.append(tuple(None if pd.isna(rows[-1][k]) else round(float(rows[-1][k]), 3)
                         for k in ("Avg Required FTE now", "Avg Required FTE proposed",
                                   "Worst Net FTE now", "Worst Net FTE proposed")))
        if lob in set(meas.attrs.get("thin_aht", [])):
            notes.append(f"**{lob}**: the measured AHT rests on fewer than "
                         f"{CALIBRATION_MIN_WEEKS} usable weeks — a first read.")
        if distinct > 1:
            notes.append(f"**{lob}** has {distinct} different AHT values typed in these weeks; "
                         "applying replaces them all with one figure.")
    frame = pd.DataFrame(rows, columns=[
        "LOB", "AHT now (avg)", "AHT proposed", "Avg Required FTE now", "Avg Required FTE proposed",
        "Worst Net FTE now", "Worst Net FTE proposed", "Weeks selected", "Weeks changed",
        "_seed"])
    seed_any = bool(len(frame) and frame["_seed"].any())
    changes = bool(len(frame) and (frame["Weeks changed"].sum() > 0 or seed_any))
    same = [l for l, n, sd in zip(frame["LOB"], frame["Weeks changed"], frame["_seed"])
            if n == 0 and not sd]
    frame = frame.drop(columns="_seed")
    if same and changes:
        notes.append("Already at the measured figure, so nothing changes for: "
                     + ", ".join(same) + ".")
    if len(frame):
        frame.insert(3, "AHT change", frame["AHT proposed"] - frame["AHT now (avg)"])
        frame.insert(6, "Required FTE change",
                     frame["Avg Required FTE proposed"] - frame["Avg Required FTE now"])
    if shrink and len(frame):
        blank = {l: int(pd.to_numeric(lobs[l]["demand"]["Shrinkage %"], errors="coerce").isna().sum())
                 if "Shrinkage %" in lobs[l]["demand"] else len(lobs[l]["demand"])
                 for l in frame["LOB"]}
        hit = {l: n for l, n in blank.items() if n}
        if hit:
            notes.append("The shrinkage seed is one figure per line: it changes every week whose "
                         "weekly Shrinkage % is blank, **across the whole year**, not only the "
                         "weeks chosen here ("
                         + ", ".join(f"{l}: {n} week(s)" for l, n in hit.items())
                         + ") — and it is in-office shrinkage only.")
        still = [l for l, n in blank.items() if not n]
        if still:
            notes.append(f"Every week of {', '.join(still)} has its own Shrinkage % typed, so "
                         "the seed changes nothing in the plan there.")
    aw = apply_weeks(lobs)
    lo = aw["weeks"][0] if start_week is None and aw["weeks"] else start_week
    hi = aw["weeks"][-1] if end_week is None and aw["weeks"] else end_week
    span = (f"{week_words(lo)} through {week_words(hi)} · {weeks_n} week(s)"
            if lo and hi and weeks_n else "no weeks")
    import hashlib
    token = hashlib.sha1(repr((sorted(names), start_week, end_week, bool(shrink), sig))
                         .encode()).hexdigest()[:16]
    return {"title": PREVIEW_TITLE, "note": PREVIEW_NOTE, "frame": frame, "notes": notes,
            "lines": names, "span": span, "can_apply": changes, "token": token,
            "weeks_changed": int(frame["Weeks changed"].sum()) if len(frame) else 0,
            "summary": (f"Applying to **{', '.join(frame['LOB'])}** for {span}: "
                        f"{int(frame['Weeks changed'].sum())} week(s) would change."
                        if changes else
                        "Nothing would change — the plan already holds the measured figure "
                        "for every week chosen." if len(frame) else
                        "No line is chosen — tick the line(s) to calibrate. Applying to several "
                        "lines at once is a choice you make, never the default."
                        if lines is not None and not list(lines) else
                        "No plan week is still ahead, so nothing is chosen — pick a From week "
                        "to change weeks that are already over." if start_week == "" else
                        "Nothing to apply — pick a measured line and a week "
                        "range that holds at least one week."),
            "formats": {c: "{:,.1f}" for c in frame.columns
                        if c not in ("LOB", "Weeks changed", "Weeks selected")} | {
                "AHT change": "{:+,.1f}", "Required FTE change": "{:+,.1f}",
                "Worst Net FTE now": "{:+,.1f}", "Worst Net FTE proposed": "{:+,.1f}",
                "Weeks changed": "{:,.0f}", "Weeks selected": "{:,.0f}"}}


def calibration_view(comb: pd.DataFrame, mapped_lobs, lobs: dict | None = None,
                     period: str = "all") -> dict:
    """Measured AHT and in-office shrink per line, which mapped lines the
    model does not have yet, and which measured lines it does. `period` picks
    each line's last N complete weeks ("all": every complete week loaded)."""
    lobs = lobs if lobs is not None else _S().lobs
    if period not in dict(MEASURE_PERIODS):
        period = "all"
    # COMPLETE weeks only, and each figure as a ratio of TOTALS (audit
    # 2026-12-12, 1.5). It was the plain mean of weekly figures, so a one-day
    # week of 100 calls weighed as much as a full week of 10,000.
    full_all = _drop_partial_weeks(comb)
    full = _period_rows(full_all, period)
    rows = {}

    def num(g, c):
        return pd.to_numeric(g[c], errors="coerce") if c in g else pd.Series(np.nan, index=g.index)

    def span(g, m):
        wk = sorted(g.loc[m, "Week"].astype(str))
        return f"{week_words(wk[0])} – {week_words(wk[-1])}" if wk else "—"

    invalid_a, invalid_s, handle_gaps = {}, {}, {}
    for lob, g in full.groupby("LOB"):
        r = {}
        ans, aht, handle = num(g, "Answered Contacts"), num(g, "Actual AHT (sec)"), num(g, "Handle Sec")
        hrs, aux, shr = num(g, "Staffed Hrs"), num(g, "AUX Hrs"), num(g, "In-Office Shrink %")
        ok, oks = _usable_weeks(g)
        bad_a, bad_s = _invalid_weeks(g)
        if bad_a.any():
            invalid_a[lob] = int(g.loc[bad_a, "Week"].nunique())
        if bad_s.any():
            invalid_s[lob] = int(g.loc[bad_s, "Week"].nunique())
        gap_n = num(g, "Handle Gaps")[ok].sum()
        if pd.notna(gap_n) and gap_n > 0:
            handle_gaps[lob] = int(gap_n)
        n_aht = n_shr = 0
        if ok.any() and ans.notna().any():
            # unrounded handle time when the rollup carried it, else the weekly
            # AHT weighted by ANSWERED contacts (never offered)
            total = handle[ok].sum() if handle.notna().any() else (aht[ok] * ans[ok]).sum()
            r["Measured AHT (sec)"] = float(total / ans[ok].sum())
            r["Answered contacts"] = float(ans[ok].sum())
            n_aht = int(g.loc[ok, "Week"].nunique())
            r["AHT range"] = span(g, ok)
        elif (aht > 0).any() and not ans.notna().any():
            r["Measured AHT (sec)"] = float(aht[aht > 0].mean())   # no counts in this export
            n_aht = int(g.loc[aht > 0, "Week"].nunique())
            r["AHT range"] = span(g, aht > 0)
        if oks.any() and hrs.notna().any():
            total = aux[oks].sum() if aux.notna().any() else (shr[oks] / 100 * hrs[oks]).sum()
            r["Measured In-Office Shrink %"] = float(total / hrs[oks].sum() * 100)
            r["Staffed hours"] = float(hrs[oks].sum())
            n_shr = int(g.loc[oks, "Week"].nunique())
            r["Shrink range"] = span(g, oks)
        elif oks.any() and not hrs.notna().any():
            r["Measured In-Office Shrink %"] = float(shr[oks].mean())
            n_shr = int(g.loc[oks, "Week"].nunique())
            r["Shrink range"] = span(g, oks)
        if r:
            # each figure's OWN evidence: weeks, range, a confidence word
            r["AHT weeks"], r["AHT confidence"] = n_aht, _confidence(n_aht)
            r["Shrink weeks"], r["Shrink confidence"] = n_shr, _confidence(n_shr)
            rows[lob] = r
    cols = [c for c in ("Measured AHT (sec)", "AHT weeks", "AHT range", "AHT confidence",
                        "Answered contacts", "Measured In-Office Shrink %", "Shrink weeks",
                        "Shrink range", "Shrink confidence", "Staffed hours")
            if any(c in r for r in rows.values())]
    meas = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=cols) \
        if rows else pd.DataFrame()
    for c in ("AHT range", "Shrink range"):
        if c in meas:
            meas[c] = meas[c].fillna("—")
    meas = meas.round({"Measured AHT (sec)": 1, "Measured In-Office Shrink %": 1})
    meas.index.name = "LOB"
    left_out = int(len(comb) - len(full_all))
    want = {"last4": 4, "last8": 8, "last13": 13, "last26": 26}.get(period)
    have = full_all.groupby("LOB")["Week"].nunique() if len(full_all) else pd.Series(dtype=int)
    fewer = [l for l in meas.index if want and int(have.get(l, 0)) < want] if len(meas) else []
    thin = [l for l in meas.index if "Measured AHT (sec)" in meas
            and pd.notna(meas.loc[l, "Measured AHT (sec)"])
            and meas.loc[l, "AHT weeks"] < CALIBRATION_MIN_WEEKS] if len(meas) else []
    thin_s = [l for l in meas.index if "Measured In-Office Shrink %" in meas
              and pd.notna(meas.loc[l, "Measured In-Office Shrink %"])
              and meas.loc[l, "Shrink weeks"] < CALIBRATION_MIN_WEEKS] if len(meas) else []
    norms = coverage_norm(comb)
    unsure = [l for l in meas.index if l in norms and not norms[l]["certain"]] \
        if len(meas) else []
    bits = ["Measured over **complete weeks only**: AHT is total handle time ÷ answered "
            "contacts, in-office shrink is AUX time ÷ staffed time."]
    if left_out:
        bits.append(f"{left_out} partial week row(s) are shown above but left out of these "
                    "figures.")
    if fewer:
        bits.append(f"**{dict(MEASURE_PERIODS)[period]}** was asked for, but "
                    + ", ".join(f"{l} has {int(have.get(l, 0))}" for l in fewer)
                    + " — the figures use the weeks there are.")
    if thin:
        bits.append(f"**AHT** rests on fewer than {CALIBRATION_MIN_WEEKS} usable weeks for "
                    + ", ".join(f"{l} ({int(meas.loc[l, 'AHT weeks'])})" for l in thin)
                    + " — treat as a first read, not a settled figure, however much shrinkage "
                      "history there is.")
    if thin_s:
        bits.append(f"**In-office shrink** rests on fewer than {CALIBRATION_MIN_WEEKS} usable "
                    "weeks for "
                    + ", ".join(f"{l} ({int(meas.loc[l, 'Shrink weeks'])})" for l in thin_s) + ".")
    if unsure:
        bits.append("**Coverage uncertain** for "
                    + ", ".join(f"{l} ({norms[l]['why']})" for l in unsure)
                    + " — which weeks count as complete cannot be established reliably.")
    if invalid_a:
        bits.append("**Left out as impossible** — answered contacts with no handle time: "
                    + ", ".join(f"{l} ({n} week(s))" for l, n in invalid_a.items())
                    + ". That is a broken export, not an AHT of zero; check the talk, hold and "
                      "after-call columns.")
    if invalid_s:
        bits.append("**Left out as impossible** — AUX time above staffed time (or negative): "
                    + ", ".join(f"{l} ({n} week(s))" for l, n in invalid_s.items())
                    + ". Check which AUX codes are counted and the staffed-time column.")
    if handle_gaps:
        bits.append("**AHT may be understated** for "
                    + ", ".join(f"{l} ({n} interval(s))" for l, n in handle_gaps.items())
                    + ": those intervals have answered contacts and a blank talk, hold or "
                      "after-call time, which counts as none. If a blank means none in "
                      "your export, the figure is right as it stands.")
    missing = [l for l in mapped_lobs if l not in lobs]
    meas.attrs["thin_aht"] = list(thin)
    return {"meas": meas, "missing": missing, "basis_note": " ".join(bits),
            "period": period, "period_options": list(MEASURE_PERIODS),
            "period_label": MEASURE_PERIOD_LABEL, "period_help": MEASURE_PERIOD_HELP,
            "formats": {"Measured AHT (sec)": "{:,.1f}", "Measured In-Office Shrink %": "{:,.1f}",
                        "AHT weeks": "{:,.0f}", "Shrink weeks": "{:,.0f}",
                        "Staffed hours": "{:,.0f}", "Answered contacts": "{:,.0f}"},
            "thin_aht": thin, "thin_shrink": thin_s, "coverage_uncertain": unsure,
            "shrink_label": APPLY_SHRINK_LABEL, "shrink_help": APPLY_SHRINK_HELP,
            "sample": False,
            "missing_note": (f"These mapped LOBs aren't in the model yet: {', '.join(missing)}"
                             if missing else ""),
            "create_label": f"Create {len(missing)} model LOB(s) from mapping",
            "in_model": [l for l in meas.index if l in lobs],
            "shrink_note": MEASURED_SHRINK_NOTE, "apply_label": APPLY_MEASURED_LABEL}


LINE_NAME_MAX = 60
# Names the apps use for something else: the all-lines view, the budget's
# total column and summary row, the membership table's org column.
LINE_NAMES_RESERVED = ("— Consolidated (all LOBs) —", "Total", "Year avg", "(org)", "(plan)",
                       "All LOBs combined")
LINES_HELP = ("A new line starts blank: no members, no contacts per member, no headcount. "
              "Type its starting headcount in the assumptions. A line with headcount and no "
              "forecast needs nobody, so its people show as staffed and count toward the "
              "headcount budget.")


def line_name_problem(name, lobs: dict | None = None) -> str | None:
    """Why `name` cannot be a new line of business, or None. One rule for
    both apps: not blank, not too long, not a name the apps use for something
    else, and not a line already in the plan (whatever the capitals)."""
    lobs = lobs if lobs is not None else _S().lobs
    n = " ".join(str("" if name is None else name).split())
    if not n:
        return "Type a name for the new line of business — it was blank."
    if len(n) > LINE_NAME_MAX:
        return f"That name is too long — keep it to {LINE_NAME_MAX} characters."
    if n.casefold() in {r.casefold() for r in LINE_NAMES_RESERVED}:
        return f"“{n}” is reserved — the app uses that name itself. Pick another."
    same = next((k for k in lobs if str(k).casefold() == n.casefold()), None)
    if same is not None:
        return f"There is already a line called “{same}”."
    return None


def add_line(name, lobs: dict | None = None) -> tuple[str | None, str]:
    """Add a blank line of business to the working plan. Returns (the name
    as stored, message) or (None, why it was refused). The caller checks the
    session may edit; nothing is published."""
    lobs = lobs if lobs is not None else _S().lobs
    why = line_name_problem(name, lobs)
    if why:
        return None, why
    n = " ".join(str(name).split())
    lobs[n] = make_blank_lob(_S().n_weeks)
    return n, (f"Added **{n}** as a blank line. Type its starting headcount in the "
               "assumptions; it is in your working plan until you publish.")


def basis_switch_view(lobs: dict | None = None, plans: dict | None = None) -> dict:
    """What moving every workload line to Erlang C would change, before it is
    done: {"lines", "frame", "formats", "text"}. Both figures are already in
    each plan, so nothing is estimated. Weeks with no forecast, or a forecast
    and no handle time, are left out of the averages."""
    lobs = lobs if lobs is not None else _S().lobs
    lines = [n for n, d in lobs.items()
             if (d.get("assumptions") or {}).get("req_basis", "workload") != "erlang"]
    rows = []
    for n in lines:
        p = (plans or {}).get(n)
        p = compute_plan(lobs[n]) if p is None else p
        aht = pd.to_numeric(lobs[n]["demand"]["AHT (sec)"], errors="coerce").to_numpy(dtype=float)
        use = (p["Forecast (final)"].to_numpy(dtype=float) > 0) & (aht > 0)
        now, new = (p[c].to_numpy(dtype=float)[use] for c in ("Required FTE", "Erlang Req FTE"))
        st_ = p["Staffed FTE"].to_numpy(dtype=float)[use]
        have = bool(use.any())
        rows.append({"LOB": n, "Required now": float(now.mean()) if have else np.nan,
                     "On Erlang": float(new.mean()) if have else np.nan,
                     "Change": float((new - now).mean()) if have else np.nan,
                     "Weeks short now": int((st_ < now - 0.05).sum()),
                     "Weeks short on Erlang": int((st_ < new - 0.05).sum())})
    f = pd.DataFrame(rows, columns=["LOB", "Required now", "On Erlang", "Change",
                                    "Weeks short now", "Weeks short on Erlang"])
    text = ("Every line staffs on Erlang C." if not lines else
            f"**{len(lines)}** line(s) still staff on **Workload**. Erlang C adds the people a "
            "queue needs to answer on time, so small lines go up most. Figures are the average "
            "Required FTE a week; both it and the weeks short cover the whole plan year. Check each "
            "line's service-level target and open hours after.")
    return {"lines": lines, "frame": f, "text": text,
            "formats": {"Required now": "{:,.1f}", "On Erlang": "{:,.1f}", "Change": "{:+,.1f}"}}


def basis_switch_question(view: dict) -> str:
    """The same preview as plain text, for a yes/no dialog."""
    rows = []
    for r in view["frame"].to_dict("records"):
        rows.append(f"{r['LOB']}: no forecast yet" if pd.isna(r["Change"]) else
                    f"{r['LOB']}: {r['Required now']:,.1f} → {r['On Erlang']:,.1f} FTE "
                    f"({r['Change']:+,.1f}); weeks short {r['Weeks short now']} → "
                    f"{r['Weeks short on Erlang']}")
    return (view["text"].replace("**", "") + "\n\n" + "\n".join(rows)
            + "\n\nSwitch these lines to Erlang C in your working plan?")


def use_erlang(lines=None) -> str:
    """Move lines (default: every workload line) to the Erlang basis in the
    WORKING plan. Nothing is published."""
    done = []
    for n in basis_switch_view()["lines"] if lines is None else lines:
        a = _S().lobs[n]["assumptions"]
        if a.get("req_basis", "workload") != "erlang":
            a["req_basis"] = "erlang"
            done.append(n)
    if not done:
        return "Every line already staffs on Erlang C."
    _purge_assumption_widgets()
    return (f"**{', '.join(done)}** now staff(s) on Erlang C. It is in your working plan "
            "until you publish.").replace("staff(s)", "staffs" if len(done) == 1 else "staff")


def loa_note(lob: dict) -> str:
    """"" unless this line has leave typed in the roster. The team's shrinkage
    includes leave and the LOA column stays blank (user 2026-12-22), so a
    filled column takes the same people out twice."""
    ros = lob.get("roster")
    if ros is None or "LOA" not in ros.columns:
        return ""
    v = pd.to_numeric(ros["LOA"], errors="coerce").fillna(0).to_numpy(dtype=float)
    hit = np.flatnonzero(v > 0)
    if not len(hit):
        return ""
    return (f"**LOA is filled in for {len(hit)} week(s)** (first: the week of "
            f"{week_words(str(ros['Week'].iloc[hit[0]]))}). Shrinkage already includes leave, so "
            f"these people come out twice and Staffed FTE reads up to {v.max():,.1f} too low. "
            "Clear the LOA column, or take leave out of Shrinkage %.")


def remove_line_summary(name, lobs: dict | None = None, plans: dict | None = None) -> str:
    """What goes when a line is removed, for the question both apps ask
    first. Plain text."""
    lobs = lobs if lobs is not None else _S().lobs
    d = lobs.get(name)
    if d is None:
        return f"There is no line called “{name}” in this plan."
    a = d["assumptions"]
    hc = float(a.get("starting_hc", 0) or 0) + float(a.get("starting_hc_pt", 0) or 0)
    try:
        plan = (plans or {}).get(name)
        plan = compute_plan(d) if plan is None else plan
        vol = float(pd.to_numeric(plan["Forecast (final)"], errors="coerce").fillna(0).sum())
    except Exception:                     # noqa: BLE001 — the question still gets asked
        vol = float("nan")
    nh = d.get("nh")
    classes = 0 if nh is None or "Class Start Week" not in nh.columns \
        else int(nh["Class Start Week"].notna().sum())
    try:
        rec = collab.read_hc_budget(_scen(), int(_S().get("plan_year", DEFAULT_PLAN_YEAR))) or {}
        vals = (rec.get("values") or {}).get(name)
        budget = isinstance(vals, list) and any(v is not None for v in vals)
    except Exception:                     # noqa: BLE001
        budget = False
    return (f"Remove “{name}” from your working plan?\n\n"
            f"It has {hc:,.0f} starting headcount, "
            + ("an unknown forecast" if not np.isfinite(vol) else f"{vol:,.0f} forecast contacts for the year")
            + f", {classes} new-hire class(es), and its own weekly inputs, roster and "
            "assumptions. All of that leaves the working plan, and Undo does not bring it "
            "back; undo steps that involved this line are dropped.\n\n"
            "Kept: every published version still has the line (until you publish, the "
            "team sees no change)"
            + (", and its headcount budget figures stay in the budget file."
               if budget else "; it has no headcount budget typed."))


def remove_line(name, lobs: dict | None = None) -> tuple[bool, str]:
    """Take a line of business out of the working plan. Published versions
    keep it; the headcount budget file keeps its figures."""
    lobs = lobs if lobs is not None else _S().lobs
    if name not in lobs:
        return False, f"There is no line called “{name}” in this plan."
    if len(lobs) <= 1:
        return False, "This is the only line in the plan — a plan needs at least one."
    del lobs[name]
    return True, (f"Removed **{name}** from your working plan. Published versions still "
                  "have it until you publish.")


def create_lobs_from_mapping(missing, meas: pd.DataFrame, lobs: dict | None = None) -> str:
    """Add a blank line for each mapped LOB the model lacks, seeded with its
    measured AHT when there is one. Working plan only."""
    lobs = lobs if lobs is not None else _S().lobs
    made = [l for l in missing if l not in lobs]
    for l in made:
        aht = 400.0
        if not meas.empty and "Measured AHT (sec)" in meas and l in meas.index \
                and pd.notna(meas.loc[l, "Measured AHT (sec)"]):
            aht = float(meas.loc[l, "Measured AHT (sec)"])
        lobs[l] = make_blank_lob(_S().n_weeks, aht)
    return (f"Created {len(made)} LOB(s). Enter Members & CPM on the "
            "Capacity Plan page." if made else "")


PREVIEW_STALE = ("Not applied — the plan, the measured data or your selection changed after "
                 "this preview was drawn. The preview has been redrawn: read it again, then "
                 "apply.")


def apply_measured(meas: pd.DataFrame, lobs: dict | None = None, shrink: bool = False,
                   lines=None, start_week=None, end_week=None, token: str | None = None) -> str:
    """Write measured AHT to every week for each measured line the model has;
    with `shrink`, also the measured in-office shrink as the shrinkage SEED
    (never the weekly cells). Shrinkage is OFF unless asked (2026-12-12): the
    figure is in-office only, and as a total it drops PTO and absence and
    understates Required."""
    lobs = lobs if lobs is not None else _S().lobs
    # `token` is the preview the planner was LOOKING at. If the same arguments
    # no longer give that preview, what they approved is not what would be
    # written — refuse, and write nothing.
    if token is not None and calibration_preview(meas, lines, start_week, end_week, shrink,
                                                 lobs)["token"] != token:
        return PREVIEW_STALE
    applied, ranged, n_changed, seeded = [], bool(start_week or end_week), 0, 0
    for lob in [l for l in meas.index if l in lobs and (lines is None or l in lines)]:
        a = lobs[lob]
        mask = _apply_mask(a, start_week, end_week)
        # the SAME test as calibration_preview: a line with no measured AHT is
        # in neither — its shrinkage seed never changes unannounced
        if not mask.any() or "Measured AHT (sec)" not in meas \
                or not measured_aht_ok(meas.loc[lob, "Measured AHT (sec)"]):
            continue
        # float, never int: a whole-number column turns the grid
        # into an integer editor that rejects decimals. Only the weeks
        # asked for: history keeps the AHT it was planned with.
        col = pd.to_numeric(a["demand"]["AHT (sec)"], errors="coerce").astype(float)
        new = round(float(meas.loc[lob, "Measured AHT (sec)"]), 1)
        differs = int((mask & ~(col.notna() & (col.round(1) == new)).to_numpy()).sum())
        seed = (round(float(meas.loc[lob, "Measured In-Office Shrink %"]), 1)
                if shrink and "Measured In-Office Shrink %" in meas
                and measured_shrink_ok(meas.loc[lob, "Measured In-Office Shrink %"]) else None)
        seed_moves = seed is not None and seed != a["assumptions"].get("shrinkage_pct")
        if not differs and not seed_moves:
            continue                    # already there: not a change, not reported as one
        col[mask] = new
        a["demand"]["AHT (sec)"] = col
        if seed_moves:
            a["assumptions"]["shrinkage_pct"] = seed
        n_changed += differs
        applied.append(lob)
        seeded += bool(seed_moves)
    if not applied:
        return ""
    aw = apply_weeks(lobs)
    where = ("every week" if not ranged else
             f"{week_words(start_week or aw['weeks'][0])} through "
             f"{week_words(end_week or aw['weeks'][-1])}")
    where += f" ({n_changed} week(s) changed)" if ranged else ""
    return (f"Applied measured AHT to {where}"
            + (", and in-office shrinkage as the shrinkage seed (blank weeks only),"
               if shrink and seeded else " (shrinkage left as it was)")
            + f" for: {', '.join(applied)}.")


def real_data_view(period: str = MEASURE_PERIOD_DEFAULT) -> dict:
    """The Real Data page from the REMEMBERED locations (no one-off uploads —
    the browser page adds those itself): what is saved, what loaded and what
    the importers said, the plan-vs-actuals table and the calibration. Like
    the page always has, it leaves the weekly rollup in the session
    (`acd_weekly`) so every actuals overlay uses what is shown here.

    `messages` are (tone, text) in page order — error / warning / info / note."""
    saved = load_data_paths()
    _ensure_closures_loaded()
    wd, sat = load_hours_pattern()
    (m_files, m_state), (s_files, s_state) = _feed_source("mapping", saved), \
        _feed_source("acd", saved)
    out = {"title": REAL_DATA_TITLE, "intro": REAL_DATA_INTRO, "status": "ok",
           "source": {"mapping": m_state, "acd": s_state},
           "sample": "sample" in (m_state, s_state),
           "locations": {k: saved.get(k, "") for k, _ in DATA_LOCATION_FIELDS},
           "closures": {"text": _format_closure_lines(load_closures()),
                        "weekday": float(wd), "saturday": float(sat)},
           "columns": column_mapping_view(m_files, s_files),
           "messages": [], "lobs_line": "", "table": None, "calibration": None,
           "quality": None, "apply_weeks": None}
    msgs = out["messages"]

    def report(rep):
        msgs.extend(("error", e) for e in rep.errors)
        msgs.extend(("warning", w) for w in rep.warnings)
        msgs.extend(("note", "ℹ️ " + n) for n in rep.notes)

    map_cfg, s_cfg = resolve_data_path("mapping", saved), resolve_data_path("acd", saved)
    if saved.get("mapping") and not map_cfg:
        msgs.append(("warning", "Remembered mapping location matches no file — share "
                                f"offline or path moved? `{saved['mapping']}`"))
    if not m_files:
        msgs.append(("info", "No skill mapping file found — set its location above "
                             "(columns: Skill_ID, Line_of_Business, Queue_Name)."))
        out["status"] = "no_mapping"
        return out
    if out["sample"]:
        msgs.append(("warning", SAMPLE_DATA_NOTE))
    msgs.append(("note", f"Loaded from remembered location: **{map_cfg[0]}**" if map_cfg
                 else "Auto-loaded the sample **Skill_Mapping.csv** from the app folder."))
    fmaps = load_field_maps()
    msig = _files_sig(m_files)        # the boot load's key: one parse, shared
    mapping, rep = _cached_mapping(msig, json.dumps(fmaps.get("mapping") or {}))
    report(rep)
    if not rep.ok:
        out["status"] = "mapping_error"
        return out
    out["lobs_line"] = "**Lines of business:** " + ", ".join(mapping.lobs)
    if saved.get("acd") and not s_cfg:
        msgs.append(("warning", f"Remembered ACD location matches no file: `{saved['acd']}`"))
    if not s_files:
        _S()["acd_weekly"] = None        # nothing loaded: no stale actuals left behind
        msgs.append(("info", "No ACD export is loaded — set its location to continue."))
        out["status"] = "no_feed"
        return out
    msgs.append(("note", f"Loaded **{len(s_cfg)}** ACD file(s) from remembered location."
                 if s_cfg else "Auto-loaded the sample **split.csv** from the app folder."))
    sdf, r, secs, mb = _cached_feed_raw(
        "acd", _files_sig(s_files), msig, json.dumps(fmaps.get("acd") or {}), mapping,
        json.dumps(fmaps.get("mapping") or {}))
    msgs.append(("note", f"{mb:.0f} MB parsed in {secs:.1f}s — cached until the file changes."))
    report(r)
    sw = None
    if r.ok:
        # Guarded like the loader (audit 2026-10-14): a failure in the toggles
        # or the rollup must not take down the page that fixes a bad file.
        try:
            toggled = apply_acd_toggles(sdf)
            if toggled.empty:
                msgs.append(("warning", "All ACD splits are excluded by the Shrinkage page "
                                        "mapping — nothing to roll up."))
            assume = {lob: d["assumptions"] for lob, d in _S().lobs.items()}
            sw = sx.split_weekly(toggled, assume) if not toggled.empty else None
            msgs.append(("note", ACD_TOGGLES_NOTE))
        except Exception as e:              # noqa: BLE001 — see above
            sw = None
            msgs.append(("error", "The ACD export loaded but could not be rolled up into "
                                  f"weeks ({type(e).__name__}: {str(e)[:200]}). Check the "
                                  "file and its column mapping above."))
    _S()["acd_weekly"] = sw
    if sw is not None:
        _remember_acd_raw(sdf)
    if sw is None or sw.empty:
        msgs.append(("warning", "No rows to show after mapping."))
        out["status"] = "no_rows"
        return out
    out["table"] = plan_vs_actuals(sw)
    if out["table"]["truncated"]:
        msgs.append(("warning", out["table"]["truncated"]))
    out["calibration"] = calibration_view(out["table"]["comb"], mapping.lobs, period=period)
    out["calibration"]["sample"] = out["sample"]
    out["quality"] = data_quality_view(out["table"]["comb"], out["sample"])
    out["apply_weeks"] = apply_weeks()
    return out


def _reference_metrics(scope: str | None = None, only: tuple | None = None) -> dict | None:
    """Headline metrics of the last PUBLISHED version — the baseline for the
    Executive View's Δ chips ("what changed since we last published").

    `scope` is a LOB name to restrict to, or None for the consolidated figure.
    It is part of the CACHE KEY, not just a filter: the Executive View's scope
    selector must not be able to chart one LOB's today against every LOB's
    last publish, and a cache keyed on the file alone would do exactly that
    the moment the selector moved. Recomputed only when the pointer or the
    scope moves; None when nothing is published yet."""
    act = collab.read_active(_scen(), _plan_year())
    if not act:
        return None
    cache = _S().get("_ref_metrics")
    # `only`: the lines an all-lines view adds up (a channel). Part of the key
    # for the same reason the scope is — and so is the day: coverage and weeks
    # short are judged from this week on, so a window left open over a weekend
    # must not compare this week's window with last week's.
    day = _today().isoformat()
    if cache and cache.get("file") == act.get("file") and cache.get("day") == day \
            and cache.get("scope") == scope and cache.get("only") == only:
        return cache
    snap = _cached_snapshot(str(_scen()), act["file"])
    if not snap:
        return None
    try:
        # Through the SHARED migration path — this used to hand-roll its own
        # partial copy (Seasonality only), so every column added since
        # (Members (actual), Attrition (actual), Mentors) was missing here
        # while present everywhere else. `_payload_lobs` is the one path.
        lobs = {l: d for l, d in _payload_lobs(snap).items()
                if (scope is None or l == scope) and (only is None or l in only)}
        if not lobs:            # the scoped LOB did not exist at publish time
            return None
        plans = [compute_plan(v) for v in lobs.values()]
        req = sum(pl["Required FTE"].to_numpy() for pl in plans)
        stf = sum(pl["Staffed FTE"].to_numpy() for pl in plans)
        net = stf - req
        # Forecast volume and the headcount walk get Δ chips too. The MEASURED
        # metrics (actual volume, actual AHT, actual attrition) deliberately do
        # not: a published plan has no actuals to be a baseline for, so a Δ
        # there would be comparing a measurement to a forecast and calling it
        # a change.
        fcst = sum(pl["Forecast (final)"].to_numpy() for pl in plans)
        hc = sum(pl["Production HC"].to_numpy() for pl in plans)
        ahead = outlook_mask(plans[0]["Week"].astype(str).tolist())
        cache = {"file": act["file"], "version": act["version"], "scope": scope,
                 "only": only, "day": day,
                 "avg_req": float(req.mean()), "avg_stf": float(stf.mean()),
                 "coverage": float((net[ahead] >= 0).mean() * 100),
                 "weeks_short": int((net[ahead] < 0).sum()),
                 "fcst_total": float(fcst.sum()), "hc": [float(x) for x in hc]}
    except Exception:   # a malformed old snapshot must never break the page
        cache = None
    _S()["_ref_metrics"] = cache
    return cache


def budget_drift(grain: str, lobs: dict | None = None
                 ) -> tuple[pd.DataFrame, dict] | None:
    """(per-LOB-per-period drift frame, meta) for working plan vs locked budget.

    Δ = working − budget, so a POSITIVE Required FTE drift means the year is
    asking for more people than were budgeted. Returns None when no budget is
    locked, when its snapshot is unreadable, or when the two cannot be lined up
    (different plan year or horizon) — a misaligned comparison is refused, not
    approximated, the same rule scenario compare already follows.

    The budget side is read as it stood when it was published (`as_of`), the
    working side as of today (2026-12-30: 100 people at 1% a week, approved in
    December, read 100 for every past week by August, so a plan running exactly
    to budget looked short of it).

    `lobs` defaults to the working plan, mirroring `budget_table`; passing it
    explicitly is how read-only consumers (and headless checks, which run
    OUTSIDE a script run where `st.session_state` is not the app's) compare
    frames they already hold."""
    ptr = budget_baseline()
    if not ptr:
        return None
    snap = _cached_snapshot(str(_scen()), ptr.get("file", ""))
    if not snap:
        return None
    b_lobs, b_meta = _scenario_frames(snap)
    w_lobs, w_meta = _scenario_frames(None)
    if lobs is not None:
        w_lobs = lobs
        w_meta = {**w_meta, "n_weeks": b_meta["n_weeks"]
                  if all(len(d["demand"]) == b_meta["n_weeks"] for d in lobs.values())
                  else w_meta["n_weeks"]}
    if (b_meta["plan_year"] != w_meta["plan_year"]
            or b_meta["n_weeks"] != w_meta["n_weeks"]):
        return None, {"misaligned": True, "ptr": ptr,
                      "budget": b_meta, "working": w_meta}
    as_of = published_day(snap)
    b_long, b_order, b_peak = _budget_tables(grain, lobs=b_lobs, today=as_of)
    w_long, _, w_peak = _budget_tables(grain, lobs=w_lobs)
    if b_long.empty or w_long.empty:
        return None
    keys = ["LOB", "Period"]
    m = w_long.merge(b_long, on=keys, how="outer", suffixes=(" (plan)", " (budget)"))
    for c in BUDGET_DRIFT_COLS:
        m[f"{c} Δ"] = m[f"{c} (plan)"] - m[f"{c} (budget)"]
    return m, {"misaligned": False, "ptr": ptr, "order": b_order, "as_of": as_of,
               # the all-lines peak does not add up from the lines' own peaks
               "peak": w_peak.reindex(b_order) - b_peak,
               "budget": b_meta, "working": w_meta}


def budget_drift_headline(grain: str = "Monthly", lobs: dict | None = None
                          ) -> dict | None:
    """One-line drift for the Executive View: totals across the year, so the
    landing page can say how far we are from budget without opening Budget."""
    got = budget_drift(grain, lobs=lobs)
    if not got or got[0] is None:
        return None
    m, meta = got
    order = meta["order"]
    per = m.groupby("Period", sort=False)
    return {
        "version": meta["ptr"].get("version"),
        "name": meta["ptr"].get("name", ""),
        "contacts": float(m["Contacts Δ"].sum()),
        "contacts_pct": (float(m["Contacts Δ"].sum())
                         / float(m["Contacts (budget)"].sum()) * 100
                         if float(m["Contacts (budget)"].sum()) else np.nan),
        # FTE is a LEVEL, so the year figure is the mean of period sums — the
        # same aggregation the Budget page's own stat row uses. Summing an
        # average across twelve months would report twelve times the drift.
        "req": float(per["Avg Required FTE (plan)"].sum().reindex(order).mean()
                     - per["Avg Required FTE (budget)"].sum().reindex(order).mean()),
        "stf": float(per["Avg Staffed FTE (plan)"].sum().reindex(order).mean()
                     - per["Avg Staffed FTE (budget)"].sum().reindex(order).mean()),
    }


def budget_assumption_drift(lobs: dict | None = None
                            ) -> tuple[pd.DataFrame, dict] | None:
    """What we PLANNED WITH, budget vs now — the assumptions behind the numbers.

    The output table (contacts, FTE) says the year moved; this says WHY. Both
    read the same locked snapshot: a published version already carries every
    assumption and every weekly driver, so locking a budget captured all of
    this from the start — only the view was missing (user 2026-08-02: "the
    budget will need all the plan assumptions like AHT and shrinkage … my
    manager means locking assumptions of what we planned for").

    Columns: LOB, Assumption, Budget, Now, Δ, Weeks changed. Non-numeric
    assumptions (requirement basis, one-class-at-a-time) carry a blank Δ rather
    than a fabricated 0."""
    ptr = budget_baseline()
    if not ptr:
        return None
    snap = _cached_snapshot(str(_scen()), ptr.get("file", ""))
    if not snap:
        return None
    b_lobs = _payload_lobs(snap)
    w_lobs = _S().lobs if lobs is None else lobs
    rows = []

    def add(lob, name, was, now, weeks=""):
        a, b = _num(was), _num(now)
        rows.append({
            "LOB": lob, "Assumption": name,
            "Budget": _fmt_cell(was), "Now": _fmt_cell(now),
            "Δ": "" if (a is None or b is None) else round(b - a, 3),
            "Weeks changed": weeks,
            "_changed": not _cells_equal(was, now)})

    # Plan-level drivers first — they are org-wide, so repeating them per LOB
    # would read as six independent decisions.
    for key, label in (("members_start", "Members — start"),
                       ("members_end", "Members — year-end"),
                       ("n_weeks", "Planning horizon (weeks)")):
        add("(plan)", label, snap.get(key), _serialize_plan_scalar(key))

    for lob in sorted(set(b_lobs) | set(w_lobs)):
        if lob not in b_lobs:
            add(lob, "Line of business", "", "added since the budget")
            continue
        if lob not in w_lobs:
            add(lob, "Line of business", "in the budget", "removed")
            continue
        ba, wa = b_lobs[lob]["assumptions"], w_lobs[lob]["assumptions"]
        for k in ASSUMPTION_LABELS:
            if k in ("members_start", "members_end"):
                continue                       # plan-level, already above
            if k not in ba and k not in wa:
                continue
            add(lob, ASSUMPTION_LABELS[k], ba.get(k), wa.get(k))
        for frame, col in BUDGET_DRIVER_COLS:
            bf, wf = b_lobs[lob][frame], w_lobs[lob][frame]
            if col not in bf.columns or col not in wf.columns:
                continue
            if col == "Seasonality":          # the curve each plan USES
                bs, ws = effective_seasonality(bf, ba), effective_seasonality(wf, wa)
            else:
                bs = pd.to_numeric(bf[col], errors="coerce")
                ws = pd.to_numeric(wf[col], errors="coerce")
            moved = ("" if len(bs) != len(ws)
                     else int((~np.isclose(bs.to_numpy(dtype=float),
                                           ws.to_numpy(dtype=float),
                                           equal_nan=True)).sum()))
            add(lob, f"{col} (weekly avg)", bs.mean(), ws.mean(), moved)

    frame = pd.DataFrame(rows)
    return frame, {"ptr": ptr}


# Both caches key on FILENAME ALONE, with no mtime and no invalidation, and
# that is correct rather than sloppy: a published `vNNNN` snapshot is IMMUTABLE
# by design — restoring one republishes it under a NEW name rather than
# rewriting it. So the diff between two versions is a pure function of two
# filenames and can be cached for the life of the process.
#
# Measured before adding these (25 versions, 6 LOBs, 52 weeks): 1.9 s to build
# the page, on EVERY rerun — every filter click, every widget touch — because
# 24 pairs x 2 sides x 6 LOBs x 3 frames is 864 read_json calls. The row count
# was irrelevant (449 rows); parsing is the whole cost. On the network share
# the file reads dominate instead, which is why the raw JSON is cached
# separately from the diff: consecutive pairs share a file, so each snapshot
# would otherwise be READ twice per build.
@_cache("data", max_entries=256)
def _cached_version_diff(scen_dir: str, older_file: str, newer_file: str) -> list[dict]:
    a = _cached_snapshot(scen_dir, older_file)
    b = _cached_snapshot(scen_dir, newer_file)
    if a is None or b is None:
        return []
    return diff_payloads(a, b)


def _log_pairs(log: list[dict], limit: int) -> list[tuple[dict, dict]]:
    """(version, the version it REPLACED) for the newest `limit` versions —
    by the lineage each publish records (`collab.predecessor`), not by
    assuming the next lower number: version numbers are shared across plan
    years and a number can belong to a publish that never completed."""
    walk = log[:limit]
    out = []
    for i, newer in enumerate(walk[:-1] if len(walk) > 1 else []):
        older = collab.predecessor(_scen(), newer)
        if older is not None:
            out.append((newer, older))
    return out


def _changelog_rows(log: list[dict], limit: int) -> tuple[pd.DataFrame, int]:
    """Full history: every consecutive pair of published versions, newest first.

    Returns the flat audit frame plus the number of versions actually walked,
    so the caller can say what it covered rather than implying "everything"."""
    walk = log[:limit]                       # changelog() is already newest-first
    rows = []
    for newer, older in _log_pairs(log, limit):
        try:
            diffs = _cached_version_diff(str(_scen()), older["_file"],
                                         newer["_file"])
        except Exception as e:               # one unreadable old snapshot must
            diffs = [{"LOB": "(plan)", "Area": "Plan",   # never blank the page
                      "Field": "could not compare", "Week": "",
                      "Was": f"v{older['version']}", "Now": str(e)[:80]}]
        head = {"Version": f"v{newer['version']}",
                "When": _when(newer.get("published_at", "")),
                "Who": newer.get("author", ""),
                "Why": newer.get("note", "") or "(no note)"}
        if not diffs:
            rows.append({**head, "LOB": "", "Area": "", "Field": "(no field changes)",
                         "Week": "", "Was": "", "Now": ""})
        for d in diffs:
            rows.append({**head, **d})
    cols = ["Version", "When", "Who", "Why"] + DIFF_COLS
    return pd.DataFrame(rows, columns=cols), len(walk)


# ----------------------------------------------------------------------
# Revision impact — what a change did to the STAFFING POSITION.
# The change log says a planner raised AHT from 400 to 420. In a weekly review
# the next question is whether that moved the first short week, deepened a gap
# or added short weeks (external review 2026-12-10). Both sides are recomputed
# by the one engine, so a difference is a change in the plan and nothing else.
# Deliberately NOT an attribution of FTE to drivers: with several inputs
# changed at once that split is arbitrary.
# ----------------------------------------------------------------------
# What the Erlang figure IS, said wherever a planner reads it (external review
# 2026-12-10): the week's volume is spread evenly over the open hours, so two
# queues with the same weekly volume get the same answer even if one has a
# Monday-morning peak. Fine for long-range planning; not an interval answer
# to "can we hit the SL target on Monday at 9".
ERLANG_ESTIMATE_NOTE = ("A weekly Erlang estimate using average open-hour demand: the week's "
                        "contacts are spread evenly over the open hours, so peaks within a "
                        "day or week are not modelled.")

IMPACT_EPS = 0.05                 # FTE: a smaller weekly difference is rounding
ALL_LINES = "All LOBs combined"
IMPACT_COLS = ["Line of business", "First short week — was", "First short week — now",
               "Worst Net FTE — was", "Worst Net FTE — now",
               "Weeks short — was", "Weeks short — now", "What moved"]
IMPACT_FORMATS = {"Worst Net FTE — was": "{:+.1f}", "Worst Net FTE — now": "{:+.1f}",
                  "Weeks short — was": "{:.0f}", "Weeks short — now": "{:.0f}"}
IMPACT_NONE = "none"              # no short week in the year
IMPACT_CAPTION = ("For each line whose Net FTE moved: the first week it runs short, its worst "
                  "week and how many weeks are short — before and after, counted over the "
                  "whole plan year (the Executive View counts from this week on). Both sides are "
                  "recomputed by the same engine with today's closures and calendar.")


def lobs_position(lobs: dict) -> dict:
    """{line: {"weeks": [...], "net": array}} for parsed LOBs, plus ALL_LINES
    (the weekly sum) when there is more than one line on one calendar."""
    out = {}
    for name, d in lobs.items():
        pl = compute_plan(d)
        out[name] = {"weeks": pl["Week"].astype(str).tolist(),
                     "net": pl["Net FTE"].to_numpy(dtype=float).copy()}
    if len(out) > 1 and len({tuple(v["weeks"]) for v in out.values()}) == 1:
        first = next(iter(out.values()))
        out[ALL_LINES] = {"weeks": list(first["weeks"]),
                          "net": np.sum([v["net"] for v in out.values()], axis=0)}
    return out


def _closures_key() -> str:
    if not _live():
        return ""
    return json.dumps(_S().get("closures"), sort_keys=True, default=str)


@_cache("data", max_entries=128)
def _cached_position(scen_dir: str, fname: str, day: str, closures: str):
    """A published version's position. The file is immutable, but the plan
    computed from it is not: closures are team config and an elapsed week with
    no recorded attrition counts 0 — so the day and the closures are in the key."""
    snap = _cached_snapshot(scen_dir, fname)
    if snap is None:
        raise _SnapshotUnreadable(fname)
    return lobs_position(_payload_lobs(snap))


def version_position(fname: str):
    try:
        return _cached_position(str(_scen()), fname, _today().isoformat(), _closures_key())
    except _SnapshotUnreadable:
        return None


def _position_facts(p: dict | None) -> dict | None:
    if p is None or not len(p["net"]):
        return None
    net, weeks = p["net"], p["weeks"]
    short = np.flatnonzero(net < 0)
    # THE worst week is the EARLIEST week within IMPACT_EPS of the lowest Net
    # FTE. Exact argmin let float noise pick between weeks that are tied as far
    # as anyone can read them, so the "worst week" could appear to move when
    # nothing had; the earliest is also the one a planner must act on first.
    wi = int(np.flatnonzero(net <= float(np.min(net)) + IMPACT_EPS)[0])
    return {"first_i": int(short[0]) if len(short) else None,
            "first": weeks[int(short[0])] if len(short) else None,
            # the SIZE is the true minimum; only the DATE uses the tolerance
            "worst": float(np.min(net)), "worst_week": weeks[wi], "short": int(len(short))}


def _impact_words(a: dict | None, b: dict | None, same_weeks: bool, moved: float) -> str:
    if a is None:
        return "new line in this plan"
    if b is None:
        return "line removed from the plan"
    bits = []
    if a["first"] != b["first"]:
        if a["first"] is None:
            bits.append(f"now runs short, from the week of {week_words(b['first'])}")
        elif b["first"] is None:
            bits.append(f"no longer runs short (was short from {week_words(a['first'])})")
        else:
            n = b["first_i"] - a["first_i"]
            how = (f"moved up {-n} week(s)" if n < 0 else f"moved back {n} week(s)") \
                if same_weeks and n else "moved"
            bits.append(f"first short week {how} ({week_words(a['first'])} → "
                        f"{week_words(b['first'])})")
    # The worst week is a SIZE and a DATE, judged separately (technical audit
    # 2026-12-11, finding 7): -8 in January becoming -8 in March read as
    # "worst week unchanged" because only the size was compared.
    deeper = abs(a["worst"] - b["worst"]) >= IMPACT_EPS
    shifted = a["worst_week"] != b["worst_week"]
    name = "worst week" if min(a["worst"], b["worst"]) < 0 else "thinnest week"
    if deeper and shifted:
        bits.append(f"{name} {a['worst']:+.1f} → {b['worst']:+.1f} FTE and moved "
                    f"(week of {week_words(a['worst_week'])} → "
                    f"{week_words(b['worst_week'])})")
    elif deeper:
        bits.append(f"{name} {a['worst']:+.1f} → {b['worst']:+.1f} FTE "
                    f"(week of {week_words(b['worst_week'])})")
    elif shifted:
        bits.append(f"{name} moved from the week of {week_words(a['worst_week'])} to "
                    f"{week_words(b['worst_week'])} (still {b['worst']:+.1f} FTE)")
    if a["short"] != b["short"]:
        bits.append(f"weeks short {a['short']} → {b['short']}")
    if not bits:
        return (f"Net FTE moved by up to {moved:.1f} in a week; first short week, worst "
                "week and weeks short unchanged")
    return "; ".join(bits)


def revision_impact(before: dict | None, after: dict | None) -> dict:
    """Compare two positions (`lobs_position`). Returns
    {"frame", "formats", "headline", "affected": [lines], "caption"}; the frame
    holds only lines whose Net FTE moved. A side that could not be read gives
    an empty frame and says so — never a fabricated "no change"."""
    empty = pd.DataFrame(columns=IMPACT_COLS)
    if before is None or after is None:
        return {"frame": empty, "formats": IMPACT_FORMATS, "affected": [],
                "caption": IMPACT_CAPTION,
                "headline": "Staffing impact not available — a version could not be read."}
    rows, scored = [], []
    for line in list(after) + [l for l in before if l not in after]:
        pa, pb = before.get(line), after.get(line)
        same = pa is not None and pb is not None and pa["weeks"] == pb["weeks"]
        moved = float(np.max(np.abs(pb["net"] - pa["net"]))) if same and len(pa["net"]) else 0.0
        if same and moved < IMPACT_EPS:
            continue
        a, b = _position_facts(pa), _position_facts(pb)
        words = _impact_words(a, b, same, moved)
        rows.append({
            "Line of business": line,
            "First short week — was": "" if a is None else (week_words(a["first"]) if a["first"] else IMPACT_NONE),
            "First short week — now": "" if b is None else (week_words(b["first"]) if b["first"] else IMPACT_NONE),
            "Worst Net FTE — was": np.nan if a is None else a["worst"],
            "Worst Net FTE — now": np.nan if b is None else b["worst"],
            "Weeks short — was": np.nan if a is None else float(a["short"]),
            "Weeks short — now": np.nan if b is None else float(b["short"]),
            "What moved": words})
        # Which line leads the headline: a changed first short week outranks a
        # deeper worst week, which outranks a week-count change.
        if a is not None and b is not None:
            fa = a["first_i"] if a["first_i"] is not None else len(pb["net"])
            fb = b["first_i"] if b["first_i"] is not None else len(pb["net"])
            scored.append((abs(fa - fb), abs(a["worst"] - b["worst"]), moved, line, words))
        else:
            scored.append((0, 0.0, 0.0, line, words))
    frame = pd.DataFrame(rows, columns=IMPACT_COLS)
    lines = [r["Line of business"] for r in rows if r["Line of business"] != ALL_LINES]
    if not rows:
        headline = "No change to the staffing position."
    else:
        own = [x for x in scored if x[3] != ALL_LINES] or scored
        top = max(own, key=lambda x: x[:3])
        rest = len(lines) - 1
        headline = (f"**{top[3]}**: {top[4]}"
                    + (f" · {rest} other line(s) affected" if rest > 0 else ""))
    return {"frame": frame, "formats": IMPACT_FORMATS, "affected": lines,
            "headline": headline, "caption": IMPACT_CAPTION}


CHANGELOG_INTRO = ("**Who** and **when** are stamped on each version. **What** is a "
                   "field-by-field diff of consecutive versions. **Why** is the note the "
                   "planner wrote at publish — the one part no system can work out for itself.")


def working_impact() -> dict | None:
    """This session's plan against the year's published version: what the
    UNPUBLISHED changes do to the staffing position. None when nothing is
    published; `changes` = 0 when the session matches it."""
    act = collab.read_active(_scen(), _plan_year())
    if not act:
        return None
    snap = _cached_snapshot(str(_scen()), act["file"])
    if snap is None:
        return None
    try:
        changes = len(diff_payloads(snap, _serialize_lobs()))
    except Exception:
        return None
    out = {"against": f"v{act['version']}", "changes": changes}
    if not changes:
        return {**out, **revision_impact({}, {}),
                "headline": f"This plan matches published v{act['version']}."}
    imp = revision_impact(version_position(act["file"]), lobs_position(_S().lobs))
    return {**out, **imp,
            "headline": (f"Unpublished — {changes:,} field(s) differ from published "
                         f"v{act['version']}. {imp['headline']}")}


def changelog_view(lobs=None, areas=None, limit: int = CHANGELOG_MAX_VERSIONS) -> dict:
    """The Change log page as data — both apps draw this dict.

    status "none" / "one": nothing to compare yet (`message` says why).
    Otherwise: `frame` (every field change, newest version first, filtered by
    `lobs` / `areas`), `revisions` (one entry per published version that has a
    predecessor in the walk: who, when, why, how many fields, and its staffing
    impact), `working` (unpublished changes), the filter options and the CSV."""
    yr = _plan_year()
    log = collab.changelog(_scen(), yr)
    inc = collab.incomplete_publications(_scen(), yr)
    out = {"year": yr, "title": f"Change log — {yr}", "log": log, "status": "ok",
           "message": "", "intro": CHANGELOG_INTRO, "working": working_impact(),
           # A publish that saved its snapshot but could not move the year's
           # pointer: never the team plan, so not a version in this log.
           "incomplete_note": (
               "Not in this log: " + ", ".join(
                   f"v{j['version']} ({j.get('author', '?')}, "
                   f"{_when(j.get('published_at', ''))}, file “{j.get('_file', '')}”)"
                   for j in inc)
               + " — saved to the share but the publish did not complete, so it "
                 "never became the team plan. The file is kept and nothing was "
                 "compared against it.") if inc else ""}
    if not log:
        return {**out, "status": "none",
                "message": (f"No {yr} versions published yet — the log starts at the first "
                            "publish." + (" " + out["incomplete_note"]
                                          if out["incomplete_note"] else ""))}
    if len(log) < 2:
        return {**out, "status": "one",
                "message": (f"Only one {yr} version so far (v{log[0]['version']} by "
                            f"{log[0].get('author', '')}). A comparison needs two — the log "
                            "fills in from the next publish."
                            + (" " + out["incomplete_note"] if out["incomplete_note"] else ""))}
    frame, walked = _changelog_rows(log, limit)
    real = frame[frame["Field"] != "(no field changes)"]
    counts = real.groupby("Version").size().to_dict()
    revisions = []
    for newer, older in _log_pairs(log, limit):
        imp = revision_impact(version_position(older["_file"]), version_position(newer["_file"]))
        v = f"v{newer['version']}"
        revisions.append({
            "version": v, "from": f"v{older['version']}", "file": newer["_file"],
            "when": _when(newer.get("published_at", "")), "who": newer.get("author", ""),
            "why": newer.get("note", "") or "(no note)", "name": newer.get("name", ""),
            "changes": int(counts.get(v, 0)), **imp})
    frame = frame.assign(Field=frame["Field"].map(display_label))
    shown = frame
    if lobs:
        shown = shown[shown["LOB"].isin(list(lobs))]
    if areas:
        shown = shown[shown["Area"].isin(list(areas))]
    return {**out, "frame": shown.reset_index(drop=True), "walked": walked,
            "cap_note": " ".join(x for x in (
                (f"Showing the newest {walked} of {len(log)} published {yr} versions. "
                 "Older ones are still on disk and still loadable from Version history."
                 if len(log) > walked else ""), out["incomplete_note"]) if x),
            "table_note": f"{len(shown):,} row(s) across {walked} version(s).",
            "lob_options": sorted(x for x in frame["LOB"].unique() if x),
            "area_options": sorted(x for x in frame["Area"].unique() if x),
            "revisions": revisions,
            "version_labels": {f"v{j['version']} · {j.get('name', '')} · {j.get('author', '')}":
                               j["_file"] for j in log},
            "export": (f"change-log-{yr}.csv", shown.reset_index(drop=True))}


def version_compare(file_a: str, file_b: str) -> dict:
    """Any two published versions of the year (order does not matter): the
    field changes and the staffing impact from the older to the newer."""
    log = {j["_file"]: j for j in collab.changelog(_scen(), _plan_year())}
    ja, jb = log.get(file_a), log.get(file_b)
    empty = pd.DataFrame(columns=DIFF_COLS)
    if ja is None or jb is None or file_a == file_b:
        return {"ok": False, "caption": "Pick two different versions.", "frame": empty,
                "impact": None}
    lo, hi = sorted((ja, jb), key=lambda j: j["version"])
    pair = _cached_version_diff(str(_scen()), lo["_file"], hi["_file"])
    if not pair and _cached_snapshot(str(_scen()), lo["_file"]) is None:
        return {"ok": False, "caption": "One of those snapshots could not be read.",
                "frame": empty, "impact": None}
    d = pd.DataFrame(pair, columns=DIFF_COLS)
    d["Field"] = d["Field"].map(display_label)
    return {"ok": True, "frame": d,
            "caption": (f"v{lo['version']} → v{hi['version']} · {len(d):,} field change(s)"
                        + ("" if len(d) else " — no field-level differences between those two.")),
            "impact": revision_impact(version_position(lo["_file"]),
                                      version_position(hi["_file"]))}


def _switch_year_plan(year: int) -> None:
    """Move this session to another plan year.

    Nothing is at risk: drafts are per-year, so the year you leave keeps its own
    auto-saved draft and offers to resume it when you come back.

    The lock token is NOT dropped. Tokens are stored per year
    (`lock_token_<year>`) precisely so this session can hold 2026 and 2027 at
    once — dropping a single shared token on every switch meant returning to a
    year you had locked left you tokenless, `owns_lock` failed, and the app
    announced that you had been "taken over by" yourself (reported 2026-07-29)."""
    _S().plan_year = int(year)
    _purge_assumption_widgets()
    _S().pop("_draft_pending", None)
    if not _load_active_into_session():
        # Nothing published for that year yet — a fresh rollover, typically.
        # It used to KEEP the frames on screen and call them that year's
        # working plan. They are not: after "roll into 2027, close, reopen",
        # switching to 2027 left 2026's WEEK LABELS in the grid under a 2027
        # heading (field report 2026-08-10 — "the dates on the weekly inputs
        # are not changing to reflect 2027"). Worse than confusing: typing
        # into that grid and publishing would have stored a 2027 plan whose
        # weeks say 2026.
        #
        # The year's real working plan is its DRAFT, so load it outright
        # rather than showing the wrong year and hoping the planner notices a
        # Resume banner. Nothing is lost either way — the draft is the same
        # file the banner would have offered.
        _S().loaded_version = None
        # Same two-file choice as the boot's offer (newer wins, the other is
        # kept as a what-if) — this loader used to take the parked copy
        # outright, the bug `_select_draft` exists to close.
        _sel = _select_draft(None, drop_published=False)
        d = _sel[1] if _sel else None
        if (d and payload_damage(d.get("payload"), strict=False) is None
                and int(d["payload"].get("plan_year", 0) or 0) == int(year)):
            _apply_payload(d["payload"])
            _S().loaded_version = d.get("base_version")
            _S().pop("_draft_blob", None)   # re-arm the autosave
            return
        # No draft either: the year genuinely has nothing. Give it its own
        # blank scaffold rather than another year's numbers.
        init_state(WEEKS_PER_YEAR)        # a new year is always a full year
        _S().plan_year = int(year)
        return
    # A year WITH a published version may still hold unpublished work on top
    # of it — offer that the way boot does (field report 2026-07-30: someone
    # who added classes, rolled over and came back found the year apparently
    # empty with no hint the work still existed).
    _startup_draft_check()


def init_state(n_weeks: int):
    _S().plan_year = plan_year()   # keep year across horizon changes
    _S().n_weeks = n_weeks
    _S()["_safe_payload"] = None
    _mark_safe()                               # a fresh scaffold: nothing typed yet
    # A blank plan carries nothing recorded or forecast by month from the
    # plan it replaces (a year switch to an unstarted year lands here).
    _S()[MEMBERS_MONTHLY_KEY] = None
    _S()["members_actual"] = None
    mapped = _mapped_blank_lobs(n_weeks)
    if mapped:
        # Real mapped LOBs, blank for the planner to fill with CPM per LOB.
        _S().lobs = mapped
        _S().members_start = 0.0
        _S().members_end = 0.0
    else:
        # No mapping file present — fall back to the demo LOBs.
        _S().lobs = {
            "Customer Support": make_lob(n_weeks, 7, 380_000, 2.10, 430, 89.0),
            "Lending": make_lob(n_weeks, 11, 150_000, 0.42, 540, 19.0),
            "Digital Support": make_lob(n_weeks, 13, 210_000, 0.77, 370, 29.0),
        }
        # demo: CS hiring pipeline starts EMPTY so attrition erosion is not
        # silently backfilled — the Hiring Advisor recommends the fix live.
        _S().lobs["Customer Support"]["nh"] = (
            _S().lobs["Customer Support"]["nh"].iloc[0:0])
        # One org-wide member base shared by every LOB (only CPM differs).
        _S().members_start = 380_000.0
        _S().members_end = 387_600.0


# ----------------------------------------------------------------------
# Grid and assumption EDIT RULES — shared by both front ends (2026-11-25).
#
# Which columns carry forward, which are read-only, what a cell may hold and
# what each assumption's range is used to live only in the Streamlit page's
# widget arguments. The desktop editor needs the same answers, and two copies
# would drift — so they are stated once here. The Streamlit page passes the
# fill lists straight to `forward_fill_step`; `mentor_capacity_check` and
# `desktop_edit_check` both assert against THESE.
# ----------------------------------------------------------------------
# Step change vs bounded event: an assumption held until
# revised FILLS forward; a per-week fact does not. Seasonality, Transfers,
# Mentors, NH Lab HC and PT Hires are deliberately absent.
DEMAND_FILL_COLS = ("CPM", "AHT (sec)", "Shrinkage %")
ROSTER_FILL_COLS = ("LOA", "Supervisors", "Leads/Project")
GRID_FILL_COLS = {"demand": DEMAND_FILL_COLS, "roster": ROSTER_FILL_COLS, "nh": ()}

# Never typed into: Week is the row's identity; Members is the org-wide (or
# own-base) spread written by apply_global_members.
GRID_READONLY_COLS = {"demand": ("Week", "Members", SEAS_GEN_COL), "roster": ("Week",), "nh": ()}

# (min, max) a cell may hold; None = unbounded. Same bounds the Streamlit
# column configs enforce.
#
# Nothing a planner types as DEMAND or as a HEADCOUNT can be negative
# (technical audit 2026-12-11, finding 3). AHT, CPM and Fcst Override had no
# floor, and the arithmetic takes them at face value: AHT -400 on 10,000
# contacts is Required FTE -50.5, which shows an unstaffed line as 50.5 FTE
# OVER. The same for LOA, Mentors, NH Lab HC and the support counts. A
# negative is refused at entry and named (it is never turned positive — that
# rule is for recorded departures only, where the sign is a known workbook
# habit). ZERO stays valid everywhere: a closed week is Fcst Override 0, and
# a line not yet set up has AHT 0. Transfers and PT Hires are signed moves
# and have no floor.
GRID_LIMITS = {
    "demand": {"Seasonality": (0.0, None), "Members (actual)": (0.0, None),
               "Shrinkage %": (0.0, 99.0), "CPM": (0.0, None),
               "AHT (sec)": (0.0, None), "Fcst Override": (0.0, None)},
    "roster": {"LOA": (0.0, None), "Mentors": (0.0, None), "NH Lab HC": (0.0, None),
               "Supervisors": (0.0, None), "Leads/Project": (0.0, None)},
    "nh": {"Class Size": (0.0, None), CLASS_REVISED_COL: (0.0, None),
           "Training Wks": (0.0, None),
           "Coaching Wks": (0.0, None), "Training Attr %": (0.0, 100.0),
           "Coaching Attr %": (0.0, 100.0), "Actual Grads": (0.0, None)},
}

_BLANK_CELLS = frozenset({"", "—", "-", "nan", "none", "null"})

# Recorded departures are a COUNT of leavers: a figure typed with a minus
# sign (the way a workbook often carries it) is stored as its size, so -2 is
# 2 leavers and can never add people back into the walk (user 2026-12-10).
GRID_ABS_COLS = {"roster": ("Attrition (actual)", "PT Attrition (actual)")}


def abs_step(frame: pd.DataFrame, kind: str = "roster") -> bool:
    """Turn negative entries in `GRID_ABS_COLS[kind]` positive, in place.
    True when a cell changed (the Streamlit page redraws so the grid shows
    the stored figure). Blanks stay blank."""
    changed = False
    for col in GRID_ABS_COLS.get(kind, ()):
        if col not in frame.columns:
            continue
        vals = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float).copy()
        neg = vals < 0
        if neg.any():
            vals[neg] = -vals[neg]
            frame[col] = vals
            changed = True
    return changed


def _limit_words(lo, hi) -> str:
    if lo is not None and hi is not None:
        return f"must be between {lo:g} and {hi:g}"
    return f"must be {lo:g} or more" if lo is not None else f"must be {hi:g} or less"


def reject_step(prev: pd.DataFrame, edited: pd.DataFrame, kind: str) -> list:
    """The Streamlit grids' half of the entry rule (the desktop's is
    `parse_grid_value`): any cell of `edited` outside `GRID_LIMITS[kind]`
    that was NOT already that value in `prev` is put back to what `prev`
    held, in place. Returns [(row, column, value, why)] for what was put
    back, in `apply_grid_edits`' shape, so `rejection_notice` words both.

    The grids set NO `min_value` (audit 2026-12-22): with one, the browser's
    cell editor drops a typed minus sign, so -300 arrived as 300 and was kept.
    This rule is therefore the only one, for typing and pasting alike. A value that was
    already out of range before this edit is left alone — existing plans are
    never rewritten here; `plan_input_problems` reports them."""
    out = []
    if len(prev) > len(edited):
        return out                 # rows were deleted: positions no longer line up
    for col, (lo, hi) in GRID_LIMITS.get(kind, {}).items():
        if col not in edited.columns or col not in prev.columns:
            continue
        new = pd.to_numeric(edited[col], errors="coerce").to_numpy(dtype=float).copy()
        old = pd.to_numeric(prev[col], errors="coerce").to_numpy(dtype=float)
        if len(old) < len(new):    # rows typed at the bottom (new classes) held nothing
            old = np.concatenate([old, np.full(len(new) - len(old), np.nan)])
        bad = np.zeros(len(new), dtype=bool)
        if lo is not None:
            bad |= new < lo
        if hi is not None:
            bad |= new > hi
        bad &= ~((new == old) | (np.isnan(new) & np.isnan(old)))
        if not bad.any():
            continue
        why = _limit_words(lo, hi)
        for i in np.flatnonzero(bad):
            out.append((int(i), col, float(new[i]), why))
        new[bad] = old[bad]
        edited[col] = new
    return out


def fill_summary(kind: str, prev: pd.DataFrame, edited: pd.DataFrame) -> str:
    """How far this edit's carry-forward columns will run, for the browser
    grids (call it BEFORE `forward_fill_step`). Streamlit does not report a
    pasted cell that matches what was there, so a pasted 420, 400, 400 over
    400s arrives as one edit and 420 runs to year-end. That cannot be told
    apart from typing 420 — so how far it ran is always said."""
    if len(prev) != len(edited):
        return ""
    touched = {}
    for col in GRID_FILL_COLS.get(kind, ()):
        if col in edited.columns and col in prev.columns:
            o = pd.to_numeric(prev[col], errors="coerce").to_numpy(dtype=float)
            v = pd.to_numeric(edited[col], errors="coerce").to_numpy(dtype=float)
            rows = np.flatnonzero(~np.isclose(o, v, equal_nan=True))
            if len(rows):
                touched[col] = rows.tolist()
    text = _edit_summary(kind, prev, edited, touched)
    return (text + ". If you pasted a column, check the weeks after it: a pasted figure "
            "equal to the old one is not seen as an edit.") if text else ""


def rejection_notice(rejected: list, weeks=None, limit: int = 6) -> str:
    """One sentence naming the cells that were NOT entered — which column,
    which week, what was typed, and the rule — for a typed cell or a pasted
    block alike. Both apps show this text. "" when nothing was rejected."""
    if not rejected:
        return ""
    weeks = [str(w) for w in weeks] if weeks is not None else []

    def _cell(row, col, value, why):
        where = (f" for the week of {week_words(weeks[row])}"
                 if 0 <= int(row) < len(weeks) else f" in row {int(row) + 1}")
        shown = f"{value:g}" if isinstance(value, float) else str(value)
        rule = why.replace("below ", "must be ").replace("above ", "must be at most ")
        if why.startswith("below "):
            rule += " or more"
        return f"**{display_label(col)}**{where} (“{shown}” — {rule})"
    bits = [_cell(*r) for r in rejected[:limit]]
    more = len(rejected) - len(bits)
    return (f"Not entered — {len(rejected)} cell(s): " + "; ".join(bits)
            + (f"; and {more} more" if more > 0 else "")
            + ". Everything else you typed or pasted was kept.")


# --------------------------------------------------------------- candidates
# A file's OUTER JSON can be valid while a table inside it is not (independent
# verification 2026-12-11: restoring such a version published it, moved the
# team's pointer to it, and only then failed to load it). Anything about to be
# published, restored or loaded over the working plan is read HERE first, on a
# detached copy.
_FRAME_WORDS = {"demand": "weekly inputs", "roster": "roster", "nh": "new-hire classes"}
_REQUIRED_COLS = {"demand": ("Week", "Members", "CPM", "AHT (sec)"), "roster": ("Week",)}


def payload_damage(payload, compute: bool = True, strict: bool = True) -> str | None:
    """Why `payload` cannot be used as a plan — naming the line and the table
    — or None when it parses, migrates, lines up and computes. Works on a
    deep copy: neither the payload nor the session is touched.

    `strict` (the default) is the bar for a NEW team version: Publish and
    Restore. `strict=False` is the bar for READING one that already exists —
    only what would actually stop it loading or computing — so an old version
    with an untidy label is never hidden from history or called damaged."""
    try:
        p = json.loads(json.dumps(payload, default=str))
    except Exception:                       # noqa: BLE001
        return "it is not a readable plan file"
    if not isinstance(p, dict):
        return "it is not a plan file"
    raw_lobs = p.get("lobs")
    if not isinstance(raw_lobs, dict) or not raw_lobs:
        return "it holds no lines of business"
    try:
        if int(p.get("n_weeks")) <= 0:
            raise ValueError
    except (TypeError, ValueError):
        return "its number of weeks is missing"
    for name, d in raw_lobs.items():
        if not isinstance(d, dict):
            return f"the entry for {name} is not a plan"
        for kind, word in _FRAME_WORDS.items():
            raw = d.get(kind)
            if not isinstance(raw, str):
                return f"the {word} table for {name} is missing"
            try:
                df = pd.read_json(StringIO(raw), orient="split")
            except Exception:               # noqa: BLE001
                return f"the {word} table for {name} is damaged (it cannot be read as a table)"
            lost = [c for c in _REQUIRED_COLS.get(kind, ()) if c not in df.columns]
            if lost and strict:
                return (f"the {word} table for {name} is missing its "
                        + ", ".join(lost) + " column" + ("s" if len(lost) > 1 else ""))
        if not isinstance(d.get("assumptions"), dict):
            return f"the assumptions for {name} are damaged"
    try:
        # The loader's own preparation, on the copy: every migration and
        # every conversion `_apply_payload` will make.
        prep = prepare_payload(p)
    except PayloadError as e:
        return str(e)
    except Exception as e:                  # noqa: BLE001
        return f"it cannot be read as a plan ({type(e).__name__})"
    lobs, n, year = prep["lobs"], prep["n_weeks"], prep["plan_year"]
    if strict:
        # A NEW version stores its year as a whole number or not at all (old
        # files): publishing reads the raw label, and null or "2026.0" — which
        # still open for reading — would fail there, after validation.
        if "plan_year" in p and (isinstance(p["plan_year"], bool)
                                 or not isinstance(p["plan_year"], int)):
            return f"its plan year is not stored as a whole number ({p['plan_year']!r})"
        for what, v in (("its starting membership", prep["members_start"]),
                        ("its year-end membership", prep["members_end"])):
            if v is not None and not (np.isfinite(v) and v >= 0):
                return f"{what} is not a usable number ({v!r})"
        ma_ = prep["members_actual"]
        if ma_ is not None and (np.isinf(ma_).any() or (ma_[np.isfinite(ma_)] < 0).any()):
            return "its recorded membership holds a value that is not a member count"
        # THE calendar: the engine's own weeks for that year and horizon.
        # Lines agreeing with each other proves nothing — a week repeated in
        # every line agrees perfectly. (A payload whose WHOLE calendar belongs
        # to another year has its own refusal, `_payload_year_mismatch`,
        # worded for that case; it is not re-judged here.)
        want = ([w.isoformat() for w in week_starts(n, year)]
                if _payload_year_mismatch(p) is None else None)
    for name, d in lobs.items():
        if strict:
            for kind in ("demand", "roster"):
                if len(d[kind]) != n:
                    return (f"the {_FRAME_WORDS[kind]} table for {name} has "
                            f"{len(d[kind])} weeks where the plan says {n}")
                got = d[kind]["Week"].astype(str).str[:10].tolist()
                if want is not None and got != want:
                    i = next(k for k in range(n) if got[k] != want[k])
                    return (f"the weeks in the {_FRAME_WORDS[kind]} table for {name} "
                            f"are not the {year} plan calendar: row {i + 1} is "
                            f"{got[i]!r} where the week of {want[i]} belongs")
        if compute:
            try:
                compute_plan(d)
            except Exception as e:          # noqa: BLE001
                return (f"the plan for {name} cannot be calculated "
                        f"({type(e).__name__}: {str(e)[:80]})")
    ma = p.get("members_actual")
    if strict and ma is not None and (not isinstance(ma, list) or len(ma) != n):
        return "its recorded membership does not match its number of weeks"
    return None


# Files already found damaged (absolute path -> why) or sound. A verdict is
# recorded ONLY from content that was actually read: a failed read is never
# "damaged" (review 2026-12-11 — one share fault between two reads marked a
# healthy live version damaged for the life of the process, which also
# switched off the guard against publishing over it). Published versions and
# what-ifs are write-once, so a verdict does not go stale.
_DAMAGED_FILES: dict = {}
_SOUND_FILES: set = set()


def _file_key(scen_dir, fname: str) -> str:
    return os.path.abspath(os.path.join(str(scen_dir), fname))   # no share round trip


def _judge_content(key: str, content) -> str | None:
    """Record and return the verdict for content that WAS read."""
    if key in _DAMAGED_FILES:
        return _DAMAGED_FILES[key]
    if key in _SOUND_FILES:
        return None
    why = (payload_damage(content, strict=False) if isinstance(content, dict)
           else "it is not a plan file")
    if why:
        _DAMAGED_FILES[key] = why
    else:
        _SOUND_FILES.add(key)
    return why


def snapshot_damage(scen_dir, fname: str) -> str | None:
    """Why a stored version cannot be used, or None — ALSO None when the file
    could not be read just now: that is not damage, and nothing is recorded."""
    key = _file_key(scen_dir, fname)
    if key in _DAMAGED_FILES:
        return _DAMAGED_FILES[key]
    if key in _SOUND_FILES:
        return None
    try:                                    # ONE read, judged on what it returned
        raw = (Path(scen_dir) / fname).read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        content = json.loads(raw)
    except ValueError:
        _DAMAGED_FILES[key] = "the file is not readable JSON"
        return _DAMAGED_FILES[key]
    return _judge_content(key, content)


def _live_unloadable(act: dict | None) -> bool:
    """True when the year's live version is settled as unusable by anyone:
    its file is gone, is not JSON, or does not hold a readable plan."""
    if not act:
        return False
    f = str(act.get("file", ""))
    return (collab.snapshot_state(_scen(), f) in ("missing", "corrupt")
            or snapshot_damage(_scen(), f) is not None)


def aht_gap_mask(lob: dict, plan: pd.DataFrame | None = None) -> np.ndarray:
    """Weeks that HAVE forecast contacts and NO usable AHT. The forecast is
    the plan's own final one (override, else Members x CPM / 52 x effective
    seasonality). Such a week computes as needing nobody, which is not a
    staffing position — it is a missing input."""
    aht = pd.to_numeric(lob["demand"]["AHT (sec)"], errors="coerce").to_numpy(dtype=float)
    usable = np.isfinite(aht) & (aht > 0)
    if usable.all():
        return np.zeros(len(aht), dtype=bool)       # the common case: no compute
    inf = np.isinf(aht)
    if plan is None:
        if inf.any():                               # the arithmetic overflows on it
            lob = {**lob, "demand": lob["demand"].assign(
                **{"AHT (sec)": np.where(inf, np.nan, aht)})}
        plan = compute_plan(lob)
    fc = pd.to_numeric(plan["Forecast (final)"], errors="coerce").to_numpy(dtype=float)
    if len(fc) != len(aht):
        return inf
    return inf | ((fc > 0) & ~usable)


def plan_input_problems(lobs_or_payload=None) -> list[str]:
    """Values ALREADY in a plan that the entry rules would refuse today —
    a negative AHT, CPM, forecast override or headcount typed (or loaded)
    before the rules existed. One line per line of business and column,
    saying how many weeks and where they start. [] when there are none.

    Nothing is rewritten: the planner is told, and corrects it. Publish and
    Restore refuse while any remain (`publication_refusal`), because each one
    makes Required FTE too low or Staffed FTE too high."""
    src = _S().lobs if lobs_or_payload is None else lobs_or_payload
    if isinstance(src, dict) and "lobs" in src and "n_weeks" in src:
        # FAIL CLOSED: a plan that cannot be read has not been shown to be
        # free of problems (this used to return [] and let it publish).
        why = payload_damage(src, compute=False, strict=False)
        if why:
            return [f"the plan cannot be read: {why}"]
        _months = membership_problems(src)
        src = _payload_lobs(json.loads(json.dumps(src, default=str)))
    else:
        _months = membership_problems() if lobs_or_payload is None else []
    out = list(_months)
    for name, lob in (src or {}).items():
        if isinstance(lob, dict) and isinstance(lob.get("demand"), pd.DataFrame) \
                and "AHT (sec)" in lob["demand"].columns:
            try:
                gap = aht_gap_mask(lob)
            except Exception as e:          # noqa: BLE001 — cannot compute = a problem
                out.append(f"{name}: the plan cannot be calculated ({type(e).__name__})")
                gap = np.zeros(0, dtype=bool)
            if gap.any():
                wk = lob["demand"]["Week"].astype(str).tolist()
                first = int(np.flatnonzero(gap)[0])
                out.append(f"{name}: {display_label('AHT (sec)')} is blank or 0 in "
                           f"{int(gap.sum())} week(s) that have forecast contacts "
                           f"(first in the week of {week_words(wk[first])}) — those "
                           "weeks compute as needing nobody")
        _nh = lob.get("nh") if isinstance(lob, dict) else None
        if isinstance(_nh, pd.DataFrame) and len(_nh):
            for line in class_record_problems(_nh):
                out.append(f"{name}: new-hire {line.replace('**', '')}")
        _a = (lob.get("assumptions") or {}) if isinstance(lob, dict) else {}
        for key, hi in (("annual_attrition_pct", 100.0), ("annual_attrition_pct_pt", 100.0),
                        ("starting_hc", None), ("starting_hc_pt", None)):
            v = pd.to_numeric(_a.get(key), errors="coerce")
            if pd.notna(v) and (v < 0 or (hi is not None and v > hi)):
                out.append(f"{name}: {assumption_field(key)['label']} is {v:g} in its "
                           f"Assumptions and {_limit_words(0.0, hi)}")
        for kind in ("demand", "roster"):
            f = lob.get(kind) if isinstance(lob, dict) else None
            if not isinstance(f, pd.DataFrame):
                continue
            weeks = f["Week"].astype(str).tolist() if "Week" in f.columns else []
            for col, (lo, hi) in GRID_LIMITS.get(kind, {}).items():
                if col not in f.columns:
                    continue
                v = pd.to_numeric(f[col], errors="coerce").to_numpy(dtype=float)
                bad = np.zeros(len(v), dtype=bool)
                if lo is not None:
                    bad |= v < lo
                if hi is not None:
                    bad |= v > hi
                if not bad.any():
                    continue
                first = int(np.flatnonzero(bad)[0])
                where = (f"first in the week of {week_words(weeks[first])}"
                         if first < len(weeks) else f"first in row {first + 1}")
                out.append(f"{name}: {display_label(col)} {_limit_words(lo, hi)} — "
                           f"{int(bad.sum())} week(s) are not ({where}, {v[first]:g})")
    return out


def input_problems_notice(lobs=None) -> str:
    """The banner both apps show while a plan holds such values; "" if none."""
    probs = plan_input_problems(lobs)
    if not probs:
        return ""
    return ("⚠️ **This plan holds values that cannot be right**, and they make "
            "staffing look better than it is: " + "; ".join(probs[:4])
            + (f"; and {len(probs) - 4} more" if len(probs) > 4 else "")
            + ". Correct them on Capacity Plan → Weekly Inputs"
            + (" (a class on its New-hire classes tab)"
               if any(": new-hire " in p for p in probs) else "")
            + (" (a figure named as an assumption is in that line's Assumptions)"
               if any(" in its Assumptions " in p for p in probs) else "")
            + ". The plan cannot be published until they are.")


def forward_fill_cells(edited: pd.DataFrame, col: str, rows) -> bool:
    """Carry the value of each EXPLICITLY edited row forward to every later
    week, until the next edited row. Like `forward_fill_step`, but told which
    cells were edited instead of inferring it from what changed — a pasted
    column can repeat a week's old value, and inferring would then let the
    week above overwrite it. For a single changed cell the two agree."""
    rows = sorted({int(r) for r in rows if 0 <= int(r) < len(edited)})
    if col not in edited.columns or not rows:
        return False
    vals = pd.to_numeric(edited[col], errors="coerce").to_numpy(dtype=float).copy()
    before = vals.copy()
    for r in rows:                       # later edits win the tail they overlap
        vals[r:] = before[r]             # (from the ORIGINAL: an earlier fill
                                         #  has already overwritten vals[r])
    edited[col] = vals
    return not np.array_equal(np.nan_to_num(before, nan=-1e300),
                              np.nan_to_num(vals, nan=-1e300))


def parse_grid_value(kind: str, col: str, value, weeks=None):
    """(ok, parsed, why) for one typed or pasted cell. Numbers accept
    thousands separators and a trailing %; a blank clears the cell (NaN)."""
    if col in GRID_READONLY_COLS.get(kind, ()):
        return False, None, "read-only column"
    blank = value is None or (isinstance(value, float) and np.isnan(value)) or (
        isinstance(value, str) and value.strip().lower() in _BLANK_CELLS)
    if col in DATE_GRID_COLS:
        ok, iso = parse_class_date(None if blank else value)
        return (True, iso, "") if ok else (False, None, f"not {CLASS_DATE_HINT}")
    if col in TEXT_GRID_COLS:
        if blank:
            return True, None, ""
        text = str(value).strip()
        if weeks is not None and text not in weeks:
            return False, None, "not a week in this plan"
        return True, text, ""
    if blank:
        return True, np.nan, ""
    try:
        num = float(str(value).strip().replace(",", "").rstrip("%")) \
            if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return False, None, "not a number"
    if not np.isfinite(num):
        return False, None, "not a number"
    if col in GRID_ABS_COLS.get(kind, ()):
        num = abs(num)
    lo, hi = GRID_LIMITS.get(kind, {}).get(col, (None, None))
    if lo is not None and num < lo:
        return False, None, f"below {lo:g}"
    if hi is not None and num > hi:
        return False, None, f"above {hi:g}"
    return True, num, ""


def apply_grid_edits(lob: dict, kind: str, changes, *, explicit: bool = False) -> dict:
    """Apply typed/pasted cells to one of a LOB's grids — the desktop editor's
    equivalent of what the Streamlit page does after `stable_editor` returns:
    validate, carry step-change columns forward, mirror org-wide actual
    membership, store.

    `changes` = [(row, column name, value)]. `explicit=True` (a paste) treats
    every listed cell as deliberately set, changed or not. Rows past the end
    of the new-hire grid are appended. Returns
    {"changed": bool, "applied": n, "rejected": [(row, col, value, why)]}.
    Mutates `lob[kind]` only when something changed."""
    prev = lob[kind]
    edited = _float_cols(prev.reset_index(drop=True).copy(), TEXT_GRID_COLS)
    weeks = lob["demand"]["Week"].astype(str).tolist() if kind == "nh" else None
    rejected, applied, touched = [], 0, {}
    locked = month_actual_locked(lob) if kind == "demand" else None
    for row, col, value in changes:
        row = int(row)
        if (locked is not None and col == "Members (actual)" and 0 <= row < len(locked)
                and locked[row]):
            ok, parsed, _w = parse_grid_value(kind, col, value, weeks)
            old = edited.at[row, col] if col in edited.columns else np.nan
            if not (ok and ((parsed is None and pd.isna(old)) or parsed == old)):
                rejected.append((row, col, value, MONTH_ACTUAL_WHY))
            continue
        if col not in edited.columns or row < 0 or (kind != "nh" and row >= len(edited)):
            rejected.append((row, col, value, "outside the grid"))
            continue
        ok, parsed, why = parse_grid_value(kind, col, value, weeks)
        if not ok:
            if why != "read-only column":       # pasting across Week is not an error
                rejected.append((row, col, value, why))
            continue
        while row >= len(edited):               # nh only: a new class row
            edited.loc[len(edited)] = [None if c in TEXT_GRID_COLS else np.nan
                                       for c in edited.columns]
        old = edited.at[row, col]
        same = (old == parsed) or (pd.isna(old) and (parsed is None or (
            isinstance(parsed, float) and np.isnan(parsed))))
        if same and not explicit:
            continue
        if col in TEXT_GRID_COLS:
            edited[col] = edited[col].astype(object)
        edited.at[row, col] = parsed
        applied += 1
        touched.setdefault(col, []).append(row)
    if not applied:
        return {"changed": False, "applied": 0, "rejected": rejected}
    for col in GRID_FILL_COLS.get(kind, ()):
        if col in touched:
            forward_fill_cells(edited, col, touched[col])
    edited = _float_cols(edited, TEXT_GRID_COLS).reset_index(drop=True)
    for col in touched:                         # text columns keep their dtype
        if col in TEXT_GRID_COLS:
            try:
                edited[col] = edited[col].astype(prev[col].dtype)
            except (TypeError, ValueError):
                pass
    # An own-base LOB's actual-membership entries are its own history.
    if kind == "demand" and not _lob_owns_members(lob.get("assumptions")):
        capture_members_actual(edited)
    lob[kind] = edited
    return {"changed": True, "applied": applied, "rejected": rejected,
            "summary": _edit_summary(kind, prev, edited, touched)}


def _edit_summary(kind: str, prev: pd.DataFrame, edited: pd.DataFrame, touched: dict) -> str:
    """What an edit did, in planner terms — above all HOW FAR a carried-
    forward value went ("AHT (sec) updated from Mar 2 through year-end · 44
    weeks"). Markdown bold; "" for the class grid, which has no week axis."""
    if "Week" not in edited.columns or kind == "nh":
        return ""
    weeks, n, bits = edited["Week"].tolist(), len(edited), []
    for col, rows in touched.items():
        rows = sorted(set(int(r) for r in rows if 0 <= int(r) < n))
        if not rows:
            continue
        first = rows[0]
        if col in GRID_FILL_COLS.get(kind, ()):
            bits.append(f"**{display_label(col)}** updated from {week_words(weeks[first])} through "
                        f"year-end · {n - first} week(s)"
                        + (f" ({len(rows)} values entered)" if len(rows) > 1 else ""))
        elif len(rows) == 1:
            bits.append(f"**{display_label(col)}** updated for the week of {week_words(weeks[first])}")
        else:
            bits.append(f"**{display_label(col)}** updated in {len(rows)} week(s), "
                        f"{week_words(weeks[first])} – {week_words(weeks[rows[-1]])}")
    return " · ".join(bits)


def delete_class_rows(lob: dict, rows) -> bool:
    """Remove new-hire class rows (by position). True when any were removed."""
    nh = lob["nh"].reset_index(drop=True)
    keep = [i for i in range(len(nh)) if i not in {int(r) for r in rows}]
    if len(keep) == len(nh):
        return False
    lob["nh"] = nh.iloc[keep].reset_index(drop=True)
    return True


# One row per assumption the planner sets, in the order the Streamlit popover
# shows them, with the SAME label and range. `when` = (other key, op, value):
# the input only shows when that holds (its stored value is kept either way).
_REQ_BASIS_CHOICES = (("workload", "Workload (volume × AHT ÷ occupancy)"),
                      ("erlang", "Erlang C (service-level staffing)"))
ASSUMPTION_FIELDS = (
    dict(key="channel", label="Channel", kind="choice", choices=CHANNELS, default="phone"),
    dict(key="starting_hc", label="Starting HC — full-time", kind="float", min=0.0, max=2000.0, step=1.0, default=0.0),
    dict(key="starting_hc_pt", label="Starting HC — part-time", kind="float", min=0.0, max=2000.0, step=1.0, default=0.0),
    dict(key="annual_attrition_pct", label="Annual attrition %", kind="float", min=0.0, max=100.0, step=0.5, default=0.0),
    dict(key="annual_attrition_pct_pt", label="Annual attrition % — part-time", kind="float", min=0.0, max=100.0, step=0.5, default=0.0),
    dict(key="req_basis", label="Required FTE basis", kind="choice", choices=_REQ_BASIS_CHOICES, default="workload"),
    dict(key="sl_target_pct", label="SL target %", kind="float", min=50.0, max=SL_TARGET_MAX, step=1.0, default=80.0, when=("req_basis", "==", "erlang")),
    dict(key="sl_threshold_sec", label="SL threshold (sec)", kind="float", min=5.0, max=600.0, step=5.0, default=40.0, when=("req_basis", "==", "erlang")),
    dict(key="open_hrs_week", label="Open hours / week", kind="float", min=1.0, max=168.0, step=1.0, default=60.0),
    dict(key="occupancy_pct", label="Target occupancy %", kind="float", min=50.0, max=100.0, step=0.5, default=85.0),
    dict(key="paid_hours_per_week", label="Paid hrs / FTE / week", kind="float", min=20.0, max=60.0, step=0.5, default=40.0),
    dict(key="workload_margin_pct", label="Workload margin %", kind="float", min=0.0, max=30.0, step=0.5, default=5.0),
    dict(key="lab_productivity_pct", label="Coaching-lab productivity %", kind="float", min=0.0, max=100.0, step=5.0, default=50.0),
    dict(key="pt_hours_per_week", label="Part-time hours/week", kind="float", min=0.0, max=80.0, step=0.5, default=40.0),
    dict(key="members_own", label="Own membership base", kind="bool", default=False),
    dict(key="members_start_own", label="Members — start (own base)", kind="float", min=0.0, max=50_000_000.0, step=100.0, default=0.0, when=("members_own", "==", True)),
    dict(key="members_end_own", label="Members — year-end forecast (own base)", kind="float", min=0.0, max=50_000_000.0, step=100.0, default=0.0, when=("members_own", "==", True)),
    dict(key="ramp_weeks", label="NH ramp — weeks to full productivity", kind="int", min=0, max=26, step=1, default=0),
    dict(key="ramp_start_pct", label="NH ramp — starting productivity %", kind="float", min=10.0, max=100.0, step=5.0, default=60.0, when=("ramp_weeks", ">", 0)),
    dict(key="transfer_ramp_weeks", label="Transfer ramp — weeks (interims in)", kind="int", min=0, max=12, step=1, default=2),
    dict(key="transfer_ramp_start_pct", label="Transfer ramp — starting productivity %", kind="float", min=10.0, max=100.0, step=5.0, default=75.0, when=("transfer_ramp_weeks", ">", 0)),
    dict(key="class_gap_weeks", label="Hiring cadence — min weeks between class starts", kind="int", min=0, max=13, step=1, default=4),
    dict(key="one_class_at_a_time", label="Only one class in the pipeline at a time", kind="bool", default=False),
    dict(key="class_min_size", label="Hiring cadence — min class size (seats)", kind="int", min=1, max=50, step=1, default=1),
    dict(key="class_max_size", label="Hiring cadence — max class size (seats)", kind="int", min=1, max=100, step=1, default=12),
)
# Plan-level (one value for the whole plan, not per LOB).
PLAN_FIELDS = (
    dict(key="members_start", label="Members — start (actual)", kind="float", min=0.0, max=50_000_000.0, step=1000.0, default=0.0),
    dict(key="members_end", label="Members — year-end (forecast)", kind="float", min=0.0, max=50_000_000.0, step=1000.0, default=0.0),
)


def assumption_field(key: str) -> dict | None:
    return next((f for f in ASSUMPTION_FIELDS + PLAN_FIELDS if f["key"] == key), None)


def field_visible(field: dict, values: dict) -> bool:
    cond = field.get("when")
    if not cond:
        return True
    other, op, want = cond
    have = values.get(other, (assumption_field(other) or {}).get("default"))
    if op == ">":
        return float(have or 0) > want
    return (bool(have) if isinstance(want, bool) else have) == want


def coerce_assumption(field: dict, value):
    """The value as the plan stores it: typed, and clamped to the field's
    range (what a number input does with an out-of-range entry)."""
    kind = field["kind"]
    if kind == "bool":
        return bool(value)
    if kind == "choice":
        keys = [k for k, _ in field["choices"]]
        return value if value in keys else field["default"]
    num = float(value)
    num = min(max(num, field["min"]), field["max"])
    return int(round(num)) if kind == "int" else float(num)


# ----------------------------------------------------------------------
# Collaboration ACTIONS — shared by both front ends (2026-12-01).
#
# Taking control, publishing, releasing, restoring and every action that
# REPLACES the working plan used to be written inside the Streamlit sidebar,
# between its buttons. The desktop app needs exactly the same decisions — the
# same gates, the same "save unpublished work first" rule, the same wording —
# so they live here and each front end only supplies the button and shows the
# message. None of these may be re-implemented in a front end.
# ----------------------------------------------------------------------
def control_refusal(year: int, doing: str) -> str | None:
    """None when THIS session holds edit control of `year` on the share right
    now; otherwise why not, in words for the planner. The last check before
    any write to shared state (publish, restore, the budget files) — it reads
    the lock past the few-second cache, see `collab.read_lock_fresh`. Status
    lines and enable/disable decisions keep using the cached read."""
    user = _S().user
    try:
        lock = collab.read_lock_fresh(_scen(), year)
    except OSError:
        lock = None
    if collab.owns_lock(lock, user, _S().get(f"lock_token_{year}")):
        return None
    holder = (lock or {}).get("user")
    if holder and holder != user:
        who = f"**{holder}** took edit control of {year}"
    elif holder:
        who = f"another window signed in as you took edit control of {year}"
    else:
        who = f"nobody holds edit control of {year} now"
    return (f"You no longer hold edit control — {doing} ({who}). Your work in "
            "this window is untouched.")


def publication_refusal(payload: dict, doing: str, source: dict | None = None
                        ) -> str | None:
    """THE gate for anything that creates a team version — Publish and
    Restore both go through it, so neither can skip a rule the other has
    (Restore used to: it republished over a newer build's plan, and into a
    year other than the one held — technical audit 2026-12-11, finding 5).
    `source` = the header of the snapshot being restored, when there is one.
    None when the publication may go ahead; otherwise why not. Refusing
    changes nothing: the working plan and its draft stay as they are."""
    year = _plan_year()
    # FIRST, and on a detached copy: the candidate must parse, migrate, line
    # up and compute. Nothing below may run on (or publish) one that does not.
    damage = payload_damage(payload)
    if damage:
        what = (f"v{source.get('version')}" if source and source.get("version") is not None
                else "this plan")
        return (f"Refusing: {what} cannot be read as a plan — {damage} — so "
                f"{doing}. The team plan, your work and your draft are unchanged."
                + (" Pick another version, or open a healthy one in a Sandbox and "
                   "publish that." if source else ""))
    pyear = _payload_year(payload)        # after payload_damage: cannot raise
    if pyear != year:
        return (f"Refusing: that plan belongs to {pyear}, and this window is "
                f"working on {year}. Switch to {pyear} and take control of it.")
    wrong = _payload_year_mismatch(payload)
    if wrong is not None:
        # Closes the creation end of the mislabel bug class for good: a
        # payload like this is how "2026 recommendations inside the 2027
        # plan" happened (2026-08-25).
        return (f"Refusing to publish: this plan says "
                f"{year} but its weeks are dated for "
                f"{wrong}. That happens when a session was "
                f"moved to a year without its frames — re-roll "
                f"the year (or reload it) and try again.")
    no = control_refusal(year, doing)
    if no:
        return no
    # The pointer as it is NOW: both the build check and the parent check
    # below must not be answered from a copy a few seconds old.
    try:
        pstate, act = collab.pointer_state(_scen(), year)
    except OSError:
        pstate, act = "unreadable", None
    if pstate == "unreadable":
        # "Could not read it" is not "nothing is published": without the live
        # version neither check below can be answered.
        return (f"Refusing: the live {year} plan could not be read just now, so "
                f"{doing}. Nothing changed. Check the share is reachable and "
                "try again.")
    _bs = build_status()
    if _bs["warning"] and not (_bs.get("damaged") or _bs.get("unread")):
        # An older build republishing a newer build's plan would save it back
        # without the inputs it does not know how to read.
        return ("Refusing to publish: the current version of this plan was "
                "published with a newer version of the app than this window "
                "is running. Close the app and start it again, then publish.")
    srev = (source or {}).get("model_rev")
    if isinstance(srev, (int, float)) and srev > MODEL_REV:
        return (f"Refusing to restore v{(source or {}).get('version')}: it was "
                f"published with a newer version of the app (model {int(srev)}) "
                f"than this window is running (model {MODEL_REV}), so restoring "
                "it from here would save it back without the inputs this window "
                "cannot read. Close the app and start it again, then restore. "
                "You can still open it in a Sandbox to look.")
    lv = _S().get("loaded_version")
    if (act and act.get("version") != lv
            # A live version whose file is GONE, is not JSON or does not hold
            # a readable plan cannot be loaded by anyone, so there is nothing
            # to bury and publishing is the repair. (A file that merely did
            # not answer still refuses.)
            and not _live_unloadable(act)):
        # Publishing records "this replaces what I loaded". If the live
        # version is not the one this session loaded, publishing would bury
        # a colleague's version nobody here has seen. (A first publish of a
        # year has no live version and passes.)
        return (f"Refusing: the live {year} plan is now v{act.get('version')} "
                f"(by {act.get('author', '?')}), and this window is working from "
                + (f"v{lv}" if lv is not None else "a plan that was never published")
                + ". Publishing would replace their version without your having "
                "seen it. Your work is untouched: save it as a what-if "
                "(Sandbox), then take control again to load the live version.")
    problems = plan_input_problems(payload)
    if problems:
        return ("Refusing to publish: the plan holds values that cannot be "
                "right, and they make staffing look better than it is — "
                + "; ".join(problems[:4])
                + (f"; and {len(problems) - 4} more" if len(problems) > 4 else "")
                + (". A published version cannot be edited: open it in a "
                   "Sandbox, correct the values there, and publish that."
                   if source else ". Correct them and publish again."))
    return None


def _publish_failed(exc: Exception) -> str:
    if isinstance(exc, collab.PublishIncomplete):
        return (f"NOT published: v{exc.version} was saved to the share but could "
                f"not be made the team plan, so the team still sees the previous "
                f"version. Your work is untouched in this window. Check the "
                f"share is reachable and publish again — the retry gets a new "
                f"version number and v{exc.version} stays on the share, marked "
                "incomplete.")
    return (f"NOT published — the share could not be written "
            f"({exc.__class__.__name__}: {exc}). Your work is untouched in this "
            "window; try again in a moment.")


def replace_plan(kind: str, **kw) -> str | None:
    """REPLACE the working plan: rescue unpublished edits first (refuse if
    that fails), then act. `kind` = reload | exit_sandbox | open_version |
    load_whatif | restore | resume. Returns a message to show the planner
    when the action was refused or only partly done, else None.

    Streamlit calls this from `_run_staged_replace` at the BOTTOM of its run
    (see `_stage_replace` for why); the desktop app calls it directly, since
    its edits land the moment they are typed."""
    reason = kw.get("reason", kind)
    if kind == "restore":
        no = publication_refusal(kw["payload"], "nothing was restored",
                                 kw.get("source"))
        if no:
            return no
    full = None
    if kind in ("open_version", "load_whatif"):
        full = collab.load_snapshot(_scen(), kw["file"])
        if full is None:
            return ("That version could not be read." if kind == "open_version"
                    else "That what-if could not be read.")
        damage = payload_damage(full, strict=False)
        if damage:
            return (("That version" if kind == "open_version" else "That what-if")
                    + f" cannot be opened: {damage}. Nothing on screen was changed.")
    if kind == "resume":
        damage = payload_damage((kw.get("draft") or {}).get("payload"), strict=False)
        if damage:
            return (f"That draft cannot be resumed: {damage}. Nothing on screen "
                    "was changed, and the draft file was kept.")
    if not _rescue_unsaved(reason):
        return _RESCUE_FAILED
    msg = None
    if kind == "reload":
        if not _load_active_into_session() and _S().get("_damaged_active"):
            msg = (f"The published plan (v{_S()['_damaged_active'][0]}) is damaged "
                   "and cannot be loaded, so nothing was reloaded. Restore an "
                   "earlier version, or take control and publish a corrected plan.")
        elif _S().get("_unread_active"):
            msg = ("The published plan could not be read just now, so nothing was "
                   "reloaded. Check the share is reachable and try again.")
    elif kind == "exit_sandbox":
        _S().sandbox = False
        if not _load_active_into_session():
            if _S().get("_damaged_active"):
                # Settled, not a hiccup: "try again" would never work and the
                # planner would be stuck in Sandbox. Leave it — the warning
                # says what is on screen is not the published plan, and
                # loaded_version None keeps it from claiming to be.
                _S().loaded_version = None
                msg = (f"You have left Sandbox, but the published plan "
                       f"(v{_S()['_damaged_active'][0]}) is damaged and could not "
                       "be loaded — what is on screen is the plan you had in "
                       "Sandbox, not the team plan. Restore an earlier version, "
                       "or take control and publish a corrected plan.")
            elif collab.read_active(_scen(), _plan_year()):
                # Published, but unreadable right now (a share hiccup). Leaving
                # Sandbox anyway would make its private frames look like the
                # team plan — one Take control + Publish from overwriting it
                # (auditor 2026-10-28). Stay put; the edits are already rescued.
                _S().sandbox = True
                msg = ("The team plan could not be read just now, so you are still "
                       "in Sandbox and nothing was lost — try again "
                       "in a moment.")
            else:
                _S().loaded_version = None
    elif kind in ("open_version", "load_whatif"):
        _S().sandbox = True
        _apply_payload(full)
        _set_safe(full)
        if kind == "open_version":
            _S().loaded_version = None
    elif kind == "restore":
        try:
            meta, _ = collab.publish(_scen(), kw["payload"], kw["name"], _S().user,
                                     _S().get("loaded_version"), note=kw["note"])
        except OSError as exc:
            return _publish_failed(exc)
        _apply_payload(meta)
        _set_safe(meta)
        _S().loaded_version = meta["version"]
        _live_plan_repaired()
    elif kind == "resume":
        d = kw["draft"]
        _apply_payload(d["payload"])               # a draft is NOT safe
        _S().sandbox = bool(d.get("sandbox"))
        _S().loaded_version = d.get("base_version")
        _S()["_draft_pending"] = None
        # The offer is answered — drop the parked copy, or every future
        # boot re-offers work the planner already took back.
        _resume_path().unlink(missing_ok=True)
        _S().pop("_draft_blob", None)   # force a fresh autosave
    return msg


def take_control_clash(year: int) -> tuple[dict | None, int]:
    """(the active version's metadata, how many fields this session differs
    from it in) — non-zero only when taking control WOULD replace unsaved
    work: a newer version exists and the session differs from it. Computed
    on demand, never per keystroke (`diff_payloads` is not free)."""
    lv = _S().get("loaded_version")
    act = collab.read_active(_scen(), year)
    clash = 0
    if act and lv is not None and act.get("version") != lv and not _S().get("sandbox"):
        try:
            snap = _cached_snapshot(str(_scen()), act["file"])
            if snap:
                clash = len(diff_payloads(snap, _serialize_lobs()))
        except Exception:                   # noqa: BLE001 — a warning, never a blocker
            clash = 0
    return act, clash


def take_control(year: int) -> str | None:
    """Acquire (or take over) edit control of `year` for this session.
    Returns None when done, or why NOTHING was done — in which case the
    working plan, its draft and the lock are all as they were.

    Order matters (technical audit 2026-12-11, finding 2). This used to take
    the lock, try to park unpublished work as a what-if, IGNORE a failure of
    that save, and load the colleague's version over the work anyway; the
    next autosave then overwrote the draft, so the work was gone from memory
    and from disk. Now everything that can fail happens BEFORE anything is
    replaced, and before the lock is touched:
      1. the live version is read fresh;
      2. if it moved, its snapshot must be readable (else: refuse);
      3. if it moved, unpublished work must be parked (`_rescue_unsaved` —
         a clean session saves nothing; a failed save refuses);
      4. only then the lock is taken and the newer version loaded."""
    user, scen = _S().user, _scen()
    try:
        pstate, act = collab.pointer_state(scen, year)
    except OSError:
        pstate, act = "unreadable", None
    if pstate == "unreadable":
        return (f"The live {year} plan could not be read just now, so control "
                "was NOT taken and nothing in this window changed. Check the "
                "share is reachable and try again.")
    moved = bool(act) and act.get("version") != _S().get("loaded_version")
    if moved and _live_unloadable(act):
        # The live version's file is gone or is not JSON: nobody can load it,
        # so there is nothing to re-seed from. Take control on the plan this
        # window holds — publishing it is how the team plan gets repaired.
        moved = False
    if moved:
        # Re-seed from the shared truth ONLY when it actually moved under us
        # (a colleague published while we were viewing). Reloading the
        # version we are already on is not the no-op it looks like:
        # _apply_payload overwrites every frame, so it silently discarded
        # work held in the session (2026-07-31). Same version: keep what we
        # have, and nothing needs parking.
        if _cached_snapshot(str(scen), act["file"]) is None:
            return (f"The live {year} plan (v{act.get('version')}) could not be "
                    "read just now, so control was NOT taken and nothing in this "
                    "window changed. Check the share is reachable and try again.")
        if not _rescue_unsaved(f"taking control of {year}"):
            return ("Your unpublished changes could not be saved first, so "
                    "control was NOT taken and nothing was replaced — they are "
                    "still in this window. Check the share is reachable (or use "
                    "Sandbox → Save as personal what-if), then try again.")
    had = collab.owns_lock(collab.read_lock_fresh(scen, year), user,
                           _S().get(f"lock_token_{year}"))
    ok, info = collab.acquire_lock(scen, year, user, force=True)
    if not ok:
        return f"Could not take edit control of {year} just now — try again."
    _S()[f"lock_token_{year}"] = (info or {}).get("token")
    if moved and not _load_active_into_session():
        # Readable a moment ago, not now. The work is already parked and
        # still on screen; do not leave the team locked out over it.
        if not had:
            collab.release_lock(scen, year, user, _S().get(f"lock_token_{year}"))
            _S().pop(f"lock_token_{year}", None)
        return (f"The live {year} plan could not be read just now, so nothing "
                "in this window changed and control was not kept. Try again.")
    _S()[f"was_editor_{year}"] = True
    return None


def release_control(year: int) -> None:
    """Give up edit control of `year` (only this session's own lock)."""
    collab.release_lock(_scen(), year, _S().user, _S().get(f"lock_token_{year}"))
    _S().pop(f"lock_token_{year}", None)
    _S()[f"was_editor_{year}"] = False


def _live_plan_repaired() -> None:
    """A version this session just made IS the live plan: whatever was wrong
    with the one before it no longer applies."""
    _S()["_damaged_active"] = None
    _S()["_unread_active"] = None


def publish_working_plan(name: str, note: str, release: bool = False
                         ) -> tuple[dict | None, str | None]:
    """Publish the working plan as the year's next version. Returns
    (version metadata, None) or (None, why it was refused)."""
    pl = _serialize_lobs()
    year, user = _plan_year(), _S().user
    if not (note or "").strip():
        return None, ("Add a one-line note on what changed — it is the "
                      "'why' column of the Change log, and nothing else "
                      "can supply it.")
    no = publication_refusal(pl, "can't publish")
    if no:
        return None, no
    try:
        meta, _ = collab.publish(_scen(), pl, name, user, _S().get("loaded_version"), note)
    except OSError as exc:
        return None, _publish_failed(exc)
    _S().loaded_version = meta["version"]
    _set_safe(pl)                   # what was published, exactly
    _live_plan_repaired()
    if release:
        release_control(year)
    return meta, None


def save_whatif(name: str) -> str:
    """Save the working plan as a personal what-if; returns its file name."""
    sv = _serialize_lobs()
    _, fname = collab.save_personal(_scen(), sv, name, _S().user)
    _set_safe(sv)
    return fname


def restore_request(snapshot_file: str) -> tuple[dict | None, str | None]:
    """What `replace_plan("restore", **kw)` needs to republish a version as
    the newest one — or (None, why) when it must not be restored."""
    j = collab.load_snapshot(_scen(), snapshot_file)
    if j is None:
        return None, "That version could not be read."
    damage = payload_damage(j)
    if damage:
        # Before anything is migrated, healed or published from it.
        return None, (f"v{j.get('version', '?')} cannot be restored: {damage}. "
                      "Nothing was changed — the team plan, your work and your "
                      "draft are as they were. Pick another version.")
    payload = {k: j[k] for k in PLAN_PAYLOAD_KEYS if k in j}
    payload["plan_year"] = j.get("plan_year", DEFAULT_PLAN_YEAR)
    # Move an old-boundary version onto the Wednesday calendar ONCE, here,
    # before the heal below reads it: healing from a migrated copy and then
    # migrating the payload shifted members_actual twice (auditor 2026-12-01).
    _migrate_week_anchor(payload)
    if payload.get("members_actual") is None:
        # Deep copy: _payload_lobs migrates assumptions IN PLACE, and the
        # restored payload must republish the version as it was.
        heal = _members_actual_from_lobs(
            _payload_lobs(json.loads(json.dumps(payload, default=str))))
        if heal is not None:
            payload["members_actual"] = [
                None if not np.isfinite(v) else float(v) for v in heal]
    wrong = _payload_year_mismatch(payload)
    if wrong is not None:
        # Same gate as Publish: restoring would republish another
        # year's numbers under this year's name (2026-08-25).
        return None, (f"v{j['version']} says {payload['plan_year']} but "
                      f"its weeks are dated for {wrong} — restoring "
                      f"it would republish the wrong year's numbers. "
                      f"Open it in Sandbox to inspect instead.")
    return dict(payload=payload, name=j.get("name", "restored"),
                note=f"restored from v{j['version']}",
                reason=f"restoring v{j['version']}",
                source={"version": j.get("version"), "model_rev": j.get("model_rev"),
                        "build": j.get("build")}), None


def discard_draft_offer() -> None:
    """The planner declined the offered draft: delete the file the offer was
    READ from (which may be the pre-per-year name — deleting `_draft_path()`
    would leave the legacy draft to be offered again on every boot)."""
    offered = _S().get("_draft_pending") or {}
    dp = Path(_S().get("_draft_file") or _draft_path())
    collab.async_cancel(dp)  # a queued write must not resurrect it
    dp.unlink(missing_ok=True)
    # The offer is a parked COPY: the live draft it was copied from still holds
    # the same work. Streamlit's next autosave overwrites it, which hid this —
    # but a read-only desktop window writes nothing, so the "discarded" work
    # was offered again on every start. Remove it too, when it IS that work.
    for other in (_draft_path(), _scen() / "drafts" / f"{_S().user}.json"):
        if other == dp or not other.exists():
            continue
        if other.name == f"{_S().user}.json" and _plan_year() != DEFAULT_PLAN_YEAR:
            continue
        cur = _read_draft(other)
        if cur is not None and json.dumps(cur.get("payload"), sort_keys=True, default=str) == \
                json.dumps(offered.get("payload"), sort_keys=True, default=str):
            collab.async_cancel(other)
            other.unlink(missing_ok=True)
    _S()["_draft_pending"] = None


# ----------------------------------------------------------------------
# Capacity Plan READOUTS — the measured-vs-assumed lines and their Adopt
# rules, worded once for both front ends (2026-12-01). Text is Markdown
# (`**bold**`); the desktop app renders the same string.
# ----------------------------------------------------------------------
def today_week(weeks) -> str | None:
    """The plan week containing today (its Monday, ISO), when in the horizon —
    where the dashed "today" marker goes. Through `_today()`: one clock."""
    t = _today()
    tw = (t - timedelta(days=t.weekday())).isoformat()
    return tw if tw in list(weeks) else None


def measured_cpm_readout(lob: str) -> dict:
    """{"text", "value", "weeks", "can_adopt"} for a LOB's measured CPM."""
    d = (_S().get("lobs") or {}).get(lob)
    mc = measured_cpm(lob) if d is not None else None
    if mc is None:
        text = ("Measured CPM needs actual contacts — load the ACD feed "
                + ("in " if _S().get("_app_name") == "desktop" else "on ")
                + f"{_real_data()} (and enter **Members (actual)**)."
                if _S().get("acd_weekly") is None else
                "Measured CPM needs **Members (actual)** weeks that overlap "
                "the loaded actual contacts.")
        return {"text": text, "value": None, "weeks": 0, "can_adopt": False}
    act, wks = mc
    now = float(pd.to_numeric(d["demand"]["CPM"], errors="coerce").iloc[-1] or 0)
    enough = wks >= CPM_MIN_WEEKS
    text = (f"**Measured CPM** (actual contacts × 52 ÷ actual members, "
            f"{wks} week(s)): **{act:.2f}** vs entered "
            f"**{now:.2f}** ({act - now:+.2f})"
            + ("" if enough else
               f" — ⚠️ fewer than {CPM_MIN_WEEKS} weeks; treat as directional"))
    return {"text": text, "value": float(act), "weeks": int(wks), "can_adopt": bool(enough)}


def adopt_measured_cpm(lob_data: dict, value: float) -> None:
    """Set every week's CPM to the measured rate (what the Adopt button does)."""
    lob_data["demand"]["CPM"] = round(float(value), 2)


# ---- Seasonality tools: the week-of-month profile and the derive-from-
# history button, worded and applied once for both front ends (2026-12-09).
WOM_POSITIONS = (1, 2, 3, 4, 5)
WOM_LIMITS = (-50.0, 100.0, 1.0)          # min, max, step of one uplift %
WOM_TITLE = "Week-of-month seasonality profile"
WOM_CAPTION = (
    "First week of the month runs hot? Set a relative uplift per "
    "week-of-month position — this fills the **Seasonality (generated)** "
    "column and switches the plan to it. Annual total is preserved (the index "
    "is normalized), so these are relative lifts. Your typed **Seasonality** "
    "column is kept; switch back to it at any time.")
WOM_BUTTON = "Generate Seasonality column"
WOM_ALL_LABEL = "Apply to all LOBs"
SEASONALITY_DERIVE_CAPTION = (
    "**Or derive it from history:** each week's ACD actual volume ÷ "
    "the average week = its index, averaged by week-of-year across the "
    "loaded history. Self-maintaining once you export full-year actuals — "
    "partial weeks are ignored.")
SEASONALITY_DERIVE_BUTTON = "Derive from ACD actuals"
SEAS_USE_LABEL = {"manual": "Use the typed column instead",
                  "generated": "Use the generated curve instead"}
_SEAS_KEPT = " The plan now uses the generated curve; the typed column is kept."


def seasonality_unusable(lob_data: dict, source: str | None = None) -> bool:
    """True when the curve in use (or `source`'s) is zero in every week that
    has demand — `compute_plan` then plans on the neutral 1.0 instead."""
    d, a = lob_data["demand"], dict(lob_data.get("assumptions") or {})
    if source is not None:
        a[SEAS_SOURCE_KEY] = source
    members = pd.to_numeric(d["Members"], errors="coerce")
    if "Members (actual)" in d.columns:
        m_act = pd.to_numeric(d["Members (actual)"], errors="coerce")
        members = m_act.where(m_act.notna(), members)
    cpm = pd.to_numeric(d["CPM"], errors="coerce")
    base = pd.Series(np.where(cpm > 0, members * cpm / WEEKS_PER_YEAR, 0.0), index=d.index)
    seas = effective_seasonality(d, a).clip(lower=0)
    return bool(float(base.sum()) > 0 and float((base * seas).sum()) <= 0)


SEAS_UNUSABLE = ("⚠️ The {which} is **0 in every week that has demand**, so it cannot "
                 "shape the year. The plan is using a flat 1.0 instead — enter at "
                 "least one week above 0, or switch curves.")


def seasonality_readout(lob_data: dict) -> str:
    """The line under the demand grid that shows the reshape preserves the
    total — "" while the curve in use is 1.0 every week (nothing to say)."""
    a = lob_data.get("assumptions") or {}
    seas = effective_seasonality(lob_data["demand"], a)
    # Typing into a column the plan is not reading must never be silent.
    using = (" The plan is using the **generated** curve — edits to the typed "
             "Seasonality column do not change the plan until you switch back "
             "(Seasonality tools)." if a.get(SEAS_SOURCE_KEY) == "generated" else "")
    if seasonality_unusable(lob_data):
        return SEAS_UNUSABLE.format(
            which="generated seasonality curve" if using else "Seasonality column") + using
    if float(seas.min()) == 1.0 and float(seas.max()) == 1.0:
        return using.strip()
    p = compute_plan(lob_data)["Model Forecast"]
    return (f"Seasonality active — peak week **{int(p.max()):,}**, "
            f"trough **{int(p.min()):,}**, annual model total "
            f"**{int(p.sum()):,}** (unchanged by the index; only its shape moves)."
            + using)


def _set_generated(d: dict, idx) -> None:
    d["demand"][SEAS_GEN_COL] = np.asarray(idx, dtype=float)
    d["assumptions"][SEAS_SOURCE_KEY] = "generated"


def apply_wom_seasonality(lob: str, uplift: dict, all_lobs: bool = False) -> str:
    """Write the GENERATED curve of `lob` (or of every LOB) from a
    week-of-month profile {position 1–5: uplift %} and switch to it. The typed
    column is not touched. Returns what to say."""
    lobs = _S()["lobs"]
    up = {int(k): float(v or 0.0) for k, v in uplift.items()}
    for d in (lobs.values() if all_lobs else [lobs[lob]]):
        _set_generated(d, wom_seasonality(d["demand"]["Week"].tolist(), up))
    return ("Seasonality generated" + (" for all LOBs." if all_lobs else f" for {lob}.")
            + _SEAS_KEPT)


def derive_seasonality(lob: str) -> tuple[bool, str]:
    """The "Derive from ACD actuals" button: (applied?, what to say). Nothing
    is changed when the history is too thin."""
    d = _S()["lobs"][lob]
    idx, msg = derive_seasonality_from_history(
        _S().get("acd_weekly"), lob, d["demand"]["Week"].tolist())
    if idx is None:
        return False, msg
    _set_generated(d, idx)
    return True, msg + _SEAS_KEPT


def seasonality_compare(lob_data: dict) -> dict:
    """Typed vs generated, for the panel beside the tools.
    {"source", "has_generated", "text", "switch_to", "switch_label", "frame",
    "formats"} — `frame` (Week, Typed, Generated, Δ, and the model forecast
    under each) is None until something has been generated."""
    dem, a = lob_data["demand"], lob_data.get("assumptions") or {}
    src = a.get(SEAS_SOURCE_KEY, "manual")
    src = src if src in SEAS_SOURCES else "manual"
    gen = (pd.to_numeric(dem[SEAS_GEN_COL], errors="coerce")
           if SEAS_GEN_COL in dem.columns else pd.Series(np.nan, index=dem.index))
    has = bool(gen.notna().any())
    out = {"source": src, "has_generated": has, "frame": None, "formats": {},
           "switch_to": None, "switch_label": ""}
    if not has:
        out["text"] = ("The plan uses the **typed** Seasonality column. Nothing has "
                       "been generated yet — the tools below fill a second column "
                       "you can compare and switch to.")
        return out
    fc = {}
    for which in SEAS_SOURCES:
        fc[which] = compute_plan({**lob_data, "assumptions": {**a, SEAS_SOURCE_KEY: which}}
                                 )["Model Forecast"].to_numpy(dtype=float)
    typed = effective_seasonality(dem, {SEAS_SOURCE_KEY: "manual"})
    used_gen = effective_seasonality(dem, {SEAS_SOURCE_KEY: "generated"})
    frame = pd.DataFrame({
        "Week": dem["Week"].tolist(), "Typed": typed.to_numpy(dtype=float),
        "Generated": used_gen.to_numpy(dtype=float),
        "Δ index": (used_gen - typed).to_numpy(dtype=float),
        "Forecast — typed": fc["manual"], "Forecast — generated": fc["generated"],
        "Δ contacts": fc["generated"] - fc["manual"]})
    differ = int((~np.isclose(frame["Typed"], frame["Generated"])).sum())
    dead = [w for w in SEAS_SOURCES if seasonality_unusable(lob_data, w)]
    if dead:
        # Never "the annual total is the same either way" beside a curve the
        # plan cannot use: say which one, and that 1.0 stands in for it.
        names = {"manual": "typed Seasonality column", "generated": "generated curve"}
        other = "manual" if src == "generated" else "generated"
        out.update(frame=frame, switch_to=other, switch_label=SEAS_USE_LABEL[other],
                   formats={"Typed": "{:.3f}", "Generated": "{:.3f}", "Δ index": "{:+.3f}",
                            "Forecast — typed": "{:,.0f}", "Forecast — generated": "{:,.0f}",
                            "Δ contacts": "{:+,.0f}"})
        out["text"] = (f"The plan uses the **{names[src]}**. "
                       + " ".join(SEAS_UNUSABLE.format(which=names[w]) for w in dead))
        return out
    other = "manual" if src == "generated" else "generated"
    out.update(frame=frame, switch_to=other, switch_label=SEAS_USE_LABEL[other],
               formats={"Typed": "{:.3f}", "Generated": "{:.3f}", "Δ index": "{:+.3f}",
                        "Forecast — typed": "{:,.0f}", "Forecast — generated": "{:,.0f}",
                        "Δ contacts": "{:+,.0f}"})
    using = "generated curve" if src == "generated" else "typed column"
    if differ == 0:
        out["text"] = (f"The plan uses the **{using}**. Typed and generated are the "
                       "same in every week.")
        return out
    if not float(np.abs(frame["Δ contacts"]).max()) > 0:      # no demand on this line yet
        out["text"] = (f"The plan uses the **{using}**. Typed and generated differ in "
                       f"**{differ}** of {len(frame)} weeks.")
        return out
    i = int(frame["Δ contacts"].abs().to_numpy().argmax())
    out["text"] = (
        f"The plan uses the **{using}**. Typed and generated differ in "
        f"**{differ}** of {len(frame)} weeks; the largest gap is the week of "
        f"**{frame['Week'].iloc[i]}** — **{frame['Forecast — generated'].iloc[i]:,.0f}** "
        f"contacts generated vs **{frame['Forecast — typed'].iloc[i]:,.0f}** typed "
        f"({frame['Δ contacts'].iloc[i]:+,.0f}). The annual total is the same either way.")
    return out


def set_seasonality_source(lob: str, source: str) -> tuple[bool, str]:
    """Pick which curve the plan uses. Neither column is changed."""
    d = _S()["lobs"][lob]
    if source not in SEAS_SOURCES:
        return False, "Unknown seasonality source."
    if source == "generated" and not seasonality_compare(d)["has_generated"]:
        return False, "Nothing has been generated yet — use one of the tools first."
    if d["assumptions"].get(SEAS_SOURCE_KEY, "manual") == source:
        return False, ""
    d["assumptions"][SEAS_SOURCE_KEY] = source
    return True, ("The plan now uses the generated curve." if source == "generated"
                  else "The plan now uses the typed Seasonality column.")


def measured_attrition_readout(lob_data: dict, line: str = "ft") -> dict:
    """{"text", "value", "weeks", "can_adopt", "key"} for the measured
    attrition of one line ("ft" or "pt"). `key` is the assumption Adopt sets."""
    key = "annual_attrition_pct" if line == "ft" else "annual_attrition_pct_pt"
    meas = measured_attrition_pct(lob_data, line=line)
    if meas is None:
        text = ("No actual attrition entered yet (roster grid → "
                f"*{display_label('Attrition (actual)')}*)." if line == "ft" else "")
        return {"text": text, "value": None, "weeks": 0, "can_adopt": False, "key": key}
    pct, wks = meas
    enough = wks >= ATTR_MIN_WEEKS
    assumed = float(lob_data["assumptions"].get(key, 0.0) or 0.0)
    over = attrition_rate_refusal(pct)
    if line == "ft":
        text = (f"Actual, annualized from **{wks}** week(s): "
                f"**{pct:.1f}%** · {pct - assumed:+.1f} pts vs assumption"
                + ("" if enough else
                   f" — ⚠️ too few weeks to trust "
                   f"(≥{ATTR_MIN_WEEKS} recommended; a single bad week "
                   f"annualizes absurdly)"))
    else:
        text = (f"Part-time actual, annualized from **{wks}** week(s): "
                f"**{pct:.1f}%** · "
                f"{pct - assumed:+.1f} "
                f"pts vs assumption"
                + ("" if enough else
                   f" — ⚠️ too few weeks to trust (≥{ATTR_MIN_WEEKS})"))
    if over:
        text += " — ⚠️ " + over
    return {"text": text, "value": float(pct), "weeks": int(wks),
            "can_adopt": bool(enough and not over), "key": key}


def attrition_rate_refusal(value) -> str:
    """Why a measured rate cannot become the assumption; "" when it can."""
    v = float(value)
    if np.isfinite(v) and 0 <= round(v, 1) <= 100:
        return ""
    return ("this cannot be adopted: the attrition assumption runs from 0 to 100% a year. "
            "Check the recorded departures and the starting headcount.")


def adopt_measured_attrition(lob_data: dict, value: float, line: str = "ft") -> str:
    """Set the assumption to the measured rate. "" when done, else why it was
    refused — an out-of-range rate is never clamped into a figure nobody
    measured, and never stored (it broke the browser page on the next run)."""
    why = attrition_rate_refusal(value)
    if why:
        return why
    key = "annual_attrition_pct" if line == "ft" else "annual_attrition_pct_pt"
    lob_data["assumptions"][key] = round(float(value), 1)
    return ""


def attrition_trend_caption(df: pd.DataFrame) -> str:
    """The headline under the attrition trend: where recorded stands against
    the modelled rate at the last recorded week."""
    last = int(df["recorded_through"].iloc[0])
    wk = df["Week"].iloc[last]
    rec, mod = float(df["Recorded"].iloc[last]), float(df["Modelled"].iloc[last])
    gap = rec - mod
    return (f"Recorded through **{wk}**: **{rec:.1f}** left vs "
            f"**{mod:.1f}** modelled — "
            + (f"**{gap:+.1f}** " + ("more than" if gap > 0 else "fewer than")
               + " the rate predicted." if abs(gap) >= 0.05 else "on the rate."))


# ============================================================================
# Executive View — the page's DATA and WORDING (2026-12-02)
# ============================================================================
# Both front ends draw this page, so everything that is a number, a verdict
# or a sentence is decided here once and each app only draws it. Text that
# carries emphasis uses Markdown bold; the Streamlit page turns it into <b>,
# the desktop app into rich text. Colours are ROLES ("demand", "supply",
# "covered", "short"), mapped to the palette by each front end.
EV_ALL = "All lines of business"
HEAT_CAP_PCT = 40.0     # ± this Net ÷ Required % saturates the heat ramp
# Where a heat cell's number flips from ink to white, as a share of the cap,
# on the short side and the covered side. COMPUTED by walking the diverging
# ramp (white overtakes ink at 62% toward SHORT, 83% toward COVERED — the two
# ends differ in lightness, so one threshold would misjudge one of them).
HEAT_INK_SWITCH = (-0.62, 0.83)


def pva_block(pva: dict | None) -> dict:
    """A health card's actual-vs-plan block as text, ready to draw.

    {"empty": md} when there is no usable history, else {"head": md, "rows":
    [{"label", "now", "ytd" (None when both figures are the same weeks),
    "tone" ("short"/"covered"/""), "suffix"}]}. Only SL carries a tone: beside
    a "Short" pill red has to keep meaning understaffed."""
    if not pva or not pva.get("ytd"):
        return {"empty": "Plan vs actual — **no complete ACD weeks yet**"}
    r, y, tgt = pva["recent"], pva["ytd"], pva["sl_target"]
    # With less history than the recent window both figures are the SAME
    # weeks — "+3% / +3%" would read as two findings that agree.
    same = bool(r) and r["weeks"] == y["weeks"]

    def f(v, fmt):
        if v is None or pd.isna(v):
            return "—"
        v = 0.0 if abs(v) < 0.5 else v      # no "-0s"
        return fmt.format(v)

    def row(label, key, fmt):
        return {"label": label, "now": f(r.get(key), fmt) if r else "—",
                "ytd": None if same else f(y.get(key), fmt), "tone": "", "suffix": ""}

    sl_now = (r or {}).get("sl", np.nan)
    tone = ""
    if pd.notna(sl_now) and pd.notna(tgt):
        tone = "short" if sl_now < tgt else "covered"
    sl_ytd = "—" if pd.isna(y.get("sl", np.nan)) else f"{y['sl']:.0f}%"
    sl = {"label": "SL", "now": "—" if pd.isna(sl_now) else f"{sl_now:.0f}%",
          "ytd": None if same else sl_ytd, "tone": tone,
          "suffix": "" if pd.isna(tgt) else f" · target {tgt:.0f}%"}
    head = (f'{y["weeks"]} complete wk' if same
            else f'**last {r["weeks"]} wk** / YTD {y["weeks"]} wk')
    return {"head": f"Actual vs plan · {head}",
            "rows": [row("Volume", "vol_pct", "{:+.0f}%"),
                     row("AHT", "aht_d", "{:+.0f}s"), sl]}


def _ev_service(scope: str | None, weeks: list[str], only: tuple | None = None) -> dict | None:
    """Service level & AHT, actuals vs. plan: {"table", "caption"}, or
    {"note"} when actuals are loaded but belong to another year, or None."""
    sw = _S().get("acd_weekly")
    if sw is None or sw.empty or "Actual SL %" not in sw.columns:
        return None
    # ONLY actual weeks inside THIS plan's horizon: the table groups the feed
    # rollup, so without the filter 2026 actuals sat under a 2027 plan's
    # targets (field report 2026-08-21).
    if sw[sw["Week"].isin(weeks)].empty:
        return {"note": (
            f"ℹ️ {sw['Week'].nunique()} ACD week(s) are loaded, but none fall "
            f"inside this plan's {_plan_year()} horizon — service actuals are "
            "judged only against the year they belong to. Switch the plan "
            "year to see them.")}
    sw = sw[sw["Week"].isin(weeks)]
    rows = []
    for l, g in sw.groupby("LOB"):
        if (scope is not None and l != scope) or (only is not None and l not in only):
            continue

        def wavg(col, wcol, g=g):
            if col not in g:
                return np.nan
            v, w = g[col], g[wcol].fillna(0)
            m = v.notna() & (w > 0)
            return float((v[m] * w[m]).sum() / w[m].sum()) if m.any() else np.nan
        _a = (_S().lobs.get(l) or {}).get("assumptions") or {}
        _dem = (_S().lobs.get(l) or {}).get("demand")
        _plan_aht = (float(pd.to_numeric(_dem["AHT (sec)"], errors="coerce").mean())
                     if _dem is not None and "AHT (sec)" in _dem else np.nan)
        rows.append({
            "LOB": l,
            # min_count=1 + float: an all-missing week must SHOW missing
            "Contacts (act)": float(g["Actual Contacts"].sum(min_count=1))
                              if "Actual Contacts" in g else np.nan,
            "SL% Target": float(_a.get("sl_target_pct")) if _a.get("sl_target_pct") else np.nan,
            "SL% Actual": wavg("Actual SL %", "Actual Contacts"),
            "Abandon %": wavg("Abandon %", "Actual Contacts"),
            "AHT Plan (sec)": _plan_aht,
            "AHT Actual (sec)": wavg("Actual AHT (sec)", "Actual Contacts"),
        })
    cols = ["Contacts (act)", "SL% Target", "SL% Actual", "SL Δ",
            "Abandon %", "AHT Plan (sec)", "AHT Actual (sec)", "AHT Δ"]
    if rows:
        svc = pd.DataFrame(rows).set_index("LOB")
        svc["SL Δ"] = svc["SL% Actual"] - svc["SL% Target"]
        svc["AHT Δ"] = svc["AHT Actual (sec)"] - svc["AHT Plan (sec)"]
        svc = svc[cols]
    else:
        svc = pd.DataFrame(columns=cols, index=pd.Index([], name="LOB"), dtype=float)
    if "Days Covered" in sw:   # full = the queue's MODAL norm, never 7
        _n = (sw.groupby("LOB")["Days Covered"].transform(lambda x: x.mode().max())
              - _holiday_allowance(sw["Week"]))
        partial = int((sw["Days Covered"] < _n).sum())
    else:
        partial = 0
    cap = (f"Contact-weighted across {sw['Week'].nunique()} ACD week(s) "
           "inside this plan's horizon. "
           "SL% = contacts answered within threshold ÷ offered; "
           "AHT includes hold time. AHT Plan is the LOB's own assumption.")
    if partial:
        cap += (f" ⚠️ {partial} LOB-week(s) cover fewer days than their "
                "queue's normal week — treat these figures as directional.")
    return {"table": svc, "caption": cap}


def _ev_health(scope: str | None) -> list[str]:
    """The data-health band's statements (Markdown bold)."""
    sw = _S().get("acd_weekly")
    if sw is not None and not sw.empty and scope is not None and "LOB" in sw.columns:
        sw = sw[sw["LOB"] == scope]     # coverage for the line being looked at
    bits = []
    if sw is not None and not sw.empty:
        if "Days Covered" in sw:   # full = the queue's MODAL norm, never 7
            _n = (sw.groupby("LOB")["Days Covered"].transform(lambda x: x.mode().max())
                  - _holiday_allowance(sw["Week"]))
            full = int((sw["Days Covered"] >= _n).sum())
        else:
            full = 0
        bits.append(f"ACD actuals: **{sw['Week'].nunique()} wk** loaded"
                    + (f" (**{full}** full)" if full < sw["Week"].nunique()
                       else " (all full)"))
    else:
        bits.append("ACD actuals: **not loaded** — plan is unreconciled")
    _perf_line = _feed_perf_line()
    if _perf_line:
        bits.append(_perf_line)
    if _S().get("_feed_errors"):
        bits.append(f"⚠️ feed auto-load hit **{len(_S()['_feed_errors'])}"
                    f"** error(s) — open {_real_data(False)} for details")
    ms = float(_S().get("members_start", 0) or 0)
    me = members_year_end()
    bits.append(f"Member base **{ms:,.0f} → {me:,.0f}**")
    return bits


def _argmin_finite(a, within=None) -> int:
    """Index of the lowest FINITE value (0 when there is none). A week with no
    requirement at all (blank AHT on the workload basis) is NaN, and a plain
    argmin lands on it. `within` (a mask) keeps the search to those weeks."""
    a = np.asarray(a, dtype=float)
    if within is not None:
        a = np.where(within, a, np.nan)
    return int(np.argmin(np.where(np.isfinite(a), a, np.inf))) if len(a) else 0


def executive_view(scope: str | None = None, plans: dict | None = None,
                   channel: str | None = None) -> dict | None:
    """Everything the Executive View shows, for one LOB (`scope`) or all.

    None when the scoped LOB is not in the plan. `plans` may be passed when
    the caller already computed them (they must be this scope's).

    `channel` (one of `channel_scopes()`) matters only for the all-lines view
    of a plan with both phone and chat lines: it picks which lines are added
    up, phones unless told otherwise. Every figure, the published-version
    baseline, the actuals and the service table follow the same set."""
    S = _S()
    only = None                       # the lines an all-lines view adds up
    words = "LOBs"
    if scope is None and channel_scopes(S.lobs):
        _names = channel_names(channel, S.lobs)
        words = channel_words(channel, S.lobs)
        if len(_names) < len(S.lobs):
            only = tuple(_names)
    if plans is None:
        plans = {l: compute_plan(d) for l, d in S.lobs.items()
                 if scope is None or l == scope}
    if only is not None:
        plans = {l: p for l, p in plans.items() if l in only}
    if not plans:
        return None
    lobs = list(plans)
    first = next(iter(plans.values()))
    weeks = first["Week"].tolist()
    wk_lbl = [w[5:] for w in weeks]                      # MM-DD

    cons_req = sum(p["Required FTE"].to_numpy() for p in plans.values())
    cons_stf = sum(p["Staffed FTE"].to_numpy() for p in plans.values())
    cons_net = cons_stf - cons_req
    # The position is judged from this week on; weeks already past are counted
    # apart (`outlook_mask`). The chart, the heat table and the averages are
    # the whole year's.
    ahead = outlook_mask(weeks)
    n_ahead = int(ahead.sum())
    window = "" if ahead.all() else OUTLOOK_WORDS
    worst_i = _argmin_finite(cons_net, ahead)
    worst_net = float(cons_net[worst_i]) if ahead[worst_i] else float("nan")
    weeks_under = int((cons_net[ahead] < 0).sum())
    past_under = int((cons_net[~ahead] < 0).sum())
    # Weeks with forecast contacts and no AHT compute as needing nobody. That
    # is a missing input, not a staffing position: such a week is never
    # counted or drawn as covered (independent verification 2026-12-11).
    gaps = {}
    for _l, _p in plans.items():
        _d = S.lobs.get(_l) if isinstance(S.get("lobs"), dict) else None
        if _d is None:
            continue
        try:
            _m = aht_gap_mask(_d, _p)
        except Exception:                   # noqa: BLE001
            continue
        if len(_m) == len(weeks) and _m.any():
            gaps[_l] = _m
    gap_any = (np.any(list(gaps.values()), axis=0) if gaps
               else np.zeros(len(weeks), dtype=bool))
    coverage = float(((cons_net >= 0) & ~gap_any)[ahead].mean() * 100)

    def _gap_words(masks: dict) -> str:
        return "; ".join(
            f"{_l} ({int(_m.sum())} wk, from the week of "
            f"{week_words(weeks[int(np.flatnonzero(_m)[0])])})" for _l, _m in masks.items())
    # The verdict is about the weeks ahead. A line whose AHT is missing only in
    # weeks already past is said beside it, in words that say so.
    gaps_ahead = {_l: _m & ahead for _l, _m in gaps.items() if (_m & ahead).any()}
    gaps_past = {_l: _m for _l, _m in gaps.items() if _l not in gaps_ahead}

    act = collab.read_active(_scen(), _plan_year())
    lock = collab.read_lock(_scen(), _plan_year())
    n_weeks = int(S.get("n_weeks") or len(weeks))

    # ---- verdict pills ---------------------------------------------------
    caption = ((f"{lobs[0]} only" if scope else f"{len(lobs)} {words}")
               + f" · {n_weeks}-week horizon"
               + (f" · position judged {window} ({n_ahead} week(s) left)" if window else ""))
    _live = bool(lock) and not collab.lock_is_stale(lock)
    pills = [(f"Plan v{act['version']} · {act['name']}" if act
              else "Unpublished working plan", "blue"),
             (f"{lock['user']} editing" if _live else "Plan unlocked",
              "amber" if _live else "green")]
    # A consolidated surplus can hide an LOB shortfall — FTE is not fungible
    # across skills, so the verdict checks every LOB, not just the sum.
    nets = {l: pd.to_numeric(p["Net FTE"], errors="coerce").to_numpy(dtype=float)
            for l, p in plans.items() if float(p["Required FTE"].mean()) > 0}
    per_lob = {}
    for l, _net in nets.items():
        _i = _argmin_finite(_net, ahead)
        per_lob[l] = (float(_net[_i]) if ahead[_i] else float("nan"), _i)
    short_lobs = [l for l, (m, _) in per_lob.items() if m < 0]
    # weeks behind us in which any of these lines was short on its own
    past_short = past_short_words(
        int(np.any([_net[~ahead] < 0 for _net in nets.values()], axis=0).sum()) if nets else 0,
        any_line=len(plans) > 1)
    if short_lobs:
        worst_lob = min(short_lobs, key=lambda l: per_lob[l][0])
        wl_net, wl_i = per_lob[worst_lob]
        pills.append((f"Short: {', '.join(short_lobs)}", "pink"))
        box = ("Worst LOB Net", f"{wl_net:+.1f}",
               f"FTE · {worst_lob} · wk {wk_lbl[wl_i]}")
        # Lead with the line, the size and the week: that is the sentence a
        # planner says out loud. What the lines add up to comes second, and
        # is labelled as the combined view it is (UX review 2026-12-10).
        _others = len(short_lobs) - 1
        verdict = (f"{worst_lob} is {abs(wl_net):.1f} FTE short the week of "
                   f"{week_words(weeks[wl_i])}"
                   + (f" · {_others} other line(s) also run short" if _others else ""))
        if scope is None and len(lobs) > 1:
            verdict += (f" · all {words} combined: short in {weeks_under} week(s)"
                        if weeks_under else f" · all {words} combined still cover")
        if past_short:
            verdict += f" · plus {past_short}"
    else:
        box = (("Worst-Week Net", f"{worst_net:+.1f}", f"FTE · wk of {wk_lbl[worst_i]}")
               if np.isfinite(worst_net) else
               ("Worst-Week Net", "—", "no week has a requirement to compare"))
        verdict = (("Coverage holds " + (window if past_short or gaps_past else "across the horizon"))
                   if weeks_under == 0
                   else f"Coverage breaks in {weeks_under} week(s) — deepest "
                        f"{worst_net:+.1f} FTE (week of {wk_lbl[worst_i]})")
        if past_short:
            verdict += f" · {past_short}"
    _vtone = "pink" if (short_lobs or weeks_under) else "green"
    if gaps_past:
        pills.append((f"No AHT in weeks already past that have forecast contacts: "
                      f"{_gap_words(gaps_past)}", "amber"))
    if gaps_ahead:
        _gv = (f"Coverage cannot be read for {_gap_words(gaps_ahead)}: no AHT in weeks that "
               "have forecast contacts")
        if _vtone == "green":
            verdict, _vtone = _gv, "amber"      # never "Coverage holds" over a gap
        else:
            pills.append((_gv, "amber"))
    pills.append((verdict, _vtone))
    pills.append((f"{box[0]} {box[1]} · {box[2]}", _vtone))
    # Drift from the locked budget: only at CONSOLIDATED scope — beside one
    # LOB's numbers it would read as that LOB's drift. Same for one channel:
    # the drift is the whole plan's.
    if scope is None and only is None:
        _bd = budget_drift_headline()
        if _bd:
            _req = _bd["req"]
            pills.append(
                (f"vs budget v{_bd['version']}: Required {_req:+.1f} FTE · "
                 f"Contacts {_bd['contacts']:+,.0f}",
                 "amber" if abs(_req) >= 1.0 else "green"))

    # ---- headline tiles: what we forecast, what actually happened --------
    ref = _reference_metrics(scope, only)
    cons_fcst = sum(p["Forecast (final)"].to_numpy() for p in plans.values())
    cons_hc = sum(p["Production HC"].to_numpy() for p in plans.values())
    # "Now" is the week we are in: the first that has not fully elapsed.
    now_i = min(int(_weeks_passed(weeks).sum()), len(weeks) - 1)
    fcst_total = float(cons_fcst.sum())
    _fd = (fcst_total - ref["fcst_total"]) if (ref and ref.get("fcst_total")) else None
    hc_now = float(cons_hc[now_i])
    _ref_hc = (ref.get("hc") if ref else None)
    _hd = (hc_now - _ref_hc[now_i]) if (_ref_hc and len(_ref_hc) == len(weeks)) else None

    act_vol = _bench_series("acd_weekly", "Actual Contacts", scope if only is None else only, weeks)
    if act_vol is not None:
        _av = pd.to_numeric(act_vol, errors="coerce").dropna()
        act_vol = (float(_av.sum()), int(len(_av))) if len(_av) else None
    aht = _org_actual_aht(lobs, weeks)
    attr = _org_measured_attrition(plans)
    # Say WHICH gap it is: no feed at all, or a feed whose export simply
    # lacks the volume / handle-time columns.
    _swk = S.get("acd_weekly")
    _no_feed = ("no ACD actuals loaded" if _swk is None or _swk.empty
                else "not in the ACD export")
    tiles_actual = [
        {"label": "Forecast Volume", "value": _compact(fcst_total),
         "sub": f"{fcst_total:,.0f} contacts · {len(weeks)} wks",
         "delta": (f"{_fd / 1000:+,.0f}k" if _fd is not None and abs(_fd) >= 500
                   else ("· 0" if _fd is not None else None)),
         "delta_tone": "",
         "spark": list(cons_fcst), "spark_role": "demand"},
        {"label": "Actual Volume",
         "value": _compact(act_vol[0]) if act_vol else "—",
         "sub": (f"{act_vol[0]:,.0f} contacts · {act_vol[1]} wk(s) measured"
                 if act_vol else _no_feed),
         "sub_warn": act_vol is None},
        {"label": "Actual AHT", "value": f"{aht[0]:,.0f}s" if aht else "—",
         "sub": (f"contact-weighted · {aht[1]} wk(s)" if aht else _no_feed),
         "sub_warn": aht is None},
        {"label": "Production HC", "value": f"{hc_now:,.1f}",
         "sub": f"week of {wk_lbl[now_i]} · {scope or ('all ' + words)}",
         "delta": (f"{_hd:+.1f}" if _hd is not None and abs(_hd) >= 0.05
                   else ("· 0" if _hd is not None else None)),
         "delta_tone": ("good" if (_hd or 0) > 0 else "bad") if _hd else "",
         "spark": list(cons_hc), "spark_role": "supply"},
        # ANNUALIZED, and the sub shows the arithmetic: "42.6%" on 53
        # departures reads like a mistake until you can see it is
        # 53 ÷ (216 × 30 wks) × 52 (field question 2026-07-30).
        {"label": "Attrition (annualized)",
         "value": f"{attr['pct']:.1f}%" if attr else "—",
         "sub": ((f"{attr['departures']:,.0f} left over {attr['weeks']} wk(s), "
                  f"avg {attr['avg_at_risk']:,.0f} at risk"
                  + ("" if attr["weeks"] >= ATTR_MIN_WEEKS
                     else f" — under {ATTR_MIN_WEEKS}, treat as noise")
                  + (f" · ⚠ {attr['blank_elapsed']} elapsed wk(s) blank, "
                     "which inflates this"
                     if attr["blank_elapsed"] else ""))
                 if attr else "no departures recorded yet"),
         "sub_warn": (attr is None or attr["weeks"] < ATTR_MIN_WEEKS
                      or bool(attr["blank_elapsed"]))},
    ]

    # ---- plan tiles, with Δ vs the last published version -----------------
    def _delta(cur, prev, better, fmt="{:+.1f}"):
        if prev is None:
            return None, ""
        d = cur - prev
        if abs(d) < 0.05:
            return "· 0", ""
        if better is None:                      # direction is neutral (demand)
            return fmt.format(d), ""
        return fmt.format(d), ("good" if (d > 0) == (better == "up") else "bad")

    d1 = _delta(float(cons_req.mean()), ref and ref["avg_req"], None)
    d2 = _delta(float(cons_stf.mean()), ref and ref["avg_stf"], "up")
    d3 = _delta(coverage, ref and ref["coverage"], "up", "{:+.0f}pt")
    d4 = _delta(float(weeks_under), ref and ref["weeks_short"], "down", "{:+.0f}")

    # numpy's mean does NOT skip NaN, so one missing week in one line would
    # blank an org-wide tile; say how many weeks are missing instead.
    def _stat(arr, fmt="{:.1f}"):
        a = np.asarray(arr, dtype=float)
        bad = int(np.isnan(a).sum())
        if bad == len(a):
            return "—", "no weeks with data", True
        if bad:
            return (fmt.format(np.nanmean(a)),
                    f"{bad} week(s) missing — excluded", True)
        return fmt.format(a.mean()), "", False

    _sv_req, _sub_req, _w_req = _stat(cons_req)
    _sv_stf, _sub_stf, _w_stf = _stat(cons_stf)
    # These two are judged on the SUM of the lines. A surplus in one line
    # cannot staff another, so beside "Short: <line>" an unlabelled
    # "Coverage 100% / Weeks short 0" read as a contradiction.
    _combined = scope is None and len(lobs) > 1
    _comb = f" · all {words} combined" if _combined else ""
    _comb_sub = (f"{len(short_lobs)} line(s) short on their own"
                 if _combined and short_lobs else "")
    _gap_ahead = int(gap_any[ahead].sum())
    if _gap_ahead:
        _comb_sub = ((_comb_sub + " · ") if _comb_sub else "") + (
            f"{_gap_ahead} week(s) have contacts but no AHT — "
            "not counted as covered")

    def _sub(*bits):
        return " · ".join(b for b in bits if b)
    tiles_plan = [
        {"label": "Avg Required", "value": _sv_req,
         "sub": _sub_req, "sub_warn": _w_req,
         "delta": d1[0], "delta_tone": d1[1],
         "spark": list(cons_req), "spark_role": "demand"},
        {"label": "Avg Staffed", "value": _sv_stf,
         "sub": _sub_stf, "sub_warn": _w_stf,
         "delta": d2[0], "delta_tone": d2[1],
         "spark": list(cons_stf), "spark_role": "supply"},
        {"label": "Coverage" + _comb, "value": f"{coverage:.0f}%",
         "sub": _sub(window, _comb_sub), "sub_warn": bool(_comb_sub),
         "delta": d3[0], "delta_tone": d3[1],
         "spark": list(cons_net), "spark_role": "covered"},
        {"label": "Weeks Short" + _comb, "value": f"{weeks_under}",
         "sub": _sub(window + (f", {past_under} already past" if past_under else ""), _comb_sub),
         "sub_warn": bool(_comb_sub),
         "delta": d4[0], "delta_tone": d4[1],
         "spark": list(-cons_net), "spark_role": "short"},
    ]
    ref_caption = (f"Δ chips compare the working plan to published "
                   f"**v{ref['version']}**. Sparklines show the {len(weeks)}-week shape."
                   + (f" On both sides, Coverage and Weeks Short count {window}." if window else "")
                   if ref else None)

    # ---- heat: who is short, and when -------------------------------------
    # Colour is RELATIVE depth — Net ÷ Required — so a small team's shortfall
    # reads as deep as it is for them; the number in the cell stays absolute.
    heat = pd.concat([
        pd.DataFrame({"Week": weeks, "LOB": l, "Net FTE": p["Net FTE"],
                      "Required": p["Required FTE"]})
        for l, p in plans.items()])
    _hr = heat["Required"].to_numpy(dtype=float)
    _hn = heat["Net FTE"].to_numpy(dtype=float)
    heat["Short %"] = np.where(_hr > 0, _hn / np.where(_hr > 0, _hr, 1.0) * 100, 0.0)
    for _l, _m in gaps.items():
        # no figure and no colour: a blank cell, not a surplus
        _rows = (heat["LOB"] == _l).to_numpy() & np.tile(_m, len(plans))
        heat.loc[_rows, "Net FTE"] = np.nan
        heat.loc[_rows, "Short %"] = 0.0

    # ---- per-LOB health cards ------------------------------------------------
    cards = []
    for l, p in plans.items():
        req = p["Required FTE"]
        net = pd.to_numeric(p["Net FTE"], errors="coerce").to_numpy(dtype=float)
        avg_req = float(req.mean())
        wi = _argmin_finite(net, ahead)
        min_net = float(net[wi]) if ahead[wi] else float("nan")
        cov = float((net[ahead] >= 0).mean() * 100)
        behind = past_short_words(int((net[~ahead] < 0).sum())) if avg_req > 0 else ""
        c_attr = float(p["Attrition"].sum()) + float(p["Attrition — PT"].sum())
        grads = float(p["NH Grads"].sum())
        if avg_req <= 0:
            pill, tone = "No demand entered", ""
        elif min_net < 0:
            pill, tone = f"Short — {int((net[ahead] < 0).sum())} wk(s)", "pink"
        elif min_net < 0.05 * avg_req:
            pill, tone = "Tight — thin buffer", "amber"
        else:
            pill, tone = "Covered", "green"
        if l in gaps_ahead and tone in ("green", ""):
            pill, tone = f"Check AHT — {int(gaps_ahead[l].sum())} wk(s)", "amber"
        cards.append({
            "lob": l, "subtitle": (f"{n_ahead} of {n_weeks} weeks left" if window
                                   else f"{n_weeks}-week outlook"),
            "pill": pill, "tone": tone,
            "lines": [
                (f"Worst week **{min_net:+.1f}** FTE (wk {wk_lbl[wi]}) · "
                 if np.isfinite(min_net) else "No week has a requirement to compare · ") +
                f"coverage **{cov:.0f}%**" + (f" · plus {behind}" if behind else ""),
                f"Avg required **{avg_req:.1f}** vs staffed "
                f"**{float(p['Staffed FTE'].mean()):.1f}**",
                f"{display_label('Attrition')} **−{c_attr:.1f}** vs NH grads **+{grads:.1f}** "
                f"{'⚠️ pipeline behind' if grads < c_attr and avg_req > 0 else ''}"]
            + ([f"⚠️ **{int(gaps[l].sum())}** week(s) have forecast contacts and no "
                f"AHT (from the week of "
                f"{week_words(weeks[int(np.flatnonzero(gaps[l])[0])])}) — they "
                "compute as needing nobody"] if l in gaps else []),
            # The lines above are the FORWARD outlook; this is measured past.
            "pva": pva_block(_plan_vs_actual(l, p))})

    # ---- supply engine: is hiring keeping up with attrition? ------------------
    supply = pd.DataFrame({
        "Week": weeks,
        "NH Grads": sum(p["NH Grads"].to_numpy() for p in plans.values()),
        # Departures are departures: FT walk + PT walk.
        "Attrition": -sum(p["Attrition"].to_numpy() + p["Attrition — PT"].to_numpy()
                          for p in plans.values())})

    return {
        "scope": scope, "scope_name": ("all lines of business" if words == "LOBs" else "all " + words)
        if scope is None else scope,
        # which lines the totals leave out ("" when none) — both apps show it
        "channel_note": channel_note(channel, S.lobs) if scope is None else "",
        "lobs": lobs, "weeks": weeks, "plans": plans,
        # Where a planner should look first: the line with the deepest
        # shortfall and its week (None when every line covers).
        "worst_lob": worst_lob if short_lobs else None,
        "worst_week": weeks[wl_i] if short_lobs else None,
        "caption": caption, "pills": pills,
        "tiles_actual": tiles_actual, "tiles_plan": tiles_plan,
        "ref_caption": ref_caption,
        "heat": heat, "heat_cap": HEAT_CAP_PCT,
        "net": np.asarray(cons_net, dtype=float),
        "cards": cards, "supply": supply,
        "service": _ev_service(scope, weeks, only),
        "health": _ev_health(scope),
        "health_tail": ("A plan reconciled against nothing is a guess — load actuals "
                        + ("in " if _S().get("_app_name") == "desktop" else "on ")
                        + f"{_real_data()}."),
    }
