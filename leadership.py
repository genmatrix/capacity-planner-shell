"""The leadership report: one HTML file for senior leadership, for chosen lines
of business and chosen weeks (user, 2026-12-30: "a button that would export a
dynamic HTML of whatever LOB I choose ... net FTE, requirements, demand versus
supply ... and when agents will be hitting production ... less is more").

Both apps offer the same export window and call the same functions here, so
the file is byte for byte the same whichever app wrote it. Every figure comes
from `engine.compute_plan`; this module cuts it to the chosen weeks, writes the
sentences and draws the page. No Streamlit, no Qt, no altair.

Rules that are decisions, not defaults:
  * Only the chosen weeks and lines go into the file. Earlier weeks are there
    as averages only.
  * The position is judged on `engine.outlook_mask`: the weeks still ahead, or
    all of them once the range is over.
  * A week with forecast contacts and no usable handle time has an UNKNOWN
    requirement. It is never counted or drawn as covered.
  * Phone and chat lines are never added together.
  * Anything unpublished carries a banner. Leadership never sees the word
    Sandbox: the plan goes by the name typed in the export window.
  * Everything is drawn here, not by the page's script, so a mail viewer that
    blocks scripts still shows the report; it only loses the clicking.
"""
from __future__ import annotations

import html
import json
import math
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import collab
import engine
import palette as P

TITLE = "Leadership report"
INTRO = ("One HTML file for senior leadership: the headline, Net FTE, demand and supply, and when "
         "new agents reach production. Only the lines and weeks you pick go into it. The plan is "
         "not changed.")
PLAN_LABEL = "Plan to report"
PLAN_HELP = ("The published plan, the plan you have open, or a what-if you saved. Anything not "
             "published carries a banner saying so. The app holds your draft or a Sandbox, never "
             "both: to compare the two, save the Sandbox as a what-if first.")
CMP_LABEL = "Compare it with"
CMP_HELP = ("The weeks before: as many earlier weeks as you report on, never fewer than four. "
            "In January they come from last year's published plan.")
NAME_LABEL = "Name leadership will see for it"
NAME_HELP = ("Leadership never sees the word Sandbox. Left blank, the report says \"the "
             "what-if\". Exporting also saves the Sandbox to your what-ifs under this name, so "
             "you can open exactly what they saw.")
NOTE_LABEL = "Your note to leadership (optional)"
EXPORT_LABEL = "Export HTML file"
NAME_MAX, NOTE_MAX = 60, 600
MIN_BEFORE = 4                    # one holiday week must not stand in for "normal"
TIGHT_SHARE = 0.05                # under 5% of the requirement to spare reads as tight

_MON = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_LONG = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
         "October", "November", "December")
_QUARTERS = ("January to March", "April to June", "July to September", "October to December")


# ---- words and figures ------------------------------------------------------------------
def _d(iso) -> date:
    return date.fromisoformat(str(iso)[:10])


def _md(d: date) -> str:
    return f"{_MON[d.month - 1]} {d.day}"


def _wk(iso) -> str:
    return _md(_d(iso))


def _end(iso) -> str:
    return _md(_d(iso) + timedelta(days=6))


def _ok(v) -> bool:
    return v is not None and math.isfinite(v)


def _r1(v) -> float:
    return float(f"{v:.1f}")


def _n1(v) -> str:
    return "—" if not _ok(v) else f"{v:,.1f}".replace("-", "−")


def _sg(v) -> str:
    """A signed figure, printed the way the plan grid prints Net FTE."""
    return "—" if not _ok(v) else ("0.0" if v == 0 else f"{v:+,.1f}".replace("-", "−"))


def _half_up(v) -> int:
    return int(math.floor(float(v) + 0.5))


def _pl(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _up(s: str) -> str:
    return s[:1].upper() + s[1:]


def _list(items) -> str:
    items = list(items)
    return "".join(items) if len(items) < 2 else ", ".join(items[:-1]) + " and " + items[-1]


def _mean(vals):
    v = [x for x in vals if _ok(x)]
    return sum(v) / len(v) if v else None


def _by(v: float) -> str:
    """"17.3 FTE". A real shortage too small to print is never "0.0 FTE"."""
    v = abs(v)
    return "less than 0.1 FTE" if 0 < v < 0.05 else f"{_n1(v)} FTE"


def _holiday(d: date) -> str:
    """The holiday a closure date stands for, observed days included. The team's
    closure list holds dates only."""
    nth = (d.day - 1) // 7 + 1
    last = (d + timedelta(days=7)).month != d.month
    m, w = d.month, d.weekday()
    for off in (0, 1, -1):                    # the day itself, then an observed Friday or Monday
        x = d + timedelta(days=off)
        if off and not ((off == 1 and w == 4) or (off == -1 and w == 0)):
            continue
        fixed = {(1, 1): "New Year's Day", (6, 19): "Juneteenth", (7, 4): "Independence Day",
                 (11, 11): "Veterans Day", (12, 25): "Christmas Day"}.get((x.month, x.day))
        if fixed:
            # Christmas Eve on a Friday is Christmas Eve, not an observed Christmas
            if off == 1 and (m, d.day) in ((12, 24), (12, 31)):
                continue
            return fixed
    if (m, d.day) in ((12, 24), (12, 31)):
        return "Christmas Eve" if d.day == 24 else "New Year's Eve"
    if w == 0:
        if m == 1 and nth == 3:
            return "Martin Luther King Jr. Day"
        if m == 2 and nth == 3:
            return "Presidents' Day"
        if m == 5 and last:
            return "Memorial Day"
        if m == 9 and nth == 1:
            return "Labor Day"
        if m == 10 and nth == 2:
            return "Columbus Day"
    if m == 11 and w == 3 and nth == 4:
        return "Thanksgiving"
    if m == 11 and w == 4 and (d - timedelta(days=1)).day in range(22, 29):
        return "The day after Thanksgiving"
    return "A closure"


# ---- a plan as this report reads it ------------------------------------------------------
def _floats(s) -> list:
    v = pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(dtype=float)
    return [float(x) if math.isfinite(x) else None for x in v]


def _classes(d: dict, weeks: list[str]) -> list[dict]:
    """Every class the plan counts: the weeks it starts, enters nesting and
    reaches production (as week numbers; one past year-end is still named) and
    how many it adds (`n`, not rounded: see `_heads`). The engine's own rules,
    row by row."""
    nh = engine.class_frame(d.get("nh"))
    if nh is None or nh.empty:
        return []
    w0 = _d(weeks[0])
    ext = [(w0 + timedelta(weeks=i)).isoformat() for i in range(len(weeks) + 60)]
    idx = {w: i for i, w in enumerate(ext)}
    ramp = int(pd.to_numeric(d["assumptions"].get("ramp_weeks", 0), errors="coerce") or 0)
    out = []
    for i in range(len(nh)):
        row = nh.iloc[[i]]
        r = nh.iloc[i]
        if r.get("Class Start Week") not in weeks:
            continue
        stage = engine.class_stage_weeks(r, ext, idx)
        n = float(engine.nh_production_adds(ext, row).sum())
        if stage is None or n < 0.05:
            continue
        s0, nest, land = stage
        out.append({"start": s0, "nest": nest, "land": land, "size": _half_up(engine.class_size(r)),
                    "n": n, "ramp": ramp, "week": ext[land]})
    return out


def _plan_rows(lobs: dict, today: date | None = None) -> dict:
    """{"weeks", "lines": {name: rows}} for parsed LOBs. `req` is None where the
    requirement is unknown and 0 where nothing is forecast (the all-lines
    grid's rule). `today`: see `engine.compute_plan`."""
    lines, weeks = {}, []
    for name, d in lobs.items():
        p = engine.compute_plan(d, today=today)
        weeks = p["Week"].astype(str).tolist()
        n = len(weeks)
        try:
            gap = engine.aht_gap_mask(d, p)
        except Exception:                     # noqa: BLE001 — cannot judge = unknown
            gap = np.ones(n, dtype=bool)
        fc = _floats(p["Forecast (final)"])
        req = [None if gap[i] else (v if v is not None else (None if (fc[i] or 0) > 0 else 0.0))
               for i, v in enumerate(_floats(p["Required FTE"]))]
        a = d["assumptions"]
        lines[name] = {
            "channel": engine.line_channel(d), "fc": [v or 0.0 for v in fc], "req": req,
            "stf": _floats(p["Staffed FTE"]), "tr": [v or 0.0 for v in _floats(p["Transfers +/-"])],
            "cls": _classes(d, weeks), "paid": float(a.get("paid_hours_per_week", 40.0) or 40.0),
            "open": float(a.get("open_hrs_week", 60.0) or 0.0),
            "sl": float(a.get("sl_target_pct", 80.0) or 80.0)}
    return {"weeks": weeks, "lines": lines}


@engine._cache("data", max_entries=32)
def _stored_rows(scen_dir: str, fname: str, day: str, closures: str):
    """A stored version or what-if. The file never changes, but the plan worked
    out from it does (closures, elapsed weeks), so both are in the key. No `day`
    = as it read when it was published, which is what a budget's figures are."""
    snap = engine._cached_snapshot(scen_dir, fname)
    if snap is None:
        raise engine._SnapshotUnreadable(fname)       # not remembered: it may only be the share
    day = day or str(snap.get("published_at") or "")[:10]
    return _plan_rows(engine._payload_lobs(snap), _d(day) if day else None)


def _file_rows(fname: str | None, approved: bool = False) -> dict | None:
    if not fname:
        return None
    try:
        return _stored_rows(str(engine._scen()), str(fname),
                            "" if approved else engine._today().isoformat(),
                            engine._closures_key())
    except engine._SnapshotUnreadable:
        return None


def _open_differs(act: dict | None) -> bool:
    """Does the open plan hold anything the published version (`act`) does not?"""
    S = engine._S()
    base = S.get("_safe_payload")
    if base is None:
        return not S.get("_capture_safe")
    try:
        cur = engine._serialize_lobs()
        if engine.diff_payloads(base, cur):
            return True
        # Saved as a what-if it is stored safely, and still not what is
        # published. Only against the version it was loaded from: a colleague's
        # newer one would make an untouched plan look edited.
        if not act or S.get("loaded_version") != act.get("version"):
            return False
        file, seen = str(act.get("file", "")), S.get("_lead_base")
        if not seen or seen[0] is not base or seen[1] != file:       # neither side changes
            live = engine._cached_snapshot(str(engine._scen()), file)
            seen = (base, file, live is not None and bool(engine.diff_payloads(live, base)))
            S["_lead_base"] = seen
        return seen[2]
    except Exception:                         # noqa: BLE001 — cannot tell: offer it
        return True


# ---- what the export window offers --------------------------------------------------------
def own_data() -> bool:
    """Do the measured contacts come from the team's own export? The sample
    data never goes to leadership. It looks at the team folder, so a window asks
    once, when it opens."""
    try:
        return engine._feed_source("acd", engine.load_data_paths())[1] != "sample"
    except Exception:                         # noqa: BLE001 — cannot tell whose data it is
        return False


def plan_choices(own: bool | None = None, fresh: bool = False) -> dict:
    """{"plans": [{"id", "label", "kind", ...}], "budget": {...} | None,
    "notice": str, "own", "who"} for the plan year on screen. The published plan
    comes first. The open plan is listed when it is a Sandbox, holds unpublished
    work, or nothing has been published yet. `own` is `own_data()` when the
    window has already asked; `fresh` reads what is published NOW, for the
    moment of the export."""
    S, year = engine._S(), engine._plan_year()
    out, notice = [], ""
    if fresh:
        collab.new_run()
        collab.read_active_fresh(engine._scen(), year)
    act = collab.read_active(engine._scen(), year)
    if act:
        v = act.get("version")
        if engine._cached_snapshot(str(engine._scen()), str(act.get("file", ""))) is None:
            notice = (f"The published {year} plan (version {v}) could not be read, so it is not "
                      "offered. Check that the share is connected.")
        else:
            out.append({"id": "pub", "label": f"Published plan, version {v}", "kind": "pub",
                        "version": v, "file": act.get("file"),
                        "saved": str(act.get("published_at") or "")})
    elif collab.pointer_state(engine._scen(), year)[0] == "unreadable":
        notice = (f"The published {year} plan could not be read, so it is not offered. Check that "
                  "the share is connected.")
    if S.get("sandbox"):
        out.append({"id": "open", "label": "My Sandbox plan (what-if)", "kind": "whatif",
                    "open": True})
    elif not act and not notice:
        out.append({"id": "open", "label": "The plan on screen (not published yet)",
                    "kind": "draft", "open": True})
    elif _open_differs(act):
        out.append({"id": "open", "label": "My working draft", "kind": "draft", "open": True})
    n = int(S.get("n_weeks") or 0)
    for j in collab.personal_snapshots(engine._scen(), S.get("user")):
        # weeks have to line up, so another year or another length is not offered
        if engine._payload_year(j) != year or int(j.get("n_weeks") or 0) != n:
            continue
        saved = str(j.get("published_at") or "")
        name = str(j.get("name") or "what-if")
        out.append({"id": "file:" + j["_file"], "kind": "whatif", "file": j["_file"],
                    "name": name, "saved": saved,
                    "label": f"What-if: {name}" + (f", {_wk(saved)}" if len(saved) >= 10 else "")})
    budget = None
    b = collab.read_budget(engine._scen(), year)
    if b and b.get("file"):
        budget = {"id": "budget", "label": "Approved budget", "kind": "budget", "file": b["file"]}
    return {"plans": out, "budget": budget, "notice": notice,
            "own": own_data() if own is None else own, "who": P.identity()}


def changed(shown: dict | None, now: dict, *ids) -> str:
    """What to say when a picked plan is not the one the window showed: a
    colleague published, or a new budget was approved, while it was open. ""
    when nothing moved, or when it cannot be told (the share is away: the plan
    shown is still the one written, under its own version number)."""
    if not shown or now["notice"]:
        return ""

    def files(c):
        return {p["id"]: p.get("file") for p in [*c["plans"], *([c["budget"]] if c["budget"] else [])]}
    was, new = files(shown), files(now)
    moved = [i for i in ids if i in was and i in new and was[i] != new[i]]
    if "pub" in moved:
        v = next(p["version"] for p in now["plans"] if p["id"] == "pub")
        what = f"Version {v} was published"
    elif moved:
        what = "Another budget was approved"
    else:
        return ""
    return (f"{what} while this window was open. The report now uses it: check the headline, then "
            "export again.")


def comparisons(choices: dict, plan: str) -> list[tuple[str, str]]:
    """(id, label) of everything `plan` can be compared with — never itself."""
    out = [("before", "The weeks before")]
    if choices["budget"]:
        out.append(("budget", choices["budget"]["label"]))
    out += [(p["id"], p["label"]) for p in choices["plans"] if p["id"] != plan]
    return out + [("none", "Nothing")]


def default_comparison(choices: dict, plan: str) -> str:
    """The published plan starts on the weeks before; anything else on the
    published plan."""
    has_pub = any(p["id"] == "pub" for p in choices["plans"])
    return "pub" if plan != "pub" and has_pub else "before"


def next_comparison(choices: dict, plan: str, now: str | None) -> str:
    """What the comparison becomes when the plan to report changes: kept while it
    still makes sense, else that plan's own starting point."""
    if now in [i for i, _l in comparisons(choices, plan)] and not (now == "before" and plan != "pub"):
        return now
    return default_comparison(choices, plan)


def has_sandbox(choices: dict, *ids) -> bool:
    """Is the open Sandbox one of these plans? Then the window asks for its name."""
    return any(p["id"] in ids and p.get("open") and p["kind"] == "whatif"
               for p in choices["plans"])


def line_choices(line: str | None = None, scope: str | None = None) -> list[tuple[str, str, bool]]:
    """(name, label, ticked) for the export window, starting on what is on
    screen: `line`, or every line the all-lines view adds up."""
    lobs = engine._S().lobs
    mixed = len({engine.line_channel(d) for d in lobs.values()}) > 1
    on = [line] if line in lobs else engine.channel_names(scope, lobs)
    return [(n, n + (" (chat)" if mixed and engine.line_channel(d) == "chat" else ""), n in on)
            for n, d in lobs.items()]


def _weeks() -> list[str]:
    first = next(iter(engine._S().lobs.values()))
    return first["demand"]["Week"].astype(str).tolist()


def range_choices() -> dict:
    """The date pickers' contents for the plan year on screen, and where they
    start: this month while the year is running, otherwise the whole year."""
    weeks = _weeks()
    n = len(weeks)
    passed = engine._weeks_passed(weeks)
    now = int(passed.sum())
    running = now < n and _d(weeks[0]) <= engine._today()
    kinds = [("month", "One month"), ("quarter", "One quarter"),
             ("weeks", "From one week to another")]
    if running:
        kinds += [("next13", "Next 13 weeks"), ("rest", "Rest of the year")]
    kinds.append(("year", "Whole year"))
    months = sorted({engine.week_owner_date(w).month for w in weeks})
    first = min(now, n - 1)
    this_month = engine.week_owner_date(weeks[first]).month
    year = engine._plan_year()
    return {"kinds": kinds, "months": [(m, f"{_LONG[m - 1]} {year}") for m in months],
            "quarters": [(q, _QUARTERS[q - 1]) for q in sorted({(m - 1) // 3 + 1 for m in months})],
            "weeks": [(i, _wk(w)) for i, w in enumerate(weeks)],
            "default": {"kind": "month" if running else "year", "month": this_month,
                        "quarter": (this_month - 1) // 3 + 1, "from": first,
                        "to": min(n - 1, first + 7)}}


def _range(weeks: list[str], pick: dict) -> dict:
    """{"a", "b", "label", "file"} for the picked dates."""
    n, year, kind = len(weeks), engine._plan_year(), pick.get("kind", "year")
    month = [engine.week_owner_date(w).month for w in weeks]
    now = min(int(engine._weeks_passed(weeks).sum()), n - 1)

    def span(ms):
        i = [k for k, m in enumerate(month) if m in ms]
        return (i[0], i[-1]) if i else (0, n - 1)
    if kind == "month":
        m = int(pick["month"])
        a, b = span({m})
        return {"a": a, "b": b, "label": _LONG[m - 1], "file": f"{year}-{m:02d}"}
    if kind == "quarter":
        q = int(pick["quarter"])
        a, b = span({q * 3 - 2, q * 3 - 1, q * 3})
        return {"a": a, "b": b, "label": "Whole quarter", "file": f"{year} Q{q}"}
    if kind == "weeks":
        a, b = sorted((int(pick["from"]), int(pick["to"])))
        a, b = max(0, a), min(n - 1, b)
        return {"a": a, "b": b, "label": "All weeks",
                "file": f"{weeks[a]} to {(_d(weeks[b]) + timedelta(days=6)).isoformat()}"}
    if kind == "next13":
        b = min(n - 1, now + 12)
        return {"a": now, "b": b, "label": f"All {b - now + 1} weeks",
                "file": f"{b - now + 1} weeks from {weeks[now]}"}
    if kind == "rest":
        return {"a": now, "b": n - 1, "label": "Rest of the year", "file": f"{year} from {weeks[now]}"}
    return {"a": 0, "b": n - 1, "label": "Whole year", "file": str(year)}


# ---- the report as data -------------------------------------------------------------------
def _sets(names: list[str], rows: dict) -> list[dict]:
    """What the reader can look at: the chosen lines of one channel added up
    (when there are several), then each line."""
    lines = rows["lines"]
    both = len({r["channel"] for r in lines.values()}) > 1
    out = []
    for ch in ("phone", "chat"):
        of = [n for n in names if lines[n]["channel"] == ch]
        if len(of) < 2:
            continue
        every = len(of) == sum(r["channel"] == ch for r in lines.values())
        words = f"{ch} lines" if both else "lines"
        out.append({"id": ch, "of": of, "many": True,
                    "name": f"All {words}" if every else f"Chosen {words}",
                    "says": (("All lines" if words == "lines" else _up(words)) if every
                             else f"The chosen {words}") + " together"})
    return out + [{"id": f"l{i}", "of": [n], "many": False, "name": n, "says": n}
                  for i, n in enumerate(names)]


def _periods(weeks: list[str], rng: dict) -> list[dict]:
    out = [{"id": "all", "name": rng["label"], "a": rng["a"], "b": rng["b"]}]
    month = {}
    for i in range(rng["a"], rng["b"] + 1):
        month.setdefault(engine.week_owner_date(weeks[i]).month, []).append(i)
    if len(month) > 1:
        out += [{"id": f"m{m}", "name": _LONG[m - 1], "a": i[0], "b": i[-1]}
                for m, i in month.items()]
    return out


def _total(rows: list[dict], key: str, i: int):
    v = [r[key][i] for r in rows]
    return None if any(x is None for x in v) else float(sum(v))


def _average(req: list, stf: list) -> dict | None:
    """Weekly averages over the weeks whose requirement is known. Rounded first,
    then subtracted, so the three figures shown always add up."""
    k = [i for i, v in enumerate(req) if _ok(v) and _ok(stf[i])]
    if not k:
        return None
    q, s = _r1(_mean([req[i] for i in k])), _r1(_mean([stf[i] for i in k]))
    return {"req": q, "stf": s, "net": _r1(s - q)}


def _heads(n: float) -> int:
    """Agents as a whole number. Rounded where it is shown, after adding: three
    classes of 8.55 are the plan grid's 26, not three nines."""
    return max(1, _half_up(n)) if n >= 0.05 else 0


def _agents(classes: list[dict]) -> int:
    return _heads(sum(c["n"] for c in classes))


def _landing(classes: list[dict]) -> dict:
    """{week number: agents reaching production}, unrounded, in week order."""
    out: dict = {}
    for c in sorted(classes, key=lambda c: c["land"]):
        out[c["land"]] = out.get(c["land"], 0.0) + c["n"]
    return out


def _next(later: list[dict]) -> dict | None:
    """Everyone who reaches production in the first of the `later` weeks: two
    classes can land together."""
    if not later:
        return None
    g = [c for c in later if c["land"] == later[0]["land"]]
    return {"n": _agents(g), "week": g[0]["week"], "lines": list(dict.fromkeys(c["line"] for c in g))}


class _Report:
    """Everything one export works from; `view` writes one (lines, period) page."""

    def __init__(self, names, rng, plan, rows, other, other_rows, last, name, note, own_data):
        self.names, self.rng, self.plan, self.rows = names, rng, plan, rows
        self.other, self.other_rows, self.last = other, other_rows, last
        self.weeks, self.today = rows["weeks"], engine._today()
        self.passed = engine._weeks_passed(self.weeks, self.today)
        self.now = int(self.passed.sum())
        self.name, self.note = name, note
        self.running = _d(self.weeks[0]) <= self.today        # "next 13 weeks", not "all 52"
        self.closures, self.pattern = engine._closure_context()
        self.own_data = own_data
        self.sets, self.periods = _sets(names, rows), _periods(self.weeks, rng)
        self.actual = self._actuals()

    # -- names ---------------------------------------------------------------------------
    def called(self, p: dict) -> str:
        # only a what-if has a name leadership can be given; a draft is a draft
        n = "" if p["kind"] != "whatif" else self.name if p.get("open") else p.get("name", "")
        return f"“{n}”" if n else ""

    def short_name(self) -> str:
        """How the sentences name the plan compared with."""
        k = self.other["kind"]
        if k == "pub":
            return "the published plan"
        if k == "budget":
            return "the approved budget"
        if k == "draft":
            return "the other draft" if self.plan["kind"] == "draft" else "the working draft"
        return "the other what-if" if self.plan["kind"] == "whatif" else "the what-if"

    def full_name(self) -> str:
        k = self.other["kind"]
        if k == "pub":
            return f"the published plan, version {self.other['version']}"
        if k == "budget":
            return self.short_name()
        return f"{self.short_name()} {self.called(self.other)}".strip() + " (not published)"

    # -- measured contacts ----------------------------------------------------------------
    def _actuals(self) -> dict:
        """{line: (contacts, service level)} per plan week; complete weeks only.
        Never the sample data, and never beside a what-if."""
        if self.plan["kind"] not in ("pub", "draft") or not self.own_data:
            return {}
        out = {}
        for n in self.names:
            c = engine._bench_series("acd_weekly", "Actual Contacts", n, self.weeks)
            s = engine._bench_series("acd_weekly", "Actual SL %", n, self.weeks)
            none = [None] * len(self.weeks)
            out[n] = (_floats(c) if c is not None else none, _floats(s) if s is not None else none)
        return out

    # -- the comparison -------------------------------------------------------------------
    def compare(self, s: dict, judged: list[int]) -> dict | None:
        """The other side of the comparison for these lines and these weeks."""
        if self.other is None:
            return None
        if self.other["kind"] == "before":
            n = max(MIN_BEFORE, len(judged))
            want = list(range(judged[0] - n, judged[0]))
            req, stf, first, prior = [], [], None, 0
            for i in want:
                src, k, wk = self.rows, i, None
                if i < 0:
                    src = self.last
                    k = i + (len(src["weeks"]) if src else 0)
                    prior += 1
                if src is None or k < 0 or any(x not in src["lines"] for x in s["of"]):
                    return None
                wk = src["weeks"][k]
                first = first or wk
                ls = [src["lines"][x] for x in s["of"]]
                req.append(_total(ls, "req", k))
                stf.append(_total(ls, "stf", k))
            avg = _average(req, stf)
            if avg is None:
                return None
            tail = "" if not prior else (", from last year's plan" if prior == n
                                         else ", partly from last year's plan")
            k = sum(_ok(q) and _ok(t) for q, t in zip(req, stf))
            if k < n:
                tail += f", counting the {'one' if k == 1 else k} that can be judged"
            return {"kind": "before", **avg, "name": f"the {n} weeks before",
                    "says": f"the {n} weeks before, {_wk(first)} to {_end(wk)}{tail}"}
        lines = self.other_rows["lines"]
        if any(x not in lines for x in s["of"]):
            return None
        ls = [lines[x] for x in s["of"]]
        req = [_total(ls, "req", i) for i in range(len(self.weeks))]
        stf = [_total(ls, "stf", i) for i in range(len(self.weeks))]
        mine = [self.rows["lines"][x] for x in s["of"]]
        # the same weeks on both sides: one unknown here is left out there too. One
        # known only here cannot be, so then the averages are not set side by side.
        known = [i for i in judged if _ok(_total(mine, "req", i)) and _ok(_total(mine, "stf", i))]
        use = [i for i in known if _ok(req[i]) and _ok(stf[i])]
        avg = _average([req[i] for i in use], [stf[i] for i in use])
        if avg is None:
            return None
        there = [c for x in ls for c in x["cls"] if judged[0] <= c["land"] <= judged[-1]]
        on = [(self.weeks[k], _heads(g)) for k, g in _landing(there).items()]
        weeks = "week" if len(judged) == 1 else "weeks"
        return {"kind": self.other["kind"], **avg, "name": self.short_name(), "on": on,
                "n": _agents(there), "part": len(known) - len(use),
                "nets": [None if not _ok(q) or not _ok(t) else t - q for q, t in zip(req, stf)],
                "says": f"the same {weeks} in {self.full_name()}"}

    # -- closures ------------------------------------------------------------------------
    def closed(self, i: int, s: dict) -> tuple[list[str], str]:
        """(holiday names in week i that cost these lines open hours, the reason
        in words)."""
        ls = [self.rows["lines"][x] for x in s["of"]]
        mon = _d(self.weeks[i])
        names, lost = [], 0.0
        for iso in sorted(self.closures):
            try:
                d = _d(iso)
            except ValueError:
                continue
            if not mon <= d <= mon + timedelta(days=6):
                continue
            cost = [float(engine.closure_hours_lost([self.weeks[i]], x["open"],
                                                    {iso: self.closures[iso]}, self.pattern)[0])
                    for x in ls]
            if max(cost) > 0:
                names.append(_holiday(d))
                lost += cost[0]
        if not names:
            return [], ""
        names = list(dict.fromkeys(names))
        verb = "take" if len(names) > 1 else "takes"
        if len({x["open"] for x in ls}) == 1:
            return names, f"{_list(names)} {verb} {lost:g} of {ls[0]['open']:g} open hours"
        return names, f"{_list(names)} {verb} open hours out of the week"

    # -- one page ------------------------------------------------------------------------
    def view(self, s: dict, p: dict) -> dict:
        ls = [self.rows["lines"][x] for x in s["of"]]
        a, b, weeks = p["a"], p["b"], self.weeks
        rng = range(a, b + 1)
        judged = [i for i in rng if not self.passed[i]] or list(rng)
        over = bool(self.passed[judged[0]])
        tot = {k: [_total(ls, k, i) for i in range(len(weeks))] for k in ("fc", "req", "stf", "tr")}
        net = [None if not _ok(q) or not _ok(t) else t - q for q, t in zip(tot["req"], tot["stf"])]
        known = [i for i in judged if _ok(net[i])]
        short = [i for i in known if net[i] < 0]
        low = min(known, key=lambda i: net[i]) if known else None
        avg = _average([tot["req"][i] for i in known], [tot["stf"][i] for i in known])
        rounds = False
        if avg and len(judged) == 1:
            # one week: the plan grid's own three figures, which can miss by 0.1
            i = judged[0]
            avg = {"req": _r1(tot["req"][i]), "stf": _r1(tot["stf"][i]), "net": _r1(net[i])}
            rounds = abs(avg["stf"] - avg["req"] - avg["net"]) > 0.01
        idle = bool(known) and not any(tot["req"][i] or tot["fc"][i] for i in known)
        cls = sorted((dict(c, line=x) for x, r in zip(s["of"], ls) for c in r["cls"]
                      if c["land"] >= a), key=lambda c: c["land"])
        here = [c for c in cls if judged[0] <= c["land"] <= b]
        later = [c for c in cls if c["land"] > b]
        early = [c for c in cls if c["land"] < judged[0]]      # landed in a finished week of the range
        v = {"set": s, "per": p, "a": a, "b": b, "judged": judged, "known": known, "over": over,
             "gone": [i for i in rng if self.passed[i]], **tot, "net": net, "short": short,
             "low": low, "avg": avg, "rounds": rounds, "idle": idle, "here": here, "later": later,
             "early": early, "next": _next(later),
             "cmp": self.compare(s, judged), "paid": _mean([r["paid"] for r in ls]),
             "mixed": not over and self.passed[a]}
        v["tone"] = ("unknown" if low is None else "short" if short else
                     "tight" if not idle and net[low] < TIGHT_SHARE * avg["req"] else "covered")
        v["offer"] = bool(v["cmp"]) and self.plan["kind"] == "pub" \
            and v["cmp"]["kind"] in ("draft", "whatif")
        v["headline"] = self._headline(v)
        v["calls"] = self._callouts(v)
        v["sub"] = self._sub(v)
        v["pipe"] = self._pipeline(v)
        v["lines"] = self._by_line(v) if s["many"] else []
        return v

    def _headline(self, v: dict) -> str:
        s, n, nk, k = v["set"], len(v["judged"]), len(v["known"]), len(v["short"])
        many, over = s["many"], v["over"]
        be = ("were" if many else "was") if over else ("are" if many else "is")
        weeks = "this week" if n == 1 else "these weeks"
        if v["low"] is None:
            return f"{s['says']} cannot be judged: the requirement is not known for {weeks}"
        if v["idle"]:
            return (f"{s['says']} {'had' if over else 'have' if many else 'has'} no forecast "
                    f"contacts in {weeks}, so nobody {'was' if over else 'is'} required")
        by = _by(v["net"][v["low"]])
        spare = f"{_n1(abs(v['net'][v['low']]))} FTE to spare"
        if n == 1:
            return f"{s['says']} {be} " + (f"{by} short" if k else f"covered, with {spare}")
        tight = "as little as" if v["tone"] == "tight" else "at least"
        # "up to" only where there is something to be up to
        upto = "" if k == 1 or by.startswith("less") else "up to "
        if nk < n:
            of = "the one week" if nk == 1 else f"the {nk} weeks"
            if k:
                return (f"{s['says']} {be} short in {'' if nk == 1 else f'{k} of '}{of} that can "
                        f"be judged, by {upto}{by}")
            return f"{s['says']} {be} covered in {of} that can be judged, with {tight} {spare}"
        ahead = self.running and not over and v["judged"][0] == self.now
        every = "both weeks" if n == 2 else f"all {n} weeks"
        if k == n:
            return f"{s['says']} {be} short {f'for the next {n} weeks' if ahead else every}, by {upto}{by}"
        if k:
            return f"{s['says']} {be} short {k} of {'the next ' if ahead else ''}{n} weeks, by {upto}{by}"
        return (f"{s['says']} {be} covered {f'for the next {n} weeks' if ahead else every}, "
                f"with {tight} {spare}")

    def _sub(self, v: dict) -> str:
        w, a, b = self.weeks, v["a"], v["b"]
        y0, y1 = _d(w[a]).year, (_d(w[b]) + timedelta(days=6)).year
        t = f"{_wk(w[a])}{'' if y0 == y1 else f', {y0}'} to {_end(w[b])}, {y1}."
        if v["mixed"]:
            g, n = len(v["gone"]), len(v["judged"])
            t += (f" {_pl(g, 'week')} {'is' if g == 1 else 'are'} finished, so the figures cover "
                  f"the {'one' if n == 1 else n} still ahead.")
        return t

    def _span(self, run: list[int]) -> str:
        w = self.weeks
        return f"the week of {_wk(w[run[0]])}" if len(run) == 1 else \
            f"{_wk(w[run[0]])} to {_end(w[run[-1]])}"

    def _callouts(self, v: dict) -> list[dict]:
        """At most three, the most important first."""
        w, net, over, s = self.weeks, v["net"], v["over"], v["set"]
        out: list[tuple] = []

        def put(rank, at, title, text):
            out.append((rank, {"at": list(at), "title": title, "text": text}))
        rng = range(v["a"], v["b"] + 1)
        usual = _mean([v["fc"][i] for i in rng]) or 0.0

        def busy(i):
            f = (v["fc"][i] / usual - 1) * 100 if usual and _ok(v["fc"][i]) else 0.0
            return f if f >= 3 and len(rng) > 2 else 0.0
        unknown = [i for i in v["judged"] if i not in v["known"]]
        if unknown:
            who = [x for x in s["of"] if any(self.rows["lines"][x]["req"][i] is None for i in unknown)]
            put(110, unknown, f"{_pl(len(unknown), 'week')} cannot be judged",
                f"{_list(who)} {'has' if len(who) == 1 else 'have'} forecast contacts but no handle "
                "time there, so the requirement is not known. Those weeks are not counted as covered.")
        if v["low"] is None:
            return [c for _r, c in out]
        runs: list[list[int]] = []
        for i in v["short"]:
            if runs and runs[-1][-1] == i - 1:
                runs[-1].append(i)
            else:
                runs.append([i])
        if runs:
            r = min(runs, key=lambda x: sum(net[i] for i in x))
            deep = min(r, key=lambda i: net[i])
            rest = [x for x in runs if x is not r]
            names, why = self.closed(deep, s)
            if not why and busy(deep):
                why = f"contacts run {busy(deep):.0f}% above average"
            also = "" if not rest else (
                f" Also short: {_list(self._span(x) for x in rest)}." if len(rest) < 3
                else f" There are {len(rest)} other short stretches.")
            cost = f"{max(10, _half_up(-_mean([net[i] for i in r]) * v['paid'] / 10) * 10):,}"
            if len(r) == 1:
                put(100, r, f"Short the week of {_wk(w[deep])}",
                    (f"{_up(why)}. " if why else "")
                    + f"Covering it {'took' if over else 'takes'} about {cost} paid hours.{also}")
            else:
                put(100, r, f"{len(r)} short weeks in a row, {self._span(r)}",
                    f"About {cost} paid hours a week to cover. {_wk(w[deep])} is the deepest, "
                    f"{_by(net[deep])} short" + ((": " if names else ", as ") + why if why else "")
                    + f".{also}")
                nx = r[-1] + 1
                if nx <= v["b"] and _ok(net[nx]):
                    new = [c for c in v["here"] if nx - 2 <= c["land"] <= nx]
                    g = _agents(new)
                    t = _half_up(sum(max(0.0, v["tr"][i]) for i in (nx - 2, nx - 1, nx) if i >= v["a"]))
                    bits = []
                    if g:
                        bits.append(f"{_pl(g, 'new agent')} {'reaches' if g == 1 else 'reach'} production")
                    if t:
                        bits.append(f"{_pl(t, 'agent')} {'transfers' if t == 1 else 'transfer'} in")
                    ease = v["fc"][nx] < v["fc"][nx - 1] * .98
                    put(84, [nx], f"Covered again from {_wk(w[nx])}"
                        + (", but only just" if net[nx] < TIGHT_SHARE * v["req"][nx] else ""),
                        f"{_n1(net[nx])} FTE to spare that week"
                        + (f", once {_list(bits)}." if bits else ", as contacts ease." if ease else "."))
                elif r[-1] == v["b"] and not over:
                    nxt = v["next"]
                    put(88, [v["b"]], "No recovery inside this range",
                        f"The last week is still {_by(net[v['b']])} short."
                        + (f" The next new agents, {nxt['n']}, reach production the week of "
                           f"{_wk(nxt['week'])}." if nxt else ""))
        c = v["cmp"]
        if c and c.get("nets") and not v["idle"] and not c["part"]:
            both = [i for i in v["known"] if _ok(c["nets"][i])]
            k = sum(c["nets"][i] < 0 for i in both)
            n = sum(net[i] < 0 for i in both)
            mine, its = min(net[i] for i in both), min(c["nets"][i] for i in both)
            if v["offer"] and n != k:
                # an unpublished plan beside the published one is an offer: say what it would give
                put(95, v["judged"], f"{_up(c['name'])} has {_pl(k, 'short week') if k else 'no short weeks'}"
                    + ("; the published plan has none" if not n else f", not {n}" if k else ""),
                    f"Its lowest week is {_sg(its)} FTE, against {_sg(mine)} in the published plan.")
            else:
                if n == k:
                    title = f"The same number of short weeks as {c['name']}: {k}" if k else \
                        f"No short weeks, the same as {c['name']}"
                else:
                    title = f"{_pl(n, 'short week') if n else 'No short weeks'}, against {k or 'none'} in {c['name']}"
                word = "against" if mine >= 0 and its >= 0 else "better than" if mine > its else "worse than"
                put(95, v["judged"], title,
                    f"The lowest week is the same, at {_sg(mine)} FTE." if _sg(mine) == _sg(its) else
                    f"The lowest week is {_sg(mine)} FTE, {word} {_sg(its)}.")
        if s["many"]:
            hid = []
            for x in s["of"]:
                r = self.rows["lines"][x]
                at = [i for i in v["known"] if net[i] >= 0 and r["stf"][i] - r["req"][i] < 0]
                if at:
                    hid.append((len(at), x, at))
            if hid:
                n, x, at = max(hid, key=lambda t: t[0])
                put(90, at, f"{x} {'was' if over else 'is'} short in {_pl(n, 'week')} the total "
                    f"{'hid' if over else 'hides'}",
                    "Spare people on one line only help another if they are cross-trained or moved.")
        got = [i for i in v["gone"] if self.actual and all(
            _ok(self.actual[x][0][i]) or not self.rows["lines"][x]["fc"][i] for x in s["of"])
            and v["fc"][i] > 0]
        if got:
            act = [sum(self.actual[x][0][i] or 0.0 for x in s["of"]) for i in got]
            pct = (sum(act) / sum(v["fc"][i] for i in got) - 1) * 100
            num = den = 0.0
            for x in s["of"]:
                for i in got:
                    c0, sl = self.actual[x][0][i], self.actual[x][1][i]
                    if _ok(c0) and _ok(sl):
                        num, den = num + c0 * sl, den + c0
            goal = {self.rows["lines"][x]["sl"] for x in s["of"]}
            text = "Based on " + ("one finished week." if len(got) == 1 else f"{len(got)} finished weeks.")
            if den:
                text += f" Service level was {num / den:.0f}%"
                if len(goal) == 1:
                    g = f"{next(iter(goal)):g}"
                    text += f" against {'an' if g[0] == '8' or g in ('11', '18') else 'a'} {g}% target"
                text += "."
            put(70 if abs(pct) >= 2 else 45, got,
                f"Contacts {'arrived' if over else 'are arriving'} as planned" if abs(pct) < 1 else
                f"Contacts {'ran' if over else 'have run'} {abs(pct):.1f}% {'over' if pct > 0 else 'under'} plan",
                text)
        if not runs and not v["idle"] and len(v["known"]) > 1:
            if v["tone"] == "tight":
                i = v["low"]
                _names, why = self.closed(i, s)
                if not why and busy(i):
                    why = f"contacts run {busy(i):.0f}% above average"
                put(75, [i], f"Tightest the week of {_wk(w[i])}",
                    f"{_n1(net[i])} FTE to spare." + (f" {_up(why)}." if why else ""))
            i = max(v["known"], key=lambda k: net[k])
            put(60, [i], f"Most room {'was' if over else 'is'} the week of {_wk(w[i])}",
                f"{_n1(net[i])} FTE to spare." + ("" if over else " A good week for training or time off."))
        out.sort(key=lambda t: -t[0])
        return [c for _r, c in out[:3]]

    def _pipeline(self, v: dict) -> dict:
        """When new agents reach production: the sentence, what the other plan
        has if that differs, the next class, and one bar per class."""
        w, over, many = self.weeks, v["over"], v["set"]["many"]
        a, b = v["a"], v["b"]
        when = [(k, _heads(g)) for k, g in _landing(v["here"]).items()]
        n = _agents(v["here"])
        gone = [(k, _heads(g)) for k, g in _landing(v["early"]).items()]
        e = _agents(v["early"])
        ago = "" if not gone else f"the week of {_wk(w[gone[0][0]])}" if len(gone) == 1 else \
            f"from {_wk(w[gone[0][0]])} to {_wk(w[gone[-1][0]])}"
        verb = "reached" if over else "reaches" if n == 1 else "reach"
        if not when:
            title = f"No {'more ' if e else ''}new agents {'reached' if over else 'reach'} production in this range"
        elif len(when) == 1:
            title = f"{_pl(n, 'new agent')} {verb} production the week of {_wk(w[when[0][0]])}"
        else:
            title = f"{n} new agents {verb} production: " + (
                _list(f"{g} on {_wk(w[k])}" for k, g in when) if len(when) < 5 else
                f"{len(when)} groups from {_wk(w[when[0][0]])} to {_wk(w[when[-1][0]])}")
        c, also = v["cmp"], ""
        if c and "on" in c and c["on"] != [(w[k], g) for k, g in when]:
            also = f"In {c['name']}: " + (
                "none in these weeks" if not c["on"] else
                _list(f"{g} on {_wk(x)}" for x, g in c["on"]) if len(c["on"]) < 5 else
                f"{c['n']} in {len(c['on'])} groups, from {_wk(c['on'][0][0])} to {_wk(c['on'][-1][0])}") + "."
        nx, more = v["next"], []
        if e:
            more.append(f"{e} already reached production {ago}.")
        if nx:
            past = _d(nx["week"]) + timedelta(days=7) <= self.today
            more.append(f"{'After this range, the' if v['here'] else 'The'} next "
                        f"{'agent' if nx['n'] == 1 else nx['n']} "
                        f"{'reached' if past else 'reaches' if nx['n'] == 1 else 'reach'} production the "
                        f"week of {_wk(nx['week'])}{', on ' + _list(nx['lines']) if many else ''}.")
        elif not over:
            more.append("No later class is planned yet.")
        if sum(g for _k, g in when) != n or sum(_heads(c["n"]) for c in v["here"]) != n:
            more.append("Class numbers are rounded, so they may not add up exactly.")
        width = b - a + 1

        def pc(i):
            return round(max(0.0, min(100.0, (i - a) / width * 100)), 1)
        bars = []
        for c in v["here"] + [x for x in v["later"] if x["start"] <= b]:
            state = "" if over else (
                f", starts {_md(_d(w[0]) + timedelta(weeks=c['start']))}" if c["start"] > self.now
                else ", in training now" if c["nest"] > self.now
                else ", in nesting now" if c["land"] > self.now else "")
            text = (f"{c['line']}. " if many else "") + f"Class of {c['size']}{state}."
            if c["ramp"] and not over:
                text += f" Up to full speed by {_md(_d(c['week']) + timedelta(weeks=c['ramp']))}."
            seg = []
            for lo, hi, kind, word in ((c["start"], c["nest"], "t1", "Training"),
                                       (c["nest"], c["land"], "t2", "Nesting"),
                                       (c["land"], b + 1, "t3", "In production")):
                x, y = pc(lo), pc(hi)
                if y > x:
                    seg.append((kind, x, round(y - x, 1), word if y - x > 15 else ""))
            bars.append({"title": f"{_pl(_heads(c['n']), 'agent')}, week of {_wk(c['week'])}", "text": text,
                         "seg": seg})
        ticks = [(pc(i), _MON[engine.week_owner_date(w[i]).month - 1]) for i in range(a, b + 1)
                 if i == a or engine.week_owner_date(w[i]).month != engine.week_owner_date(w[i - 1]).month]
        return {"n": n, "title": title, "also": also, "next": " ".join(more), "bars": bars,
                "ticks": ticks, "first": when[0][0] if when else None, "groups": len(when), "after": nx,
                "early": e, "ago": ago}

    def _by_line(self, v: dict) -> list[dict]:
        out = []
        for x in v["set"]["of"]:
            r = self.rows["lines"][x]
            q, t = [r["req"][i] for i in v["judged"]], [r["stf"][i] for i in v["judged"]]
            nets = [t[i] - q[i] for i in range(len(q)) if _ok(q[i]) and _ok(t[i])]
            avg = _average(q, t)
            sid = next(s["id"] for s in self.sets if s["of"] == [x] and not s["many"])
            if avg is None:
                out.append({"set": sid, "name": x, "avg": "—", "low": "—", "tone": "unknown",
                            "word": "Not known", "sort": -9e9})
                continue
            k, low = sum(n < 0 for n in nets), min(nets)
            tone = "short" if k else "tight" if avg["req"] and low < TIGHT_SHARE * avg["req"] else "covered"
            word = f"Short {k} of {len(nets)}" if k else "Tight" if tone == "tight" else "Covered"
            if len(nets) < len(q):
                tone = "unknown" if tone == "covered" else tone
                word = f"{word}, {len(q) - len(nets)} not known"
            out.append({"set": sid, "name": x, "avg": _sg(avg["net"]), "low": _sg(low), "tone": tone,
                        "word": word, "sort": low / avg["req"] if avg["req"] else 9e9})
        return sorted(out, key=lambda r: r["sort"])


# ---- drawing: strings in, HTML out ---------------------------------------------------------
_e = html.escape


def _path(pts) -> str:
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts)


def _chart(rep: _Report, v: dict, W: int) -> str:
    """Staffed and required with the gap shaded, and Net FTE bars beneath. Drawn
    at two widths (`W`); the page shows the one that fits."""
    wide = W > 600
    L, R = 44, 6
    a, b = v["a"], v["b"]
    I = list(range(a, b + 1))
    n = len(I)
    bw = (W - L - R) / n
    top, h1 = 34, 210 if wide else 170
    y2 = top + h1 + 52
    h2 = 104
    H = y2 + h2 + 34

    def x(i):
        return L + (i - a + .5) * bw
    stf, req, net = v["stf"], v["req"], v["net"]
    other = (v["cmp"] or {}).get("nets")
    vals = [z[i] for i in I for z in (stf, req) if _ok(z[i])] or [0.0, 1.0]
    lo, hi = min(vals), max(vals)
    pad = max(1.0, (hi - lo) * .14)
    A, B = max(0.0, lo - pad), hi + pad

    def y(q):
        return top + h1 - (q - A) / (B - A) * h1
    nets = [net[i] for i in I if _ok(net[i])] + [other[i] for i in I if other and _ok(other[i])]
    nh, nl = max([1.0] + nets), min([-1.0] + nets)
    np_ = (nh - nl) * .2

    def z(q):
        return y2 + (nh + np_ - q) / (nh - nl + 2 * np_) * h2
    o = []

    def text(X, Y, t, anchor="middle", cls=""):
        o.append(f'<text x="{X:.1f}" y="{Y:.1f}"' + (f' text-anchor="{anchor}"' if anchor != "start" else "")
                 + (f' class="{cls}"' if cls else "") + f">{_e(t)}</text>")
    for k, c in enumerate(v["calls"]):          # lit when the callout is clicked
        o.append(f'<g class="hi" data-call="{k}">' + "".join(
            f'<rect x="{x(i) - bw / 2:.1f}" y="{top - 8}" width="{bw + .5:.1f}" height="{H - top - 14}"/>'
            for i in c["at"] if a <= i <= b) + "</g>")
    step = next((s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500) if (B - A) / s <= 5), 1000)
    t = math.ceil(A / step) * step
    while t <= B:
        o.append(f'<path d="M{L} {y(t):.1f}H{W - R}" class="gl"/>')
        text(L - 8, y(t) + 4, f"{t:,.0f}", "end")
        t += step
    # the gap between the two lines, split where they cross; a week whose
    # requirement is unknown breaks both the shading and the requirement line
    segs: list[list[int]] = []
    for i in I:
        if _ok(req[i]) and _ok(stf[i]):
            if segs and segs[-1][-1] == i - 1:
                segs[-1].append(i)
            else:
                segs.append([i])

    def edged(run, s):
        p = [(x(i), s[i]) for i in run]
        lead = [(float(L), s[run[0]])] if run[0] == a else []
        tail = [(float(W - R), s[run[-1]])] if run[-1] == b else []
        return lead + p + tail
    for run in segs:
        S, Q = edged(run, stf), edged(run, req)
        if len(S) == 1:                         # one known week between unknown ones
            S = [(S[0][0] - bw / 2, S[0][1]), (S[0][0] + bw / 2, S[0][1])]
            Q = [(Q[0][0] - bw / 2, Q[0][1]), (Q[0][0] + bw / 2, Q[0][1])]
        pts = [(S[0][0], S[0][1], Q[0][1])]
        for (x0, s0), (x1, s1), (_, q0), (_, q1) in zip(S, S[1:], Q, Q[1:]):
            d0, d1 = s0 - q0, s1 - q1
            if d0 * d1 < 0:
                f = d0 / (d0 - d1)
                m = s0 + f * (s1 - s0)
                pts.append((x0 + f * (x1 - x0), m, m))
            pts.append((x1, s1, q1))
        group, sign = [pts[0]], 0
        for q in pts[1:]:
            d = (group[-1][1] - group[-1][2]) + (q[1] - q[2])
            new = 1 if d > 0 else -1 if d < 0 else sign
            if sign and new != sign:
                o.append(_shade(group, sign, y))
                group = [group[-1]]
            sign = new
            group.append(q)
        o.append(_shade(group, sign, y))
        o.append(f'<path d="{_path([(p, y(q)) for p, q in Q])}" class="ln dem"/>')
    run_s = [i for i in I if _ok(stf[i])]
    if run_s:
        o.append(f'<path d="{_path([(p, y(q)) for p, q in edged(run_s, stf)])}" class="ln sup"/>')
    first = next((i for i in I if not rep.passed[i]), None)
    if first is not None and first > a:
        o.append(f'<path d="M{L + (first - a) * bw:.1f} {top - 4}V{y2 + h2}" class="td"/>')
    lands = _landing([c for name in v["set"]["of"] for c in rep.rows["lines"][name]["cls"]
                      if a <= c["land"] <= b])
    last = -99.0
    for i in sorted(lands):
        t = f"+{_heads(lands[i])}" + (" new agents" if wide and bw >= 17 and len(lands) < 6 else "")
        half = len(t) * 3.6
        X = max(L + half, min(W - R - half, x(i)))
        o.append(f'<path d="M{x(i) - 5:.1f} {y2 - 14}l5 -8 5 8z" class="tri"/>')
        if X - half >= last + 6:
            text(X, y2 - 28, t, "middle", "v")
            last = X + half
    o.append(f'<path d="M{L} {z(0):.1f}H{W - R}" class="ax"/>')
    text(L - 8, z(0) + 4, "0", "end")
    cw = min(26.0, bw * .62)
    have = [i for i in I if _ok(net[i])]
    mark = {min(have, key=lambda i: net[i]), max(have, key=lambda i: net[i])} if have else set()
    for i in I:
        if not _ok(net[i]):
            text(x(i), z(0) - 6, "?", "middle", "v")
            continue
        q, up = net[i], net[i] >= 0
        ln = abs(z(q) - z(0))
        r = min(4.0, ln, cw / 2)
        s = -1 if up else 1
        tone = "bad" if q < 0 else "mid" if req[i] and q < TIGHT_SHARE * req[i] else "ok"
        dim = " dim" if rep.passed[i] and not v["over"] else ""
        o.append(f'<path d="M{x(i) - cw / 2:.1f} {z(0):.1f}v{s * (ln - r):.1f}q0 {s * r:.1f} {r:.1f} {s * r:.1f}'
                 f'h{cw - 2 * r:.1f}q{r:.1f} 0 {r:.1f} {-s * r:.1f}v{-s * (ln - r):.1f}z" class="{tone}{dim}"/>')
        edge = q
        if other and _ok(other[i]):
            hw = min(bw * .46, 18.0)
            o.append(f'<path d="M{x(i) - hw:.1f} {z(other[i]):.1f}h{2 * hw:.1f}" class="oth"/>')
            edge = max(q, other[i]) if up else min(q, other[i])
        if bw >= 40 or i in mark:
            text(x(i), z(edge) + (-7 if up else 17), _sg(q), "middle", "v")
    end, prev = -99.0, None
    for i in I:
        m = engine.week_owner_date(rep.weeks[i]).month
        t = _wk(rep.weeks[i]) if bw >= 46 else _MON[m - 1] if m != prev else ""
        prev = m
        if t and x(i) - end > len(t) * 7 + 6:
            text(x(i), H - 14, t)
            end = x(i)
        if rep.closed(i, v["set"])[0]:
            o.append(f'<circle cx="{x(i):.1f}" cy="{H - 5}" r="2.5" class="hol"/>')
    used: list[float] = []
    for k, c in enumerate(v["calls"]):
        at = [i for i in c["at"] if a <= i <= b]
        if not at:
            continue
        home = X = x(at[(len(at) - 1) // 2])
        while any(abs(q - X) < 26 for q in used):
            X += 26
        if X > W - 12:
            X = home
            while any(abs(q - X) < 26 for q in used):
                X -= 26
        used.append(X)
        o.append(f'<g class="no" data-call="{k}"><circle cx="{X:.1f}" cy="13" r="11"/>'
                 f'<text x="{X:.1f}" y="17.5" text-anchor="middle">{k + 1}</text></g>')
    label = ("Staffed and required FTE by week, with Net FTE beneath. "
             "Use the left and right arrow keys to read each week.")
    return (f'<svg class="{"wide" if wide else "slim"}" viewBox="0 0 {W} {H}" tabindex="0" role="img" '
            f'aria-label="{label}" data-a="{a - rep.rng["a"]}" data-n="{n}" data-l="{L}" data-w="{W}" '
            f'data-r="{R}">{"".join(o)}<path class="cur" d="M0 {top - 6}V{y2 + h2}"/></svg>')


def _shade(group, sign, y) -> str:
    if len(group) < 2 or not sign:
        return ""
    pts = [(p, y(s)) for p, s, _q in group] + [(p, y(q)) for p, _s, q in reversed(group)]
    return f'<path d="{_path(pts)}Z" class="{"spare" if sign > 0 else "gap"}"/>'


def _tips(rep: _Report, s: dict, v: dict) -> list:
    """What pointing at a week says, for every week of the range."""
    out = []
    c = v["cmp"] or {}
    for i in range(rep.rng["a"], rep.rng["b"] + 1):
        q, t, net = v["req"][i], v["stf"][i], v["net"][i]
        word = "not known" if not _ok(net) else "short" if net < 0 else \
            "tight" if q and net < TIGHT_SHARE * q else "covered"
        rows = [["Staffed", _n1(t)], ["Required", _n1(q) if _ok(q) else "not known"],
                ["Net FTE", f"{_sg(net)} {word}" if _ok(net) else word]]
        if c.get("nets"):
            rows.append([f"{_up(c['name'])}, net", _sg(c["nets"][i])])
        g = _agents([k for x in s["of"] for k in rep.rows["lines"][x]["cls"] if k["land"] == i])
        if g:
            rows.append(["Reaching production", str(g)])
        names = rep.closed(i, s)[0]
        if names:
            rows.append(["Closed", _list(names)])
        out.append([f"Week of {_wk(rep.weeks[i])}", rows])
    return out


def _figures(rep: _Report, v: dict) -> str:
    g, c, p = v["avg"], v["cmp"], v["pipe"]

    def small(key):
        if not c or not g or c.get("part"):
            return ""
        was = _sg(c[key]) if key == "net" else _n1(c[key])
        if v["offer"]:
            return f"<small>{was} in {_e(c['name'])}</small>"
        return f"<small>{_sg(_r1(g[key] - c[key]))} from {was}</small>"
    if g is None:
        stf = _mean([v["stf"][i] for i in v["judged"]])
        cells = [("Staffed FTE", _n1(stf), "", ""), ("Required FTE", "Not known", "", "unk"),
                 ("Net FTE", "Not known", "", "net unk")]
    else:
        tone = "neg" if g["net"] < 0 else "pos" if v["tone"] == "covered" and not v["idle"] else ""
        cells = [("Staffed FTE", _n1(g["stf"]), small("stf"), ""),
                 ("Required FTE", _n1(g["req"]), small("req"), ""),
                 ("Net FTE", _sg(g["net"]), small("net"), f"net {tone}".strip())]
    html_ = [f'<div{f" class={chr(34)}{k}{chr(34)}" if k else ""}><span>{a}</span><b>{b}</b>{s}</div>'
             for a, b, s, k in cells]
    w = rep.weeks
    if p["n"]:
        sub = ("next the week of " if p["early"] else "first the week of " if p["groups"] > 1
               else "the week of ") + _wk(w[p["first"]])
        if p["early"]:
            sub += f", after {p['early']} earlier"
    elif p["early"]:
        sub = f"{p['early']} already did, {p['ago']}"
    elif p["after"]:
        sub = f"next: {p['after']['n']}, week of {_wk(p['after']['week'])}"
    else:
        sub = "none planned after this range"
    other = ""
    if c and "on" in c:
        n, name = p["n"], c["name"]
        if not c["n"]:
            other = f"{_up(name)}: {'none' if n else 'also none'}"
        elif n != c["n"]:
            other = f"{_up(name)}: {c['n']}, from {_wk(c['on'][0][0])}"
        else:
            far = (_d(w[p["first"]]) - _d(c["on"][0][0])).days // 7
            other = f"Same as {name}" if not far else \
                f"{_pl(abs(far), 'week')} {'sooner' if far < 0 else 'later'} than {name}"
    return (f'<div class="eq">{html_[0]}<i>−</i>{html_[1]}<i>=</i>{html_[2]}'
            f'<div class="new"><span>New agents reaching production</span><b>{p["n"] or "None"}</b>'
            f"<small>{_e(sub)}</small>{f'<small>{_e(other)}</small>' if other else ''}</div></div>")


def _view_html(rep: _Report, v: dict, shown: bool) -> str:
    c, p, I = v["cmp"], v["pipe"], range(v["a"], v["b"] + 1)
    nets = [v["net"][i] for i in I if _ok(v["net"][i])]
    calls = "".join(
        f'<li><button data-call="{k}" aria-pressed="false"><i>{k + 1}</i><b>{_e(q["title"])}</b>'
        f'<span>{_e(q["text"])}</span></button></li>' for k, q in enumerate(v["calls"]))
    key = [("k-sup", "Staffed FTE"), ("k-dem", "Required FTE")]
    if any(n < 0 for n in nets):
        key.append(("k-gap", "Short"))
    if any(n > 0 for n in nets):
        key.append(("k-spare", "To spare"))
    if c and c.get("nets"):
        key.append(("k-oth", f"Net FTE in {c['name']}"))
    fine = "Bars show Net FTE: red short, amber under 5% to spare, green covered."
    if len(nets) < len(I):
        fine += " A question mark is a week whose requirement is not known."
    if v["mixed"]:
        fine += " The dotted line is today."
    if any(v["a"] <= k["land"] <= v["b"] for x in v["set"]["of"] for k in rep.rows["lines"][x]["cls"]):
        fine += " A triangle marks new agents reaching production."
    if any(rep.closed(i, v["set"])[0] for i in I):
        fine += " A dot marks a holiday week."
    basis = "One week" if len(v["judged"]) == 1 else "Weekly averages"
    if v["avg"] is not None and len(v["known"]) < len(v["judged"]):
        basis += f" over the {_pl(len(v['known']), 'week')} that can be judged"
    if c and c.get("part"):
        vs = (f"{basis}. The averages are not compared with {c['name']}: its requirement is not known "
              f"for {c['part']} of these weeks.")
    else:
        vs = basis + (f", compared with {c['says']}" if c else "") + "."
    if v["rounds"]:
        vs += " The figures are rounded, so they can differ by 0.1."
    bars = "".join(
        f'<li><p><b>{_e(q["title"])}</b> <span>{_e(q["text"])}</span></p><div class="trk">'
        + "".join(f'<s class="{k}" style="left:{x:g}%;width:{w:g}%">{t}</s>' for k, x, w, t in q["seg"])
        + "</div></li>" for q in p["bars"])
    ticks = "".join(f'<span style="left:{x:g}%">{t}</span>' for x, t in p["ticks"])
    table = ""
    if v["lines"]:
        table = ('<section><h3>Line by line</h3><table><thead><tr><th>Line</th><th>Average Net FTE</th>'
                 '<th>Lowest week</th><th>Position</th></tr></thead><tbody>' + "".join(
                     f'<tr><td><button data-set="{r["set"]}">{_e(r["name"])}</button></td><td>{r["avg"]}</td>'
                     f'<td>{r["low"]}</td><td><span class="pill {r["tone"]}">{_e(r["word"])}</span></td></tr>'
                     for r in v["lines"]) + "</tbody></table></section>")
    note = (f'<div class="note"><b>From the planning team</b>{_e(rep.note)}</div>' if rep.note else "")
    return f"""<div class="view" data-set="{v['set']['id']}" data-per="{v['per']['id']}"{'' if shown else ' data-more' if v['per']['id'] == 'all' else ' hidden'}>
<section class="lead"><h2>{_e(v['headline'])}</h2><p class="sub">{_e(v['sub'])}</p>
{_figures(rep, v)}
<p class="vs">{_e(vs)}</p>
{note}{f'<ol class="calls n{len(v["calls"])}">{calls}</ol>' if calls else ''}</section>
<section><h3>Demand and supply, week by week</h3><div class="key">{''.join(f'<span><i class="{k}"></i>{_e(t)}</span>' for k, t in key)}</div>
<figure class="plot">{_chart(rep, v, 936)}{_chart(rep, v, 400)}</figure><p class="fine">{_e(fine)}</p></section>
<section><h3>{_e(p['title'])}</h3>{f'<p class="also">{_e(p["also"])}</p>' if p['also'] else ''}{f'<p class="fine">{_e(p["next"])}</p>' if p['next'] else ''}{f'<ol class="pipe">{bars}</ol><div class="mon" aria-hidden="true">{ticks}</div>' if bars else ''}</section>
{table}</div>"""


def _page(rep: _Report, views: list[dict], title: str) -> str:
    who, kind = rep.who, rep.plan["kind"]
    tag = {"pub": f"Published plan, version {rep.plan.get('version')}", "draft": "Working draft",
           "whatif": "What-if"}[kind]
    flag = {"draft": "Working draft. This is not the published plan.",
            "whatif": f"What-if {rep.called(rep.plan)}".strip() + ". This is not the published plan."}.get(kind)
    today = rep.today

    def seg(key, items, label):
        return (f'<div class="seg" role="group" aria-label="{label}">' + "".join(
            f'<button data-{key}="{q["id"]}" aria-pressed="{"false" if k else "true"}">{_e(q["name"])}</button>'
            for k, q in enumerate(items)) + "</div>") if len(items) > 1 else ""
    nav = seg("set", rep.sets, "Line of business") + seg("per", rep.periods, "Period")
    tips = {s["id"]: _tips(rep, s, next(v for v in views if v["set"] is s)) for s in rep.sets}
    # "<" never appears raw inside the script tag, so no name can close it
    data = json.dumps(tips, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{_e(title)}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>{_CSS}</style><script>document.documentElement.className='js'</script></head><body>
<main class="lr"><header class="mast"><span class="mark">{_e(who['mark'])}</span><div><b>{_e(who['word'])}</b><small>{_e(who['sub'])}</small></div><small class="meta">{_e(tag)}<br>As of {_md(today)}, {today.year}</small></header>
{f'<p class="draft">{_e(flag)}</p>' if flag else ''}
{f'<nav class="pick" hidden>{nav}</nav>' if nav else ''}
{''.join(_view_html(rep, v, k == 0) for k, v in enumerate(views))}
<div class="tip" role="status" hidden></div>
<footer><p>FTE counts people on payroll, after time off, training and breaks. Net FTE is staffed minus required. Weeks run Monday to Sunday and count in the month their Wednesday falls in. These figures were fixed when the file was exported.</p></footer></main>
<script type="application/json" id="tips">{data}</script>
<script>{_JS}</script></body></html>
"""


_CSS = """
:root{--bg:%(BG)s;--line:%(BORDER)s;--soft:#e6e8e9;--ink:%(TEXT)s;--body:%(BODY)s;--mute:%(MUTED)s;--red:%(RED)s;--teal:%(TEAL)s;--tealbg:%(TEAL_BG)s;--dem:%(DEMAND)s;--sup:%(SUPPLY)s;--ok:%(COVERED)s;--mid:%(TIGHT)s;--bad:%(SHORT)s;color-scheme:light}
*{box-sizing:border-box;min-width:0}[hidden]{display:none!important}
.js .view[data-more]{display:none}.view[data-more]{margin-top:34px;border-top:8px solid var(--bg)}.view[data-more] .note{display:none}
body{margin:0;background:#e9ebec;color:var(--ink);font:16px/1.5 "Avenir Next",Avenir,"Segoe UI",system-ui,sans-serif}
.lr{position:relative;container-type:inline-size;background:#fff;max-width:1024px;margin:24px auto;border-top:4px solid var(--red);box-shadow:0 10px 30px #1928381f}
h2,h3,p,ol,figure{margin:0;padding:0}ol{list-style:none}
section,.mast,.pick,footer,.draft{padding-inline:clamp(16px,4cqw,44px)}
.mast{display:flex;gap:12px;align-items:center;padding-block:13px;border-bottom:1px solid var(--soft)}
.mark{display:grid;place-items:center;flex:none;min-width:38px;height:38px;padding:0 6px;border-radius:8px;background:var(--ink);color:#fff;font-weight:700;font-size:15px}
.mast small{display:block;color:var(--mute);font-size:13px;line-height:1.35}.mast .meta{margin-left:auto;text-align:right}
.draft{background:#f8f1e2;color:#6d4405;padding-block:9px;font-size:15px;overflow-wrap:anywhere}
button{font:inherit;color:inherit;background:none;border:0;cursor:pointer}
:focus-visible{outline:3px solid var(--teal);outline-offset:2px}
.pick{display:flex;flex-wrap:wrap;gap:6px 28px;padding-top:14px}.seg{display:flex;flex-wrap:wrap;gap:4px}
.seg button{min-height:38px;padding:6px 13px;border-radius:8px;font-size:14px;color:var(--body)}
.seg button:hover{background:var(--bg)}.seg button[aria-pressed=true]{background:var(--tealbg);color:#00535c;font-weight:600}
.lead{padding-top:24px}
h2{font-size:clamp(25px,4cqw,38px);line-height:1.12;font-weight:700;letter-spacing:-.012em;max-width:25em;text-wrap:balance;overflow-wrap:anywhere}
.sub{color:var(--body);margin-top:9px;max-width:72ch}
.eq{display:grid;grid-template-columns:auto auto auto auto auto minmax(0,1fr);column-gap:clamp(8px,2cqw,20px);margin-top:26px}
.eq div span{display:block;font-size:14px;color:var(--body);line-height:1.35}
.eq b{display:block;font-size:clamp(28px,4.8cqw,46px);line-height:1.14;font-weight:600;letter-spacing:-.02em}.eq .unk b{font-size:20px;line-height:1.6;letter-spacing:0}
.eq>i{font-style:normal;font-size:clamp(22px,3.4cqw,34px);color:var(--mute);padding-top:20px}
.eq .neg b{color:var(--bad)}.eq .pos b{color:var(--ok)}
.eq small{display:block;font-size:14px;color:var(--mute);line-height:1.35;margin-top:2px}
.eq .new{margin-left:clamp(8px,2.4cqw,28px);padding-left:clamp(12px,2.8cqw,32px);border-left:1px solid var(--line)}
.vs{color:var(--mute);font-size:14px;margin-top:10px;overflow-wrap:anywhere}
.note{margin-top:20px;background:var(--tealbg);border-radius:10px;padding:12px 18px;white-space:pre-line;overflow-wrap:anywhere}.note b{display:block;font-size:14px;color:#00535c}
.calls{display:grid;gap:8px 28px;margin:22px -12px 0}.n3{grid-template-columns:repeat(3,minmax(0,1fr))}.n2{grid-template-columns:repeat(2,minmax(0,1fr))}
.calls button{display:grid;grid-template-columns:24px minmax(0,1fr);gap:2px 10px;text-align:left;width:100%%;height:100%%;align-content:start;padding:12px;border-radius:10px}
.calls button:hover{background:var(--bg)}.calls button[aria-pressed=true]{background:var(--tealbg)}
.calls i{font-style:normal;grid-row:1/3;width:24px;height:24px;border-radius:50%%;background:var(--ink);color:#fff;font-size:13px;font-weight:600;display:grid;place-items:center}
.calls button[aria-pressed=true] i{background:var(--teal)}
.calls b{font-weight:650;font-size:17px;line-height:1.3;overflow-wrap:anywhere}.calls span{color:var(--body);font-size:15px;line-height:1.45}
h3{font-size:20px;line-height:1.25;font-weight:650;margin-top:34px;text-wrap:balance}
.key{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;color:var(--body);margin-top:7px}.key span{display:flex;align-items:center;gap:7px}
.key i{width:18px;height:5px;border-radius:2px}.k-sup{background:var(--sup)}.k-dem{background:var(--dem)}.k-gap{background:#e5b3b6}.k-spare{background:#d6ecf0}.k-oth{background:var(--ink)}
.plot{margin-top:8px}svg{display:block;width:100%%;height:auto;touch-action:pan-y}.slim{display:none!important;max-width:560px}
svg text{font-family:inherit;fill:var(--mute);font-size:13px}svg .v{fill:var(--ink);font-weight:600;paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round}
.gl{stroke:var(--soft)}.ax{stroke:var(--mute)}.td{stroke:var(--mute);stroke-dasharray:3 3}.ln{fill:none;stroke-width:2.5;stroke-linejoin:round}.ln.dem{stroke:var(--dem)}.ln.sup{stroke:var(--sup)}
.gap{fill:var(--bad);opacity:.3}.spare{fill:var(--sup);opacity:.16}.tri{fill:var(--sup)}.hol{fill:var(--mute)}.oth{stroke:var(--ink);stroke-width:2.5}
path.bad{fill:var(--bad)}path.mid{fill:var(--mid)}path.ok{fill:var(--ok)}.dim{opacity:.45}
.hi{display:none;fill:var(--tealbg)}.hi.on{display:block}.no circle{fill:var(--ink)}.no.on circle{fill:var(--teal)}.no text{fill:#fff;font-weight:600}.cur{stroke:var(--ink);display:none}.cur.on{display:block}
.tip{position:absolute;pointer-events:none;background:#fff;border:1px solid var(--line);border-radius:8px;box-shadow:0 6px 20px #19283826;padding:10px 12px;font-size:14px;width:236px;z-index:3}
.tip b{display:block;margin-bottom:4px}.tip div{display:flex;justify-content:space-between;gap:10px;color:var(--body);line-height:1.35;padding:1px 0}.tip em{font-style:normal;color:var(--ink);font-variant-numeric:tabular-nums;text-align:right}
.fine{color:var(--mute);font-size:14px;margin-top:6px;max-width:80ch}.also{margin-top:4px}
.pipe{display:grid;gap:14px;margin-top:14px}.pipe p{line-height:1.35}.pipe b{font-weight:650}.pipe span{color:var(--body);font-size:15px}
.trk{position:relative;height:24px;margin-top:5px;background:var(--bg);border-radius:4px;overflow:hidden}
.trk s{position:absolute;top:0;bottom:0;text-decoration:none;font-size:13px;line-height:24px;padding-left:8px;white-space:nowrap;overflow:hidden;border-right:2px solid #fff}
.t1{background:#cbd2d6}.t2{background:#8fc9d3}.t3{background:var(--sup);color:#fff;font-weight:600;border:0!important}
.mon{position:relative;height:20px;margin-top:4px;font-size:13px;color:var(--mute)}.mon span{position:absolute}
table{border-collapse:collapse;width:100%%;margin-top:8px;font-size:15px;font-variant-numeric:tabular-nums}
th{font-weight:600;color:var(--body);font-size:14px;text-align:right;padding:7px 8px}td{text-align:right;padding:8px;border-top:1px solid var(--soft)}
th:first-child,td:first-child{text-align:left;padding-left:0}th:last-child,td:last-child{padding-right:0}
td button{padding:4px 0;color:#00535c;text-decoration:underline;text-underline-offset:3px;text-align:left;overflow-wrap:anywhere}
.pill{display:inline-block;border-radius:6px;padding:2px 10px;font-size:14px;font-weight:600}
.short{background:#f9e9ea;color:var(--bad)}.tight{background:#f8f1e2;color:#7c4c06}.covered{background:#e8f1ed;color:#0b6344}.unknown{background:var(--bg);color:var(--body)}
footer{margin-top:34px;padding-block:16px 20px;background:var(--bg);color:var(--mute);font-size:13px;border-top:1px solid var(--soft)}
@container (max-width:800px){.eq{grid-template-columns:auto auto auto auto minmax(0,1fr)}.eq .new{grid-column:1/-1;margin:18px 0 0;padding:14px 0 0;border-left:0;border-top:1px solid var(--line);display:grid;grid-template-columns:auto minmax(0,1fr);gap:0 14px}.eq .new b{grid-row:1/4;grid-column:1;align-self:center}.eq .new small{margin:0}.eq .new span,.eq .new small{grid-column:2}.n3,.n2{grid-template-columns:minmax(0,1fr)}}
@container (max-width:700px){.wide{display:none!important}.slim{display:block!important}}
@container (max-width:460px){.eq{grid-template-columns:minmax(0,1fr) auto minmax(0,1fr) auto minmax(0,1fr);column-gap:6px}.eq b{font-size:26px}.eq>i{font-size:20px;padding-top:18px}.eq small{font-size:13px}table{font-size:14px}th,td{padding-inline:4px}}
@media(max-width:1072px){.lr{margin-block:0}}
@media print{body{background:#fff}.lr{margin:0;max-width:none;box-shadow:none;-webkit-print-color-adjust:exact;print-color-adjust:exact}.pick,.tip{display:none!important}.wide{display:block!important}.slim{display:none!important}figure,li,table,.eq{break-inside:avoid}}
""" % {k: getattr(P, k) for k in ("BG", "BORDER", "TEXT", "BODY", "MUTED", "RED", "TEAL", "TEAL_BG",
                                 "DEMAND", "SUPPLY", "COVERED", "TIGHT", "SHORT")}

# With scripts blocked (some mail previews) the first page shows, then every other
# line's whole range beneath it (`data-more`); only the single months are out of reach.
# Shows one page at a time, lights a callout's weeks, reads a week out. It works
# nothing out: every word and figure is already in the file.
_JS = """
(()=>{const r=document.querySelector('.lr'),tips=JSON.parse(document.getElementById('tips').textContent),tip=r.querySelector('.tip'),nav=r.querySelector('.pick'),all=[...r.querySelectorAll('.view')];
all.forEach(v=>{v.hidden=v!==all[0];v.removeAttribute('data-more')});let s=all[0].dataset.set,p=all[0].dataset.per,call=-1,at=-1;if(nav)nav.hidden=false;
const cur=()=>all.find(v=>v.dataset.set===s&&v.dataset.per===p);
const light=k=>{call=k;cur().querySelectorAll('[data-call]').forEach(e=>{const on=+e.dataset.call===k;e.tagName==='BUTTON'?e.setAttribute('aria-pressed',on):e.classList.toggle('on',on)})};
const hide=()=>{at=-1;tip.hidden=true;r.querySelectorAll('.cur.on').forEach(e=>e.classList.remove('on'))};
const show=()=>{hide();all.forEach(v=>v.hidden=v!==cur());light(-1);if(nav)nav.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.set===s||b.dataset.per===p))};
const read=(g,i)=>{const d=g.dataset,n=+d.n;if(i<0||i>=n)return hide();const t=tips[s][+d.a+i],b=g.getBoundingClientRect(),o=r.getBoundingClientRect(),k=b.width/d.w,x=(+d.l+(i+.5)*(d.w-d.l-d.r)/n);hide();at=i;
const c=g.querySelector('.cur');c.setAttribute('transform','translate('+x+' 0)');c.classList.add('on');
tip.replaceChildren(Object.assign(document.createElement('b'),{textContent:t[0]}),...t[1].map(([a,v])=>{const q=document.createElement('div');q.append(a,Object.assign(document.createElement('em'),{textContent:v}));return q}));
tip.hidden=false;const X=b.left-o.left+x*k,w=tip.offsetWidth;tip.style.left=(X+16+w>o.width?Math.max(0,X-16-w):X+16)+'px';tip.style.top=(b.top-o.top+22)+'px'};
r.querySelectorAll('svg').forEach(g=>{const f=e=>{const b=g.getBoundingClientRect(),d=g.dataset;read(g,Math.floor(((e.clientX-b.left)/b.width*d.w-d.l)/((d.w-d.l-d.r)/d.n)))};
g.onpointermove=g.onpointerdown=f;g.onpointerleave=g.onblur=hide;
g.onkeydown=e=>{const k={ArrowRight:1,ArrowLeft:-1}[e.key];if(k){e.preventDefault();read(g,Math.max(0,Math.min(g.dataset.n-1,at<0?0:at+k)))}if(e.key==='Escape')hide()}});
r.onclick=e=>{const b=e.target.closest('button');if(!b)return;const d=b.dataset;
if(d.call!==undefined)return light(+d.call===call?-1:+d.call);
if(d.set){s=d.set;show();if(b.closest('table'))r.scrollIntoView()}else if(d.per){p=d.per;show()}};show()})();
"""


# ---- the export --------------------------------------------------------------------------
_BAD_IN_FILE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def build(lines, dates: dict, plan: str | None = None, compare: str | None = None,
          name: str = "", note: str = "", choices: dict | None = None) -> dict:
    """One export: {"problem"} when it cannot be made, else {"html", "file",
    "headline", "summary", "remarks", "sandbox", "views"}.

    `lines` are names; `dates` is {"kind", and "month" | "quarter" | "from",
    "to"}; `plan` and `compare` are ids from `plan_choices` / `comparisons`.
    `sandbox` says the unsaved Sandbox is in it (see `keep_sandbox`)."""
    choices = choices or plan_choices()
    by_id = {p["id"]: p for p in choices["plans"]}
    if not by_id:
        return {"problem": choices["notice"] or "There is no plan to report."}
    plan = plan or choices["plans"][0]["id"]
    compare = compare or default_comparison(choices, plan)
    # never another plan than the one picked: a stale pick is said, not replaced
    if plan not in by_id or compare not in [i for i, _l in comparisons(choices, plan)]:
        return {"problem": "One of the plans you picked is no longer offered. Pick it again."}
    chosen = by_id[plan]
    order = list(engine._S().lobs)
    lines = [n for n in order if n in set(lines)] + [n for n in lines if n not in order]
    if not lines:
        return {"problem": "Tick at least one line of business."}

    def load(p):
        return (_plan_rows(engine._S().lobs) if p.get("open")
                else _file_rows(p.get("file"), approved=p["kind"] == "budget"))
    rows = load(chosen)
    if rows is None:
        return {"problem": "That plan could not be read. Check that the share is connected."}
    gone = [n for n in lines if n not in rows["lines"]]
    if gone:
        return {"problem": f"{_list(gone)} {'is' if len(gone) == 1 else 'are'} not in that plan. "
                           "Untick the line, or pick another plan."}
    rng = _range(rows["weeks"], dates)
    remarks, other, other_rows, last = [], None, None, None
    if compare == "before":
        other = {"kind": "before"}
        first = next((i for i in range(rng["a"], rng["b"] + 1)
                      if not engine._weeks_passed([rows["weeks"][i]])[0]), rng["a"])
        if first - max(MIN_BEFORE, rng["b"] - first + 1) < 0:      # it runs into last year
            y = engine._plan_year() - 1
            act = collab.read_active(engine._scen(), y)
            last = _file_rows((act or {}).get("file"))
            if last is None:
                remarks.append(f"The {y} plan was never published here, so there are no weeks "
                               "before to compare with. The comparison is left out." if not act else
                               f"The published {y} plan could not be read, so the weeks before are "
                               "left out.")
    elif compare != "none":
        other = choices["budget"] if compare == "budget" else by_id[compare]
        other_rows = load(other)
        if other_rows is not None and other_rows["weeks"] != rows["weeks"]:
            other_rows = None
            remarks.append("That plan covers different weeks, so the comparison is left out.")
        elif other_rows is None:
            remarks.append("The plan to compare with could not be read, so the comparison is left out.")
        if other_rows is None:
            other = None
    name, note = str(name or "").strip()[:NAME_MAX], str(note or "").strip()[:NOTE_MAX]
    rep = _Report(lines, rng, chosen, rows, other, other_rows, last, name, note, choices["own"])
    rep.who = choices["who"]
    views = [rep.view(s, p) for s in rep.sets for p in rep.periods]
    top = views[0]
    if other is not None and top["cmp"] is None and not remarks:
        remarks.append("There is nothing to compare these lines with there, so the comparison is "
                       "left out.")
    elif top["cmp"] and top["cmp"]["kind"] == "before":
        remarks.append(f"Compared with {top['cmp']['says']}.")
    if len({rows["lines"][x]["channel"] for x in lines}) > 1:
        apart = [q["name"] for q in rep.sets if q["many"] or not any(
            q["of"][0] in m["of"] for m in rep.sets if m["many"])]
        remarks.append(f"Phones and chat are not added together: {_list(apart)} each have their own page, "
                       f"and the file opens on {rep.sets[0]['name']}.")
    live = by_id.get("pub")
    for p in (chosen, other or {}):
        if live and p.get("kind") == "whatif" and p.get("saved") and p["saved"] < live["saved"]:
            remarks.append(f"“{p['name']}” was saved on {_wk(p['saved'])}, before version "
                           f"{live['version']} was published on {_wk(live['saved'])}, so it may miss "
                           "later changes.")
    n, past = rng["b"] - rng["a"] + 1, int(rep.passed[rng["a"]:rng["b"] + 1].sum())
    summary = (f"{_pl(n, 'week')}, {_wk(rep.weeks[rng['a']])} to {_end(rep.weeks[rng['b']])}: "
               f"{past} finished, {n - past} ahead.")
    tag = {"pub": f"v{chosen.get('version')}", "draft": "DRAFT", "whatif": "WHAT-IF"}[chosen["kind"]]
    what = lines[0] if len(lines) == 1 else f"{len(lines)} lines"
    title = f"Staffing report - {what} - {rng['file']} - {tag}"
    return {"problem": "", "html": _page(rep, views, title),
            "file": _BAD_IN_FILE.sub("_", title) + ".html", "headline": top["headline"],
            "summary": summary, "remarks": remarks, "views": views,
            "sandbox": has_sandbox(choices, plan, compare)}


def file_bytes(report: dict) -> bytes:
    """The file both apps write: UTF-8, LF line ends."""
    return report["html"].encode("utf-8")


def keep_sandbox(name: str = "") -> str:
    """Save the open Sandbox to My what-ifs under the name leadership saw, so
    what they agreed to can be opened again. The same plan under the same name
    is saved once. Returns what to tell the planner."""
    S = engine._S()
    if not S.get("sandbox"):
        return ""
    name = str(name or "").strip()[:NAME_MAX] or f"leadership report {_md(engine._today())}"
    try:
        blob = json.dumps([name, engine._serialize_lobs()], sort_keys=True, default=str)
        had, file = S.get("_lead_kept") or ("", "")
        if had == blob and (Path(engine._scen()) / file).exists():      # it may have been deleted since
            return f"Your Sandbox plan is already in My what-ifs as “{name}”."
        file = engine.save_whatif(name)
    except OSError as exc:
        return (f"The report was exported, but the Sandbox plan could not be saved to My what-ifs "
                f"({exc}). Save it from the Sandbox panel.")
    S["_lead_kept"] = (blob, file)
    return f"Your Sandbox plan was also saved to My what-ifs as “{name}”."
