"""
Importers for the real feeds the WFM team exports:

  * Skill_Mapping.csv  — the join table: Skill_ID / Queue_Name -> Line of Business
  * split.csv          — ACD hsplit interval export: the MEASUREMENT layer
                         (contacts offered/answered, handle time, service level,
                         abandons, staffed time, AUX)

Nothing here forecasts. The ACD export is the *reality check* against the
planner's built-in model: measured volume and AHT calibrate the demand
assumptions, measured staffed time and AUX give actual FTE and in-office
shrinkage, and measured SL/abandons say whether the staffing worked.

The WFM (WFM) feed was RETIRED on 2026-07-31 (manager ask 2026-07-30). It
is an OPERATIONAL forecast — intraday-shaped, horizon ending with the current
year — and setting it beside a long-range capacity plan invited comparisons
that confused more than they informed; its per-15-min Required_FTE also
inflated small queues about 2x, which the team already distrusted. Its ACTUALS
were the app's whole measurement layer, so they were not simply dropped: the
ACD export always carried the same measurements and the app now reads them.
Verified on real data before the removal — SL% and AHT agreed to within
0.27pp and a few seconds per queue. See git history for the loader.

Grain note: ACD rows are 15-min intervals. We roll up to weeks (Mon-anchored)
and always report how many *days* each week actually covers — a partial week
(the sanitized sample is a single day) must never be read as a full week.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

INTERVAL_HOURS = 0.25  # 15-minute intervals

# Fallback gross-up assumptions when the caller doesn't pass per-LOB ones.
DEFAULT_SHRINKAGE_PCT = 32.0
DEFAULT_PAID_HRS_WEEK = 40.0
DEFAULT_OCCUPANCY_PCT = 85.0
DEFAULT_MARGIN_PCT = 0.0


# ----------------------------------------------------------------------
# Report (mirrors data_io.ImportReport so the UI treats both the same)
# ----------------------------------------------------------------------
@dataclass
class ImportReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


# ----------------------------------------------------------------------
# Skill mapping
# ----------------------------------------------------------------------
@dataclass
class Mapping:
    split_to_lob: dict          # int Skill_ID -> LOB
    queue_to_lob: dict          # Queue_Name    -> LOB
    lobs: list                  # ordered unique LOBs

    def lob_for_split(self, code) -> str | None:
        try:
            return self.split_to_lob.get(int(code))
        except (TypeError, ValueError):
            return None

    def lob_for_queue(self, name) -> str | None:
        return self.queue_to_lob.get(str(name).strip())


def load_mapping(file, field_map: dict | None = None
                 ) -> tuple[Mapping | None, ImportReport]:
    """Read the skill→LOB join table. Like the feeds, its columns resolve via
    saved map → aliases → canonical names, so another system's export of the
    same table works once mapped."""
    rep = ImportReport()
    try:
        m = pd.read_csv(file, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        rep.errors.append(f"Could not read mapping: {exc}")
        return None, rep

    m, resolved, missing, auto = resolve_columns(m, "mapping", field_map)
    if missing:
        rep.errors.append(
            "Mapping file missing required field(s): "
            + ", ".join(f"{field_label(m)} ({m})" for m in missing)
            + ". Map them to this file's columns in Column mapping (Real Data).")
        return None, rep
    if auto:
        rep.notes.append("Auto-matched by alias: "
                         + ", ".join(f"{field_label(c)} ← {resolved[c]}"
                                     for c in auto))

    # A split or queue may name exactly ONE line of business. These are plain
    # dicts, so a key repeated on two rows with DIFFERENT LOBs used to let the
    # last row win silently — every one of that split's contacts landed under
    # one LOB and the other looked short, with nothing said. Reported from the
    # field 2026-07-30 against a mapping carrying both "<group>" and
    # "<group> (NH)". Splitting a new-hire queue out of its parent group is
    # exactly when this happens, and it is invisible in the totals.
    #
    # A key repeated with the SAME LOB is fine and common (one queue listed on
    # several rows) — only a genuine conflict is worth a warning.
    split_to_lob, queue_to_lob = {}, {}
    conflicts: dict[str, set] = {}

    def _claim(store, key, lob, label):
        prev = store.get(key)
        if prev is not None and prev != lob:
            conflicts.setdefault(f"{label} {key!r}", {prev}).add(lob)
        store[key] = lob

    for _, r in m.iterrows():
        lob = str(r["Line_of_Business"]).strip()
        if not lob or lob.lower() == "nan":
            continue
        if pd.notna(r["Skill_ID"]):
            try:
                _claim(split_to_lob, int(r["Skill_ID"]), lob, "Split")
            except (TypeError, ValueError):
                pass
        if pd.notna(r["Queue_Name"]) and str(r["Queue_Name"]).strip():
            _claim(queue_to_lob, str(r["Queue_Name"]).strip(), lob, "Queue")

    if conflicts:
        rep.warnings.append(
            f"{len(conflicts)} split/queue key(s) are mapped to MORE THAN ONE "
            "line of business — the last row in the file wins, so those "
            "contacts all land under one LOB and the other reads short. Fix "
            "the mapping file: "
            + "; ".join(f"{k} → {' / '.join(sorted(v))}"
                        for k, v in sorted(conflicts.items())[:8])
            + ("; …" if len(conflicts) > 8 else ""))

    lobs = sorted(set(split_to_lob.values()) | set(queue_to_lob.values()))
    if not lobs:
        rep.errors.append("Mapping produced no lines of business.")
        return None, rep
    rep.notes.append(
        f"Mapped {len(split_to_lob)} skill(s) and {len(queue_to_lob)} queue(s) "
        f"to {len(lobs)} LOB(s).")
    return Mapping(split_to_lob, queue_to_lob, lobs), rep


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------
def _read_concat(files) -> pd.DataFrame:
    frames = [pd.read_csv(f, encoding="utf-8-sig") for f in files]
    return pd.concat(frames, ignore_index=True)


def _week_start(d: pd.Series) -> pd.Series:
    """Monday of the week for a date-like series, as ISO 'YYYY-MM-DD'."""
    dt = pd.to_datetime(d, errors="coerce")
    monday = dt - pd.to_timedelta(dt.dt.day_of_week, unit="D")
    return monday.dt.date.astype("string")


def _seated_hrs_to_fte(seated_hrs, shrink_pct, paid_hrs_week) -> float:
    """On-roll FTE needed = seated-hours grossed up for shrinkage / paid hours."""
    denom = paid_hrs_week * (1 - shrink_pct / 100)
    return seated_hrs / denom if denom > 0 else np.nan


# ----------------------------------------------------------------------
# Vendor-agnostic column mapping
#
# The app works in CANONICAL field names (the ones the engine and rollups
# use). Any vendor's export — ACD today, another ACD tomorrow, a
# hand-built CSV — is admitted by mapping ITS headers onto these. Resolution order:
#   1. an explicit saved map (planner picked the columns in the UI), then
#   2. alias auto-detection (case/punctuation-insensitive), then
#   3. the canonical name itself.
# Required fields still block the import when unresolved — loudly, naming
# exactly what is missing. Unknown extra columns are always ignored.
# ----------------------------------------------------------------------
FIELDS = {
    "mapping": [   # the join table itself (any WFM/ACD vendor's export of it)
        ("Skill_ID", True, ("skill id", "skill", "split", "split id", "queue id",
                            "acd skill", "skill number")),
        ("Line_of_Business", True, ("line of business", "lob", "business line",
                                    "department", "team", "service")),
        ("Queue_Name", True, ("queue name", "queue", "ctgroup", "contact group",
                              "management unit", "mu")),
    ],
    "acd": [   # staffed-time + AUX feed (ACD hsplit / IEX-side ACD / …)
        ("row_date", True, ("row date", "date", "day")),
        ("split", True, ("split", "skill", "skill id", "skill_id", "queue id",
                         "split/skill", "group")),
        ("i_stafftime", True, ("staffed time", "staff time", "staffed seconds",
                               "stafftime", "logged in time", "staffed_sec")),
        ("i_auxtime", True, ("aux time", "auxtime", "total aux", "aux seconds",
                             "aux_sec", "unavailable time")),
        ("starttime", False, ("start time", "interval", "time", "interval start")),
        ("i_availtime", False, ("available time", "avail time", "idle time")),
        ("i_acdtime", False, ("acd time", "talk time", "handle time")),
        ("i_acwtime", False, ("acw time", "after call work", "wrap time")),
        ("i_othertime", False, ("other time",)),
        # --- measurement columns (added 2026-07-31) -------------------------
        # The ACD export always carried these; the app just never read them.
        # They make this feed a complete measurement layer on its own —
        # volume, AHT, service level — which is what lets the WFM feed be
        # dropped without losing measured CPM, seasonality-derive, the CPM
        # trend seed or reconciliation (manager ask 2026-07-30).
        #
        # ALL OPTIONAL, deliberately: a planner mid-migration, or any vendor
        # export without them, must keep loading exactly as before. Absent
        # columns mean the measurement rows are omitted, never zero — a
        # fabricated 0 contacts would read as a real quiet week.
        #
        # Formulas are NOT invented here; they are the definitions already
        # verified against the WFM feed on real data by crosscheck_metrics.py:
        #     SL%  = acceptable / callsoffered
        #     AHT  = (acdtime + holdtime + acwtime) / acdcalls
        # Hold time IS in the numerator — that inclusion is what made ACD and
        # WFM agree. Aliases stay NARROW: these sit beside i_acdtime/i_acwtime,
        # whose alias lists already cover the generic phrasings, and a
        # too-clever alias here would collide with them (see resolve_columns).
        ("callsoffered", False, ("calls offered", "offered", "contacts offered")),
        ("acdcalls", False, ("acd calls", "answered calls", "handled calls")),
        ("acdtime", False, ()),
        ("holdtime", False, ("hold time",)),
        ("acwtime", False, ()),
        ("abncalls", False, ("abandoned calls", "abandons")),
        ("acceptable", False, ("calls answered in service level", "within sl")),
        ("servicelevel", False, ("service level threshold", "sl threshold")),
        # ASA's numerator. Occupancy needs no new column either — it is
        # (i_stafftime − i_availtime − i_auxtime) / (i_stafftime − i_auxtime),
        # all three already above; `i_availtime` is the one that makes it
        # right, so an export without it OMITS occupancy rather than falling
        # back to a different definition under the same name. Both readings
        # were WFM-only until 2026-07-31; deriving them here is what let the
        # WFM feed go without quietly losing two metrics off the
        # reconciliation.
        ("anstime", False, ("answer time", "total answer time")),
    ],
}


# Human labels for the canonical fields — what planners see in the column
# mapper and in import warnings (the canonical name rides along in parentheses
# so warnings stay greppable). One home: UI and reports both read from here.
FIELD_LABELS = {
    "Skill_ID": "Split / skill ID",
    "Line_of_Business": "Line of business",
    "Queue_Name": "Queue name",
    "row_date": "Date",
    "split": "Split / skill number",
    "i_stafftime": "Staffed time (sec)",
    "i_auxtime": "AUX time (sec)",
    "starttime": "Interval start time",
    "i_availtime": "Available (idle) time (sec)",
    "i_acdtime": "Talk time (sec)",
    "i_acwtime": "After-call work time (sec)",
    "i_othertime": "Other time (sec)",
    "callsoffered": "Contacts offered",
    "acdcalls": "Contacts answered",
    "acdtime": "Talk time, total (sec)",
    "holdtime": "Hold time, total (sec)",
    "acwtime": "After-call work, total (sec)",
    "abncalls": "Abandoned contacts",
    "acceptable": "Contacts answered within service level",
    "servicelevel": "Service level threshold (sec)",
    "anstime": "Answer (queue wait) time, total (sec)",
}


# The ACD measurement columns, in one place: load_split coerces whichever of
# them an export carried, split_weekly rolls up whichever survived. Keeping the
# list here (not inline in two functions) is what stops the two drifting.
MEASURE_COLS = ["callsoffered", "acdcalls", "acdtime", "holdtime", "acwtime",
                "abncalls", "acceptable", "servicelevel", "anstime"]


def field_label(name: str) -> str:
    """Plain-English label for a canonical field name (falls back to itself)."""
    return FIELD_LABELS.get(name, name)


def _key(s) -> str:
    """Header comparison key: case- and punctuation-insensitive."""
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def peek_headers(files) -> list[str]:
    """Column headers of the export(s) — readable even when the import fails,
    so the planner can map columns by hand in the UI."""
    files = files if isinstance(files, (list, tuple)) else [files]
    f = files[0]
    # An upload is a stream: reading the header row leaves it past the header,
    # so the real import that follows would see an empty file. Put it back.
    pos = f.tell() if hasattr(f, "seek") else None
    try:
        return list(pd.read_csv(f, encoding="utf-8-sig", nrows=0).columns)
    except Exception:  # noqa: BLE001
        return []
    finally:
        if pos is not None:
            f.seek(pos)


def clean_split_codes(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Keep only rows whose `split` is a finite WHOLE number, as int64 — the
    one rule for every reader of an ACD export (the Real Data import and the
    ACD Shrinkage page). Returns (clean frame, warning or None).

    Only finite whole numbers are split codes: "inf" would crash the int
    cast, "1e30" would saturate, and 101.5 would silently land in split 101.
    A report footer ("Grand Total") or a repeated header row is named in the
    warning and set aside like any other row the mapping cannot place."""
    codes = pd.to_numeric(df["split"], errors="coerce")
    txt = df["split"].astype(str).str.strip()
    arr = codes.to_numpy(dtype=float)
    fin = np.where(np.isfinite(arr), arr, 0)
    whole = np.isfinite(arr) & (arr == np.floor(fin)) & (np.abs(fin) < 1e12)
    codes = codes.where(whole)
    bad = codes.isna() & df["split"].notna() & (txt != "") & (txt.str.lower() != "nan")
    warn = None
    if bad.any():
        ex = list(dict.fromkeys(txt[bad].tolist()))
        warn = (f"{int(bad.sum()):,} row(s) with an invalid split code excluded — "
                f"not a whole number (e.g. {', '.join(repr(x) for x in ex[:3])}); "
                "usually a report total or a repeated header row in the export.")
    out = df[codes.notna()].copy()
    out["split"] = codes[codes.notna()].astype("int64")
    return out, warn


def drop_overlapping_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """One interval counted once (audit 2026-10-14 #21). A folder or pattern
    that holds overlapping exports — a weekly pull beside the daily ones, or
    the same day exported twice — used to be concatenated and SUMMED, so
    those days read as double volume and double staffed time with no warning.

    Rows that repeat EXACTLY are dropped. Rows that share an interval key but
    DISAGREE (a re-pull with corrections) are kept and named, because which
    one is right is the planner's call, not the parser's. Keyed on
    (row_date, starttime, split) plus `acd` when present, so two ACD servers
    reusing split numbers are never collapsed. The key check is cheap; the
    full-row comparison only runs on the rows that collide."""
    key = [c for c in ("row_date", "starttime", "acd", "split") if c in df.columns]
    if not {"row_date", "starttime", "split"} <= set(key):
        return df, None
    collide = df.duplicated(key, keep=False)
    if not collide.any():
        return df, None
    sub = df[collide]
    exact = sub.duplicated(keep="first")
    out = df.drop(index=sub.index[exact.to_numpy()])
    clash = out.duplicated(key, keep=False)
    msgs = []
    if exact.any():
        msgs.append(f"{int(exact.sum()):,} duplicate interval row(s) dropped — the "
                    "same interval was in more than one file (overlapping exports "
                    "in the folder or pattern); each is counted once.")
    if clash.any():
        msgs.append(f"{int(clash.sum()):,} interval row(s) appear in more than one "
                    "file with DIFFERENT numbers (e.g. a re-pull) — both are still "
                    "counted, so those intervals read high. Remove the older file.")
    return out, " ".join(msgs) or None


def resolve_columns(df: pd.DataFrame, feed: str, saved_map: dict | None = None
                    ) -> tuple[pd.DataFrame, dict, list[str], list[str]]:
    """Rename a vendor export's columns to canonical names.

    Returns (renamed_df, resolved {canonical: source_column},
             missing_required, auto_detected_canonicals). Never guesses past
    the alias table; anything unresolved is reported, not invented.

    Resolution runs in TWO PASSES, and the order is load-bearing: every exact
    and planner-saved match is claimed BEFORE any alias guess, and a source
    column already claimed is never handed to a second canonical.

    Why (2026-07-31, adding the ACD measurement columns): the ACD export
    carries BOTH `i_acdtime` (interval talk time) and `acdtime` (talk time for
    the AHT numerator) — different columns — while `i_acdtime`'s alias list
    contains "acd time", which normalizes to exactly `acdtime`. Resolving
    field-by-field, an export missing `i_acdtime` would let its alias claim the
    `acdtime` column, and then `acdtime`'s own EXACT match would claim it too.
    Both canonicals map to one source, the rename dict collapses, and one field
    silently ends up holding the other's numbers — an AHT wrong by the width of
    after-call work with nothing on screen to say so. A guess must never beat a
    certainty, and the same column must never mean two things."""
    saved = {k: v for k, v in (saved_map or {}).items() if v}
    by_key = {_key(c): c for c in df.columns}
    resolved, missing, auto = {}, [], []
    claimed: set[str] = set()

    # Pass 1 — certainties: the planner's explicit pick, then the canonical
    # name appearing verbatim in the export.
    for canon, _required, _aliases in FIELDS[feed]:
        src_col = None
        if canon in saved and saved[canon] in df.columns:
            src_col = saved[canon]                       # planner's explicit pick
        elif canon in df.columns:
            src_col = canon                              # already canonical
        if src_col is not None:
            resolved[canon] = src_col
            claimed.add(src_col)

    # Pass 2 — guesses: alias auto-detect, over what pass 1 left unclaimed.
    for canon, _required, aliases in FIELDS[feed]:
        if canon in resolved:
            continue
        for cand in (canon,) + tuple(aliases):
            hit = by_key.get(_key(cand))
            if hit is not None and hit not in claimed:
                resolved[canon] = hit
                claimed.add(hit)
                auto.append(canon)
                break

    missing = [c for c, required, _ in FIELDS[feed] if required and c not in resolved]
    renamed = df.rename(columns={v: k for k, v in resolved.items() if v != k})
    return renamed, resolved, missing, auto


def load_split(files, mapping: Mapping, field_map: dict | None = None
               ) -> tuple[pd.DataFrame, ImportReport]:
    """Read ACD interval export(s) (ACD hsplit, …). `field_map` = saved
    {canonical: source column} from the UI mapper."""
    rep = ImportReport()
    files = files if isinstance(files, (list, tuple)) else [files]
    try:
        df = _read_concat(files)
    except Exception as exc:  # noqa: BLE001
        rep.errors.append(f"Could not read ACD export: {exc}")
        return pd.DataFrame(), rep

    df, resolved, missing, auto = resolve_columns(df, "acd", field_map)
    if missing:
        rep.errors.append(
            "ACD export missing required field(s): "
            + ", ".join(f"{field_label(m)} ({m})" for m in missing)
            + ". Map them to this file's columns in Column mapping "
              "(Real Data page).")
        return pd.DataFrame(), rep
    if auto:
        rep.notes.append("Auto-matched by alias: "
                         + ", ".join(f"{field_label(c)} ← {resolved[c]}"
                                     for c in auto))

    df = df.copy()
    # Split codes are NUMBERS. A report footer ("Grand Total"), a stray header
    # row or a typo used to reach `int(c)` in the warning below and raise —
    # and the boot-time autoload had nothing above it, so one cell crashed
    # every page for every planner (audit 2026-10-14). Non-numeric codes are
    # now named and set aside like any other row the mapping cannot place.
    df, _warn = clean_split_codes(df)
    if _warn:
        rep.warnings.append(_warn)
    df, _warn = drop_overlapping_rows(df)
    if _warn:
        rep.warnings.append(_warn)
    df["LOB"] = df["split"].map(mapping.lob_for_split)
    unmapped = sorted(set(df.loc[df["LOB"].isna(), "split"].dropna().unique()))
    if unmapped:
        rep.warnings.append(
            f"{len(unmapped)} ACD split code(s) not in mapping — excluded: "
            + ", ".join(str(int(c)) for c in unmapped))
    df = df[df["LOB"].notna()].copy()
    if df.empty:
        rep.errors.append("No ACD split rows matched the mapping.")
        return pd.DataFrame(), rep

    # The measurement columns get the SAME coercion discipline as the time
    # columns — they are optional, so only the ones this export actually
    # carried are touched.
    # i_availtime joined this list 2026-10-14: it feeds the occupancy residual,
    # and left as raw text a "-" or "1,000" made the weekly sum raise.
    for c in (["i_stafftime", "i_auxtime"]
              + (["i_availtime"] if "i_availtime" in df.columns else [])
              + [m for m in MEASURE_COLS if m in df.columns]):
        raw = df[c]
        coerced = pd.to_numeric(raw, errors="coerce")
        blank = raw.isna() | (raw.astype(str).str.strip() == "")
        malformed = int((~blank & coerced.isna()).sum())
        if malformed:
            # Corruption stays UNKNOWN (NaN), never a fake observed 0 — zero
            # staffed time is a real possible measurement (audit#2 2026-07-14).
            # Name what the affected weeks actually lose. This used to say
            # "missing staffing" for every column, which was wrong the moment
            # the measurement columns landed (2026-07-31) — a corrupt
            # callsoffered does not cost you staffing, it costs you volume.
            _lost = ("staffing" if c in ("i_stafftime", "i_auxtime")
                     else "occupancy" if c == "i_availtime"
                     else "this measurement")
            rep.warnings.append(
                f"ACD '{field_label(c)}' ({c}): {malformed:,} MALFORMED non-blank value(s) kept as "
                f"missing — affected weeks show missing {_lost}, not an "
                "understated figure. Check the export format.")
        # legitimate blanks = 0 (an interval with no AUX/staffed seconds);
        # malformed non-blanks stay NaN (unknown), valid values pass through.
        # EXCEPT idle time: a blank i_availtime is "not measured", and filling
        # it with 0 reads as "never idle" → occupancy 100%. Left NaN, a column
        # that is present but empty omits occupancy exactly like a missing one.
        df[c] = coerced if c == "i_availtime" else coerced.mask(blank & coerced.isna(), 0.0)
    df["Week"] = _week_start(df["row_date"])
    df["_date"] = pd.to_datetime(df["row_date"], errors="coerce").dt.date
    bad_dates = int(df["_date"].isna().sum())
    if bad_dates:
        rep.warnings.append(
            f"{bad_dates:,} ACD row(s) have unreadable dates — EXCLUDED from "
            "weekly rollups (date-format change in the export is the usual cause).")
        df = df[df["_date"].notna()].copy()
        if df.empty:
            rep.errors.append("Every ACD row had an unreadable date — import "
                              "rejected rather than shown as empty weeks.")
            return pd.DataFrame(), rep
    rep.notes.append(f"Loaded {len(df):,} ACD interval rows across "
                     f"{df['_date'].nunique()} day(s).")
    return df, rep


def split_weekly(df: pd.DataFrame, assumptions: dict | None = None
                 ) -> pd.DataFrame:
    """Weekly per-LOB actual staffed FTE + measured in-office shrinkage %, and
    — when the export carried the measurement columns — actual volume, AHT,
    service level and abandons (added 2026-07-31).

    Those extra columns are what make this feed a measurement layer in its own
    right rather than a staffing-time feed, so the WFM feed's forecast can be
    dropped without taking the app's actuals with it.

    Every measurement is OMITTED when its source column is absent, never
    defaulted to 0: a fabricated zero would read as a genuinely quiet week and
    silently drag measured CPM and the derived seasonality curve down."""
    assumptions = assumptions or {}
    have = [c for c in MEASURE_COLS if c in df.columns]
    rows = []
    for (lob, week), g in df.groupby(["LOB", "Week"]):
        a = assumptions.get(lob, {})
        paid = float(a.get("paid_hours_per_week", DEFAULT_PAID_HRS_WEEK))
        staff_hrs = g["i_stafftime"].sum(min_count=1) / 3600   # missing ≠ 0
        aux_hrs = g["i_auxtime"].sum(min_count=1) / 3600
        days = g["_date"].nunique()
        # Staffed hours are already net of AUX-out-of-office by ACD definition;
        # in-office shrink here = AUX time as a share of staffed time.
        shrink_pct = (aux_hrs / staff_hrs * 100) if staff_hrs else np.nan
        row = {
            "LOB": lob, "Week": week, "Days Covered": days,
            "Actual Staffed FTE": round(staff_hrs / paid, 1) if paid else np.nan,
            "Staffed Hrs": round(staff_hrs, 1),
            "AUX Hrs": aux_hrs,                 # unrounded: calibration sums it
            "In-Office Shrink %": round(shrink_pct, 1) if pd.notna(shrink_pct) else np.nan,
        }

        def tot(col):
            """Week total, or NaN when the column is absent/entirely missing —
            `min_count=1` is what keeps 'no data' from summing to a real 0."""
            return g[col].sum(min_count=1) if col in have else np.nan

        offered, answered = tot("callsoffered"), tot("acdcalls")
        talk, hold, acw = tot("acdtime"), tot("holdtime"), tot("acwtime")
        accepted, abandoned = tot("acceptable"), tot("abncalls")

        if pd.notna(offered):
            row["Actual Contacts"] = float(offered)
        if pd.notna(answered):
            row["Answered Contacts"] = float(answered)
        # AHT = (talk + hold + acw) / answered — hold time INCLUDED; that
        # inclusion is what made this agree with the WFM feed on real data
        # (crosscheck_metrics.py). Divide by ANSWERED, not offered: an
        # abandoned contact consumed no handle time.
        # All three parts or no AHT at all. `hold or 0` read like a fallback
        # but NaN is truthy, so it never fired — and a talk-only AHT would
        # understate handle time (and Required) without saying so. An export
        # without hold or ACW shows no measured AHT, honestly blank.
        if (pd.notna(talk) and pd.notna(hold) and pd.notna(acw)
                and pd.notna(answered) and answered > 0):
            handle = float(talk) + float(hold) + float(acw)
            row["Actual AHT (sec)"] = round(handle / float(answered), 1)
            row["Handle Sec"] = handle          # unrounded: calibration sums it
            # Intervals that answered contacts but have a blank talk, hold or
            # after-call time add nothing for that part, so the week's AHT can
            # be UNDERSTATED. The figure is kept (a blank may also mean "none")
            # and the count rides along so calibration can say so.
            parts = [c for c in ("acdtime", "holdtime", "acwtime") if c in have]
            gaps = int(((pd.to_numeric(g["acdcalls"], errors="coerce") > 0)
                        & g[parts].isna().any(axis=1)).sum())
            if gaps:
                row["Handle Gaps"] = float(gaps)
        if pd.notna(accepted) and pd.notna(offered) and offered > 0:
            row["Actual SL %"] = round(float(accepted) / float(offered) * 100, 1)
        if pd.notna(abandoned):
            row["Abandoned Contacts"] = float(abandoned)
            if pd.notna(offered) and offered > 0:
                row["Abandon %"] = round(float(abandoned) / float(offered) * 100, 1)
        # ASA = total answer (queue wait) time / answered. Was a WFM-only
        # reading until 2026-07-31; deriving it here is what stopped the WFM
        # removal quietly costing the reconciliation two rows.
        answer_t = tot("anstime")
        if pd.notna(answer_t) and pd.notna(answered) and answered > 0:
            row["Actual ASA (sec)"] = round(float(answer_t) / float(answered), 1)
        # Occupancy — the share of ON-PHONE time actually spent working:
        #
        #     (i_stafftime − i_availtime − i_auxtime)
        #     ----------------------------------------
        #             (i_stafftime − i_auxtime)
        #
        # Definition given by the user 2026-08-01 (WFM professional; this is the
        # standard ACD derivation) and it CORRECTS the first attempt, which was
        # (i_acdtime + i_acwtime) / i_stafftime. That was wrong twice over:
        #   * the DENOMINATOR carried AUX, so time an agent was never available
        #     for counted against them — MS runs 38% AUX, so it alone dragged
        #     the figure down by a third;
        #   * the NUMERATOR enumerated only talk + ACW, missing hold, ringing
        #     and everything in i_othertime (335k seconds on MS in one day).
        # On the sample it read Customer Support at 44.0% against a truth of
        # 78.2% — the difference between "we are half idle" and "we are running
        # just under target", which is a staffing decision.
        #
        # Writing it as a RESIDUAL is the point: anything that is not idle and
        # not AUX is occupied, so hold, ringing and any future state are counted
        # without anyone having to remember to add a column for them.
        #
        # NB this is a MEASUREMENT of what occupancy ran at, not the
        # `occupancy_pct` ASSUMPTION the engine sizes with — same word, two
        # different things, and only one of them is evidence.
        avail = (g["i_availtime"].sum(min_count=1)
                 if "i_availtime" in df.columns else np.nan)
        if pd.notna(avail) and pd.notna(staff_hrs) and pd.notna(aux_hrs):
            staff_s, aux_s = float(staff_hrs) * 3600, float(aux_hrs) * 3600
            on_phone = staff_s - aux_s            # logged in and not in AUX
            if on_phone > 0:
                # Deliberately NOT clamped to [0, 100]: a negative or >100
                # reading means the export's own time buckets do not reconcile,
                # and that is a data-health finding the planner should see, not
                # something to round away into a plausible-looking number.
                row["Occupancy % (actual)"] = round(
                    (on_phone - float(avail)) / on_phone * 100, 1)
        if "servicelevel" in have:
            # The SL THRESHOLD in seconds (20/40/120) — a label for the SL%
            # above, not a measurement. It is a per-queue setting, so a week
            # mixing queues with different thresholds has no single answer:
            # report the modal value and only when the week agrees on one.
            thr = pd.to_numeric(g["servicelevel"], errors="coerce").dropna()
            thr = thr[thr > 0]
            if not thr.empty and thr.nunique() == 1:
                row["SL Threshold (sec)"] = float(thr.iloc[0])
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["LOB", "Week"]).reset_index(drop=True) if not out.empty else out
