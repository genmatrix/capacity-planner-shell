"""Multi-planner collaboration on a shared network drive.

Each plan YEAR is its own active plan, with its own pointer and its own lock, so
2026 can stay the operating plan while the team builds 2027. Within a year the
team works one plan at a time (spreadsheet-style single writer). This
module owns the three shared-state primitives that live in the scenarios folder
on the share — no database, no server:

  active-<year>.json — pointer naming that year's blessed snapshot + version.
  edit-<year>.lock   — who holds edit control FOR THAT YEAR + heartbeat.
  vNNNN ....json / personal ....json — immutable snapshots (the audit trail).

Design choices:
  * Edit control is a cooperative lock. Acquire is atomic via O_EXCL create;
    a stale lock (no heartbeat within LOCK_STALE_MIN) or an explicit force lets
    another planner take over — always surfaced with a warning in the UI.
  * Publishing writes a NEW immutable snapshot and advances active.json; old
    versions are never mutated, so "restore vN" just publishes a fresh version
    carrying vN's content. That gives a full who/when/what changelog for free.
  * Sandbox what-ifs are saved as `personal` snapshots and never touch the
    pointer, so a read-only viewer can branch off without the lock.

All functions take the scenarios directory as their first argument so the app
can point them at the share path.
"""
import copy
import getpass
import json
import os
import re
import socket
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------- team folder
# Where everything the TEAM shares lives: scenarios/ (plans, locks, drafts,
# budget pointers) and the team config files (data_paths.json,
# holidays.json, field_maps.json, acd_maps.json, branding.json).
#
# `CP_TEAM_DIR` names it; the launcher sets it to the share folder it pushd's
# into. Unset, it is the launch folder (".") — exactly how scenarios/ always
# resolved, so a dev run from the repo, the playground and every check
# (which chdir into a tempdir first) behave as before. It is deliberately NOT
# the code's own folder (2026-10-28): that is what lets the code run from a
# local copy while the team state stays on the share. Kept RELATIVE when
# unset, so it follows a chdir — the checks' isolation depends on that.
TEAM_DIR = Path(os.environ.get("CP_TEAM_DIR", "").strip() or ".")

LOCK_STALE_MIN = 5  # a lock older than this (no heartbeat) may be taken over
# Refresh the heartbeat at most this often. Comfortably inside LOCK_STALE_MIN,
# and it turns a per-rerun share WRITE into roughly one per minute.
HEARTBEAT_MIN_SEC = 45


# ---------------------------------------------------------------- identity
def who() -> str:
    try:
        return getpass.getuser() or "unknown"
    except Exception:
        return "unknown"


def host() -> str:
    try:
        return socket.gethostname()
    except Exception:
        return "?"


# ---------------------------------------------------------------- time utils
def _now() -> datetime:
    return datetime.now()


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _parse(s: str):
    try:
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def age_min(iso: str) -> float:
    """Minutes since the given timestamp (huge number if unparseable)."""
    dt = _parse(iso or "")
    return 1e9 if dt is None else (_now() - dt).total_seconds() / 60.0


# Lock times are judged in UTC (field report 2026-10-28: a planner in PST saw
# an EST colleague's lock as FREE a minute after its last heartbeat). The
# stamps above are naive LOCAL wall-clock strings, so a heartbeat written at
# 13:01 Eastern read as 13:01 Pacific on the other PC: three hours stale.
#
# Each lock time is now written TWICE: the legacy local field, unchanged, plus
# `<field>_utc` ("...Z"). The legacy field stays so a session still running
# the previous code keeps reading the format it knows: had it changed, that
# old parser would fail, call every new lock stale, and offer to take a lock
# someone is actively using. New code prefers the UTC field. A record with
# only the legacy field (written by old code) is read as THIS machine's local
# time, which is the old behaviour and right whenever both PCs share a zone.
# That mixed state ends when everyone has relaunched on the update.
def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(s: str):
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except Exception:
        return None


def lock_stamp(info: dict | None, key: str):
    """An aware datetime for a lock time (`heartbeat` / `acquired_at`): the
    UTC field when present, else the legacy local one read as local time."""
    if not info:
        return None
    dt = _parse_utc(info.get(f"{key}_utc") or "")
    if dt is not None:
        return dt
    dt = _parse(info.get(key) or "")
    return dt.astimezone() if dt is not None else None   # naive = local


def lock_age_min(info: dict | None) -> float:
    """Minutes since the lock's last heartbeat (else its acquisition), in
    UTC. Huge if neither parses — an unreadable lock is a stale one."""
    dt = lock_stamp(info, "heartbeat") or lock_stamp(info, "acquired_at")
    return 1e9 if dt is None else (_utcnow() - dt).total_seconds() / 60.0


def lock_local_str(info: dict | None, key: str) -> str:
    """A lock time in THE VIEWER's own clock, `YYYY-MM-DD HH:MM` — so a
    colleague in another zone sees when it was in their time, not the
    writer's."""
    dt = lock_stamp(info, key)
    return dt.astimezone().strftime("%Y-%m-%d %H:%M") if dt is not None else ""


def _stamp_now(rec: dict, *keys: str) -> dict:
    """Set lock time fields to now: the legacy local form and its UTC twin."""
    now = _utcnow()
    for k in keys:
        rec[k] = _iso(now.astimezone().replace(tzinfo=None))
        rec[f"{k}_utc"] = _iso_utc(now)
    return rec


# ---------------------------------------------------------------- low-level io
def _dir(d) -> Path:
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _atomic_write(path: Path, text: str, _count: bool = True):
    """Write via temp + os.replace so readers never see a half-written file.

    `_count=False` keeps the background draft writer's time out of IO_PERF —
    that tally is "share I/O the planner WAITED on this run", and the whole
    point of the async writer is that nobody waits on it."""
    t0 = time.perf_counter()
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)  # atomic rename on the same volume
    # Any write to shared state invalidates every cache layer — otherwise a
    # read later in the SAME run would serve the pre-write value (take-control
    # read back a stale lock and stayed read-only: 11 checks red, 2026-08-10).
    _invalidate(path)
    if _count:
        IO_PERF["s"] += time.perf_counter() - t0
        IO_PERF["n"] += 1


# ---------------------------------------------------------------- per-run memo
# Pointers and the lock are read UNCACHED by design — that is how a colleague's
# publish or takeover becomes visible without a refresh button. But within ONE
# script run the same file was being fetched three to five times (measured
# 2026-08-10: 6 pointer reads, 5 directory scans and 3 existence checks for a
# single grid edit), and its value cannot change mid-run. On a slow SMB share
# every one of those is a round trip, and round trips are what the planner
# feels — 20 of them at ~250 ms is the 5-7 second freeze they reported.
#
# So: memoize for the DURATION of a run, and drop it when the next run starts.
# Liveness across reruns is unchanged, which is the property that matters.
# Every writer below clears the memo, so a read after a write in the same run
# still sees the write.
_RUN_MEMO: dict = {}


# Share-I/O cost of the CURRENT script run, for the sidebar's timing line —
# the user cannot see round trips, so the app tells them (2026-08-13, after
# an assumption change measured at 15 seconds on the real share while the
# dev model said 2-3: stop estimating, let each deployment report itself).
IO_PERF = {"s": 0.0, "n": 0}


def new_run() -> None:
    """Drop the per-run memo and the I/O tally. Called once at the top of
    each script run."""
    _RUN_MEMO.clear()
    IO_PERF["s"] = 0.0
    IO_PERF["n"] = 0


def _memo(key, produce):
    if key not in _RUN_MEMO:
        _RUN_MEMO[key] = produce()
    return _RUN_MEMO[key]


def _read_json(path: Path):
    # No `exists()` pre-check: on a network share that is a SECOND round trip
    # for every pointer read, and the missing-file case is already handled by
    # the except. Pointers (active-, budget-, the lock) are read uncached on
    # every rerun, so this halves the fixed cost of each one.
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


# ------------------------------------------------- cross-run stat validation
# Round three of the share work (2026-08-13, "it took nine seconds"). The
# run-memo stopped repeat reads WITHIN a run; every rerun still paid a full
# OPEN for each pointer file and a scandir per listed directory, and on SMB an
# open+read+close is 2-3 round trips where a stat is one. The overwhelmingly
# common case is "nothing changed since the last rerun", so:
#
#   * a pointer file is revalidated with ONE os.stat — (mtime_ns, size)
#     unchanged serves the cached parse; moving triggers a real read;
#   * a listed DIRECTORY is revalidated by its own mtime — creating, deleting
#     or atomically replacing any entry bumps it, so one stat answers "did
#     anything change?" and the scandir is only paid when it did.
#
# Liveness is preserved because every shared-state change here is a file
# create, unlink or atomic replace — all of which move the stats being
# checked. Windows' SMB attribute cache can serve a stale stat for a few
# seconds (FileInfoCacheLifetime, default 10s); acceptable for signals acted
# on at human timescale, and the lock ACQUIRE path never trusts a stat — the
# O_EXCL create stays the arbiter. Values are deep-copied on the way out:
# they now cross rerun boundaries, and heartbeat() MUTATES the dict it read.
_STAT_CACHE: dict[str, tuple[int, int, object]] = {}
_DIR_CACHE: dict[str, tuple[int, tuple]] = {}

# Round five (2026-08-13, the timing line's first field report: share I/O
# 1.35 s over 6 ops ≈ 225 ms per stat — paid on EVERY keystroke). Liveness
# signals don't need per-keystroke freshness: within this window a validated
# value is served without even the stat, so a burst of grid edits touches the
# share ZERO times. The cost, stated: a colleague's publish/takeover shows up
# to LIVENESS_MIN_SEC later (on top of SMB's own ~10 s attribute cache) —
# nothing against LOCK_STALE_MIN=5 min, and one's OWN actions are always
# immediate because every writer calls _invalidate.
LIVENESS_MIN_SEC = 5.0
_LAST_CHECK: dict[str, float] = {}
_RESOLVE_CACHE: dict[tuple, object] = {}


def _invalidate(path: Path):
    """Called wherever shared state changes: the file's own cached parse and
    its parent directory's cached listing are dropped, plus the whole run
    memo and the liveness clocks. Invalidate where the change happens, never
    on the way in."""
    _STAT_CACHE.pop(str(path), None)
    _DIR_CACHE.pop(str(Path(path).parent), None)
    _LAST_CHECK.pop(str(path), None)
    _LAST_CHECK.pop(str(Path(path).parent), None)
    _RESOLVE_CACHE.clear()
    _RUN_MEMO.clear()


def _read_json_pointer(path: Path):
    """Pointer-file reader (active-, budget-, the lock): NO share op inside
    the liveness window, one os.stat to revalidate after it, a full read only
    when the file actually moved. Missing files cache as None ((-1,-1)
    signature) so an absent budget pointer is not re-statted per keystroke."""
    key = str(path)
    now = time.monotonic()
    if key in _STAT_CACHE and now - _LAST_CHECK.get(key, -1e9) < LIVENESS_MIN_SEC:
        return copy.deepcopy(_STAT_CACHE[key][2])
    t0 = time.perf_counter()
    try:
        try:
            stt = os.stat(path)
        except OSError:
            _STAT_CACHE[key] = (-1, -1, None)
            _LAST_CHECK[key] = now
            return None
        hit = _STAT_CACHE.get(key)
        if hit and hit[0] == stt.st_mtime_ns and hit[1] == stt.st_size:
            _LAST_CHECK[key] = now
            return copy.deepcopy(hit[2])
        val = _read_json(path)
        if val is None:
            return None             # unreadable ≠ missing: never cache a fluke
        _STAT_CACHE[key] = (stt.st_mtime_ns, stt.st_size, val)
        _LAST_CHECK[key] = now
        return copy.deepcopy(val)
    finally:
        IO_PERF["s"] += time.perf_counter() - t0
        IO_PERF["n"] += 1


def _dir_entries(d) -> tuple:
    """(name, mtime_ns, size, is_file) for every entry in `d` — ONE scandir
    shared by every listing consumer (version history, drafts, the corrupt-
    lock caption), revalidated across reruns by the directory's own mtime."""
    def _load():
        key = str(d)
        now = time.monotonic()
        if key in _DIR_CACHE and now - _LAST_CHECK.get(key, -1e9) < LIVENESS_MIN_SEC:
            return _DIR_CACHE[key][1]
        t0 = time.perf_counter()
        try:
            try:
                dstt = os.stat(d)
            except OSError:
                _DIR_CACHE.pop(key, None)
                return ()
            hit = _DIR_CACHE.get(key)
            if hit and hit[0] == dstt.st_mtime_ns:
                _LAST_CHECK[key] = now
                return hit[1]
            try:
                with os.scandir(d) as it:
                    ents = []
                    for e in it:
                        try:
                            stt = e.stat()  # free on Windows: rides the listing
                            ents.append((e.name, stt.st_mtime_ns, stt.st_size,
                                         e.is_file()))
                        except OSError:
                            continue
            except OSError:
                return ()
            ents = tuple(ents)
            _DIR_CACHE[key] = (dstt.st_mtime_ns, ents)
            _LAST_CHECK[key] = now
            return ents
        finally:
            IO_PERF["s"] += time.perf_counter() - t0
            IO_PERF["n"] += 1
    return _memo(("dirents", str(d)), _load)


# ---------------------------------------------------- background draft writer
# The auto-draft is the one share WRITE on the hot path: it ran inside the
# rerun, so every change waited on the share (plus whatever antivirus adds on
# writes). Now the rerun hands the payload to a single daemon worker and
# finishes; the worker writes on its own time.
#
#   * LATEST WINS, one slot per path: three quick edits while the share is
#     slow write once, with the newest payload — the queue cannot back up.
#   * Writes stay ATOMIC (temp + replace via _atomic_write), so a crash
#     mid-write still leaves the previous complete draft, never a torn one.
#   * The trade, stated honestly: work die-between-edit-and-flush widens from
#     "since your last keystroke" to "since the worker last caught up" — a
#     few seconds on a bad share, for a net whose job is surviving a closed
#     tab. A KILLED PROCESS may drop the last pending write.
#   * Readers call async_flush() first (there is one draft reader); deleters
#     call async_cancel() before unlink, or a pending write would resurrect
#     the draft the planner just discarded.
_ASYNC_CV = threading.Condition()
_ASYNC_PENDING: dict[str, str] = {}
_ASYNC_BUSY: str | None = None
_ASYNC_LAST: dict[str, tuple[float, str | None]] = {}   # path -> (secs, error)
_ASYNC_THREAD: threading.Thread | None = None


def _async_worker():
    global _ASYNC_BUSY
    while True:
        with _ASYNC_CV:
            while not _ASYNC_PENDING:
                _ASYNC_CV.wait()
            path, text = next(iter(_ASYNC_PENDING.items()))
            del _ASYNC_PENDING[path]
            _ASYNC_BUSY = path
        t0 = time.perf_counter()
        err = None
        try:
            _atomic_write(Path(path), text, _count=False)
        except OSError as e:
            err = str(e)
        with _ASYNC_CV:
            _ASYNC_LAST[path] = (time.perf_counter() - t0, err)
            _ASYNC_BUSY = None
            _ASYNC_CV.notify_all()


def async_write(path: Path, text: str) -> None:
    """Queue an atomic write and return immediately. Latest wins per path."""
    global _ASYNC_THREAD
    with _ASYNC_CV:
        if _ASYNC_THREAD is None or not _ASYNC_THREAD.is_alive():
            _ASYNC_THREAD = threading.Thread(
                target=_async_worker, name="cp-draft-writer", daemon=True)
            _ASYNC_THREAD.start()
        _ASYNC_PENDING[str(path)] = text
        _ASYNC_CV.notify_all()


def async_cancel(path: Path, timeout: float = 5.0) -> None:
    """Drop any pending write for this path (call BEFORE deleting the file),
    and wait out one already IN FLIGHT — otherwise it lands after the delete
    and resurrects the draft the planner just discarded (audit 2026-10-14
    #15)."""
    key = str(path)
    deadline = time.monotonic() + timeout
    with _ASYNC_CV:
        _ASYNC_PENDING.pop(key, None)
        while _ASYNC_BUSY == key:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            _ASYNC_CV.wait(left)


def async_flush(timeout: float = 5.0) -> bool:
    """Wait until nothing is pending or in flight. True if it drained."""
    deadline = time.monotonic() + timeout
    with _ASYNC_CV:
        while _ASYNC_PENDING or _ASYNC_BUSY is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            _ASYNC_CV.wait(left)
    return True


def async_result(path: Path, timeout: float = 10.0) -> str | None:
    """Did the LATEST queued write of `path` reach the disk? None = yes;
    otherwise why not, in words. `async_flush` alone cannot say: it reports
    that the queue drained, which a FAILED write also does."""
    if not async_flush(timeout):
        return f"the save had not finished after {timeout:.0f} seconds"
    with _ASYNC_CV:
        last = _ASYNC_LAST.get(str(path))
    if last is None:
        return "nothing was written"
    return last[1] or None


def async_last_write(path: Path) -> tuple[float, str | None] | None:
    """(seconds, error) of the last completed background write, for the
    timing line. None while nothing has completed yet."""
    with _ASYNC_CV:
        if str(path) in _ASYNC_PENDING or _ASYNC_BUSY == str(path):
            return None                      # still in flight — say "writing…"
        return _ASYNC_LAST.get(str(path))


# ---------------------------------------------------------------- plan years
# Each plan year is its own independently-published, independently-locked plan,
# so 2026 can stay the operating plan while the team works on 2027. Before this
# there was ONE pointer and ONE lock for the whole folder: publishing 2027 would
# have displaced 2026, and anyone editing either made the other read-only.
#
# LEGACY_YEAR is the single-pointer era's only plan year. Shares written by that
# code have a bare `active.json` / `edit.lock`; both are still read for that year
# so an existing share opens with its full history and needs no migration step.
LEGACY_YEAR = 2026

# A bare `active.json` is READ as 2026's pointer (above) but no longer WRITTEN:
# the dual-write shim that kept it fresh for sessions left open across the
# 2026-07-29 update was removed 2026-08-13, several releases later, per its own
# removal note. A stale `active.json` left on a share is harmless — the
# year-scoped pointer exists there and wins — and deliberately not deleted:
# publish should never remove files it did not write.


# ---------------------------------------------------------------- active pointer
def active_path(d, year) -> Path:
    return Path(d) / f"active-{int(year)}.json"


def legacy_active_path(d) -> Path:
    return Path(d) / "active.json"


def read_active(d, year):
    def _load():
        j = _read_json_pointer(active_path(d, year))
        if j is None and int(year) == LEGACY_YEAR:
            j = _read_json_pointer(legacy_active_path(d))   # pre-per-year share
        return j
    return _memo(("active", str(d), int(year)), _load)


def read_active_fresh(d, year):
    """The year's pointer as it is on the share NOW — past the run memo and
    the liveness window. For the moment before a publish; never per keystroke."""
    _invalidate(active_path(d, year))
    if int(year) == LEGACY_YEAR:
        _invalidate(legacy_active_path(d))
    return read_active(d, year)


def pointer_state(d, year) -> tuple[str, dict | None]:
    """The year's pointer, read fresh, as one of three things — because "no
    plan published yet" and "the share did not answer" must never be confused
    (review 2026-12-11: treating a failed read as "no live version" recorded a
    false lineage and skipped the parent check):
        ("ok", meta)          the pointer was read
        ("none", None)        the folder answers and holds no pointer
        ("unreadable", None)  anything else — refuse to write on it"""
    meta = read_active_fresh(d, year)
    if meta is not None:
        return "ok", meta
    paths = [active_path(d, year)]
    if int(year) == LEGACY_YEAR:
        paths.append(legacy_active_path(d))
    try:
        os.stat(Path(d))
    except FileNotFoundError:
        return "none", None                     # no scenarios folder yet
    except OSError:
        return "unreadable", None
    for p in paths:
        try:
            os.stat(p)
        except FileNotFoundError:
            continue
        except OSError:
            return "unreadable", None
        return "unreadable", None               # it is there and did not parse
    return "none", None


def snapshot_state(d, fname: str) -> str:
    """"ok" | "missing" | "corrupt" | "unreadable" for one snapshot file.
    "missing" and "corrupt" are settled facts (the folder answers; the file
    is gone or is not JSON); "unreadable" may be a passing share fault."""
    p = Path(d) / fname
    try:
        raw = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        try:
            os.stat(Path(d))
        except OSError:
            return "unreadable"
        return "missing"
    except OSError:
        return "unreadable"
    try:
        return "ok" if isinstance(json.loads(raw), dict) else "corrupt"
    except ValueError:
        return "corrupt"


def write_active(d, year, meta: dict):
    _atomic_write(active_path(_dir(d), int(year)), json.dumps(meta))


# --------------------------------------------------------------- budget pointer
# The year's LOCKED-IN official plan — what was committed to before the year
# started, as opposed to `active`, which is the latest published working truth
# (manager ask 2026-08-02, relayed by the user: "we need a budget locked in vs
# the working plan ... so we can see how we have drifted compared to budget").
#
# Deliberately a SECOND pointer at the same immutable snapshots rather than a
# copy of the plan: the budget IS a published version, so locking one costs
# nothing, can never disagree with what was actually published, and keeps the
# whole audit chain (version number, author, note, the Change log's diffs).
#
# Re-baselining is ALLOWED but never silent. Mid-year re-forecasts are real,
# and a system that forbids them gets worked around with a spreadsheet — but a
# budget you can quietly move is not a budget. So `write_budget` PUSHES the
# previous designation onto `history`, which is append-only: the original
# baseline survives every re-lock and the UI can always show what it was.
def budget_path(d, year) -> Path:
    return Path(d) / f"budget-{int(year)}.json"


def read_budget(d, year):
    return _memo(("budget", str(d), int(year)),
                 lambda: _read_json_pointer(budget_path(d, year)))


def write_budget(d, year, meta: dict):
    """Point `year`'s budget at a published version. Carries the previous
    designation into `history` (oldest first) so a re-baseline is additive.

    The previous pointer is read FRESH here, past the memo and the liveness
    cache, and only a MISSING file means "no history". Any other failure
    raises: a share hiccup used to read as "no baseline" and the write then
    stored `history: []`, erasing the number the year was committed to
    (auditor 2026-10-28)."""
    p = budget_path(_dir(d), int(year))
    try:
        prev = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        prev = None
    except (OSError, ValueError) as exc:
        raise OSError(f"the current {int(year)} budget pointer could not be read "
                      f"({exc.__class__.__name__}) — not overwriting its "
                      "history") from exc
    hist = list(prev.get("history", [])) if prev else []
    if prev:
        hist.append({k: v for k, v in prev.items() if k != "history"})
    _atomic_write(budget_path(_dir(d), int(year)),
                  json.dumps({**meta, "plan_year": int(year), "history": hist}))


# ---- headcount budget: the monthly figures Finance approved, typed in ------
# A SECOND kind of budget, and deliberately not part of any plan: it is a
# number someone hands the team, so restoring an older version or opening a
# what-if must not move it. One file per plan year, re-saved whole; the
# previous save goes onto `history` (append-only, like the lock above).
def hc_budget_path(d, year) -> Path:
    return Path(d) / f"hc-budget-{int(year)}.json"


def read_hc_budget(d, year):
    return _memo(("hc_budget", str(d), int(year)),
                 lambda: _read_json_pointer(hc_budget_path(d, year)))


def write_hc_budget(d, year, values: dict, include_leads, user: str,
                    basis: str | None = None) -> dict:
    """Save `year`'s typed headcount budget. `values` = {LOB: [12 monthly
    figures, None where blank]}. `basis` is "heads" or "fte" (how the plan
    side counts part-time agents); None KEEPS what the file already says, so
    a caller that knows nothing about it can never flip it. Only a MISSING file means "no history"; any
    other read failure raises rather than erase what was saved before."""
    p = hc_budget_path(_dir(d), int(year))
    try:
        prev = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        prev = None
    except (OSError, ValueError) as exc:
        raise OSError(f"the saved {int(year)} headcount budget could not be read "
                      f"({exc.__class__.__name__}) — not overwriting it") from exc
    hist = list(prev.get("history", [])) if prev else []
    if prev:
        hist.append({k: v for k, v in prev.items() if k != "history"})
    if basis is None:
        basis = (prev or {}).get("basis")
    rec = {"plan_year": int(year), "values": values,
           "include_leads": sorted(str(x) for x in (include_leads or [])),
           "basis": "fte" if basis == "fte" else "heads",
           "saved_by": user,
           "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "history": hist}
    _atomic_write(p, json.dumps(rec))
    return rec


def clear_budget(d, year) -> bool:
    """Remove the designation. The SNAPSHOT is untouched — this unpicks a
    pointer, it never deletes a published version."""
    p = budget_path(_dir(d), int(year))
    if p.exists():
        p.unlink()
        _invalidate(p)
        return True
    return False


# ---------------------------------------------------------------- edit lock
def lock_path(d, year) -> Path:
    return Path(d) / f"edit-{int(year)}.lock"


def legacy_lock_path(d) -> Path:
    return Path(d) / "edit.lock"


def _live_lock_path(d, year) -> Path:
    """The lock file to READ AND WRITE for this year.

    Prefers the year-scoped file. Falls back to the bare `edit.lock` only while
    that file still exists and this is LEGACY_YEAR — otherwise a session left
    open on the old code would appear to hold nothing, and new code would hand
    out edit control for a plan someone is actively editing.

    The lock was never dual-written (unlike the pointer, briefly, until
    2026-08-13): a lock is transient and two files would need an atomic O_EXCL
    race across both. Once anyone acquires through this code the year-scoped
    file exists and wins from then on; the stranded legacy lock ages out at
    LOCK_STALE_MIN and stops mattering."""
    def _resolve():
        p = lock_path(d, year)
        if not p.exists() and int(year) == LEGACY_YEAR:
            legacy = legacy_lock_path(d)
            if legacy.exists():
                return legacy
        return p
    # The exists() probes above are share round trips too — throttled on the
    # same liveness window. _invalidate clears this cache wholesale, so one's
    # own acquire/release re-resolves immediately.
    def _cached():
        key = (str(d), int(year))
        now = time.monotonic()
        hit = _RESOLVE_CACHE.get(key)
        if hit and now - hit[0] < LIVENESS_MIN_SEC:
            return hit[1]
        t0 = time.perf_counter()
        p = _resolve()
        IO_PERF["s"] += time.perf_counter() - t0
        IO_PERF["n"] += 1
        _RESOLVE_CACHE[key] = (now, p)
        return p
    return _memo(("lockpath", str(d), int(year)), _cached)


def read_lock(d, year):
    return _memo(("lock", str(d), int(year)),
                 lambda: _read_json_pointer(_live_lock_path(d, year)))


def read_lock_fresh(d, year):
    """The year's lock as it is on the share NOW (technical audit 2026-12-11).

    `read_lock` may answer from a copy up to LIVENESS_MIN_SEC old. That is
    right for a status line and for typing in a grid, and WRONG as the last
    check before writing shared state: in the seconds after a colleague took
    over, the former editor's session still read "mine" and could publish,
    restore, save the budget, delete the new owner's lock (release) or
    overwrite it (heartbeat). Every ownership check that guards a WRITE goes
    through here. It costs two or three round trips, paid per action.

    Not a compare-and-swap: a takeover can still land between this read and
    the write that follows. That window was five seconds and is now the time
    between two calls; a plain filesystem cannot make it zero."""
    _invalidate(lock_path(d, year))
    if int(year) == LEGACY_YEAR:
        _invalidate(legacy_lock_path(d))
    return read_lock(d, year)


def holds_lock_fresh(d, year, user: str, token: str | None = None) -> bool:
    """Ownership verified against the share itself — see `read_lock_fresh`."""
    return owns_lock(read_lock_fresh(d, year), user, token)


def lock_is_stale(info: dict | None) -> bool:
    if not info:
        return True
    return lock_age_min(info) > LOCK_STALE_MIN


def _lock_record(user: str, extra: dict | None = None) -> dict:
    # token = per-ACQUISITION ownership (audit 2026-07-14): user alone can't
    # tell two sessions of the same Windows login apart — two tabs were both
    # silently granted edit control. The session that acquired keeps the token
    # in its own state; heartbeat/release/holds require it to match.
    rec = _stamp_now({"user": user, "host": host(), "token": uuid.uuid4().hex},
                     "acquired_at", "heartbeat")
    if extra:
        rec.update(extra)
    return rec


def owns_lock(info: dict | None, user: str, token: str | None) -> bool:
    """Session-level ownership. User must match; when the record carries a
    token (post-2026-07-14), the session's token must match too — a second
    tab or a restarted session must click Take control (which rotates the
    token, downgrading the other session on its next heartbeat). Records
    written before tokens existed fall back to user-match."""
    if not info or info.get("user") != user:
        return False
    if "token" not in info:      # legacy record — user match only
        return True
    return token is not None and info.get("token") == token


def acquire_lock(d, year, user: str, force: bool = False):
    """Try to take edit control OF THIS PLAN YEAR. Returns (ok, lock_info).

    ok=False means someone else holds a *fresh* lock (and force was not set);
    lock_info is then the current holder so the UI can offer takeover."""
    p = _live_lock_path(_dir(d), year)
    cur = read_lock(d, year)
    if cur is None and p.exists():
        # Present but UNREADABLE (crash between O_EXCL create and the JSON
        # write, share hiccup, truncation): before this branch existed, no
        # acquire — not even force — could ever succeed again (audit#2
        # 2026-07-14: force returned (False, None) forever). An unreadable
        # lock has no owner and no heartbeat, so it is stale by definition:
        # preserve it for diagnosis, then fall through to a fresh O_EXCL
        # acquire, which keeps concurrent recoverers racing safely.
        try:
            p.replace(p.with_name(
                f"{p.name}.corrupt-{_now().strftime('%Y%m%d-%H%M%S')}"))
        except OSError:
            pass
        _invalidate(p)             # the rename changed what _live_lock_path resolves to
        cur = read_lock(d, year)   # a valid lock may have appeared meanwhile
    if cur is None:
        try:  # atomic create — wins the race against another new acquirer
            fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(_lock_record(user), f)
            # This path writes DIRECTLY (the O_EXCL create is what makes the
            # race safe), so it bypasses _atomic_write's invalidation — clear
            # by hand or the read below serves the memoized "no lock" and the
            # caller gets no token, i.e. stays read-only after taking control.
            _invalidate(p)
            return True, read_lock(d, year)
        except FileExistsError:
            cur = read_lock(d, year)  # lost the race; fall through
    if cur and cur.get("user") == user:
        # Same planner, (possibly) another session: re-acquire with a FRESH
        # token so exactly one session owns it — the other downgrades on its
        # next heartbeat instead of both silently editing.
        _atomic_write(p, json.dumps(_lock_record(user)))
        return True, read_lock(d, year)
    if cur and (force or lock_is_stale(cur)):
        _atomic_write(p, json.dumps(
            _lock_record(user, {"taken_over_from": cur.get("user")})))
        return True, read_lock(d, year)
    return False, cur


def heartbeat(d, year, user: str, token: str | None = None) -> bool:
    """Refresh our lock's heartbeat. Returns False if we no longer hold it
    (someone took over, or another session of the same user re-acquired) so
    the caller can downgrade to read-only. The cheap (cached) read decides
    whether a write is due; the WRITE itself is preceded by a fresh read
    (`read_lock_fresh`) — it used to write back the cached record, which in
    the seconds after a takeover put the former editor's name back on the
    lock. A takeover landing between that fresh read and the write can still
    be clobbered (plain-filesystem locking has no compare-and-swap); the
    loser then self-detects on its next rerun."""
    cur = read_lock(d, year)
    if owns_lock(cur, user, token):
        # Ownership is re-checked EVERY rerun — that is how a takeover is
        # detected — but the WRITE is throttled. A lock goes stale at
        # LOCK_STALE_MIN (5 min), so refreshing more often than
        # HEARTBEAT_MIN_SEC bought nothing and cost a share write on every
        # rerun, i.e. every keystroke in a grid (measured 2026-08-10).
        if lock_age_min(cur) * 60 < HEARTBEAT_MIN_SEC:
            return True
        cur = read_lock_fresh(d, year)
        if not owns_lock(cur, user, token):
            return False
        _stamp_now(cur, "heartbeat")
        # write back to the file we READ — which may still be the legacy
        # edit.lock during a transition (see _live_lock_path)
        _atomic_write(_live_lock_path(d, year), json.dumps(cur))
        return True
    return False


def release_lock(d, year, user: str, token: str | None = None,
                 force: bool = False) -> bool:
    # Fresh: a cached "mine" here deleted the lock of whoever had just taken
    # over (technical audit 2026-12-11).
    cur = read_lock_fresh(d, year)
    if cur and (force or owns_lock(cur, user, token)):
        p = _live_lock_path(d, year)
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        _invalidate(p)
        return True
    return False


def holds_lock(d, year, user: str, token: str | None = None) -> bool:
    return owns_lock(read_lock(d, year), user, token)


# ---------------------------------------------------------------- snapshots
def _safe(name: str) -> str:
    """Filename-safe plan/author names. Length-clamped so a long typed name on a
    deep share path can never breach Windows' 260-char MAX_PATH — the app is
    designed to run without the admin-only long-path setting."""
    return re.sub(r"[^A-Za-z0-9 _-]", "", name or "").strip()[:60] or "scenario"


# Listing snapshots must NOT read their plan payloads (perf, 2026-08-03).
#
# Measured on a 30-version folder: the app pulled ~100 files and 3.2 MB off the
# share on EVERY RERUN — and in Streamlit a rerun is every keystroke in a grid,
# every widget touch, every page change. The Budget page cost 189 reads / 6.5 MB.
# All of it to render "v3 · name · author · date" in a list, because
# `_all_snapshots` parsed each version's ENTIRE plan just to reach its header.
# On a slow network share that is the difference between usable and not
# (user: "the network share is super slow ... cumbersome to navigate even
# through just pages").
#
# So listings carry METADATA ONLY, cached per file. A published `vNNNN` is
# immutable, but the cache is keyed on (path, mtime, size) anyway so a pointer
# file — which does change — can share the same path, and a hand-edited folder
# cannot serve a stale header. Callers that genuinely need the plan (Sandbox,
# Restore, scenario compare) call `load_snapshot(d, meta["_file"])`, which is
# the one place the payload is paid for.
#
# Negative results are cached too: `active-*.json` and `budget-*.json` match the
# glob, carry no "lobs", and were being re-read and discarded every rerun.
_SNAP_META_KEYS = ("version", "name", "author", "published_at", "saved_at",
                   "parent_version", "note", "kind", "plan_year", "n_weeks",
                   "members_start", "members_end", "build", "model_rev",
                   "supersedes", "pub")
_SNAP_CACHE: dict[tuple, dict | None] = {}


def _snapshot_meta(p: Path, sig=None) -> dict | None:
    """One snapshot's listing header, WITHOUT its plan payload. None when the
    file is not a snapshot (a pointer, a stray json) or cannot be read.

    `sig` is the caller's already-obtained (mtime_ns, size) — `_all_snapshots`
    gets it free from the shared directory scan, and re-statting here would
    put back exactly the per-file round trip that scan exists to avoid."""
    if sig is None:
        try:
            stt = p.stat()
            sig = (stt.st_mtime_ns, stt.st_size)
        except OSError:
            return None
    key = (str(p), sig[0], sig[1])
    if key in _SNAP_CACHE:
        return _SNAP_CACHE[key]
    j = _read_json(p)
    meta = None
    if isinstance(j, dict) and "lobs" in j:
        meta = {k: j[k] for k in _SNAP_META_KEYS if k in j}
        meta["_file"] = p.name
    if len(_SNAP_CACHE) > 4000:        # a share that large is already a problem
        _SNAP_CACHE.clear()            # — bound the dict rather than grow forever
    _SNAP_CACHE[key] = meta
    return meta


def list_names(d) -> list[str]:
    """Entry names in a shared directory, off the ONE shared `_dir_entries`
    scan (dir-mtime validated, memoized per run).

    `Path.glob` is the trap here: CPython 3.13 rewrote pathlib to walk with
    scandir, while 3.11 — the deployment's interpreter until 2026-09-04 — stats every
    entry. Identical code measured 9 network round trips per edit on 3.14 and
    15 on 3.11, entirely from globs. Benchmark on the OLDEST supported
    interpreter, not the newest. Callers filter the returned names in Python,
    which costs nothing.
    """
    return [name for name, _m, _s, _f in _dir_entries(d)]


def _all_snapshots(d) -> list[dict]:
    return _memo(("snaps", str(d)), lambda: _all_snapshots_uncached(d))


# ---- a per-PC index of snapshot headers ------------------------------------
# `_SNAP_CACHE` lives for one process. The Streamlit server is long-lived, so
# it pays the "read every version to learn its header" cost once per launch
# and forgot about it. The desktop app is a new process on EVERY start, and
# with a year of versions and what-ifs on a slow share that is every file in
# the folder, read in full, before the window appears (field report
# 2026-12-01: "it took a while to load"). Published snapshots never change,
# so their headers can be remembered between runs — in a small file on THIS
# PC (never on the share), validated by the same (name, mtime, size) the
# directory scan already provides. A file that changed, or is new, is simply
# read as before.
#
# Only when the launcher has named the team folder (CP_TEAM_DIR). Dev runs
# and the checks work in throwaway folders, and would fill the index with
# thousands of dead entries.
_INDEX_LOADED: set = set()


def _index_file() -> Path | None:
    if not os.environ.get("CP_TEAM_DIR", "").strip():
        return None
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    # "2": headers gained `supersedes` and `pub` (2026-12-11). A header an
    # older build wrote down lacks them for good, so that index is not reused.
    return Path(base) / "CapacityPlanner" / "snapshot_index2.json"


def _index_load(d) -> None:
    """Seed `_SNAP_CACHE` for folder `d` from the local index, once a process."""
    key = os.path.abspath(str(d))
    if key in _INDEX_LOADED:
        return
    _INDEX_LOADED.add(key)
    f = _index_file()
    if f is None:
        return
    try:
        rows = json.loads(f.read_text(encoding="utf-8")).get(key) or {}
        for name, (mtime_ns, size, meta) in rows.items():
            _SNAP_CACHE.setdefault((str(Path(d) / name), int(mtime_ns), int(size)), meta)
    except (OSError, ValueError, TypeError, AttributeError):
        pass                            # a bad index is just a cold start


def _index_save(d, rows: dict) -> None:
    """Remember this folder's current headers. Local, atomic, best-effort."""
    f = _index_file()
    if f is None:
        return
    try:
        key = os.path.abspath(str(d))
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data[key] = rows                # replaced whole: deleted files drop out
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".tmp-{os.getpid()}")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, f)
    except OSError:
        pass


def _all_snapshots_uncached(d) -> list[dict]:
    """Every snapshot's METADATA, newest-first ordering left to callers.

    Deliberately no `lobs` — see the note above. Anything needing the plan
    itself calls `load_snapshot` with the entry's `_file`.

    Enumerated with `os.scandir`, and that is the whole point on a network
    share: a DirEntry carries the size and mtime the cache key needs, taken
    from the directory listing ITSELF. `glob()` + `p.stat()` costs one round
    trip PER FILE; scandir costs one for the directory. Measured on the real
    deployment (user 2026-08-03: "every change takes like 15-20 seconds"): ONE
    roster edit was 274 filesystem round trips against a 40-version folder,
    258 of them stats. At the ~50-70 ms round trip a slow SMB share gives you,
    that is the 15-20 seconds — the reads were already cached; it was the
    METADATA calls that had not been.
    """
    _index_load(d)
    out, rows, fresh = [], {}, 0
    for name, mtime_ns, size, is_file in sorted(_dir_entries(d)):
        if name == "active.json" or not name.endswith(".json") or not is_file:
            continue
        fresh += (str(Path(d) / name), mtime_ns, size) not in _SNAP_CACHE
        meta = _snapshot_meta(Path(d) / name, (mtime_ns, size))
        if meta is not None:
            # Only real headers are remembered. None means "not a snapshot"
            # OR "could not be read just now" — and a share hiccup must not be
            # written down as permanent.
            rows[name] = [mtime_ns, size, meta]
            out.append(meta)
    if fresh:                           # something was actually read: remember it
        _index_save(d, rows)
    return out


def next_version(d) -> int:
    """Next version number — GLOBAL across plan years, deliberately.

    It no longer reads the active pointer, because there is no longer a single
    one. Numbering across years instead of within each keeps every number
    unique and sortable, and keeps the folder legible on the share: per-year
    numbering would put two different files in there both calling themselves
    v0001. The year is carried in the payload (`plan_year`) and displayed
    beside the version, which is what actually answers "which year is this?".
    """
    vs = [j.get("version") for j in _all_snapshots(d)
          if isinstance(j.get("version"), int)]
    # Plus a FRESH listing, past the liveness window: the cached one can be up
    # to LIVENESS_MIN_SEC behind a colleague's publish, and two publishes in
    # that window would mint the same number. The number is in the filename
    # (`vNNNN <stamp> <name>.json`), so names alone are enough — one round
    # trip, paid only on publish.
    try:
        vs += [int(m.group(1)) for n in os.listdir(d)
               if (m := re.match(r"v(\d+) ", n))]
    except OSError:
        pass
    return (max(vs) + 1) if vs else 1


# A publish is TWO writes: the immutable snapshot, then the year's pointer. If
# the second fails, the snapshot exists but never became the team plan — and
# it used to be listed as a published version, so the change log compared the
# retry against something nobody had ever been shown (technical audit
# 2026-12-11, finding 4). Nothing is deleted and nothing is renamed (the
# number stays claimed, the file stays openable). Instead a snapshot written
# since then records what it REPLACED — `supersedes`: the version the year's
# pointer held, read from the share at publish time — and carries `pub: 2`.
#
# A year's pointer only ever moves to a higher number, so for a version that
# really was live, every later publish of that year superseded IT or
# something newer. A new-style snapshot is therefore INCOMPLETE only on
# positive evidence that the pointer skipped it:
#   * it is not the live version, and a later snapshot of its year says it
#     superseded something OLDER (for a later snapshot from a build that
#     predates `supersedes`, its parent version stands in); or
#   * it is the newest of its year and the pointer names an older version
#     (or does not exist at all).
# Everything else is taken as published: snapshots without `pub` (nothing to
# judge them by), and any case where the evidence is missing — a deleted or
# momentarily unreadable neighbour, an unreadable pointer. Hiding real history
# on a share hiccup would be worse than listing one incomplete file.
_SPLIT_RECHECK: dict = {}


def _header_year(j: dict) -> int:
    """A version header's plan year. A label that is not a year (a damaged
    file) reads as -1 — no year lists it — instead of taking the listing,
    and with it startup, down."""
    try:
        return int(j.get("plan_year", LEGACY_YEAR))
    except (TypeError, ValueError):
        return -1


def _publication_split(d) -> tuple[list[dict], list[dict]]:
    """(published, incomplete) version headers, every year. Headers only: no
    plan payload is read; the pointer is read (cached) only for a new-style
    snapshot that nothing later vouches for — normally each year's newest."""
    def _year(j):
        return _header_year(j)

    def _replaced(w):
        """The version `w` says it replaced; None = says nothing usable.
        Only a `pub` snapshot's `supersedes` counts: it was read off the
        pointer at publish time. An older build's `parent_version` is what
        that SESSION had loaded, which can be stale — using it hid a real
        version whenever an old build published from a stale window."""
        s = w.get("supersedes") if w.get("pub") else None
        return s if isinstance(s, int) and not isinstance(s, bool) else None

    def _pointer(yr, v):
        """The year's pointer for judging newest-of-year `v`. The cached copy
        can be older than the listing that showed `v` (a colleague just
        published), so before calling `v` incomplete the pointer is
        re-validated — one stat, at most once per liveness window per
        version, so a real incomplete snapshot costs nothing per keystroke."""
        act = read_active(d, yr)
        if act is not None and act.get("version", v) >= v:
            return act
        key = str(active_path(d, yr))
        seen = _SPLIT_RECHECK.get(key)
        now = time.monotonic()
        if seen and seen[0] == v and now - seen[1] < LIVENESS_MIN_SEC:
            return act
        _SPLIT_RECHECK[key] = (v, now)
        _LAST_CHECK.pop(key, None)
        _RUN_MEMO.pop(("active", str(d), int(yr)), None)
        return read_active(d, yr)

    def _split():
        snaps = [j for j in _all_snapshots(d) if isinstance(j.get("version"), int)]
        good, bad = [], []
        for j in snaps:
            if not j.get("pub"):
                good.append(j)
                continue
            v, yr = j["version"], _year(j)
            later = [w for w in snaps if _year(w) == yr and w["version"] > v]
            said = [r for r in map(_replaced, later) if isinstance(r, int)]
            if any(r < v for r in said):
                bad.append(j)                   # a later publish stepped over it
                continue
            if later:
                good.append(j)
                continue
            act = _pointer(yr, v)
            if act is None:
                # No readable pointer. Missing = this publish never landed;
                # present but unreadable = cannot judge, so do not hide it.
                gone = not active_path(d, yr).exists() and not (
                    yr == LEGACY_YEAR and legacy_active_path(d).exists())
                (bad if gone else good).append(j)
            else:
                (good if act.get("version", v) >= v else bad).append(j)
        return good, bad
    return _memo(("pubsplit", str(d)), _split)


def changelog(d, year=None) -> list[dict]:
    """Published versions, newest first (for the history panel).

    `year` filters to one plan year; None returns every year. Snapshots written
    before plan years existed carry no `plan_year`, so they read as LEGACY_YEAR —
    the same default `_apply_payload` has always used when loading them.
    A snapshot whose publish never completed is NOT here — see
    `incomplete_publications`."""
    snaps = _publication_split(d)[0]
    if year is not None:
        snaps = [j for j in snaps
                 if _header_year(j) == int(year)]
    return sorted(snaps, key=lambda j: j["version"], reverse=True)


def incomplete_publications(d, year=None) -> list[dict]:
    """Snapshots that were written but never became the team plan (the
    pointer write failed). Kept on the share, loadable, never listed as
    published. Newest first."""
    snaps = _publication_split(d)[1]
    if year is not None:
        snaps = [j for j in snaps
                 if _header_year(j) == int(year)]
    return sorted(snaps, key=lambda j: j["version"], reverse=True)


def predecessor(d, j: dict) -> dict | None:
    """The published version `j` replaced: the one it says it superseded,
    else (older snapshots) the next lower published version of its year."""
    year = _header_year(j)
    older = [x for x in changelog(d, year) if x["version"] < j["version"]]
    want = j.get("supersedes")
    if j.get("pub") and want is not None:
        hit = next((x for x in older if x["version"] == want), None)
        if hit is not None:
            return hit
    return older[0] if older else None


class PublishIncomplete(OSError):
    """The snapshot was written but the year's pointer could not be moved:
    nothing was published. `.version` and `.file` name what was left behind."""

    def __init__(self, version: int, file: str, cause: Exception):
        super().__init__(f"v{version} was saved but could not be made the team "
                         f"plan ({cause.__class__.__name__}: {cause})")
        self.version, self.file = version, file


def load_snapshot(d, fname: str):
    return _read_json(Path(d) / fname)


# Which build of the app wrote a file (2026-12-09). The engine sets this to a
# function returning {"build", "model_rev", "model_notes"}; collab only copies
# it onto what it writes. Left None (a bare collab caller), nothing is stamped.
BUILD_STAMP = None


def _stamp() -> dict:
    try:
        return dict(BUILD_STAMP() or {}) if BUILD_STAMP else {}
    except Exception:                       # noqa: BLE001 — never block a save
        return {}


def _version_taken(d, ver: int) -> bool:
    try:
        return any(n.startswith(f"v{ver:04d} ") for n in os.listdir(d))
    except OSError:
        return False


def _claim_version(d, after: int = 0) -> tuple[int, Path]:
    """Reserve the next version number for ONE publisher (2026-12-09 audit).

    The edit lock is per plan year but version numbers are global, so two
    planners publishing DIFFERENT years are not serialized by the lock. Both
    read "next = N"; with the same plan name in the same second both wrote the
    SAME file name, the second replaced the first, and one year's pointer
    opened the other year's plan. The number is now claimed with an exclusive
    create (`vNNNN.claim` — the arbiter the edit lock already relies on), and
    re-checked against a fresh listing afterwards: a publisher that finished
    and removed its claim between our listing and our claim is caught there.
    The claim is not `.json`, so no listing treats it as a snapshot."""
    _dir(d)
    # `after`: the live version's number. Its file can be gone from the folder,
    # and its number must still never be used for a different plan.
    ver = max(next_version(d), int(after) + 1)
    for _ in range(10_000):
        claim = Path(d) / f"v{ver:04d}.claim"
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            ver += 1
            continue
        _invalidate(claim)
        if not _version_taken(d, ver):
            return ver, claim
        try:
            claim.unlink()
        except OSError:
            pass
        ver += 1
    raise RuntimeError("could not reserve a version number")


def publish(d, payload: dict, name: str, author: str,
            parent_version, note: str = "", year=None):
    """Write a new immutable version snapshot and advance THIS YEAR's pointer.

    `payload` carries the business data (n_weeks / members / lobs / plan_year).
    `year` says which pointer to advance; it defaults to the payload's own
    plan_year, which is the only value that can be right — publishing a 2027
    payload must never move 2026's pointer."""
    if year is None:
        year = payload.get("plan_year", LEGACY_YEAR)
    # What this publish replaces, from the share itself (not from what the
    # session loaded): the lineage `changelog` and `predecessor` rely on.
    # A pointer that is there but could not be read is NOT "no live version":
    # stop before a number is claimed or anything is written.
    state, prev = pointer_state(d, year)
    if state == "unreadable":
        raise OSError(f"the {year} team plan's pointer could not be read")
    _live = (prev or {}).get("version")
    ver, claim = _claim_version(d, _live if isinstance(_live, int) else 0)
    try:
        stamp = _now().strftime("%Y%m%d-%H%M%S")
        built = _stamp()
        meta = {**payload, "name": name, "author": author,
                "published_at": _iso(_now()), "saved_at": stamp,
                "version": ver, "parent_version": parent_version,
                # 0 = "the year had no live version" (a known fact, above).
                "supersedes": (prev or {}).get("version") or 0, "pub": 2,
                "note": note, "kind": "active", **built}
        fname = f"v{ver:04d} {stamp} {_safe(name)}.json"
        target = _dir(d) / fname
        if target.exists():            # a published version is never replaced
            raise FileExistsError(f"{fname} already exists — nothing was published")
        _atomic_write(target, json.dumps(meta))
    finally:
        # The snapshot (if written) now holds the number; the claim has done
        # its job. A claim left by a crash only makes that number unused.
        try:
            claim.unlink()
            _invalidate(claim)
        except OSError:
            pass
    try:
        write_active(d, year, {"file": fname, "version": ver, "name": name,
                               "author": author, "plan_year": int(year),
                               "published_at": meta["published_at"], "note": note,
                               **built})
    except Exception as exc:                # noqa: BLE001
        # An error is not proof the write failed (a share can complete a
        # rename and then drop the reply). Look: if the pointer names this
        # version, it was published.
        try:
            now = _read_json(active_path(d, year)) or {}
        except Exception:                   # noqa: BLE001
            now = {}
        _invalidate(active_path(d, year))
        if now.get("version") != ver:
            raise PublishIncomplete(ver, fname, exc) from exc
    return meta, fname


def save_personal(d, payload: dict, name: str, author: str):
    """Save a private what-if snapshot. Does NOT touch the active pointer."""
    stamp = _now().strftime("%Y%m%d-%H%M%S")
    meta = {**payload, "name": name, "author": author,
            "published_at": _iso(_now()), "saved_at": stamp,
            "version": None, "kind": "personal", **_stamp()}
    # The name was stamp + author + name, to the second: two saves with the
    # same name in one second — a retried rescue, two windows — wrote the SAME
    # file and the second replaced the first (technical audit 2026-12-11,
    # finding 6). The name is now RESERVED with an exclusive create before
    # anything is written (the arbiter the lock and the version claim use),
    # so two savers can never hold the same one, in one process or two. A
    # collision gets a short suffix; the readable stamp/author/name stay, the
    # listing reads `kind` from the file (never the name), and the 60-char
    # clamps keep the path inside Windows' limit either way.
    base = f"personal {stamp} {_safe(author)} {_safe(name)}"
    _dir(d)
    for n in range(1000):
        fname = f"{base}.json" if n == 0 else f"{base} ~{uuid.uuid4().hex[:6]}.json"
        target = Path(d) / fname
        try:
            os.close(os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        try:
            _atomic_write(target, json.dumps(meta))
        except BaseException:
            # Ours and empty: remove the reservation so a failed save leaves
            # nothing that looks like a what-if. Never an earlier copy.
            try:
                if target.stat().st_size == 0:
                    target.unlink()
            except OSError:
                pass
            _invalidate(target)
            raise
        return meta, fname
    raise OSError("could not reserve a file name for the what-if")


# ------------------------------------------------ saved hiring scenarios
# A planner's named hiring alternatives (Hiring Scenarios page), kept between
# sessions since 2026-12-13. ONE small private file per user and plan year,
# in its own folder so no listing, pointer or change log ever sees it: it is
# not a plan, not a what-if and not part of any published version. Read once
# per session when the page is first opened, written only when the planner
# clicks Save or Delete — nothing here is on the per-rerun path.
def hiring_path(d, user: str, year) -> Path:
    # `_safe` strips characters, so "john.smith" and "johnsmith" would share a
    # file. A login it had to change gets a short hash of the real one.
    safe = _safe(user)
    if safe != user:
        import hashlib
        safe = f"{safe}-{hashlib.sha1(str(user).casefold().encode('utf-8')).hexdigest()[:6]}"
    return Path(d) / "hiring" / f"{safe}-{int(year)}.json"


def read_hiring(d, user: str, year) -> tuple[str, dict | None]:
    """("ok", {line: [entries]}) | ("none", None) | ("invalid", None) |
    ("unreachable", None). The last two are NOT the same thing and neither is
    "nothing there": `invalid` is positive evidence the CONTENT is bad (the
    file was read; it is not what this app writes) and may be set aside;
    `unreachable` is a failed read — often transient on a share — and a caller
    must then leave the file completely alone."""
    p = hiring_path(d, user, year)
    t0 = time.perf_counter()
    try:
        raw = p.read_bytes()
    except FileNotFoundError:
        return "none", None
    except OSError:
        return "unreachable", None
    finally:
        IO_PERF["s"] += time.perf_counter() - t0
        IO_PERF["n"] += 1
    try:
        lines = json.loads(raw.decode("utf-8"))["lines"]
        if not isinstance(lines, dict) or not all(isinstance(v, list) for v in lines.values()):
            raise ValueError("lines")
    except Exception:
        return "invalid", None
    return "ok", lines


def write_hiring(d, user: str, year, lines: dict) -> None:
    p = hiring_path(d, user, year)
    p.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(p, json.dumps(_stamp_now(
        {"kind": "hiring-scenarios", "schema": 1, "user": user, "plan_year": int(year),
         "lines": lines}, "saved_at"), indent=1))


def set_aside_hiring(d, user: str, year) -> str | None:
    """Rename a file that is there but is not valid → its new name (kept as
    evidence, never deleted), or None when it could not be moved."""
    p = hiring_path(d, user, year)
    dest = p.with_name(f"{p.stem}.unreadable-{_now().strftime('%Y%m%d-%H%M%S')}.json")
    try:
        os.replace(p, dest)
    except OSError:
        return None
    _invalidate(p)
    return dest.name


def personal_snapshots(d, author: str | None = None) -> list[dict]:
    snaps = [j for j in _all_snapshots(d) if j.get("kind") == "personal"]
    if author is not None:
        snaps = [j for j in snaps if j.get("author") == author]
    return sorted(snaps, key=lambda j: j.get("saved_at", ""), reverse=True)
