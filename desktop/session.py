"""One planner's working session, without any widgets.

This is the desktop counterpart of the Streamlit script's top-to-bottom run:
it owns the state object the engine reads and writes, and exposes the few
operations the window needs. Every number comes from `engine`; every file
from `collab`. Nothing here may compute a plan figure itself.
"""
from __future__ import annotations

import copy
import json

import pandas as pd

import collab
import engine

UNDO_DEPTH = 200


class PlanState(dict):
    """The engine's session state: a mapping that also allows attribute access
    (the contract Streamlit's session_state has, see engine.bind)."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name) from None


CONSOLIDATED = "— Consolidated (all LOBs) —"


class Session:
    def __init__(self):
        self.state = PlanState()
        self.plans: dict = {}
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        # live=True: the engine uses the team's configured closures, exactly
        # as it does inside a Streamlit session. scen=None: collab.TEAM_DIR /
        # "scenarios", the same folder the Streamlit app resolves.
        engine.bind(state=lambda: self.state, live=lambda: True)

    # ---- lifecycle -------------------------------------------------------------
    def boot(self) -> None:
        """Mirror of the Streamlit boot: adopt the shared active plan if one
        exists, else a fresh scaffold."""
        self.begin_tick()
        s = self.state
        s.user = collab.who()
        s.sandbox = False
        s["_app_name"] = "desktop"
        if not engine._load_active_into_session():
            engine.init_state(engine.WEEKS_PER_YEAR)
            s.loaded_version = None
        # Same as the Streamlit boot: a draft that differs from the plan is
        # parked and OFFERED (never applied on its own); one that matches is
        # cleaned up.
        engine._startup_draft_check()
        self.recompute()
        self.autosave()

    def begin_tick(self) -> None:
        """Start of a refresh: drop the per-run memos so pointers and the lock
        are read fresh (a colleague's publish becomes visible)."""
        collab.new_run()
        engine.new_run()

    def load_feeds(self) -> None:
        """Load the remembered ACD export (slow on the share — the window
        calls this on a worker thread). Never raises: the engine records any
        failure in `_feed_errors`."""
        engine.autoload_feeds()

    def recompute(self) -> None:
        engine.apply_global_members()
        engine.refresh_acd_rollup()
        self.plans = {name: engine.compute_plan(d)
                      for name, d in self.state.lobs.items()}

    # ---- what the window shows ---------------------------------------------------
    @property
    def year(self) -> int:
        return engine._plan_year()

    def years(self) -> list[int]:
        return engine._available_years()

    def lob_names(self) -> list[str]:
        return list(self.state.lobs)

    def save_draft(self, timeout: float = 10.0) -> str | None:
        """Get unpublished work onto disk and CONFIRM it landed. None = safe
        (saved, or nothing unpublished to save); otherwise why the draft for
        this user and year could not be written. Called where the plan in
        memory is about to go away — closing, switching years — so ordinary
        typing stays asynchronous."""
        if not self.dirty():
            return None
        self.autosave()
        try:
            blob = json.dumps(engine._serialize_lobs(), sort_keys=True)
        except Exception as e:              # noqa: BLE001
            return str(e)
        if self.state.get("_draft_blob") != blob:
            return "the drafts folder could not be reached"   # never queued
        return collab.async_result(engine._draft_path(), timeout)

    def switch_year(self, year: int, force: bool = False) -> str | None:
        """Move to another plan year. Drafts are per year, so the year being
        left keeps its own — but only if that draft really was written: when
        it was not, nothing is switched and the reason comes back, unless
        `force` (the planner chose to leave anyway)."""
        err = self.save_draft()
        if err and not force:
            return err
        self.begin_tick()
        engine._switch_year_plan(int(year))
        self.clear_history()
        self.recompute()
        self.autosave()
        return None

    def reload_active(self) -> bool:
        """Load the published plan WITHOUT rescuing anything — for a session
        known to be clean. Buttons use `replace("reload")`."""
        self.begin_tick()
        ok = engine._load_active_into_session()
        self.clear_history()
        self.recompute()
        return ok

    # ---- the team plan: control, publish, versions, what-ifs, drafts ---------------
    # Every decision is the engine's (shared with Streamlit); this layer adds
    # the recompute, the undo reset and the draft save around each one.
    def dirty(self) -> bool:
        """Does the session hold work that is stored nowhere safe?"""
        base = self.state.get("_safe_payload")
        if base is None:
            return not self.state.get("_capture_safe")
        try:
            return bool(engine.diff_payloads(base, engine._serialize_lobs()))
        except Exception:                   # noqa: BLE001 — can't tell: assume yes
            return True

    def autosave(self) -> None:
        """Keep the per-user draft current. A CLEAN read-only session writes
        nothing (it would overwrite the draft of this person's editing
        session in the other app); an editing or dirty one always does."""
        engine._autosave_draft(write=self.editable() or self.dirty())

    def replace(self, kind: str, **kw) -> str | None:
        """Replace the working plan (reload, leave sandbox, open a version,
        load a what-if, restore, resume a draft). Unpublished edits are saved
        as a what-if first; returns a message when refused."""
        self.begin_tick()
        msg = engine.replace_plan(kind, **kw)
        if msg is None:                     # a REFUSED action replaced nothing:
            self.clear_history()            # the undo steps still apply
        self.recompute()
        self.autosave()
        return msg

    def rescued_notice(self) -> str | None:
        """Where unpublished edits went, once, after an action set them aside."""
        name = self.state.pop("_rescued_whatif", None)
        return (f"Your unpublished changes were saved as the what-if “{name}” "
                "(Team plan → My what-ifs) — load it in a Sandbox to copy "
                "anything across.") if name else None

    def take_control_clash(self) -> tuple[dict | None, int]:
        return engine.take_control_clash(self.year)

    def take_control(self) -> str | None:
        """None when control was taken; otherwise why nothing was done (the
        plan, its undo steps and its draft are then exactly as they were)."""
        self.begin_tick()
        version_before = self.state.get("loaded_version")
        msg = engine.take_control(self.year)
        if self.state.get("loaded_version") != version_before:
            self.clear_history()            # a colleague's version was loaded
        self.recompute()
        self.autosave()
        return msg

    def input_problems(self) -> str:
        return engine.input_problems_notice()

    def release_control(self) -> None:
        self.autosave()
        collab.async_flush()
        engine.release_control(self.year)
        self.begin_tick()

    def publish(self, name: str, note: str, release: bool = False):
        self.begin_tick()
        meta, err = engine.publish_working_plan(name, note, release)
        self.begin_tick()
        if meta is not None:
            self.autosave()                 # the draft now matches what is published
        return meta, err

    def save_whatif(self, name: str) -> str:
        return engine.save_whatif(name)

    def restore(self, snapshot_file: str) -> str | None:
        kw, err = engine.restore_request(snapshot_file)
        return err if err else self.replace("restore", **kw)

    def versions(self, limit: int = 15) -> list[dict]:
        return collab.changelog(engine._scen(), self.year)[:limit]

    def whatifs(self) -> list[dict]:
        return collab.personal_snapshots(engine._scen(), self.state.user)

    def pending_draft(self) -> dict | None:
        return self.state.get("_draft_pending")

    def resume_draft(self) -> str | None:
        d = self.pending_draft()
        return self.replace("resume", draft=d, reason="resuming an unpublished draft") \
            if d else None

    def discard_draft(self) -> None:
        engine.discard_draft_offer()

    def heartbeat(self) -> str | None:
        """Called on the refresh timer. Keeps our lock alive, and returns the
        name of whoever now holds the year if this session WAS editing and no
        longer is (a takeover) — the window then says so. Edits stay in
        memory; they are not thrown away."""
        self.begin_tick()
        s, year = self.state, self.year
        key = f"was_editor_{year}"
        lock = collab.read_lock(engine._scen(), year)
        mine = collab.owns_lock(lock, s.user, s.get(f"lock_token_{year}"))
        if mine and collab.heartbeat(engine._scen(), year, s.user, s.get(f"lock_token_{year}")):
            s[key] = True
            return None
        if s.get(key) and not s.get("sandbox"):
            s[key] = False
            return str((lock or {}).get("user") or "—")
        return None

    def shutdown(self) -> None:
        """The window is closing: get the draft onto the share, then let go of
        edit control so colleagues are not left waiting for the lock to age
        out. Unpublished work is in the draft and is offered next time."""
        try:
            self.autosave()
            collab.async_flush(10)
        except Exception:                   # noqa: BLE001 — never block closing
            pass
        # Every year this session holds, not just the one on screen. Read the
        # lock FRESH first: collab may serve a lock read from its few-second
        # cache, and a colleague's takeover in those seconds would otherwise
        # look like "still mine" — and releasing would delete THEIR lock.
        s, scen = self.state, engine._scen()
        for key in [k for k in list(s) if str(k).startswith("lock_token_")]:
            try:
                year = int(str(key).rsplit("_", 1)[1])
                collab._invalidate(collab._live_lock_path(scen, year))
                if collab.owns_lock(collab.read_lock(scen, year), s.user, s.get(key)):
                    engine.release_control(year)
            except Exception:               # noqa: BLE001
                pass

    # ---- channels: which lines an all-lines view adds up (the engine's rule) ----
    channel_scope: str | None = None          # None = the default (phones)

    def channel_scopes(self) -> list[str]:
        return engine.channel_scopes(self.state.lobs)

    def channel_now(self) -> str | None:
        """The scope in use, or None when the plan has one channel."""
        opts = self.channel_scopes()
        if not opts:
            return None
        return self.channel_scope if self.channel_scope in opts else engine.CHANNEL_SCOPE_DEFAULT

    def scope_label(self) -> str:
        """"2027 Capacity Plan · Phones · 6 of 7 LOBs" — what all LOBs is showing."""
        return engine.channel_scope_label(self.channel_now(), self.state.lobs, self.year)

    def channel_note(self) -> str:
        return engine.channel_note(self.channel_now(), self.state.lobs)

    def _all(self) -> tuple[dict, dict | None]:
        """(lines, plans) an all-lines view adds up."""
        return engine.channel_pick(self.channel_now(), self.state.lobs, self.plans or None)

    def plan_frame(self, lob: str | None):
        """The plan as the Capacity Plan page shows it: one LOB (with its
        actual rows when the feed overlaps), or the consolidated totals."""
        if lob is None or lob == CONSOLIDATED:
            return engine.consolidated_view(*self._all())
        return engine.plan_with_demand_benchmarks(
            engine.plan_known(self.plans[lob], self.state.lobs[lob]), lob)

    # ---- the Capacity Plan view's data (all the engine's) ----------------------------
    def chart_series(self, lob: str | None) -> tuple[list[str], dict]:
        """(weeks, the four demand/supply series) for one LOB or all of them."""
        names = list(self._all()[0]) if lob is None or lob == CONSOLIDATED else [lob]
        weeks = next(iter(self.plans.values()))["Week"].tolist() if self.plans else []
        return weeks, engine.demand_supply_fte(names, weeks, self.plans)

    def executive(self, lob: str | None) -> dict | None:
        """The Executive View for one LOB, or all of them — the engine's dict,
        built on the plans this session already computed."""
        scope = None if lob is None or lob == CONSOLIDATED else lob
        plans = {l: p for l, p in self.plans.items() if scope is None or l == scope}
        return engine.executive_view(scope, plans, self.channel_now()) if plans else None

    def reconciliation(self, lob: str | None):
        """Plan vs measured actuals, weeks across — None when there is no
        overlap to show (or on the consolidated view, which has no single LOB)."""
        if lob is None or lob == CONSOLIDATED or lob not in self.plans:
            return None
        return engine.build_reconciliation(
            engine.plan_known(self.plans[lob], self.state.lobs[lob]), self.state.lobs[lob], lob)

    def plan_export(self, lob: str | None):
        """(file name, frame) for the plan on screen — the engine's shape."""
        if not self.plans:
            return None
        every = lob is None or lob == CONSOLIDATED
        return engine.plan_export(self.plan_frame(lob), CONSOLIDATED if every else lob,
                                  self.year, self.channel_now(), all_lines=every)

    def reconciliation_export(self, lob: str | None):
        """(file name, frame), or None when there is no reconciliation."""
        rec = self.reconciliation(lob)
        if rec is None:
            return None
        return engine.reconciliation_export(rec, lob, self.year)

    def attrition(self, lob: str | None):
        """(cumulative trend frame, month-by-month frame); either may be None."""
        if lob is None or lob == CONSOLIDATED or lob not in self.plans:
            return None, engine.attrition_by_month_consolidated(self._all()[0], "all")
        plan, roster = self.plans[lob], self.state.lobs[lob]["roster"]
        return (engine.attrition_trend_frame(plan, roster, "all"),
                engine.attrition_by_month(plan, roster, "all"))

    def cpm_readout(self, lob: str) -> dict:
        return engine.measured_cpm_readout(lob)

    def attrition_readout(self, lob: str, line: str = "ft") -> dict:
        return engine.measured_attrition_readout(self.state.lobs[lob], line)

    def adopt_cpm(self, lob: str) -> bool:
        r = self.cpm_readout(lob)
        if not (self.editable() and r["can_adopt"]):
            return False
        before = self._snapshot(lob)
        engine.adopt_measured_cpm(self.state.lobs[lob], r["value"])
        self._did(before, "adopt measured CPM")
        return True

    def seasonality_readout(self, lob: str) -> str:
        return engine.seasonality_readout(self.state.lobs[lob])

    def apply_wom(self, lob: str, uplift: dict, all_lobs: bool = False) -> str | None:
        """Generate the Seasonality column from a week-of-month profile.
        Returns the engine's message, or None when the session may not edit."""
        if not self.editable():
            return None
        before = self._snapshot(lob, list(self.state.lobs) if all_lobs else ())
        msg = engine.apply_wom_seasonality(lob, uplift, all_lobs)
        self._did(before, "week-of-month seasonality")
        return msg

    def seasonality_compare(self, lob: str) -> dict:
        return engine.seasonality_compare(self.state.lobs[lob])

    def set_seasonality_source(self, lob: str, source: str) -> tuple[bool, str]:
        if not self.editable():
            return False, ""
        before = self._snapshot(lob)
        ok, msg = engine.set_seasonality_source(lob, source)
        if ok:
            self._did(before, "seasonality in use")
        return ok, msg

    def derive_seasonality(self, lob: str) -> tuple[bool, str]:
        """Seasonality from ACD history. (applied?, the engine's message)."""
        if not self.editable():
            return False, ""
        before = self._snapshot(lob)
        ok, msg = engine.derive_seasonality(lob)
        if ok:
            self._did(before, "derive seasonality")
        return ok, msg

    def adopt_attrition(self, lob: str, line: str = "ft") -> bool:
        r = self.attrition_readout(lob, line)
        if not (self.editable() and r["can_adopt"]):
            return False
        before = self._snapshot(lob)
        if engine.adopt_measured_attrition(self.state.lobs[lob], r["value"], line):
            return False                    # refused: nothing changed, no undo step
        self._did(before, "adopt measured attrition")
        return True

    def headline(self, lob: str | None) -> dict:
        p = (engine.consolidated_plan(*self._all())
             if lob is None or lob == CONSOLIDATED
             else engine.plan_known(self.plans[lob], self.state.lobs[lob]))
        net = p["Net FTE"]
        return {"avg_required": float(p["Required FTE"].mean()),
                "avg_staffed": float(p["Staffed FTE"].mean()),
                "worst_net": float(net.min()),       # NaN when no week is known
                "weeks_short": int((net < 0).sum()),
                "unknown_weeks": int(net.isna().sum())}

    def build_status(self) -> dict:
        return engine.build_status()

    def team_status(self) -> dict:
        """Who holds edit control of this year and which version is live —
        read through collab, so it is the same answer the Streamlit sidebar
        gives."""
        s, year, scen = self.state, self.year, engine._scen()
        act = collab.read_active(scen, year)
        lock = collab.read_lock(scen, year)
        token = s.get(f"lock_token_{year}")
        stale = bool(lock) and collab.lock_is_stale(lock)
        loaded = s.get("loaded_version")
        return {
            "year": year,
            "user": s.user,
            "active": act,
            "loaded_version": loaded,
            "advanced": bool(act and loaded is not None and act["version"] > loaded),
            "lock": lock,
            "lock_stale": stale,
            "lock_since": collab.lock_local_str(lock, "acquired_at") if lock else "",
            "lock_idle_min": max(0, int(collab.lock_age_min(lock))) if lock else None,
            "i_edit": bool(lock) and collab.owns_lock(lock, s.user, token),
            "mislabeled": s.get("_mislabeled_active"),
        }


    # ---- editing ------------------------------------------------------------------
    # Every edit goes through the ENGINE's rules (engine.apply_grid_edits,
    # coerce_assumption) so a cell typed here lands exactly as it would in the
    # Streamlit grid. This layer adds only: the may-I-edit gate, undo, and the
    # recompute afterwards.
    def editable(self) -> bool:
        """May this session change the plan? In a Sandbox (private), or while
        holding edit control of the year — the same two cases as Streamlit."""
        return bool(self.state.get("sandbox")) or self.team_status()["i_edit"]

    # ---- headcount budget (typed monthly figures; the engine's file and rules) ----
    def can_edit_budget(self) -> bool:
        """The budget is one shared file: it needs edit control of the year,
        and a Sandbox (private) may not write it."""
        return (not self.state.get("sandbox")) and bool(self.team_status()["i_edit"])

    def hc_budget_saved(self):
        return engine.hc_budget_saved(self.year)

    def hc_budget_frame(self):
        return engine.hc_budget_frame(self.year)

    def hc_budget_leads(self) -> list:
        return engine.hc_budget_leads(self.year)

    def hc_budget_fte(self) -> bool:
        return engine.hc_budget_fte(self.year)

    def hc_budget_compare(self, frame=None, leads=None, fte=None) -> dict:
        return engine.hc_budget_compare(frame, leads, self.year, fte=fte)

    def save_hc_budget(self, frame, leads, fte=None):
        return engine.save_hc_budget(frame, leads, fte)

    # ---- the rest of the Budget page: the engine's page data, passed through ----
    def budget_rollup(self, grain: str, metric: str):
        return engine.budget_rollup(grain, metric)

    def budget_lock_view(self) -> dict:
        return engine.budget_lock_view()

    def lock_budget(self, j: dict, note: str = ""):
        return engine.lock_budget(j, note)

    def clear_budget_lock(self):
        return engine.clear_budget_lock()

    def budget_drift_view(self, grain: str, by_lob: bool = False):
        return engine.budget_drift_view(grain, by_lob)

    def budget_assumption_view(self, only_changed: bool = True):
        return engine.budget_assumption_view(only_changed)

    def scenario_labels(self) -> list:
        return list(engine._scenario_candidates())

    def scenario_compare(self, picks, base: str, grain: str, metric: str) -> dict:
        return engine.scenario_compare(picks, base, grain, metric)

    def member_variant_seed(self):
        return engine.member_variant_seed()

    def save_member_variants(self, pairs) -> str:
        return engine.save_member_variants(pairs)

    def set_sandbox(self, on: bool) -> None:
        self.state.sandbox = bool(on)

    def _snapshot(self, lob: str | None, others=(), rosters=(), whole=()) -> dict:
        """`others`: further LOBs whose demand grid and seasonality source the
        action also changes (a week-of-month profile applied to every line).
        `rosters`: further LOBs whose roster it changes (an interim's donor).
        `whole`: further LOBs it changes throughout (measured values applied
        to every line that has them)."""
        s = self.state
        ma = s.get("members_actual")
        snap = {"lob": lob,
                "others": {o: (s.lobs[o]["demand"].copy(),
                               s.lobs[o]["assumptions"].get(engine.SEAS_SOURCE_KEY, "manual"))
                           for o in others if o != lob and o in s.lobs},
                "rosters": {o: s.lobs[o]["roster"].copy()
                            for o in rosters if o != lob and o in s.lobs},
                "whole": {o: ({k: s.lobs[o][k].copy() for k in ("demand", "roster", "nh")},
                              copy.deepcopy(s.lobs[o]["assumptions"]))
                          for o in whole if o != lob and o in s.lobs},
                "members_start": s.get("members_start"),
                "members_end": s.get("members_end"),
                "members_actual": None if ma is None else ma.copy(),
                "members_monthly": copy.deepcopy(s.get(engine.MEMBERS_MONTHLY_KEY))}
        if lob is not None:
            d = s.lobs[lob]
            snap["frames"] = {k: d[k].copy() for k in ("demand", "roster", "nh")}
            snap["assumptions"] = copy.deepcopy(d["assumptions"])
        return snap

    def _restore(self, snap: dict) -> None:
        s = self.state
        s.members_start, s.members_end = snap["members_start"], snap["members_end"]
        s["members_actual"] = snap["members_actual"]
        s[engine.MEMBERS_MONTHLY_KEY] = copy.deepcopy(snap.get("members_monthly"))
        if snap["lob"] is not None and snap["lob"] in s.lobs:
            d = s.lobs[snap["lob"]]
            for k, frame in snap["frames"].items():
                d[k] = frame.copy()
            # In place: the engine and the widgets hold this dict.
            d["assumptions"].clear()
            d["assumptions"].update(copy.deepcopy(snap["assumptions"]))
        for o, (frame, source) in snap.get("others", {}).items():
            if o in s.lobs:
                s.lobs[o]["demand"] = frame.copy()
                s.lobs[o]["assumptions"][engine.SEAS_SOURCE_KEY] = source
        for o, frame in snap.get("rosters", {}).items():
            if o in s.lobs:
                s.lobs[o]["roster"] = frame.copy()
        for o, (frames, assumptions) in snap.get("whole", {}).items():
            if o in s.lobs:
                for k, frame in frames.items():
                    s.lobs[o][k] = frame.copy()
                s.lobs[o]["assumptions"].clear()      # in place: widgets hold this dict
                s.lobs[o]["assumptions"].update(copy.deepcopy(assumptions))

    def _did(self, before: dict, label: str) -> None:
        before["label"] = label
        self._undo.append(before)
        del self._undo[:-UNDO_DEPTH]
        self._redo.clear()
        self.recompute()
        self.autosave()

    def edit_cells(self, lob: str, kind: str, changes, *, explicit: bool = False,
                   label: str = "edit") -> dict:
        """Type or paste into one of a LOB's grids. `changes` = [(row, column
        name, value)]. Returns the engine's report, plus `refused` when the
        session may not edit."""
        if not self.editable():
            return {"changed": False, "applied": 0, "rejected": [], "refused": True}
        before = self._snapshot(lob)
        report = engine.apply_grid_edits(self.state.lobs[lob], kind, changes,
                                         explicit=explicit)
        if kind != "nh":                    # so a refusal can name the week
            report["weeks"] = self.state.lobs[lob][kind]["Week"].astype(str).tolist()
        if report["changed"]:
            self._did(before, label)
        return report

    def delete_classes(self, lob: str, rows) -> bool:
        if not self.editable():
            return False
        before = self._snapshot(lob)
        if engine.delete_class_rows(self.state.lobs[lob], rows):
            self._did(before, "delete class")
            return True
        return False

    def set_assumption(self, lob: str | None, key: str, value) -> bool:
        """Set a per-LOB assumption, or a plan-level one (`members_start`,
        `members_end`) when the key is plan-level. True when it changed."""
        field = engine.assumption_field(key)
        if field is None or not self.editable():
            return False
        value = engine.coerce_assumption(field, value)
        plan_level = any(f["key"] == key for f in engine.PLAN_FIELDS)
        if plan_level:
            if self.state.get(key) == value:
                return False
            before = self._snapshot(None)
            self.state[key] = value
        else:
            a = self.state.lobs[lob]["assumptions"]
            if key in a and a[key] == value and type(a[key]) is type(value):
                return False
            before = self._snapshot(lob)
            a[key] = value
        self._did(before, field["label"])
        return True

    def membership_view(self) -> dict:
        return engine.membership_view()

    def set_membership_cells(self, cells) -> tuple[int, int, int]:
        """Month-end membership counts typed or pasted: [(base, kind, month,
        value)] → (changed, refused, replaced). One undo step however many cells."""
        if not self.editable():
            return 0, 0, 0
        own = [k for k, _label in engine.membership_bases() if k != engine.MEMBERS_ORG]
        before = self._snapshot(None, whole=own)
        changed, refused, replaced = engine.set_membership_cells(cells)
        if changed:
            self._did(before, "Membership by month")
            self.recompute()
        return changed, refused, replaced

    def week_notes_view(self, lob: str | None) -> dict:
        """The notes pinned to weeks: one line's, or every line's on the
        consolidated view (the engine's shape)."""
        name = None if lob is None or lob == CONSOLIDATED else lob
        weeks = next(iter(self.plans.values()))["Week"].tolist() if self.plans else []
        return engine.week_notes_view(self.state.lobs if name else self._all()[0], name, weeks)

    def set_week_notes(self, lob: str, changes: dict) -> bool:
        """Set or clear week notes ({week: text}; blank removes). One undo
        step. False when nothing changed or the session may not edit."""
        if not self.editable() or lob not in self.state.lobs:
            return False
        before = self._snapshot(lob)
        if not engine.set_week_notes(self.state.lobs[lob], changes):
            return False
        self._did(before, "week notes")
        return True

    # ---- Real Data (the engine's loaders, wording and actions) ------------------------
    def real_data_view(self, period: str = engine.MEASURE_PERIOD_DEFAULT) -> dict:
        return engine.real_data_view(period)

    def calibration_preview(self, meas, lines=None, start_week=None, end_week=None,
                            shrink: bool = False) -> dict:
        return engine.calibration_preview(meas, lines, start_week, end_week, shrink)

    def weekly_checklist(self, hidden=()) -> list:
        return engine.weekly_checklist_items(self.plans or None, hidden)

    # ---- ACD Shrinkage page (all the engine's) ---------------------------------------
    def shrinkage_view(self) -> dict:
        return engine.shrinkage_view()

    def shrinkage_figures(self, df) -> dict:
        return engine.shrinkage_figures(df)

    def acd_map(self, which: str):
        return self.state.get("split_map" if which == "splits" else "aux_map")

    def set_acd_map_cell(self, which: str, row: int, col: str, value) -> bool:
        return engine.set_acd_map_cell(which, row, col, value)

    def save_acd_maps(self) -> str:
        return engine.save_acd_maps()

    def reload_feeds(self) -> None:
        """Forget what was loaded and load again from the remembered
        locations (after they, or the column mapping, changed)."""
        for k in ("acd_weekly", "_acd_raw", "_acd_roll_sig", "_feed_errors", "_feed_perf"):
            self.state.pop(k, None)
        engine.autoload_feeds()
        self.recompute()

    def save_data_locations(self, paths: dict) -> None:
        """Team config, like the browser page: not gated on edit control."""
        engine.save_data_paths({k: str(v or "").strip() for k, v in paths.items()})
        self.reload_feeds()

    def save_closures(self, text: str, weekday: float, saturday: float) -> dict:
        res = engine.save_closures(text, weekday, saturday)
        if res["ok"]:
            self.recompute()                 # a closure is a supply fact
        return res

    def save_column_mapping(self, view: dict, picks: dict) -> None:
        engine.save_column_mapping(view, picks)
        self.reload_feeds()

    def add_line(self, name) -> tuple[str | None, str]:
        """A blank line of business in the working plan (the engine's rule).
        Not an undo step — undo restores lines, it does not remove them."""
        if not self.editable():
            return None, "Take edit control or use a Sandbox to change the plan."
        made, msg = engine.add_line(name)
        if made:
            self.recompute()
            self.autosave()
        return made, msg

    def remove_line(self, name) -> tuple[bool, str]:
        if not self.editable():
            return False, "Take edit control or use a Sandbox to change the plan."
        ok, msg = engine.remove_line(name)
        if ok:
            dropped = self._forget_line(name)
            if dropped:
                msg += (f" {dropped} undo step(s) on that line were dropped; "
                        "the others still work.")
            self.recompute()
            self.autosave()
        return ok, msg

    @staticmethod
    def _step_lines(snap: dict) -> set:
        """Every line an undo step touches."""
        out = {snap.get("lob")} - {None}
        for k in ("others", "rosters", "whole"):
            out |= set(snap.get(k) or ())
        return out

    def _forget_line(self, name: str) -> int:
        """A line left the plan: take it OUT of every undo and redo step
        (audit 2026-12-16). A step that named it raised KeyError on Undo, and
        — once a NEW line took the same name — poured the removed line's
        figures into it.

        Steps are emptied of the line, never removed from the stack: every
        step also holds the org membership as it was before it, and pulling
        one out of the middle made a later Undo skip back past membership
        typed since (reviewer, same day). A step that was ONLY about the
        removed line is left as a marker (`hollow`): Undo passes over it
        when it would change nothing. A step across several lines keeps
        working for the lines still here. Returns the steps hollowed."""
        n = 0
        for stack in (self._undo, self._redo):
            for s in stack:
                for k in ("others", "rosters", "whole"):
                    (s.get(k) or {}).pop(name, None)
                if s.get("lob") == name:
                    s["lob"] = None
                    s.pop("frames", None)
                    s.pop("assumptions", None)
                    s["hollow"] = True
                    n += 1
        return n

    def _members_now(self) -> tuple:
        s = self.state
        ma = s.get("members_actual")
        return (s.get("members_start"), s.get("members_end"),
                None if ma is None else [None if pd.isna(v) else float(v) for v in ma],
                json.dumps(s.get(engine.MEMBERS_MONTHLY_KEY), sort_keys=True, default=str))

    def _hollow_noop(self, snap: dict) -> bool:
        """A marker step whose membership is what the plan already has."""
        if not snap.get("hollow") or snap.get("others") or snap.get("rosters") or snap.get("whole"):
            return False
        ma = snap.get("members_actual")
        return (snap.get("members_start"), snap.get("members_end"),
                None if ma is None else [None if pd.isna(v) else float(v) for v in ma],
                json.dumps(snap.get("members_monthly"), sort_keys=True, default=str)
                ) == self._members_now()

    def basis_switch_view(self) -> dict:
        return engine.basis_switch_view(plans=self.plans)

    def use_erlang(self) -> str:
        """Every workload line onto the Erlang basis. One undo step."""
        if not self.editable():
            return "Take edit control or use a Sandbox to change the plan."
        lines = self.basis_switch_view()["lines"]
        before = self._snapshot(None, whole=lines)
        msg = engine.use_erlang(lines)
        if lines:
            self._did(before, "switch to Erlang")
        return msg

    def remove_line_summary(self, name: str) -> str:
        return engine.remove_line_summary(name, plans=self.plans)

    def create_lobs_from_mapping(self, missing, meas) -> str:
        """Adds lines to the working plan. Not an undo step (undo restores
        lines, it does not remove them); the earlier steps stay valid."""
        if not self.editable():
            return ""
        msg = engine.create_lobs_from_mapping(missing, meas)
        if msg:
            self.recompute()
            self.autosave()
        return msg

    def apply_measured(self, meas, shrink: bool = False, lines=None, start_week=None,
                       end_week=None, token: str | None = None) -> str:
        """Measured AHT (and, when asked, the shrinkage seed) onto every
        measured line. One undo step."""
        if not self.editable():
            return ""
        names = [l for l in meas.index if l in self.state.lobs and (lines is None or l in lines)]
        if not names:
            return ""
        before = self._snapshot(None, whole=names)
        msg = engine.apply_measured(meas, shrink=shrink, lines=names, start_week=start_week,
                                    end_week=end_week, token=token)
        if msg and msg != engine.PREVIEW_STALE:
            self._did(before, "apply measured values")
        return msg

    # ---- Hiring Advisor (the engine's solvers and wording) -------------------------
    def advisor_view(self, donor: str | None = None, template: dict | None = None) -> dict:
        return engine.advisor_view(donor, template)

    def apply_interim(self, interim: dict, donor: str) -> bool:
        """Book one proposed interim on both lines' rosters. One undo step."""
        if not self.editable() or interim["lob"] not in self.state.lobs \
                or donor not in self.state.lobs:
            return False
        before = self._snapshot(interim["lob"], rosters=(donor,))
        engine.apply_interim(interim["lob"], donor, interim["start_i"], interim["end_i"],
                             interim["agents"])
        self._did(before, "interim")
        return True

    def apply_class_plan(self, donor: str, recs: list) -> str:
        """Add the recommended classes to the donor's grid. One undo step.
        Returns the engine's sentence, '' when nothing was added."""
        if not self.editable() or not recs or donor not in self.state.lobs:
            return ""
        before = self._snapshot(donor)
        msg = engine.apply_class_plan(donor, recs)
        if msg:
            self._did(before, "class plan")
        return msg

    # ---- Hiring Scenarios ----------------------------------------------------------
    def hiring_scenario_view(self, lob: str, classes=None, window: str = "auto") -> dict:
        return engine.hiring_scenario_view(lob, classes, window=window)

    def hiring_scenario_compare(self, lob: str, saved, current=None, window: str = "auto") -> dict:
        return engine.hiring_scenario_compare(lob, saved, current, window=window)

    def apply_hiring_scenario(self, lob: str, classes, base=None, confirmed: bool = False) -> dict:
        """Put the scenario's classes in the line's class grid. One undo step.
        Returns the engine's {"ok", "message"}; nothing changes on a refusal."""
        if not self.editable() or lob not in self.state.lobs:
            return {"ok": False, "message": "Applying needs edit control or a Sandbox."}
        before = self._snapshot(lob)
        res = engine.apply_hiring_scenario(lob, classes, base=base, confirmed=confirmed)
        if res["ok"]:
            self._did(before, "hiring scenario")
        return res

    def _live(self, stack: list) -> bool:
        """Is there a step here that Undo / Redo would actually apply?"""
        return any(not self._hollow_noop(s) for s in stack)

    def can_undo(self) -> bool:
        return self._live(self._undo) and self.editable()

    def can_redo(self) -> bool:
        return self._live(self._redo) and self.editable()

    def _swap(self, src: list, dst: list) -> str | None:
        if not src or not self.editable():
            return None
        while src and self._hollow_noop(src[-1]):
            src.pop()                     # nothing to show for it: not a dead click
        if not src:
            return None
        gone = self._step_lines(src[-1]) - set(self.state.lobs)
        if gone:
            # belt and braces: a step naming a line that is no longer in the
            # plan is not applied in part — it is dropped, and said
            src.pop()
            return "nothing — that step was for " + ", ".join(sorted(gone)) + \
                ", which is no longer in the plan"
        snap = src.pop()
        now = self._snapshot(snap["lob"], snap.get("others", ()), snap.get("rosters", ()),
                             snap.get("whole", ()))
        now["label"] = snap["label"]
        dst.append(now)
        self._restore(snap)
        self.recompute()
        self.autosave()
        return snap["label"]

    def undo(self) -> str | None:
        return self._swap(self._undo, self._redo)

    def redo(self) -> str | None:
        return self._swap(self._redo, self._undo)

    def clear_history(self) -> None:
        """A different plan was loaded: the old steps no longer apply."""
        self._undo.clear()
        self._redo.clear()

    def class_warnings(self, lob: str) -> list[str]:
        """What the engine is ignoring or double-counting on the new-hire
        grid, in the Streamlit page's own words."""
        d = self.state.lobs[lob]
        out = []
        dbl = engine._lab_overlap_weeks(d["roster"], d["nh"], d["demand"]["Week"].tolist())
        if dbl:
            out.append("NH Lab HC is still filled after a class graduated — "
                       + ", ".join(dbl[:4]) + ("; …" if len(dbl) > 4 else "")
                       + ". Those people are already in Production HC from the "
                         "graduation week; clear the lab column from then on.")
        ig = engine._incomplete_classes(d["nh"])
        if ig:
            out.append(f"{len(ig)} class row(s) are not in the plan yet — "
                       + "; ".join(ig[:4]) + ("; …" if len(ig) > 4 else "")
                       + ". Fill the missing cells and they start counting.")
        dp = engine.class_date_problems(d["nh"], d["demand"]["Week"].tolist())
        if dp:
            out.append(engine.class_date_notice(dp).replace("**", ""))
        rp = engine.class_record_problems(d["nh"], d["demand"]["Week"].tolist())
        if rp:
            out.insert(0, engine.class_record_notice(rp))
        return [w.replace("**", "") for w in out]      # the engine's text is Markdown

    def class_status_view(self, lob: str) -> dict:
        """Where each class stands and when it reaches production (engine)."""
        d = self.state.lobs[lob]
        return engine.class_status_view(d["nh"], d["demand"]["Week"].astype(str).tolist(),
                                        budget=self.class_budget_view())

    def line_gap_note(self, lob: str) -> str:
        return engine.line_gap_note(lob, self.state.lobs[lob], self.plans.get(lob))

    def breakdown(self, week: str | None = None) -> dict:
        return engine.consolidated_breakdown(*self._all(), week)

    def consolidated_notes(self) -> dict:
        return engine.consolidated_notes(*self._all())

    def pipeline_view(self, lob: str | None) -> dict:
        """The new-hire pipeline by week: one line, or the all-lines set."""
        if lob is None or lob == CONSOLIDATED:
            return engine.pipeline_view(self._all()[0])
        return engine.pipeline_view({lob: self.state.lobs[lob]})

    def class_budget_view(self) -> dict:
        """The headcount budget against the working plan, all lines added up
        (the New-hire classes tab's strip)."""
        return engine.class_budget_view(self.year, plans=self.plans)
