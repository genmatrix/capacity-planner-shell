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
import streamlit as st
from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

import sources as sx
import collab
import brand
import engine
from engine import (  # noqa: F401 — the planning engine, shared with the desktop app
    _SnapshotUnreadable, _cached_snapshot_ok, _cached_snapshot,
    _startup_draft_check, _load_active_into_session, _mapped_blank_lobs,
    _prior_year_end_cached, prior_year_end_state, start_sync_status,
    start_sync_preview, sync_start_from_prior_year, AUX_COLS, load_acd,
    _cached_acd, ensure_maps, shrinkage_tables, _files_sig, _cached_mapping,
    _cached_feed_raw, autoload_feeds, _autoload_feeds_inner,
    _reference_metrics, budget_drift, budget_drift_headline,
    budget_assumption_drift, _cached_version_diff, _changelog_rows,
)
from engine import (  # noqa: F401 — the planning engine, shared with the desktop app
    _cache, _busy,
    _serialize_lobs, TEXT_GRID_COLS, _float_cols, ASSUMPTION_DEFAULTS,
    _payload_lobs, ASSUMPTION_LABELS, DIFF_COLS, _is_blank, _cells_equal,
    _fmt_cell, _diff_grid, _diff_nh, _diff_assumptions, diff_payloads,
    PLAN_PAYLOAD_KEYS, _members_actual_from_lobs, _set_safe, _mark_safe,
    _rescue_unsaved, _RESCUE_FAILED, STAGED_MAX_AGE_S, _stage_replace,
    _apply_payload, _plan_year, _draft_path, _resume_path, _live_draft_path,
    _autosave_draft, _payload_year_mismatch, _read_draft,
    _purge_assumption_widgets, _available_years, DEFAULT_PLAN_YEAR, plan_year,
    WEEKS_PER_YEAR, week_starts, make_lob, make_blank_lob, _lab_overlap_weeks,
    _incomplete_classes, nh_production_adds, _lob_owns_members,
    apply_global_members, capture_members_actual, forward_fill_step,
    week_of_month, wom_seasonality, derive_seasonality_from_history,
    erlang_c_agents, _weekly_assumption, compute_plan, consolidated_plan,
    measured_nh_washout, HOLIDAYS_FILE_NAME, _holidays_path,
    DEFAULT_WEEKDAY_HOURS, DEFAULT_SATURDAY_HOURS, _parse_holidays_file,
    _parse_closure_lines, _format_closure_lines, _ensure_closures_loaded,
    load_closures, load_hours_pattern, load_holidays, closure_hours_lost,
    _closure_context, _holidays_in_week, _holiday_allowance,
    _drop_partial_weeks, CARD_RECENT_WEEKS, _plan_vs_actual,
    _partial_bench_weeks, _BS_MEMO, _bench_series, _bench_series_uncached,
    demand_supply_fte, PLAN_BASIS_NOTE, CPM_MIN_WEEKS, measured_cpm,
    CPM_TREND_MIN_WEEKS, CPM_TREND_DAMPING, cpm_weekly_actuals, fit_cpm_trend,
    project_cpm, ATTR_MIN_WEEKS, _today, _weeks_passed, _first_future,
    measured_attrition_pct, straddling_class_rows, _stored_rows, _row_matches,
    roll_over_plan, recommend_classes, shortfall_windows, donor_after_pull,
    apply_interim, UNMAPPED_LOB, FIELD_MAPS_FILE_NAME, _field_maps_path,
    load_field_maps, save_field_maps, ACD_MAPS_FILE_NAME, _acd_maps_path,
    load_acd_maps, apply_acd_toggles, APP_DIR, _autoload, DATA_PATHS_FILE,
    load_data_paths, _team_relative, save_data_paths, resolve_data_path,
    _load_split_safe, _feed_sources_from_saved, _rollup_inputs_sig,
    _remember_acd_raw, refresh_acd_rollup, _rollups_from_raw, _feed_perf_line,
    _when, _default_lob, _PLAN_COUNT_ROWS, _PLAN_RULES, _PLAN_PRECISION,
    _PLAN_ROW_FORMULAS, attrition_trend_frame, _line_arrays,
    _attrition_weekly, _monthly_rows, attrition_by_month,
    attrition_by_month_consolidated, _safe_name, _model_members, _planned_cpm,
    plan_with_demand_benchmarks, build_reconciliation, _org_actual_aht,
    _org_measured_attrition, _compact, period_key, budget_table,
    BUDGET_DRIFT_COLS, budget_baseline, BUDGET_DRIVER_COLS, _num,
    _serialize_plan_scalar, _member_variant_payload, _scenario_candidates,
    _scenario_frames, _budget_headline, CHANGELOG_MAX_VERSIONS,
)

# Tab title follows the local wordmark. brand.identity() reads a plain file and
# never raises, so it is safe this early — set_page_config must be the first
# Streamlit call and cannot be retried.
pd.set_option("mode.string_storage", "python")
st.set_page_config(page_title=f"{brand.identity()['word']} Capacity Planner",
                   layout="wide")
brand.inject()

# Where the shared team plan lives. RELATIVE on purpose — do not hardcode a
# share path here: the launcher `pushd`es into the app folder on the share, so
# this already resolves to the team's copy, and every local run and check
# relies on it resolving against the working directory.
SCENARIO_DIR = collab.TEAM_DIR / "scenarios"
if (Path(__file__).parent / "demo.flag").exists():
    if "_demo_scen_dir" not in st.session_state:
        import tempfile
        st.session_state["_demo_scen_dir"] = Path(
            tempfile.mkdtemp(prefix="demo_scen_"))
    SCENARIO_DIR = st.session_state["_demo_scen_dir"]
CONSOLIDATED = "— Consolidated (all LOBs) —"

# The planning engine is shared with the desktop app and has no Streamlit in
# it; these three hooks are how it reaches this front end. Each one resolves
# through session state, because the engine module is shared by every session
# in the process and the demo build gives each session its own SCENARIO_DIR.
if get_script_run_ctx(suppress_warning=True) is not None:
    st.session_state["_scen_dir"] = SCENARIO_DIR
engine.bind(
    state=lambda: st.session_state,
    live=lambda: get_script_run_ctx(suppress_warning=True) is not None,
    scen=lambda: ((st.session_state.get("_scen_dir")
                   if get_script_run_ctx(suppress_warning=True) is not None
                   else None) or SCENARIO_DIR),
    # Streamlit's own caches, so `st.cache_data.clear()` and the per-process
    # sharing between sessions keep working exactly as before the split.
    cache=lambda kind, fn, opts: getattr(st, f"cache_{kind}")(
        show_spinner=False, **opts)(fn),
    busy=st.spinner)

# One tick per script run — stable_editor uses it to notice a grid that
# skipped a run (page navigation destroys the widget's edit state; the base
# must then re-seed from the stored frame or the planner's edits are erased).
st.session_state["_run_seq"] = st.session_state.get("_run_seq", 0) + 1
# Pointers and the lock are read live so a colleague's publish shows up
# without a refresh — but re-reading the SAME file 3-5 times inside ONE run
# is pure round-trip cost on a slow share. collab memoizes for the duration
# of a run; this drops it as the next one starts, so liveness is unchanged.
collab.new_run()
engine.new_run()
# Start of this script run, for the sidebar timing line. Module-level is
# correct here BECAUSE the script re-executes top-down every rerun.
_T_RUN0 = time.perf_counter()


# ---- Change log: field-level diffs between published versions ---------------
# Manager ask 2026-08-01: track every field change, who made it, and why.
#
# The first two are COMPUTED, not collected. Every published version stores the
# COMPLETE plan, so "what changed between v7 and v8" is a diff of two files —
# no planner types anything, and it works retroactively on versions published
# before this page existed. Attribution needs no per-edit tracking either: the
# single-writer lock means everything between two versions was done by whoever
# published the later one.
#
# WHY is the one part no system can derive, and it is captured PER PUBLISH
# rather than per field (user decision 2026-08-01, taking the recommendation).
# Twenty edits made for one reason produce one honest sentence; demanding
# twenty justifications produces twenty copies of "updated" — an audit trail
# that looks complete and says nothing. The publish note is REQUIRED for that
# reason; see render_publish_panel.
#
# Everything here is PURE (no st.*) so the diff can be asserted directly from a
# check script without booting the app.


def _run_staged_replace() -> None:
    """Perform a staged replacement: rescue unpublished edits first (refuse if
    that fails), then replace, then rerun. Called just before the autosave."""
    staged = st.session_state.pop("_staged_replace", None)
    if not staged:
        return
    kind, kw, t0 = staged[:3]
    same_run = len(staged) > 3 and staged[3] == st.session_state.get("_run_seq", 0)
    # A staged action normally runs at the bottom of the SAME run (or the run
    # a mid-page st.rerun() hands it to, milliseconds later). If a page raised
    # before the bottom, it would otherwise fire on the planner's NEXT,
    # unrelated keystroke — including a Restore publishing a team version with
    # no click (auditor, 2026-10-14). Stale → drop it and say so. The SAME
    # run is never stale, however long the page took: on the share a slow
    # page (Real Data parsing an upload) outlasted the window and every retry
    # was dropped too (auditor 2026-10-28).
    if not same_run and time.monotonic() - t0 > STAGED_MAX_AGE_S:
        st.session_state["_replace_msg"] = ("That action did not complete, so "
                                            "nothing was changed — click it again.")
        st.rerun()
    reason = kw.get("reason", kind)
    if kind == "restore" and not collab.holds_lock(
            SCENARIO_DIR, _plan_year(), st.session_state.user,
            st.session_state.get(f"lock_token_{_plan_year()}")):
        st.session_state["_replace_msg"] = ("You no longer hold edit control — "
                                            "nothing was restored.")
        st.rerun()
    if kind == "open_version" or kind == "load_whatif":
        full = collab.load_snapshot(SCENARIO_DIR, kw["file"])
        if full is None:
            st.session_state["_replace_msg"] = (
                "That version could not be read." if kind == "open_version"
                else "That what-if could not be read.")
            st.rerun()
    if not _rescue_unsaved(reason):
        st.session_state["_replace_msg"] = _RESCUE_FAILED
        st.rerun()
    if kind == "reload":
        _load_active_into_session()
    elif kind == "exit_sandbox":
        st.session_state.sandbox = False
        if not _load_active_into_session():
            if collab.read_active(SCENARIO_DIR, _plan_year()):
                # Published, but unreadable right now (a share hiccup). Leaving
                # Sandbox anyway would make its private frames look like the
                # team plan — one Take control + Publish from overwriting it
                # (auditor 2026-10-28). Stay put; the edits are already rescued.
                st.session_state.sandbox = True
                st.session_state["_replace_msg"] = (
                    "The team plan could not be read just now, so you are still "
                    "in Sandbox and nothing was lost — try again "
                    "in a moment.")
            else:
                st.session_state.loaded_version = None
    elif kind in ("open_version", "load_whatif"):
        st.session_state.sandbox = True
        _apply_payload(full)
        _set_safe(full)
        if kind == "open_version":
            st.session_state.loaded_version = None
    elif kind == "restore":
        meta, _ = collab.publish(SCENARIO_DIR, kw["payload"], kw["name"],
                                 st.session_state.user,
                                 st.session_state.get("loaded_version"),
                                 note=kw["note"])
        _apply_payload(meta)
        _set_safe(meta)
        st.session_state.loaded_version = meta["version"]
    elif kind == "resume":
        d = kw["draft"]
        _apply_payload(d["payload"])               # a draft is NOT safe
        st.session_state.sandbox = bool(d.get("sandbox"))
        st.session_state.loaded_version = d.get("base_version")
        st.session_state["_draft_pending"] = None
        # The offer is answered — drop the parked copy, or every future
        # boot re-offers work the planner already took back.
        _resume_path().unlink(missing_ok=True)
        st.session_state.pop("_draft_blob", None)   # force a fresh autosave
    st.rerun()


def _switch_year(year: int) -> None:
    """Move this session to another plan year.

    Nothing is at risk: drafts are per-year, so the year you leave keeps its own
    auto-saved draft and offers to resume it when you come back.

    The lock token is NOT dropped. Tokens are stored per year
    (`lock_token_<year>`) precisely so this session can hold 2026 and 2027 at
    once — dropping a single shared token on every switch meant returning to a
    year you had locked left you tokenless, `owns_lock` failed, and the app
    announced that you had been "taken over by" yourself (reported 2026-07-29)."""
    st.session_state.plan_year = int(year)
    _purge_assumption_widgets()
    st.session_state.pop("_draft_pending", None)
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
        st.session_state.loaded_version = None
        d = _read_draft(_live_draft_path())
        if d and int(d.get("payload", {}).get("plan_year", 0)) == int(year):
            _apply_payload(d["payload"])
            st.session_state.loaded_version = d.get("base_version")
            st.session_state.pop("_draft_blob", None)   # re-arm the autosave
            st.rerun()
        # No draft either: the year genuinely has nothing. Give it its own
        # blank scaffold rather than another year's numbers.
        init_state(WEEKS_PER_YEAR)        # a new year is always a full year
        st.session_state.plan_year = int(year)
        st.rerun()
    # A year WITH a published version may still hold unpublished work on top
    # of it — offer that the way boot does (field report 2026-07-30: someone
    # who added classes, rolled over and came back found the year apparently
    # empty with no hint the work still existed).
    _startup_draft_check()
    st.rerun()


def init_state(n_weeks: int):
    st.session_state.plan_year = plan_year()   # keep year across horizon changes
    st.session_state.n_weeks = n_weeks
    st.session_state["_safe_payload"] = None
    _mark_safe()                               # a fresh scaffold: nothing typed yet
    mapped = _mapped_blank_lobs(n_weeks)
    if mapped:
        # Real mapped LOBs, blank for the planner to fill with CPM per LOB.
        st.session_state.lobs = mapped
        st.session_state.members_start = 0.0
        st.session_state.members_end = 0.0
    else:
        # No mapping file present — fall back to the demo LOBs.
        st.session_state.lobs = {
            "Customer Support": make_lob(n_weeks, 7, 380_000, 2.10, 430, 89.0),
            "Lending": make_lob(n_weeks, 11, 150_000, 0.42, 540, 19.0),
            "Digital Support": make_lob(n_weeks, 13, 210_000, 0.77, 370, 29.0),
        }
        # demo: CS hiring pipeline starts EMPTY so attrition erosion is not
        # silently backfilled — the Hiring Advisor recommends the fix live.
        st.session_state.lobs["Customer Support"]["nh"] = (
            st.session_state.lobs["Customer Support"]["nh"].iloc[0:0])
        # One org-wide member base shared by every LOB (only CPM differs).
        st.session_state.members_start = 380_000.0
        st.session_state.members_end = 387_600.0


def stable_editor(state_df: pd.DataFrame, *, state_key: str, **editor_kwargs
                  ) -> pd.DataFrame:
    """st.data_editor wrapper that keeps the editor's INPUT frame stable across
    reruns, so edits register on the first click and the grid keeps its scroll
    position. The naive persistence pattern (`stored = st.data_editor(stored)`)
    feeds each edit back as next run's input — the widget's data hash changes,
    Streamlit rebuilds the editor, the next click is dropped, and the grid
    snaps back to the top-left.

    Here the input only changes when the stored frame diverges from what the
    editor last returned (compared against a saved COPY, so in-place external
    mutations — forward-fill, seasonality generate, plan load, rollover — are
    all caught); then the base refreshes and the widget key rotates to force a
    deliberate redraw.

    A DEAD WIDGET is external too (fix 2026-07-14): navigating to another page
    garbage-collects the editor's client-side edit state — the diffs that
    re-apply the planner's edits over the stale base. Returning with the old
    base would ERASE the stored edits (an added NH class vanished after a trip
    to the Executive View; AHT/Transfers/Actual-cell edits reverted the same
    way — only forward-fill columns survived, because their mutation forced a
    refresh). Liveness is tracked with the module's per-run sequence counter
    (`_run_seq`, ticked once at the top of every script run): an editor that
    did NOT render on the immediately previous run was destroyed, so the base
    re-seeds from the stored frame. Same-page reruns render every run, so this
    never rotates mid-edit — the two-clicks fix is untouched. (Deliberately
    NOT keyed off the widget's own session-state entry: its presence timing is
    a Streamlit internal and differs under AppTest.)"""
    base_key = f"_ed_base_{state_key}"
    last_key = f"_ed_last_{state_key}"
    gen_key = f"_ed_gen_{state_key}"
    run_key = f"_ed_run_{state_key}"
    seq = st.session_state.get("_run_seq", 0)
    rendered_last_run = st.session_state.get(run_key) == seq - 1
    external = (base_key not in st.session_state
                or last_key not in st.session_state
                or not rendered_last_run          # dead widget: navigated away
                or not state_df.equals(st.session_state[last_key]))
    if external:
        # reset_index: a non-range index on a dynamic editor makes Streamlit
        # demand an index value per new row and silently discard typed rows
        # until one is entered (2026-07-14). Grid rows are positional — never
        # let a snapshot/concat index reach the widget.
        st.session_state[base_key] = state_df.reset_index(drop=True)
        st.session_state[gen_key] = st.session_state.get(gen_key, 0) + 1
    st.session_state[run_key] = seq
    edited = st.data_editor(st.session_state[base_key],
                            key=f"{state_key}__g{st.session_state[gen_key]}",
                            **editor_kwargs)
    st.session_state[last_key] = edited.copy()
    return edited


                           # does not swing SL; recent enough to show drift


def _pva_html(pva: dict | None) -> str:
    """The card's actual-vs-plan block: recent in ink, YTD muted beside it.

    Deliberately NOT colour-coded except SL. On a card sitting next to a
    'Short — 3 wks' pill, red has to keep meaning UNDERSTAFFED; volume running
    5% over forecast is information, not a failure. SL is the exception because
    it is the one number the team commits to."""
    if not pva or not pva.get("ytd"):
        return ('<div class="cc-sec-note" style="margin-top:8px">'
                'Plan vs actual — <b>no complete ACD weeks yet</b></div>')
    r, y, tgt = pva["recent"], pva["ytd"], pva["sl_target"]

    # With less history than the recent window, both figures are the SAME
    # weeks — printing "+3% / +3%" twice reads as two findings that agree
    # rather than one number shown twice.
    same = bool(r) and r["weeks"] == y["weeks"]

    def two(key, fmt):
        def f(v):
            if v is None or pd.isna(v):
                return "—"
            v = 0.0 if abs(v) < 0.5 else v      # no "-0s"
            return fmt.format(v)
        a = f(r.get(key)) if r else "—"
        if same:
            return f"<b>{a}</b>"
        return (f"<b>{a}</b> <span style='color:{brand.MUTED}'>"
                f"/ {f(y.get(key))}</span>")

    sl_now = (r or {}).get("sl", np.nan)
    sl_tone = ""
    if pd.notna(sl_now) and pd.notna(tgt):
        sl_tone = f"color:{brand.SHORT}" if sl_now < tgt else f"color:{brand.COVERED}"
    sl_txt = ("—" if pd.isna(sl_now) else f"{sl_now:.0f}%")
    sl_ytd = ("—" if pd.isna(y.get("sl", np.nan)) else f"{y['sl']:.0f}%")
    sl_pair = (f'<b style="{sl_tone}">{sl_txt}</b>' if same else
               f'<b style="{sl_tone}">{sl_txt}</b> '
               f'<span style="color:{brand.MUTED}">/ {sl_ytd}</span>')
    tgt_txt = "" if pd.isna(tgt) else f" · target {tgt:.0f}%"
    head = (f'{y["weeks"]} complete wk' if same
            else f'<b>last {r["weeks"]} wk</b> / YTD {y["weeks"]} wk')
    return (
        f'<div class="cc-sec-note" style="margin-top:8px">Actual vs plan · '
        f'{head}</div>'
        f'Volume {two("vol_pct", "{:+.0f}%")}<br>'
        f'AHT {two("aht_d", "{:+.0f}s")}<br>'
        f'SL {sl_pair}{tgt_txt}')


def _partial_note(lob: str | None):
    """One-line honesty note wherever benchmark overlays render."""
    wks = _partial_bench_weeks(lob)
    if wks:
        st.caption(f"⚠️ **{len(wks)} partial feed week(s) excluded** from the "
                   "actuals overlays/variances (below this queue's normal "
                   "*Days Covered* — an in-progress or truncated export week "
                   "read as a full week would fake a plummet). Inspect them on "
                   "Real Data: " + ", ".join(w[5:] for w in wks[:8])
                   + ("…" if len(wks) > 8 else ""))


def render_demand_supply_chart(lob_names: list[str], weeks: list[str],
                               plans: dict | None = None) -> bool:
    """The director's demand-vs-supply chart (2026-10-14): Required as LINES
    (planned dashed, actual solid), Staffing as SHADED AREAS (planned pale,
    actual deeper), all in the plan's own FTE (see `demand_supply_fte`). Used by the Executive
    View and the Capacity Plan so the two can never disagree. Planned vs
    actual is carried by ENCODING, not new colours — the validated DEMAND and
    SUPPLY hues stay. Returns True when any actual week was drawn."""
    import altair as alt
    ser = demand_supply_fte(lob_names, weeks, plans)
    has_act = bool(np.isfinite(ser["req_act"]).any() or np.isfinite(ser["stf_act"]).any())
    wide = pd.DataFrame({
        "Week": weeks,
        "Required — planned": np.round(ser["req_plan"], 1),
        "Required — actual": np.round(ser["req_act"], 1),
        "Staffing — planned": np.round(ser["stf_plan"], 1),
        "Staffing — actual": np.round(ser["stf_act"], 1),
    })
    legend = []
    for name, kind, op in (("Staffing — planned", "area", 0.2),
                           ("Staffing — actual", "area", 0.42),
                           ("Required — planned", "dash", 0),
                           ("Required — actual", "line", 0)):
        if name.endswith("actual") and not has_act:
            continue
        if kind == "area":
            icon = (f'<svg width="22" height="12" aria-hidden="true"><rect x="0" y="1" '
                    f'width="22" height="10" rx="2" fill="{brand.SUPPLY}" '
                    f'fill-opacity="{op + (0.1 if op < 0.3 else 0)}" '
                    f'stroke="{brand.SUPPLY}" stroke-width="1"/></svg>')
        else:
            da = ' stroke-dasharray="5 3"' if kind == "dash" else ""
            icon = (f'<svg width="22" height="12" aria-hidden="true"><line x1="1" y1="6" '
                    f'x2="21" y2="6" stroke="{brand.DEMAND}" stroke-width="2.5"'
                    f'{da} stroke-linecap="round"/></svg>')
        legend.append(f'<span style="display:inline-flex;align-items:center;gap:6px;'
                      f'margin-right:18px;color:{brand.TEXT};font-size:12px">'
                      f'{icon}{name}</span>')
    st.markdown('<div style="margin:2px 0 6px">' + "".join(legend) + "</div>",
                unsafe_allow_html=True)
    x = alt.X("Week:O", sort=None, axis=_month_axis())
    # Layers carry NO data; the frame goes on the layer chart once. Altair
    # hashes each sub-chart's frame as a string, so per-layer data cost ~25 ms
    # a rerun for an identical spec (profiled 2026-10-28).
    base = alt.Chart()
    layers = [
        base.mark_area(color=brand.SUPPLY, opacity=0.2, interpolate="monotone")
            .encode(x=x, y=alt.Y("Staffing — planned:Q",
                                 title="FTE")),
        base.mark_line(color=brand.SUPPLY, strokeWidth=1.5, opacity=0.85,
                       interpolate="monotone").encode(x=x, y="Staffing — planned:Q"),
    ]
    if has_act:
        layers.append(base.transform_filter("isValid(datum['Staffing — actual'])")
                      .mark_area(color=brand.SUPPLY, opacity=0.42, interpolate="monotone")
                      .encode(x=x, y="Staffing — actual:Q"))
    layers.append(base.mark_line(color=brand.DEMAND, strokeWidth=2, strokeDash=[5, 3],
                                 interpolate="monotone")
                  .encode(x=x, y="Required — planned:Q"))
    if has_act:
        layers.append(base.transform_filter("isValid(datum['Required — actual'])")
                      .mark_line(color=brand.DEMAND, strokeWidth=2.5, interpolate="monotone")
                      .encode(x=x, y="Required — actual:Q"))
    # Hover: a crosshair on the nearest week, every series in one tooltip.
    cols = ["Required — planned", "Staffing — planned"] + (
        ["Required — actual", "Staffing — actual"] if has_act else [])
    hover = alt.selection_point(fields=["Week"], nearest=True, on="pointerover",
                                empty=False, clear="pointerout")
    layers.append(alt.Chart().mark_rule(color=brand.MUTED, strokeWidth=1).encode(
        x=x, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("Week:O")] + [alt.Tooltip(f"{c}:Q", format=".1f")
                                           for c in cols]).add_params(hover))
    chart = alt.layer(*layers, data=wide)
    tr = _today_rule(weeks)
    brand.chart(chart + tr if tr is not None else chart, height=260)
    st.caption(PLAN_BASIS_NOTE + (
        " Actuals run to the last complete ACD week." if has_act else
        " Planned only — load the ACD export (Real Data) and the actual line "
        "and area appear for the weeks it covers."))
    with st.expander("Show the numbers"):
        st.dataframe(wide.set_index("Week"), width="stretch")
    return has_act


                           # Over 52 weeks that sums to ~31.8 weeks of slope, i.e. the
                           # projection captures ~61% of the raw linear drift and flattens
                           # thereafter — a short-run slope cannot run away over a year,
                           # but a real multi-month drift still shows up. φ=0.85 (a common
                           # default) would collapse a year of drift into ~6 weeks' worth.


def persist_acd_maps():
    """Write the current mapping tables whenever they differ from what's on
    disk — renames/toggles in the grids are remembered across sessions (and
    across the team, once the app runs off the share)."""
    blob = json.dumps(
        {"aux": st.session_state.aux_map.to_dict(orient="records"),
         "splits": st.session_state.split_map.to_dict(orient="records")},
        indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if st.session_state.get("_acd_maps_blob") != blob:
        # Share offline / read-only must never take the page down (same rule
        # as _autosave_draft; audit 2026-07-14 reproduced a page crash on a
        # read-only dir). Choices still apply this session; the blob stays
        # unset so the write retries — and the warning clears — once the
        # share is back.
        try:
            collab._atomic_write(_acd_maps_path(), blob)
            st.session_state["_acd_maps_blob"] = blob
        except OSError as exc:
            st.warning(f"Couldn't save the shared mapping config "
                       f"({exc.__class__.__name__}: {exc}). Your choices still "
                       "apply in this session and saving will retry — check "
                       "the share connection/permissions.")


def render_shrinkage_page():
    st.header("ACD In-Office Shrinkage")
    page_help("ACD Shrinkage")
    st.caption(
        "Drop ACD **hsplit** interval exports here (or point at a folder of them). "
        "AUX reason-code time ÷ staffed time = measured in-office shrinkage — "
        "no assumption required. Splits are mapped to LOBs via **Skill_Mapping.csv**."
    )

    # Sources are managed in ONE place — Real Data (remembered locations,
    # plus one-off uploads there). This page just consumes the same sources:
    # remembered location first, app-folder sample as fallback.
    saved = load_data_paths()
    mapping = None
    map_cfg = resolve_data_path("mapping", saved)
    map_src = (map_cfg[0] if map_cfg else None) or _autoload("Skill_Mapping.csv")
    if map_src is not None:
        mapping, mrep = sx.load_mapping(map_src, load_field_maps().get("mapping"))
        _show_report(mrep)
        if mapping is not None:
            st.caption(f"Mapping from remembered location: **{map_cfg[0]}**" if map_cfg
                       else "Auto-loaded **Skill_Mapping.csv** from the app folder.")
    else:
        st.warning("No Skill_Mapping.csv found — splits can't be auto-assigned to LOBs. "
                   "Set its remembered location on the Real Data page; you can "
                   "still assign splits by hand below.")

    s_cfg = resolve_data_path("acd", saved)
    if s_cfg:
        sources = list(s_cfg)
        st.caption(f"Loaded **{len(s_cfg)}** ACD file(s) from the remembered location "
                   "(manage sources on the Real Data page).")
    elif _autoload("split.csv") is not None:
        sources = [_autoload("split.csv")]
        st.caption("Auto-loaded **split.csv** from the app folder.")
    else:
        st.info("No ACD export found. Set the remembered data locations on the "
                "Real Data page (a file, folder, or pattern on the share) — this "
                "page will pick them up automatically.")
        return

    df, _split_warn = load_acd(sources)
    if _split_warn:
        st.warning(_split_warn)
    ensure_maps(df, mapping)

    # Surface splits present in the data but absent from the mapping (not dropped).
    if mapping is not None:
        unmapped = sorted(s for s in df["split"].unique()
                          if mapping.lob_for_split(s) is None)
        if unmapped:
            st.warning(
                f"⚠️ {len(unmapped)} split(s) not in Skill_Mapping.csv — excluded by "
                f"default (untick stays off, or assign an LOB below): "
                f"{', '.join(map(str, unmapped))}. Blend/overhead skills belong here; a "
                "real LOB split does not.")

    known_lobs = set(st.session_state.lobs) | set(mapping.lobs if mapping else [])
    lob_options = sorted(known_lobs) + [UNMAPPED_LOB]
    with st.expander("Split → LOB mapping", expanded=bool(mapping is None)):
        st.caption(
            "Auto-seeded from Skill_Mapping.csv. Untick **Include** for blend/duplicate "
            "skills — a blend split logs the same agents twice and double-counts staffed "
            "time. (Identical staffed-time totals across two splits is the tell.)")
        st.session_state.split_map = stable_editor(
            st.session_state.split_map, state_key="split_map_ed", hide_index=True,
            column_config={"LOB": st.column_config.SelectboxColumn(options=lob_options)})

    with st.expander("AUX reason code → category mapping", expanded=False):
        st.caption(
            "Rename codes to your org's categories (Breaks, Lunch, Coaching, IT Issues, "
            "Prep/Messaging, Outbound…). Untick codes that shouldn't count as in-office "
            "shrinkage (e.g. Outbound if it's productive work in your model).")
        st.session_state.aux_map = stable_editor(
            st.session_state.aux_map, state_key="aux_map_ed", hide_index=True)
        st.caption("Renames and toggles here (and in the split mapping above) are "
                   "**remembered** — saved to `acd_maps.json` next to the app, so "
                   "they persist across sessions and apply to the whole team on "
                   "the share.")

    persist_acd_maps()

    overall, by_lob, cat, intraday = shrinkage_tables(df)

    c1, c2, c3 = st.columns(3)
    c1.metric("In-Office Shrinkage (all included splits)",
              f"{overall:.1f}%" if pd.notna(overall) else "—")
    c2.metric("Days loaded", df["row_date"].nunique())
    c3.metric("Splits included", int(st.session_state.split_map["Include"].sum()))

    st.subheader("By LOB")
    st.dataframe(by_lob.rename("In-Office Shrink %").to_frame().T, width="stretch")

    st.subheader("By category (% of staffed time)")
    pivot = cat.pivot_table(index="Category", columns="LOB",
                            values="% of Staffed", aggfunc="sum").fillna(0)
    st.dataframe(pivot.style.format("{:.2f}"), width="stretch")
    st.bar_chart(cat.groupby("Category")["sec"].sum() / 3600)

    st.subheader("Intraday shape")
    import altair as alt
    _intra = intraday.rename_axis("Time").reset_index()
    brand.chart(
        alt.Chart(_intra).mark_line(strokeWidth=2.5, color=brand.CYAN).encode(
            x=alt.X("Time:O", sort=None,
                    axis=alt.Axis(labelAngle=-60, labelOverlap="parity", title=None)),
            y=alt.Y("In-Office Shrink %:Q", title="In-Office Shrink %"),
            tooltip=["Time", alt.Tooltip("In-Office Shrink %:Q", format=".1f")]),
        height=240)
    st.caption(
        "Note: this measures **in-office** shrinkage only — the planner's Shrinkage % "
        "assumption is total (in-office + out-of-office), so update it with OOO layered "
        "on top. Split-level data multi-counts multi-skilled agents across splits; "
        "percentages within a split are sound, but for agent-true LOB totals the ACD "
        "hagent table is the eventual upgrade."
    )


def _show_report(rep):
    """Render an ImportReport (from sources.py or data_io.py) to the page."""
    for e in rep.errors:
        st.error(e)
    for w in rep.warnings:
        st.warning(w)
    for n in rep.notes:
        st.caption("ℹ️ " + n)


def render_real_data_page():
    st.header("Real Data — ACD actuals")
    page_help("Real Data")
    st.caption(
        "The ACD export measures what actually happened: contacts offered and "
        "answered, handle time, service level, abandons, staffed time and "
        "shrinkage. This page maps it to your lines of business, checks it "
        "against the planner's model, and lets you replace guessed "
        "AHT/shrinkage with measured values. The WFM forecast feed was retired "
        "on 2026-07-31 — it is an OPERATIONAL plan, and setting it beside a "
        "long-range capacity plan invited comparisons that confused more than "
        "they informed."
    )

    # 0 — Remembered locations (set once, loads every session) -------------
    saved = load_data_paths()
    with st.expander("Remembered data locations", expanded=not saved):
        st.caption(
            "Point each feed at its permanent home — a **file**, a **folder** of "
            "CSVs, or a **pattern** like `/Volumes/ACD/2026-*.csv`. Saved to "
            "`data_paths.json` next to the app, so on the share the whole team gets "
            "them and nobody re-attaches files. Uploads below remain one-off overrides.")
        p_map = st.text_input("Skill mapping file", value=saved.get("mapping", ""),
                              placeholder="/Volumes/WFM/Skill_Mapping.csv",
                              key="dp_mapping")
        p_acd = st.text_input("ACD split export — file / folder / pattern",
                              value=saved.get("acd", ""), key="dp_acd")
        if st.button("Remember these locations", key="dp_save"):
            # The retired "wfm" key is deliberately NOT carried forward: a
            # saved path for a feed nothing reads is a trap for whoever next
            # wonders why editing it changes nothing.
            save_data_paths({"mapping": p_map.strip(), "acd": p_acd.strip()})
            st.success("Saved — these feeds now load automatically every session.")
            st.rerun()

    # 0c — Holiday closures (field finding 2026-07-16: closed days made
    # legitimate weeks look like truncated exports) ------------------------
    with st.expander("Holiday closures"):
        st.caption(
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
        _wd0, _sat0 = load_hours_pattern()
        _hc1, _hc2 = st.columns(2)
        _wd = _hc1.number_input("Weekday open hours", 0.0, 24.0, float(_wd0), 0.5,
                                key="holidays_wd",
                                help="A normal Mon-Fri day (07:00-19:00 = 12). "
                                     "What a weekday closure costs.")
        _sat = _hc2.number_input("Saturday open hours", 0.0, 24.0, float(_sat0), 0.5,
                                 key="holidays_sat",
                                 help="A normal Saturday (09:00-13:00 = 4). A queue "
                                      "whose Open hours/week has no Saturday in it "
                                      "loses nothing to a Saturday closure.")
        _txt = st.text_area("Closure dates",
                            value=_format_closure_lines(load_closures()),
                            key="holidays_txt", height=140,
                            label_visibility="collapsed",
                            placeholder="2026-11-26\n2026-12-24 7\n2026-12-25")
        if st.button("Save holiday closures", key="holidays_save"):
            good, bad = _parse_closure_lines(_txt)
            if bad:
                st.error("Not `YYYY-MM-DD` or `YYYY-MM-DD hours-open` (0-24): "
                         + ", ".join(bad[:5]) + ("…" if len(bad) > 5 else "")
                         + " — nothing saved.")
            else:
                st.session_state["closures"] = good
                st.session_state["hours_pattern"] = (float(_wd), float(_sat))
                try:
                    collab._atomic_write(
                        _holidays_path(),
                        json.dumps({
                            "closures": [d if h <= 0 else {"date": d, "open_hours": h}
                                         for d, h in sorted(good.items())],
                            "weekday_hours": float(_wd),
                            "saturday_hours": float(_sat),
                        }, indent=2))
                    _npart = sum(1 for h in good.values() if h > 0)
                    st.success(f"Saved {len(good)} closure(s)"
                               + (f" ({_npart} partial day(s))" if _npart else "")
                               + " — applied everywhere immediately.")
                except OSError as exc:
                    st.warning("Applied this session, but couldn't save to "
                               f"the share ({exc.__class__.__name__}) — will "
                               "retry when it's back.")

    # 0b — Column mapping (vendor-agnostic ingestion) ----------------------
    def _render_column_mapper(m_files, s_files):
        """Map any vendor's headers onto the app's canonical fields. Ships
        empty: the current ACD export resolves by name or alias with no
        mapping at all. Needed when a system's headers differ (e.g. a NICE IEX
        export). Renders BEFORE the feeds load, so a file whose headers don't
        match can still be fixed from here — being locked out of the mapper by
        the very file it maps was a real bug (2026-07-13)."""
        fmaps = load_field_maps()
        feeds = [("mapping", "Skill-mapping file (split/queue → LOB)", m_files),
                 ("acd", "ACD / actuals feed", s_files)]
        broken = []
        for feed, _, files in feeds:
            if not files:
                continue
            hdrs = sx.peek_headers(files)
            if not hdrs:
                continue
            probe = pd.DataFrame(columns=hdrs)
            _, _, missing, _ = sx.resolve_columns(probe, feed, fmaps.get(feed))
            if missing:
                broken.append((feed, missing))
        if broken:
            st.error("Unmapped required field(s): "
                     + " · ".join(f"**{f}** → "
                                  + ", ".join(sx.field_label(x) for x in m)
                                  for f, m in broken)
                     + ". Open Column mapping below and point them at this "
                       "file's columns.")
        with st.expander("Column mapping — use any system's export",
                         expanded=bool(broken)):
            st.caption(
                "The app works in canonical field names. Any export (ACD, "
                "NICE IEX, a hand-built CSV) works once its columns are mapped "
                "here — **map once, remembered for the team** (`field_maps.json`). "
                "Blank = auto-detect by name/alias, which is why the current "
                "exports need no mapping. Extra columns are always ignored.")
            new_maps = dict(fmaps)
            for feed, label, files in feeds:
                st.markdown(f"**{label}**")
                if not files:
                    st.caption("_No file loaded for this feed yet._")
                    continue
                hdrs = sx.peek_headers(files)
                probe = pd.DataFrame(columns=hdrs)
                _, resolved, missing, auto = sx.resolve_columns(
                    probe, feed, fmaps.get(feed))
                saved = dict(fmaps.get(feed) or {})
                rows = []
                label_to_canon = {}
                for canon, required, _al in sx.FIELDS[feed]:
                    cur = saved.get(canon) or resolved.get(canon) or ""
                    how = ("saved" if saved.get(canon) else
                           "auto" if canon in resolved else
                           ("MISSING" if required else "—"))
                    # Plain-English field names (user 2026-07-15) — planners
                    # shouldn't decode vendor-column jargon like Forecasted_CV.
                    label_to_canon[sx.field_label(canon)] = canon
                    rows.append({"Field": sx.field_label(canon),
                                 "Required": "yes" if required else "no",
                                 "Source column": cur, "Status": how})
                ed = st.data_editor(
                    pd.DataFrame(rows), hide_index=True, width="stretch",
                    disabled=["Field", "Required", "Status"],
                    key=f"fieldmap_{feed}",
                    column_config={"Source column": st.column_config.SelectboxColumn(
                        options=[""] + hdrs,
                        help="Pick the column in YOUR export that carries this "
                             "field. Leave blank to auto-detect.")})
                new_maps[feed] = {label_to_canon[r["Field"]]: r["Source column"]
                                  for _, r in ed.iterrows() if r["Source column"]}
            if st.button("Save column mapping", key="fieldmap_save"):
                save_field_maps(new_maps)
                st.success("Saved — this export's layout is now remembered.")
                st.rerun()

    # 1 — Skill mapping (the join table the feed depends on) ---------------
    st.subheader("1 · Skill mapping")
    map_up = st.file_uploader("Skill_Mapping.csv", type="csv", key="map_upl")
    map_cfg = resolve_data_path("mapping", saved)
    _render_column_mapper(
        [map_up] if map_up else map_cfg,
        [s for s in ([_up for _up in (st.session_state.get("s_upl") or [])]
                     or resolve_data_path("acd", saved)) if s is not None])
    if map_up is None and saved.get("mapping") and not map_cfg:
        st.warning(f"Remembered mapping location matches no file — share offline or "
                   f"path moved? `{saved['mapping']}`")
    map_src = map_up or (map_cfg[0] if map_cfg else None) or _autoload("Skill_Mapping.csv")
    if map_src is None:
        st.info("Upload Skill_Mapping.csv (columns: Skill_ID, Line_of_Business, Queue_Name).")
        return
    if map_up is None:
        st.caption(f"Loaded from remembered location: **{map_cfg[0]}**" if map_cfg
                   else "Auto-loaded **Skill_Mapping.csv** from the app folder.")
    if map_up is None:
        _msig = _files_sig([map_src])
        mapping, rep = _cached_mapping(
            _msig, json.dumps(load_field_maps().get("mapping") or {}))
    else:
        _msig = None                       # uploads bypass the cache entirely
        mapping, rep = sx.load_mapping(map_src, load_field_maps().get("mapping"))
    _show_report(rep)
    if not rep.ok:
        return
    st.write("**Lines of business:** " + ", ".join(mapping.lobs))

    # 2 — Load the interval feed ------------------------------------------
    st.subheader("2 · Load feed")
    s_up = st.file_uploader("ACD split export(s)", type="csv",
                            accept_multiple_files=True, key="s_upl")
    s_cfg = resolve_data_path("acd", saved)
    if not s_up and saved.get("acd") and not s_cfg:
        st.warning(f"Remembered ACD location matches no file: `{saved['acd']}`")
    s_src = list(s_up) if s_up else (s_cfg or ([_autoload("split.csv")]
                                               if _autoload("split.csv") else []))
    if not s_up and s_src:
        st.caption(f"Loaded **{len(s_cfg)}** ACD file(s) from remembered location."
                   if s_cfg else "Auto-loaded **split.csv**.")
    if not s_src:
        st.info("Upload an ACD export to continue.")
        return

    # Gross-up assumptions come from matching model LOBs (else module defaults).
    assume = {lob: d["assumptions"] for lob, d in st.session_state.lobs.items()}

    fmaps = load_field_maps()
    sw = None
    if s_up or _msig is None:              # uploads bypass the cache
        sdf, r = _load_split_safe(s_src, mapping, fmaps.get("acd"))
    else:
        sdf, r, _secs, _mb = _cached_feed_raw(
            "acd", _files_sig(s_src), _msig,
            json.dumps(fmaps.get("acd") or {}), mapping,
            json.dumps(fmaps.get("mapping") or {}))
        st.caption(f"{_mb:.0f} MB parsed in {_secs:.1f}s — cached until "
                   "the file changes.")
    _show_report(r)
    _sraw = sdf                            # pre-toggle, for refresh_acd_rollup
    if r.ok:
        # Guarded like the loader (audit 2026-10-14): a failure in the toggles
        # or the rollup must not take down the page that fixes a bad file —
        # everything above (locations, closures, column mapping) still renders.
        try:
            sdf = apply_acd_toggles(sdf)
            if sdf.empty:
                st.warning("All ACD splits are excluded by the Shrinkage page "
                           "mapping — nothing to roll up.")
            sw = sx.split_weekly(sdf, assume) if not sdf.empty else None
            st.caption("ACD numbers here honor the split include/exclude and AUX "
                       "shrink toggles from the Shrinkage page — one shrinkage "
                       "truth everywhere.")
        except Exception as e:              # noqa: BLE001 — see above
            sw = None
            st.error(f"The ACD export loaded but could not be rolled up into weeks "
                     f"({type(e).__name__}: {str(e)[:200]}). Check the file and its "
                     "column mapping above.")

    # Persist so the Capacity Plan chart can overlay these benchmarks.
    st.session_state["acd_weekly"] = sw
    if sw is not None:
        _remember_acd_raw(_sraw)

    # 3 — Combined benchmark ---------------------------------------------
    st.subheader("3 · Plan vs. actuals")
    # ONE feed now, so no merge — and with it the whole duplicate-week bug
    # class disappears structurally rather than by careful joining: one feed
    # means one coverage figure means one row per LOB+week. The old code
    # outer-joined the WFM and ACD rollups and had to reconcile two
    # independently-computed "Days Covered" (field report 2026-07-30, where a
    # 6-day and a 5-day export split one week onto two lines).
    comb = sw
    if comb is None or comb.empty:
        st.warning("No rows to show after mapping.")
        return

    _norm = comb.groupby("LOB")["Days Covered"].transform(
        lambda x: x.mode().max())   # each queue's normal operating days/week
    _norm = _norm - _holiday_allowance(comb["Week"])   # closures aren't partial
    if (comb["Days Covered"] < _norm).any():
        st.warning(
            "⚠️ Some weeks are **truncated** — fewer days than that queue normally "
            "operates (see *Days Covered*; a 5-day queue's complete week is 5). "
            "Totals for those weeks reflect only the days present.")

    # The FTE-requirement benchmark picker went with the WFM feed: both of
    # its options were built on that forecast (its interval Required_FTE, or
    # the plan's workload math applied to its forecast volume). What remains
    # is the comparison that was always the honest one — the plan's OWN
    # requirement against measured staffing.
    # Compared in FTE AVAILABLE TO TAKE CALLS (this table only — the chart
    # moved to the plan's own FTE on 2026-11-12, see demand_supply_fte):
    # the ACD's staffed time is logged-in time, the plan's Required FTE is
    # payroll heads, so a raw comparison read "short" by the out-of-office
    # share every week.
    plan_req = {}
    for _lob, _d in st.session_state.lobs.items():
        _pf = compute_plan(_d)
        _av = 1 - _weekly_assumption(_d["demand"], "Shrinkage %",
                                     _d["assumptions"].get("shrinkage_pct", 32.0),
                                     len(_pf)) / 100
        plan_req[_lob] = dict(zip(_pf["Week"], _pf["Required FTE"].to_numpy(dtype=float) * _av))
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
    st.dataframe(show.style.format(fmt, na_rep="—"), hide_index=True, width="stretch")
    st.caption("Compared in FTE available to take calls. **Actual Staffed FTE** is "
               "logged-in time ÷ paid hours; **Staffed available** takes the AUX "
               "share out of it (measured). **Required available** is the plan's "
               "Required FTE × (1 − that week's shrinkage) — payroll heads turned "
               "into heads on the phones. Net = available actual − available "
               "required. Weeks outside the plan horizon show a dash.")
    if "Required available (plan)" in comb.columns:
        chart = comb.groupby("LOB")[["Required available (plan)",
                                     "Staffed available (actual)"]] \
            .sum(min_count=1)   # all-missing stays a gap, never a 0-height bar
        st.bar_chart(chart)

    # 4 — Calibrate the model --------------------------------------------
    st.subheader("4 · Calibrate the model from measured data")
    agg = {}
    if "Actual AHT (sec)" in comb:
        agg["Measured AHT (sec)"] = ("Actual AHT (sec)", "mean")
    if "In-Office Shrink %" in comb:
        agg["Measured In-Office Shrink %"] = ("In-Office Shrink %", "mean")
    meas = comb.groupby("LOB").agg(**agg).round(1) if agg else pd.DataFrame()

    # Both buttons below change the PLAN, so they follow read-only like every
    # other plan input (audit 2026-10-14 #16).
    _ro = not st.session_state.get("editable", False)
    missing = [l for l in mapping.lobs if l not in st.session_state.lobs]
    if missing:
        st.caption(f"These mapped LOBs aren't in the model yet: {', '.join(missing)}")
        if st.button(f"Create {len(missing)} model LOB(s) from mapping", disabled=_ro):
            for l in missing:
                aht = 400.0
                if not meas.empty and "Measured AHT (sec)" in meas and l in meas.index \
                        and pd.notna(meas.loc[l, "Measured AHT (sec)"]):
                    aht = float(meas.loc[l, "Measured AHT (sec)"])
                st.session_state.lobs[l] = make_blank_lob(st.session_state.n_weeks, aht)
            st.success(f"Created {len(missing)} LOB(s). Enter Members & CPM on the "
                       "Capacity Plan page.")
            st.rerun()

    if not meas.empty:
        st.dataframe(meas, width="stretch")
        st.caption(
            "In-office shrink is AUX ÷ staffed time — it excludes out-of-office "
            "(PTO, absence). Layer OOO on top before trusting it as total shrinkage.")
        in_model = [l for l in meas.index if l in st.session_state.lobs]
        if in_model and st.button("Apply measured AHT & shrinkage to matching model LOBs",
                                  disabled=_ro):
            applied = []
            for lob in in_model:
                a = st.session_state.lobs[lob]
                if "Measured AHT (sec)" in meas and pd.notna(meas.loc[lob, "Measured AHT (sec)"]):
                    # float, never int: a whole-number column turns the grid
                    # into an integer editor that rejects decimals.
                    a["demand"]["AHT (sec)"] = float(round(float(
                        meas.loc[lob, "Measured AHT (sec)"])))
                if "Measured In-Office Shrink %" in meas and pd.notna(
                        meas.loc[lob, "Measured In-Office Shrink %"]):
                    a["assumptions"]["shrinkage_pct"] = round(
                        float(meas.loc[lob, "Measured In-Office Shrink %"]), 1)
                applied.append(lob)
            # The measured figure is IN-OFFICE shrink only, so it lands as the
            # seed (used for blank weeks), never over the weekly cells — writing
            # it there would drop out-of-office time and understate Required.
            st.success(f"Applied measured AHT to every week, and in-office "
                       f"shrinkage as the shrinkage seed (blank weeks only), for: "
                       f"{', '.join(applied)}.")
            st.rerun()


def render_team_status() -> tuple[bool, str]:
    """Sidebar: show the active plan + who holds edit control, and the
    take-control / take-over / sandbox buttons. Returns (editable, mode) where
    mode is 'editor' | 'sandbox' | 'viewer'."""
    user = st.session_state.user
    st.caption(f"{user}")

    # --- which plan year am I working in? -----------------------------
    # Only a control when there is a choice; a one-year team gets a caption
    # instead of a dropdown that does nothing. Seeding `year_pick` BEFORE the
    # widget instantiates is the allowed pattern (same as `_nav_goto` staging
    # `nav_page`); passing a written-back value as `index=` is what causes the
    # two-clicks bug, so it is never passed.
    _years = _available_years()
    if len(_years) > 1:
        # plan_year changes from BOTH directions and the two must not fight:
        # the planner picks it here, but `roll_over_plan` sets it to yr+1 and
        # `_apply_payload` takes it from any snapshot or resumed draft. Guarding
        # only on "value not in the list" let the widget's stale value win, so
        # rolling into 2027 was yanked straight back to 2026 on the next run.
        # Remembering the plan_year we last rendered with separates the cases:
        # if it moved underneath us, follow it; otherwise the widget is truth.
        #
        # ...unless the widget has NO state to be truth with (2026-09-09,
        # "membership numbers are not holding to the respective year"). The
        # draft banner's Resume/Discard sit ABOVE this selector and st.rerun()
        # before it renders; Streamlit drops the state of a keyed widget that
        # did not render in a run, so the selector came back at its FIRST
        # option — 2026 — and the app faithfully switched the whole plan back
        # (year, frames, membership) under the planner's feet. plan_year had
        # not moved, so the guard above never fired. A missing key means the
        # widget was wiped, never that the planner chose the first year.
        if (st.session_state.get("_year_seen") != _plan_year()
                or "year_pick" not in st.session_state):
            st.session_state["year_pick"] = _plan_year()
            st.session_state["_year_seen"] = _plan_year()
        _picked = st.selectbox("Plan year", _years, key="year_pick",
                               format_func=str,
                               help="Each year is its own plan with its own "
                                    "published versions and its own edit lock — "
                                    "editing one never locks the other.")
        if int(_picked) != _plan_year():
            _switch_year(int(_picked))
    else:
        st.caption(f"Plan year **{_plan_year()}**")

    year = _plan_year()
    # Edit control belongs to ONE year, so remembering "I was the editor" has
    # to as well — a single flag fired a spurious takeover warning the moment
    # you switched years.
    _we_key = f"was_editor_{year}"
    lock = collab.read_lock(SCENARIO_DIR, year)
    act = collab.read_active(SCENARIO_DIR, year)
    # both spellings: edit.lock.corrupt-* (pre-per-year) and edit-<year>.lock.corrupt-*
    _corrupt = sorted(n for n in collab.list_names(SCENARIO_DIR)
                      if n.startswith("edit") and ".lock.corrupt-" in n)
    if _corrupt:
        st.caption(f"⚠️ A corrupted lock file was set aside as "
                   f"`{_corrupt[-1]}` (crash/share hiccup mid-write). "
                   "Editing works normally; delete the file after a look.")
    # Ownership is SESSION-level (user + acquisition token, audit 2026-07-14):
    # user alone let two tabs of the same Windows login both edit silently.
    tok = st.session_state.get(f"lock_token_{year}")
    i_edit = collab.owns_lock(lock, user, tok)

    # Holding two years at once is ALLOWED — they are different plans, so it is
    # not a write conflict — but it is not free: everyone else is read-only on
    # every year you hold. Not forbidden, made visible; the same reasoning as
    # every other warning here (an honest notice beats a silent guess, and
    # auto-releasing a year just because you glanced at another would be a
    # surprise that costs someone their edit rights mid-thought).
    _also = [y for y in _years if y != year and collab.owns_lock(
        collab.read_lock(SCENARIO_DIR, y), user,
        st.session_state.get(f"lock_token_{y}"))]
    if _also:
        st.caption("You also hold edit control of "
                   + ", ".join(str(y) for y in _also)
                   + " — switch there and release it if someone else needs "
                     "that year.")

    # We thought we were editing but the lock moved → someone took over.
    if st.session_state.get(_we_key) and not i_edit and not st.session_state.sandbox:
        st.warning(
            f"⚠️ Edit control for **{year}** was taken over by "
            f"**{lock.get('user') if lock else '—'}**. "
            "Your unsaved changes are still in this session — switch to Sandbox and "
            "save them as a personal what-if to keep them.")
        st.session_state[_we_key] = False

    st.markdown(f"**{year} plan:** "
                + (f"v{act['version']} · {act['name']}" if act else "_none published yet_"))
    if act:
        st.caption(f"by {act['author']} · {_when(act['published_at'])}"
                   + (f" · {act['note']}" if act.get("note") else ""))

    # Drift: a newer version was published than the one we're viewing.
    lv = st.session_state.get("loaded_version")
    if act and lv is not None and act["version"] > lv and not st.session_state.sandbox and not i_edit:
        st.info(f"The {year} plan advanced to v{act['version']} (you're on v{lv}).")
        if st.button("Reload active plan", width="stretch", key="reload_active"):
            _stage_replace("reload", reason=f"reloading {year} v{act['version']}")

    if st.button("Check for updates", width="stretch", key="refresh_collab"):
        st.rerun()

    if st.session_state.get("_replace_msg"):
        st.error(st.session_state.pop("_replace_msg"))
    # A button replaced the plan while it held unpublished edits — say where
    # they went, once, in whatever mode the click landed us in.
    if st.session_state.get("_rescued_whatif"):
        st.info(f"Your unpublished changes were saved as the what-if "
                f"**“{st.session_state['_rescued_whatif']}”** (sidebar → My "
                "what-ifs) — open it in Sandbox to copy anything across.")
        st.session_state.pop("_rescued_whatif", None)

    # --- Sandbox mode -------------------------------------------------
    if st.session_state.sandbox:
        st.success("**Sandbox** — private what-if. Nothing here touches the team plan.")
        if st.button("Exit sandbox → active plan", width="stretch"):
            _stage_replace("exit_sandbox", reason="exiting sandbox")
        return True, "sandbox"

    # --- We hold edit control ----------------------------------------
    if i_edit:
        if not collab.heartbeat(SCENARIO_DIR, year, user, tok):
            st.session_state[_we_key] = False   # lost it between read & now
            st.rerun()
        st.session_state[_we_key] = True
        st.success(f"You have **edit control of {year}** "
                   f"(since {collab.lock_local_str(lock, 'acquired_at')}).")
        if st.button("Release edit control", width="stretch"):
            collab.release_lock(SCENARIO_DIR, year, user, tok)
            st.session_state.pop(f"lock_token_{year}", None)
            st.session_state[_we_key] = False
            st.rerun()
        return True, "editor"

    # --- Someone else holds it (fresh) -------------------------------
    if lock and not collab.lock_is_stale(lock):
        if lock.get("user") == user:
            st.warning(f"Your edit lock on **{year}** belongs to **another "
                       "session/tab** (or a previous run). Take control to edit "
                       "HERE — the other session becomes read-only.")
        else:
            st.warning(f"**{lock.get('user')}** is editing **{year}** "
                       f"(since {collab.lock_local_str(lock, 'acquired_at')}, "
                       f"active {max(0, int(collab.lock_age_min(lock)))}m ago). "
                       "You're read-only.")
    elif lock:
        st.caption(f"Stale lock on {year} from {lock.get('user')} — free to take.")
    else:
        st.caption(f"The {year} plan is unlocked.")

    c1, c2 = st.columns(2)
    take_label = "Take over" if (lock and not collab.lock_is_stale(lock)) else "Take control"

    # WARN BEFORE, not after (field report 2026-08-13: "I resume working on the
    # plan, take control, and my changes are gone"). Taking control when the
    # plan has ADVANCED loads the newer version — correct, or you would
    # republish over a colleague's work — but it was a surprise: the notice
    # only appeared once the edits had already been replaced, and recovery
    # meant hand-copying out of a what-if.
    #
    # Only computed in the rare state that can actually lose something: we do
    # NOT hold the lock, a newer version exists, and the session differs from
    # it. That keeps `diff_payloads` off every rerun.
    _clash = 0
    _act_pre = collab.read_active(SCENARIO_DIR, year)
    _newer = (_act_pre and lv is not None
              and _act_pre.get("version") != lv and not st.session_state.sandbox)
    if _newer:
        try:
            _snap_pre = _cached_snapshot(str(SCENARIO_DIR), _act_pre["file"])
            if _snap_pre:
                _clash = len(diff_payloads(_snap_pre, _serialize_lobs()))
        except Exception:
            _clash = 0
    _ready = True
    if _clash:
        st.warning(
            f"**Taking control will replace your unsaved work.** The plan "
            f"advanced to **v{_act_pre['version']}** "
            f"(by {_act_pre.get('author', '?')}) and your session differs from "
            f"it in **{_clash} field(s)**. Their published version wins — "
            "otherwise you would republish over it — so your edits are saved "
            "as the what-if **“before taking control”** rather than merged. "
            "To compare first, open **Sandbox** instead: nothing shared moves.")
        _ready = st.checkbox(f"Yes — load v{_act_pre['version']} and set my "
                             "edits aside", key=f"take_confirm_{year}")
    if c1.button(take_label, width="stretch", disabled=not _ready):
        ok, info = collab.acquire_lock(SCENARIO_DIR, year, user, force=True)
        st.session_state[f"lock_token_{year}"] = (info or {}).get("token")
        # Re-seed from the shared truth ONLY when it actually moved under us
        # (a colleague published while we were viewing). Reloading the version
        # we are already on is not the no-op it looks like: _apply_payload
        # overwrites every frame, so it silently discarded work held in the
        # session — the other half of the vanishing-new-hires report
        # (2026-07-31). Same-version case: keep what we have.
        _act = collab.read_active(SCENARIO_DIR, year)
        if _act and _act.get("version") != st.session_state.get("loaded_version"):
            # A colleague published while we were away, so their version wins —
            # otherwise we would republish over their work. But the session may
            # hold UNPUBLISHED edits (resumed from a draft, say), and replacing
            # every frame destroys them: the draft file is rewritten on the next
            # autosave, so they are gone from disk too. Park them as a personal
            # what-if FIRST. It costs one small file in the rare case and keeps
            # the app's promise that nothing is ever silently lost.
            try:
                _, _f = collab.save_personal(
                    SCENARIO_DIR, _serialize_lobs(),
                    f"before taking control of {year}", user)
                st.session_state["_rescued_whatif"] = f"before taking control of {year}"
            except OSError:
                pass
            _load_active_into_session()
        st.session_state[_we_key] = True
        st.rerun()
    if c2.button("Sandbox", width="stretch"):
        st.session_state.sandbox = True
        st.rerun()
    return False, "viewer"


def render_publish_panel(mode: str):
    """Sidebar: publish (editor), save personal (sandbox), version history."""
    st.divider()
    user = st.session_state.user
    if mode == "editor":
        st.subheader("Publish")
        default_name = (collab.read_active(SCENARIO_DIR, _plan_year())
                        or {}).get("name", "Current Outlook")
        name = st.text_input("Plan name", value=default_name, key="pub_name")
        # REQUIRED (manager ask 2026-08-01). The Change log computes WHAT
        # changed from the snapshots themselves; this line is the only place
        # WHY can come from, and an optional field would be blank on exactly
        # the versions anyone later needs explained.
        note = st.text_input(
            "What changed? (note) *", key="pub_note",
            help="Required — one line on WHY, e.g. 'adopted measured attrition "
                 "after the August reconciliation'. The Change log page lists "
                 "every field that moved, so this only has to carry the reason.")
        parent = st.session_state.get("loaded_version")
        c1, c2 = st.columns(2)
        for label, col, release in [("Publish", c1, False), ("Publish & release", c2, True)]:
            if col.button(label, width="stretch", key=f"pub_{label}"):
                _pl = _serialize_lobs()
                _wrong_yr = _payload_year_mismatch(_pl)
                if not (note or "").strip():
                    st.error("Add a one-line note on what changed — it is the "
                             "'why' column of the Change log, and nothing else "
                             "can supply it.")
                elif _wrong_yr is not None:
                    # Closes the creation end of the mislabel bug class for
                    # good: a payload like this is how "2026 recommendations
                    # inside the 2027 plan" happened (2026-08-25).
                    st.error(f"Refusing to publish: this plan says "
                             f"{_plan_year()} but its weeks are dated for "
                             f"{_wrong_yr}. That happens when a session was "
                             f"moved to a year without its frames — re-roll "
                             f"the year (or reload it) and try again.")
                elif not collab.holds_lock(SCENARIO_DIR, _plan_year(), user,
                                           st.session_state.get(f"lock_token_{_plan_year()}")):
                    st.error("You no longer hold edit control — can't publish.")
                else:
                    meta, _ = collab.publish(SCENARIO_DIR, _pl,
                                             name, user, parent, note)
                    st.session_state.loaded_version = meta["version"]
                    _set_safe(_pl)                   # what was published, exactly
                    if release:
                        collab.release_lock(
                            SCENARIO_DIR, _plan_year(), user,
                            st.session_state.get(f"lock_token_{_plan_year()}"))
                        st.session_state.pop(f"lock_token_{_plan_year()}", None)
                        st.session_state[f"was_editor_{_plan_year()}"] = False
                    st.success(f"Published v{meta['version']}.")
                    st.rerun()
    elif mode == "sandbox":
        st.subheader("Sandbox")
        name = st.text_input("What-if name", value="my what-if", key="sb_name")
        if st.button("Save as personal what-if", width="stretch"):
            _sv = _serialize_lobs()
            _, f = collab.save_personal(SCENARIO_DIR, _sv, name, user)
            _set_safe(_sv)
            st.success(f"Saved → {f}")

    _yr = _plan_year()
    with st.expander(f"Version history — {_yr}"):
        # Scoped to the selected year on purpose. Restore republishes, and
        # publish() takes its year from the payload — so restoring a 2027 entry
        # while you are looking at 2026 would advance the 2027 pointer. Correct,
        # but nobody would predict it from a list that mixed the years together.
        # Sandbox any year's version from its own year; the button below still
        # opens it privately without moving anything.
        log = collab.changelog(SCENARIO_DIR, _yr)
        if not log:
            st.caption(f"No {_yr} versions published yet.")
        for j in log[:15]:
            # Caption on its OWN row, buttons beneath. Three columns in the
            # sidebar left each button about a fifth of the rail, too narrow for
            # the word "Sandbox" — Streamlit then broke the label one character
            # per line, so the button rendered as a vertical column of letters.
            # The year is already in the expander title; drop it from every row.
            st.caption(f"**v{j['version']}** · {j.get('name','')}"
                       f" · {j.get('author','')} · {_when(j.get('published_at',''))}"
                       + (f" — {j['note']}" if j.get("note") else ""))
            cols = st.columns(2)
            # Keys come from the FILENAME, not the version number. `next_version`
            # is global and monotonic so numbers are unique in practice, but only
            # by convention — two files claiming one number (a hand-copied
            # snapshot, a folder merged by hand) made Streamlit raise on the
            # duplicate key and took down the WHOLE SIDEBAR, not just this panel.
            # A filename is unique by construction. Found 2026-08-02 by a check
            # that hand-wrote a snapshot and hit it accidentally.
            _k = j["_file"]
            # View/edit any version privately — e.g. revisit 2026 while the
            # team's active plan is 2027 — without touching the shared pointer.
            if cols[0].button("Sandbox", key=f"sb_open_{_k}",
                              width="stretch",
                              help="Open this version privately. Nothing shared "
                                   "changes; publish deliberately if you want it live."):
                # changelog() entries are METADATA ONLY (see collab._all_snapshots)
                # — the plan payload is fetched when the staged action runs,
                # instead of for every version on every rerun.
                _stage_replace("open_version", file=j["_file"],
                               reason=f"opening v{j['version']} in sandbox")
            if mode == "editor" and cols[1].button("Restore", width="stretch",
                                                   key=f"restore_{_k}"):
                j = collab.load_snapshot(SCENARIO_DIR, j["_file"]) or j
                payload = {k: j[k] for k in PLAN_PAYLOAD_KEYS if k in j}
                payload["plan_year"] = j.get("plan_year", DEFAULT_PLAN_YEAR)
                if payload.get("members_actual") is None:
                    # Deep copy: _payload_lobs migrates assumptions IN PLACE, and the
                    # restored payload must republish the version as it was.
                    _heal = _members_actual_from_lobs(
                        _payload_lobs(json.loads(json.dumps(payload, default=str))))
                    if _heal is not None:
                        payload["members_actual"] = [
                            None if not np.isfinite(v) else float(v) for v in _heal]
                _wrong_yr = _payload_year_mismatch(payload)
                if _wrong_yr is not None:
                    # Same gate as Publish: restoring would republish another
                    # year's numbers under this year's name (2026-08-25).
                    st.error(f"v{j['version']} says {payload['plan_year']} but "
                             f"its weeks are dated for {_wrong_yr} — restoring "
                             f"it would republish the wrong year's numbers. "
                             f"Open it in Sandbox to inspect instead.")
                else:
                    _stage_replace("restore", payload=payload,
                                   name=j.get("name", "restored"),
                                   note=f"restored from v{j['version']}",
                                   reason=f"restoring v{j['version']}")

    with st.expander("How the team plan works"):
        st.markdown(
            "- **Each plan year is its own plan** — its own published versions "
            "and its own edit lock. What you see is the latest published version "
            "of the year picked at the top of this rail.\n"
            "- So someone can build **next year** while this year stays the "
            "operating plan. Editing one year never locks the other, and "
            "publishing one never touches the other's versions.\n"
            "- Edit control is **best-effort single-writer**, per year: conflicts "
            "are detected and warned (takeovers, second tabs), not made physically "
            "impossible — publish deliberately and heed the warnings.\n"
            "- To change a year: **Take control** (so two people can't edit the "
            "same year at once), make your edits, then **Publish** — that saves a "
            "new version everyone sees.\n"
            "- You *can* hold two years at once; the rail tells you when you do. "
            "Release a year you're done with, or everyone else stays read-only "
            "on it.\n"
            "- **Sandbox** is your private copy. Experiment freely — nothing is "
            "shared unless you publish it.\n"
            "- **Version history** keeps every published version forever. Open any "
            "old one in Sandbox to look at it, or Restore it to make it the team "
            "plan again. Nothing can be lost or overwritten.\n"
            "- Your edits **auto-save as a personal draft** — if you close the "
            "browser before publishing, you'll be offered them back next time.")

    with st.expander("Branding"):
        _ident = brand.identity()
        st.caption("The wordmark in the masthead. Everyone launching from this "
                   "folder sees it.")
        _m = st.text_input("Mark (1–4 characters)", _ident["mark"],
                           max_chars=4, key="brand_mark")
        _w = st.text_input("Wordmark", _ident["word"], max_chars=40, key="brand_word")
        _s = st.text_input("Strapline", _ident["sub"], max_chars=60, key="brand_sub")
        _bc1, _bc2 = st.columns(2)
        if _bc1.button("Save branding", key="brand_save"):
            brand.save_identity(_m, _w, _s)
            st.rerun()
        if _bc2.button("Reset to default", key="brand_reset"):
            brand.reset_identity()
            # Same reason _purge_assumption_widgets() exists: these inputs are
            # keyed, so their session values survive the rerun and the boxes
            # would still show the old wordmark after the file is gone. Drop
            # the keys and let them re-seed from brand.identity().
            for _k in ("brand_mark", "brand_word", "brand_sub"):
                st.session_state.pop(_k, None)
            st.rerun()

    mine = collab.personal_snapshots(SCENARIO_DIR, user)
    if mine:
        with st.expander("My what-ifs"):
            labels = {f"{j.get('name')} · {str(j.get('published_at', ''))[:19]}": j for j in mine}
            pick = st.selectbox("Load one (opens in sandbox)", list(labels), key="load_whatif")
            if st.button("Load what-if"):
                _stage_replace("load_whatif", file=labels[pick]["_file"],
                               reason=f"loading what-if {labels[pick].get('name', '')}".strip())


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
if "user" not in st.session_state:
    st.session_state.user = collab.who()
    st.session_state.sandbox = False
    # was_editor is per-year (was_editor_<year>) — nothing to seed, the reads
    # go through .get() and a missing key is correctly "I was not editing".
if "lobs" not in st.session_state:
    if not _load_active_into_session():   # adopt the shared active plan if one exists
        init_state(52)                    # else start from the mapped-LOB default
        st.session_state.loaded_version = None
    _startup_draft_check()
# Feeds load at boot (cached parse) so the Executive View opens with actuals —
# visiting Real Data must never be a per-session prerequisite (2026-07-15).
autoload_feeds()

ALL_PAGES = ["Executive View", "Capacity Plan", "Hiring Advisor",
             "Budget", "Real Data", "ACD Shrinkage", "Change log", "Guide"]

# ---- Decommissioned pages: hidden from the product, kept in the code --------
# Phased rollout (user decision 2026-07-29): show the plan first and land the
# solver as a LATER delivery, rather than presenting everything at once.
#
# HIDE, never delete. `render_advisor_page`, `recommend_classes`,
# `shortfall_windows` and `donor_after_pull` are untouched, so reviving the page
# is emptying this set — nothing to rebuild, no migration.
#
# Hiding a page is not just dropping it from the nav. Anything that POINTS at it
# has to go too, or the app grows exactly the dead surfaces this app is careful
# not to have: Guide recipes whose "Go to" button targets a page that no longer
# exists, a checklist telling you to open it, and the four sidebar cadence
# controls that only `recommend_classes` ever reads. Each is gated below on this
# same set — grep HIDDEN_PAGES to find every one.
#
# CP_SHOW_ALL_PAGES=1 unhides everything. `hiring_cadence_check.py` drives the
# real page through the nav radio, and a hidden feature whose proof was deleted
# is a feature that rots quietly until the day you try to bring it back.
#
# Hiring Advisor REVIVED 2026-08-25 (user decision — the phased rollout
# reached its phase). The set stays as the mechanism for any future hide;
# the check that kept the page proven while hidden ran green the whole time,
# which is exactly why revival is one line.
HIDDEN_PAGES = (frozenset() if os.environ.get("CP_SHOW_ALL_PAGES")
                else frozenset())

PAGES = [p for p in ALL_PAGES if p not in HIDDEN_PAGES]

# Site masthead — wordmark, then nav, then content: traditional site order, and
# it now renders on EVERY page (it used to live inside the Executive View, so
# six of seven pages had no header at all).
#
# It READS `nav_page` and never writes it. On a rerun the key already holds the
# newly clicked page before the radio instantiates, so this is the current page,
# not last run's. Writing it here would raise StreamlitAPIException.
#
# Only facts that are settled THIS EARLY belong in the meta line. LOB count and
# horizon are set by sidebar widgets hundreds of lines further down, so they
# would render one run stale — they stay on the Executive View instead.
brand.header(st.session_state.get("nav_page", PAGES[0]),
             f"Plan year {plan_year()} · {_today():%b %d, %Y}")

# Navigation lives at the TOP OF THE MAIN BODY, styled as a site nav bar. It is
# still a radio, deliberately: the widget TYPE is what keeps `nav_page` stable
# and what the AppTest checks reach for (`at.radio`, key "nav_page"). Tabs would
# render every page's body on every rerun — the hiring solver included.
#
# Two rules this block must keep obeying:
#   * The radio owns `nav_page` as its KEY, so its identity is stable and a
#     click registers first time. Feeding a write-back value in as `index` on
#     an unkeyed radio churns the identity → the two-click bug (twice bitten).
#   * Deep links can't write a widget's key AFTER it renders, so they stage the
#     target in `_nav_goto`, applied here BEFORE instantiation.
#
# The label strings are load-bearing: PAGE_HELP, RECIPE_PAGE and every AppTest
# check match on these exact strings. Renaming a page means updating all three.
if "_nav_goto" in st.session_state:
    st.session_state["nav_page"] = st.session_state.pop("_nav_goto")
with st.container(key="ccnav"):
    page = st.radio("Page", PAGES, key="nav_page", label_visibility="collapsed",
                    horizontal=True)

with st.sidebar:
    st.title("Capacity Planner")
    st.divider()

    # Mislabeled-payload surfaces (2026-08-25): quarantines are a caption
    # (informational — nothing current was touched), a mislabeled PUBLISHED
    # version is a warning (the numbers on screen belong to another year).
    if st.session_state.get("_mislabeled_draft"):
        _mf, _mcl, _man = st.session_state["_mislabeled_draft"]
        st.caption(
            f"⚠️ A saved draft said **{_mcl}** but carried **{_man}**'s weeks — "
            f"left over from a year-switch bug fixed 2026-08-10. It was set "
            f"aside as `{_mf}` and not loaded; {_man}'s own plan is unaffected.")
    if st.session_state.get("_mislabeled_active"):
        _mv, _man2 = st.session_state["_mislabeled_active"]
        st.warning(
            f"The published **v{_mv}** for {_plan_year()} carries weeks dated "
            f"for **{_man2}** — it was published by a session hit by the "
            f"year-switch bug fixed 2026-08-10, so its numbers are {_man2}'s. "
            f"Re-roll the year (or rebuild its inputs) and publish a corrected "
            f"version; publishing now refuses mislabeled plans, so this cannot "
            f"recur.")

    if st.session_state.get("_draft_pending"):
        _d = st.session_state["_draft_pending"]
        st.warning("You have **unsaved changes** from "
                   f"{str(_d.get('saved_at', '?'))[:16].replace('T', ' ')} that were "
                   "never published.")
        _c1, _c2 = st.columns(2)
        if _c1.button("Resume them", width="stretch", key="draft_resume"):
            # Staged like the other replacements: a planner who ignored the
            # banner, took control and edited must not lose those edits to
            # the older draft (auditor, 2026-10-14).
            _stage_replace("resume", draft=_d, reason="resuming an unpublished draft")
        if _c2.button("Discard", width="stretch", key="draft_discard"):
            # Delete the file the check actually READ — which may be the
            # pre-per-year name, in which case deleting _draft_path() would
            # leave the legacy draft to be offered again on every boot.
            _dp = Path(st.session_state.get("_draft_file") or _draft_path())
            collab.async_cancel(_dp)  # a queued write must not resurrect it
            _dp.unlink(missing_ok=True)
            st.session_state["_draft_pending"] = None
            st.rerun()
        st.divider()

    # Team plan status + edit control. `editable` gates every input below.
    editable, mode = render_team_status()
    st.session_state.editable = editable
    RO = not editable
    if RO:
        st.caption("Read-only. Take control (or open a Sandbox) to edit.")
    st.divider()

    lob_names = list(st.session_state.lobs.keys())
    options = lob_names + [CONSOLIDATED]
    # Customer Support is the team's main LOB — land there by default.
    default_view = _default_lob(lob_names) if lob_names else options[0]
    # Keyed: the default index is DERIVED (largest LOB by starting HC), and an
    # unkeyed selectbox re-derives its identity from that index — editing any
    # LOB's HC would churn the widget and snap the view (the "two clicks"
    # family; introduced+caught 2026-07-16 when the default went data-driven).
    #
    # Its state is ALSO kept under a non-widget key (audit 2026-10-14 #19).
    # Take control, Release, Check for updates, Reload and Sandbox all
    # `st.rerun()` from render_team_status, ABOVE this widget, so the run ends
    # before it renders and Streamlit drops its state — the next run snapped
    # back to the default LOB, and a planner could edit the wrong line. "No
    # state" therefore means "keep what we had", never "the default".
    _kept = st.session_state.get("_lob_view_kept")
    _start = _kept if _kept in options else default_view
    view = st.selectbox("Line of Business", options,
                        index=options.index(_start), key="lob_view")
    st.session_state["_lob_view_kept"] = view

    with st.expander("Add / remove LOB"):
        new_lob = st.text_input("New LOB name", disabled=RO)
        c1, c2 = st.columns(2)
        if c1.button("Add", disabled=RO) and new_lob and new_lob not in st.session_state.lobs:
            st.session_state.lobs[new_lob] = make_blank_lob(st.session_state.n_weeks)
            st.rerun()
        if c2.button("Remove current", disabled=RO) and view in st.session_state.lobs \
                and len(lob_names) > 1:
            del st.session_state.lobs[view]
            st.rerun()

    # The planning-horizon slider was RETIRED 2026-10-14 (audit high #1; user:
    # "no one uses it"). Moving it rebuilt every LOB from blank frames with no
    # confirm, and a plan shorter than a year no longer fits the app — each
    # plan is a calendar year, rollover would carry the short length forward,
    # and sync-start, the attrition tables and the budget assume 52 weeks.
    # A plan published at another length (made with the old slider) still
    # loads at its own length; say so, since nothing here can change it now.
    if int(st.session_state.n_weeks) != WEEKS_PER_YEAR:
        st.caption(f"This plan covers {int(st.session_state.n_weeks)} weeks — it was "
                   "made with the retired horizon setting. New plans are always a "
                   f"full {WEEKS_PER_YEAR}-week year.")

    _yr = plan_year()
    st.caption(f"Plan year: **{_yr}** (Monday-anchored weeks from Jan 1)")
    with st.expander(f"Roll into {_yr + 1}"):
        st.caption(
            f"Seeds a fresh **{_yr + 1}** working plan from what's on screen: ending "
            "production HC → starting HC, year-end members → starting members, last "
            "**the demand drivers start clean** — CPM, AHT and Seasonality reset "
            "so next year's assumptions are chosen, not inherited (press *Derive "
            "from ACD actuals* to rebuild the curve from history). Supply carries: "
            "anyone on LOA at year-end stays out, supervisors and leads carry, "
            "mentors reset, and new-hire classes still in the pipeline graduate "
            f"into the new year. Published {_yr} versions stay in the changelog and "
            "remain loadable — nothing is shared until you publish the new year.")
        # CPM for the new year: flat carry, or seeded from the measured trend.
        _trends, _rows = {}, []
        for _l in st.session_state.lobs:
            _t = fit_cpm_trend(_l)
            if _t is None:
                continue
            _trends[_l] = _t
            _flat = float(pd.to_numeric(
                st.session_state.lobs[_l]["demand"]["CPM"], errors="coerce").iloc[-1] or 0)
            _proj = project_cpm(_t, st.session_state.n_weeks)
            _rows.append({
                "LOB": _l, "Weeks": _t["weeks"],
                "Trend %/yr": round(_t["pct_per_year"], 1),
                "Fit R²": round(_t["r2"], 2),
                "Flat CPM": round(_flat, 2),
                "Trend CPM (avg)": round(float(np.mean(_proj)), 2),
                "Δ volume %": (round((float(np.mean(_proj)) / _flat - 1) * 100, 1)
                               if _flat > 0 else 0.0),
            })
        _usable = {l: t for l, t in _trends.items()
                   if t["weeks"] >= CPM_TREND_MIN_WEEKS}
        _use_trend = False
        if _rows:
            st.caption("**CPM for the new year** — measured trend vs the flat carry:")
            st.dataframe(pd.DataFrame(_rows), hide_index=True, width="stretch")
            if _usable:
                _use_trend = st.checkbox(
                    f"Seed CPM from the measured trend ({len(_usable)} LOB(s) with "
                    f"≥{CPM_TREND_MIN_WEEKS} weeks) instead of carrying it flat",
                    key="roll_cpm_trend", disabled=RO,
                    help="Projects each LOB's deseasonalized CPM trend across the new "
                         "year, damped so a short-run slope can't run away. LOBs "
                         "without enough history still carry flat. Every week stays "
                         "editable afterwards.")
            else:
                st.caption(f"⚠️ No LOB has {CPM_TREND_MIN_WEEKS}+ weeks of measured CPM "
                           "yet — CPM will carry flat. (Enter **Members (actual)** and "
                           "load actual contacts to build the history.)")
        else:
            st.caption("No measured CPM yet — CPM will carry flat. Enter **Members "
                       "(actual)** on the demand grid and load the WFM feed to build "
                       "the history the trend needs.")

        # Rollover REPLACES the working plan, and since plan years became
        # separate plans, switching back to <year> loads its PUBLISHED version —
        # so anything edited but not published is reachable only through the
        # per-year draft at the next boot. Publishing first makes the year you
        # are leaving recoverable in one click, forever. (Field report
        # 2026-07-30: "rolling over made my 2026 new hires disappear" — they
        # were intact in the published version, but nothing said where.)
        _unpub = False
        try:
            _act_now = collab.read_active(SCENARIO_DIR, _yr)
            _snap_now = (_cached_snapshot(str(SCENARIO_DIR), _act_now["file"])
                         if _act_now else None)
            if _snap_now is None:
                _unpub = True
            else:
                _keys = ("n_weeks", "plan_year", "members_start", "members_end", "lobs")
                _mine = {k: v for k, v in _serialize_lobs().items() if k in _keys}
                _ref = {k: _snap_now.get(k) for k in _keys if k in _snap_now}
                _unpub = (json.dumps(_mine, sort_keys=True, default=str)
                          != json.dumps(_ref, sort_keys=True, default=str))
        except Exception:      # never let a check block the panel
            _unpub = False
        if _unpub:
            st.warning(
                f"⚠️ This {_yr} plan has changes that are **not published**. "
                f"Rolling over replaces your working plan with {_yr + 1}, and "
                f"switching back to {_yr} then loads its last *published* "
                "version — these edits would not be in it. **Publish "
                f"{_yr} first**, then roll over.")

        sure = st.checkbox(f"Replace my working plan with a seeded {_yr + 1} plan",
                           key="roll_confirm", disabled=RO)
        if st.button(f"Roll into {_yr + 1}", disabled=RO or not sure, key="roll_btn"):
            _seeds = ({l: project_cpm(t, st.session_state.n_weeks)
                       for l, t in _usable.items()} if _use_trend else None)
            roll_over_plan(_seeds)
            st.success(
                f"{_yr + 1} plan seeded"
                + (f" — CPM projected from the measured trend for "
                   f"{len(_seeds)} LOB(s)." if _seeds else " — CPM carried flat.")
                + " Set the new year-end member forecast, review, then publish.")
            # Untick: a confirm that stays ticked guards only the first use.
            st.session_state.pop("roll_confirm", None)
            st.rerun()

    # --- Sync start from the prior year (2026-09-15) ----------------------
    _py = _yr - 1
    _pstate = prior_year_end_state(_yr)
    if _pstate is not None:
        _ss, _sd = start_sync_status(_yr, st.session_state.lobs)
        with st.expander(f"Sync start from {_py}"):
            if _ss == "current":
                st.caption(f"Start counts are **in sync** with {_py} v{_sd['current_version']} "
                           f"({_pstate['name']}).")
            elif _ss == "stale":
                st.warning(f"**{_py} moved to v{_sd['current_version']}** since this plan's "
                           f"start was synced from v{_sd['recorded_version']}. Sync to "
                           f"pick up what changed — recorded departures, hires, the "
                           f"final membership.")
            else:
                st.info(f"Start counts were **never synced** from {_py}'s published plan "
                        f"(now v{_sd['current_version']}).")
            st.caption(
                f"Copies {_py}'s ending walk (last week of its *published* plan) into "
                "this year's starting FT and PT counts, its final membership (last "
                "recorded actual, else the year-end forecast) into Members — start, "
                "its final LOA level into this plan's opening weeks (up to the first "
                "week you set a different level), and re-derives the classes still in "
                "training on Dec 31. A carried class you edited here is kept as you "
                "left it, never overwritten or duplicated. Preview first:")
            _rows = start_sync_preview(_yr, st.session_state.lobs,
                                       float(st.session_state.get("members_start", 0.0) or 0.0))
            if _rows:
                st.dataframe(pd.DataFrame(_rows), hide_index=True, width="stretch")
            _sure = st.checkbox(f"Replace this plan's starting counts with {_py}'s ending walk",
                                key="sync_confirm", disabled=RO)
            if st.button(f"Sync start from {_py}", disabled=RO or not _sure, key="sync_btn"):
                _res = sync_start_from_prior_year()
                st.session_state["_sync_report"] = (
                    f"Synced {len(_res['changed'])} LOB(s) from {_py} "
                    f"v{_sd['current_version']}. Publish when you're happy with it."
                    + ((" Kept as you edited them: "
                        + ", ".join(f"{l} ({w})" for l, w in _res["kept"]) + ".")
                       if _res["kept"] else ""))
                st.session_state.pop("sync_confirm", None)    # guard every use
                st.rerun()
            if st.session_state.get("_sync_report"):
                st.success(st.session_state.pop("_sync_report"))

    st.subheader("Membership (all LOBs)")
    st.caption("One org-wide member base — spreads linearly from start (actual) to "
               "year-end (forecast). Each LOB applies its own CPM to it.")
    st.session_state.members_start = st.number_input(
        "Members — start (actual)", 0.0, 50_000_000.0,
        float(st.session_state.get("members_start", 0.0) or 0.0), 1000.0, disabled=RO,
        key="as_members_start")
    st.session_state.members_end = st.number_input(
        "Members — year-end (forecast)", 0.0, 50_000_000.0,
        float(st.session_state.get("members_end", 0.0) or 0.0), 1000.0, disabled=RO,
        key="as_members_end")

    if view != CONSOLIDATED:
        a = st.session_state.lobs[view]["assumptions"]
        # Assumptions live in a popover so the rail stays short. The body
        # still executes every rerun (verified), so widget identity and the
        # as_*_{view} keys behave exactly as they did inline — which is what
        # keeps _purge_assumption_widgets() and the AppTest checks working.
        with st.popover(f"Assumptions — {view}", width="stretch"):
            a["starting_hc"] = st.number_input(
                "Starting HC — full-time", 0.0, 2000.0,
                float(a["starting_hc"] or 0.0), 1.0, disabled=RO,
                key=f"as_hc_{view}",
                help="Full-time production agents on the line at week 1, in "
                     "PEOPLE. Attrition, transfers and graduating classes all "
                     "walk THIS number.")
            a["starting_hc_pt"] = st.number_input(
                "Starting HC — part-time", 0.0, 2000.0,
                float(a.get("starting_hc_pt", 0.0) or 0.0), 1.0, disabled=RO,
                key=f"as_hcpt_{view}",
                help="Part-time production agents at week 1, in PEOPLE — a "
                     "typed count, not a percentage. Walks on its own line: the "
                     "part-time attrition rate below, **PT Attrition (actual)** "
                     "and **PT Hires +/-** on the roster grid move it week by "
                     "week. Each head contributes part-time hours ÷ paid hours "
                     "of an FTE to Staffed. LOA and Mentors come out of the "
                     "full-time line, not this one.")
            if float(a.get("starting_hc_pt", 0.0) or 0.0) > 0:
                st.caption(f"Total starting HC: "
                           f"{float(a['starting_hc'] or 0) + float(a['starting_hc_pt'] or 0):,.0f} people")
            a["annual_attrition_pct"] = st.number_input(
                "Annual attrition %", 0.0, 100.0, float(a["annual_attrition_pct"]), 0.5,
                disabled=RO, key=f"as_attr_{view}",
                help="Planned tenured-agent attrition, applied as a smooth weekly drip "
                     "(rate ÷ 52 of current headcount). Weeks with a filled "
                     "**Attrition (actual)** cell in the roster grid use that number "
                     "instead. The readout below annualizes what you actually entered "
                     "— use it to check this assumption against reality.")
            _meas = measured_attrition_pct(st.session_state.lobs[view])
            if _meas is None:
                st.caption("No actual attrition entered yet (roster grid → "
                           "*Attrition (actual)*).")
            else:
                _pct, _wks = _meas
                _enough = _wks >= ATTR_MIN_WEEKS
                _delta = _pct - float(a["annual_attrition_pct"])
                st.caption(f"Actual, annualized from **{_wks}** week(s): "
                           f"**{_pct:.1f}%** · {_delta:+.1f} pts vs assumption"
                           + ("" if _enough else
                              f" — ⚠️ too few weeks to trust "
                              f"(≥{ATTR_MIN_WEEKS} recommended; a single bad week "
                              f"annualizes absurdly)"))
                if st.button("Adopt measured attrition", disabled=RO or not _enough,
                             key=f"adopt_attr_{view}",
                             help=f"Set the assumption to the annualized rate from your "
                                  f"entered weeks. Enabled at {ATTR_MIN_WEEKS}+ weeks of "
                                  f"actuals."):
                    a["annual_attrition_pct"] = round(float(_pct), 1)
                    st.session_state.pop(f"as_attr_{view}", None)   # let the widget re-seed
                    st.rerun()
            # Part-time has its own walk (2026-09-04). Default 0 keeps the
            # 08-13 finding ("part-time barely ever has any attrition") as the
            # starting assumption without hard-wiring it; recorded PT
            # departures go in the roster's PT Attrition (actual) column.
            a["annual_attrition_pct_pt"] = st.number_input(
                "Annual attrition % — part-time", 0.0, 100.0,
                float(a.get("annual_attrition_pct_pt", 0.0) or 0.0), 0.5,
                disabled=RO, key=f"as_attrpt_{view}",
                help="Applied to the part-time count only (rate ÷ 52 per week). "
                     "0 = the part-time line only moves when you record a "
                     "departure in **PT Attrition (actual)** or an add in "
                     "**PT Hires +/-** on the roster grid.")
            _meas_pt = measured_attrition_pct(st.session_state.lobs[view], line="pt")
            if _meas_pt is not None:
                _ppct, _pwks = _meas_pt
                _penough = _pwks >= ATTR_MIN_WEEKS
                st.caption(f"Part-time actual, annualized from **{_pwks}** week(s): "
                           f"**{_ppct:.1f}%** · "
                           f"{_ppct - float(a.get('annual_attrition_pct_pt', 0.0) or 0.0):+.1f} "
                           f"pts vs assumption"
                           + ("" if _penough else
                              f" — ⚠️ too few weeks to trust (≥{ATTR_MIN_WEEKS})"))
                if st.button("Adopt measured part-time attrition",
                             disabled=RO or not _penough, key=f"adopt_attrpt_{view}"):
                    a["annual_attrition_pct_pt"] = round(float(_ppct), 1)
                    st.session_state.pop(f"as_attrpt_{view}", None)
                    st.rerun()
            # Shrinkage moved to a WEEKLY column (2026-08-11) because the team
            # trends it: "we keep the previous weeks with the old numbers and
            # update future weeks with the new numbers". Leaving the old
            # number_input here would have been worse than removing it — the
            # engine reads the column, so the control would have looked live
            # and silently done nothing. A readout instead, pointing at the
            # grid, which is also where CPM and AHT have always lived.
            _shr_now = pd.to_numeric(
                st.session_state.lobs[view]["demand"].get("Shrinkage %"),
                errors="coerce") if view in st.session_state.lobs else None
            if _shr_now is not None and _shr_now.notna().any():
                _lo, _hi = float(_shr_now.min()), float(_shr_now.max())
                st.caption(
                    f"**Shrinkage** {_lo:.4g}%" + (f"–{_hi:.4g}%" if _hi - _lo > 0.005
                                                   else "")
                    + " — per week, in the demand grid. Type it on the week it "
                      "changes and it carries forward. Out-of-office (PTO, sick, "
                      "LOA) **plus** in-office (breaks, meetings, coaching); the "
                      "Shrinkage page measures the in-office half from AUX data.")
            basis = st.selectbox(
                "Required FTE basis",
                ["Workload (volume × AHT ÷ occupancy)", "Erlang C (service-level staffing)"],
                index=1 if a.get("req_basis", "workload") == "erlang" else 0, disabled=RO,
                key=f"as_basis_{view}",
                help="Workload = FTE to handle the volume at target occupancy. Erlang C = "
                     "FTE to hit the SL target within the threshold — adds the queueing "
                     "buffer thin queues need; converges to workload at scale. Occupancy "
                     "acts as a cap on Erlang staffing, not a divisor.")
            a["req_basis"] = "erlang" if basis.startswith("Erlang") else "workload"
            if a["req_basis"] == "erlang":
                a["sl_target_pct"] = st.number_input(
                    "SL target %", 50.0, 100.0, float(a.get("sl_target_pct", 80.0)), 1.0,
                    disabled=RO, key=f"as_slt_{view}")
                a["sl_threshold_sec"] = st.number_input(
                    "SL threshold (sec)", 5.0, 600.0, float(a.get("sl_threshold_sec", 40.0)),
                    5.0, disabled=RO, key=f"as_sls_{view}")
            # Every basis, not just Erlang (2026-09-08): holiday closures cost
            # this LOB the share of ITS open week that the closed day was, so
            # the closure math needs the number on every line.
            a["open_hrs_week"] = st.number_input(
                "Open hours / week", 1.0, 168.0, float(a.get("open_hrs_week", 60.0)),
                1.0, disabled=RO, key=f"as_open_{view}",
                help="Hours this queue is open in a normal week — 64 for a Mon-Fri "
                     "12h + Saturday 4h line, 60 for Mon-Fri only. Holiday closures "
                     "take a closed day's hours out of this (the plan's 'Closure "
                     "Discount' row); on the Erlang basis it also spreads weekly "
                     "volume into an hourly arrival rate.")
            a["occupancy_pct"] = st.number_input(
                "Target occupancy %", 50.0, 100.0, float(a["occupancy_pct"]), 0.5,
                disabled=RO, key=f"as_occ_{view}",
                help="How busy a seated agent should be — the share of seated time "
                     "actually handling contacts. The rest is the idle time a queue "
                     "needs to answer promptly. On the **workload** basis it divides "
                     "(85% → 15% more FTE than pure handling time). On the **Erlang** "
                     "basis it is only a CAP — Erlang already prices the idle time the "
                     "service level demands. Thin queues genuinely cannot run hot: "
                     "~70% at target is normal for a small skill.")
            a["paid_hours_per_week"] = st.number_input(
                "Paid hrs / FTE / week", 20.0, 60.0, float(a["paid_hours_per_week"]),
                0.5, disabled=RO, key=f"as_paid_{view}",
                help="Contracted hours one full-time equivalent is paid for (40 = "
                     "standard). The denominator that turns required *hours* into "
                     "required *people*. Lower it only if this LOB's staff genuinely "
                     "work shorter weeks — it is not a place to model part-timers "
                     "(use Full-time %) or absence (use Shrinkage %).")
            a["workload_margin_pct"] = st.number_input(
                "Workload margin %", 0.0, 30.0, float(a["workload_margin_pct"]), 0.5,
                disabled=RO, key=f"as_margin_{view}",
                help="**A deliberate cushion on demand.** Inflates the forecast volume "
                     "before staffing is computed: at 5%, a 10,000-contact week is "
                     "staffed as 10,500 — so Required FTE rises ~5%.\n\n"
                     "**Use it for the work the model can't see:**\n"
                     "• forecast error in the bad direction (you'd rather carry a small "
                     "buffer than be short half the time)\n"
                     "• work that isn't in the contact count — callbacks, outbound "
                     "follow-ups, escalations\n"
                     "• intra-week spikes a weekly average hides (a brutal Monday eats "
                     "more capacity than the weekly mean implies)\n\n"
                     "**Set it to 0 when:** you are reproducing another model's numbers for a "
                     "like-for-like parity check, or "
                     "when the LOB is on the **Erlang** basis and already beating its "
                     "SL target — Erlang buys its own buffer, so margin on top is "
                     "double-insurance.\n\n"
                     "⚠️ It stacks with Shrinkage and Occupancy multiplicatively. At "
                     "32% shrink / 85% occ / 5% margin, one hour of contact work costs "
                     "~1.82 paid hours. Don't also pad AHT or the forecast by hand — "
                     "that's the same fear, priced three times.")
            a["lab_productivity_pct"] = st.number_input(
                "Coaching-lab productivity %", 0.0, 100.0,
                float(a.get("lab_productivity_pct", 50.0)), 5.0, disabled=RO,
                key=f"as_lab_{view}",
                help="What a new hire in the coaching lab delivers against a "
                     "full agent while they are still nesting. Applied to the "
                     "weekly **NH Lab HC** column on the roster grid. They add "
                     "to Staffed FTE and Overall HC, but NOT to Production HC "
                     "— their class adds them there on its graduation week, "
                     "and counting them twice is the trap this avoids.")
            a["pt_hours_per_week"] = st.number_input(
                "Part-time hours/week", 0.0, 80.0,
                float(a.get("pt_hours_per_week",
                            a.get("paid_hours_per_week", 40.0))), 0.5,
                disabled=RO, key=f"as_pthrs_{view}",
                help="What a part-time agent is paid for in an average week. "
                     "Applied to the **Starting HC — part-time** count: each "
                     "part-timer contributes this ÷ paid hours of an FTE to "
                     "Staffed FTE, Net FTE and Volume Capacity (the gap shows "
                     "as the plan's 'PT Discount' row). Set it EQUAL to paid "
                     "hours/week and part-timers count as whole FTE. "
                     "Production HC stays in PEOPLE either way.")
            a["members_own"] = st.checkbox(
                "Own membership base", value=bool(a.get("members_own")),
                disabled=RO, key=f"as_mown_{view}",
                help="ON: this line's demand runs on ITS OWN membership count "
                     "(e.g. business members), entered below — the org-wide "
                     "Members series no longer applies to it, and its weekly "
                     "**Members (actual)** entries stay its own instead of "
                     "being mirrored org-wide. Measured CPM divides by this "
                     "base too. OFF: the org-wide membership drives this "
                     "line, like every other.")
            if a.get("members_own"):
                a["members_start_own"] = st.number_input(
                    "Members — start (own base)", 0.0, 50_000_000.0,
                    float(a.get("members_start_own", 0.0) or 0.0), 100.0,
                    disabled=RO, key=f"as_mos_{view}")
                a["members_end_own"] = st.number_input(
                    "Members — year-end forecast (own base)", 0.0,
                    50_000_000.0,
                    float(a.get("members_end_own", 0.0) or 0.0), 100.0,
                    disabled=RO, key=f"as_moe_{view}")
            a["ramp_weeks"] = st.number_input(
                "NH ramp — weeks to full productivity", 0, 26,
                int(a.get("ramp_weeks", 0) or 0), 1, disabled=RO, key=f"as_rampw_{view}",
                help="0 = off (grads land at 100%). Grads still count as headcount; "
                     "their Staffed-FTE contribution climbs linearly from the starting "
                     "productivity to 100% over this many production weeks. The gap "
                     "shows as the plan's 'Ramp Discount' row.")
            if int(a["ramp_weeks"]) > 0:
                a["ramp_start_pct"] = st.number_input(
                    "NH ramp — starting productivity %", 10.0, 100.0,
                    float(a.get("ramp_start_pct", 60.0)), 5.0, disabled=RO,
                    key=f"as_ramps_{view}")
            a["transfer_ramp_weeks"] = st.number_input(
                "Transfer ramp — weeks (interims in)", 0, 12,
                int(a.get("transfer_ramp_weeks", 2) or 0), 1, disabled=RO,
                key=f"as_trampw_{view}",
                help="Agents transferring IN to this LOB (e.g. an MS interim on a "
                     "specialty line) ramp briefly. Returning agents (an inflow that "
                     "reverses this LOB's earlier outflow) come home at full weight. "
                     "0 = off.")
            if int(a["transfer_ramp_weeks"]) > 0:
                a["transfer_ramp_start_pct"] = st.number_input(
                    "Transfer ramp — starting productivity %", 10.0, 100.0,
                    float(a.get("transfer_ramp_start_pct", 75.0)), 5.0, disabled=RO,
                    key=f"as_tramps_{view}")
            # The four cadence controls exist ONLY for recommend_classes — nothing
            # in compute_plan reads them. With the Hiring Advisor hidden they would
            # be four knobs that visibly do nothing, which is the specific kind of
            # dead surface this app is careful not to ship. Stored values are left
            # untouched, so unhiding restores each planner's settings.
            if "Hiring Advisor" not in HIDDEN_PAGES:
                a["class_gap_weeks"] = st.number_input(
                    "Hiring cadence — min weeks between class starts", 0, 13,
                    int(a.get("class_gap_weeks", 4) or 0), 1, disabled=RO,
                    key=f"as_cgap_{view}",
                    help="Trainer/facilitator reality: classes run in monthly-ish cohorts, "
                         "not one every week. The Hiring Advisor spaces recommended class "
                         "starts at least this far apart (per LOB — external-hire pipelines "
                         "like Customer Support vs short internal ramp-ups differ) and sizes "
                         "each class to carry every red week until the next slot can land "
                         "grads. 0 = unconstrained.")
                a["one_class_at_a_time"] = st.checkbox(
                    "Only one class in the pipeline at a time",
                    value=bool(a.get("one_class_at_a_time", False)), disabled=RO,
                    key=f"as_1caat_{view}",
                    help="Single training team: a new class cannot start until the "
                         "previous one has fully graduated (training + nesting). Spaces "
                         "recommended starts by the class's whole pipeline length — a "
                         "longer curriculum automatically stretches the calendar. "
                         "Combines with the min-weeks gap above (the stricter wins).")
                a["class_min_size"] = st.number_input(
                    "Hiring cadence — min class size (seats)", 1, 50,
                    int(a.get("class_min_size", 1) or 1), 1, disabled=RO,
                    key=f"as_cmin_{view}",
                    help="Smallest cohort worth a facilitator and a classroom. Below this, "
                         "the Hiring Advisor folds the need into the previous recommended "
                         "class when the max allows; otherwise it reports the stretch for "
                         "OT/interims and recommends a class only once the accumulated "
                         "need justifies one. 1 = off. Per LOB — cross-training 1–2 agents "
                         "pulled onto a specialty line is a normal 'class' there.\n\n"
                         "⚠️ Set too high relative to *max class size*, this starves the "
                         "plan: needs stay below the bar, nothing can fold, and the "
                         "advisor reports a long run of below-minimum weeks instead of "
                         "classes. That list is the signal to lower this, raise the max, "
                         "or accept OT — never a hidden problem.")
                a["class_max_size"] = st.number_input(
                    "Hiring cadence — max class size (seats)", 1, 100,
                    int(a.get("class_max_size", 12) or 12), 1, disabled=RO,
                    key=f"as_cmax_{view}",
                    help="Largest cohort one class can absorb (classroom seats / "
                         "facilitator span — e.g. 20 on the external-hire line). The "
                         "Hiring Advisor caps every recommended class here; a deeper "
                         "need spills to the next calendar slot or is reported for "
                         "OT/interims.")

    render_publish_panel(mode)


def _render_month_table(df: pd.DataFrame, key: str):
    """The monthly table plus a recorded-vs-modelled bar pair per month."""
    import altair as alt
    long = df.melt("Month", value_vars=["Recorded", "Projected"],
                   var_name="Series", value_name="People").dropna()
    ch = alt.Chart(long).mark_bar(cornerRadius=2).encode(
        x=alt.X("Month:O", sort=None, axis=alt.Axis(title=None, labelAngle=0)),
        xOffset="Series:N",
        y=alt.Y("People:Q", title="Departures"),
        color=alt.Color("Series:N",
                        scale=alt.Scale(domain=["Projected", "Recorded"],
                                        range=[brand.MUTED, brand.DEMAND]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["Month", "Series", alt.Tooltip("People:Q", format=".1f")])
    brand.chart(ch, height=160)
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download month-over-month CSV",
                       df.to_csv(index=False).encode("utf-8"),
                       file_name=f"attrition_by_month_{key}.csv", mime="text/csv",
                       key=f"dl_attr_month_{key}")


def render_attrition_trend(plan: pd.DataFrame, roster: pd.DataFrame, view: str):
    """Capacity Plan → 'Attrition — recorded vs modelled': ONE series (FT + PT
    combined — user 2026-09-18), cumulative from week 1, with the headline gap
    in words, then the month-over-month table."""
    import altair as alt
    df = attrition_trend_frame(plan, roster, "all")
    with brand.section("attr_trend", "Attrition — recorded vs. modelled",
                       "Cumulative departures from week 1, full-time and part-time "
                       "together. The dashed line is what the assumed rate takes each "
                       "week on the real headcount; the solid line is what you recorded "
                       "PLUS transfers out of this line (negative Transfers +/-). Where "
                       "they part is where the rate assumption is wrong."):
        if df is None:
            st.caption("No departures recorded yet — enter them week by week in the "
                       "roster grid (*Attrition (actual)* / *PT Attrition (actual)*) "
                       "and the trend appears here.")
            return
        last = int(df["recorded_through"].iloc[0])
        wk = df["Week"].iloc[last]
        rec, mod = float(df["Recorded"].iloc[last]), float(df["Modelled"].iloc[last])
        gap = rec - mod
        st.caption(f"Recorded through **{wk}**: **{rec:.1f}** left vs "
                   f"**{mod:.1f}** modelled — "
                   + (f"**{gap:+.1f}** " + ("more than" if gap > 0 else "fewer than")
                      + " the rate predicted." if abs(gap) >= 0.05 else "on the rate."))
        long = df.melt("Week", value_vars=["Modelled", "Recorded"],
                       var_name="Series", value_name="Departures").dropna()
        ch = alt.Chart(long).mark_line(strokeWidth=2.2).encode(
            x=alt.X("Week:O", sort=None, axis=_month_axis()),
            y=alt.Y("Departures:Q", title="Cumulative departures"),
            color=alt.Color("Series:N",
                            scale=alt.Scale(domain=["Modelled", "Recorded"],
                                            range=[brand.MUTED, brand.DEMAND]),
                            legend=alt.Legend(title=None, orient="top")),
            strokeDash=alt.condition(alt.datum.Series == "Modelled",
                                     alt.value([5, 3]), alt.value([1, 0])),
            tooltip=["Week", "Series", alt.Tooltip("Departures:Q", format=".1f")])
        _tr = _today_rule(df["Week"].tolist())
        brand.chart(ch + _tr if _tr is not None else ch, height=220)
        _mm = attrition_by_month(plan, roster, "all")
        if _mm is not None and not _mm.empty:
            st.markdown("**Month over month, to date**")
            st.caption("Every month of the year. A week counts in the month its Monday "
                       "falls in (the Budget page's calendar). Recorded = departures "
                       "(full-time and part-time) + transfers out of this line. "
                       "Modelled is summed over the same weeks you have recorded, so a "
                       "partial month compares like with like; Projected is the whole "
                       "month at the assumed rate, and months past your last record "
                       "carry Projected only. Rates: × 52 ÷ start-of-week headcount, "
                       "both lines.")
            _render_month_table(_mm, _safe_name(view))


def render_plan_grid(plan: pd.DataFrame, note: str):
    grid = plan.set_index("Week").T
    grid.columns = [c[5:] for c in grid.columns]

    brand.data_table(grid, int_rows=_PLAN_COUNT_ROWS, precision=_PLAN_PRECISION,
                     shade_rows={"Net FTE"}, rule_before=_PLAN_RULES,
                     row_help=_PLAN_ROW_FORMULAS)
    st.caption(note)

    def shade_net(row):
        if row.name != "Net FTE":
            return [""] * len(row)
        # Pale tint + saturated ink: readable on the light Member Hall theme.
        # (Values come from brand so a palette change lands here too.)
        return [f"background-color:{brand.SHORT_BG};color:{brand.SHORT};font-weight:600"
                if v < 0 else
                f"background-color:{brand.COVERED_BG};color:{brand.COVERED};font-weight:600"
                for v in row]

    # The compact table above is the reading surface; this is the same frame as
    # a real grid, for sorting, resizing and copying out to Excel. Kept rather
    # than replaced — losing copy-to-clipboard would be a downgrade dressed as
    # a restyle, and the diagnostic checks read the plan through here.
    with st.expander("Open as a sortable grid — sort, resize, copy to Excel"):
        st.dataframe(grid.style.apply(shade_net, axis=1).format("{:,.1f}", na_rep="—"),
                     width="stretch")
        # WEEKS DOWN, metrics across — the orientation a spreadsheet (or an
        # assistant reading one) can line up against a workbook. The on-screen
        # table is weeks-across because that reads better; a file that has to
        # be JOINED wants the week as a key column, one row per week.
        _flat = plan.copy()
        _flat.insert(0, "Line of business", st.session_state.get("lob_view", ""))
        st.download_button(
            "Download this plan as CSV (weeks down — for comparing to a workbook)",
            _flat.round(3).to_csv(index=False).encode("utf-8"),
            file_name=f"plan_{_plan_year()}_"
                      f"{_safe_name(st.session_state.get('lob_view', 'plan'))}.csv",
            mime="text/csv",
            help="Every computed row for every week: forecast, workload, "
                 "required, the headcount walk, staffed and net. Rounded to 3 "
                 "decimals rather than the 1 shown above, so a comparison is "
                 "not chasing display rounding.")


def plan_chart_with_benchmarks(plan: pd.DataFrame, lob: str | None):
    """The Capacity Plan's chart IS the Executive View's demand-vs-supply chart
    for this page's scope (2026-10-14) — one chart, one basis, so the two
    pages can never disagree. (The WFM feed's interval Required FTE overlay
    went with that feed on 2026-07-31.)"""
    names = [lob] if lob else list(st.session_state.lobs)
    if render_demand_supply_chart(names, plan["Week"].tolist()):
        _partial_note(lob)


def render_reconciliation(df: pd.DataFrame):
    grid = df.copy()
    grid.columns = [str(c)[5:] for c in grid.columns]  # strip the year, show MM-DD

    # Variance rows get coloured ink but NO tint: a Plan/Actual/Var triple means
    # every third row would be shaded, which reads as stripes rather than as
    # meaning. Net FTE keeps the tint precisely because it is the one row where
    # the colour IS the verdict.
    var_rows = {r for r in grid.index if str(r).endswith("Var")}
    rules = {r for r in grid.index if str(r).endswith("— Plan")}
    brand.data_table(grid, tone_rows=var_rows, rule_before=rules)

    def shade_var(row):
        if not str(row.name).endswith("Var"):
            return [""] * len(row)
        return [f"color:{brand.SHORT}" if (pd.notna(v) and v < 0)
                else (f"color:{brand.COVERED}" if pd.notna(v) else "") for v in row]

    with st.expander("Open as a sortable grid — sort, resize, copy to Excel"):
        st.dataframe(grid.style.apply(shade_var, axis=1).format("{:,.1f}", na_rep="—"),
                     width="stretch")


def _month_axis() -> "alt.Axis":
    """Ordinal week axis labeled by month: one 'Jan/Feb/…' label on the first
    week of each month, blank otherwise — replaces 26 rotated MM-DD labels."""
    import altair as alt
    return alt.Axis(
        labelExpr="date(toDate(datum.value)) <= 7"
                  " ? timeFormat(toDate(datum.value), '%b') : ''",
        labelAngle=0, title=None, labelOverlap=False, tickSize=2, labelPadding=4)


def _today_rule(weeks: list[str]):
    """Dashed amber 'today' marker at the current week, when it's in-horizon."""
    import altair as alt
    _t = _today()                     # the one clock read (CP_TODAY honours it)
    tw = (_t - timedelta(days=_t.weekday())).isoformat()
    if tw not in weeks:
        return None
    df = pd.DataFrame({"Week": [tw]})
    rule = alt.Chart(df).mark_rule(
        stroke=brand.AMBER, strokeDash=[4, 3], strokeWidth=1.5, opacity=.8
    ).encode(x=alt.X("Week:O", sort=None))
    txt = alt.Chart(df).mark_text(
        text="today", align="left", dx=4, color=brand.AMBER_LT,
        fontSize=10, baseline="top"
    ).encode(x=alt.X("Week:O", sort=None), y=alt.value(4))
    return rule + txt


def render_executive_view():
    """The verdict-first landing page: capacity health in layers — headline
    verdict → stat row → who/when heatmap → demand-vs-supply walk → per-LOB
    health cards → supply engine → data-health band. WFM house style."""
    import altair as alt

    # ---- scope: all lines, or one -------------------------------------
    # Everything below derives from `plans`, so filtering HERE scopes the whole
    # page — verdict, tiles, heatmap, walk, cards, supply engine and the
    # service table all follow (user ask 2026-08-01). Default stays "all", so
    # the page a planner already knows is unchanged until they pick.
    #
    # The two Δ-chip and actuals surfaces do NOT flow from `plans` and had to
    # be told the scope explicitly: `_reference_metrics(scope)` (else one LOB's
    # today would be charted against every LOB's last publish) and the ACD
    # service table, which groups the feed rollup rather than the plan.
    _ALL = "All lines of business"
    _opts = [_ALL] + list(st.session_state.lobs)
    # A LOB renamed or removed since this session last picked one would leave a
    # value the widget has no option for. Safe to purge because `ev_scope` is
    # written from ONE direction only (this widget) — unlike `plan_year`, whose
    # two writers are why it needs the `_year_seen` dance instead.
    if st.session_state.get("ev_scope") not in _opts:
        st.session_state.pop("ev_scope", None)
    _pick = st.selectbox(
        "Show", _opts, key="ev_scope",
        help="Narrow the whole page to one line of business — every number, "
             "chart and card below follows, including the change vs the last "
             "published version.")
    scope = None if _pick == _ALL else _pick

    plans = {l: compute_plan(d) for l, d in st.session_state.lobs.items()
             if scope is None or l == scope}
    if not plans:                      # scoped LOB vanished mid-rerun
        st.warning(f"{_pick} is no longer in the plan.")
        return
    lobs = list(plans)
    first = next(iter(plans.values()))
    weeks = first["Week"].tolist()
    wk_lbl = [w[5:] for w in weeks]                      # MM-DD for axes

    cons_req = sum(p["Required FTE"].to_numpy() for p in plans.values())
    cons_stf = sum(p["Staffed FTE"].to_numpy() for p in plans.values())
    cons_net = cons_stf - cons_req
    worst_i = int(np.argmin(cons_net))
    worst_net = float(cons_net[worst_i])
    weeks_under = int((cons_net < 0).sum())
    coverage = float((cons_net >= 0).mean() * 100)

    act = collab.read_active(SCENARIO_DIR, _plan_year())
    lock = collab.read_lock(SCENARIO_DIR, _plan_year())

    # ---- hero verdict -------------------------------------------------
    # The brand header is now global (above the nav bar). What stays here is
    # the scope detail, which only reads correctly this far down the script —
    # both values come from sidebar widgets.
    st.caption((f"{lobs[0]} only" if scope else f"{len(lobs)} LOBs")
               + f" · {st.session_state.n_weeks}-week horizon")
    pills = [(f"Plan v{act['version']} · {act['name']}" if act
              else "Unpublished working plan", "blue"),
             (f"{lock['user']} editing" if lock and not collab.lock_is_stale(lock)
              else "Plan unlocked", "amber" if lock and not collab.lock_is_stale(lock)
              else "green")]
    # A consolidated surplus can hide an LOB shortfall — FTE is not fungible
    # across skills, so the verdict checks every LOB, not just the sum.
    per_lob = {l: (float(p["Net FTE"].min()), int(p["Net FTE"].to_numpy().argmin()))
               for l, p in plans.items() if float(p["Required FTE"].mean()) > 0}
    short_lobs = [l for l, (m, _) in per_lob.items() if m < 0]
    if short_lobs:
        worst_lob = min(short_lobs, key=lambda l: per_lob[l][0])
        wl_net, wl_i = per_lob[worst_lob]
        pills.append((f"Short: {', '.join(short_lobs)}", "pink"))
        box = ("Worst LOB Net", f"{wl_net:+.1f}",
               f"FTE · {worst_lob} · wk {wk_lbl[wl_i]}", "bad")
        verdict = (f"Coverage breaks in {weeks_under} week(s) overall — deepest in "
                   f"{worst_lob}" if weeks_under
                   else f"Overall staffing covers, but {len(short_lobs)} of "
                        f"{len(per_lob)} LOBs run short")
    else:
        box = ("Worst-Week Net", f"{worst_net:+.1f}",
               f"FTE · wk of {wk_lbl[worst_i]}", "good" if worst_net >= 0 else "bad")
        verdict = ("Coverage holds across the horizon" if weeks_under == 0
                   else f"Coverage breaks in {weeks_under} week(s) — deepest "
                        f"{worst_net:+.1f} FTE (week of {wk_lbl[worst_i]})")
    # The verdict used to be a hero block. It is now a pill, so the page still
    # opens with the answer — a consolidated surplus can hide an LOB shortfall,
    # and that check is the reason this page exists — while the cards below
    # carry the operational numbers.
    _vtone = "pink" if (short_lobs or weeks_under) else "green"
    pills.append((verdict, _vtone))
    pills.append((f"{box[0]} {box[1]} · {box[2]}", _vtone))
    # Drift from the locked budget — the landing page should be able to answer
    # "how far are we from what we committed to" without a trip to Budget. Only
    # when a baseline exists and only at CONSOLIDATED scope: the headline
    # aggregates the whole plan, so showing it beside one LOB's numbers would
    # invite reading it as that LOB's drift.
    if scope is None:
        _bd = budget_drift_headline()
        if _bd:
            _req = _bd["req"]
            pills.append(
                (f"vs budget v{_bd['version']}: Required {_req:+.1f} FTE · "
                 f"Contacts {_bd['contacts']:+,.0f}",
                 "amber" if abs(_req) >= 1.0 else "green"))
    brand.pill_row(pills)

    # ---- headline cards: what we forecast, what actually happened -----
    ref_ = _reference_metrics(scope)
    cons_fcst = sum(p["Forecast (final)"].to_numpy() for p in plans.values())
    cons_hc = sum(p["Production HC"].to_numpy() for p in plans.values())

    # "Now" is the week we are in: the first that has not fully elapsed.
    _passed = int(_weeks_passed(weeks).sum())
    now_i = min(_passed, len(weeks) - 1)

    fcst_total = float(cons_fcst.sum())
    _fd = (fcst_total - ref_["fcst_total"]) if (ref_ and ref_.get("fcst_total")) else None
    hc_now = float(cons_hc[now_i])
    _ref_hc = (ref_.get("hc") if ref_ else None)
    _hd = (hc_now - _ref_hc[now_i]) if (_ref_hc and len(_ref_hc) == len(weeks)) else None

    act_vol = _bench_series("acd_weekly", "Actual Contacts", scope, weeks)
    if act_vol is not None:
        _av = pd.to_numeric(act_vol, errors="coerce").dropna()
        act_vol = (float(_av.sum()), int(len(_av))) if len(_av) else None
    aht = _org_actual_aht(lobs, weeks)
    attr = _org_measured_attrition(plans)

    # Say WHICH gap it is: no feed at all, or a feed (staffing actuals
    # loaded) whose export simply lacks the volume / handle-time columns.
    _swk = st.session_state.get("acd_weekly")
    _no_feed = ("no ACD actuals loaded" if _swk is None or _swk.empty
                else "not in the ACD export")
    tiles = [
        {"label": "Forecast Volume", "value": _compact(fcst_total),
         "sub": f"{fcst_total:,.0f} contacts · {len(weeks)} wks",
         "delta": (f"{_fd / 1000:+,.0f}k" if _fd is not None and abs(_fd) >= 500
                   else ("· 0" if _fd is not None else None)),
         "delta_tone": "",
         "spark": list(cons_fcst), "spark_color": brand.DEMAND},
        {"label": "Actual Volume",
         "value": _compact(act_vol[0]) if act_vol else "—",
         "sub": (f"{act_vol[0]:,.0f} contacts · {act_vol[1]} wk(s) measured"
                 if act_vol else _no_feed),
         "sub_warn": act_vol is None},
        {"label": "Actual AHT", "value": f"{aht[0]:,.0f}s" if aht else "—",
         "sub": (f"contact-weighted · {aht[1]} wk(s)" if aht else _no_feed),
         "sub_warn": aht is None},
        {"label": "Production HC", "value": f"{hc_now:,.1f}",
         "sub": f"week of {wk_lbl[now_i]} · {scope or 'all LOBs'}",
         "delta": (f"{_hd:+.1f}" if _hd is not None and abs(_hd) >= 0.05
                   else ("· 0" if _hd is not None else None)),
         "delta_tone": ("good" if (_hd or 0) > 0 else "bad") if _hd else "",
         "spark": list(cons_hc), "spark_color": brand.SUPPLY},
        # Label says ANNUALIZED, and the sub shows the arithmetic. "42.6%" on
        # 53 departures reads like a mistake until you can see it is
        # 53 ÷ (216 × 30 wks) × 52 — the year-to-date rate scaled to a full
        # year, not the share of the workforce that has left (field question
        # 2026-07-30). A figure a planner cannot check is a figure they cannot
        # trust, and this one drives hiring.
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
    brand.stat_row(tiles)

    # ---- stat row: branded tiles, sparklines, Δ vs last published ------
    ref = _reference_metrics(scope)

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
    # These are numpy sums across LOBs, and numpy's mean does NOT skip NaN — so
    # ONE missing week in ONE line blanks an org-wide tile while that line's own
    # page still reads fine (pandas .mean() skips). The blank-cell sources are
    # coerced at the walk now; this keeps a future one from printing the literal
    # string "nan" at a planner, without hiding it either: the tile says how
    # many weeks are missing.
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
    brand.stat_row([
        {"label": "Avg Required", "value": _sv_req,
         "sub": _sub_req, "sub_warn": _w_req,
         "delta": d1[0], "delta_tone": d1[1],
         "spark": list(cons_req), "spark_color": brand.VIOLET},
        {"label": "Avg Staffed", "value": _sv_stf,
         "sub": _sub_stf, "sub_warn": _w_stf,
         "delta": d2[0], "delta_tone": d2[1],
         "spark": list(cons_stf), "spark_color": brand.CYAN},
        {"label": "Coverage", "value": f"{coverage:.0f}%",
         "delta": d3[0], "delta_tone": d3[1],
         "spark": list(cons_net), "spark_color": brand.GREEN},
        {"label": "Weeks Short", "value": f"{weeks_under}",
         "delta": d4[0], "delta_tone": d4[1],
         "spark": list(-cons_net), "spark_color": brand.PINK},
    ])
    if ref:
        st.caption(f"Δ chips compare the working plan to published "
                   f"**v{ref['version']}**. Sparklines show the {len(weeks)}-week shape.")

    # ---- heatmap: who is short, and when ------------------------------
    with brand.section("heat", "Net FTE heat — who & when"):
        hm_long = pd.concat([
            pd.DataFrame({"Week": weeks, "LOB": l, "Net FTE": p["Net FTE"],
                          "Required": p["Required FTE"]})
            for l, p in plans.items()])
        # Colour is RELATIVE depth — Net ÷ Required — not absolute FTE
        # (user 2026-08-25: with the largest line at -80, "all the other
        # smaller groups with -6 don't look so bad even though that's pretty
        # deep for them"). One absolute scale let the largest line flatten
        # everyone else's shading; -6 on a 20-FTE requirement is a deeper
        # hole than -80 on 208. The NUMBERS in the cells stay absolute Net
        # FTE — colour answers "how deep for THEM", the label "how many
        # people". ±HEAT_CAP_PCT saturates the ramp (clamped), so a sliver
        # line's noise cannot blow the scale out either; Required 0 (a blank
        # line) shades neutral rather than inventing a coverage ratio.
        _hr = hm_long["Required"].to_numpy(dtype=float)
        _hn = hm_long["Net FTE"].to_numpy(dtype=float)
        HEAT_CAP_PCT = 40.0
        hm_long["Short %"] = np.where(_hr > 0, _hn / np.where(_hr > 0, _hr, 1.0)
                                      * 100, 0.0)
        # Numbers IN the cells, so the grid reads without hovering every one
        # (user ask 2026-08-03). A toggle rather than always-on: at a 52-week
        # horizon the cells are ~15px wide and 3-character labels crowd, which
        # is a fair trade for some planners and not for others.
        show_n = st.checkbox("Show numbers", value=True, key="heat_labels",
                             help="Print each week's Net FTE in the cell. Turn "
                                  "off if a full-year horizon looks crowded. "
                                  "Cell colour shades by Net ÷ Required, so a "
                                  "small team's shortfall reads as deep as it "
                                  "is for them.")
        heat = alt.Chart().mark_rect(cornerRadius=2).encode(
            x=alt.X("Week:O", sort=None, axis=_month_axis()),
            y=alt.Y("LOB:N", sort=lobs, title=None),
            # THREE-point domain to match the three-colour range — one pivot
            # per colour, so the neutral sits at exactly 0 in both the cells
            # AND the legend gradient. A two-point domain with a three-colour
            # range (the first cut) leaves Vega to guess the midpoint, and
            # the legend and the cells guessed differently ("doesn't match
            # the legend", 2026-08-25).
            color=alt.Color("Short %:Q",
                            scale=alt.Scale(domain=[-HEAT_CAP_PCT, 0,
                                                    HEAT_CAP_PCT],
                                            clamp=True,
                                            range=[brand.SHORT, brand.NEUTRAL, brand.COVERED]),
                            legend=alt.Legend(title="Net ÷ Required %")),
            tooltip=["LOB", "Week", alt.Tooltip("Net FTE:Q", format="+.1f"),
                     alt.Tooltip("Short %:Q", format="+.0f")])
        if show_n:
            # Ink on the pale middle, white on the saturated ends — no single
            # colour clears both (white on NEUTRAL is 1.2:1, ink on SHORT is
            # 2.0:1). The switch points are COMPUTED, not eyeballed: walking
            # the diverging ramp, white overtakes ink at 62% toward SHORT and
            # 83% toward COVERED. Different per side because the two endpoints
            # differ in lightness, so one threshold would misjudge one of
            # them. Thresholds sit on the COLOUR field's scale — Short %,
            # capped — not on the FTE the label prints.
            _dark = (f"datum['Short %'] <= {-0.62 * HEAT_CAP_PCT} || "
                     f"datum['Short %'] >= {0.83 * HEAT_CAP_PCT}")
            heat = heat + alt.Chart().mark_text(
                fontSize=9, fontWeight=500).encode(
                x=alt.X("Week:O", sort=None, axis=_month_axis()),
                y=alt.Y("LOB:N", sort=lobs, title=None),
                text=alt.Text("Net FTE:Q", format="+.0f"),
                color=alt.condition(_dark, alt.value("#ffffff"),
                                    alt.value(brand.TEXT)))
        # Data once, on the outer chart (see the demand-vs-supply chart).
        heat = heat.properties(data=hm_long)
        brand.chart(heat, height=32 * len(lobs) + 60)

    # ---- demand vs supply walk ----------------------------------------
    # Director's layout (2026-10-14): Required as LINES, Staffing as SHADED
    # AREAS, planned and actual of each. Stakeholders outside WFM read it at a
    # glance — the shaded body is the people we have, the line is the people
    # the work needs, and wherever the line rides above the shading we are
    # short. Planned vs actual is carried by ENCODING, not new colours: the two
    # validated data hues stay (DEMAND for required, SUPPLY for staffing);
    # planned is the dashed line / pale fill, actual the solid line / deeper
    # fill. Actuals stop at the last complete ACD week.
    _scope_name = "all lines of business" if scope is None else scope
    with brand.section("walk", f"Demand vs. supply — {_scope_name}"):
        render_demand_supply_chart(lobs, weeks, plans)
        _tr = _today_rule(weeks)
        nf = pd.DataFrame({"Week": weeks, "Net": cons_net})
        nf_chart = alt.Chart(nf).mark_bar(opacity=.85, cornerRadius=2).encode(
            x=alt.X("Week:O", sort=None, axis=_month_axis()),
            y=alt.Y("Net:Q", title="Net FTE"),
            color=alt.condition(alt.datum.Net < 0,
                                alt.value(brand.PINK), alt.value(brand.GREEN)),
            tooltip=["Week", alt.Tooltip("Net:Q", format="+.1f")])
        brand.chart(nf_chart + _tr if _tr is not None else nf_chart, height=140)

    # ---- per-LOB health cards -----------------------------------------
    # A label, not a card: lob_card() draws its own, and a card of cards reads
    # as a mistake. Micro-label so it sits at the same level as the section
    # titles around it.
    st.markdown('<div class="cc-sec-ttl" style="margin:2px 0 8px">LOB health</div>',
                unsafe_allow_html=True)
    cols = st.columns(3)
    for i, (l, p) in enumerate(plans.items()):
        req, net = p["Required FTE"], p["Net FTE"]
        avg_req = float(req.mean())
        min_net = float(net.min())
        wi = int(net.to_numpy().argmin())
        cov = float((net >= 0).mean() * 100)
        attr = float(p["Attrition"].sum()) + float(p["Attrition — PT"].sum())
        grads = float(p["NH Grads"].sum())
        if avg_req <= 0:
            pill, tone = "No demand entered", ""
        elif min_net < 0:
            pill, tone = f"Short — {int((net < 0).sum())} wk(s)", "pink"
        elif min_net < 0.05 * avg_req:
            pill, tone = "Tight — thin buffer", "amber"
        else:
            pill, tone = "Covered", "green"
        body = (f"Worst week <b>{min_net:+.1f}</b> FTE (wk {wk_lbl[wi]}) · "
                f"coverage <b>{cov:.0f}%</b><br>"
                f"Avg required <b>{avg_req:.1f}</b> vs staffed "
                f"<b>{float(p['Staffed FTE'].mean()):.1f}</b><br>"
                f"Attrition <b>−{attr:.1f}</b> vs NH grads <b>+{grads:.1f}</b> "
                f"{'⚠️ pipeline behind' if grads < attr and avg_req > 0 else ''}"
                # Everything above is the FORWARD outlook; this is measured
                # past. They are different time frames, so the block labels
                # itself rather than running on from the lines above.
                + _pva_html(_plan_vs_actual(l, p)))
        with cols[i % 3]:
            brand.lob_card(l, f"{st.session_state.n_weeks}-week outlook",
                           pill, tone, body, brand.accent_for(i))

    # ---- supply engine: is hiring keeping up with attrition? ----------
    with brand.section("supply", "Supply engine — attrition out vs. new-hire grads in"):
        sup = pd.DataFrame({
            "Week": weeks,
            "NH Grads": sum(p["NH Grads"].to_numpy() for p in plans.values()),
            # Departures are departures: FT walk + PT walk (2026-09-04).
            "Attrition": -sum(p["Attrition"].to_numpy() + p["Attrition — PT"].to_numpy()
                              for p in plans.values()),
        }).melt("Week", var_name="Flow", value_name="FTE")
        sup_chart = alt.Chart(sup).mark_bar(opacity=.9, cornerRadius=2).encode(
            x=alt.X("Week:O", sort=None, axis=_month_axis()),
            y=alt.Y("FTE:Q", title="FTE / week"),
            color=alt.Color("Flow:N",
                            scale=alt.Scale(domain=["NH Grads", "Attrition"],
                                            range=[brand.COVERED, brand.SHORT]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["Week", "Flow", alt.Tooltip("FTE:Q", format="+.2f")])
        brand.chart(sup_chart + _tr if _tr is not None else sup_chart, height=180)

    # ---- service actuals vs TARGET (ACD) -------------------------------
    # Was "actuals vs WFM forecast" until 2026-07-31. Judging service
    # against another system's FORECAST was always the weaker comparison —
    # the forecast is not a commitment and nobody is answerable for missing
    # it. The queue's SL TARGET is policy the team sets, so a miss means
    # something. Same for AHT: the plan's own assumption is what a variance
    # should be read against, since that is the number the plan was built on.
    sw = st.session_state.get("acd_weekly")
    # ONLY actual weeks inside THIS plan's horizon. This table groups the feed
    # rollup rather than `plans`, so without the filter it averaged every
    # loaded week — which put 2026 actuals under a 2027 plan's targets and
    # called it "actuals vs. plan" (field report 2026-08-21). Every other
    # surface joins on plan weeks and goes correctly blank across years; this
    # one now does too, and SAYS so rather than showing nothing.
    if sw is not None and not sw.empty and "Actual SL %" in sw.columns \
            and not sw[sw["Week"].isin(weeks)].empty:
        sw = sw[sw["Week"].isin(weeks)]
        with brand.section("svc", "Service level & AHT — actuals vs. plan"):
            svc_rows = []
            # Grouped off the FEED rollup, not `plans`, so the page scope has
            # to be applied by hand here — otherwise picking one LOB still
            # showed every queue's service actuals.
            for l, g in sw.groupby("LOB"):
                if scope is not None and l != scope:
                    continue
                def wavg(col, wcol):
                    if col not in g:
                        return np.nan
                    v, w = g[col], g[wcol].fillna(0)
                    m = v.notna() & (w > 0)
                    return float((v[m] * w[m]).sum() / w[m].sum()) if m.any() else np.nan
                _a = (st.session_state.lobs.get(l) or {}).get("assumptions") or {}
                _dem = (st.session_state.lobs.get(l) or {}).get("demand")
                _plan_aht = (float(pd.to_numeric(_dem["AHT (sec)"], errors="coerce").mean())
                             if _dem is not None and "AHT (sec)" in _dem else np.nan)
                svc_rows.append({
                    "LOB": l,
                    # min_count=1 + float: an all-missing week must SHOW missing
                    # (int(sum()) re-zeroed it — audit#2 2026-07-14; int(NaN) would crash)
                    "Contacts (act)": float(g["Actual Contacts"].sum(min_count=1))
                                      if "Actual Contacts" in g else np.nan,
                    "SL% Target": float(_a.get("sl_target_pct")) if _a.get("sl_target_pct") else np.nan,
                    "SL% Actual": wavg("Actual SL %", "Actual Contacts"),
                    "Abandon %": wavg("Abandon %", "Actual Contacts"),
                    "AHT Plan (sec)": _plan_aht,
                    "AHT Actual (sec)": wavg("Actual AHT (sec)", "Actual Contacts"),
                })
            svc = pd.DataFrame(svc_rows).set_index("LOB")
            svc["SL Δ"] = svc["SL% Actual"] - svc["SL% Target"]
            svc["AHT Δ"] = svc["AHT Actual (sec)"] - svc["AHT Plan (sec)"]
            svc = svc[["Contacts (act)", "SL% Target", "SL% Actual", "SL Δ",
                       "Abandon %", "AHT Plan (sec)", "AHT Actual (sec)", "AHT Δ"]]

            def shade_delta(col):
                if col.name not in ("SL Δ", "AHT Δ"):
                    return [""] * len(col)
                bad_if_pos = col.name == "AHT Δ"   # heavier-than-planned AHT is bad
                return ["" if pd.isna(v)
                        else f"color:{brand.PINK}" if (v > 0) == bad_if_pos
                        else f"color:{brand.GREEN}" for v in col]

            st.dataframe(svc.style.apply(shade_delta, axis=0)
                         .format("{:,.1f}", na_rep="—")
                         .format("{:,.0f}", subset=["Contacts (act)"], na_rep="—"),
                         width="stretch")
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
            st.caption(cap)
    elif (sw is not None and not sw.empty and "Actual SL %" in sw.columns):
        # Actuals ARE loaded — they just belong to another year's weeks.
        # An honest sentence beats a table quietly comparing across years,
        # and beats silence, which reads as "no data exists".
        st.caption(
            f"ℹ️ {sw['Week'].nunique()} ACD week(s) are loaded, but none fall "
            f"inside this plan's {plan_year()} horizon — service actuals are "
            "judged only against the year they belong to. Switch the plan "
            "year to see them.")

    # ---- data health band ---------------------------------------------
    sw = st.session_state.get("acd_weekly")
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
        bits.append(f"ACD actuals: <b>{sw['Week'].nunique()} wk</b> loaded"
                    + (f" (<b>{full}</b> full)" if full < sw["Week"].nunique()
                       else " (all full)"))
    else:
        bits.append("ACD actuals: <b>not loaded</b> — plan is unreconciled")
    _perf_line = _feed_perf_line()
    if _perf_line:
        bits.append(_perf_line)
    if st.session_state.get("_feed_errors"):
        bits.append(f"⚠️ feed auto-load hit <b>{len(st.session_state['_feed_errors'])}"
                    "</b> error(s) — open Real Data for details")
    ms = float(st.session_state.get("members_start", 0) or 0)
    me = float(st.session_state.get("members_end", 0) or 0)
    bits.append(f"Member base <b>{ms:,.0f} → {me:,.0f}</b>")
    with st.expander("Help with this page"):
        by_title = dict(GUIDE_SECTIONS)
        for t in PAGE_HELP["Executive View"]:
            if t in by_title:
                st.markdown(f"**{t}**")
                st.markdown(by_title[t])
        st.markdown("**Where the plan stands right now**")
        weekly_checklist(plans if scope is None else None)
        st.caption("Full task list on the Guide page.")

    brand.band("<b>Data health</b> — " + " · ".join(bits)
               + ". A plan reconciled against nothing is a guess — load actuals "
                 "on the Real Data page.")


# Demo builds replace None with a guided-tour section via the publish pipeline.
DEMO_TOUR_MD = None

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
1. **Capacity Plan** → pick the LOB → **roster grid** (below the demand grid).
2. On the week the leave **starts**, set **LOA** to the number of people out.
   It carries forward automatically — no retyping every week.
3. On the **return week**, set it back down. Done.
4. Check the plan tab: **Net FTE** shows what the absence costs. If it turns
   a small line red, cover it by hand on the **roster grid**: put `+n` in
   **Transfers +/-** on the short line for the weeks it needs the help, and
   `−n` on the line the people come from. Transfers do not carry forward, so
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
   line's Transfers, −1 on MS, same week.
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
- **The verdict** (big box) is the worst week's Net FTE — checked per LOB,
  because a surplus in one line can't cover a shortage in another.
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
   Transfers do not** — what you paste is exactly what you get.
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
   Transfers don't** — a seasonal index is a different number every week, and
   the other two are bounded events entered for the weeks they cover.
5. **Supervisors/Leads are informational** — they show span-of-control drift
   but never change Staffed or Net FTE.
"""),
]


# Which Guide recipes belong on which page. The recipes themselves live ONCE
# in GUIDE_SECTIONS — page help surfaces them in place, it never copies them.
PAGE_HELP = {
    "Executive View": ["Reading the Executive View", "Five things worth knowing"],
    "Capacity Plan": ["Every week — the plan review", "Someone goes on LOA",
                         "Mentors pulled for a new-hire class",
                         "Trying a what-if safely", "Pasting from Excel"],
    "Hiring Advisor": ["Covering a specialty shortfall with an interim",
                          "Planning hiring classes"],
    # Only recipes for the task you do ON this page — pairing Budget with the
    # Executive View's reading guide was an authoring slip, not a design.
    "Budget": ["Building next year's budget", "Once a year — rolling into the new year",
               "Working on next year while this year runs"],
    "Real Data": ["Every week — the plan review", "Data health warnings"],
    "ACD Shrinkage": ["Data health warnings"],
    "Change log": ["Answering \"who changed this, and why?\""],
}


# Recipe → the page where you actually do it (deep-link targets).
RECIPE_PAGE = {
    "Building next year's budget": "Budget",
    "Every week — the plan review": "Real Data",
    "Someone goes on LOA": "Capacity Plan",
    "Mentors pulled for a new-hire class": "Capacity Plan",
    "Answering \"who changed this, and why?\"": "Change log",
    "Covering a specialty shortfall with an interim": "Hiring Advisor",
    "Planning hiring classes": "Hiring Advisor",
    "Reading the Executive View": "Executive View",
    "Data health warnings": "Real Data",
    "Pasting from Excel": "Capacity Plan",
}


def visible_recipes():
    """GUIDE_SECTIONS minus recipes whose page is hidden (see HIDDEN_PAGES).

    A recipe for a decommissioned page is worse than no recipe: it walks the
    planner through steps on a page they cannot open, and its deep-link button
    would stage a `nav_page` value the radio has no option for."""
    return [(t, md) for t, md in GUIDE_SECTIONS
            if RECIPE_PAGE.get(t) not in HIDDEN_PAGES]


def _goto(page: str, key: str):
    """Deep link — jump to the page the recipe is about. Stages the target; the
    top-of-script block applies it before the nav radio instantiates (writing a
    widget's own key after it renders raises StreamlitAPIException). This runs
    during the dispatch, i.e. AFTER that block — hence the st.rerun(), which is
    what gets the staged value applied on the next pass."""
    if st.button(f"→ Go to {page}", key=key):
        st.session_state["_nav_goto"] = page
        st.rerun()


def page_help(page: str):
    """Help for THIS page — renders the relevant Guide recipes where the
    planner already is. Single source: GUIDE_SECTIONS."""
    titles = PAGE_HELP.get(page, [])
    if not titles:
        return
    by_title = dict(visible_recipes())
    with st.expander("Help with this page"):
        for t in titles:
            if t in by_title:
                st.markdown(f"**{t}**")
                st.markdown(by_title[t])
        st.caption("Full task list on the Guide page.")


def weekly_checklist(plans: dict | None = None):
    """Self-checking weekly review: every item is COMPUTED from live state, so
    it cannot go stale. Not documentation — a status panel."""
    sw = st.session_state.get("acd_weekly")
    act = collab.read_active(SCENARIO_DIR, _plan_year())
    lock = collab.read_lock(SCENARIO_DIR, _plan_year())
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
    if plans is None or set(plans) != set(st.session_state.lobs):
        plans = {l: compute_plan(d) for l, d in st.session_state.lobs.items()}
    short = [l for l, p in plans.items()
             if float(p["Required FTE"].mean()) > 0 and float(p["Net FTE"].min()) < 0]
    if not any(float(p["Required FTE"].mean()) > 0 for p in plans.values()):
        items.append(("⬜", "**No demand entered yet** — set Members (sidebar) and "
                            "CPM per LOB on Capacity Plan"))
    elif short:
        # The fix used to be "see Hiring Advisor". With that page hidden the
        # honest instruction is the one the planner can actually follow.
        fix = ("— see Hiring Advisor for the fix"
               if "Hiring Advisor" not in HIDDEN_PAGES
               else "— add hiring classes or transfers on Capacity Plan")
        items.append(("⚠️", f"**{len(short)} LOB(s) run short**: {', '.join(short)} "
                            f"{fix}"))
    else:
        items.append(("✅", "Every LOB covered across the horizon"))

    # 2b — past weeks hindcast on facts: blank attrition in an elapsed week is
    # "nobody left" (0). A recording lapse must be VISIBLE, never a silent
    # guess — this is the counterweight that makes blank-past=0 honest.
    assumed = []
    for l, d in st.session_state.lobs.items():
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
    _ss, _sd = start_sync_status(_plan_year(), st.session_state.get("lobs") or {})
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
                            "(roster grid → *Attrition (actual)*)"))

    # 3 — edit control / publishing state
    user = st.session_state.user
    if st.session_state.get("sandbox"):
        items.append(("", "You're in **Sandbox** — nothing you change is shared"))
    elif lock and lock.get("user") == user:
        items.append(("", "You hold **edit control** — publish when you're done"))
    elif lock and not collab.lock_is_stale(lock):
        items.append(("", f"**{lock.get('user')}** is editing — you're read-only"))
    else:
        items.append(("⬜", "**Take control** (sidebar) to edit the team plan"))

    # 4 — unpublished work?
    if act:
        lv = st.session_state.get("loaded_version")
        try:
            snap = _cached_snapshot(str(SCENARIO_DIR), act["file"]) or {}
            keys = ("n_weeks", "plan_year", "members_start", "members_end", "lobs")
            cur = {k: v for k, v in _serialize_lobs().items() if k in keys}
            ref = {k: snap.get(k) for k in keys if k in snap}
            dirty = json.dumps(cur, sort_keys=True, default=str) != \
                json.dumps(ref, sort_keys=True, default=str)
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

    st.markdown("\n".join(f"- {icon} {txt}" for icon, txt in items))
    st.caption("Computed from the live plan and feeds — it updates itself.")


def render_scenario_compare(grain: str, metric: str):
    """Scenario compare — budget backlog item 1c. Recomputes each picked
    scenario through the same engine and rollup as the page above; the 
    builder saves member-growth variants as personal what-ifs (never touches
    the shared pointer, so it works in any mode)."""
    import altair as alt
    st.divider()
    st.subheader("Scenario compare")
    st.caption("Base / conservative / optimistic — or any saved what-if or published "
               "version — side by side, recomputed through the same engine as the "
               "table above. Δ columns compare against the chosen base scenario. "
               "Uses the Grain and Metric pickers at the top of the page.")
    msg = st.session_state.pop("_cmp_saved_msg", None)
    if msg:
        st.success(msg)

    # ---- builder: member-growth variants without three sandbox round-trips
    ms = float(st.session_state.get("members_start", 0.0) or 0.0)
    me = float(st.session_state.get("members_end", 0.0) or 0.0)
    with st.expander("Create member-growth variants from the working plan"):
        if ms <= 0 or not st.session_state.get("lobs"):
            st.info("Set **Members** in the sidebar first — variants re-spread the "
                    "org-wide member base toward a different year-end target.")
        else:
            st.caption(f"Working plan: **{ms:,.0f} → {me:,.0f}** members. Each variant "
                       "keeps everything else (CPM, seasonality, roster, classes) and "
                       "changes only the year-end member target. Saved as **personal "
                       "what-ifs** — nothing shared moves.")
            _seed = me if me > 0 else ms
            c1, c2 = st.columns(2)
            n1 = c1.text_input("Variant 1 name", "conservative", key="as_cmp_nm1")
            m1 = c1.number_input("Variant 1 — year-end members", 0.0, 50_000_000.0,
                                 float(round(_seed * 0.98)), 1000.0, key="as_cmp_me1")
            n2 = c2.text_input("Variant 2 name", "optimistic", key="as_cmp_nm2")
            m2 = c2.number_input("Variant 2 — year-end members", 0.0, 50_000_000.0,
                                 float(round(_seed * 1.02)), 1000.0, key="as_cmp_me2")
            if st.button("Save as personal what-ifs", key="cmp_save"):
                saved = []
                for nm, mv in ((n1, m1), (n2, m2)):
                    if nm.strip() and mv > 0:
                        collab.save_personal(SCENARIO_DIR, _member_variant_payload(mv),
                                             nm.strip(), st.session_state.user)
                        saved.append(f"{nm.strip()} ({mv:,.0f})")
                if saved:
                    st.session_state["_cmp_saved_msg"] = ("Saved: " + " · ".join(saved)
                                                          + " — pick them below.")
                st.rerun()

    # ---- scenario picker. Sanitize stored selections BEFORE the widgets
    # instantiate (a deleted what-if in a stored selection would raise).
    cands = _scenario_candidates()
    # Keyed widget: seed/sanitize session state BEFORE it instantiates and
    # pass NO default — mixing both draws a Streamlit warning about ambiguous
    # initialization (audit 2026-07-14).
    if "cmp_picks" not in st.session_state:
        st.session_state["cmp_picks"] = list(cands)[:1]
    else:
        st.session_state["cmp_picks"] = [x for x in st.session_state["cmp_picks"]
                                         if x in cands]
    picks = st.multiselect("Scenarios (2–4)", list(cands),
                           key="cmp_picks", max_selections=4)
    if len(picks) < 2:
        st.info("Pick at least two scenarios — the builder above can create "
                "member-growth variants from the working plan.")
        return
    if "cmp_base" in st.session_state and st.session_state["cmp_base"] not in picks:
        del st.session_state["cmp_base"]
    base_label = st.selectbox("Base scenario (Δ reference)", picks, key="cmp_base")

    # ---- recompute every scenario; refuse silent misalignment
    base_lobs, base_meta = _scenario_frames(cands[base_label])
    results, skipped = {}, []
    for lbl in picks:
        lobs, meta = ((base_lobs, base_meta) if lbl == base_label
                      else _scenario_frames(cands[lbl]))
        if (meta["plan_year"], meta["n_weeks"]) != (base_meta["plan_year"],
                                                    base_meta["n_weeks"]):
            skipped.append(f"{lbl} ({meta['plan_year']}, {meta['n_weeks']} wks)")
            continue
        long, order = budget_table(grain, lobs=lobs)
        results[lbl] = (long, order, meta)
    if skipped:
        st.warning("Skipped — different plan year or horizon than the base, so "
                   "periods wouldn't align: " + "; ".join(skipped))
    if len(results) < 2:
        return

    # ---- headline compare, Δ vs base
    base_long, base_order, _ = results[base_label]
    bh = _budget_headline(base_long, base_order)
    rows = []
    for lbl, (long, order, meta) in results.items():
        h = _budget_headline(long, order)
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
    cmp_df = pd.DataFrame(rows).set_index("Scenario")
    st.dataframe(cmp_df.style.format({
        "Members (year-end)": "{:,.0f}", "Member growth %": "{:+.1f}%",
        "Contacts": "{:,.0f}", "Δ Contacts %": "{:+.1f}%",
        "Avg Required FTE": "{:,.1f}", "Δ Avg FTE": "{:+.1f}",
        "Peak Required FTE": "{:,.1f}", "Δ Peak FTE": "{:+.1f}",
        "Worst Net FTE": "{:,.1f}"}, na_rep="—"), width="stretch")

    # ---- period × scenario for the page's chosen metric
    per = pd.DataFrame({lbl: long.groupby("Period", sort=False)[metric].sum()
                        .reindex(base_order)
                        for lbl, (long, order, meta) in results.items()})
    fmt = "{:,.0f}" if metric in ("Contacts", "Avg Overall HC") else "{:,.1f}"
    st.dataframe(per.style.format(fmt, na_rep="—"), width="stretch")
    if metric == "Worst Net FTE":
        st.caption("⚠️ Summed across LOBs — a consolidated figure hides which line "
                   "is short. Use the per-LOB table above for that.")

    cdf = (per.rename_axis("Period").reset_index()
           .melt("Period", var_name="Scenario", value_name=metric))
    palette = brand.CATEGORICAL
    brand.chart(
        alt.Chart(cdf).mark_bar(cornerRadius=2, opacity=.9).encode(
            x=alt.X("Period:O", sort=None, axis=alt.Axis(labelAngle=-45, title=None)),
            xOffset=alt.XOffset("Scenario:N", sort=list(results)),
            y=alt.Y(f"{metric}:Q", title=metric),
            color=alt.Color("Scenario:N", sort=list(results),
                            scale=alt.Scale(range=palette[:len(results)]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Period", "Scenario",
                     alt.Tooltip(f"{metric}:Q", format=",.1f")]),
        height=260)

    st.download_button(
        f"Download the scenario compare ({grain.lower()}, all metrics) as CSV",
        pd.concat([long.assign(Scenario=lbl)
                   for lbl, (long, order, meta) in results.items()]).to_csv(index=False),
        file_name=f"budget_scenarios_{plan_year()}_{grain.lower()}.csv",
        mime="text/csv", key="cmp_csv")


def render_budget_page():
    import altair as alt
    yr = plan_year()
    st.header(f"Budget — {yr} volume & FTE")
    st.caption(
        f"The plan as leadership consumes it: **how many contacts** we expect in "
        f"{yr} and **how many people** it takes to serve them, by month or quarter. "
        "Contacts are summed across the period; FTE is averaged (headcount is a "
        "level, not a flow) with the peak week shown alongside. A week belongs to "
        "the period containing its Monday.")
    page_help("Budget")

    c1, c2 = st.columns([1, 2])
    grain = c1.radio("Grain", ["Monthly", "Quarterly"], horizontal=True,
                     key="budget_grain")
    metric = c2.selectbox(
        "Metric", ["Contacts", "Avg Required FTE", "Peak Required FTE",
                   "Avg Staffed FTE", "Worst Net FTE", "Avg Overall HC"],
        key="budget_metric")

    long, order = budget_table(grain)
    if long.empty:
        st.info("No LOBs in the plan yet.")
        return
    if float(long["Contacts"].sum()) <= 0:
        st.warning("No demand in the plan yet — set **Members** (sidebar) and **CPM** "
                   "per LOB on Capacity Plan, then come back. The budget is derived "
                   "from those drivers; it is never entered separately.")

    # ---- the drivers, stated up front: every number below traces to these ----
    ms = float(st.session_state.get("members_start", 0.0) or 0.0)
    me = float(st.session_state.get("members_end", 0.0) or 0.0)
    cpm_bits = []
    for lob, d in st.session_state.lobs.items():
        c = pd.to_numeric(d["demand"]["CPM"], errors="coerce")
        if float(c.mean() or 0) <= 0:
            continue
        trend = ("→" if abs(float(c.iloc[-1]) - float(c.iloc[0])) < 0.005
                 else ("↓" if float(c.iloc[-1]) < float(c.iloc[0]) else "↑"))
        cpm_bits.append(f"{lob} <b>{float(c.mean()):.2f}</b>{trend}")
    growth = f"({(me / ms - 1) * 100:+.1f}%)" if ms > 0 else "(no member base entered)"
    brand.band(
        f"<b>Drivers</b> — Members <b>{ms:,.0f} → {me:,.0f}</b> {growth} · "
        "CPM (avg, direction): "
        + " · ".join(cpm_bits or ["<i>none entered</i>"])
        + f" · contacts = Members × CPM ÷ {WEEKS_PER_YEAR} × seasonality")

    # ---- headline totals ----------------------------------------------------
    tot_contacts = float(long["Contacts"].sum())
    peak = long.groupby("Period", sort=False)["Peak Required FTE"].sum()
    avg_req = (long.groupby("Period", sort=False)["Avg Required FTE"].sum()
               .reindex(order))
    worst_p = peak.reindex(order).idxmax() if len(peak) else "—"
    brand.stat_row([
        {"label": f"{yr} contacts", "value": f"{tot_contacts:,.0f}",
         "spark": long.groupby("Period", sort=False)["Contacts"].sum()
                      .reindex(order).tolist(), "spark_color": brand.CYAN},
        {"label": "Avg required FTE", "value": f"{avg_req.mean():.1f}",
         "spark": avg_req.tolist(), "spark_color": brand.VIOLET},
        {"label": "Peak required FTE", "value": f"{peak.max():.1f}",
         "spark": peak.reindex(order).tolist(), "spark_color": brand.AMBER},
        {"label": "Peak period", "value": str(worst_p).split(" ")[-1]},
    ])

    # ---- LOB × period pivot for the chosen metric ---------------------------
    piv = long.pivot_table(index="LOB", columns="Period", values=metric,
                           aggfunc="sum").reindex(columns=order)
    total = piv.sum(axis=0).to_frame().T
    total.index = ["— TOTAL —"]
    grid = pd.concat([piv, total])
    fmt = "{:,.0f}" if metric in ("Contacts", "Avg Overall HC") else "{:,.1f}"
    st.dataframe(grid.style.format(fmt, na_rep="—"), width="stretch")
    if metric == "Worst Net FTE":
        st.caption("⚠️ The TOTAL row sums each LOB's worst week — a consolidated "
                   "figure hides which line is short. Read the per-LOB rows.")

    # ---- one chart, one axis ------------------------------------------------
    chart_df = long.groupby("Period", sort=False)[metric].sum().reindex(order) \
        .rename_axis("Period").reset_index()
    brand.chart(
        alt.Chart(chart_df).mark_bar(cornerRadius=3, opacity=.9).encode(
            x=alt.X("Period:O", sort=None, axis=alt.Axis(labelAngle=-45, title=None)),
            y=alt.Y(f"{metric}:Q", title=metric),
            color=alt.value(brand.CYAN if metric == "Contacts" else brand.VIOLET),
            tooltip=["Period", alt.Tooltip(f"{metric}:Q", format=",.1f")]),
        height=240)

    # ---- the export ---------------------------------------------------------
    st.download_button(
        f"Download the {yr} budget ({grain.lower()}, all metrics) as CSV",
        long.assign(**{"Plan year": yr, "Grain": grain}).to_csv(index=False),
        file_name=f"budget_{yr}_{grain.lower()}.csv", mime="text/csv")
    st.caption("Every figure is derived from the published plan's drivers — nothing "
               "here is entered separately, so the budget cannot drift from the plan.")
    render_budget_baseline(grain, yr)
    render_scenario_compare(grain, metric)


def render_budget_baseline(grain: str, yr: int):
    """Lock a published version as the year's official budget, and show how far
    the working plan has drifted from it (manager ask 2026-08-02)."""
    ptr = budget_baseline(yr)
    RO = not st.session_state.get("editable", False)
    # The baseline is a SHARED team file, so editing a private Sandbox copy
    # is not enough to move it — only the edit-control holder can (audit
    # 2026-10-14 #13).
    _sandbox = bool(st.session_state.get("sandbox"))

    with brand.section(
            "budget_lock", f"Budget baseline — {yr}",
            "The plan as it was committed to, held still, so the year can be "
            "measured against it."):
        if ptr:
            st.markdown(
                f"**Locked: v{ptr.get('version')} · {ptr.get('name', '')}** — "
                f"locked by {ptr.get('locked_by', '?')} "
                f"{_when(ptr.get('locked_at', ''))}"
                + (f" · _{ptr['note']}_" if ptr.get("note") else ""))
            if ptr.get("history"):
                with st.expander(f"Re-baselined {len(ptr['history'])} time(s)"):
                    # Append-only: the ORIGINAL baseline is always the first
                    # row, so a re-lock can never quietly erase the number the
                    # year was actually committed to.
                    for h in ptr["history"]:
                        st.caption(f"was v{h.get('version')} · {h.get('name', '')} "
                                   f"— {h.get('locked_by', '?')} "
                                   f"{_when(h.get('locked_at', ''))}"
                                   + (f" · {h['note']}" if h.get("note") else ""))
        else:
            st.info(f"No {yr} budget locked yet. Pick the published version that "
                    "was approved and lock it — nothing else changes, and the "
                    "version stays editable as the working plan.")

        # Only versions of THIS plan year: a 2027 snapshot cannot be 2026's
        # budget, and letting one be picked would produce a drift table whose
        # periods do not line up.
        vers = collab.changelog(SCENARIO_DIR, yr)
        if not vers:
            st.caption(f"Nothing published for {yr} yet — publish the approved "
                       "plan first, then lock it here.")
        elif RO or _sandbox:
            st.caption("Sandbox is private — leave it and take control (sidebar) "
                       "to lock or change the shared baseline." if _sandbox and not RO
                       else "Take control (sidebar) to lock or change the baseline.")
        else:
            opts = {f"v{j['version']} · {j.get('name', '')} · "
                    f"{_when(j.get('published_at', ''))}": j for j in vers}
            c1, c2 = st.columns([2, 1])
            pick = c1.selectbox("Version to lock as the budget", list(opts),
                                key="bl_pick")
            note = c2.text_input("Note (optional)", key="bl_note",
                                 placeholder="approved by Finance")
            b1, b2 = st.columns(2)
            _label = "Re-baseline the budget" if ptr else "Lock as the budget"
            _sure = True
            if ptr:
                # Re-baselining resets what "drift" means, which is the whole
                # point of having a baseline — so it takes a deliberate tick,
                # never a single stray click.
                _sure = st.checkbox(
                    f"Yes — replace v{ptr.get('version')} as the {yr} baseline",
                    key="bl_confirm")
            if b1.button(_label, width="stretch", disabled=not _sure,
                         key="bl_lock"):
                j = opts[pick]
                try:
                    collab.write_budget(SCENARIO_DIR, yr, {
                        "file": j["_file"], "version": j["version"],
                        "name": j.get("name", ""), "locked_by": st.session_state.user,
                        "locked_at": collab._iso(collab._now()), "note": note})
                except OSError as exc:
                    st.error(f"Baseline NOT changed — {exc}. Try again in a moment.")
                else:
                    st.success(f"v{j['version']} is now the {yr} budget baseline.")
                    st.session_state.pop("bl_confirm", None)  # guard every use
                    st.rerun()
            if ptr and b2.button("Clear the baseline", width="stretch",
                                 disabled=not _sure, key="bl_clear"):
                collab.clear_budget(SCENARIO_DIR, yr)
                st.success("Baseline cleared — the published version is untouched.")
                st.session_state.pop("bl_confirm", None)
                st.rerun()

    if not ptr:
        return
    got = budget_drift(grain)
    if got is None:
        st.warning("The locked budget snapshot could not be read.")
        return
    frame, meta = got
    if meta.get("misaligned"):
        st.warning(
            f"The {yr} budget was built on a "
            f"{meta['budget']['n_weeks']}-week horizon and the working plan is "
            f"{meta['working']['n_weeks']} — the periods do not line up, so a "
            "drift table would be misleading. Comparison refused.")
        return

    with brand.section("budget_drift", f"Plan vs budget — {yr} drift",
                       "Δ = working plan − budget. Positive Required FTE means "
                       "the year is asking for more people than were budgeted."):
        head = budget_drift_headline(grain)
        if head:
            _c = head["contacts"]
            _pct = ("" if np.isnan(head["contacts_pct"])
                    else f" ({head['contacts_pct']:+.1f}%)")
            brand.stat_row([
                {"label": "Contacts vs budget", "value": f"{_c:+,.0f}",
                 "sub": f"for the year{_pct}"},
                {"label": "Avg Required FTE", "value": f"{head['req']:+.1f}",
                 "sub": "more people needed" if head["req"] > 0
                        else "fewer people needed"},
                {"label": "Avg Staffed FTE", "value": f"{head['stf']:+.1f}",
                 "sub": "vs the budgeted supply"},
            ])
        show_lob = st.checkbox("Break out by line of business", key="bl_bylob")
        cols = ["Period"] + (["LOB"] if show_lob else [])
        if show_lob:
            grid = frame[cols + [f"{c} Δ" for c in BUDGET_DRIFT_COLS]]
        else:
            agg = {f"{c} Δ": "sum" for c in BUDGET_DRIFT_COLS}
            grid = frame.groupby("Period", sort=False).agg(agg).reindex(
                meta["order"]).reset_index()
        st.dataframe(grid.round(1), width="stretch", hide_index=True)
        st.download_button(
            f"Download the {yr} budget drift ({grain.lower()}) as CSV",
            frame.round(2).to_csv(index=False),
            file_name=f"budget_drift_{yr}_{grain.lower()}.csv", mime="text/csv")
        st.caption(
            f"Budget = v{meta['ptr'].get('version')}, recomputed through the same "
            "engine as the working plan — so a difference here is a real change "
            "in drivers or supply, never two systems disagreeing about arithmetic.")

    # The table above says the year moved; this one says WHY it moved.
    got_a = budget_assumption_drift()
    if got_a is None:
        return
    aframe, _ = got_a
    n_moved = int(aframe["_changed"].sum())
    with brand.section(
            "budget_assum", f"Assumptions vs budget — {yr}",
            "What we planned WITH, then and now: shrinkage, occupancy, AHT, "
            "attrition, ramp, and the weekly drivers. Locked with the version, "
            "so this is what was actually committed to."):
        if n_moved:
            st.markdown(f"**{n_moved} assumption(s) have moved since the budget "
                        "was locked.**")
        else:
            st.success("Every planning assumption still matches the budget.")
        only = st.checkbox("Show only what changed", value=True, key="bl_changed")
        show = aframe[aframe["_changed"]] if only else aframe
        if show.empty:
            st.caption("Nothing to show — tick off the filter to see every "
                       "assumption the budget locked in.")
        else:
            st.dataframe(show.drop(columns=["_changed"]), width="stretch",
                         hide_index=True)
        st.download_button(
            f"Download the {yr} assumption drift as CSV",
            aframe.drop(columns=["_changed"]).to_csv(index=False),
            file_name=f"budget_assumptions_{yr}.csv", mime="text/csv")
        st.caption(
            "**Weeks changed** counts how many of the horizon's weeks a weekly "
            "driver actually moved in — an average alone cannot tell a one-week "
            "correction from a re-plan of the whole year.")


def render_guide_page():
    st.header("Guide")
    st.caption("Task-by-task recipes, in the order they come up. The grids and "
               "sidebars also carry hover help (the small ? icons) for "
               "field-level detail.")
    if DEMO_TOUR_MD:
        with st.expander("3-minute demo tour — start here", expanded=True):
            st.markdown(DEMO_TOUR_MD)

    st.subheader("This week, right now")
    weekly_checklist()
    st.divider()

    st.subheader("Task recipes")
    for i, (title, md) in enumerate(visible_recipes()):
        with st.expander(title):
            st.markdown(md)
            target = RECIPE_PAGE.get(title)
            if target and target != st.session_state.get("nav_page"):
                _goto(target, key=f"goto_{i}")


def render_advisor_page(ro: bool):
    st.header("Hiring Advisor")
    page_help("Hiring Advisor")
    st.caption(
        "Answers two questions from the current working plan. **Specialty queues:** "
        "cover a shortfall (often an LOA) with an **interim pulled from the donor "
        "LOB** — shown with what the pull does to the donor, because interims "
        "aren't free. **Donor LOB:** when must classes start, and how big, to keep "
        "every week green — accounting for training + coaching lead time, stage "
        "attrition, and the ramp (a class is sized so even week-one grads cover "
        "the hole). Apply buttons only touch the working plan.")
    # The engine grew two supply inputs while this page was hidden — the
    # solver sizes against the Net FTE they produce, but two judgment calls
    # stay with the planner, so say them here rather than let them surprise.
    st.caption(
        "ℹ️ Two things the solver deliberately leaves to you: a shortfall "
        "caused by **Mentors** weeks is a bounded coaching window — cover it "
        "with an interim, not a permanent class. And if a recommended class "
        "will also be typed into **NH Lab HC** while nesting, remember the "
        "lab column already adds partial capacity for those weeks — sizing "
        "was computed without it, so keep the two in view together.")
    lobs = st.session_state.lobs
    names = list(lobs)
    donor = st.selectbox(
        "Donor / hiring LOB", names,
        index=names.index(_default_lob(names)) if names else 0,
        key="advisor_donor",
        help="Interims transfer out of here; new-hire classes are planned here.")

    # ---- interims for the specialty queues -----------------------------
    st.subheader("Interim coverage — specialty queues")
    any_short = False
    _past_short = []
    for name in names:
        if name == donor:
            continue
        # Elapsed short weeks are history — named, never proposed for an
        # interim (user 2026-09-04: "interims for dates that already passed").
        _pl = compute_plan(lobs[name])
        _n_past = int(((_pl["Net FTE"].to_numpy() < -0.05)
                       & _weeks_passed(_pl["Week"].tolist())).sum())
        if _n_past:
            _past_short.append(f"{name} ({_n_past})")
        for w, win in enumerate(shortfall_windows(lobs[name])):
            any_short = True
            tag = " · overlaps LOA" if win["loa_linked"] else ""
            donor_worst = donor_after_pull(lobs[donor], win["start_i"],
                                           win["end_i"], win["agents"])
            ok = donor_worst >= 0
            st.markdown(
                f"**{name}** — short **{win['depth']}** FTE, {win['start'][5:]} → "
                f"{win['end'][5:]}{tag}. Interim: **{win['agents']} agent(s)** from "
                f"{donor} for the window → {donor} worst-week Net becomes "
                f"**{donor_worst:+.1f}** "
                + ("(pull is affordable at the current plan)." if ok else
                   f"(**{donor} goes short** — pair the pull with the class plan below)."))
            if st.button(f"Apply interim: {win['agents']} → {name} "
                         f"({win['start'][5:]}–{win['end'][5:]})",
                         key=f"int_{name}_{w}", disabled=ro):
                apply_interim(name, donor, win["start_i"], win["end_i"], win["agents"])
                st.rerun()
    if not any_short:
        st.caption("No upcoming specialty shortfalls — nothing to cover.")
    if _past_short:
        st.caption("Short weeks already elapsed — history, not planned here: "
                   + ", ".join(_past_short) + ".")

    # ---- class plan for the donor LOB -----------------------------------
    st.subheader(f"New-hire class plan — {donor}")
    st.caption("Recommendations reflect the plan as it stands — apply interims "
               "first and these update to cover the backfill too.")
    nh = lobs[donor]["nh"]
    def _tmpl_default(col, fallback):
        v = pd.to_numeric(nh[col], errors="coerce").dropna() if col in nh else []
        return float(v.iloc[-1]) if len(v) else fallback
    c1, c2, c3, c4 = st.columns(4)
    template = {
        "training_wks": c1.number_input("Training wks", 1, 20,
                                        int(_tmpl_default("Training Wks", 6))),
        "coaching_wks": c2.number_input("Coaching wks", 0, 20,
                                        int(_tmpl_default("Coaching Wks", 2))),
        "training_attr": c3.number_input("Training attr %", 0.0, 50.0,
                                         _tmpl_default("Training Attr %", 10.0), 1.0),
        "coaching_attr": c4.number_input("Coaching attr %", 0.0, 50.0,
                                         _tmpl_default("Coaching Attr %", 5.0), 1.0),
    }
    da = lobs[donor]["assumptions"]
    gap = int(da.get("class_gap_weeks", 4) or 0)
    min_sz = int(da.get("class_min_size", 1) or 1)
    max_sz = int(da.get("class_max_size", 12) or 12)
    one_att = bool(da.get("one_class_at_a_time", False))
    lead = int(template["training_wks"]) + int(template["coaching_wks"])
    eff_sp = max(gap, lead) if one_att else gap
    # Hoisted out of the f-string when production ran Python 3.11 (a multi-line
    # replacement field is PEP 701, 3.12+, and this line failed the whole app's
    # parse). Production moved to 3.14 on 2026-09-04, so the constraint is gone;
    # the hoist is harmless and stays.
    cadence = f"≥ {gap} weeks between class starts" if gap else "unconstrained"
    st.caption(f"Hiring cadence: **{cadence}**"
               + (f" · **one class at a time** (pipeline {lead} wks, so starts "
                  f"effectively ≥ {eff_sp} apart)" if one_att else "")
               + f" · **class size {min_sz}–{max_sz} seats**"
               + " — set per LOB in the sidebar (external-hire pipelines and short "
               "internal ramp-ups run on different calendars). Each class is sized "
               "to carry every red week until the next slot can land grads; "
               "sub-minimum needs fold into the previous class or wait for a "
               "justifiable cohort.")
    recs, uncoverable = recommend_classes(lobs[donor], template)
    lead_u = [u for u in uncoverable if u.get("why") == "lead"]
    cad_u = [u for u in uncoverable if u.get("why") == "cadence"]
    min_u = [u for u in uncoverable if u.get("why") == "min"]
    past_u = [u for u in uncoverable if u.get("why") == "past"]
    if past_u:
        st.caption(f"{len(past_u)} short week(s) already elapsed — history, not "
                   "planned here (classes are only recommended from this week on).")
    if lead_u:
        st.warning("Shortfalls **inside the pipeline lead time from today** — a "
                   "class would have had to start already; cover with interims/OT: "
                   + ", ".join(f"{u['week'][5:]} ({u['short']} FTE)"
                               for u in lead_u))
    if cad_u:
        st.warning(f"Shortfalls **between cadence slots** — at ≥ {eff_sp} weeks "
                   "between class starts"
                   + (" (one class at a time)" if one_att else "")
                   + ", no class can land grads in time; cover with interims/OT "
                   "(or shorten the cadence in the sidebar): "
                   + ", ".join(f"{u['week'][5:]} ({u['short']} FTE)"
                               for u in cad_u))
    if min_u:
        st.warning(f"Shortfalls **below the minimum class size** ({min_sz} seats) "
                   "— not enough need for a cohort yet (slivers fold into an "
                   "earlier class when the max allows); cover with interims/OT, "
                   "or lower the minimum in the sidebar: "
                   + ", ".join(f"{u['week'][5:]} ({u['short']} FTE)"
                               for u in min_u))
    if recs:
        st.dataframe(pd.DataFrame([{
            "Start": r["Class Start Week"], "Size": r["Class Size"],
            "Grads land": r.get("lands", r["covers"]),
            "First red covered": r["covers"][5:],
            "Carries through": r.get("carries_to", r["covers"])[5:],
        } for r in recs]), hide_index=True, width="stretch")
        total = sum(r["Class Size"] for r in recs)
        st.markdown(f"**{len(recs)} class(es), {total:.0f} seats** "
                    f"(lead time {lead} wks + ramp priced in).")
        if st.button(f"Apply class plan to {donor}", disabled=ro, key="apply_classes"):
            st.session_state.lobs[donor]["nh"] = pd.concat(
                [nh, pd.DataFrame([{k: v for k, v in r.items()
                                    if k not in ("covers", "lands", "carries_to",
                                                 "_nh_i")}
                                   for r in recs])], ignore_index=True)
            st.success(f"{len(recs)} class(es) added to {donor} — review on the "
                       "Capacity Plan page, then publish.")
            st.rerun()
    else:
        st.caption(f"{donor} stays green for the rest of the horizon — no classes needed.")


def render_changelog_page():
    """Who changed what, when, and why — computed from the published versions.

    Nothing here is collected from planners: the snapshots already contain the
    complete plan, and the single-writer lock already attributes every edit
    between two versions to whoever published the later one."""
    _yr = _plan_year()
    log = collab.changelog(SCENARIO_DIR, _yr)

    with brand.section("cl_head", f"Change log — {_yr}",
                       "Every published version, and exactly which fields moved "
                       "between them. Computed from the snapshots, so it is "
                       "complete for versions published before this page existed."):
        if not log:
            st.info(f"No {_yr} versions published yet — the log starts at the "
                    "first publish.")
            return
        if len(log) < 2:
            st.info(f"Only one {_yr} version so far (v{log[0]['version']} by "
                    f"{log[0].get('author', '')}). A comparison needs two — the "
                    "log fills in from the next publish.")
            return
        st.caption("**Who** and **when** are stamped on each version. **What** "
                   "is a field-by-field diff of consecutive versions. **Why** is "
                   "the note the planner wrote at publish — the one part no "
                   "system can work out for itself.")

    # First visit of a session pays the parse (~2 s for 25 versions x 6 LOBs);
    # after that the pair cache makes it instant, and a NEW publish invalidates
    # exactly ONE pair — the other 24 stay warm.
    with st.spinner("Building the change log…"):
        frame, walked = _changelog_rows(log, CHANGELOG_MAX_VERSIONS)
    if len(log) > walked:
        st.caption(f"Showing the newest {walked} of {len(log)} published "
                   f"{_yr} versions. Older ones are still on disk and still "
                   "loadable from Version history.")

    with brand.section("cl_filter", "Filter"):
        c1, c2 = st.columns(2)
        lobs = sorted(x for x in frame["LOB"].unique() if x)
        areas = sorted(x for x in frame["Area"].unique() if x)
        pick_lob = c1.multiselect("Line of business", lobs, key="cl_lob")
        pick_area = c2.multiselect("Area", areas, key="cl_area")
    shown = frame
    if pick_lob:
        shown = shown[shown["LOB"].isin(pick_lob)]
    if pick_area:
        shown = shown[shown["Area"].isin(pick_area)]

    with brand.section("cl_table", "Every change",
                       f"{len(shown):,} row(s) across {walked} version(s)."):
        st.dataframe(shown, width="stretch", hide_index=True)
        st.download_button(
            "Download as CSV", shown.to_csv(index=False).encode("utf-8"),
            file_name=f"change-log-{_yr}.csv", mime="text/csv",
            help="The whole table as filtered, for anyone who needs it outside "
                 "the app.")

    with brand.section("cl_compare", "Compare any two versions",
                       "For a specific question — what moved between the "
                       "version we budgeted from and today's."):
        opts = {f"v{j['version']} · {j.get('name', '')} · {j.get('author', '')}": j
                for j in log}
        keys = list(opts)
        c1, c2 = st.columns(2)
        a = c1.selectbox("From", keys, index=min(1, len(keys) - 1), key="cl_from")
        b = c2.selectbox("To", keys, index=0, key="cl_to")
        ja, jb = opts[a], opts[b]
        if ja["version"] == jb["version"]:
            st.caption("Pick two different versions.")
        else:
            lo, hi = sorted((ja, jb), key=lambda j: j["version"])
            # Through the same cache — an arbitrary pair is as immutable as a
            # consecutive one, and picking the same two twice is the norm here.
            pair = _cached_version_diff(str(SCENARIO_DIR), lo["_file"], hi["_file"])
            if not pair and _cached_snapshot(str(SCENARIO_DIR), lo["_file"]) is None:
                st.warning("One of those snapshots could not be read.")
            else:
                d = pd.DataFrame(pair, columns=DIFF_COLS)
                st.caption(f"v{lo['version']} → v{hi['version']} · "
                           f"{len(d):,} field change(s)")
                if d.empty:
                    st.caption("No field-level differences between those two.")
                else:
                    st.dataframe(d, width="stretch", hide_index=True)


# Push the org-wide member spread into every LOB (sidebar edits, loaded
# scenarios, or horizon changes) before anything computes.
apply_global_members()
refresh_acd_rollup()      # after the sidebar, so this run's edits are in it

if page == "Executive View":
    render_executive_view()
elif page == "Hiring Advisor":
    render_advisor_page(RO)
elif page == "Budget":
    render_budget_page()
elif page == "Guide":
    render_guide_page()
elif page == "Real Data":
    render_real_data_page()
elif page == "ACD Shrinkage":
    render_shrinkage_page()
elif page == "Change log":
    render_changelog_page()
elif view == CONSOLIDATED:
    st.header("Consolidated — all LOBs")
    plan = consolidated_plan(st.session_state.lobs)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Required FTE", f"{plan['Required FTE'].mean():.1f}")
    c2.metric("Avg Staffed FTE", f"{plan['Staffed FTE'].mean():.1f}")
    c3.metric("Worst-Week Net FTE", f"{plan['Net FTE'].min():+.1f}")
    c4.metric("Weeks Understaffed", int((plan["Net FTE"] < 0).sum()))
    plan_chart_with_benchmarks(plan, None)

    st.subheader("Net FTE by LOB")
    by_lob = pd.DataFrame({"Week": plan["Week"]})
    for lob, d in st.session_state.lobs.items():
        by_lob[lob] = compute_plan(d)["Net FTE"].to_numpy()
    st.line_chart(by_lob.set_index("Week"))
    render_plan_grid(plan, "Consolidated totals. Select an LOB in the sidebar to edit its inputs.")
    with brand.section("attr_month_all", "Attrition — month over month, all LOBs",
                       "Recorded vs modelled departures, full-time and part-time together, "
                       "summed across every line, each counted through its own last "
                       "recorded week. Recorded = departures "
                       "+ transfers out of each line; a transfer between two lines here "
                       "lands as a transfer IN elsewhere, so read Departures for org-level "
                       "leavers. Rates are recorded × 52 ÷ start-of-week headcount; "
                       "Assumed %/yr is the headcount-weighted blend of the lines' "
                       "assumptions."):
        _mm = attrition_by_month_consolidated(st.session_state.lobs, "all")
        if _mm is not None and not _mm.empty:
            _render_month_table(_mm, "all")
        else:
            st.caption("No departures recorded on any line yet — enter them week by week "
                       "in each LOB's roster grid and the monthly view appears here.")
else:
    lob = st.session_state.lobs[view]
    page_help("Capacity Plan")
    if RO:
        # The grids below are LOCKED while read-only. They used to accept typing
        # that Take control then destroyed: acquiring the lock reloads the
        # published snapshot over the session, so a class entered while viewing
        # vanished the moment you took control (field report 2026-07-31 — the
        # symptom read as "rollover ate my new hires", but no rollover was
        # needed). The sidebar has gated every input on `RO` since day one; the
        # three grids were the hole in that rule.
        st.info("**Read-only** — take control (sidebar) to edit this plan, or "
                "open a Sandbox to try changes privately. The grids below are "
                "locked so nothing you type can be lost.")
    tab_plan, tab_inputs, tab_nh = st.tabs(["Plan", "Weekly Inputs", "New-Hire Classes"])

    with tab_inputs:
        with brand.section("demand", "Demand — weekly drivers"):
            st.caption(
                f"Editing **{view}**. Edit cells directly — the plan recalculates live. "
                "**Members** is the shared org-wide base (set in the sidebar, same for every "
                "LOB). Expected weekly calls = **Members × CPM ÷ 52** (CPM = annual "
                "**Calls Per Member**), so this LOB's **CPM** sizes its demand. "
                "Editing a week's **CPM, AHT or Shrinkage carries "
                "forward** to later weeks until you edit a later week. "
                "**Seasonality** is a weekly index (1.0 = average, 1.15 = +15%) that "
                "reshapes the year but keeps the annual total fixed — peaks pull volume "
                "from the quiet weeks. "
                "**Fcst Override** replaces the model forecast when filled; blank = model."
            )
            prev_demand = lob["demand"]
            edited_demand = stable_editor(
                prev_demand, state_key=f"demand_{view}", width="stretch", num_rows="fixed",
                disabled=True if RO else ["Week", "Members"], hide_index=True,
                column_config={
                    "Seasonality": st.column_config.NumberColumn(
                        format="%.2f", min_value=0.0,
                        help="1.0 = average week. Reshapes the year; annual total is preserved."),
                    "Members": st.column_config.NumberColumn(
                        format="localized",
                        help="Org-wide FORECAST membership (sidebar start → year-end). "
                             "Read-only here — the same series for every LOB."),
                    "Members (actual)": st.column_config.NumberColumn(
                        format="localized", min_value=0.0,
                        help="Measured membership that week. Blank = use the forecast. "
                             "Org-wide: enter it once and every LOB sees it. Filled "
                             "weeks drive the model AND the measured-CPM readout."),
                    "Fcst Override": st.column_config.NumberColumn(format="localized"),
                    "AHT (sec)": st.column_config.NumberColumn(format="localized"),
                    "Shrinkage %": st.column_config.NumberColumn(
                        min_value=0.0, max_value=99.0, format="%.2f",
                        help="Paid time that is not seat time, for THIS week. "
                             "Enter it on the week it changes — it carries "
                             "forward until you change it again, so a mid-year "
                             "revision is one edit. The sidebar value seeds a "
                             "new plan; this column is what the engine uses."),
                })
            # AHT fills like CPM (user 2026-08-03). Both are planning
            # ASSUMPTIONS held until revised — you decide handle time is 420s
            # and it stays 420s until something changes it — so they are step
            # changes, not per-week facts. Seasonality still does NOT fill: its
            # whole job is a different value every week. Same rule that took
            # the fill OFF Mentors a day earlier, applied in the other
            # direction: step changes fill, bounded events do not.
            cpm_filled = any([forward_fill_step(prev_demand, edited_demand, c)
                              for c in ("CPM", "AHT (sec)", "Shrinkage %")])
            # An own-base LOB's actual-membership entries are ITS OWN history
            # — capturing them here would overwrite the org-wide series with
            # (e.g.) business-member counts for every sharing line.
            members_changed = (False if _lob_owns_members(lob.get("assumptions"))
                               else capture_members_actual(edited_demand))
            lob["demand"] = edited_demand
            if cpm_filled or members_changed:
                st.rerun()  # redraw: carried-forward CPM, and actuals mirrored org-wide

            # Measured CPM — the entered CPM checked against reality.
            _mc = measured_cpm(view)
            if _mc is not None:
                _cpm_act, _cpm_wks = _mc
                _cpm_now = float(pd.to_numeric(edited_demand["CPM"],
                                               errors="coerce").iloc[-1] or 0)
                _enough = _cpm_wks >= CPM_MIN_WEEKS
                st.caption(
                    f"**Measured CPM** (actual contacts × 52 ÷ actual members, "
                    f"{_cpm_wks} week(s)): **{_cpm_act:.2f}** vs entered "
                    f"**{_cpm_now:.2f}** ({_cpm_act - _cpm_now:+.2f})"
                    + ("" if _enough else
                       f" — ⚠️ fewer than {CPM_MIN_WEEKS} weeks; treat as directional"))
                if st.button("Adopt measured CPM (all weeks)", disabled=RO or not _enough,
                             key=f"adopt_cpm_{view}",
                             help=f"Set every week's CPM to the measured rate. Enabled at "
                                  f"{CPM_MIN_WEEKS}+ weeks with both actual members and "
                                  f"actual contacts."):
                    lob["demand"]["CPM"] = round(float(_cpm_act), 2)
                    st.rerun()
            elif st.session_state.get("acd_weekly") is None:
                st.caption("Measured CPM needs actual contacts — load the ACD feed on "
                           "the Real Data page (and enter **Members (actual)**).")
            else:
                st.caption("Measured CPM needs **Members (actual)** weeks that overlap "
                           "the loaded actual contacts.")

            # Live readout so the planner sees the reshape is total-preserving.
            _seas = pd.to_numeric(edited_demand["Seasonality"], errors="coerce").fillna(1.0)
            if float(_seas.min()) != 1.0 or float(_seas.max()) != 1.0:
                _p = compute_plan(lob)["Model Forecast"]
                st.caption(
                    f"Seasonality active — peak week **{int(_p.max()):,}**, "
                    f"trough **{int(_p.min()):,}**, annual model total "
                    f"**{int(_p.sum()):,}** (unchanged by the index; only its shape moves).")

            with st.expander("Week-of-month seasonality profile"):
                st.caption(
                    "First week of the month runs hot? Set a relative uplift per "
                    "week-of-month position — this **generates the Seasonality column** "
                    "for you. Annual total is preserved (the index is normalized), so "
                    "these are relative lifts. Hand-tweak individual holiday weeks in the "
                    "grid afterward — regenerating overwrites the whole column.")
                wcols = st.columns(5)
                uplift = {}
                for i, c in enumerate(wcols, start=1):
                    uplift[i] = c.number_input(
                        f"WoM {i} %", -50.0, 100.0, 0.0, 1.0,
                        key=f"wom_{view}_{i}", disabled=RO)
                all_lobs = st.checkbox("Apply to all LOBs", value=False,
                                       key=f"wom_all_{view}", disabled=RO)
                if st.button("Generate Seasonality column", disabled=RO,
                             key=f"wom_apply_{view}"):
                    targets = st.session_state.lobs.values() if all_lobs else [lob]
                    for d in targets:
                        d["demand"]["Seasonality"] = wom_seasonality(
                            d["demand"]["Week"].tolist(), uplift)
                    st.success("Seasonality column generated"
                               + (" for all LOBs." if all_lobs else f" for {view}."))
                    st.rerun()

                st.divider()
                st.caption(
                    "**Or derive it from history:** each week's ACD actual volume ÷ "
                    "the average week = its index, averaged by week-of-year across the "
                    "loaded history. Self-maintaining once you export full-year actuals — "
                    "partial weeks are ignored.")
                if st.button("Derive from ACD actuals", disabled=RO,
                             key=f"seas_hist_{view}"):
                    idx, msg = derive_seasonality_from_history(
                        st.session_state.get("acd_weekly"), view,
                        lob["demand"]["Week"].tolist())
                    if idx is None:
                        st.warning(msg)
                    else:
                        lob["demand"]["Seasonality"] = idx
                        st.success(msg)
                        st.rerun()

        with brand.section("roster", "Roster — LOA, mentors, transfers, attrition, support"):
            st.caption(
                "Roster adjustments (weekly): LOA headcount, **Mentors** — agents "
                "Learning & Development is taking off the phones to coach new-hire "
                "classes (enter the number they tell you; they stay in Production HC "
                "but deliver no capacity, the same way LOA does) — net transfers in/out, "
                "**Attrition (actual)** — people who actually left that week (blank = "
                "use the modelled rate; a filled cell **replaces** it, so past weeks "
                "become truth and the walk self-corrects) — **PT Hires +/-** and "
                "**PT Attrition (actual)** for the part-time line (it walks on its "
                "own: hires land the week you enter them, recorded departures "
                "replace the part-time rate for that week) — and support staff. "
                "**LOA, Supervisors and Leads/Project carry forward** "
                "from the week you edit until you edit a later week (a sup added in Q3 "
                "is entered once). **Mentors, Transfers and PT Hires do not carry "
                "forward** — they are bounded events, so you enter the weeks they actually cover "
                "and nothing runs on past them. Support staff are informational — the "
                "plan computes their ratio rows against walking agent headcount; they "
                "never affect Net FTE.")
            prev_roster = lob["roster"]
            edited_roster = stable_editor(
                prev_roster, state_key=f"roster_{view}", width="stretch", num_rows="fixed",
                disabled=True if RO else ["Week"], hide_index=True)
            # Mentors deliberately does NOT fill (user 2026-08-02). It shipped
            # LOA-shaped a day earlier on the reasoning that a mentoring stint
            # is a step change you edit back down — using it says otherwise: a
            # class is a bounded window, so filling means every entry runs to
            # December until someone remembers to stop it, and a forgotten zero
            # understates the line all year. Closer to Transfers than to LOA.
            filled = [forward_fill_step(prev_roster, edited_roster, c)
                      for c in ("LOA", "Supervisors", "Leads/Project")]
            lob["roster"] = edited_roster
            if any(filled):
                st.rerun()  # redraw so the carried-forward cells show

    with tab_nh:
        with brand.section("nh", "New-hire classes"):
            st.caption(
                "Classes walk Training → Coaching Lab → Production with stage attrition. "
                "**Actual Grads** records what really came out of a class — a filled cell "
                "**replaces** the modelled survivor calculation (started 10, graduated 7 → "
                "7 land in production, whatever the attrition % predicted). Leave blank for "
                "classes that haven't graduated yet. To add a class, type into the empty "
                "bottom row; to remove one, select the row (left edge) and press "
                "Delete — or the trash icon.")
            lob["nh"] = stable_editor(
                lob["nh"], state_key=f"nh_{view}", width="stretch",
                # num_rows too, not just `disabled`: a dynamic editor keeps its
                # add-row affordance when disabled, so a viewer could still type
                # a class into a grid that cannot keep it.
                num_rows="fixed" if RO else "dynamic",
                disabled=RO,
                hide_index=True,
                column_config={
                    "Class Start Week": st.column_config.SelectboxColumn(
                        options=lob["demand"]["Week"].tolist()),
                    "Class Size": st.column_config.NumberColumn(
                        min_value=0.0, format="%.0f",
                        help="How many people start the class. A row with no size is "
                             "ignored until you fill it in."),
                    "Training Wks": st.column_config.NumberColumn(
                        min_value=0.0, format="%.0f", help="Weeks in training."),
                    "Coaching Wks": st.column_config.NumberColumn(
                        min_value=0.0, format="%.0f", help="Weeks in the coaching lab."),
                    "Training Attr %": st.column_config.NumberColumn(
                        min_value=0.0, max_value=100.0, format="%.1f",
                        help="Share of the class lost during training."),
                    "Coaching Attr %": st.column_config.NumberColumn(
                        min_value=0.0, max_value=100.0, format="%.1f",
                        help="Share of the survivors lost during coaching."),
                    "Actual Grads": st.column_config.NumberColumn(
                        min_value=0.0, format="%.1f",
                        help="People who actually reached production from this class. "
                             "Blank = use the Training/Coaching attrition %."),
                })
            # Say which rows the engine is IGNORING. Both skips are correct —
            # a row with no size or no pipeline length is not yet a class — but
            # they were SILENT, and a silently ignored class reads exactly like
            # a class that is being counted (audit 2026-08-12).
            _dbl = _lab_overlap_weeks(lob["roster"], lob["nh"],
                                      lob["demand"]["Week"].tolist())
            if _dbl:
                st.warning(
                    f"**NH Lab HC is still filled after a class graduated** — "
                    + ", ".join(_dbl[:4]) + ("; …" if len(_dbl) > 4 else "")
                    + ". Those people are already in Production HC from the "
                      "graduation week, so counting them in the lab as well "
                      "doubles them. Clear the lab column from the week the "
                      "class graduates.")
            _ig = _incomplete_classes(lob["nh"])
            if _ig:
                st.warning(
                    f"**{len(_ig)} class row(s) are not in the plan yet** — "
                    + "; ".join(_ig[:4])
                    + ("; …" if len(_ig) > 4 else "")
                    + ". Fill the missing cells and they start counting. Until "
                      "then they add no headcount, which is deliberate: a class "
                      "with no training length would otherwise graduate the week "
                      "it starts.")
            _wash = measured_nh_washout(lob["nh"])
            if _wash is not None:
                _act, _plan, _cls, _size = _wash
                st.caption(
                    f"Measured washout across **{_cls}** graduated class(es) "
                    f"({_size:.0f} hired): **{_act:.1f}%** vs **{_plan:.1f}%** planned "
                    f"({_act - _plan:+.1f} pts). Adjust Training/Coaching Attr % on future "
                    "classes if this keeps diverging — the app can't tell which stage lost "
                    "them, only the total.")

    plan = compute_plan(lob)
    with tab_plan:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Required FTE", f"{plan['Required FTE'].mean():.1f}")
        c2.metric("Avg Staffed FTE", f"{plan['Staffed FTE'].mean():.1f}")
        c3.metric("Worst-Week Net FTE", f"{plan['Net FTE'].min():+.1f}")
        c4.metric("Weeks Understaffed", int((plan["Net FTE"] < 0).sum()))
        plan_chart_with_benchmarks(plan, view)
        with brand.section("plan", "Plan — weeks across, metrics down"):
            render_plan_grid(
                plan_with_demand_benchmarks(plan, view),
                "Net FTE shaded red where understaffed. Actual Offered "
                "rows (+ variance vs plan) appear when the loaded ACD weeks overlap the "
                "plan horizon. **CPM (actual)** is derived, never entered: actual contacts "
                "× 52 ÷ that week's membership (the actual figure where you have entered "
                "one, the forecast spread otherwise) — compare it against **CPM (plan)** "
                "directly above. It only reads true against **full-week** exports: a week "
                "holding a single day of contacts divides a day's calls into a year, so it "
                "lands near a sixth of the real figure. "
                "In production this table is written to the shared database "
                "by the scheduled engine.")

        render_attrition_trend(plan, lob["roster"], view)

        with brand.section("recon", "Actuals & variance"):
            recon = build_reconciliation(plan, lob, view)
            if recon is not None:
                render_reconciliation(recon)
                st.caption(
                    "Plan vs. measured actuals, for weeks that overlap loaded ACD "
                    "data. **Variance = Actual − Plan** (red = actual below plan). Shrink % "
                    "compares plan *total* shrinkage to measured *in-office* only — layer OOO "
                    "on before treating them as like-for-like.")
                _partial_note(view)
            else:
                st.caption(
                    "Load the ACD export on the Real Data page to reconcile plan vs. actuals "
                    "here — one Plan / Actual / Variance row per metric.")

# Staged plan replacements run HERE — after every widget and grid has copied
# this run's edits into the plan — so their rescue sees those edits.
_run_staged_replace()
_autosave_draft()


def _render_perf_line():
    """One small sidebar caption: where THIS run's time went, measured on the
    machine that runs it. Built after a slow-share deployment felt 15 seconds
    per change while the dev estimate said 2-3 — each deployment reports its
    own numbers, the user reads four figures off the screen, and the next fix
    targets the real cost. 'script' is server-side execution only; if the
    felt delay is far above it, the remainder is the browser rendering or the
    network to it."""
    total = time.perf_counter() - _T_RUN0
    io_s, io_n = collab.IO_PERF["s"], collab.IO_PERF["n"]
    ser = st.session_state.get("_perf_draft_ser")
    bits = [f"script {total:.2f}s",
            f"share I/O {io_s:.2f}s ({io_n} op{'s' if io_n != 1 else ''})"]
    if ser is not None:
        bits.append(f"draft serialize {ser:.2f}s")
    last = collab.async_last_write(_draft_path())
    if last is None and st.session_state.get("_draft_blob"):
        bits.append("draft write: in background…")
    elif last is not None:
        secs, err = last
        bits.append("⚠ draft write FAILED" if err
                    else f"last draft write {secs:.2f}s (background)")
    st.sidebar.caption("⏱ " + " · ".join(bits))


_render_perf_line()
