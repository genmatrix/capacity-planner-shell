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
    _switch_year_plan, init_state,
)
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
    _cache, _busy, DEMAND_FILL_COLS, ROSTER_FILL_COLS, abs_step,
    GRID_LIMITS, reject_step, rejection_notice, input_problems_notice,
    week_notes_view, set_week_notes, WEEK_NOTE_MAX,
    replace_plan, take_control_clash, take_control, release_control,
    executive_view, pva_block, EV_ALL, HEAT_INK_SWITCH,
    measured_cpm_readout, adopt_measured_cpm, measured_attrition_readout,
    adopt_measured_attrition, attrition_trend_caption,
    publish_working_plan, save_whatif, restore_request, discard_draft_offer,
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
    WOM_POSITIONS, WOM_LIMITS, WOM_TITLE, WOM_CAPTION, WOM_BUTTON, WOM_ALL_LABEL,
    SEASONALITY_DERIVE_CAPTION, SEASONALITY_DERIVE_BUTTON,
    seasonality_readout, apply_wom_seasonality, derive_seasonality,
    build_status, SEAS_GEN_COL, seasonality_compare, set_seasonality_source, SL_TARGET_MAX,
    erlang_c_agents, _weekly_assumption, compute_plan, consolidated_plan, consolidated_view,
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
    attrition_by_month_consolidated, _safe_name, plan_export,
    reconciliation_export, csv_bytes, hc_budget_frame, hc_budget_leads,
    hc_budget_saved, hc_budget_compare, hc_budget_export, save_hc_budget,
    HC_BUDGET_DEFINITION, HC_BUDGET_LIMITS, HC_BUDGET_VIEWS, HC_BUDGET_DELTA,
    hc_budget_view, _model_members, _planned_cpm,
    plan_with_demand_benchmarks, build_reconciliation, _org_actual_aht,
    _org_measured_attrition, _compact, period_key, budget_table,
    BUDGET_DRIFT_COLS, budget_baseline, BUDGET_DRIVER_COLS, _num,
    _serialize_plan_scalar, _member_variant_payload, _scenario_candidates,
    _scenario_frames, _budget_headline, CHANGELOG_MAX_VERSIONS,
    changelog_view, version_compare, IMPACT_CAPTION, ERLANG_ESTIMATE_NOTE,
    display_label, DISPLAY_LABELS, CPM_DESEAS_ROW,
    BUDGET_GRAINS, BUDGET_METRICS, BUDGET_PAGE_CAPTION, budget_rollup,
    budget_lock_view, lock_budget, clear_budget_lock, budget_drift_view,
    budget_assumption_view, SCENARIO_MAX, SCENARIO_CAPTION, SCENARIO_NEED_TWO,
    member_variant_seed, MEMBER_VARIANT_NEEDS, save_member_variants,
    scenario_compare,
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
    # The action itself is the engine's (shared with the desktop app): rescue
    # unpublished edits, refuse if that fails, then replace.
    msg = replace_plan(kind, **kw)
    if msg:
        st.session_state["_replace_msg"] = msg
    st.rerun()


def _switch_year(year: int) -> None:
    """Streamlit side of a year switch: load that year's plan (engine), then
    rerun so every widget is rebuilt against it."""
    _switch_year_plan(year)
    st.rerun()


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


def _pva_html(blk: dict) -> str:
    """Draw a card's actual-vs-plan block (`engine.pva_block`): recent in ink,
    YTD muted beside it. Only SL is colour-coded — beside a 'Short — 3 wks'
    pill, red has to keep meaning UNDERSTAFFED."""
    if "empty" in blk:
        return ('<div class="cc-sec-note" style="margin-top:8px">'
                + _md_b(blk["empty"]) + '</div>')
    tones = {"short": f"color:{brand.SHORT}", "covered": f"color:{brand.COVERED}"}
    out = []
    for r in blk["rows"]:
        style = tones.get(r["tone"], "")
        now = (f'<b style="{style}">{r["now"]}</b>' if r["label"] == "SL"
               else f'<b>{r["now"]}</b>')
        ytd = ("" if r["ytd"] is None else
               f' <span style="color:{brand.MUTED}">/ {r["ytd"]}</span>')
        out.append(f'{r["label"]} {now}{ytd}{r["suffix"]}')
    return ('<div class="cc-sec-note" style="margin-top:8px">'
            + _md_b(blk["head"]) + '</div>' + "<br>".join(out))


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
    _mf, _mstate = engine._feed_source("mapping", saved)
    map_src = _mf[0] if _mf else None       # the sample only when no location is saved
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
    elif engine._feed_source("acd", saved)[1] == "sample":
        sources = [_autoload("split.csv")]
        st.warning(engine.SAMPLE_DATA_NOTE)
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
    st.header(engine.REAL_DATA_TITLE)
    page_help("Real Data")
    st.caption(engine.REAL_DATA_INTRO)
    if st.session_state.get("_rd_said"):
        _said = st.session_state.pop("_rd_said")
        (st.warning if "could not be found" in _said or _said.startswith("Not applied")
         else st.success)(_said)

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
            # parked: a message set just before a rerun is never seen
            st.session_state["_rd_said"] = engine.data_locations_result()
            st.rerun()

    # 0c — Holiday closures (field finding 2026-07-16: closed days made
    # legitimate weeks look like truncated exports) ------------------------
    with st.expander("Holiday closures"):
        st.caption(engine.CLOSURES_NOTE)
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
            _res = engine.save_closures(_txt, _wd, _sat)
            {"error": st.error, "warning": st.warning,
             "success": st.success}[_res["tone"]](_res["message"])

    # 0b — Column mapping (vendor-agnostic ingestion) ----------------------
    def _render_column_mapper(m_files, s_files):
        """Map any vendor's headers onto the app's canonical fields. Ships
        empty: the current ACD export resolves by name or alias with no
        mapping at all. Needed when a system's headers differ (e.g. a NICE IEX
        export). Renders BEFORE the feeds load, so a file whose headers don't
        match can still be fixed from here — being locked out of the mapper by
        the very file it maps was a real bug (2026-07-13)."""
        cmv = engine.column_mapping_view(m_files, s_files)
        if cmv["broken"]:
            st.error(cmv["broken"])
        with st.expander(cmv["title"], expanded=bool(cmv["broken"])):
            st.caption(cmv["note"])
            picks = {}
            for entry in cmv["feeds"]:
                st.markdown(f"**{entry['label']}**")
                if not entry["loaded"]:
                    st.caption("_No file loaded for this feed yet._")
                    continue
                ed = st.data_editor(
                    entry["frame"], hide_index=True, width="stretch",
                    disabled=["Field", "Required", "Status"],
                    key=f"fieldmap_{entry['feed']}",
                    column_config={"Source column": st.column_config.SelectboxColumn(
                        options=[""] + entry["headers"],
                        help="Pick the column in YOUR export that carries this "
                             "field. Leave blank to auto-detect.")})
                picks[entry["feed"]] = {r["Field"]: r["Source column"]
                                        for _, r in ed.iterrows()}
            if st.button("Save column mapping", key="fieldmap_save"):
                engine.save_column_mapping(cmv, picks)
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
    _mf, _mstate = engine._feed_source("mapping", saved)
    _sf, _sstate = engine._feed_source("acd", saved)
    map_src = map_up or (_mf[0] if _mf else None)   # sample only when nothing is saved
    _sample = (map_up is None and _mstate == "sample") or \
        (not st.session_state.get("s_upl") and _sstate == "sample")
    if _sample and map_src is not None:
        st.warning(engine.SAMPLE_DATA_NOTE)
    if map_src is None:
        st.session_state["acd_weekly"] = None   # nothing loaded: no old actuals left behind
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
    s_src = list(s_up) if s_up else list(_sf)
    if not s_up and s_src:
        st.caption(f"Loaded **{len(s_cfg)}** ACD file(s) from remembered location."
                   if s_cfg else "Auto-loaded **split.csv**.")
    if not s_src:
        st.session_state["acd_weekly"] = None   # nothing loaded: no old actuals left behind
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
            st.caption(engine.ACD_TOGGLES_NOTE)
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

    pva = engine.plan_vs_actuals(comb)
    comb = pva["comb"]
    if pva["truncated"]:
        st.warning(pva["truncated"])
    st.dataframe(pva["frame"].style.format(pva["formats"], na_rep="—"),
                 hide_index=True, width="stretch")
    st.caption(pva["caption"])
    st.bar_chart(pva["chart"])

    # 4 — Calibrate the model --------------------------------------------
    st.subheader("4 · Calibrate the model from measured data")
    _sample = (map_up is None and _mstate == "sample") or (not s_up and _sstate == "sample")
    _q = engine.data_quality_view(comb, _sample)
    st.markdown(f"**{_q['title']}** — {_q['line']}")
    st.dataframe(_q["frame"].style.format(_q["formats"], na_rep="—"), hide_index=True,
                 width="stretch")
    ss = st.session_state
    _pkeys = [k for k, _l in engine.MEASURE_PERIODS]
    # The pick lives in a non-widget key so it survives leaving the page.
    if "rd_period" not in ss:
        ss["rd_period"] = ss.get("_rd_period_pick") or engine.MEASURE_PERIOD_DEFAULT
    ss["_rd_period_pick"] = ss["rd_period"]
    st.selectbox(engine.MEASURE_PERIOD_LABEL, _pkeys, key="rd_period",
                 format_func=dict(engine.MEASURE_PERIODS).get, help=engine.MEASURE_PERIOD_HELP)
    cal = engine.calibration_view(comb, mapping.lobs, period=ss["rd_period"])
    meas = cal["meas"]
    # Both buttons below change the PLAN, so they follow read-only like every
    # other plan input (audit 2026-10-14 #16).
    _ro = not st.session_state.get("editable", False)
    if cal["missing"]:
        st.caption(cal["missing_note"])
        if st.button(cal["create_label"], disabled=_ro or _sample):
            st.session_state["_rd_said"] = engine.create_lobs_from_mapping(cal["missing"], meas)
            st.rerun()

    if not meas.empty:
        st.dataframe(meas.style.format(cal["formats"], na_rep="—"), width="stretch")
        st.caption(cal["basis_note"])
        st.caption(cal["shrink_note"])
        if cal["in_model"]:
            _aw = engine.apply_weeks()
            _lbl = engine.APPLY_RANGE_LABELS
            # Default: the line being viewed, if it is measured — never every
            # line. Applying to several at once is a choice the planner makes.
            if "rd_lines" not in ss or any(x not in cal["in_model"] for x in ss["rd_lines"]):
                _act = ss.get("_lob_view_kept")
                ss["rd_lines"] = [_act] if _act in cal["in_model"] else []
            for _k, _d in (("rd_from", _aw["start"]), ("rd_to", _aw["end"])):
                if ss.get(_k) not in _aw["weeks"] and not (_k in ss and ss[_k] is None and not _d):
                    ss[_k] = _d or None         # first draw, or another plan year's calendar
            r1, r2, r3 = st.columns([2, 1, 1])
            _lines = r1.multiselect(_lbl[0], cal["in_model"], key="rd_lines",
                                    placeholder="Choose the line(s) to calibrate")
            r1.button(engine.APPLY_ALL_LINES_LABEL, key="rd_all_lines",
                      on_click=lambda names=list(cal["in_model"]): ss.__setitem__("rd_lines", names))
            _from = r2.selectbox(_lbl[1], _aw["weeks"], key="rd_from",
                                 format_func=engine.week_words)
            _to = r3.selectbox(_lbl[2], _aw["weeks"], key="rd_to", format_func=engine.week_words)
            # sample data never calibrates a real plan (audit 2026-12-12, 1.6)
            _shr = st.checkbox(cal["shrink_label"], value=False, key="rd_apply_shrink",
                               help=cal["shrink_help"], disabled=_ro or _sample)
            _sel = dict(lines=list(_lines), start_week=_from or "", end_week=_to or "")
            pv = engine.calibration_preview(meas, shrink=_shr, **_sel)
            st.markdown(f"**{pv['title']}** — {pv['summary']}")
            if len(pv["frame"]):
                st.dataframe(pv["frame"].style.format(pv["formats"], na_rep="—"),
                             hide_index=True, width="stretch")
            for _n in pv["notes"]:
                st.warning(_n)
            st.caption(pv["note"])
            # The preview the planner SAW is last run's. A click is refused when
            # this run's differs from it (the plan, the data or the selection
            # moved in between) — the engine compares the token.
            _seen = ss.get("_rd_pv_token")
            if st.button(cal["apply_label"], key="rd_apply",
                         disabled=_ro or _sample or not pv["can_apply"]):
                st.session_state["_rd_said"] = engine.apply_measured(
                    meas, shrink=_shr, token=_seen or pv["token"], **_sel)
                st.rerun()
            ss["_rd_pv_token"] = pv["token"]


def render_team_status() -> tuple[bool, str]:
    """Sidebar: show the active plan + who holds edit control, and the
    take-control / take-over / sandbox buttons. Returns (editable, mode) where
    mode is 'editor' | 'sandbox' | 'viewer'."""
    user = st.session_state.user
    st.caption(f"{user}")
    # A plan published by a NEWER version of the app than this session runs:
    # the one case where two planners see different figures from one plan.
    _bw = build_status()["warning"]
    if _bw:
        st.warning(_bw)
    # Values already in the plan that the entry rules refuse today.
    _ip = input_problems_notice()
    if _ip:
        st.error(_ip)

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
            release_control(year)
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
    _act_pre, _clash = take_control_clash(year)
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
        _no = take_control(year)   # engine: lock, re-seed if the plan moved
        if _no:
            st.session_state["_replace_msg"] = _no    # shown above, next run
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
        # The name and note belong to ONE year's publish. A session holding
        # two years kept both widgets alive across the switch, so 2027 was
        # offered (and would have been published) under 2026's plan name.
        # Dropped BEFORE the widgets instantiate, which Streamlit allows.
        if st.session_state.get("_pub_form_year") != _plan_year():
            st.session_state["_pub_form_year"] = _plan_year()
            st.session_state.pop("pub_name", None)
            st.session_state.pop("pub_note", None)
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
                meta, _err = publish_working_plan(name, note, release)
                if _err:
                    st.error(_err)
                else:
                    st.success(f"Published v{meta['version']}.")
                    st.rerun()
    elif mode == "sandbox":
        st.subheader("Sandbox")
        name = st.text_input("What-if name", value="my what-if", key="sb_name")
        if st.button("Save as personal what-if", width="stretch"):
            f = save_whatif(name)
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
                _kw, _err = restore_request(j["_file"])
                if _err:
                    st.error(_err)
                else:
                    _stage_replace("restore", **_kw)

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

ALL_PAGES = ["Executive View", "Capacity Plan", engine.HIRING_SCENARIOS_PAGE, "Hiring Advisor",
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
#
# Hiring Advisor HIDDEN AGAIN 2026-12-12 (user decision): the page became
# "Hiring Scenarios" — a planner tries class changes and reads the effect, with
# no solver recommending anything. The solver, its page and its four cadence
# controls are hidden by this set, not deleted, and their checks still run.
#
# Hiring Scenarios HIDDEN 2026-12-14 (user decision: "too busy, hard to work
# through"). What the planner wanted from it now lives on the Capacity Plan
# page's New-hire classes tab: a Revised Class Size, an Actual End Date, and
# the headcount budget beside the classes. Hidden, not deleted — the page, its
# saved scenarios and its checks stay, behind CP_SHOW_ALL_PAGES=1.
HIDDEN_PAGES = (frozenset() if os.environ.get("CP_SHOW_ALL_PAGES")
                else frozenset({"Hiring Advisor", engine.HIRING_SCENARIOS_PAGE}))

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
            discard_draft_offer()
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
    st.caption(f"Plan year: **{_yr}** (weeks run Monday–Sunday; a week belongs to the year and month its Wednesday is in)")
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
                # Bytes first, then a migration-aware diff: a version saved
                # by older code (old year boundary, missing keys) never
                # byte-matches the session loaded from it.
                _unpub = not engine._draft_is_published(_serialize_lobs(), _snap_now)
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
                     "PEOPLE. Productive exits, transfers and graduating classes all "
                     "walk THIS number.")
            a["starting_hc_pt"] = st.number_input(
                "Starting HC — part-time", 0.0, 2000.0,
                float(a.get("starting_hc_pt", 0.0) or 0.0), 1.0, disabled=RO,
                key=f"as_hcpt_{view}",
                help="Part-time production agents at week 1, in PEOPLE — a "
                     "typed count, not a percentage. Walks on its own line: the "
                     "part-time attrition rate below, **PT Productive Exits (actual)** "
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
                     "**Productive Exits (actual)** cell in the roster grid use that number "
                     "instead. The readout below annualizes what you actually entered "
                     "— use it to check this assumption against reality.")
            _ro_at = measured_attrition_readout(st.session_state.lobs[view])
            st.caption(_ro_at["text"])
            if _ro_at["value"] is not None:
                if st.button("Adopt measured attrition",
                             disabled=RO or not _ro_at["can_adopt"],
                             key=f"adopt_attr_{view}",
                             help=f"Set the assumption to the annualized rate from your "
                                  f"entered weeks. Enabled at {ATTR_MIN_WEEKS}+ weeks of "
                                  f"actuals."):
                    adopt_measured_attrition(st.session_state.lobs[view], _ro_at["value"])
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
                     "departure in **PT Productive Exits (actual)** or an add in "
                     "**PT Hires +/-** on the roster grid.")
            _ro_pt = measured_attrition_readout(st.session_state.lobs[view], line="pt")
            if _ro_pt["value"] is not None:
                st.caption(_ro_pt["text"])
                if st.button("Adopt measured part-time attrition",
                             disabled=RO or not _ro_pt["can_adopt"],
                             key=f"adopt_attrpt_{view}"):
                    adopt_measured_attrition(st.session_state.lobs[view],
                                             _ro_pt["value"], line="pt")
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
                     "acts as a cap on Erlang staffing, not a divisor. "
                     + ERLANG_ESTIMATE_NOTE)
            a["req_basis"] = "erlang" if basis.startswith("Erlang") else "workload"
            if a["req_basis"] == "erlang":
                a["sl_target_pct"] = st.number_input(
                    "SL target %", 50.0, SL_TARGET_MAX,
                    min(float(a.get("sl_target_pct", 80.0)), SL_TARGET_MAX), 1.0,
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
                       "PLUS transfers out of this line (negative Productive Transfers +/-). Where "
                       "they part is where the rate assumption is wrong."):
        if df is None:
            st.caption("No departures recorded yet — enter them week by week in the "
                       "roster grid (*Productive Exits (actual)* / *PT Productive Exits (actual)*) "
                       "and the trend appears here.")
            return
        st.caption(attrition_trend_caption(df))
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
            st.caption("Every month of the year. A week counts in the month its Wednesday "
                       "falls in (the Budget page's calendar). Recorded = departures "
                       "(full-time and part-time) + transfers out of this line. "
                       "Modelled is summed over the same weeks you have recorded, so a "
                       "partial month compares like with like; Projected is the whole "
                       "month at the assumed rate, and months past your last record "
                       "carry Projected only. Rates: × 52 ÷ start-of-week headcount, "
                       "both lines.")
            _render_month_table(_mm, _safe_name(view))


def render_plan_grid(plan: pd.DataFrame, note: str, lob: str | None = None):
    grid = plan.set_index("Week").T
    # Week notes: a dot on the week's column head, the text on hover, and the
    # list under the table. `lob` None = every line's notes (consolidated).
    notes = week_notes_view(st.session_state.lobs, lob, plan["Week"].tolist())
    grid.columns = [c[5:] for c in grid.columns]

    brand.data_table(grid, int_rows=_PLAN_COUNT_ROWS, precision=_PLAN_PRECISION,
                     shade_rows={"Net FTE"}, rule_before=_PLAN_RULES,
                     row_help=_PLAN_ROW_FORMULAS, row_label=display_label,
                     col_help={w[5:]: t for w, t in notes["by_week"].items()})
    st.caption(note)
    if notes["count"]:
        st.markdown("**Week notes** (• in the table)  \n" + "  \n".join(notes["lines"]))
    if lob:
        _week_notes_editor(lob, notes)

    def shade_net(row):
        if row.name != "Net FTE":
            return [""] * len(row)
        # Pale tint + saturated ink: readable on the light Member Hall theme.
        # (Values come from brand so a palette change lands here too.)
        return ["" if pd.isna(v) else          # unknown is neither short nor covered
                f"background-color:{brand.SHORT_BG};color:{brand.SHORT};font-weight:600"
                if v < 0 else
                f"background-color:{brand.COVERED_BG};color:{brand.COVERED};font-weight:600"
                for v in row]

    # The compact table above is the reading surface; this is the same frame as
    # a real grid, for sorting, resizing and copying out to Excel. Kept rather
    # than replaced — losing copy-to-clipboard would be a downgrade dressed as
    # a restyle, and the diagnostic checks read the plan through here.
    with st.expander("Open as a sortable grid — sort, resize, copy to Excel"):
        st.dataframe(grid.rename(index=display_label)
                     .style.apply(shade_net, axis=1).format("{:,.1f}", na_rep="—"),
                     width="stretch")
        # Shape, rounding and file name are the engine's (plan_export), so
        # the desktop app writes the identical file.
        _fname, _flat = plan_export(plan, st.session_state.get("lob_view", ""),
                                    _plan_year())
        st.download_button(
            "Download this plan as CSV (weeks down — for comparing to a workbook)",
            csv_bytes(_flat), file_name=_fname, mime="text/csv",
            help="Every computed row for every week: forecast, workload, "
                 "required, the headcount walk, staffed and net. Rounded to 3 "
                 "decimals rather than the 1 shown above, so a comparison is "
                 "not chasing display rounding.")


def _week_notes_editor(lob: str, notes: dict) -> None:
    """Type a note beside any week. The grid's frame is rebuilt from the
    stored notes each run; `stable_editor` keeps the widget steady and takes
    a change made elsewhere (undo of a load, another plan) as a new base."""
    # A FIXED label: a count in it changed the expander's identity on every
    # added note, and it closed under the planner mid-entry (seen live).
    with st.expander("Week notes — add or edit"):
        st.caption("A note belongs to one week of this line and is saved with the "
                   "plan: it publishes with it and shows in the Change log. Clear "
                   f"a cell to remove a note. Up to {WEEK_NOTE_MAX} characters.")
        edited = stable_editor(
            notes["frame"], state_key=f"weeknotes_{lob}", width="stretch",
            num_rows="fixed", hide_index=True,
            disabled=True if RO else ["Week"],
            column_config={"Note": st.column_config.TextColumn(
                "Note", max_chars=WEEK_NOTE_MAX, width="large")})
        if RO:
            return
        typed = dict(zip(edited["Week"].astype(str), edited["Note"]))
        if set_week_notes(st.session_state.lobs[lob], typed):
            st.rerun()      # the table above was drawn before this grid


def plan_chart_with_benchmarks(plan: pd.DataFrame, lob: str | None):
    """The Capacity Plan's chart IS the Executive View's demand-vs-supply chart
    for this page's scope (2026-10-14) — one chart, one basis, so the two
    pages can never disagree. (The WFM feed's interval Required FTE overlay
    went with that feed on 2026-07-31.)"""
    names = [lob] if lob else list(st.session_state.lobs)
    if render_demand_supply_chart(names, plan["Week"].tolist()):
        _partial_note(lob)


def render_reconciliation(df: pd.DataFrame, lob: str = ""):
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
        _fname, _flat = reconciliation_export(df, lob, _plan_year())
        st.download_button(
            "Download this reconciliation as CSV (weeks down)",
            csv_bytes(_flat), file_name=_fname, mime="text/csv", key="recon_csv",
            help="One row per week the actuals cover; a column for each Plan, "
                 "Actual and Var row. Rounded to 3 decimals.")


def _month_axis() -> "alt.Axis":
    """Ordinal week axis labeled by month: one 'Jan/Feb/…' label on the first
    week of each month, blank otherwise — replaces 26 rotated MM-DD labels."""
    import altair as alt
    return alt.Axis(
        # +2 days = the week's Wednesday, which decides its month. UTC on
        # both sides: a date-only string parses as UTC midnight, and reading
        # it back in local time lands on the day before in US time zones.
        labelExpr="utcdate(toDate(datum.value) + 172800000) <= 7"
                  " ? utcFormat(toDate(datum.value) + 172800000, '%b') : ''",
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


def _md_b(text: str) -> str:
    """Engine wording uses Markdown bold; the HTML components want <b>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


_SPARK = {"demand": brand.DEMAND, "supply": brand.SUPPLY,
          "covered": brand.COVERED, "short": brand.SHORT, "tight": brand.TIGHT}


def _ev_tiles(tiles: list[dict]) -> list[dict]:
    return [{**t, "spark_color": _SPARK[t["spark_role"]]} if t.get("spark_role") else t
            for t in tiles]


def render_executive_view():
    # Every number, verdict and sentence on this page comes from
    # `engine.executive_view(scope)` — the desktop app draws the same dict.
    # This function only draws.
    import altair as alt
    _ALL = EV_ALL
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

    ev = executive_view(scope)
    if ev is None:                     # scoped LOB vanished mid-rerun
        st.warning(f"{_pick} is no longer in the plan.")
        return
    plans, lobs, weeks = ev["plans"], ev["lobs"], ev["weeks"]
    cons_net = ev["net"]

    st.caption(ev["caption"])
    brand.pill_row(ev["pills"])
    brand.stat_row(_ev_tiles(ev["tiles_actual"]))
    brand.stat_row(_ev_tiles(ev["tiles_plan"]))
    if ev["ref_caption"]:
        st.caption(ev["ref_caption"])

    # ---- heatmap: who is short, and when ------------------------------
    with brand.section("heat", "Net FTE heat — who & when"):
        hm_long = ev["heat"]      # engine: Net FTE, Required, Short %
        HEAT_CAP_PCT = ev["heat_cap"]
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
            _dark = (f"datum['Short %'] <= {HEAT_INK_SWITCH[0] * HEAT_CAP_PCT} || "
                     f"datum['Short %'] >= {HEAT_INK_SWITCH[1] * HEAT_CAP_PCT}")
            heat = heat + alt.Chart().transform_filter(
                "isValid(datum['Net FTE'])"         # no AHT: blank, not "NaN"
            ).mark_text(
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
    # as a mistake.
    st.markdown('<div class="cc-sec-ttl" style="margin:2px 0 8px">LOB health</div>',
                unsafe_allow_html=True)
    cols = st.columns(3)
    for i, c in enumerate(ev["cards"]):
        body = "<br>".join(_md_b(x) for x in c["lines"]) + _pva_html(c["pva"])
        with cols[i % 3]:
            brand.lob_card(c["lob"], c["subtitle"], c["pill"], c["tone"], body,
                           brand.accent_for(i))

    # ---- supply engine: is hiring keeping up with attrition? ----------
    with brand.section("supply", "Supply engine — attrition out vs. new-hire grads in"):
        sup = (ev["supply"].rename(columns=display_label)
               .melt("Week", var_name="Flow", value_name="FTE"))
        sup_chart = alt.Chart(sup).mark_bar(opacity=.9, cornerRadius=2).encode(
            x=alt.X("Week:O", sort=None, axis=_month_axis()),
            y=alt.Y("FTE:Q", title="FTE / week"),
            color=alt.Color("Flow:N",
                            scale=alt.Scale(domain=["NH Grads", display_label("Attrition")],
                                            range=[brand.COVERED, brand.SHORT]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["Week", "Flow", alt.Tooltip("FTE:Q", format="+.2f")])
        brand.chart(sup_chart + _tr if _tr is not None else sup_chart, height=180)

    # ---- service actuals vs TARGET (ACD) -------------------------------
    svc_ = ev["service"]
    if svc_ and "table" in svc_:
        with brand.section("svc", "Service level & AHT — actuals vs. plan"):
            def shade_delta(col):
                if col.name not in ("SL Δ", "AHT Δ"):
                    return [""] * len(col)
                bad_if_pos = col.name == "AHT Δ"   # heavier-than-planned AHT is bad
                return ["" if pd.isna(v)
                        else f"color:{brand.PINK}" if (v > 0) == bad_if_pos
                        else f"color:{brand.GREEN}" for v in col]

            st.dataframe(svc_["table"].style.apply(shade_delta, axis=0)
                         .format("{:,.1f}", na_rep="—")
                         .format("{:,.0f}", subset=["Contacts (act)"], na_rep="—"),
                         width="stretch")
            st.caption(svc_["caption"])
    elif svc_:
        # Actuals ARE loaded — they just belong to another year's weeks.
        st.caption(svc_["note"])

    # ---- data health band ---------------------------------------------
    with st.expander("Help with this page"):
        by_title = dict(GUIDE_SECTIONS)
        for t in PAGE_HELP["Executive View"]:
            if t in by_title:
                st.markdown(f"**{t}**")
                st.markdown(by_title[t])
        st.markdown("**Where the plan stands right now**")
        weekly_checklist(plans if scope is None else None)
        st.caption("Full task list on the Guide page.")

    brand.band("<b>Data health</b> — " + " · ".join(_md_b(b) for b in ev["health"])
               + ". " + ev["health_tail"])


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


# Which Guide recipes belong on which page. The recipes themselves live ONCE
# in GUIDE_SECTIONS — page help surfaces them in place, it never copies them.
PAGE_HELP = {
    "Executive View": ["Reading the Executive View", "Five things worth knowing"],
    "Capacity Plan": ["Every week — the plan review", "Someone goes on LOA",
                         "Mentors pulled for a new-hire class",
                         "Trying a what-if safely", "Pasting from Excel"],
    "Hiring Advisor": ["Covering a specialty shortfall with an interim",
                          "Planning hiring classes"],
    "Hiring Scenarios": ["Trying a hiring scenario"],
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
    "Trying a hiring scenario": "Hiring Scenarios",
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
                            "(roster grid → *Productive Exits (actual)*)"))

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
            # Same test the draft offer uses: bytes, then a migration-aware
            # diff, so a version saved by older code is not "unpublished".
            dirty = not engine._draft_is_published(_serialize_lobs(), snap)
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
    """Scenario compare — budget backlog item 1c. The recomputation, the Δs
    and the wording are the engine's (`scenario_compare`), shared with the
    desktop app; this draws them. The builder saves member-growth variants as
    personal what-ifs (never the shared pointer, so it works in any mode)."""
    import altair as alt
    st.divider()
    st.subheader("Scenario compare")
    st.caption(SCENARIO_CAPTION)
    msg = st.session_state.pop("_cmp_saved_msg", None)
    if msg:
        st.success(msg)

    # ---- builder: member-growth variants without three sandbox round-trips
    with st.expander("Create member-growth variants from the working plan"):
        seed = member_variant_seed()
        if seed is None:
            st.info(MEMBER_VARIANT_NEEDS)
        else:
            st.caption(seed["caption"])
            (d1, v1), (d2, v2) = seed["variants"]
            c1, c2 = st.columns(2)
            n1 = c1.text_input("Variant 1 name", d1, key="as_cmp_nm1")
            m1 = c1.number_input("Variant 1 — year-end members", 0.0, 50_000_000.0,
                                 v1, 1000.0, key="as_cmp_me1")
            n2 = c2.text_input("Variant 2 name", d2, key="as_cmp_nm2")
            m2 = c2.number_input("Variant 2 — year-end members", 0.0, 50_000_000.0,
                                 v2, 1000.0, key="as_cmp_me2")
            if st.button("Save as personal what-ifs", key="cmp_save"):
                saved = save_member_variants(((n1, m1), (n2, m2)))
                if saved:
                    st.session_state["_cmp_saved_msg"] = saved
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
    picks = st.multiselect(f"Scenarios (2–{SCENARIO_MAX})", list(cands),
                           key="cmp_picks", max_selections=SCENARIO_MAX)
    if len(picks) < 2:
        st.info(SCENARIO_NEED_TWO)
        return
    if "cmp_base" in st.session_state and st.session_state["cmp_base"] not in picks:
        del st.session_state["cmp_base"]
    base_label = st.selectbox("Base scenario (Δ reference)", picks, key="cmp_base")

    sc = scenario_compare(picks, base_label, grain, metric)
    if sc["skipped"]:
        st.warning(sc["skipped"])
    if not sc["ok"]:
        return
    st.dataframe(sc["headline"].style.format(sc["formats"], na_rep="—"),
                 width="stretch")
    st.dataframe(sc["per"].style.format(sc["format"], na_rep="—"), width="stretch")
    if sc["note"]:
        st.caption(sc["note"])
    labels = sc["labels"]
    brand.chart(
        alt.Chart(sc["chart"]).mark_bar(cornerRadius=2, opacity=.9).encode(
            x=alt.X("Period:O", sort=None, axis=alt.Axis(labelAngle=-45, title=None)),
            xOffset=alt.XOffset("Scenario:N", sort=labels),
            y=alt.Y(f"{metric}:Q", title=metric),
            color=alt.Color("Scenario:N", sort=labels,
                            scale=alt.Scale(range=brand.CATEGORICAL[:len(labels)]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Period", "Scenario",
                     alt.Tooltip(f"{metric}:Q", format=",.1f")]),
        height=260)
    fname, flat = sc["export"]
    st.download_button(sc["export_label"], flat.to_csv(index=False),
                       file_name=fname, mime="text/csv", key="cmp_csv")


def render_budget_page():
    """The figures, tiles and wording are the engine's (`budget_rollup`),
    shared with the desktop app; this page draws them."""
    import altair as alt
    yr = plan_year()
    st.header(f"Budget — {yr} volume & FTE")
    st.caption(BUDGET_PAGE_CAPTION.format(yr=yr))
    page_help("Budget")

    c1, c2 = st.columns([1, 2])
    grain = c1.radio("Grain", BUDGET_GRAINS, horizontal=True, key="budget_grain")
    metric = c2.selectbox("Metric", BUDGET_METRICS, key="budget_metric")

    roll = budget_rollup(grain, metric)
    if roll is None:
        st.info("No LOBs in the plan yet.")
        return
    if roll["no_demand"]:
        st.warning(roll["no_demand"])

    # ---- the drivers, stated up front: every number below traces to these ----
    brand.band(_md_b(roll["drivers"]))
    brand.stat_row([{**t, **({"spark_color": _SPARK[t["spark_role"]]}
                             if t.get("spark_role") else {})}
                    for t in roll["tiles"]])

    # ---- LOB × period pivot for the chosen metric ---------------------------
    st.dataframe(roll["grid"].style.format(roll["format"], na_rep="—"),
                 width="stretch")
    if roll["note"]:
        st.caption(roll["note"])

    # ---- one chart, one axis ------------------------------------------------
    brand.chart(
        alt.Chart(roll["chart"]).mark_bar(cornerRadius=3, opacity=.9).encode(
            x=alt.X("Period:O", sort=None, axis=alt.Axis(labelAngle=-45, title=None)),
            y=alt.Y(f"{metric}:Q", title=metric),
            color=alt.value(_SPARK[roll["chart_role"]]),
            tooltip=["Period", alt.Tooltip(f"{metric}:Q", format=",.1f")]),
        height=240)

    # ---- the export ---------------------------------------------------------
    fname, flat = roll["export"]
    st.download_button(roll["export_label"], flat.to_csv(index=False),
                       file_name=fname, mime="text/csv")
    st.caption(roll["caption"])
    render_headcount_budget(yr)
    render_budget_baseline(grain, yr)
    render_scenario_compare(grain, metric)


def render_headcount_budget(yr: int):
    """Typed monthly headcount budget (months down, lines across) and how the
    working plan's monthly average compares (user 2026-12-03). The figures and
    the gate are the engine's; this draws and collects."""
    with brand.section("hcbudget", f"Headcount budget — {yr}",
                       "The approved monthly average headcount, typed by month "
                       "and line, beside what the working plan carries."):
        saved = hc_budget_saved(yr) or {}
        names = list(st.session_state.lobs.keys())
        stamp = (saved.get("saved_at"), saved.get("saved_by"),
                 len(saved.get("history") or []), tuple(names))
        fkey, lkey, skey, bkey = (f"hcb_frame_{yr}", f"hcb_leads_{yr}",
                                  f"_hcb_seen_{yr}", f"_hcb_base_{yr}")
        # The ticks are ALSO kept in a plain key: Streamlit drops a widget's
        # own state when it skips a run (another page, another year), and the
        # multiselect would come back empty — leads silently out of the
        # comparison, and out of the file on the next save.
        vkey = f"_hcb_leads_val_{yr}"
        cur = st.session_state.get(fkey)
        on_file_leads = hc_budget_leads(yr)
        dirty = (cur is not None and bkey in st.session_state
                 and list(cur.columns) == names
                 and (not cur.equals(st.session_state[bkey])
                      or list(st.session_state.get(vkey, on_file_leads)) != on_file_leads))
        moved = st.session_state.get(skey) != stamp
        if cur is None or (moved and not dirty):
            on_file = hc_budget_frame(yr)
            st.session_state[fkey] = cur = on_file.copy()
            st.session_state[bkey] = on_file.copy()
            st.session_state[vkey] = list(on_file_leads)
            st.session_state[lkey] = list(on_file_leads)
            st.session_state[skey] = stamp
        elif moved:
            st.warning("The saved budget changed while you were editing "
                       f"(saved {saved.get('saved_at')} by {saved.get('saved_by')}). "
                       "Saving now replaces it with what is on your screen.")
        if lkey not in st.session_state:          # the widget was wiped: put it back
            st.session_state[lkey] = [n for n in st.session_state.get(vkey, on_file_leads)
                                      if n in names]
        can = bool(st.session_state.get("editable")) and not st.session_state.get("sandbox")
        st.caption(HC_BUDGET_DEFINITION)
        if not can:
            st.caption(f"Read-only — take edit control of {yr} to change the budget. "
                       "It is one shared file for the team, so a Sandbox cannot save it.")
        edited = stable_editor(
            cur.reset_index(), state_key=f"hcb_{yr}", width="stretch", num_rows="fixed",
            height=35 * 13 + 3,
            hide_index=True, disabled=True if not can else ["Month"],
            column_config={n: st.column_config.NumberColumn(
                min_value=HC_BUDGET_LIMITS[0], max_value=HC_BUDGET_LIMITS[1],
                format="%.1f") for n in names})
        cur = edited.set_index("Month").astype(float)
        st.session_state[fkey] = cur
        leads = st.multiselect(
            "Lines whose budget includes leads", names, key=lkey, disabled=not can,
            help="For these lines the plan side adds the Leads/Project count "
                 "to its headcount before comparing.")
        st.session_state[vkey] = list(leads)
        unsaved = ((not cur.equals(st.session_state[bkey]))
                   or list(leads) != on_file_leads)
        c1, c2 = st.columns([1, 4])
        if c1.button("Save budget", key=f"hcb_save_{yr}", type="primary",
                     disabled=not (can and unsaved)):
            rec, why = save_hc_budget(cur, leads)
            if why:
                st.error(why)
            else:
                st.session_state[bkey] = cur.copy()
                st.session_state[skey] = (rec.get("saved_at"), rec.get("saved_by"),
                                          len(rec.get("history") or []), tuple(names))
                st.rerun()
        if saved.get("saved_at"):
            c2.caption(f"Last saved {saved['saved_at']} by {saved.get('saved_by', '?')}"
                       f" · {len(saved.get('history') or [])} earlier save(s) kept in the file"
                       + (" · **unsaved changes on screen**" if unsaved else ""))
        elif unsaved:
            c2.caption("**Unsaved changes on screen.**")
        else:
            c2.caption("Nothing saved for this year yet.")

        cmp = hc_budget_compare(cur, leads, yr)
        show = st.radio("Show", HC_BUDGET_VIEWS, horizontal=True, key=f"hcb_show_{yr}")
        view, signed = hc_budget_view(cmp, show)

        def _tone(v):
            if pd.isna(v) or v < 0.05:
                return ""
            return f"color: {brand.TIGHT}; font-weight: 600"
        d_cols = [c for c in view.columns
                  if signed or (isinstance(c, tuple) and c[-1] == HC_BUDGET_DELTA)]
        sty = view.style.format("{:,.1f}", na_rep="—")
        if d_cols:
            sty = sty.format("{:+,.1f}", na_rep="—", subset=d_cols).map(_tone, subset=d_cols)
            st.caption("Difference = plan − budget. Positive (amber) = the plan carries "
                       "more people than the budget; negative = room under the budget. "
                       "None = no budget typed.")
        # tall enough for all twelve months and the year row — no inner scroll
        st.dataframe(sty, width="stretch", key=f"hcb_tbl_{yr}",
                     height=35 * (len(view) + view.columns.nlevels) + 3)
        if cmp["note"]:
            st.caption(cmp["note"])
        fname, flat = hc_budget_export(cmp, yr)
        st.download_button("Download budget vs. plan as CSV", csv_bytes(flat),
                           file_name=fname, mime="text/csv", key=f"hcb_csv_{yr}")


def render_budget_baseline(grain: str, yr: int):
    """Lock a published version as the year's official budget, and show how far
    the working plan has drifted from it (manager ask 2026-08-02). What is
    locked, who may change it, the drift and the wording are the engine's
    (`budget_lock_view`, `lock_budget`, `budget_drift_view`,
    `budget_assumption_view`), shared with the desktop app."""
    lk = budget_lock_view()
    ptr = lk["ptr"]

    with brand.section(
            "budget_lock", f"Budget baseline — {yr}",
            "The plan as it was committed to, held still, so the year can be "
            "measured against it."):
        if ptr:
            st.markdown(lk["status"])
            if lk["history"]:
                with st.expander(f"Re-baselined {len(lk['history'])} time(s)"):
                    # Append-only: the ORIGINAL baseline is always the first
                    # row, so a re-lock can never quietly erase the number the
                    # year was actually committed to.
                    for h in lk["history"]:
                        st.caption(h)
        else:
            st.info(lk["empty"])

        # Only versions of THIS plan year: a 2027 snapshot cannot be 2026's
        # budget. The baseline is a SHARED team file, so only the edit-control
        # holder may move it — a private Sandbox cannot (audit 2026-10-14 #13).
        if not lk["can"]:
            st.caption(lk["why"])
        else:
            opts = lk["options"]
            c1, c2 = st.columns([2, 1])
            pick = c1.selectbox("Version to lock as the budget", list(opts),
                                key="bl_pick")
            note = c2.text_input("Note (optional)", key="bl_note",
                                 placeholder="approved by Finance")
            b1, b2 = st.columns(2)
            _sure = True
            if ptr:
                # Re-baselining resets what "drift" means, which is the whole
                # point of having a baseline — so it takes a deliberate tick,
                # never a single stray click.
                _sure = st.checkbox(lk["confirm"], key="bl_confirm")
            if b1.button(lk["lock_label"], width="stretch", disabled=not _sure,
                         key="bl_lock"):
                ok, msg = lock_budget(opts[pick], note)
                if not ok:
                    st.error(msg)
                else:
                    st.success(msg)
                    st.session_state.pop("bl_confirm", None)  # guard every use
                    st.rerun()
            if ptr and b2.button("Clear the baseline", width="stretch",
                                 disabled=not _sure, key="bl_clear"):
                ok, msg = clear_budget_lock()
                (st.success if ok else st.error)(msg)
                if ok:
                    st.session_state.pop("bl_confirm", None)
                    st.rerun()

    if not ptr:
        return
    # The checkbox renders inside the section, but the engine needs its value
    # to build the table — read the keyed state (False before first render).
    dv = budget_drift_view(grain, bool(st.session_state.get("bl_bylob", False)))
    if dv is None:
        return
    if dv.get("problem"):
        st.warning(dv["problem"])
        return

    with brand.section("budget_drift", dv["title"], dv["note"]):
        if dv["tiles"]:
            brand.stat_row(dv["tiles"])
        st.checkbox("Break out by line of business", key="bl_bylob")
        st.dataframe(dv["grid"], width="stretch", hide_index=True)
        fname, flat = dv["export"]
        st.download_button(dv["export_label"], flat.to_csv(index=False),
                           file_name=fname, mime="text/csv")
        st.caption(dv["caption"])

    # The table above says the year moved; this one says WHY it moved.
    av = budget_assumption_view(bool(st.session_state.get("bl_changed", True)))
    if av is None:
        return
    with brand.section("budget_assum", av["title"], av["note"]):
        if av["moved"]:
            st.markdown(av["headline"])
        else:
            st.success(av["headline"])
        st.checkbox("Show only what changed", value=True, key="bl_changed")
        if av["grid"].empty:
            st.caption(av["empty"])
        else:
            st.dataframe(av["grid"], width="stretch", hide_index=True)
        fname, flat = av["export"]
        st.download_button(av["export_label"], flat.to_csv(index=False),
                           file_name=fname, mime="text/csv")
        st.caption(av["caption"])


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
    """Draws `engine.advisor_view` — the desktop page draws the same dict."""
    st.header("Hiring Advisor")
    page_help("Hiring Advisor")
    st.caption(engine.ADVISOR_INTRO)
    st.caption(engine.ADVISOR_CAVEATS)
    lobs = st.session_state.lobs
    names = list(lobs)
    donor = st.selectbox(
        engine.ADVISOR_DONOR_LABEL, names,
        index=names.index(_default_lob(names)) if names else 0,
        key="advisor_donor", help=engine.ADVISOR_DONOR_HELP)
    if not names:
        return
    seed = engine.advisor_template(donor)
    # Interims first: they do not depend on the class template, and the page
    # has always shown them above its inputs.
    slot = st.container()
    st.subheader(f"New-hire class plan — {donor}")
    st.caption(engine.ADVISOR_CLASS_NOTE)
    template = {}
    for col, f in zip(st.columns(len(engine.ADVISOR_TEMPLATE_FIELDS)),
                      engine.ADVISOR_TEMPLATE_FIELDS):
        if f["kind"] == "int":
            template[f["key"]] = col.number_input(f["label"], f["min"], f["max"],
                                                  int(seed[f["key"]]))
        else:
            template[f["key"]] = col.number_input(f["label"], f["min"], f["max"],
                                                  float(seed[f["key"]]), f["step"])
    av = engine.advisor_view(donor, template)

    with slot:
        st.subheader(av["interim_title"])
        for it in av["interims"]:
            st.markdown(it["text"])
            if st.button(it["button"], key=f"int_{it['lob']}_{it['n']}", disabled=ro):
                apply_interim(it["lob"], donor, it["start_i"], it["end_i"], it["agents"])
                st.rerun()
        if av["interims_none"]:
            st.caption(av["interims_none"])
        if av["past_short"]:
            st.caption(av["past_short"])

    st.caption(av["cadence"])
    if av["past_note"]:
        st.caption(av["past_note"])
    for w in av["warnings"]:
        st.warning(w)
    if av["recs"]:
        st.dataframe(av["frame"], hide_index=True, width="stretch")
        st.markdown(av["summary"])
        if st.button(av["apply_label"], disabled=ro, key="apply_classes"):
            st.success(engine.apply_class_plan(donor, av["recs"]))
            st.rerun()
    else:
        st.caption(av["none"])


def _hs_keys(lob: str) -> tuple[str, str]:
    # 'as_' so a plan load drops them (`_purge_assumption_widgets`): a scenario
    # started on one plan is not carried onto another.
    # ...and the plan YEAR is in the key: a scenario belongs to one calendar.
    y = engine.plan_year()
    return f"as_hs_scen_{y}_{lob}", f"as_hs_seed_{y}_{lob}"


def _hs_act(lob: str, what: str) -> None:
    """A scenario shortcut, run as a button callback: it changes the scenario
    copy before the script draws, so the grid re-seeds from it this run."""
    ss = st.session_state
    k_scen, _k = _hs_keys(lob)
    if what == "add":
        ss[k_scen], ss["_hs_said"] = engine.scenario_add_seats(
            ss[k_scen], ss.get("hs_seats", 0), lob)
    elif what == "new":
        ss[k_scen], ss["_hs_said"] = engine.scenario_new_class(ss[k_scen], lob)
    elif what == "reset":
        ss.get("_hs_loaded", {}).pop(f"{engine.plan_year()}|{lob}", None)
        ss[k_scen] = engine.scenario_classes(lob)
        ss["_hs_said"] = "Scenario reset to the plan's classes."
    elif what in ("move", "dup"):
        rows = [int(str(x).split(" · ")[0].replace("Row ", "")) - 1 for x in ss.get("hs_rows", [])]
        if what == "move":
            ss[k_scen], ss["_hs_said"] = engine.scenario_shift(
                ss[k_scen], rows, ss.get("hs_shift", 0), lob)
        else:
            ss[k_scen], ss["_hs_said"] = engine.scenario_duplicate(ss[k_scen], rows, lob)
        ss["hs_rows"] = []
    elif what in ("save", "load", "delete"):
        saved = ss.setdefault("_hs_saved", {})
        key = f"{engine.plan_year()}|{lob}"
        if what == "save":
            name = ss.get("hs_name") or ""       # typed only: never the one selected
            new, ss["_hs_said"], ok = engine.scenario_save(
                saved.get(key, []), name, ss[k_scen], base=engine.scenario_classes(lob))
            if ok:
                saved[key] = new
                ss["_hs_said"] += _hs_store(lob, new)
                ss["hs_name"], ss["hs_pick"] = "", " ".join(str(name).split())
        elif what == "load":
            sc = next((s for s in saved.get(key, []) if s["name"] == ss.get("hs_pick")), None)
            if sc is not None:
                ss[k_scen] = sc["classes"].copy()    # a copy: edits never change the saved one
                # which saved scenario the table came from, and the plan classes
                # it was saved against — Apply checks the plan has not moved on
                ss.setdefault("_hs_loaded", {})[key] = {"name": sc["name"],
                                                        "base": sc.get("base")}
                ss["_hs_said"] = (f"'{sc['name']}' loaded into the class table — nothing is "
                                  "applied yet.")
        else:
            _n = len(saved.get(key, []))
            saved[key], ss["_hs_said"] = engine.scenario_delete(saved.get(key, []),
                                                                ss.get("hs_pick"))
            if len(saved[key]) < _n:
                ss["_hs_said"] += _hs_store(lob, saved[key])


def _hs_hydrate(force: bool = False) -> bool:
    """This user's saved hiring scenarios for the plan year, read from disk
    ONCE per session (never at startup). True once the file HAS been read. A
    read that failed is tried again at most every 30 s, or at once before a
    write — until it succeeds nothing is written (`engine.hiring_saved_write`
    replaces what the file shows for a line with what the session shows)."""
    ss, yr = st.session_state, engine.plan_year()
    if yr in ss.setdefault("_hs_disk_years", []):
        return True
    tried = ss.setdefault("_hs_disk_tried", {})
    if not force and time.monotonic() - tried.get(yr, -1e9) < 30.0:
        return False
    tried[yr] = time.monotonic()
    got = engine.hiring_saved_read()
    if got["state"] != "unreachable":
        ss["_hs_disk_years"].append(yr)
        saved = ss.setdefault("_hs_saved", {})
        for line, entries in got["lines"].items():
            saved[f"{yr}|{line}"] = engine.hiring_saved_merge(saved.get(f"{yr}|{line}", []),
                                                              entries)
    if got["note"]:
        ss["_hs_disk_note"] = got["note"]
    return yr in ss["_hs_disk_years"]


def _hs_store(lob: str, entries: list) -> str:
    if not _hs_hydrate(force=True):
        return engine.SCENARIO_NOT_KEPT.format(what="read")
    saved = st.session_state["_hs_saved"]
    key = f"{engine.plan_year()}|{lob}"
    return engine.hiring_saved_write(lob, saved.get(key, entries))


def render_scenarios_page(ro: bool):
    """Draws `engine.hiring_scenario_view` — the desktop page draws the same dict.

    The class table here is a private COPY, so it stays editable for a viewer;
    only Apply changes the plan, and only Apply is gated on `ro`."""
    import altair as alt
    ss = st.session_state
    st.header(engine.HIRING_SCENARIOS_PAGE)
    page_help(engine.HIRING_SCENARIOS_PAGE)
    st.caption(engine.HIRING_SCENARIOS_INTRO)
    names = list(ss.lobs)
    if not names:
        return
    lob = st.selectbox("Line of business", names, index=names.index(_default_lob(names)),
                       key="hs_lob")
    k_scen, k_seed = _hs_keys(lob)
    plan_now = engine.scenario_classes(lob)
    if k_scen not in ss or k_seed not in ss:
        ss[k_scen], ss[k_seed] = plan_now.copy(), plan_now.copy()
    elif not ss[k_seed].equals(plan_now):
        # The plan's own classes moved under the scenario (an edit on Capacity
        # Plan, an apply, a colleague's version): start again from them.
        was_edited = not engine._scenario_clean(ss[k_scen], plan_now.columns).equals(ss[k_seed]) \
            and not engine._scenario_clean(ss[k_scen], plan_now.columns).equals(plan_now)
        ss[k_scen], ss[k_seed] = plan_now.copy(), plan_now.copy()
        ss.get("_hs_loaded", {}).pop(f"{engine.plan_year()}|{lob}", None)
        if was_edited:
            st.info("The plan's classes changed, so the scenario was reset to them.")
    if ss.get("_hs_said"):
        _said = ss.pop("_hs_said")
        (st.warning if _said.startswith(("Not applied", "Not saved", "No ",
                                         "The scenario matches"))
         else st.success)(_said)

    st.subheader(f"Classes — {lob}")
    st.caption(engine.SCENARIO_CLASSES_NOTE)
    c1, c2, c3, c4 = st.columns([1.2, 1.6, 1, 1.4], vertical_alignment="bottom")
    c1.number_input("Seats", -500, 500, 0, 1, key="hs_seats", help=engine.SCENARIO_ADD_HELP)
    c2.button(engine.SCENARIO_ADD_LABEL, key="hs_add", on_click=_hs_act, args=(lob, "add"))
    c3.button(engine.SCENARIO_NEW_CLASS_LABEL, key="hs_new", on_click=_hs_act, args=(lob, "new"))
    c4.button(engine.SCENARIO_RESET_LABEL, key="hs_reset", on_click=_hs_act,
              args=(lob, "reset"))
    ss[k_scen] = stable_editor(
        ss[k_scen], state_key=f"hs_{engine.plan_year()}_{lob}", width="stretch",
        num_rows="dynamic",
        hide_index=True,
        column_config={
            "Class Start Week": st.column_config.SelectboxColumn(
                options=ss.lobs[lob]["demand"]["Week"].tolist()),
            "Class Size": st.column_config.NumberColumn(min_value=0.0, format="%.0f"),
            "Training Wks": st.column_config.NumberColumn(min_value=0.0, format="%.0f"),
            "Coaching Wks": st.column_config.NumberColumn(min_value=0.0, format="%.0f"),
            "Training Attr %": st.column_config.NumberColumn(
                min_value=0.0, max_value=100.0, format="%.1f"),
            "Coaching Attr %": st.column_config.NumberColumn(
                min_value=0.0, max_value=100.0, format="%.1f"),
            "Actual Grads": st.column_config.NumberColumn(min_value=0.0, format="%.1f"),
        })
    with st.expander("Move or duplicate classes"):
        _cl = engine._scenario_clean(ss[k_scen], plan_now.columns, keep_blank=True)
        _opts = [f"Row {i + 1} · {r['Class Start Week'] or 'no start week'} · "
                 f"{0 if pd.isna(r['Class Size']) else r['Class Size']:g} seats"
                 for i, r in _cl.iterrows() if not r.isna().all()]
        if any(x not in _opts for x in ss.get("hs_rows", [])) or ss.get("_hs_rows_lob") != lob:
            ss["hs_rows"] = []              # the table moved under an old pick, or another line
        ss["_hs_rows_lob"] = lob
        m1, m2, m3, m4 = st.columns([2.4, 1, 1.4, 1.6], vertical_alignment="bottom")
        m1.multiselect("Classes", _opts, key="hs_rows")
        m2.number_input("Weeks", -26, 26, 4, 1, key="hs_shift", help=engine.SCENARIO_MOVE_HELP)
        m3.button(engine.SCENARIO_MOVE_LABEL, key="hs_move", on_click=_hs_act,
                  args=(lob, "move"))
        m4.button(engine.SCENARIO_DUP_LABEL, key="hs_dup", on_click=_hs_act, args=(lob, "dup"))
    _wkeys = [k for k, _l in engine.SCENARIO_WINDOWS]
    _wnow = engine.scenario_window(ss.lobs[lob]["demand"]["Week"].astype(str).tolist())["key"]
    # The pick lives in a NON-widget key: a keyed widget's own state is dropped
    # whenever the page is not drawn, and the choice went back to the default.
    if "hs_window" not in ss:
        ss["hs_window"] = ss.get("_hs_window_pick") or _wnow
    ss["_hs_window_pick"] = ss["hs_window"]
    sv = engine.hiring_scenario_view(lob, ss[k_scen], window=ss["hs_window"])
    for why in sv["skipped"]:
        st.warning(why)
    # Apply sits with the table it applies (UX review 2026-12-12)
    # A scenario saved against OLDER plan classes: show what applying would
    # replace, and require a tick. The engine refuses without it.
    _ld = ss.get("_hs_loaded", {}).get(f"{engine.plan_year()}|{lob}")
    _base = _ld["base"] if _ld else None
    _rv = engine.scenario_apply_review(lob, ss[k_scen], _base)
    _need = _rv["needs_confirm"] and sv["changed"]
    _ck = f"hs_confirm_{_rv['id']}"
    if _need:
        st.warning(_rv["text"])
        st.dataframe(_rv["frame"], hide_index=True, width="stretch", key="hs_review")
        # keyed to THIS review: a tick for one line or scenario, or for a
        # review that has since changed, never enables another Apply
        st.checkbox(_rv["confirm_label"], key=_ck, disabled=ro)
    if st.button(engine.SCENARIO_APPLY_LABEL, key="hs_apply", type="primary",
                 disabled=ro or not sv["can_apply"] or (_need and not ss.get(_ck))):
        _res = engine.apply_hiring_scenario(lob, ss[k_scen], base=_base,
                                            confirmed=bool(ss.get(_ck)))
        ss["_hs_said"] = _res["message"]
        if _res["ok"]:
            ss.get("_hs_loaded", {}).pop(f"{engine.plan_year()}|{lob}", None)
        st.rerun()
    if ro:
        st.caption("Applying needs edit control or a Sandbox; the scenario itself is yours to "
                   "change either way.")
    elif sv["problems"]:
        st.caption("Fix or remove the classes named above before applying.")
    elif sv["changed"]:
        st.caption("Not applied yet — the plan is unchanged until you apply.")

    # ---- named alternatives, side by side (kept on disk per user; NOT 'as_' keyed, so
    # a plan reload keeps them — they are class tables, compared with whatever
    # the working plan is now) ----
    st.subheader(engine.SCENARIO_COMPARE_TITLE)
    st.caption(engine.SCENARIO_COMPARE_NOTE)
    # this user's saved scenarios for the year: read from disk ONCE per session
    _hs_hydrate()
    if ss.get("_hs_disk_note"):
        st.warning(ss.pop("_hs_disk_note"))
    _saved = ss.get("_hs_saved", {}).get(f"{engine.plan_year()}|{lob}", [])
    _names = [sc["name"] for sc in _saved]
    if ss.get("hs_pick") not in _names:
        ss["hs_pick"] = _names[0] if _names else None
    s1, s2, s3, s4, s5 = st.columns([2, 1, 2, 1, 1], vertical_alignment="bottom")
    s1.text_input(engine.SCENARIO_NAME_LABEL, key="hs_name", max_chars=engine.SCENARIO_NAME_MAX)
    s2.button(engine.SCENARIO_SAVE_LABEL, key="hs_save", on_click=_hs_act, args=(lob, "save"))
    if _names:
        s3.selectbox("Saved scenarios", _names, key="hs_pick")
        s4.button(engine.SCENARIO_LOAD_LABEL, key="hs_load", on_click=_hs_act,
                  args=(lob, "load"))
        s5.button(engine.SCENARIO_DELETE_LABEL, key="hs_delete", on_click=_hs_act,
                  args=(lob, "delete"))
        cmp = engine.hiring_scenario_compare(lob, _saved, ss[k_scen], window=ss["hs_window"])
        st.markdown(f"{cmp['status']} {cmp['window_note']}")
        st.dataframe(cmp["frame"], hide_index=True, width="stretch", key="hs_compare")
        for _n in cmp["notes"]:
            st.warning(_n)
        st.download_button("Export CSV", engine.csv_bytes(cmp["export"][1]),
                           file_name=cmp["export"][0], mime="text/csv", key="hs_cmp_csv")

    st.subheader("Staffing")
    st.selectbox(engine.SCENARIO_WINDOW_LABEL, _wkeys, key="hs_window",
                 format_func=dict(engine.SCENARIO_WINDOWS).get, help=engine.SCENARIO_WINDOW_HELP)
    st.caption(sv["window"]["note"])
    st.markdown(sv["headline"])
    if sv["gaps_note"]:
        st.warning(sv["gaps_note"])
    st.dataframe(sv["facts"], hide_index=True, width="stretch", key="hs_facts")
    ch = sv["chart"]
    long = pd.concat([
        pd.DataFrame({"Week": ch["weeks"], "FTE": ch["required"], "Series": "Required FTE"}),
        pd.DataFrame({"Week": ch["weeks"], "FTE": ch["staffed_plan"],
                      "Series": "Staffed FTE — plan now"}),
        pd.DataFrame({"Week": ch["weeks"], "FTE": ch["staffed_scenario"],
                      "Series": "Staffed FTE — scenario"})], ignore_index=True)
    long["Week"] = pd.to_datetime(long["Week"])
    order = ["Required FTE", "Staffed FTE — plan now", "Staffed FTE — scenario"]
    brand.chart(
        alt.Chart(long).mark_line(strokeWidth=2).encode(
            x=alt.X("Week:T", title=None),
            y=alt.Y("FTE:Q", title="FTE", scale=alt.Scale(zero=False)),
            color=alt.Color("Series:N", sort=order, title=None,
                            scale=alt.Scale(domain=order,
                                            range=[brand.DEMAND, brand.MUTED, brand.SUPPLY]),
                            legend=alt.Legend(orient="top")),
            strokeDash=alt.StrokeDash("Series:N", sort=order, legend=None,
                                      scale=alt.Scale(domain=order,
                                                      range=[[1, 0], [5, 4], [1, 0]])),
            tooltip=[alt.Tooltip("Week:T", format="%b %d"), "Series:N",
                     alt.Tooltip("FTE:Q", format=",.1f")]),
        height=280)

    st.subheader("Class timeline")
    st.caption(sv["timeline_note"])
    st.dataframe(sv["timeline"].style.format(sv["timeline_formats"], na_rep="—"),
                 hide_index=True, width="stretch", key="hs_timeline")

    st.subheader("Headcount against budget")
    st.markdown(sv["budget_line"])
    for n in sv["budget_notes"]:
        st.caption(n)
    over = set(sv["over_months"])

    def _amber(row):
        return [f"color:{brand.AMBER_LT};font-weight:600"
                if (c == "Scenario − budget" and row.name in over) else "" for c in row.index]
    st.dataframe(sv["budget"].style.format(sv["budget_formats"], na_rep="—")
                 .apply(_amber, axis=1), width="stretch", key="hs_budget")
    st.caption(sv["definition"])
    with st.expander("Week by week"):
        st.dataframe(sv["weekly"].style.format(sv["weekly_formats"], na_rep="—"),
                     hide_index=True, width="stretch", key="hs_weekly")



def _impact_table(imp: dict, key: str) -> None:
    """A staffing-impact frame, printed with the engine's formats."""
    f = imp["frame"]
    if f.empty:
        return
    st.dataframe(f.style.format(imp["formats"], na_rep="—"), width="stretch",
                 hide_index=True, key=key)


def render_changelog_page():
    """Who changed what, when, and why — and what it did to the staffing
    position. Computed from the published versions by `engine.changelog_view`;
    this function only draws (the desktop app draws the same dict)."""
    # The filters are read from session state BEFORE their widgets render,
    # because the engine builds the table.
    with st.spinner("Building the change log…"):
        cv = changelog_view(st.session_state.get("cl_lob") or None,
                            st.session_state.get("cl_area") or None)

    with brand.section("cl_head", cv["title"],
                       "Every published version, exactly which fields moved "
                       "between them, and what that did to the staffing "
                       "position. Computed from the snapshots, so it is "
                       "complete for versions published before this page existed."):
        w = cv["working"]
        if w is not None and w["changes"]:
            st.markdown(w["headline"])
            _impact_table(w, "cl_imp_working")
        if cv["status"] != "ok":
            st.info(cv["message"])
            return
        st.caption(cv["intro"])
    if cv["cap_note"]:
        st.caption(cv["cap_note"])

    with brand.section("cl_impact", "Staffing impact by revision", IMPACT_CAPTION):
        for n, r in enumerate(cv["revisions"]):
            st.markdown(f"**{r['version']}** · {r['when']} · {r['who']} — {r['why']}  \n"
                        f"{r['headline']}")
            st.caption(f"{r['changes']:,} field change(s) since {r['from']}.")
            if not r["frame"].empty:
                with st.expander(f"{r['version']}: before and after, by line",
                                 expanded=(n == 0)):
                    _impact_table(r, f"cl_imp_{r['file']}")

    with brand.section("cl_filter", "Filter"):
        c1, c2 = st.columns(2)
        c1.multiselect("Line of business", cv["lob_options"], key="cl_lob")
        c2.multiselect("Area", cv["area_options"], key="cl_area")

    with brand.section("cl_table", "Every change", cv["table_note"]):
        st.dataframe(cv["frame"], width="stretch", hide_index=True)
        fname, frame = cv["export"]
        st.download_button(
            "Download as CSV", csv_bytes(frame), file_name=fname, mime="text/csv",
            help="The whole table as filtered, for anyone who needs it outside "
                 "the app.")

    with brand.section("cl_compare", "Compare any two versions",
                       "For a specific question — what moved between the "
                       "version we budgeted from and today's."):
        keys = list(cv["version_labels"])
        c1, c2 = st.columns(2)
        a = c1.selectbox("From", keys, index=min(1, len(keys) - 1), key="cl_from")
        b = c2.selectbox("To", keys, index=0, key="cl_to")
        vc = version_compare(cv["version_labels"][a], cv["version_labels"][b])
        if not vc["ok"]:
            (st.caption if "Pick" in vc["caption"] else st.warning)(vc["caption"])
        else:
            st.caption(vc["caption"])
            st.markdown(vc["impact"]["headline"])
            _impact_table(vc["impact"], "cl_imp_compare")
            if not vc["frame"].empty:
                st.dataframe(vc["frame"], width="stretch", hide_index=True)


# Push the org-wide member spread into every LOB (sidebar edits, loaded
# scenarios, or horizon changes) before anything computes.
apply_global_members()
refresh_acd_rollup()      # after the sidebar, so this run's edits are in it

if page == "Executive View":
    render_executive_view()
elif page == "Hiring Advisor":
    render_advisor_page(RO)
elif page == engine.HIRING_SCENARIOS_PAGE:
    render_scenarios_page(RO)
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
    _cplans = {n: compute_plan(d) for n, d in st.session_state.lobs.items()}
    plan = consolidated_view(st.session_state.lobs, _cplans)
    _cn = engine.consolidated_notes(st.session_state.lobs, _cplans)
    if _cn["warning"]:
        st.warning(_cn["warning"])
    c1, c2, c3, c4 = st.columns(4)
    _ch = engine.consolidated_headline(plan)
    c1.metric("Avg Required FTE", _ch["avg_required"])
    c2.metric("Avg Staffed FTE", _ch["avg_staffed"])
    c3.metric("Worst-Week Net FTE", _ch["worst_net"])
    c4.metric("Weeks Understaffed", _ch["weeks_short"])
    if _cn["exposure"]:
        st.markdown(_cn["exposure"])
    plan_chart_with_benchmarks(plan, None)
    # What is behind one week of the totals: each line's own position.
    _bw = plan["Week"].astype(str).tolist()
    if st.session_state.get("cons_week") not in _bw:
        st.session_state["cons_week"] = engine.consolidated_breakdown(
            st.session_state.lobs, _cplans)["week"]      # the worst known week
    st.selectbox(engine.BREAKDOWN_LABEL, _bw, key="cons_week", format_func=engine.week_words)
    _bd = engine.consolidated_breakdown(st.session_state.lobs, _cplans,
                                        st.session_state["cons_week"])
    st.markdown(_bd["text"])
    st.dataframe(_bd["shown"], hide_index=True, width="stretch", key="cons_breakdown")

    st.subheader("Net FTE by LOB")
    by_lob = pd.DataFrame({"Week": plan["Week"]})
    for lob, d in st.session_state.lobs.items():
        by_lob[lob] = compute_plan(d)["Net FTE"].to_numpy()
    st.line_chart(by_lob.set_index("Week"))
    render_plan_grid(plan, engine.CONSOLIDATED_NOTE)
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
    # A refused cell is said on the NEXT run (the grid has to redraw first),
    # above the tabs so it is seen whichever one is open.
    if st.session_state.get(f"_grid_said_{view}"):
        st.warning(st.session_state.pop(f"_grid_said_{view}"))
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
                disabled=True if RO else ["Week", "Members", SEAS_GEN_COL], hide_index=True,
                column_config={
                    "Seasonality": st.column_config.NumberColumn(
                        format="%.2f", min_value=0.0,
                        help="1.0 = average week. Reshapes the year; annual total is "
                             "preserved. This is the column you TYPE; the seasonality "
                             "profile below says whether the plan uses it or the "
                             "generated one."),
                    SEAS_GEN_COL: st.column_config.NumberColumn(
                        format="%.2f",
                        help="Filled by the week-of-month profile or Derive from ACD "
                             "actuals. Read-only. Blank until one of them is used."),
                    "Members": st.column_config.NumberColumn(
                        format="localized",
                        help="Org-wide FORECAST membership (sidebar start → year-end). "
                             "Read-only here — the same series for every LOB."),
                    "Members (actual)": st.column_config.NumberColumn(
                        format="localized", min_value=0.0,
                        help="Measured membership that week. Blank = use the forecast. "
                             "Org-wide: enter it once and every LOB sees it. Filled "
                             "weeks drive the model AND the measured-CPM readout."),
                    "CPM": st.column_config.NumberColumn(min_value=0.0),
                    "Fcst Override": st.column_config.NumberColumn(
                        format="localized", min_value=0.0),
                    "AHT (sec)": st.column_config.NumberColumn(
                        format="localized", min_value=0.0),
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
            # Refused cells go back to what they held BEFORE the carry-forward
            # below, so a refused value is never carried either.
            _bad = reject_step(prev_demand, edited_demand, "demand")
            if _bad:
                st.session_state[f"_grid_said_{view}"] = rejection_notice(
                    _bad, edited_demand["Week"])
            cpm_filled = any([forward_fill_step(prev_demand, edited_demand, c)
                              for c in DEMAND_FILL_COLS])
            # An own-base LOB's actual-membership entries are ITS OWN history
            # — capturing them here would overwrite the org-wide series with
            # (e.g.) business-member counts for every sharing line.
            members_changed = (False if _lob_owns_members(lob.get("assumptions"))
                               else capture_members_actual(edited_demand))
            lob["demand"] = edited_demand
            if cpm_filled or members_changed or _bad:
                st.rerun()  # redraw: carried-forward CPM, and actuals mirrored org-wide

            # Measured CPM — the entered CPM checked against reality.
            _ro_cpm = measured_cpm_readout(view)      # engine: one wording, both apps
            st.caption(_ro_cpm["text"])
            if _ro_cpm["value"] is not None:
                if st.button("Adopt measured CPM (all weeks)",
                             disabled=RO or not _ro_cpm["can_adopt"],
                             key=f"adopt_cpm_{view}",
                             help=f"Set every week's CPM to the measured rate. Enabled at "
                                  f"{CPM_MIN_WEEKS}+ weeks with both actual members and "
                                  f"actual contacts."):
                    adopt_measured_cpm(lob, _ro_cpm["value"])
                    st.rerun()

            # Live readout so the planner sees the reshape is total-preserving.
            _seas_txt = seasonality_readout(lob)      # engine: one wording, both apps
            if _seas_txt:
                st.caption(_seas_txt)

            with st.expander(WOM_TITLE):
                # Typed vs generated: which one the plan uses, how far apart
                # they are, and a button to switch (a BUTTON, not a radio: the
                # source is also written by the generate tools, and a widget
                # written from two directions is the two-clicks trap).
                # A message from the click that caused this rerun (st.success
                # followed by st.rerun() is never seen).
                _said = st.session_state.pop(f"_seas_said_{view}", None)
                if _said:
                    st.success(_said)
                _cmp = seasonality_compare(lob)
                st.caption(_cmp["text"])
                if _cmp["frame"] is not None:
                    if st.button(_cmp["switch_label"], disabled=RO,
                                 key=f"seas_switch_{view}"):
                        _ok, _msg = set_seasonality_source(view, _cmp["switch_to"])
                        if _ok:
                            st.session_state[f"_seas_said_{view}"] = _msg
                            st.rerun()
                    with st.popover("Typed vs. generated, week by week"):
                        st.dataframe(_cmp["frame"].style.format(_cmp["formats"]),
                                     hide_index=True, width="stretch",
                                     key=f"seas_cmp_{view}")
                st.divider()
                st.caption(WOM_CAPTION)
                wcols = st.columns(len(WOM_POSITIONS))
                uplift = {}
                for i, c in zip(WOM_POSITIONS, wcols):
                    uplift[i] = c.number_input(
                        f"WoM {i} %", WOM_LIMITS[0], WOM_LIMITS[1], 0.0, WOM_LIMITS[2],
                        key=f"wom_{view}_{i}", disabled=RO)
                all_lobs = st.checkbox(WOM_ALL_LABEL, value=False,
                                       key=f"wom_all_{view}", disabled=RO)
                if st.button(WOM_BUTTON, disabled=RO, key=f"wom_apply_{view}"):
                    st.session_state[f"_seas_said_{view}"] = apply_wom_seasonality(
                        view, uplift, all_lobs)
                    st.rerun()

                st.divider()
                st.caption(SEASONALITY_DERIVE_CAPTION)
                if st.button(SEASONALITY_DERIVE_BUTTON, disabled=RO,
                             key=f"seas_hist_{view}"):
                    _ok, _msg = derive_seasonality(view)
                    if _ok:
                        st.session_state[f"_seas_said_{view}"] = _msg
                        st.rerun()
                    else:
                        st.warning(_msg)

        with brand.section("roster", "Roster — LOA, mentors, transfers, attrition, support"):
            st.caption(
                "Roster adjustments (weekly): LOA headcount, **Mentors** — agents "
                "Learning & Development is taking off the phones to coach new-hire "
                "classes (enter the number they tell you; they stay in Production HC "
                "but deliver no capacity, the same way LOA does) — **Productive Transfers +/-** "
                "(net moves in/out), "
                "**Productive Exits (actual)** — people who actually left that week (blank = "
                "use the modelled rate; a filled cell **replaces** it, so past weeks "
                "become truth and the walk self-corrects) — **PT Hires +/-** and "
                "**PT Productive Exits (actual)** for the part-time line (it walks on its "
                "own: hires land the week you enter them, recorded departures "
                "replace the part-time rate for that week) — and support staff. "
                "**LOA, Supervisors and Leads/Project carry forward** "
                "from the week you edit until you edit a later week (a sup added in Q3 "
                "is entered once). **Mentors, Productive Transfers and PT Hires do not carry "
                "forward** — they are bounded events, so you enter the weeks they actually cover "
                "and nothing runs on past them. Support staff are informational — the "
                "plan computes their ratio rows against walking agent headcount; they "
                "never affect Net FTE.")
            prev_roster = lob["roster"]
            edited_roster = stable_editor(
                prev_roster, state_key=f"roster_{view}", width="stretch", num_rows="fixed",
                disabled=True if RO else ["Week"], hide_index=True,
                # Display names only: the frame keeps its stored column names.
                # One config per column: its display name (when it has one) AND
                # its floor (when it has one) — never one at the cost of the other.
                column_config={
                    k: st.column_config.NumberColumn(
                        DISPLAY_LABELS.get(k),
                        min_value=GRID_LIMITS["roster"].get(k, (None, None))[0])
                    for k in prev_roster.columns
                    if k in DISPLAY_LABELS or k in GRID_LIMITS["roster"]})
            _bad_r = reject_step(prev_roster, edited_roster, "roster")
            if _bad_r:
                st.session_state[f"_grid_said_{view}"] = rejection_notice(
                    _bad_r, edited_roster["Week"])
            # Mentors deliberately does NOT fill (user 2026-08-02). It shipped
            # LOA-shaped a day earlier on the reasoning that a mentoring stint
            # is a step change you edit back down — using it says otherwise: a
            # class is a bounded window, so filling means every entry runs to
            # December until someone remembers to stop it, and a forgotten zero
            # understates the line all year. Closer to Transfers than to LOA.
            filled = [forward_fill_step(prev_roster, edited_roster, c)
                      for c in ROSTER_FILL_COLS]
            # Recorded departures are a count: -2 typed is stored as 2.
            filled.append(abs_step(edited_roster, "roster"))
            filled.append(bool(_bad_r))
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
                "classes that haven't graduated yet. **Revised Class Size**, when filled, "
                "is the size the class counts with — the original stays on record beside it. "
                "**Actual End Date** is for a class that shifted or ran behind: its graduates "
                "reach production the week after that date instead of after the planned "
                "training and coaching weeks. To add a class, type into the empty "
                "bottom row; to remove one, select the row (left edge) and press "
                "Delete — or the trash icon.")
            _prev_nh = lob["nh"]
            _nh_ed = stable_editor(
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
                        min_value=0.0, format="plain",   # a carried class can be 13.5
                        help="How many people start the class. A row with no size is "
                             "ignored until you fill it in."),
                    engine.CLASS_REVISED_COL: st.column_config.NumberColumn(
                        min_value=0.0, format="%.0f",
                        help="Fill this when the class size changes. It replaces Class "
                             "Size in every figure; blank = use Class Size. 0 = the "
                             "class is cancelled."),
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
                    engine.CLASS_END_COL: st.column_config.TextColumn(
                        max_chars=10,
                        help="The date the class really ended, typed as 2026-03-27 or "
                             "3/27/2026. Its graduates reach production the week after. "
                             "Blank = start week + training + coaching weeks."),
                    "Actual Grads": st.column_config.NumberColumn(
                        min_value=0.0, format="%.1f",
                        help="People who actually reached production from this class. "
                             "Blank = use the Training/Coaching attrition %."),
                })
            # A typed end date is stored as an ISO date; anything that is not a
            # date is put back and said on the next run (a message set just
            # before a rerun is never seen).
            _nh_moved, _nh_bad = engine.class_date_step(_prev_nh, _nh_ed)
            # a pasted negative gets past the column's own minimum: put it back
            _nh_neg = reject_step(_prev_nh, _nh_ed, "nh")
            if _nh_neg:
                _nh_moved = True
                _nh_bad = _nh_bad + [f"{c} {v:g} in row {r + 1} ({w})" for r, c, v, w in _nh_neg]
            lob["nh"] = _nh_ed
            if _nh_bad:
                st.session_state[f"_grid_said_{view}"] = (
                    "**Not kept** — " + "; ".join(_nh_bad[:4])
                    + ("; …" if len(_nh_bad) > 4 else "") + ".")
            if _nh_moved:
                st.rerun()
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
            _dp = engine.class_date_problems(lob["nh"], lob["demand"]["Week"].tolist())
            if _dp:
                st.warning(engine.class_date_notice(_dp))
            _rp = engine.class_record_problems(lob["nh"], lob["demand"]["Week"].tolist())
            if _rp:
                st.warning(engine.class_record_notice(_rp))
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
            _wash = measured_nh_washout(lob["nh"], lob["assumptions"].get("carried_classes"))
            if _wash is not None:
                _act, _plan, _cls, _size = _wash
                st.caption(
                    f"Measured washout across **{_cls}** graduated class(es) "
                    f"({_size:.0f} hired): **{_act:.1f}%** vs **{_plan:.1f}%** planned "
                    f"({_act - _plan:+.1f} pts). Adjust Training/Coaching Attr % on future "
                    "classes if this keeps diverging — the app can't tell which stage lost "
                    "them, only the total.")
            # The headcount budget beside the classes, for ALL lines added up:
            # the Budget page's own comparison, so the two cannot disagree.
            _cb = engine.class_budget_view()
            # Where each class stands and when it reaches production — read
            # only, the engine's own stage rule. Under the grid, not above it:
            # the grid's edit lands during this run, so anything drawn above
            # it would be one edit behind.
            _cs = engine.class_status_view(lob["nh"], lob["demand"]["Week"].tolist(),
                                           budget=_cb)
            if len(_cs["table"]):
                st.markdown(_cs["summary"])
                st.dataframe(_cs["table"], width="stretch", hide_index=True,
                             key=f"nh_status_{view}",
                             height=35 * (min(len(_cs["table"]), 8) + 1) + 3)
            st.markdown(f"**{_cb['title']}**")
            st.markdown(_cb["text"])

            def _cb_tone(v):
                return "" if (pd.isna(v) or v < 0.05) \
                    else f"color: {brand.TIGHT}; font-weight: 600"
            _cb_row = pd.IndexSlice[[_cb["signed_row"]], :]
            st.dataframe(
                _cb["table"].style.format("{:,.1f}", na_rep="—")
                .format("{:+,.1f}", na_rep="—", subset=_cb_row).map(_cb_tone, subset=_cb_row),
                width="stretch", key=f"nh_budget_{view}",
                height=35 * (len(_cb["table"]) + 1) + 3)
            st.caption(_cb["definition"] + (" " + _cb["note"] if _cb["note"] else "")
                       + " Amber = over budget.")

    plan = compute_plan(lob)
    # what is SHOWN: a week with forecast and no AHT has an unknown requirement
    _shown = engine.plan_known(plan, lob)
    with tab_plan:
        _gap = engine.line_gap_note(view, lob, plan)
        if _gap:
            st.warning(_gap)
        c1, c2, c3, c4 = st.columns(4)
        _lh = engine.consolidated_headline(_shown)
        c1.metric("Avg Required FTE", _lh["avg_required"])
        c2.metric("Avg Staffed FTE", _lh["avg_staffed"])
        c3.metric("Worst-Week Net FTE", _lh["worst_net"])
        c4.metric("Weeks Understaffed", _lh["weeks_short"])
        plan_chart_with_benchmarks(plan, view)
        with brand.section("plan", "Plan — weeks across, metrics down"):
            render_plan_grid(
                plan_with_demand_benchmarks(_shown, view),
                "Net FTE shaded red where understaffed. Actual Offered "
                "rows (+ variance vs plan) appear when the loaded ACD weeks overlap the "
                "plan horizon. **CPM (actual)** is derived, never entered: actual contacts "
                "× 52 ÷ that week's membership (the actual figure where you have entered "
                "one, the forecast spread otherwise). It rises and falls with the season, "
                f"so **{CPM_DESEAS_ROW}** beneath it divides the plan's seasonal factor "
                "back out — that is the row to compare against **CPM (plan)**: the two "
                "are equal when actual contacts match the forecast. Both only read true "
                "against **full-week** exports: a week "
                "holding a single day of contacts divides a day's calls into a year, so it "
                "lands near a sixth of the real figure.", lob=view)

        render_attrition_trend(plan, lob["roster"], view)

        with brand.section("recon", "Actuals & variance"):
            recon = build_reconciliation(_shown, lob, view)
            if recon is not None:
                render_reconciliation(recon, view)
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
    _b = build_status()
    st.sidebar.caption(_b["label"] + (" · " + _b["plan"] if _b["plan"] else ""))


_render_perf_line()
