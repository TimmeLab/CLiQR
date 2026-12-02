"""
CLiQR Data Analysis - Solara GUI

Replaces DataAnalysis.ipynb for batch analysis. Built for long recordings
(24 h runs, ~5 GB/day): lick detection streams one sensor at a time and runs
in a background thread, and every trace plot reads only the visible window,
min/max-decimated to a few thousand points.

Run with:

    solara run analysis_gui.py        # opens http://localhost:8765

(or double-click start_analysis.bat on the lab PC). If the recording GUI is
already running on 8765, add  --port 8766.

All analysis logic lives in analysis_core.py (no GUI code); this file only
wires widgets to it.

Author: Christopher Parker (parkecp@ucmail.uc.edu)
Lab: Timme Lab, University of Cincinnati
"""
import datetime
import os
import threading

import numpy as np
import pandas as pd
import solara
import solara.lab  # noqa: F401  (solara.lab.task)
from matplotlib.figure import Figure

import analysis_core as core

# ---------------------------------------------------------------------------
# State (module-level reactives are per browser session in Solara)
# ---------------------------------------------------------------------------
base_dir = solara.reactive(os.environ.get("CLIQR_DATA_DIR", "Lickometry Data"))
selected_cohorts = solara.reactive([])
selected_files = solara.reactive([])
algorithm = solara.reactive("basic_threshold")
recording_hours = solara.reactive(2.0)
apply_time_fix = solara.reactive(True)
keep_intermediate = solara.reactive(False)
export_dir = solara.reactive(".")
bin_minutes = solara.reactive(5.0)
# 2-bottle choice: analysis mode (must match how the files were recorded),
# bottle names for plots/exports, and which bottle preference is reported for.
two_bottle = solara.reactive(False)
fluid1_name = solara.reactive("Fluid 1")
fluid2_name = solara.reactive("Fluid 2")
pref_target = solara.reactive(1)
require_weight = solara.reactive(True)
# Opt-in: keep sessions with no recorded volume (control/test runs) so their
# traces can be explored. Off by default so forgotten volumes in a real
# experiment are still caught as missing data.
trace_only = solara.reactive(False)

log_lines = solara.reactive([])
progress = solara.reactive((0.0, ""))
results = solara.reactive(None)          # core.CombinedResults
excluded = solara.reactive(frozenset())  # {(session, animal_id, fluid)} dropped as outliers
tab = solara.reactive("Run")
# Mixed-model tab: random intercepts to include, sessions to fit (None = all),
# and whether the Correlation tab's outlier exclusions apply.
mm_random = solara.reactive(["animal", "session"])
mm_sessions = solara.reactive(None)
mm_use_excluded = solara.reactive(False)
mm_fixed = solara.reactive("None")      # categorical fixed covariate: None / Date / Session
mm_slope = solara.reactive(False)       # per-animal random slope on licks

_stop_event = threading.Event()
MAX_LOG_LINES = 3000
PLOT_POINTS = 6000  # >= 30 s at ~150 Hz, so the 30 s zoom shows every sample
BLUE, RED, GREY = "#1f77b4", "#d62728", "#7f7f7f"
# 2-bottle: one fixed hue per bottle wherever both share an axis (fluid 0 =
# 1-bottle data keeps the original trace blue). Checked for colour-blind
# separation; every shared axis also carries a legend with the fluid names.
FLUID_COLORS = {0: BLUE, 1: "#2a78d6", 2: "#eb6834"}
_mode_cache = {}


def _cached(fn, path):
    """fn(path) cached per (fn, path, mtime); None if the file is unreadable."""
    try:
        key = (fn.__name__, path, os.path.getmtime(path))
    except OSError:
        return None
    if key not in _mode_cache:
        _mode_cache[key] = fn(path)
    return _mode_cache[key]


def file_mode(path):
    """Cached core.file_is_two_bottle (True/False/None)."""
    return _cached(core.file_is_two_bottle, path)


def file_has_volumes(path):
    """Cached core.file_has_volumes (True/False/None)."""
    return _cached(core.file_has_volumes, path)


def _fluid_names():
    return {1: fluid1_name.value.strip() or "Fluid 1", 2: fluid2_name.value.strip() or "Fluid 2"}


def _panels(res):
    """[(fluid, label)]: [(0, "")] for 1-bottle, one entry per bottle otherwise."""
    return [(f, res.fluid_label(f)) for f in res.fluids]


def _sfx(label):
    return f" — {label}" if label else ""


def add_log(message: str):
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    log_lines.set((log_lines.value + [f"[{stamp}] {message}"])[-MAX_LOG_LINES:])


def set_results(res):
    results.set(res)
    excluded.set(frozenset())
    mm_sessions.set(None)
    if res is not None:
        tab.set("Summary")
        add_log(f"Loaded {os.path.basename(res.path)}: {res.sessions['session'].nunique()} "
                f"session(s), {len(res.animal_ids)} animal(s), {len(res.control_ids)} control(s)"
                + ("" if res.has_volumes else " — no volumes: trace-only results"))


def export(paths_fn, what: str):
    out = export_dir.value or "."
    try:
        os.makedirs(out, exist_ok=True)
        paths = paths_fn(out)
    except Exception as exc:
        add_log(f"ERROR exporting {what}: {exc!r}")
        return
    add_log(f"Saved {what}: " + ", ".join(os.path.basename(p) for p in paths)
            + f"  (in {os.path.abspath(out)})")


# ---------------------------------------------------------------------------
# Background run
# ---------------------------------------------------------------------------
@solara.lab.task
def run_analysis_task():
    _stop_event.clear()
    files = list(selected_files.value)
    add_log(f"Starting analysis of {len(files)} file(s) with {algorithm.value}, "
            f"recording length {recording_hours.value:g} h"
            + (", 2-bottle choice" if two_bottle.value else "")
            + (", trace-only (volumes not required)" if trace_only.value else ""))

    def _progress(frac, msg):
        progress.set((float(frac), msg))

    path = core.run_pipeline(
        files, base_dir.value,
        algorithm=algorithm.value,
        recording_length=recording_hours.value * 3600,
        apply_time_fix=apply_time_fix.value,
        keep_intermediate=keep_intermediate.value,
        two_bottle=two_bottle.value, fluid_names=_fluid_names(),
        require_weight=require_weight.value and not trace_only.value,
        require_volume=not trace_only.value,
        log=add_log, progress=_progress, should_stop=_stop_event.is_set,
    )
    if path:
        set_results(core.load_combined(path))
    return path


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _time_unit(seconds: float):
    """Pick hours for long spans (24 h runs), seconds for short zooms, minutes otherwise."""
    if seconds > 3 * 3600:
        return 3600.0, "h"
    return (1.0, "s") if seconds <= 120 else (60.0, "min")


def _fig(w=7.0, h=3.2):
    fig = Figure(figsize=(w, h), dpi=100)
    return fig, fig.add_subplot(111)


def Plot(fig, deps):
    fig.tight_layout()
    return solara.FigureMatplotlib(fig, dependencies=deps, format="png")


def _hist(ax, data, bins, title, xlabel, x_range=None, color=BLUE):
    kw = {'range': x_range} if x_range else {}
    if len(data):
        ax.hist(data, bins=bins, color=color, edgecolor="white", **kw)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Count")


def _band(ax, x, mat, label, color=BLUE):
    mean, sem = core.mean_sem(mat)
    ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.3, lw=0)
    ax.plot(x, mean, "-o", color=color, ms=3, lw=1.5, label=label)


def _trace_plot(w, title, unit=None, vlines=(), t_offset=0.0, color=BLUE, ax=None):
    """Plot a (possibly decimated) window from analysis_core.read_window/session_window.

    Pass `ax` to draw into an existing axes (e.g. one row of a multi-panel figure)."""
    fig, ax = _fig(10, 3.2) if ax is None else (ax.figure, ax)
    span = (w['t'][-1] - w['t'][0]) if len(w['t']) else 0
    scale, uname = unit or _time_unit(span)
    t = (w['t'] - t_offset) / scale
    ax.plot(t, w['y'], color=color, lw=0.6)
    if len(w.get('lick_t', [])):
        ax.plot((np.asarray(w['lick_t']) - t_offset) / scale, w['lick_y'], "o", color=RED,
                ms=3, label=f"Licks ({len(w['lick_t'])})")
        ax.legend(loc="lower left", fontsize=8)
    for x, color, label in vlines:
        ax.axvline((x - t_offset) / scale, color=color, lw=1.2, ls="--", label=label)
    if vlines:
        ax.legend(loc="lower left", fontsize=8)
    note = f" — decimated ×{w['k']}" if w.get('decimated') else ""
    ax.set_title(title + note, fontsize=10)
    ax.set_xlabel(f"Time ({uname})"); ax.set_ylabel("Capacitance (counts)")
    return fig


# ---------------------------------------------------------------------------
# Components: setup / run
# ---------------------------------------------------------------------------
@solara.component
def FileSelection():
    cohorts = solara.use_memo(lambda: core.discover_cohorts(base_dir.value), [base_dir.value])
    with solara.Card("1. Data"):
        solara.InputText("Base data directory", value=base_dir, continuous_update=False)
        if not cohorts:
            solara.Warning(f"No cohort folders with a layout file found in '{base_dir.value}'.")
            return
        solara.SelectMultiple("Cohorts", values=selected_cohorts, all_values=cohorts)
        for cohort in selected_cohorts.value:
            cohort_dir = os.path.join(base_dir.value, cohort)
            files = core.list_raw_files(cohort_dir)
            with solara.Details(f"{cohort}: {len(files)} raw file(s)", expand=True):
                with solara.Row():
                    solara.Button("Select all", text=True, on_click=lambda f=files: selected_files.set(
                        sorted(set(selected_files.value) | set(f))))
                    solara.Button("Select none", text=True, on_click=lambda f=files: selected_files.set(
                        [x for x in selected_files.value if x not in set(f)]))
                for f in files:
                    def toggle(on, f=f):
                        cur = set(selected_files.value)
                        cur.add(f) if on else cur.discard(f)
                        selected_files.set(sorted(cur))
                    tf = " · time fix" if os.path.exists(core.time_fix_path_for(f)) else ""
                    tf += " · 2-bottle" if file_mode(f) else ""
                    tf += " · no volumes" if file_has_volumes(f) is False else ""
                    solara.Checkbox(label=f"{os.path.basename(f)}  ({core.file_size_gb(f):.2f} GB{tf})",
                                    value=f in selected_files.value, on_value=toggle)
        n = len(selected_files.value)
        total = sum(core.file_size_gb(f) for f in selected_files.value)
        solara.Text(f"{n} file(s) selected, {total:.2f} GB total")


@solara.component
def RunOptions():
    running = run_analysis_task.pending
    with solara.Card("2. Detect licks"):
        with solara.Row(style={"flex-wrap": "wrap", "gap": "16px", "align-items": "center"}):
            solara.Select("Algorithm", value=algorithm, values=list(core.ALGORITHMS),
                          style={"min-width": "220px"})
            solara.InputFloat("Recording length (h)", value=recording_hours,
                              style={"max-width": "180px"})
            solara.Checkbox(label="Apply *_time_fix.xlsx files", value=apply_time_fix)
            solara.Checkbox(label="Keep intermediate filtered_*.h5", value=keep_intermediate)
            solara.Checkbox(label="Require animal weight", value=require_weight,
                            disabled=trace_only.value)
            solara.Checkbox(label="Trace-only run (allow missing volumes)", value=trace_only)
        with solara.Row(style={"flex-wrap": "wrap", "gap": "16px", "align-items": "center"}):
            solara.Checkbox(label="2-bottle choice", value=two_bottle)
            if two_bottle.value:
                solara.InputText("Fluid 1 name", value=fluid1_name, style={"max-width": "180px"})
                solara.InputText("Fluid 2 name", value=fluid2_name, style={"max-width": "180px"})
        solara.Markdown(
            f"*{core.ALGORITHMS[algorithm.value]}.* Each sensor is trimmed to its last "
            f"start/stop cycle and then to **{recording_hours.value:g} h** "
            "(use 24 for day-long runs)."
            + (" Each bottle is detected separately; fluid 1 is the lower MPR121 channel "
               "of each pair." if two_bottle.value else "")
            + (" **Trace-only:** sessions without a recorded volume or weight are kept "
               "(left blank). If any file has no volumes, volume-based analyses "
               "(correlation, per-animal fits, mixed model, outliers) are disabled for "
               "the results." if trace_only.value else
               "" if require_weight.value else
               " Animals without a recorded weight are **kept** (weight left blank)."))
        no_vol = [f for f in selected_files.value if file_has_volumes(f) is False]
        if no_vol and not trace_only.value:
            solara.Warning(
                f"{len(no_vol)} selected file(s) have no volumes recorded: "
                + ", ".join(os.path.basename(f) for f in no_vol[:5])
                + ("…" if len(no_vol) > 5 else "")
                + ". They will be skipped as missing data. Tick **Trace-only run** to keep "
                  "them and just explore the traces (e.g. control/test runs).")
        mismatched = [f for f in selected_files.value
                      if file_mode(f) is not None and file_mode(f) != two_bottle.value]
        if mismatched:
            solara.Warning(
                f"{len(mismatched)} selected file(s) were recorded in "
                f"{'1' if two_bottle.value else '2'}-bottle mode: "
                + ", ".join(os.path.basename(f) for f in mismatched[:5])
                + ("…" if len(mismatched) > 5 else "")
                + f". Toggle **2-bottle choice** {'off' if two_bottle.value else 'on'} or "
                  "deselect them (1- and 2-bottle sessions cannot be combined).")
        with solara.Row():
            solara.Button("Run analysis", color="primary", icon_name="mdi-play",
                          disabled=running or not selected_files.value or bool(mismatched),
                          on_click=run_analysis_task)
            solara.Button("Stop after current file", icon_name="mdi-stop",
                          disabled=not running, on_click=_stop_event.set)
        if running:
            frac, msg = progress.value
            solara.ProgressLinear(value=frac * 100)
            solara.Text(msg, style={"font-size": "12px"})
        elif run_analysis_task.error:
            solara.Error(f"Analysis failed: {run_analysis_task.exception!r}")
        elif run_analysis_task.finished and run_analysis_task.value:
            solara.Success(f"Done: {os.path.basename(run_analysis_task.value)}")


@solara.component
def OpenExisting():
    files = solara.use_memo(lambda: core.list_combined_files(base_dir.value),
                            [base_dir.value, results.value, run_analysis_task.finished])
    choice = solara.use_reactive(None)
    with solara.Card("…or open existing results"):
        if not files:
            solara.Text(f"No results_combined_*.h5 in '{base_dir.value}' yet.")
            return
        current = choice.value if choice.value in files else files[0]
        names = {os.path.basename(f): f for f in files}
        solara.Select("Combined results file (newest first)", value=os.path.basename(current),
                      values=list(names), on_value=lambda n: choice.set(names[n]),
                      style={"min-width": "420px"})

        def _load():
            try:
                set_results(core.load_combined(current))
            except Exception as exc:
                add_log(f"ERROR loading {current}: {exc!r}")
        solara.Button("Load", color="primary", on_click=_load,
                      disabled=run_analysis_task.pending)


@solara.component
def LogCard():
    with solara.Card("Activity log"):
        with solara.Row():
            solara.InputText("Export folder for CSVs", value=export_dir, style={"min-width": "320px"})
            solara.Button("Clear log", text=True, on_click=lambda: log_lines.set([]))
        with solara.Column(style={"max-height": "260px", "overflow-y": "auto"}):
            solara.Preformatted("\n".join(reversed(log_lines.value[-400:])) or "(empty)")


@solara.component
def RunTab():
    with solara.Columns([1, 1]):
        with solara.Column():
            FileSelection()
        with solara.Column():
            RunOptions()
            OpenExisting()
    LogCard()


# ---------------------------------------------------------------------------
# Start/stop inspector (raw files)
# ---------------------------------------------------------------------------
@solara.component
def StartStopTab():
    cohorts = selected_cohorts.value or core.discover_cohorts(base_dir.value)
    raw_files = [f for c in cohorts
                 for f in core.list_raw_files(os.path.join(base_dir.value, c))]
    raw_choice = solara.use_reactive(None)
    sensor_choice = solara.use_reactive(None)
    window_state = solara.use_reactive((None, None))  # (key, (min, min) from file start)

    solara.Markdown(
        "Inspect a raw recording to check its start/stop times. If they are wrong, create "
        "`<raw_filename>_time_fix.xlsx` next to it with columns **Sensor | New Start Time | "
        "New End Time** (Unix seconds, shown in the table below); it is applied on the next run.")
    if not raw_files:
        solara.Info(f"No raw_data_*.h5 files found under '{base_dir.value}'.")
        return
    raw_file = raw_choice.value if raw_choice.value in raw_files else raw_files[0]
    layout = _safe(core.load_layout, os.path.dirname(raw_file))
    if isinstance(layout, Exception):
        solara.Error(str(layout))
        return
    sensors = {f"Sensor {s} — {a}": int(s) for s, a in zip(layout.index, layout.iloc[:, 0])}
    sensor = sensor_choice.value if sensor_choice.value in sensors else next(iter(sensors))

    with solara.Row(style={"flex-wrap": "wrap", "gap": "16px"}):
        labels = {os.path.relpath(f, base_dir.value): f for f in raw_files}
        solara.Select("Raw file", value=os.path.relpath(raw_file, base_dir.value),
                      values=list(labels), on_value=lambda n: raw_choice.set(labels[n]),
                      style={"min-width": "420px"})
        solara.Select("Sensor", value=sensor, values=list(sensors), on_value=sensor_choice.set,
                      style={"min-width": "240px"})
    RawSensorView(raw_file, sensors[sensor], sensor, window_state)


@solara.component
def RawSensorView(raw_file, sensor_num, sensor_label, window_state):
    key = (raw_file, sensor_num)
    overview = solara.use_memo(
        lambda: _safe(core.raw_sensor_overview, raw_file, sensor_num, max_points=PLOT_POINTS),
        [raw_file, sensor_num])
    ok = not isinstance(overview, Exception)
    # 2-bottle sensors: one panel per bottle (the overview is fluid 1's).
    fluids = list(core.FLUIDS) if ok and overview['two_bottle'] else [None]
    t_first = overview['t_first'] if ok else 0.0
    total_min = max((overview['t_last'] - t_first) / 60, 0.01) if ok else 1.0
    window = window_state.value[1] if window_state.value[0] == key else (0.0, total_min)

    def _views():
        full = window == (0.0, total_min)
        return {f: overview if (not ok or (full and f in (None, 1))) else _safe(
                    core.raw_sensor_overview, raw_file, sensor_num,
                    None if full else t_first + window[0] * 60,
                    None if full else t_first + window[1] * 60,
                    max_points=PLOT_POINTS, fluid=f)
                for f in fluids}
    views = solara.use_memo(_views, [raw_file, sensor_num, window, tuple(fluids)])
    for r in [overview, *views.values()]:
        if isinstance(r, Exception):
            solara.Error(str(r))
            return
    sensor = sensor_label

    solara.SliderRangeFloat("View window (minutes from file start)", value=window,
                            on_value=lambda v: window_state.set((key, tuple(v))),
                            min=0.0, max=float(total_min), step=1 / 60)  # 1 s steps
    vlines = []
    for c in overview['cycles']:
        tag = "" if c['cycle'] < 0 else f" {c['cycle']}"
        vlines.append((c['start_time'], "green", f"start{tag}"))
        if not np.isnan(c['stop_time']):
            vlines.append((c['stop_time'], RED, f"stop{tag}"))
    lo, hi = t_first + window[0] * 60, t_first + window[1] * 60
    vlines = [v for v in vlines if lo <= v[0] <= hi]
    names = _fluid_names()
    for f in fluids:
        ftag = f" — fluid {f} ({names[f]})" if f else ""
        fig = _trace_plot(views[f], f"{os.path.basename(raw_file)} — {sensor} "
                                    f"({overview['board']}){ftag}",
                          unit=_time_unit((hi - lo)), vlines=vlines, t_offset=t_first,
                          color=FLUID_COLORS[f or 0])
        Plot(fig, [raw_file, sensor, window, f])

    if overview['cycles']:
        df = pd.DataFrame(overview['cycles'])
        for col in ('start_time', 'stop_time'):
            df[col.replace('_time', ' (local)')] = [
                datetime.datetime.fromtimestamp(v).strftime("%Y-%m-%d %H:%M:%S")
                if not np.isnan(v) else "—" for v in df[col]]
        solara.DataFrame(df, items_per_page=10)
    else:
        solara.Warning("No start/stop times recorded for this sensor; the whole trace would be "
                       "used. Consider a time fix file.")
    solara.Text(f"File spans {datetime.datetime.fromtimestamp(t_first):%Y-%m-%d %H:%M:%S} → "
                f"{datetime.datetime.fromtimestamp(overview['t_last']):%H:%M:%S} "
                f"(Unix {t_first:.0f} – {overview['t_last']:.0f})"
                + (" · 2-bottle sensor: start/stop is shared by both bottles"
                   if fluids != [None] else ""))


def _safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        return exc


# ---------------------------------------------------------------------------
# Results tabs
# ---------------------------------------------------------------------------
# 2-bottle results get one panel / card per bottle wherever a 1-bottle result
# had one; fluid 0 (1-bottle) renders exactly as before.
@solara.component
def SummaryTab(res):
    panels = _panels(res)
    dets = solara.use_memo(lambda: {f: core.detection_summary(res, fluid=f) for f in res.fluids},
                           [res])
    controls = solara.use_memo(lambda: core.control_summary(res), [res])

    with solara.Card("Detection summary"):
        lines = [f"**{len(res.animal_ids)}** animals · **{res.sessions['session'].nunique()}** "
                 f"sessions · recording length **{res.recording_length / 3600:g} h** · algorithm "
                 f"`{res.attrs.get('algorithm', '?')}`"
                 + (" · **2-bottle choice**" if res.two_bottle else "")]
        for f, label in panels:
            d = dets[f]
            lines.append(f"CLiQR{_sfx(label)}: **{d['mean']:.0f} ± {d['sd']:.0f}** licks/session "
                         f"(mean ± SD)"
                         + (f" · lick count vs volume **R² = {d['r2']:.4f}**"
                            if res.has_volumes else ""))
        solara.Markdown("\n\n".join(lines))
        if not res.has_volumes:
            solara.Info("Trace-only results: no volumes were recorded for at least one "
                        "session, so volume-based analyses (correlation, per-animal fits, "
                        "mixed model, outlier removal) are disabled. Lick traces, behavioral "
                        "metrics and time courses are still available.")
        else:
            LicksVsVolume(res, dets, panels)
    SummaryTables(res, controls)


@solara.component
def LicksVsVolume(res, dets, panels):
    """Detection-summary scatter of volume vs lick count (volume results only)."""
    fig = Figure(figsize=(5 * len(panels), 4), dpi=100)
    axes = np.atleast_1d(fig.subplots(1, len(panels)))
    for ax, (f, label) in zip(axes, panels):
        d = dets[f]
        ax.scatter(d['x'], d['y'], s=18, color=FLUID_COLORS[f], alpha=0.7)
        if not np.isnan(d['slope']) and len(d['x']):
            xs = np.array([d['x'].min(), d['x'].max()])
            ax.plot(xs, d['intercept'] + d['slope'] * xs, color=GREY, lw=1)
        ax.set_title(f"CLiQR{_sfx(label)} (R²={d['r2']:.3f})")
        ax.set_xlabel("Lick Count"); ax.set_ylabel("Volume Consumed (mL)")
    Plot(fig, [res])
    with solara.Row():
        for f, label in panels:
            solara.Button(f"Export cliqr_licks_vs_vol{core.fluid_tag(f)}.csv", text=True,
                          on_click=lambda f=f, label=label: export(
                              lambda d: core.export_licks_vs_vol(dets[f], d, core.fluid_tag(f)),
                              f"licks vs volume{_sfx(label)}"))


@solara.component
def SummaryTables(res, controls):
    """Control-cage card + all-sessions table (shown with or without volumes)."""
    with solara.Card("Control cages"):
        solara.Markdown("Controls have sippers but no animal: any detected licks are false "
                        "positives and any volume change is evaporation/leak. They are excluded "
                        "from all other statistics.")
        if controls.empty:
            solara.Text("No control cages in this results file.")
        else:
            solara.Markdown(
                f"False-positive licks / control-{'bottle' if res.two_bottle else 'session'}: "
                f"mean **{controls['false_positive_licks'].mean():.1f}**, max "
                f"**{controls['false_positive_licks'].max()}**"
                + (f" · evaporation: mean **{controls['evaporation_mL'].mean():.3f} mL**, max "
                   f"**{controls['evaporation_mL'].max():.3f} mL**"
                   if controls['evaporation_mL'].notna().any() else ""))
            fig, ax = _fig(max(5, 0.5 * len(controls)), 3)
            labels = [f"{r.control} ({r.date}{', ' + r.fluid if res.two_bottle else ''})"
                      for r in controls.itertuples()]
            ax.bar(range(len(labels)), controls['false_positive_licks'], color="firebrick")
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("False-positive licks")
            Plot(fig, [res])
            solara.DataFrame(controls, items_per_page=10)

    with solara.Card("All sessions"):
        cols = ['animal_id', 'date', 'session', 'n_licks', 'n_bouts', 'consumed_vol', 'weight',
                'duration_s']
        table = res.sessions[cols]
        if res.two_bottle:
            table = table.assign(fluid=[res.fluid_label(f) for f in res.sessions['fluid']])
            table = table[['animal_id', 'date', 'session', 'fluid'] + cols[3:]]
        solara.DataFrame(table, items_per_page=15)
        solara.Button("Export cliqr_session_summary.csv", text=True,
                      on_click=lambda: export(lambda d: core.export_session_table(res, d),
                                              "session table"))


@solara.component
def PreferenceBlock(res, excl, suffix, title):
    """2-bottle fluid preference: per-session and per-animal comparisons of the
    two bottles, group tests, and preference over the session."""
    names = res.fluid_names
    target = pref_target.value if pref_target.value in core.FLUIDS else 1
    other = 3 - target
    bin_s = max(float(bin_minutes.value), 0.5) * 60
    table = solara.use_memo(lambda: core.preference_table(res, excl, target=target),
                            [res, excl, target])
    summ = solara.use_memo(lambda: core.preference_summary(table, target=target), [table])
    by_s = solara.use_memo(lambda: core.preference_by_session(table), [table])
    ptc = solara.use_memo(lambda: core.preference_timecourse(
        res, bin_s=bin_s, length_s=res.recording_length, exclude=excl, target=target),
        [res, excl, target, bin_s])

    with solara.Card(f"Fluid preference{title}"):
        label_to_f = {names[f]: f for f in core.FLUIDS}
        solara.Select("Preference reported for", value=names[target],
                      values=list(label_to_f), on_value=lambda v: pref_target.set(label_to_f[v]),
                      style={"max-width": "260px"})
        T, O = names[target], names[other]
        if table.empty:
            solara.Warning("No animal sessions with both bottles.")
            return
        pa = summ['per_animal']
        tests = summ['tests']

        def _p(measure, test):
            r = tests[(tests['measure'] == measure) & (tests['test'].str.startswith(test))]
            return r['p'].iloc[0] if len(r) else np.nan
        solara.Markdown(
            f"Preference ratio = {T} / ({T} + {O}) (0.5 = no preference, also called the "
            f"discrimination ratio); discrimination index = ({T} − {O}) / ({T} + {O}) "
            f"(0 = no preference). Volumes below 0 are treated as 0 in the ratios. "
            f"Statistics treat **animals** as the unit (each animal's sessions averaged first).\n\n"
            + (f"- Volume: **{T} {pa[f'vol_f{target}'].mean():.2f} mL** vs **{O} "
               f"{pa[f'vol_f{other}'].mean():.2f} mL** per session · difference "
               f"**{pa['vol_diff'].mean():+.2f} mL** · preference ratio "
               f"**{pa['vol_pref'].mean():.2f}** · paired t p = "
               f"{_p('Volume (mL)', 'paired'):.3g}\n" if res.has_volumes else "")
            + f"- Licks: **{T} {pa[f'licks_f{target}'].mean():.0f}** vs **{O} "
            f"{pa[f'licks_f{other}'].mean():.0f}** per session · preference ratio "
            f"**{pa['licks_pref'].mean():.2f}** · paired t p = {_p('Licks', 'paired'):.3g}\n"
            f"- {len(pa)} animals, {len(table)} sessions")

        fig = Figure(figsize=(13, 3.8), dpi=100)
        a0, a1, a2 = fig.subplots(1, 3)
        # (a) per-animal volume (licks for trace-only results) per bottle, paired lines
        m0 = 'vol' if res.has_volumes else 'licks'
        xs = np.array([0, 1])
        for r in pa.itertuples():
            v = [getattr(r, f"{m0}_f{target}"), getattr(r, f"{m0}_f{other}")]
            a0.plot(xs, v, color=GREY, lw=0.8, alpha=0.6)
        for x, f in zip(xs, (target, other)):
            a0.scatter(np.full(len(pa), x), pa[f"{m0}_f{f}"], s=36, color=FLUID_COLORS[f],
                       zorder=3, label=names[f], edgecolors="white", linewidths=1)
        a0.set_xticks(xs, [T, O]); a0.set_xlim(-0.5, 1.5)
        a0.set_ylabel("Volume consumed (mL / session)" if res.has_volumes
                      else "Licks / session")
        a0.set_title("Per animal (session mean)"); a0.legend(fontsize=8)
        # (b) per-animal preference ratios
        for i, (m, (_c, mlabel)) in enumerate(core.PREFERENCE_MEASURES.items()):
            v = pa[f"{m}_pref"].dropna().to_numpy()
            jitter = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else np.zeros(len(v))
            a1.scatter(i + jitter, v, s=30, color=FLUID_COLORS[target], alpha=0.8,
                       edgecolors="white", linewidths=1)
            if len(v):
                a1.hlines(v.mean(), i - 0.25, i + 0.25, color="black", lw=2)
        a1.axhline(0.5, color=GREY, ls="--", lw=1)
        a1.set_xticks(range(len(core.PREFERENCE_MEASURES)),
                      [lbl.split(" (")[0] for _c, lbl in core.PREFERENCE_MEASURES.values()])
        a1.set_ylim(-0.02, 1.02); a1.set_ylabel(f"{T} preference ratio")
        a1.set_title("Per animal (bar = mean, dashed = 0.5)")
        # (c) preference across sessions
        x = np.arange(len(by_s))
        for m, color, marker in (('vol', "#333333", "o"), ('licks', "#999999", "s")):
            if m == 'vol' and not res.has_volumes:
                continue
            a2.errorbar(x, by_s[f"{m}_pref_mean"], yerr=by_s[f"{m}_pref_sem"], color=color,
                        marker=marker, ms=5, lw=1.5, capsize=3,
                        label=core.PREFERENCE_MEASURES[m][1].split(" (")[0])
        a2.axhline(0.5, color=GREY, ls="--", lw=1)
        a2.set_xticks(x, by_s['date'], rotation=45, ha="right", fontsize=8)
        a2.set_ylim(-0.02, 1.02); a2.set_ylabel(f"{T} preference ratio")
        a2.set_title("Across sessions (mean ± SEM)"); a2.legend(fontsize=8)
        Plot(fig, [res, excl, target])

        scale, uname = _time_unit(res.recording_length)
        xt = ptc['centers_min'] * 60 / scale
        fig = Figure(figsize=(13, 3.4), dpi=100)
        b1, b2 = fig.subplots(1, 2)
        for f in (target, other):
            if ptc['cum_licks'][f].shape[0]:
                _band(b1, xt, ptc['cum_licks'][f], names[f], color=FLUID_COLORS[f])
        b1.set_title("Cumulative licks per bottle"); b1.set_ylabel("Cumulative licks")
        b1.legend(fontsize=8)
        if ptc['pref'].shape[0]:
            _band(b2, xt, ptc['pref'], f"{T} preference", color=FLUID_COLORS[target])
        b2.axhline(0.5, color=GREY, ls="--", lw=1)
        b2.set_ylim(-0.02, 1.02); b2.set_title("Cumulative lick preference")
        b2.set_ylabel(f"{T} / all licks so far")
        for ax in (b1, b2):
            ax.set_xlabel(f"Time ({uname})")
        Plot(fig, [res, excl, target, bin_s])

        with solara.Details("Group tests (animals as the unit)"):
            solara.DataFrame(tests, items_per_page=10)
        with solara.Details("Per-animal preference table"):
            solara.DataFrame(pa, items_per_page=20)
        with solara.Details("Per-session preference table"):
            solara.DataFrame(table, items_per_page=20)
        solara.Button("Export preference CSVs", text=True,
                      on_click=lambda: export(
                          lambda d: core.export_preference(table, summ, d, suffix),
                          "fluid preference"))


@solara.component
def BehaviorCard(res, excl, suffix, title, fluid, label):
    m = solara.use_memo(lambda: core.pooled_metrics(res, excl, fluid=fluid), [res, excl, fluid])
    s = core.metric_summary(m)
    color = FLUID_COLORS[fluid]
    with solara.Card(f"Behavioral metrics{_sfx(label)}{title}"):
        solara.Markdown(
            f"Median ILI **{s['median_ili_ms']:.1f} ms** ({s['median_ili_hz']:.1f} Hz) · "
            f"mean licks/bout **{s['mean_licks_per_bout']:.1f}** (median "
            f"{s['median_licks_per_bout']:.0f}) · mean bout duration "
            f"**{s['mean_bout_duration']:.2f} s** (median {s['median_bout_duration']:.2f} s) · "
            f"{s['n_bouts']} bouts · median lick duration "
            f"**{s['median_lick_duration_ms']:.1f} ms** ({s['n_lick_durations']} licks)")
        fig = Figure(figsize=(17, 3.2), dpi=100)
        a1, a2, a3, a4 = fig.subplots(1, 4)
        _hist(a1, m['ILIs'] * 1000, 100, "ILI", "ILI (ms)", (0, 1000), color=color)
        max_b = int(m['bout_lick_counts'].max()) if len(m['bout_lick_counts']) else 1
        _hist(a2, m['bout_lick_counts'], np.arange(1, min(max_b, 300) + 2), "Licks per Bout",
              "Licks per Bout", color=color)
        _hist(a3, m['bout_durations'], 50, "Bout Duration", "Duration (s)", color=color)
        _hist(a4, m['lick_durations'] * 1000, np.arange(0, 170, 4), "Lick Duration",
              "Half-depth width (ms)", color=color)
        Plot(fig, [res, excl, fluid])
        tag = core.fluid_tag(fluid)
        solara.Button(f"Export ILI / bout / lick-duration CSVs{_sfx(label)}", text=True,
                      on_click=lambda: export(lambda d: core.export_metrics(m, d, suffix, tag),
                                              f"behavioral metrics{_sfx(label)}"))
        solara.Button(f"Export individual lick start/end times{_sfx(label)}", text=True,
                      on_click=lambda: export(
                          lambda d: core.export_lick_events(
                              core.lick_events(res, excl, fluid=fluid), d, suffix, tag),
                          f"lick events{_sfx(label)}"))


@solara.component
def TemporalCard(res, excl, suffix, title):
    panels = _panels(res)
    bin_s = max(float(bin_minutes.value), 0.5) * 60
    length_s = res.recording_length
    tcs = solara.use_memo(lambda: {f: core.timecourse(res, bin_s=bin_s, length_s=length_s,
                                                      exclude=excl, fluid=f)
                                   for f in res.fluids}, [res, excl, bin_s])
    with solara.Card(f"Temporal dynamics{title}"):
        solara.InputFloat("Bin size (minutes)", value=bin_minutes, style={"max-width": "200px"})
        scale, uname = _time_unit(length_s)
        first = tcs[res.fluids[0]]
        x = first['centers_min'] * 60 / scale
        solara.Text(f"{first['licks'].shape[0]} sessions, mean ± SEM, "
                    f"{len(x)} bins over {length_s / 3600:g} h")
        fig = Figure(figsize=(13, 3.4 * len(panels)), dpi=100)
        axes = np.atleast_2d(fig.subplots(len(panels), 2))
        for (b1, b2), (f, label) in zip(axes, panels):
            tc = tcs[f]
            if tc['licks'].shape[0]:
                _band(b1, x, tc['licks'], "Licks")
                _band(b2, x, np.cumsum(tc['licks'], axis=1), "Licks")
            if tc['bouts'].shape[0]:
                _band(b1, x, tc['bouts'], "Bouts", color="#ff7f0e")
                _band(b2, x, np.cumsum(tc['bouts'], axis=1), "Bouts", color="#ff7f0e")
            b1.set_title(f"Per {bin_s / 60:g}-min bin{_sfx(label)}")
            b2.set_title(f"Cumulative{_sfx(label)}")
            for ax in (b1, b2):
                ax.set_xlabel(f"Time ({uname})"); ax.legend(fontsize=8)
            b1.set_ylabel("Count per bin"); b2.set_ylabel("Cumulative count")
        Plot(fig, [res, excl, bin_s])
        with solara.Row():
            for f, label in panels:
                solara.Button(f"Export cumulative CSVs{_sfx(label)}", text=True,
                              on_click=lambda f=f, label=label: export(
                                  lambda d: core.export_cumulative(tcs[f], d, suffix,
                                                                   core.fluid_tag(f)),
                                  f"cumulative licks/bouts{_sfx(label)}"))


@solara.component
def MetricsBlock(res, excl, suffix, title):
    """Behavioral metric histograms + time course (shared by the all-data and
    outliers-removed tabs); 2-bottle results add fluid preference and one
    card per bottle."""
    if res.two_bottle:
        PreferenceBlock(res, excl, suffix, title)
    for f, label in _panels(res):
        BehaviorCard(res, excl, suffix, title, f, label)
    TemporalCard(res, excl, suffix, title)


@solara.component
def TracesTab(res):
    animals = res.animal_ids + res.control_ids
    animal_choice = solara.use_reactive(None)
    session_choice = solara.use_reactive(None)
    window_state = solara.use_reactive((None, None))  # (key, (lo, hi)) in display units
    if not animals:
        solara.Info("No sessions in this results file.")
        return
    animal = animal_choice.value if animal_choice.value in animals else animals[0]
    sess = res.sessions[res.sessions['animal_id'] == animal]
    labels = {}
    for s_idx, d in sess.groupby('session', sort=True):
        if res.two_bottle:
            licks = " / ".join(f"{res.fluid_label(r.fluid)} {r.n_licks}" for r in d.itertuples())
        else:
            licks = str(int(d['n_licks'].iloc[0]))
        labels[f"{d['date'].iloc[0]} (#{s_idx}) — {licks} licks"] = int(s_idx)
    session = session_choice.value if session_choice.value in labels else next(iter(labels))
    s_idx = labels[session]
    rows = sess[sess['session'] == s_idx]
    duration = max(float(rows['duration_s'].max()), 1.0)
    scale, uname = _time_unit(duration)
    total = duration / scale
    key = (res.path, animal, s_idx)
    lo, hi = window_state.value[1] if window_state.value[0] == key else (0.0, total)
    span = hi - lo

    def set_window(v):
        window_state.set((key, (float(v[0]), float(v[1]))))

    with solara.Row(style={"flex-wrap": "wrap", "gap": "16px"}):
        solara.Select("Animal / control", value=animal, values=animals,
                      on_value=animal_choice.set, style={"min-width": "220px"})
        solara.Select("Session", value=session, values=list(labels),
                      on_value=session_choice.set, style={"min-width": "320px"})

    def pan(direction):
        shift = direction * span * 0.8
        a = min(max(lo + shift, 0.0), total - span)
        set_window((a, a + span))

    with solara.Row(style={"align-items": "center"}):
        solara.Button("◀", on_click=lambda: pan(-1), disabled=lo <= 0)
        solara.Button("▶", on_click=lambda: pan(1), disabled=hi >= total)
        for label, width_s in (("30 s", 30), ("1 min", 60), ("10 min", 600), ("1 h", 3600)):
            if width_s < duration:
                solara.Button(label, text=True, on_click=lambda w=width_s / scale: set_window(
                    (min(lo, total - w), min(lo, total - w) + w)))
        solara.Button("Full", text=True, on_click=lambda: set_window((0.0, total)))
    solara.SliderRangeFloat(f"Window ({uname})", value=(lo, hi), on_value=set_window,
                            min=0.0, max=float(total), step=1 / scale)  # 1 s steps

    date = rows['date'].iloc[0]
    for f in rows['fluid']:
        SessionTraceView(res, animal, s_idx, date, lo * scale, hi * scale, int(f))
    solara.Text("Long windows are min/max decimated (every dip is kept). Zoom in to see "
                "individual samples.", style={"font-size": "12px", "color": GREY})


@solara.component
def SessionTraceView(res, animal, s_idx, date, t0, t1, fluid=0):
    w = solara.use_memo(lambda: core.session_window(res, animal, s_idx, t0, t1,
                                                    max_points=PLOT_POINTS, fluid=fluid),
                        [res, animal, s_idx, t0, t1, fluid])
    vol = (f" — consumed {w['consumed_vol']:.2f} mL"
           if np.isfinite(w.get('consumed_vol', np.nan)) else "")
    title = (f"{animal}{_sfx(res.fluid_label(fluid))} — {date}{vol} — "
             f"{w['n_licks_window']} licks in view")
    Plot(_trace_plot(w, title, unit=_time_unit(t1 - t0), color=FLUID_COLORS[fluid]),
         [res, animal, s_idx, t0, t1, fluid])


@solara.component
def CorrelationTab(res):
    if res.two_bottle:
        solara.Markdown("Lick count vs volume is fitted **separately for each bottle**. "
                        "Excluding an outlier drops only that bottle of that session from the "
                        "bottle's metrics, but drops the whole session from fluid preference.")
    for f, label in _panels(res):
        if label:
            solara.Markdown(f"## {label}")
        FluidCorrelation(res, f, label)


def _fit_figure(fit, fluid, title, is_out=None):
    """Scatter of volume vs licks (with OLS line) plus normal Q-Q plots of the OLS and
    Huber residuals. `fit` is a correlation_analysis/refit_excluding result; `is_out`
    marks MAD outliers with red crosses."""
    from scipy import stats
    x, y, mdl = fit['x'], fit['y'], fit['ols']
    out = np.zeros(len(x), bool) if is_out is None else is_out
    fig = Figure(figsize=(13, 3.6), dpi=100)
    a0, a1, a2 = fig.subplots(1, 3)
    a0.scatter(x[~out], y[~out], s=16, color=FLUID_COLORS[fluid])
    if out.any():
        a0.scatter(x[out], y[out], s=40, color=RED, marker="x", label="MAD outlier")
    xl = np.array([x.min(), x.max()])
    a0.plot(xl, mdl.params[0] + mdl.params[1] * xl, color=GREY, lw=1.2,
            label=f"OLS fit, R²={mdl.rsquared:.4f}")
    a0.set_xlabel("Number of Licks"); a0.set_ylabel("Volume Consumed (mL)")
    a0.set_title(title); a0.legend(fontsize=8)
    stats.probplot(mdl.resid, dist="norm", plot=a1)
    a1.set_title(f"Linear fit residuals, R²={mdl.rsquared:.4f}", fontsize=10)
    stats.probplot(fit['resid_r'], dist="norm", plot=a2)
    a2.set_title("Robust (Huber) fit residuals", fontsize=10)
    return fig


def _set_excluded(k, on):
    """Add/remove one (session, animal_id, fluid) from the shared exclusion set."""
    cur = set(excluded.value)
    cur.add(k) if on else cur.discard(k)
    excluded.set(frozenset(cur))


@solara.component
def AllSessionsExclusion(res, corr, fluid):
    """Every animal-session with a checkbox, for bad data the MAD test misses (e.g.
    intermittent sipper contact). Shares the exclusion set with the outlier list."""
    df = corr['data']
    scores = core.mad_scores(corr['resid_r'])
    keys = [(int(s), a, int(f)) for s, a, f in zip(df['session'], df['animal_id'], df['fluid'])]
    n_ex = sum(k in excluded.value for k in keys)
    with solara.Details(f"All animal-sessions ({len(df)}; {n_ex} excluded) — "
                        f"exclude manually"):
        solara.Markdown(
            "Exclude sessions you know are bad but that are not flagged (e.g. intermittent "
            "sipper contact). Exclusions apply to the cleaned fit, the *Outliers removed* tab "
            "and, if enabled there, the *Mixed model* tab. Check a trace on the *Traces* tab. "
            "MAD score = robust residual score (outlier threshold ±3.5).")
        with solara.Row():
            solara.Button("Clear all exclusions here", text=True, disabled=n_ex == 0,
                          on_click=lambda: excluded.set(frozenset(
                              k for k in excluded.value if k not in set(keys))))
        for animal_id in sorted(df['animal_id'].unique()):
            idx = np.flatnonzero(df['animal_id'].to_numpy() == animal_id)
            solara.Markdown(f"**{animal_id}**", style={"margin": "6px 0 0 0"})
            with solara.Row(style={"flex-wrap": "wrap", "gap": "0 18px"}):
                for i in idx:
                    r, k = df.iloc[i], keys[i]
                    solara.Checkbox(
                        label=f"{_session_option(res, k[0])}: {int(r['n_licks'])} licks, "
                              f"{r['consumed_vol']:.2f} mL, MAD {scores[i]:+.1f}",
                        value=k in excluded.value, style="min-width: 330px",
                        on_value=lambda on, k=k: _set_excluded(k, on))


@solara.component
def FluidCorrelation(res, fluid, label):
    corr = solara.use_memo(lambda: core.correlation_analysis(res, fluid=fluid), [res, fluid])
    clean = solara.use_memo(lambda: core.refit_excluding(res, set(excluded.value), fluid=fluid),
                            [res, excluded.value, fluid])
    ceiling = solara.use_memo(lambda: core.correlation_ceiling(res, fluid=fluid), [res, fluid])
    sfx = _sfx(label)
    if not corr['ok']:
        solara.Warning(f"Need at least 3 animal sessions with volumes for the correlation{sfx}.")
        return
    mdl, robust = corr['ols'], corr['robust']

    with solara.Card(f"Lick count vs volume consumed{sfx} (all animal sessions)"):
        solara.Markdown(f"OLS **R² = {mdl.rsquared:.4f}** · HC3-robust slope "
                        f"**{robust.params[1]:.4g}** mL/lick, p = {robust.pvalues[1]:.3e} · "
                        f"n = {len(corr['x'])}")
        Plot(_fit_figure(corr, fluid, f"Outliers detected{sfx}", corr['is_outlier']),
             [res, fluid])
        with solara.Details("Full OLS summary (HC3)"):
            solara.Preformatted(str(robust.summary()))

    outliers = corr['outliers']
    with solara.Card(f"Outliers{sfx} ({len(outliers)}) — MAD > 3.5 on robust residuals"):
        if outliers.empty:
            solara.Success("No outliers detected.")
        else:
            solara.Markdown("Tick a session to **exclude** it from the cleaned regression and "
                            "from the *Outliers removed* tab. Nothing is excluded by default.")
            for r in outliers.itertuples():
                k = (int(r.session), r.animal_id, int(r.fluid))
                solara.Checkbox(label=f"Exclude {r.label}: {r.n_licks} licks, "
                                      f"{r.consumed_vol:.2f} mL, MAD score {r.mad_score:+.1f}",
                                value=k in excluded.value,
                                on_value=lambda on, k=k: _set_excluded(k, on))
            with solara.Details("Outlier traces"):
                # One stacked figure (a single image) rather than one image per outlier:
                # several async-loading images inside the expansion panel left a blank gap
                # and the last trace overflowing onto the content below.
                n = len(outliers)
                fig = Figure(figsize=(10, 3.2 * n), dpi=100)
                axes = fig.subplots(n, 1, squeeze=False)[:, 0]
                for ax, r in zip(axes, outliers.itertuples()):
                    w = core.session_window(res, r.animal_id, int(r.session), max_points=2000,
                                            fluid=fluid)
                    _trace_plot(w, f"{r.animal_id}{sfx}, date: {r.date} — "
                                   f"{r.consumed_vol:.2f} mL consumed, {r.n_licks} licks",
                                color=FLUID_COLORS[fluid], ax=ax)
                Plot(fig, [res, fluid, tuple(zip(outliers['animal_id'], outliers['session']))])
        AllSessionsExclusion(res, corr, fluid)

    with solara.Card(f"Cleaned fit{sfx}"):
        if clean['ok']:
            mc, rc = clean['ols'], clean['robust']
            solara.Markdown(
                f"Outliers excluded: **{clean['n_excluded']}**\n\n"
                f"- Original: R² {mdl.rsquared:.4f} | slope {mdl.params[1]:.4g} | "
                f"HC3 p {robust.pvalues[1]:.3e}\n"
                f"- Cleaned: R² {mc.rsquared:.4f} | slope {mc.params[1]:.4g} | "
                f"HC3 p {rc.pvalues[1]:.3e}")
            Plot(_fit_figure(clean, fluid, f"Outliers removed{sfx}"),
                 [res, excluded.value, fluid])
            with solara.Details("Cleaned OLS summary (HC3)"):
                solara.Preformatted(str(rc.summary()))
            tag = core.fluid_tag(fluid)
            solara.Button(f"Export nLicksVsVol{tag}_outliers_removed.csv", text=True,
                          on_click=lambda: export(
                              lambda d: core.export_clean_regression(clean, d, tag),
                              f"cleaned regression data{sfx}"))
        else:
            solara.Warning("Fewer than 3 sessions left after exclusion.")
        if ceiling is not None:
            solara.Markdown(f"**Correlation ceiling:** predicted volumes rounded to the nearest "
                            f"0.05 mL give R² = {ceiling.rsquared:.4f} (the best achievable with "
                            f"0.05 mL volume resolution).")


@solara.component
def PerAnimalTab(res):
    solara.Markdown(
        "`volume ~ licks` fitted **separately for each animal** across its own sessions (raw "
        "data, independent of outlier exclusion). Each slope is that animal's mL per lick; the "
        "spread across animals is the between-individual variability pooling hides. Animals "
        "with fewer than 3 sessions are skipped."
        + (" 2-bottle results are fitted separately per bottle." if res.two_bottle else ""))
    for f, label in _panels(res):
        if label:
            solara.Markdown(f"## {label}")
        FluidPerAnimal(res, f, label)


@solara.component
def FluidPerAnimal(res, fluid, label):
    table, fits, skipped = solara.use_memo(lambda: core.per_animal_fits(res, fluid=fluid),
                                           [res, fluid])
    sfx = _sfx(label)
    if skipped:
        solara.Text("Skipped: " + ", ".join(f"{a} (n={n})" for a, n in skipped))
    if table.empty:
        solara.Info("No animal has 3 or more sessions.")
        return
    sl = table['slope_mL_per_lick']
    spread = f", {sl.max() / sl.min():.1f}× spread" if sl.min() > 0 else ""
    solara.Markdown(f"Slope (mL/lick){sfx}: mean **{sl.mean():.2e}**, range "
                    f"{sl.min():.2e}–{sl.max():.2e}{spread}")
    solara.DataFrame(table, items_per_page=20)
    fig, ax = _fig(9, 5.5)
    cmap = __import__("matplotlib").colormaps["tab20"]
    for i, animal_id in enumerate(table['animal_id']):
        x, y, b0, b1 = fits[animal_id]
        c = cmap(i % 20)
        ax.scatter(x, y, s=16, color=c)
        xl = np.array([x.min(), x.max()])
        ax.plot(xl, b0 + b1 * xl, color=c, lw=1.5, label=animal_id)
    ax.set_xlabel("Lick Count"); ax.set_ylabel("Volume Consumed (mL)")
    ax.set_title(f"Per-animal: volume consumed vs lick count{sfx}")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    Plot(fig, [res, fluid])
    tag = core.fluid_tag(fluid)
    solara.Button(f"Export per_animal_lick_vs_volume_fits{tag}.csv", text=True,
                  on_click=lambda: export(lambda d: core.export_per_animal(table, d, tag),
                                          f"per-animal fits{sfx}"))


# ---------------------------------------------------------------------------
# Mixed model (Nakagawa & Schielzeth 2013 R²_GLMM)
# ---------------------------------------------------------------------------
_RE_LABELS = {"animal": "Animal", "session": "Session (run)"}


def _session_option(res, i):
    """'#3 2026-11-05 11:10': dates repeat across same-day runs, so add the start time."""
    import re
    f = res.files[i] if i < len(res.files) else ""
    m = re.search(r"_(\d{2})-(\d{2})-\d{2}\.h5$", f or "")
    return f"#{i} {res.session_label(i)}" + (f" {m.group(1)}:{m.group(2)}" if m else "")


def _fmt_p(p):
    """'p = 0.0114' or 'p < 1e-16' (the float floor of the chi-square tail)."""
    return "p < 1e-16" if p < 1e-16 else f"p = {p:.3g}"


_FIXED_OPTIONS = {"None": None, "Date": "date", "Session (run)": "session"}


@solara.component
def MixedModelTab(res):
    solara.Markdown(
        "Each animal is measured in several sessions, and every animal in a session shares "
        "that run's conditions, so sessions are **not independent** and OLS standard errors "
        "and R² overstate the evidence. This tab fits a linear mixed model\n\n"
        "`volume ~ licks [+ date or session] + (1 | animal) + (1 | session)`\n\n"
        "(crossed random intercepts, REML) and reports R² by **Nakagawa & Schielzeth (2013)**:\n\n"
        "- **Marginal R²** = σ²_f / (σ²_f + Σσ²_random + σ²_e): variance explained by the "
        "fixed effects (σ²_f = var of the fixed-effect predictions: licks plus any fixed "
        "covariate)\n"
        "- **Conditional R²** = (σ²_f + Σσ²_random) / (same total): fixed plus random effects\n"
        "- **PCV** = 1 − σ²/σ²_null for each component, against the intercept-only model with "
        "the same random effects (negative = adding the fixed effects *increased* it)\n\n"
        "The licks p-value is a likelihood-ratio test (ML refits, 1 df; any fixed covariate "
        "stays in both models); the Wald p from the REML fit is shown too.\n\n"
        "A grouping factor with only a few levels (e.g. 2 dates) gives an unreliable variance "
        "estimate: make it a **fixed covariate** instead. The **random slope** lets each "
        "animal have its own mL/lick: with the animal intercept it is uncorrelated with it "
        "(lme4 `(licks || animal)`); without it every animal's line shares the fixed intercept "
        "(`(0 + licks | animal)`, sensible since 0 licks should mean ~0 mL); "
        "its R² share uses Johnson's (2014) extension, σ²_a + σ²_slope · mean(x²). It needs "
        f"≥ {core.MIN_SLOPE_OBS_PER_ANIMAL} sessions per animal.")
    n_sess = len(res.dates)
    options = [_session_option(res, i) for i in range(n_sess)]
    chosen = (list(range(n_sess)) if mm_sessions.value is None
              else [i for i in mm_sessions.value if i < n_sess])
    fixed = _FIXED_OPTIONS[mm_fixed.value]
    with solara.Card("Model options"):
        with solara.Row(style={"flex-wrap": "wrap", "gap": "24px", "align-items": "center"}):
            for key, lbl in _RE_LABELS.items():
                def toggle(on, key=key):
                    cur = [k for k in mm_random.value if k != key] + ([key] if on else [])
                    mm_random.set([k for k in _RE_LABELS if k in cur])
                solara.Checkbox(label=f"Random intercept: {lbl}",
                                value=key in mm_random.value, on_value=toggle,
                                disabled=(key == "session" and fixed == "session"))
            solara.Checkbox(label="Random slope: licks per animal", value=mm_slope)
            solara.Checkbox(label=f"Apply outlier exclusions from Correlation tab "
                                  f"({len(excluded.value)})",
                            value=mm_use_excluded)
        solara.ToggleButtonsSingle(value=mm_fixed.value, values=list(_FIXED_OPTIONS),
                                   on_value=mm_fixed.set)
        solara.Text("Fixed covariate (categorical)", style={"color": GREY})
        solara.SelectMultiple("Sessions included", values=[options[i] for i in chosen],
                              all_values=options,
                              on_value=lambda v: mm_sessions.set(
                                  sorted(options.index(o) for o in v)))
    random = [k for k in mm_random.value if not (k == "session" and fixed == "session")]
    if not random and not mm_slope.value:
        solara.Warning("Pick at least one random effect (with none this is just OLS; see "
                       "the Correlation tab).")
        return
    for f, label in _panels(res):
        if label:
            solara.Markdown(f"## {label}")
        FluidMixedModel(res, f, label, tuple(chosen), tuple(random), fixed, mm_slope.value)


_COMPONENT_LABELS = {**_RE_LABELS, "animal_slope": "Animal slope (per lick²)"}


@solara.component
def FluidMixedModel(res, fluid, label, sessions, random, fixed, slope):
    excl = frozenset(excluded.value) if mm_use_excluded.value else frozenset()
    sfx = _sfx(label)
    kw = dict(fixed=fixed, sessions=sessions, exclude=excl, fluid=fluid)

    def _fit():
        try:
            return core.mixed_model_r2(res, random=random, random_slope=slope, **kw)
        except Exception as exc:  # surfaced in the card, not a crashed page
            return {'ok': False, 'reason': f"Fit failed: {exc!r}", 'notes': []}
    m = solara.use_memo(_fit, [res, fluid, random, slope, fixed, sessions, excl])

    def _compare():
        # Every random-effect structure side by side (same fixed effects): the choice
        # can move R²_m a lot when the predictor varies mostly between sessions.
        structures = [(("animal",), False), (("session",), False),
                      (("animal", "session"), False), ((), True), (("session",), True),
                      (("animal",), True), (("animal", "session"), True)]
        rows = []
        for rnd, sl in structures:
            if fixed == "session" and "session" in rnd:
                continue
            try:
                r = core.mixed_model_r2(res, random=rnd, random_slope=sl, **kw)
            except Exception:
                continue
            if not r['ok'] or r['random'] != list(rnd) or r['random_slope'] != sl:
                continue  # a level was dropped or the slope was ineligible
            name = " + ".join([_RE_LABELS[k] for k in rnd] + (["animal slope"] if sl else []))
            rows.append({'random effects': name, 'R²_m': r['r2_marginal'],
                         'R²_c': r['r2_conditional'], 'slope (mL/lick)': r['slope'],
                         'SE': r['slope_se'], 'LRT p': r['lrt_p'], 'AIC (ML)': r['fit_ml'].aic})
        return pd.DataFrame(rows)
    comp = solara.use_memo(_compare, [res, fluid, fixed, sessions, excl])

    for note in m.get('notes', []):
        solara.Info(note + sfx)
    if not m['ok']:
        solara.Warning(m['reason'] + sfx)
        return
    if m['few_levels']:
        solara.Warning(
            "Few levels: " + ", ".join(f"{_RE_LABELS[k]} ({m['n_levels'][k]})"
                                       for k in m['few_levels'])
            + f". A variance from fewer than {core.MIN_RANDOM_LEVELS} levels is unreliable "
              "and can swing R²; consider making it a fixed covariate instead.")
    if not m['converged']:
        solara.Warning("The optimizer did not report convergence; treat the estimates "
                       "with caution.")

    lo, hi = m['slope_ci']
    fixed_txt = ""
    if m['fixed']:
        share = m['var_fixed_predictor'] / m['var_fixed'] if m['var_fixed'] else np.nan
        fixed_txt = (f"\n\nFixed covariate **{m['fixed']}** ({m['n_fixed_levels']} levels): "
                     f"licks term alone gives {share:.0%} of σ²_f (ignores covariance with "
                     f"{m['fixed']}). Coefficients: "
                     + ", ".join(f"`{k}` {v:+.3g}" for k, v in m['fixed_effects'].items()))
    with solara.Card(f"R²_GLMM: lick count vs volume consumed{sfx}"):
        solara.Markdown(
            f"**Marginal R² = {m['r2_marginal']:.4f}** · **Conditional R² = "
            f"{m['r2_conditional']:.4f}** · n = {m['n']} animal-sessions ("
            + ", ".join(f"{m['n_levels'][k]} {_RE_LABELS[k].split()[0].lower()}s"
                        for k in m['levels'])
            + (", animal random slope" if m['random_slope'] else "") + ")\n\n"
            f"Slope **{m['slope']:.4g}** mL/lick (SE {m['slope_se']:.2g}, 95% CI "
            f"{lo:.3g} to {hi:.3g}) · LRT χ²(1) = {m['lrt_stat']:.2f}, "
            f"**{_fmt_p(m['lrt_p'])}** · Wald {_fmt_p(m['slope_p'])}" + fixed_txt)
        rows = [{'component': 'Fixed' + (f" (licks + {m['fixed']})" if m['fixed'] else
                                        " (licks)"),
                 'variance': m['var_fixed'], 'null-model variance': np.nan,
                 'PCV': np.nan, 'null ICC': np.nan}]
        for k, v in m['var_random'].items():
            lvl = k if k in m['icc_null'] else None
            rows.append({'component': _COMPONENT_LABELS[k], 'variance': v,
                         'null-model variance': m['var_random_null'][k], 'PCV': m['pcv'][k],
                         'null ICC': m['icc_null'][lvl] if lvl else np.nan})
        if m['random_slope']:
            rows.append({'component': 'Animal level in R² (Johnson 2014)',
                         'variance': m['var_level']['animal'], 'null-model variance': np.nan,
                         'PCV': np.nan, 'null ICC': np.nan})
        rows.append({'component': 'Residual', 'variance': m['var_resid'],
                     'null-model variance': m['var_resid_null'],
                     'PCV': m['pcv']['residual'], 'null ICC': np.nan})
        solara.Markdown("**Variance components** (null ICC = share of the response's "
                        "variance at that level in an intercept-only, random-intercept-only "
                        "model)")
        solara.DataFrame(pd.DataFrame(rows), items_per_page=10)
        Plot(_mixed_figure(res, m, fluid, sfx), [res, fluid, random, slope, fixed, sessions, excl])
        with solara.Details("Full mixed-model summary (REML; licks scaled by their SD)"):
            solara.Preformatted(str(m['fit'].summary()))
        tag = core.fluid_tag(fluid)
        suffix = "_outliers_removed" if excl else ""
        solara.Button(f"Export mixed_model_licks_vs_vol{tag}{suffix}.csv", text=True,
                      on_click=lambda: export(
                          lambda d: core.export_mixed_model(m, d, tag, suffix),
                          f"mixed-model results{sfx}"))

    with solara.Card(f"Random-effect structures compared{sfx}"):
        d = m['data']
        r_ols = np.corrcoef(d[m['predictor']], d[m['response']])[0, 1] ** 2
        solara.Markdown(
            "Same fixed effects in every row. If lick count varies mostly *between sessions*, "
            "a session intercept absorbs that variation and marginal R² drops: the model then "
            "credits only the within-session link to licks. Lower AIC = better fit (ML). "
            "Structures that can't be fitted to the selected data (too few levels or sessions "
            f"per animal) are omitted. Pooled OLS on the same rows (ignores non-independence "
            f"and covariates): R² = {r_ols:.4f}.")
        solara.DataFrame(comp, items_per_page=6)


def _mixed_figure(res, m, fluid, sfx):
    """Scatter coloured by session with the fixed-effect (population) line, conditional
    fitted vs observed, and a Q-Q plot of the conditional residuals."""
    from scipy import stats
    df = m['data']
    x = df[m['predictor']].to_numpy(float)
    y = df[m['response']].to_numpy(float)
    fig = Figure(figsize=(13, 3.8), dpi=100)
    a0, a1, a2 = fig.subplots(1, 3)
    cmap = __import__("matplotlib").colormaps["tab10"]
    for i, s in enumerate(sorted(df['session'].unique())):
        sel = df['session'].to_numpy() == s
        a0.scatter(x[sel], y[sel], s=16, color=cmap(i % 10), label=_session_option(res, s))
    xl = np.array([x.min(), x.max()])
    # One line per fixed-covariate level (all share the licks slope).
    offsets = {"": 0.0}
    if m['fixed']:
        offsets = {k.split("[T.")[1].rstrip("]"): v for k, v in m['fixed_effects'].items()
                   if k.startswith("C(")}
        first = sorted(df[core.MIXED_FIXED_COVARIATES[m['fixed']]].unique())[0]
        offsets = {str(first): 0.0, **offsets}
    for j, (lvl, off) in enumerate(offsets.items()):
        a0.plot(xl, m['intercept'] + off + m['slope'] * xl, color="k", lw=1.4,
                ls=["-", "--", ":", "-."][j % 4],
                label=(f"fixed: {lvl}" if lvl else "fixed effect")
                + (f", R²_m={m['r2_marginal']:.3f}" if j == 0 else ""))
    a0.set_xlabel("Number of Licks"); a0.set_ylabel("Volume Consumed (mL)")
    a0.set_title(f"Mixed model{sfx}", fontsize=10); a0.legend(fontsize=7)
    a1.scatter(m['fitted'], y, s=14, color=FLUID_COLORS[fluid])
    lim = [min(m['fitted'].min(), y.min()), max(m['fitted'].max(), y.max())]
    a1.plot(lim, lim, color=GREY, lw=1)
    a1.set_xlabel("Fitted (fixed + random effects)"); a1.set_ylabel("Observed (mL)")
    a1.set_title(f"Conditional fit, R²_c={m['r2_conditional']:.3f}", fontsize=10)
    stats.probplot(m['resid'], dist="norm", plot=a2)
    a2.set_title("Conditional residuals", fontsize=10)
    return fig


@solara.component
def CleanTab(res):
    excl = excluded.value
    if excl:
        solara.Info("Excluded sessions: " + ", ".join(
            f"{a} ({res.session_label(s)}{', ' + res.fluid_label(f) if f else ''})"
            for s, a, f in sorted(excl)))
    else:
        solara.Info("No sessions excluded (tick outliers on the Correlation tab). "
                    "Exports from this tab use the *_outliers_removed.csv names.")
    MetricsBlock(res, excl, "_outliers_removed", " (outliers removed)")


@solara.component
def Page():
    solara.Title("CLiQR Data Analysis")
    res = results.value
    with solara.Column(style={"padding": "16px", "max-width": "1600px", "margin": "0 auto"}):
        with solara.Card():
            solara.Markdown("# CLiQR Data Analysis")
            solara.Markdown("*Capacitive Lick Quantification in Rodents: batch analysis*"
                            + (f" · results: `{os.path.basename(res.path)}`" if res else ""))
        # A plain toggle-button tab bar: only the visible tab is rendered, so
        # nothing reads data for tabs you are not looking at.
        names = ["Run", "Start/Stop check"] + ([] if res is None else [
            n for n in RESULT_TABS if res.has_volumes or n not in VOLUME_TABS])
        current = tab.value if tab.value in names else "Run"
        solara.ToggleButtonsSingle(value=current, values=names, on_value=tab.set,
                                   style={"flex-wrap": "wrap", "margin-bottom": "12px"})
        if res is None:
            solara.Text("Run an analysis or open existing results to unlock the result tabs.",
                        style={"color": GREY})
        if current == "Run":
            RunTab()
        elif current == "Start/Stop check":
            StartStopTab()
        else:
            RESULT_TABS[current](res)


def _behavior_tab(res):
    return MetricsBlock(res, frozenset(), "", "")


RESULT_TABS = {
    "Summary": SummaryTab,
    "Behavior": _behavior_tab,
    "Traces": TracesTab,
    "Correlation": CorrelationTab,
    "Per-animal": PerAnimalTab,
    "Mixed model": MixedModelTab,
    "Outliers removed": CleanTab,
}
# Tabs that need volumes; hidden for trace-only results (res.has_volumes False).
VOLUME_TABS = {"Correlation", "Per-animal", "Mixed model", "Outliers removed"}
