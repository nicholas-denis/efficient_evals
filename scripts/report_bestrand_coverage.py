"""Build the report on treating BestRand subsets as simple random samples.

    uv run --no-sync python scripts/report_bestrand_coverage.py \
        [--replays data/replays/coverage_bestrand_vs_srs] [--out reports/bestrand_coverage]

Reads the replications saved by configs/replay_coverage_bestrand_vs_srs.yaml, rebuilds the
intervals of a simple random sample (t, z, exact, Wilson) for every simulated evaluation, and
writes:

    <out>/index.html         the report: methods, figures, tables; open it in a browser or
                             serve the folder with `python -m http.server`
    <out>/coverage_long.csv  every number behind the figures, one row per task, method,
                             interval type and budget

The page is self-contained: charts are inline SVG, with no external files or libraries.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from efficient_evals.evaluate import ReplayResult
from efficient_evals.evaluate.coverage import as_if_srs_coverage, standardized_errors

INTERVALS = ("z", "t", "wilson", "exact")
INTERVAL_NAMES = {
    "z": "Normal (z)",
    "t": "Student-t",
    "wilson": "Wilson",
    "exact": "Exact (hypergeometric)",
}
LEVELS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)
NOMINAL = 0.95
FOCUS_N = 200  # the budget used where a figure shows a single budget
Z_EDGES = np.linspace(-4.0, 4.0, 41)  # bins of width 0.2 for the standardized errors
SOURCES = {
    "open-llm-leaderboard-v1": "leaderboard v1",
    "open-llm-leaderboard-v2": "leaderboard v2",
    "helm-capabilities": "HELM",
}
METHOD_LABELS = {
    "srs": "Simple random sample",
    "bestrand-5": "BestRand, 5 probes (treated as SRS)",
    "bestrand-50": "BestRand, 50 probes (treated as SRS)",
}
SHORT = {"srs": "SRS", "bestrand-5": "BestRand-5", "bestrand-50": "BestRand-50"}


# ====================================================================== analysis


@dataclass
class TaskData:
    key: str  # "task (source)"
    task: str
    source: str
    items: int
    history: int
    targets: int
    binary: bool
    score_range: tuple[float, float]
    budgets: tuple[int, ...] = ()
    # [method][interval][n] -> dict of numbers
    cover: dict[str, dict[str, dict[int, dict[str, float]]]] = field(default_factory=dict)
    # [method][n] -> dict of numbers about errors and standardized errors
    errors: dict[str, dict[int, dict[str, float]]] = field(default_factory=dict)
    # [method][n][level] -> coverage of the t interval at that nominal level
    calibration: dict[str, dict[int, dict[float, float]]] = field(default_factory=dict)
    # [method] -> histogram counts of standardized errors at FOCUS_N
    z_counts: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)


def analyse(replays: Path) -> tuple[dict[str, Any], list[TaskData], list[str]]:
    """Every number the report shows, computed from the saved replications."""
    index = json.loads((replays / "index.json").read_text(encoding="utf-8"))
    tasks: dict[str, TaskData] = {}
    methods: list[str] = []
    for entry in index["replays"]:
        result = ReplayResult.load(replays / entry["file"])
        source = SOURCES.get(
            entry["context"].get("harness", ""), entry["context"].get("harness", "?")
        )
        key = f"{entry['task']} ({source})"
        method = entry["method"]
        if method not in methods:
            methods.append(method)
        if key not in tasks:
            tasks[key] = TaskData(
                key,
                entry["task"],
                source,
                entry["items"],
                entry["history"],
                entry["targets"],
                result.binary,
                (float(result.truth.min()), float(result.truth.max())),
                result.budgets,
            )
        data = tasks[key]
        kinds = INTERVALS if result.binary else ("z", "t")
        data.cover[method] = {k: {} for k in kinds}
        data.errors[method], data.calibration[method] = {}, {}
        for b, n in enumerate(result.budgets):
            for kind in kinds:
                c = as_if_srs_coverage(result, b, interval=kind, level=NOMINAL)
                data.cover[method][kind][n] = {
                    "coverage": c.coverage,
                    "coverage_se": c.coverage_se,
                    "p05": float(np.percentile(c.per_target, 5)),
                    "min": float(c.per_target.min()),
                    "below_93": float((c.per_target < 0.93).mean()),
                    "width": c.width,
                    "miss_low": c.miss_low,
                    "miss_high": c.miss_high,
                }
            err = result.error[b].astype(np.float64)
            z = standardized_errors(result, b)
            finite = np.isfinite(z)
            data.errors[method][n] = {
                "bias": float(err.mean()),
                "rmse": float(np.sqrt((err**2).mean())),
                "srs_rmse": float(np.sqrt(((1 - n / result.N) * result.item_variance / n).mean())),
                "z_sd": float(z[finite].std()),
                "z_mean": float(z[finite].mean()),
                "z_q95": float(np.quantile(np.abs(z[finite]), 0.95)),
                "zero_se": float(1 - finite.mean()),
            }
            data.calibration[method][n] = {
                level: as_if_srs_coverage(result, b, interval="t", level=level).coverage
                for level in LEVELS
            }
            data.z_counts.setdefault(method, {})[n] = np.histogram(z[finite], bins=Z_EDGES)[
                0
            ].astype(np.float64)
    return index["config"], list(tasks.values()), methods


def pooled(tasks: list[TaskData], getter) -> float:  # type: ignore[no-untyped-def]
    """Mean over tasks of a per-task number (each task counts equally); NaN if none has it."""
    values = [v for v in (getter(t) for t in tasks) if v is not None]
    return float(np.mean(values)) if values else float("nan")


def cov(task: TaskData, method: str, kind: str, n: int, what: str = "coverage") -> float | None:
    try:
        return task.cover[method][kind][n][what]
    except KeyError:
        return None


# ====================================================================== small HTML helpers


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def pct(value: float | None, digits: int = 1) -> str:
    return "–" if value is None or math.isnan(value) else f"{100 * value:.{digits}f}%"


def num(value: float | None, digits: int = 3) -> str:
    return "–" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def table(head: list[str], rows: list[list[str]], *, caption: str = "", first_left: int = 1) -> str:
    """An HTML table; the first `first_left` columns are left-aligned text, the rest numbers."""
    out = ['<div class="table-wrap"><table>']
    if caption:
        out.append(f"<caption>{caption}</caption>")
    out.append(
        "<thead><tr>"
        + "".join(
            f'<th class="{"text" if i < first_left else "num"}">{esc(h)}</th>'
            for i, h in enumerate(head)
        )
        + "</tr></thead><tbody>"
    )
    for row in rows:
        cells = "".join(
            f'<td class="{"text" if i < first_left else "num"}">{cell}</td>'
            for i, cell in enumerate(row)
        )
        out.append(f"<tr>{cells}</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def figure(number: int, title: str, body: str, notes: dict[str, str], table_html: str) -> str:
    """A figure with its documentation and its table view."""
    notes_html = "".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in notes.items())
    return (
        f'<figure id="fig{number}"><h3>Figure {number}. {esc(title)}</h3>{body}'
        f'<dl class="notes">{notes_html}</dl>'
        f"<details><summary>Table view: the numbers plotted in Figure {number}</summary>{table_html}</details></figure>"
    )


def legend(methods: list[str], extra: str = "") -> str:
    keys = "".join(
        f'<span class="key"><svg width="22" height="10" aria-hidden="true"><line x1="1" y1="5" x2="21" y2="5" class="line s-{i + 1}"/>'
        f'<circle cx="11" cy="5" r="4" class="dot s-{i + 1}"/></svg>{esc(METHOD_LABELS.get(m, m))}</span>'
        for i, m in enumerate(methods)
    )
    return f'<div class="legend">{keys}{extra}</div>'


# ====================================================================== charts (inline SVG)


def nice_ticks(low: float, high: float, target: int = 5) -> list[float]:
    """Round tick values covering [low, high]."""
    span = high - low
    raw = span / max(target, 1)
    power = 10 ** math.floor(math.log10(raw))
    step = min((m * power for m in (1, 2, 5, 10)), key=lambda s: abs(s - raw))
    first = math.ceil(low / step - 1e-9) * step
    ticks = []
    value = first
    while value <= high + 1e-9:
        ticks.append(round(value, 10))
        value += step
    return ticks


def line_panel(
    title: str,
    xs: list[float],
    x_labels: list[str],
    series: list[tuple[str, list[float | None]]],
    *,
    y_range: tuple[float, float],
    y_format,  # type: ignore[no-untyped-def]
    x_title: str,
    y_title: str,
    reference: tuple[float, str] | None = None,
    log_x: bool = False,
    width: int = 470,
    height: int = 300,
    extra_series: list[tuple[str, list[float]]] | None = None,
    tip_format=None,  # type: ignore[no-untyped-def]
    x_ticks: list[tuple[float, str]] | None = None,
) -> str:
    """One line chart: up to three method series on shared axes, with hover bands at each x."""
    left, right, top, bottom = 56, (92 if reference is not None else 16), 30, 46
    plot_w, plot_h = width - left - right, height - top - bottom
    fx = (lambda v: math.log(v)) if log_x else (lambda v: v)
    x0, x1 = fx(xs[0]), fx(xs[-1])
    pad = 0.04 * (x1 - x0)

    def px(v: float) -> float:
        return left + (fx(v) - x0 + pad) / (x1 - x0 + 2 * pad) * plot_w

    def py(v: float) -> float:
        return top + (y_range[1] - v) / (y_range[1] - y_range[0]) * plot_h

    tip_format = tip_format or y_format
    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',
        f'<text class="panel-title" x="{left}" y="16">{esc(title)}</text>',
    ]
    for tick in nice_ticks(*y_range):
        y = py(tick)
        parts.append(
            f'<line class="grid" x1="{left}" x2="{left + plot_w}" y1="{y:.1f}" y2="{y:.1f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{esc(y_format(tick))}</text>'
        )
    parts.append(
        f'<line class="axis" x1="{left}" x2="{left + plot_w}" y1="{top + plot_h}" y2="{top + plot_h}"/>'
    )
    for x, label in x_ticks if x_ticks is not None else zip(xs, x_labels, strict=True):
        parts.append(
            f'<text class="tick" x="{px(x):.1f}" y="{top + plot_h + 16}" text-anchor="middle">{esc(label)}</text>'
        )
    parts.append(
        f'<text class="axis-title" x="{left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle">{esc(x_title)}</text>'
    )
    parts.append(
        f'<text class="axis-title" x="14" y="{top + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {top + plot_h / 2:.1f})">{esc(y_title)}</text>'
    )
    if reference is not None and y_range[0] <= reference[0] <= y_range[1]:
        y = py(reference[0])
        parts.append(
            f'<line class="reference" x1="{left}" x2="{left + plot_w}" y1="{y:.1f}" y2="{y:.1f}"/>'
        )
        parts.append(
            f'<text class="reference-label" x="{left + plot_w + 6}" y="{y + 4:.1f}">{esc(reference[1])}</text>'
        )
    for name, values in extra_series or []:
        points = " ".join(
            f"{px(x):.1f},{py(min(max(v, y_range[0]), y_range[1])):.1f}"
            for x, v in zip(xs, values, strict=True)
        )
        parts.append(
            f'<polyline class="line muted-line" points="{points}"><title>{esc(name)}</title></polyline>'
        )
    for i, (_name, values) in enumerate(series):
        points = " ".join(
            f"{px(x):.1f},{py(v):.1f}" for x, v in zip(xs, values, strict=True) if v is not None
        )
        parts.append(f'<polyline class="line s-{i + 1}" points="{points}"/>')
    if len(xs) <= 12:  # markers only where the points are few enough to read
        for i, (_name, values) in enumerate(series):
            for x, v in zip(xs, values, strict=True):
                if v is not None:
                    parts.append(
                        f'<circle class="dot s-{i + 1}" cx="{px(x):.1f}" cy="{py(v):.1f}" r="4"/>'
                    )
    # hover bands: one per x position, listing every series there
    edges = (
        [left] + [(px(a) + px(b)) / 2 for a, b in zip(xs, xs[1:], strict=False)] + [left + plot_w]
    )
    for k, (x, label) in enumerate(zip(xs, x_labels, strict=True)):
        lines = [f"{x_title}: {label}"]
        for name, values in series:
            if values[k] is not None:
                lines.append(f"{tip_format(values[k])}  {name}")
        for name, values in extra_series or []:
            lines.append(f"{tip_format(values[k])}  {name}")
        parts.append(
            f'<g class="band" tabindex="0" data-tip="{esc(chr(10).join(lines))}">'
            f'<rect x="{edges[k]:.1f}" y="{top}" width="{edges[k + 1] - edges[k]:.1f}" height="{plot_h}"/>'
            f'<line x1="{px(x):.1f}" x2="{px(x):.1f}" y1="{top}" y2="{top + plot_h}"/></g>'
        )
    parts.append("</svg>")
    return "".join(parts)


def dot_rows(
    rows: list[tuple[str, list[float | None]]],
    series_names: list[str],
    *,
    x_range: tuple[float, float],
    x_format,  # type: ignore[no-untyped-def]
    x_title: str,
    reference: tuple[float, str] | None = None,
    width: int = 860,
    label: str = "",
) -> str:
    """A dot plot: one row per task, one dot per method, on a shared horizontal axis."""
    left, right, top, bottom, row_h = 230, 24, 26, 44, 24
    plot_w = width - left - right
    height = top + row_h * len(rows) + bottom

    def px(v: float) -> float:
        v = min(max(v, x_range[0]), x_range[1])
        return left + (v - x_range[0]) / (x_range[1] - x_range[0]) * plot_w

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(label)}">'
    ]
    for tick in nice_ticks(*x_range, target=6):
        x = px(tick)
        parts.append(
            f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + row_h * len(rows)}"/>'
        )
        parts.append(
            f'<text class="tick" x="{x:.1f}" y="{top + row_h * len(rows) + 16}" text-anchor="middle">{esc(x_format(tick))}</text>'
        )
    if reference is not None:
        x = px(reference[0])
        parts.append(
            f'<line class="reference" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{top + row_h * len(rows)}"/>'
        )
        parts.append(
            f'<text class="reference-label" x="{x:.1f}" y="{top - 10}" text-anchor="middle">{esc(reference[1])}</text>'
        )
    parts.append(
        f'<text class="axis-title" x="{left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle">{esc(x_title)}</text>'
    )
    for r, (name, values) in enumerate(rows):
        y = top + row_h * r + row_h / 2
        parts.append(
            f'<text class="row-label" x="{left - 12}" y="{y + 4:.1f}" text-anchor="end">{esc(name)}</text>'
        )
        present = [v for v in values if v is not None]
        if present:
            parts.append(
                f'<line class="span" x1="{px(min(present)):.1f}" x2="{px(max(present)):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
            )
        for i, v in enumerate(values):
            if v is not None:
                parts.append(f'<circle class="dot s-{i + 1}" cx="{px(v):.1f}" cy="{y:.1f}" r="5"/>')
        tip = [name] + [
            f"{x_format(v)}  {s}"
            for s, v in zip(series_names, values, strict=True)
            if v is not None
        ]
        parts.append(
            f'<g class="band row" tabindex="0" data-tip="{esc(chr(10).join(tip))}">'
            f'<rect x="0" y="{top + row_h * r}" width="{width}" height="{row_h}"/></g>'
        )
    parts.append("</svg>")
    return "".join(parts)


# ====================================================================== the page

STYLE = """
:root { color-scheme: light dark; }
body { margin: 0; background: var(--page); color: var(--ink); font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
.viz-root {
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --s-1: #2a78d6; --s-2: #eb6834; --s-3: #1baf7a; --good: #006300;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --s-1: #3987e5; --s-2: #d95926; --s-3: #199e70; --good: #0ca30c;
  }
}
.viz-root { background: var(--page); color: var(--ink); min-height: 100vh; }
main { max-width: 1040px; margin: 0 auto; padding: 32px 20px 80px; }
h1 { font-size: 1.9rem; line-height: 1.2; margin: 0 0 8px; }
h2 { font-size: 1.35rem; margin: 48px 0 12px; padding-top: 12px; border-top: 1px solid var(--grid); }
h3 { font-size: 1.05rem; margin: 0 0 10px; }
p, li, dd { max-width: 78ch; }
.lede { color: var(--ink-2); font-size: 1.05rem; }
code { font: 0.9em ui-monospace, Consolas, monospace; background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 0 4px; }
pre { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; overflow-x: auto; }
pre code { border: 0; padding: 0; background: none; }
nav ol { columns: 2; padding-left: 1.2em; color: var(--ink-2); }
a { color: inherit; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 20px 0; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.tile .label { color: var(--ink-2); font-size: 0.86rem; }
.tile .value { font-size: 2rem; font-weight: 600; line-height: 1.2; margin-top: 2px; }
.tile .sub { color: var(--muted); font-size: 0.82rem; }
figure { margin: 28px 0; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px 18px 12px; }
.single svg.chart { max-width: 760px; }
.panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 8px 18px; }
svg.chart { width: 100%; height: auto; display: block; overflow: visible; }
.chart text { fill: var(--ink-2); font-size: 12px; }
.chart .panel-title { fill: var(--ink); font-size: 13px; font-weight: 600; }
.chart .tick { fill: var(--muted); font-variant-numeric: tabular-nums; }
.chart .axis-title { fill: var(--ink-2); }
.chart .row-label { fill: var(--ink); font-size: 12.5px; }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .axis { stroke: var(--axis); stroke-width: 1; }
.chart .reference { stroke: var(--ink-2); stroke-width: 1; }
.chart .reference-label { fill: var(--ink-2); font-size: 11.5px; }
.chart .span { stroke: var(--axis); stroke-width: 2; stroke-linecap: round; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.muted-line { stroke: var(--muted); }
.dot { stroke: var(--surface); stroke-width: 2; }
.line.s-1 { stroke: var(--s-1); } .dot.s-1 { fill: var(--s-1); }
.line.s-2 { stroke: var(--s-2); } .dot.s-2 { fill: var(--s-2); }
.line.s-3 { stroke: var(--s-3); } .dot.s-3 { fill: var(--s-3); }
.band rect { fill: transparent; }
.band line { stroke: var(--ink-2); stroke-width: 1; opacity: 0; }
.band:hover line, .band:focus line { opacity: 0.55; }
.band.row:hover rect, .band.row:focus rect { fill: var(--ink); opacity: 0.05; }
.band:focus { outline: none; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 20px; margin: 0 0 10px; color: var(--ink-2); font-size: 0.9rem; }
.legend .key { display: inline-flex; align-items: center; gap: 6px; }
.legend .key svg { flex: none; }
dl.notes { display: grid; grid-template-columns: max-content 1fr; gap: 6px 14px; margin: 14px 0 8px; font-size: 0.92rem; }
dl.notes dt { color: var(--ink-2); font-weight: 600; }
dl.notes dd { margin: 0; color: var(--ink-2); }
details { margin: 8px 0 4px; }
summary { cursor: pointer; color: var(--ink-2); font-size: 0.92rem; }
.table-wrap { overflow-x: auto; margin: 10px 0; }
table { border-collapse: collapse; font-size: 0.88rem; min-width: 60%; }
caption { text-align: left; color: var(--ink-2); padding: 0 0 8px; max-width: 90ch; }
th, td { padding: 5px 10px; border-bottom: 1px solid var(--grid); }
th { text-align: right; color: var(--ink-2); font-weight: 600; white-space: nowrap; }
th.text { text-align: left; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.text { text-align: left; }
.defs td.text:first-child { white-space: nowrap; font-weight: 600; }
#tip { position: fixed; z-index: 10; pointer-events: none; background: var(--ink); color: var(--page); padding: 8px 10px; border-radius: 6px;
  font-size: 12.5px; line-height: 1.45; white-space: pre; display: none; font-variant-numeric: tabular-nums; }
.callout { background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--s-1); border-radius: 8px; padding: 12px 16px; margin: 16px 0; }
.small { color: var(--muted); font-size: 0.86rem; }
"""

SCRIPT = """
const tip = document.getElementById('tip');
function show(el, x, y) {
  tip.textContent = el.dataset.tip;
  tip.style.display = 'block';
  const r = tip.getBoundingClientRect();
  tip.style.left = Math.min(x + 14, window.innerWidth - r.width - 8) + 'px';
  tip.style.top = Math.max(8, Math.min(y + 14, window.innerHeight - r.height - 8)) + 'px';
}
document.querySelectorAll('[data-tip]').forEach(el => {
  el.addEventListener('pointermove', e => show(el, e.clientX, e.clientY));
  el.addEventListener('pointerleave', () => { tip.style.display = 'none'; });
  el.addEventListener('focus', () => { const r = el.getBoundingClientRect(); show(el, r.left + r.width / 2, r.top); });
  el.addEventListener('blur', () => { tip.style.display = 'none'; });
});
"""


def build(
    config: dict[str, Any], tasks: list[TaskData], methods: list[str]
) -> tuple[str, list[dict[str, Any]]]:
    budgets = sorted({n for t in tasks for n in t.budgets})
    focus = FOCUS_N if FOCUS_N in budgets else budgets[len(budgets) // 2]
    binary = [t for t in tasks if t.binary]
    graded = [t for t in tasks if not t.binary]
    main_group = [t for t in binary if t.source.startswith("leaderboard")] or binary or tasks
    group_name = (
        f"the {len(main_group)} leaderboard tasks with binary scores"
        if main_group and main_group[0].source.startswith("leaderboard")
        else f"the {len(main_group)} tasks"
    )
    names = [METHOD_LABELS.get(m, m) for m in methods]
    short = [SHORT.get(m, m) for m in methods]
    reps, seed, split = config["replications"], config["seed"], config["split"]

    def pool(
        method: str, kind: str, n: int, what: str = "coverage", group: list[TaskData] | None = None
    ) -> float:
        return pooled(group or main_group, lambda t: cov(t, method, kind, n, what))

    def pool_err(method: str, n: int, what: str, group: list[TaskData] | None = None) -> float:
        return pooled(
            group or main_group,
            lambda t: t.errors[method][n][what] if n in t.errors.get(method, {}) else None,
        )

    # ---------------------------------------------------------------- long table of everything
    long_rows: list[dict[str, Any]] = []
    for t in tasks:
        for m in methods:
            for kind, by_n in t.cover[m].items():
                for n, c in by_n.items():
                    e = t.errors[m][n]
                    long_rows.append(
                        {
                            "task": t.task,
                            "source": t.source,
                            "items": t.items,
                            "targets": t.targets,
                            "score_type": "binary" if t.binary else "graded",
                            "method": m,
                            "interval": kind,
                            "n": n,
                            "nominal_level": NOMINAL,
                            "coverage": c["coverage"],
                            "coverage_mc_se": c["coverage_se"],
                            "coverage_p05_over_systems": c["p05"],
                            "coverage_min_over_systems": c["min"],
                            "share_of_systems_below_93": c["below_93"],
                            "mean_width": c["width"],
                            "miss_truth_below": c["miss_low"],
                            "miss_truth_above": c["miss_high"],
                            "rmse": e["rmse"],
                            "srs_rmse_theory": e["srs_rmse"],
                            "mean_error": e["bias"],
                            "sd_standardized_error": e["z_sd"],
                            "q95_abs_standardized_error": e["z_q95"],
                            "share_zero_se": e["zero_se"],
                        }
                    )

    srs, others = methods[0], methods[1:]
    best = others[0] if others else srs
    z975 = 1.959964
    parts: list[str] = []
    add = parts.append

    # ---------------------------------------------------------------- header and answer
    add(
        "<h1>If a BestRand subset is treated as a simple random sample, do its confidence intervals hold?</h1>"
    )
    add(
        '<p class="lede">BestRand chooses its items by a search, not by simple random sampling (SRS), so the SRS '
        "confidence interval has no guarantee for it. This report measures what happens if that interval is used anyway, "
        "on every benchmark we hold, and compares it with a genuine simple random sample of the same size.</p>"
    )
    c_srs, c_best = pool(srs, "t", focus), pool(best, "t", focus)
    tiles = [
        (f"SRS: coverage of 95% t intervals, n = {focus}", pct(c_srs), "the valid interval"),
        (
            f"{SHORT.get(best, best)} treated as SRS, n = {focus}",
            pct(c_best),
            "nominal level is 95%",
        ),
    ]
    if len(others) > 1:
        tiles.append(
            (
                f"{SHORT.get(others[1], others[1])} treated as SRS, n = {focus}",
                pct(pool(others[1], "t", focus)),
                "nominal level is 95%",
            )
        )
    q_best = pool_err(best, focus, "z_q95")
    tiles.append(
        (
            f"{SHORT.get(best, best)}: SRS interval is wider than needed by",
            pct(z975 / q_best - 1 if q_best else float("nan"), 0),
            f"n = {focus}; see Table 2",
        )
    )
    add(
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><div class="label">{esc(a)}</div><div class="value">{esc(b)}</div><div class="sub">{esc(c)}</div></div>'
            for a, b, c in tiles
        )
        + "</div>"
    )
    add(
        f'<p class="small">Tiles: average over {esc(group_name)}; {reps:,} replications per task and budget.</p>'
    )

    n4 = budgets[min(1, len(budgets) - 1)]  # the budget used to show where the t interval fails
    low_tasks = [t for t in binary if (cov(t, srs, "t", n4) or 1.0) < 0.92]
    sd_srs, sd_best = pool_err(srs, focus, "z_sd"), pool_err(best, focus, "z_sd")
    kinds_here = INTERVALS if main_group and main_group[0].binary else ("z", "t")
    gaps = [pool(best, k, n) - pool(srs, k, n) for k in kinds_here for n in budgets]
    always_more = all(g > 0 for g in gaps)
    below_nominal = [n for n in budgets if pool(best, "t", n) < NOMINAL]
    add('<h2 id="answer">1. The short answer</h2><ul>')
    headline = (
        "Treated as a simple random sample, a BestRand subset gets intervals that cover the truth more often than "
        "the same intervals on a real simple random sample"
        if always_more
        else "Treated as a simple random sample, a BestRand subset does not always cover as often as a real simple random sample"
    )
    scope = (
        f"This holds for every interval type and every budget tested (by {100 * min(gaps):.1f} to {100 * max(gaps):.1f} percentage points). "
        if always_more
        else ""
    )
    wilson_note = (
        f"With the Wilson interval, which sits at its nominal level for SRS ({pct(pool(srs, 'wilson', focus))}), "
        f"{esc(SHORT.get(best, best))} gets {pct(pool(best, 'wilson', focus))}. "
        if "wilson" in kinds_here
        else ""
    )
    small_n_note = (
        f"With the t interval at n = {', '.join(str(n) for n in below_nominal)}, {esc(SHORT.get(best, best))} is still below 95% "
        f"({pct(pool(best, 't', below_nominal[0]))} at n = {below_nominal[0]}): the normal approximation is poor at small n, for any way "
        "of choosing items (last point below)."
        if below_nominal
        else ""
    )
    add(
        f"<li><strong>{headline}.</strong> {scope}"
        f"At n = {focus}, averaged over {esc(group_name)}, a nominal 95% t interval contains the true score "
        f"{pct(c_best)} of the time for {esc(SHORT.get(best, best))}, against {pct(c_srs)} for a real simple random sample. "
        f"{wilson_note}{small_n_note}</li>"
    )
    if sd_best < sd_srs - 0.02:
        add(
            f"<li><strong>The reason is that BestRand is more accurate than the SRS formula assumes.</strong> The SRS standard error "
            f"describes the spread of a random subset's mean. BestRand's actual errors are smaller: measured in units of that "
            f"standard error, their standard deviation is {num(sd_best, 2)} where SRS has {num(sd_srs, 2)} "
            f"(Figure 3). The interval is therefore wider than it needs to be.</li>"
        )
    else:
        add(
            f"<li><strong>BestRand's errors are about as large as the SRS formula assumes.</strong> Measured in units of the SRS "
            f"standard error, their standard deviation is {num(sd_best, 2)}, against {num(sd_srs, 2)} for SRS (Figure 3).</li>"
        )
    add(
        "<li><strong>This is a measurement, not a guarantee.</strong> Nothing in the way BestRand picks items makes the SRS "
        "interval valid. What was measured holds for these target systems, most of which have close relatives among the probes. "
        "Section 5 lists what would break it.</li>"
    )
    if low_tasks:
        low_names = (
            " and ".join(t.task for t in low_tasks)
            if len(low_tasks) <= 2
            else f"{len(low_tasks)} tasks"
        )
        add(
            f"<li><strong>Where the normal approximation fails, it fails for every method.</strong> On {esc(low_names)}, many systems "
            f"score near zero. At n = {n4} the nominal 95% t interval covers {pct(pool(srs, 't', n4, group=low_tasks))} for SRS and "
            f"{pct(pool(best, 't', n4, group=low_tasks))} for {esc(SHORT.get(best, best))} there. The exact interval covers "
            f"{pct(pool(srs, 'exact', n4, group=low_tasks))} and {pct(pool(best, 'exact', n4, group=low_tasks))} (Table 4).</li>"
        )
    add("</ul>")

    add(
        '<nav><strong>Contents</strong><ol><li><a href="#answer">The short answer</a></li><li><a href="#method">How the experiment was run</a></li>'
        '<li><a href="#defs">Definitions</a></li><li><a href="#results">Results</a></li><li><a href="#caveats">What this does not show</a></li>'
        '<li><a href="#reproduce">How to reproduce</a></li><li><a href="#all">All numbers, by task</a></li></ol></nav>'
    )

    # ---------------------------------------------------------------- methods
    add('<h2 id="method">2. How the experiment was run</h2>')
    add(
        "<p>The experiment is a <em>replay</em>: systems whose full results are already known are treated as if they were new, "
        "and evaluated on a subset of items by looking up their stored scores. No model is run. Because the full results "
        "are known, each estimate can be compared with the truth.</p>"
    )
    add("<h3>Data</h3>")
    add(
        "<p>Sixteen cached tasks from three sources: the Open LLM Leaderboard v1 and v2 (thousands of open-weight "
        "systems each) and HELM Capabilities (68 systems, including frontier models). Each task is a matrix of scores, one "
        "row per system and one column per item. Scores are binary (right or wrong) on most tasks and graded (a number "
        "between 0 and 1) on four.</p>"
    )
    add(
        table(
            [
                "Task",
                "Source",
                "Items (N)",
                "History systems",
                "Target systems",
                "Scores",
                "Target scores, lowest to highest",
            ],
            [
                [
                    esc(t.task),
                    esc(t.source),
                    f"{t.items:,d}",
                    f"{t.history:,d}",
                    f"{t.targets:,d}",
                    "binary" if t.binary else "graded",
                    f"{t.score_range[0]:.3f} to {t.score_range[1]:.3f}",
                ]
                for t in tasks
            ],
            caption="<strong>Table 0. The tasks.</strong> History systems are the ones BestRand may take its probes from. Target "
            "systems are held out; every result in this report is about them. A target's score is its mean over all N items.",
            first_left=2,
        )
    )
    add("<h3>Split of systems</h3>")
    add(
        f"<p>For each task, systems are divided at random (seed {split['seed']}): {pct(float(split['targets']), 0) if isinstance(split['targets'], float) else split['targets']} "
        f"are held out as targets and the rest form the history. At most {split.get('max_targets') or 'all'} targets are used per task. "
        "Systems with a missing score, and systems that score 0 on every item, are excluded before the split.</p>"
    )
    add("<h3>The three methods</h3><ul>")
    add(
        "<li><strong>Simple random sample (SRS).</strong> n items drawn at random without replacement from the N items of the task. Every item has the same chance, n/N, of being chosen.</li>"
    )
    add(
        "<li><strong>BestRand, 5 probes.</strong> Draw a random pool of min(4n, N) items. Take 5 probe systems from the history, "
        "spaced evenly over the range of scores. Draw 128 random subsets of n items from the pool, and keep the one on which the "
        "probes' mean scores are closest to their means on the pool (smallest sum of squared differences). This is the method "
        "of Ling et al. (arXiv 2611.00883) with its published settings.</li>"
    )
    add(
        "<li><strong>BestRand, 50 probes.</strong> The same, with 50 probe systems (all of them where the history is shorter).</li></ul>"
    )
    add(
        "<p>All three estimate a target system's score by the plain mean of its scores on the n chosen items. Each target "
        "system gets its own estimate and its own interval; nothing is averaged across systems when estimating.</p>"
    )
    add("<h3>The intervals</h3>")
    add(
        "<p>For every evaluation, the interval a simple random sample would be given is computed from that system's n scores. "
        "For SRS this is the correct interval. For BestRand it is the same formula applied as if the subset had been a simple "
        "random sample, which it was not. Four versions are compared, all at the nominal 95% level unless stated:</p>"
    )
    add(
        table(
            ["Interval", "Formula", "Applies to"],
            [
                ["Normal (z)", "estimate ± 1.960 × SE", "any scores"],
                [
                    "Student-t",
                    "estimate ± t<sub>n−1</sub> × SE, with the 97.5% point of the t distribution on n − 1 degrees of freedom",
                    "any scores",
                ],
                [
                    "Wilson",
                    "the Wilson score interval for a proportion, with the variance multiplied by (N − n)/(N − 1)",
                    "binary scores",
                ],
                [
                    "Exact (hypergeometric)",
                    "all numbers K of right answers among the N items for which seeing x right answers in the sample is not in either 2.5% tail of the hypergeometric distribution; the interval is from the smallest to the largest such K, divided by N",
                    "binary scores",
                ],
            ],
            caption="<strong>Interval formulas.</strong> SE = √((1 − n/N) × s² / n), where s² is the variance of the system's n sampled scores "
            "(divisor n − 1). The factor (1 − n/N) is the finite-population correction. x is the number of right answers in the sample.",
            first_left=3,
        )
    )
    add(
        f"<h3>Replications</h3><p>Each task, method and budget n ({', '.join(str(b) for b in budgets)}) is repeated {reps:,} times "
        f"(replication seed {seed}). In each replication the method chooses one subset, and all target systems are evaluated on it. "
        f"With up to {max(t.targets for t in tasks):,} targets that gives up to {reps * max(t.targets for t in tasks):,} simulated evaluations per task, method and budget. "
        "Budgets larger than a task are skipped.</p>"
    )
    add(
        "<p>During the run, each evaluation's estimate and standard error were saved. The intervals in this report were rebuilt "
        "from those saved values, which is exact: for binary scores the estimate determines the count of right answers, and "
        "the count determines all four intervals. A test in the repository confirms that rebuilt intervals equal the ones "
        "computed during a run.</p>"
    )

    # ---------------------------------------------------------------- definitions
    add('<h2 id="defs">3. Definitions</h2>')
    add(
        '<div class="defs">'
        + table(
            ["Term", "Meaning in this report"],
            [
                ["System", "What is evaluated: one model. Rows of the score matrix."],
                [
                    "Item",
                    "One question or prompt of a task. Columns of the score matrix. A task has N items.",
                ],
                ["Budget, n", "How many items a system is evaluated on."],
                ["Truth", "A target system's mean score over all N items."],
                ["Estimate", "The mean of the system's scores on the n chosen items."],
                ["Error", "Estimate minus truth."],
                [
                    "Evaluation",
                    "One target system evaluated on one chosen subset. The unit that every percentage in this report counts.",
                ],
                ["Nominal level", "The coverage an interval claims; 95% unless stated."],
                [
                    "Coverage",
                    "The share of evaluations whose interval contains the truth. For a valid 95% interval it is at least about 95%.",
                ],
                [
                    "Per-system coverage",
                    "The same share computed for one target system over its replications. Its 5th percentile and minimum over systems show whether some systems are badly served even when the average looks fine.",
                ],
                [
                    "Width",
                    "Upper bound minus lower bound of an interval, in score units (0.10 = 10 percentage points).",
                ],
                [
                    "Monte Carlo SE",
                    "How much a reported coverage would move if the replications were redone with another seed, for the same target systems. Computed from the spread of the per-replication coverage.",
                ],
                [
                    "Standardized error",
                    "Error divided by the SRS standard error of that evaluation. If the standard error describes the method's real uncertainty, standardized errors have standard deviation 1.",
                ],
                [
                    "RMSE",
                    "Root of the mean squared error over all evaluations. For an estimator without bias it equals the standard deviation of the estimate.",
                ],
                [
                    "Treated as SRS",
                    "The SRS interval formula applied to a subset that was not drawn as a simple random sample. In the code these intervals carry the label <code>assumed</code>.",
                ],
            ],
            first_left=2,
        )
        + "</div>"
    )

    # ---------------------------------------------------------------- results
    add('<h2 id="results">4. Results</h2>')

    # Table 1
    mc = [
        t.cover[m][k][n]["coverage_se"]
        for t in main_group
        for m in methods
        for k in t.cover[m]
        for n in t.cover[m][k]
    ]
    mc_range = f"{100 * min(mc):.2f} to {100 * max(mc):.2f}"
    rows1 = []
    for kind in INTERVALS:
        for i, m in enumerate(methods):
            rows1.append(
                [INTERVAL_NAMES[kind] if i == 0 else "", esc(names[i])]
                + [pct(pool(m, kind, n)) for n in budgets]
            )
    add(
        table(
            ["Interval", "Method"] + [f"n = {n}" for n in budgets],
            rows1,
            caption=f"<strong>Table 1. Coverage of nominal 95% intervals, averaged over {esc(group_name)}.</strong> Each cell is the share of "
            f"evaluations whose interval contained the truth, computed per task over all replications and target systems, then averaged "
            f"over tasks with equal weight. A valid interval should show about 95% or more. Monte Carlo standard errors per task are "
            f"{mc_range} percentage points and are listed in the last section.",
            first_left=2,
        )
    )

    # Figure 1
    lows = [pool(m, k, n) for m in methods for k in INTERVALS for n in budgets]
    lows = [v for v in lows if not math.isnan(v)]
    y_low = math.floor((min(lows + [NOMINAL]) - 0.005) * 100) / 100
    panels = []
    for kind in INTERVALS:
        series = [
            (short[i], [None if math.isnan(v := pool(m, kind, n)) else v for n in budgets])
            for i, m in enumerate(methods)
        ]
        panels.append(
            line_panel(
                INTERVAL_NAMES[kind],
                [float(n) for n in budgets],
                [str(n) for n in budgets],
                series,
                y_range=(y_low, 1.0),
                y_format=lambda v: f"{100 * v:.0f}%",
                tip_format=lambda v: f"{100 * v:.1f}%",
                x_title="Items evaluated per system (n)",
                y_title="Coverage",
                reference=(NOMINAL, "nominal 95%"),
                log_x=True,
            )
        )
    fig1_table = table(
        ["Interval", "Method"] + [f"n = {n}" for n in budgets],
        rows1,
        first_left=2,
    )
    add(
        figure(
            1,
            "Coverage of nominal 95% intervals against the budget, by interval type",
            legend(methods) + '<div class="panels">' + "".join(panels) + "</div>",
            {
                "What it shows": f"One panel per interval type. Each line is one method; each point is the coverage at one budget, averaged over {esc(group_name)}.",
                "How it was built": f"For every task, method, budget and interval type: the share of evaluations ({reps:,} replications × target systems) whose interval contains the truth. "
                "Those per-task shares are averaged with equal weight per task. The numbers are those of Table 1.",
                "Axes": "Horizontal: budget n, on a logarithmic scale. Vertical: coverage; the axis does not start at zero. The horizontal rule marks the nominal 95%.",
                "How to read it": "A line on the rule means the interval covers as often as it claims. Above the rule the interval is conservative (wider than needed); below it the interval covers too rarely.",
            },
            fig1_table,
        )
    )

    # Figure 2: per task at the focus budget, t interval
    def per_task_values(getter):  # type: ignore[no-untyped-def]
        return [(t.key, [getter(t, m) for m in methods]) for t in tasks]

    rows2 = per_task_values(lambda t, m: cov(t, m, "t", focus))
    vals2 = [v for _, vs in rows2 for v in vs if v is not None]
    x_low2 = math.floor((min(vals2 + [NOMINAL]) - 0.005) * 100) / 100
    fig2_table = table(
        ["Task"] + names + ["Monte Carlo SE (SRS)"],
        [
            [esc(k)] + [pct(v) for v in vs] + [pct(cov(t, srs, "t", focus, "coverage_se"), 2)]
            for (k, vs), t in zip(rows2, tasks, strict=True)
        ],
    )
    add(
        figure(
            2,
            f"Coverage of nominal 95% t intervals at n = {focus}, task by task",
            legend(methods)
            + dot_rows(
                rows2,
                short,
                x_range=(x_low2, 1.0),
                x_format=lambda v: f"{100 * v:.1f}%",
                x_title="Coverage of nominal 95% t intervals",
                reference=(NOMINAL, "nominal 95%"),
                label="Coverage per task and method",
            ),
            {
                "What it shows": "One row per task, one dot per method: the share of evaluations whose Student-t interval contains the truth.",
                "How it was built": f"For each task and method: all {reps:,} replications at n = {focus} and all target systems; the t interval rebuilt for each evaluation; the share containing the truth. No averaging across tasks.",
                "Axes": "Horizontal: coverage; the axis does not start at zero and values below its left edge are drawn at the edge (see the table view for exact numbers). The vertical rule marks the nominal 95%. The gray bar joins a row's lowest and highest dot.",
                "How to read it": "Dots right of the rule are conservative, dots left of it cover too rarely. The distance between a row's SRS dot and its BestRand dots is the effect of treating BestRand as SRS on that task.",
            },
            fig2_table,
        )
    )

    # Figure 3: SD of standardized errors
    rows3 = per_task_values(
        lambda t, m: t.errors[m][focus]["z_sd"] if focus in t.errors[m] else None
    )
    vals3 = [v for _, vs in rows3 for v in vs if v is not None]
    x3 = (
        math.floor(min(vals3 + [1.0]) * 20 - 0.5) / 20,
        math.ceil(max(vals3 + [1.0]) * 20 + 0.5) / 20,
    )
    fig3_table = table(
        ["Task"]
        + [f"{s}: SD" for s in short]
        + [f"{s}: RMSE" for s in short]
        + ["RMSE of SRS in theory"],
        [
            [esc(t.key)]
            + [num(t.errors[m][focus]["z_sd"], 3) if focus in t.errors[m] else "–" for m in methods]
            + [num(t.errors[m][focus]["rmse"], 4) if focus in t.errors[m] else "–" for m in methods]
            + [num(t.errors[srs][focus]["srs_rmse"], 4) if focus in t.errors[srs] else "–"]
            for t in tasks
        ],
    )
    add(
        figure(
            3,
            f"Why coverage differs: spread of the standardized errors at n = {focus}",
            legend(methods)
            + dot_rows(
                rows3,
                short,
                x_range=x3,
                x_format=lambda v: f"{v:.2f}",
                x_title="Standard deviation of (estimate − truth) / SRS standard error",
                reference=(1.0, "1 = SE is exactly right"),
                label="Standard deviation of standardized errors per task and method",
            ),
            {
                "What it shows": "For each task and method, the standard deviation of the standardized errors: each evaluation's error divided by the standard error the SRS formula reports for it.",
                "How it was built": f"All evaluations at n = {focus}. Standardized error = (estimate − truth) / SE, with SE = √((1 − n/N) s²/n) from that system's sample. Evaluations with SE = 0 (a sample with no variation) are left out; their share is in the long table. The standard deviation is taken over all remaining evaluations of the task.",
                "Axes": "Horizontal: that standard deviation. The vertical rule marks 1.",
                "How to read it": "At 1, the SRS standard error describes the method's real error. Below 1, the method's errors are smaller than the standard error says, so SRS intervals come out too wide. A value of 0.85 means the errors are 15% smaller than claimed.",
            },
            fig3_table,
        )
    )

    # Table 2: how much wider than needed
    rows_w = []
    for i, m in enumerate(methods):
        q = [pool_err(m, n, "z_q95") for n in budgets]
        rows_w.append(
            [esc(names[i]), "95th percentile of |standardized error|"] + [num(v, 2) for v in q]
        )
        rows_w.append(
            ["", "z interval wider than needed by"]
            + [pct(z975 / v - 1, 0) if v and not math.isnan(v) else "–" for v in q]
        )
        rows_w.append(
            ["", "mean width of the 95% t interval"]
            + [num(pool(m, "t", n, "width"), 3) for n in budgets]
        )
    add(
        table(
            ["Method", "Quantity"] + [f"n = {n}" for n in budgets],
            rows_w,
            caption=f"<strong>Table 2. How much wider than necessary the SRS interval is, averaged over {esc(group_name)}.</strong> "
            "The 95th percentile of the absolute standardized error is the multiple of the SRS standard error that would have given "
            'exactly 95% coverage in this experiment; the normal interval uses 1.960. "Wider than needed by" is 1.960 divided by that '
            "percentile, minus 1. A negative value means the interval is narrower than needed. It is a property of this experiment, not something that could be used to shrink an interval for a new "
            "system. Widths are in score units.",
            first_left=2,
        )
    )

    # Figure 4: calibration across nominal levels
    cal_series = []
    for i, m in enumerate(methods):
        cal_series.append(
            (
                short[i],
                [
                    100
                    * (
                        pooled(
                            main_group,
                            lambda t, level=level: t.calibration[m].get(focus, {}).get(level),
                        )
                        - level
                    )
                    for level in LEVELS
                ],
            )
        )
    cal_vals = [v for _, vs in cal_series for v in vs]
    cal_range = (math.floor(min(cal_vals + [0.0]) - 0.5), math.ceil(max(cal_vals + [0.0]) + 0.5))
    fig4_table = table(
        ["Nominal level"] + names,
        [
            [pct(level, 0)]
            + [
                pct(
                    pooled(
                        main_group,
                        lambda t, level=level, m=m: t.calibration[m].get(focus, {}).get(level),
                    )
                )
                for m in methods
            ]
            for level in LEVELS
        ],
    )
    add(
        figure(
            4,
            f"Coverage at other nominal levels (t interval, n = {focus})",
            legend(methods)
            + '<div class="single">'
            + line_panel(
                "Actual coverage minus nominal level",
                [float(i) for i in range(len(LEVELS))],
                [f"{100 * level:.0f}%" for level in LEVELS],
                cal_series,
                y_range=cal_range,
                y_format=lambda v: "0" if abs(v) < 1e-9 else f"{v:+.0f}",
                tip_format=lambda v: f"{v:+.1f} points",
                x_title="Nominal level of the interval",
                y_title="Percentage points",
                reference=(0.0, "0 = as claimed"),
                width=620,
                height=320,
            )
            + "</div>",
            {
                "What it shows": f"Whether the pattern at 95% holds at other levels. Each point is the actual coverage of a t interval built at the nominal level on the horizontal axis, minus that level, averaged over {esc(group_name)}.",
                "How it was built": f"For each nominal level, the t interval was rebuilt for every evaluation at n = {focus} using the t quantile for that level; coverage was computed per task and averaged over tasks. Plotted: 100 × (coverage − nominal level).",
                "Axes": "Horizontal: nominal level, at equal spacing (not to scale). Vertical: difference in percentage points. The rule at 0 means the interval covers exactly as often as it claims.",
                "How to read it": "Points above 0 are conservative at that level: the interval covers more often than it claims. Points below 0 cover less often than claimed. Near 99% there is little room above the nominal level, since coverage cannot exceed 100%.",
            },
            fig4_table,
        )
    )

    # Figure 5: distribution of standardized errors
    centres = (Z_EDGES[:-1] + Z_EDGES[1:]) / 2
    width_z = float(Z_EDGES[1] - Z_EDGES[0])
    dens_series = []
    for i, m in enumerate(methods):
        dens = []
        for t in main_group:
            counts = t.z_counts.get(m, {}).get(focus)
            if counts is not None and counts.sum() > 0:
                dens.append(counts / counts.sum() / width_z)
        dens_series.append(
            (short[i], [float(v) for v in np.mean(dens, axis=0)] if dens else [0.0] * len(centres))
        )
    normal = [float(math.exp(-c * c / 2) / math.sqrt(2 * math.pi)) for c in centres]
    y5 = (0.0, math.ceil(max(max(v) for _, v in dens_series) * 10 + 0.5) / 10)
    fig5_table = table(
        ["Standardized error (bin centre)"] + short + ["Standard normal"],
        [
            [f"{c:+.1f}"] + [num(vs[k], 3) for _, vs in dens_series] + [num(normal[k], 3)]
            for k, c in enumerate(centres)
        ],
    )
    add(
        figure(
            5,
            f"Distribution of the standardized errors at n = {focus}",
            legend(
                methods,
                '<span class="key"><svg width="22" height="10" aria-hidden="true"><line x1="1" y1="5" x2="21" y2="5" class="line muted-line"/></svg>Standard normal curve</span>',
            )
            + '<div class="single">'
            + line_panel(
                "Density of (estimate − truth) / SRS standard error",
                [float(c) for c in centres],
                [f"{c:+.1f}" for c in centres],
                dens_series,
                y_range=y5,
                y_format=lambda v: f"{v:.1f}",
                tip_format=lambda v: f"{v:.3f}",
                x_title="Standardized error",
                y_title="Density",
                width=720,
                height=330,
                extra_series=[("standard normal", normal)],
                x_ticks=[
                    (float(v), f"{v:+d}" if v else "0") for v in (-4, -3, -2, -1, 0, 1, 2, 3, 4)
                ],
            )
            + "</div>",
            {
                "What it shows": "How the standardized errors are distributed for each method, next to the standard normal curve that the z interval assumes.",
                "How it was built": f"Standardized errors at n = {focus} were counted in bins of width {width_z:.1f} from −4 to +4 for each task, converted to a density (share of evaluations per unit), and averaged over {esc(group_name)}. Values beyond ±4 fall outside the plot. The gray curve is the standard normal density at the bin centres.",
                "Axes": "Horizontal: standardized error (bin centres). Vertical: density.",
                "How to read it": "A curve narrower and taller than the gray one means errors are smaller than the SRS standard error claims, so fewer than 5% of evaluations fall beyond ±1.96 and coverage exceeds 95%.",
            },
            fig5_table,
        )
    )

    # Table 3: per-system coverage
    rows3t = []
    for i, m in enumerate(methods):
        for kind in ("t", "exact"):
            rows3t.append(
                [
                    esc(names[i]) if kind == "t" else "",
                    INTERVAL_NAMES[kind],
                    pct(pool(m, kind, focus)),
                    pct(pool(m, kind, focus, "p05")),
                    pct(pool(m, kind, focus, "min")),
                    pct(pool(m, kind, focus, "below_93")),
                    pct(pool(m, kind, focus, "miss_low"), 2),
                    pct(pool(m, kind, focus, "miss_high"), 2),
                ]
            )
    add(
        table(
            [
                "Method",
                "Interval",
                "Coverage",
                "5th percentile over systems",
                "Lowest system",
                "Systems below 93%",
                "Truth below interval",
                "Truth above interval",
            ],
            rows3t,
            caption=f"<strong>Table 3. Coverage system by system, at n = {focus}, averaged over {esc(group_name)}.</strong> "
            f"Each target system has its own coverage: the share of its {reps:,} replications whose interval contained its true score. "
            '"5th percentile" and "Lowest system" are taken over the target systems of a task; "Systems below 93%" is the share of '
            "target systems whose own coverage is under 93%. With this many replications, a system whose true coverage is 95% lands below 93% "
            "by chance about 0.3% of the time. The last two columns split the misses: the share of evaluations where the truth lies below "
            "the interval and above it (each would be 2.5% for an exact symmetric 95% interval). All columns are averaged over tasks.",
            first_left=2,
        )
    )

    # Table 4: tasks where t fails
    if low_tasks:
        rows4 = []
        for t in low_tasks:
            for i, m in enumerate(methods):
                rows4.append(
                    [esc(t.key) if i == 0 else "", esc(names[i])]
                    + [pct(cov(t, m, k, n4)) for k in INTERVALS]
                    + [pct(t.errors[m][n4]["zero_se"])]
                )
        add(
            table(
                ["Task", "Method"]
                + [INTERVAL_NAMES[k] for k in INTERVALS]
                + ["Samples with SE = 0"],
                rows4,
                caption=f"<strong>Table 4. Tasks where the t interval covers under 92% for a real simple random sample (n = {n4}).</strong> "
                "On these tasks many systems get only a few items right, so a sample often contains no right answers at all. Its standard "
                "error is then zero and the z and t intervals have zero width (last column: share of evaluations where that happens). "
                "The failure belongs to the normal approximation, not to how the items were chosen, so it appears for every method.",
                first_left=2,
            )
        )

    # graded tasks
    if graded:
        rows_g = []
        for t in graded:
            for i, m in enumerate(methods):
                rows_g.append(
                    [esc(t.key) if i == 0 else "", esc(names[i])]
                    + [pct(cov(t, m, "t", n)) for n in budgets]
                )
        add(
            table(
                ["Task", "Method"] + [f"n = {n}" for n in budgets],
                rows_g,
                caption="<strong>Table 5. Tasks with graded scores: coverage of nominal 95% t intervals.</strong> The exact and Wilson "
                "intervals need binary scores, so only the t interval is shown (the z interval is in the long table).",
                first_left=2,
            )
        )

    # ---------------------------------------------------------------- caveats
    add('<h2 id="caveats">5. What this does not show</h2><ul>')
    add(
        "<li><strong>No guarantee for a new system.</strong> The SRS interval is valid for SRS because of how the items are drawn, "
        "whatever the system. For BestRand the result above is empirical: it held for these targets because the probes resembled "
        "them. For a system that behaves unlike every probe, BestRand's subset need not be representative, and nothing bounds the error.</li>"
    )
    add(
        "<li><strong>The split of systems is random.</strong> The leaderboard data contains many near-identical systems (fine-tunes and "
        "merges of the same base models), so targets usually have close relatives among the probes. That favours BestRand. A split by "
        "date or by model family is the harder and fairer test, and has not been run yet.</li>"
    )
    add(
        "<li><strong>Conservative is not free.</strong> An interval that covers 98% when 95% was asked for is wider than it needs to be, which wastes part of what BestRand gained.</li>"
    )
    add(
        "<li><strong>One valid alternative already exists.</strong> Spend part of the budget on BestRand's items and the rest on a simple "
        "random sample of the other items. BestRand's items then count exactly and the random part carries a valid interval "
        '(<code>Method("bestrand+srs", (BestRand(), SRS()), SRSMean())</code>). It was not part of this experiment.</li>'
    )
    add(
        f"<li><strong>One seed.</strong> All replications use seed {seed}. Monte Carlo standard errors describe the noise from the "
        "finite number of replications for these target systems; they do not describe how results would change for other systems. "
        "Earlier runs with this seed produced a few cells 3.5 to 4 standard errors from where other seeds put them, with no cause "
        "found (see docs/bestrand_results.md).</li></ul>"
    )

    # ---------------------------------------------------------------- reproduce
    add('<h2 id="reproduce">6. How to reproduce</h2>')
    add(
        "<pre><code>uv run --no-sync python scripts/replay.py configs/replay_coverage_bestrand_vs_srs.yaml\n"
        "uv run --no-sync python scripts/report_bestrand_coverage.py\n"
        "python -m http.server --directory reports/bestrand_coverage 8000   # then open http://localhost:8000</code></pre>"
    )
    add(
        "<p>The first command runs the study and saves every replication under <code>data/replays/coverage_bestrand_vs_srs/</code> "
        "(one file per task and method, plus <code>index.json</code> with the full config). The second rebuilds this page and "
        "<code>coverage_long.csv</code>, which holds every number shown here. The code that rebuilds the intervals is "
        "<code>src/efficient_evals/evaluate/coverage.py</code>; the interval formulas are in <code>src/efficient_evals/estimate/</code>.</p>"
    )
    add(
        "<p>Study configuration used for this page:</p><pre><code>"
        + esc(json.dumps({k: v for k, v in config.items() if k != "tasks"}, indent=2))
        + "</code></pre>"
    )

    # ---------------------------------------------------------------- everything, per task
    add('<h2 id="all">7. All numbers, by task</h2>')
    add(
        "<p>Coverage of nominal 95% intervals for every task, method, interval type and budget, with its Monte Carlo standard error in brackets (both in percent).</p>"
    )
    for t in tasks:
        rows_all = []
        for kind in INTERVALS if t.binary else ("z", "t"):
            for i, m in enumerate(methods):
                cells = []
                for n in budgets:
                    c = t.cover[m][kind].get(n)
                    cells.append(
                        f"{100 * c['coverage']:.1f} ({100 * c['coverage_se']:.2f})" if c else "–"
                    )
                rows_all.append([INTERVAL_NAMES[kind] if i == 0 else "", esc(short[i])] + cells)
        add(
            f"<details><summary>{esc(t.key)}: {t.items:,d} items, {t.targets:,d} target systems, {'binary' if t.binary else 'graded'} scores</summary>"
        )
        add(
            table(["Interval", "Method"] + [f"n = {n}" for n in budgets], rows_all, first_left=2)
            + "</details>"
        )

    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>BestRand treated as SRS: interval coverage</title><style>{STYLE}</style></head>"
        f'<body><div class="viz-root"><main>{"".join(parts)}</main></div><div id="tip" role="status"></div><script>{SCRIPT}</script></body></html>'
    )
    return page, long_rows


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--replays", default="data/replays/coverage_bestrand_vs_srs")
    ap.add_argument("--out", default="reports/bestrand_coverage")
    args = ap.parse_args()

    config, tasks, methods = analyse(Path(args.replays))
    page, long_rows = build(config, tasks, methods)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    with (out / "coverage_long.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(long_rows[0]))
        writer.writeheader()
        writer.writerows(long_rows)
    print(
        f"{len(tasks)} tasks, {len(methods)} methods -> {out / 'index.html'} ({len(page) // 1024} KB), {len(long_rows)} rows in coverage_long.csv"
    )


if __name__ == "__main__":
    main()
