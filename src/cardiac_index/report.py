"""Readable figures, numerical exports and a self-contained HTML report."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .api import AnalysisResult

# Colours of the accompanying paper: components, index, a sequential ramp for the bands, neutral greys
COMPONENT = {"K": "#4a3aa7", "D": "#008300", "S": "#c98500"}
INDEX, INK, MUTED, BLOCK, REST = "#eb6834", "#333333", "#6b6a66", "#b5b4ae", "#009E73"
BANDS = {"Low": "#f7cdb6", "Medium": "#ef8f5e", "High": "#c74a17", "Unscored": "#d9d9d9"}
TILDE = {c: rf"$\tilde{{{c}}}$" for c in COMPONENT}


def write_numbers(result: AnalysisResult, outdir: str | Path) -> list[Path]:
    """Write window and second tables as CSV and JSON, plus intervals and summary."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in (("windows", result.windows), ("seconds", result.seconds)):
        csv, js = out / f"{name}.csv", out / f"{name}.json"
        table.to_csv(csv, index=False)
        table.to_json(js, orient="records", double_precision=12)
        paths.extend([csv, js])
    iv = result.intervals
    pd.DataFrame({"t": iv.t, "rr": iv.rr, "valid": iv.valid, "causal_valid": iv.causal_valid, "excluded": iv.excluded,
                  "run": iv.run}).to_csv(out / "intervals.csv", index=False)
    result.annotations.to_csv(out / "annotations.csv", index=False)
    summary = out / "summary.json"
    summary.write_text(json.dumps(result.summary, indent=2, allow_nan=False) + "\n")
    return paths + [out / "intervals.csv", out / "annotations.csv", summary]


def make_plots(result: AnalysisResult, outdir: str | Path) -> list[Path]:
    """Save five figures and a one-page overview (PNG and PDF) with an 8 pt font and colour-blind safe colours."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    w, sec, iv = result.windows, result.seconds, result.intervals
    t = (w.t0 + w.t1) / 2
    blocks = result.summary["blocks"]
    thresholds = (100 / 3, 200 / 3) if result.summary["scale"] == "surprise" else (90, 99)

    def shade(ax: Any, xlabel: bool = True) -> None:
        for i, block in enumerate(result.annotations.itertuples()):
            ax.axvspan(block.start, block.end, color=BLOCK, alpha=0.16 if i % 2 == 0 else 0.26, lw=0)
        ax.axvspan(*result.reference.rest, color=REST, alpha=0.22, lw=0, label="Calibration rest")
        if xlabel:
            ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.2)

    def block_labels(ax: Any) -> None:
        """Label blocks above the axes, raising a label to a new row when it would touch its left neighbour."""
        texts = [ax.annotate(block.label, (0.5 * (block.start + block.end), 1.0), xycoords=ax.get_xaxis_transform(),
                             xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)
                 for block in result.annotations.itertuples()]
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        rows: list[float] = []
        for text in texts:
            box = text.get_window_extent(renderer)
            row = next((i for i, right in enumerate(rows) if right + 6 < box.x0), len(rows))
            rows[row:row + 1] = [box.x1]
            text.xyann = (0, 2 + 10 * row)

    def intervals(ax: Any, xlabel: bool = True, legend: bool = True) -> None:
        ax.plot(iv.t, np.where(iv.valid, iv.rr, np.nan), color=INK, lw=0.5, label="Valid intervals")
        ax.scatter(iv.t[~iv.valid], iv.rr[~iv.valid], s=7, color="#D55E00", label="Rejected intervals", zorder=3)
        ax.set_ylabel("Beat interval (s)")
        shade(ax, xlabel=xlabel)
        if legend:
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    def components(ax: Any, xlabel: bool = True, legend: bool = True) -> None:
        for component, color in COMPONENT.items():
            ax.plot(t, w[f"{component}~"], color=color, label=TILDE[component], lw=0.9)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_ylabel("Components\n(rest units)")
        shade(ax, xlabel=xlabel)
        if legend:
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    def windowed(ax: Any, xlabel: bool = True) -> None:
        ax.plot(t, w.I, color=INDEX, lw=0.9)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_ylabel("Windowed index I")
        shade(ax, xlabel=xlabel)

    def score(ax: Any, legend: bool = True) -> None:
        ax.plot(sec.t, sec.score, color=INDEX, lw=0.9)
        for value, style, label in zip(thresholds, ("--", "-"), ("Medium", "High")):
            ax.axhline(value, color=MUTED, ls=style, lw=0.8, label=f"{label} from {value:.3g}")
        ax.set_ylim(0, 103)
        ax.set_ylabel("Continuous score\n(0–100)")
        shade(ax)
        if legend:
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    def compass(ax: Any, fig: Any, compact: bool = False) -> None:
        ax.plot(w["S~"], w["D~"], color="#999999", alpha=0.45, lw=0.5)
        points = ax.scatter(w["S~"], w["D~"], c=t, cmap="cividis", s=9)
        ax.axhline(0, color="black", lw=0.5)
        ax.axvline(0, color="black", lw=0.5)
        ax.set_xlabel(rf"{TILDE['S']}: slower ← rest → faster (rest units)")
        ax.set_ylabel(rf"{TILDE['D']}: departure of the beat pattern" + ("\n" if compact else " ") + "(rest units)")
        fig.colorbar(points, ax=ax, label="Time (s)")
        ax.grid(alpha=0.2)

    def bands(ax: Any) -> None:
        left = np.zeros(len(blocks))
        for band, color in BANDS.items():
            vals = np.array([b["unscored_seconds"] if band == "Unscored" else b["seconds_in_band"][band] for b in blocks])
            ax.barh(np.arange(len(blocks)), vals, left=left, color=color, label=band, edgecolor="white", lw=0.8)
            left += vals
        ax.set_yticks(np.arange(len(blocks)), [b["label"] for b in blocks])
        ax.invert_yaxis()
        ax.set_xlim(0, max(1.0, float(left.max())) * 1.02)
        ax.set_xlabel("Time in band (s)")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.2, axis="x")

    def save(fig: Any, name: str, pdf: bool = False) -> None:
        path = out / f"{name}.png"
        fig.savefig(path, dpi=200 if pdf else 150)
        paths.append(path)
        if pdf:
            fig.savefig(out / f"{name}.pdf")
            paths.append(out / f"{name}.pdf")
        plt.close(fig)

    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8, "figure.constrained_layout.use": True}):
        fig = plt.figure(figsize=(7.09, 7.6))
        grid = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 1.05, 1.75], width_ratios=[1.35, 1])
        top = fig.add_subplot(grid[0, :])
        axes = [top] + [fig.add_subplot(grid[i, :], sharex=top) for i in (1, 2, 3)]
        intervals(axes[0], xlabel=False, legend=False)
        components(axes[1], xlabel=False, legend=False)
        windowed(axes[2], xlabel=False)
        score(axes[3], legend=False)
        for ax in axes[:3]:
            ax.tick_params(labelbottom=False)
        lower = [fig.add_subplot(grid[4, 0]), fig.add_subplot(grid[4, 1])]
        bands(lower[0])
        compass(lower[1], fig, compact=True)
        handles = {}
        for ax in (axes[0], axes[1], axes[3]):
            for handle, label in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(label, handle)
        labels = list(handles)
        order = [labels[i] for i in (0, 3, 1, 4, 2, 5, 6, 7)] if len(labels) == 8 else labels   # filled by column
        fig.legend([handles[k] for k in order], order, loc="outside upper center", ncol=4, frameon=False)
        block_labels(axes[0])
        for letter, ax in zip("ABCDEF", axes + lower):
            ax.text(-0.01, 1.0, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold")
        save(fig, "overview", pdf=True)

        fig, ax = plt.subplots(figsize=(9, 2.8))
        intervals(ax)
        block_labels(ax)
        save(fig, "intervals")

        fig, ax = plt.subplots(figsize=(9, 2.8))
        components(ax)
        block_labels(ax)
        save(fig, "components")

        fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
        windowed(axes[0], xlabel=False)
        score(axes[1])
        block_labels(axes[0])
        save(fig, "index_score")

        fig, ax = plt.subplots(figsize=(5, 4))
        compass(ax, fig)
        save(fig, "compass")

        fig, ax = plt.subplots(figsize=(8, max(2.8, 0.3 * len(blocks) + 1.3)))
        bands(ax)
        save(fig, "bands")
    return paths


def make_report(result: AnalysisResult, outdir: str | Path) -> Path:
    """Write tables, PNGs and an HTML report with all figures embedded."""
    out = Path(outdir)
    write_numbers(result, out)
    figures = [p for p in make_plots(result, out) if p.suffix == ".png"]
    blocks = []
    for block in result.summary["blocks"]:
        blocks.append({"Block": block["label"], "Mean index": block["mean_index"],
                       "Median score": block["median_score"],
                       **{f"{band} (s)": n for band, n in block["seconds_in_band"].items()},
                       "Unscored (s)": block["unscored_seconds"], "Direction": block["direction"],
                       "First sustained High (s)": block["first_sustained_high"]})
    table = pd.DataFrame(blocks).to_html(index=False, na_rep="—", float_format=lambda x: f"{x:.2f}", escape=True)
    captions = ["Overview: (A) beat intervals, (B) components, (C) windowed index, (D) continuous score with band "
                "thresholds, (E) time in each band per block and (F) cardiac compass.",
                "Beat intervals, calibration rest and annotated blocks.", "Components in population rest units.",
                "Windowed index and the causal continuous score. Gaps remain blank.",
                "Cardiac compass trajectory. Positive S means faster beats relative to rest.",
                "Time in each band per block. Unscored time includes warm-up and signal gaps."]
    images = []
    for path, caption in zip(figures, captions):
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        images.append(f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{encoded}"><figcaption>{caption}</figcaption></figure>')
    s = result.summary
    smoothing_note = "" if s["smooth"] == s["population_online_smooth"] else f" The selected smoothing ({s['smooth']:g} s) differs from the {s['population_online_smooth']:g} s population CDF."
    text = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cardiac index report</title>
<style>body{{font:15px system-ui,sans-serif;color:#202020;max-width:1100px;margin:32px auto;padding:0 20px}}img{{width:100%;height:auto}}figure{{margin:28px 0}}figcaption{{color:#555}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}.table{{overflow-x:auto}}.note{{background:#f2f5f7;padding:16px}}</style>
<h1>Cardiac index report</h1>
<p>Calibration rest: {s['rest'][0]:g}–{s['rest'][1]:g} s. Window: {s['window']:g} s.
Online memory: {s['tau']:g} s. Causal smoothing: {s['smooth']:g} s.</p>
<p class="note">This index measures departure from a recent personal rest. It does not identify stress itself.
Population constants: {html.escape(s['population_status'])}, generated {html.escape(s['population_generated_utc'])}.{smoothing_note}</p>
<p>Score scale: {html.escape(s['scale'])}. On the surprise scale, 33.3 corresponds to one in ten resting moments,
66.7 to one in a hundred, and 100 to one in a thousand or rarer. First sustained High is the start of ten consecutive
High seconds. Missing seconds interrupt an episode. Summaries use the displayed 1 Hz index.</p>
<h2>Blocks</h2><div class="table">{table}</div>
{''.join(images)}
<p>Window and second CSV and JSON files, intervals, annotations and summary.json accompany this report.</p>
</html>"""
    path = out / "report.html"
    path.write_text(text)
    return path
