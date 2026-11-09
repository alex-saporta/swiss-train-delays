"""Propagation figures, from the outputs of trains.propagation.

    uv run python -m trains.figures 2026-06

Writes figures/<month>-<name>.png. Data: opentransportdata.swiss.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trains.propagation import BAND_NAMES, FRACTIONS, RESULTS, SEGMENT  # noqa: E402
from trains.strata import STRATA  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SOURCE = "Data: opentransportdata.swiss"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def finish(fig, path, note):
    bottom = fig.get_tightbbox(fig.canvas.get_renderer()).y0 / fig.get_figheight()  # below the axis labels
    fig.text(0.01, bottom - 0.02, f"{note}  {SOURCE}", fontsize=7.5, color=MUTED, ha="left", va="top")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)


def already_present(result, month, path):
    """H3: share of the terminus delay already there when the train leaves a given point of its run."""
    trips = result["trips"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor="#fcfcfb")
    x = [0, *(100 * f for f in FRACTIONS)]
    for color, band in zip(SERIES, BAND_NAMES[2:]):  # shares are unstable when the terminus delay is near 0
        e = trips[band]
        y = [100 * e["dep_0"]["aggregate_share"], *(100 * e[f"frac_{f}"]["aggregate_share"] for f in FRACTIONS)]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, label=f"terminus delay {band} ({e['trips']:,} trips)")
        ax.annotate(f"{y[0]:.0f} %", (x[0], y[0]), textcoords="offset points", xytext=(8, -3), fontsize=8.5, color=INK)
    ax.axhline(100, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_xticks(x, ["origin", "25 % of stops", "50 %", "75 %"])
    ax.set_ylabel("delay at departure, as % of terminus delay", fontsize=9, color=INK)
    ax.set_ylim(0, 115)
    ax.set_title("How much of the terminus delay is already there", fontsize=11, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    finish(fig, path, f"{month}, trips with a REAL terminus arrival and REAL departure at the point shown; sum over trips.")


def lorenz(values):
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    return np.linspace(0, 100, len(v) + 1), np.concatenate([[0], 100 * np.cumsum(v) / v.sum()])


def stations(st, result, month, path):
    """H4: cumulative share of added delay over stations sorted by added delay, against traffic."""
    added = sum(st[f"{k}_added_large"] for k in SEGMENT)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor="#fcfcfb")
    for color, values, label in ((SERIES[0], added, "delay added (steps of 60 s or more)"),
                                 (SERIES[1], st["passages"], "train passages")):
        x, y = lorenz(values)
        ax.plot(x, y, color=color, linewidth=2, label=label)
    share = 100 * result["stations"]["segment_large"]["top5_share_added"]
    ax.axvline(5, color=MUTED, linewidth=0.8, linestyle="--")
    ax.annotate(f"top 5 % of stations: {share:.0f} % of added delay", (5, share), textcoords="offset points",
                xytext=(8, -12), fontsize=8.5, color=INK)
    ax.set_xlabel("stations, sorted by the quantity shown (%)", fontsize=9, color=INK)
    ax.set_ylabel("cumulative share (%)", fontsize=9, color=INK)
    ax.set_xlim(0, 100), ax.set_ylim(0, 102)
    ax.set_title("Where delay is added", fontsize=11, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    finish(fig, path, f"{month}, {len(st):,} stations; origin delay and departure-to-departure steps, REAL times only.")


def transitions(result, month, path):
    """M1: probability of the state at the next stop given the state at this stop, all lines pooled."""
    counts = np.asarray(result["transitions"], dtype=float)
    p = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.2), facecolor="#fcfcfb")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#86b6ef", "#2a78d6", "#0d366b"])
    ax.imshow(p, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(p)):
        for j in range(len(p)):
            if p[i, j] >= 0.005:
                ax.text(j, i, f"{100 * p[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="#fcfcfb" if p[i, j] > 0.45 else INK)
    ax.set_xticks(range(len(STRATA)), STRATA, rotation=40, ha="right", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(STRATA)), [f"{s}  ({int(n):,})" for s, n in zip(STRATA, counts.sum(axis=1))], fontsize=8.5, color=MUTED)
    ax.set_xlabel("delay at the next stop (arrival)", fontsize=9, color=INK)
    ax.set_ylabel("delay at this stop (transitions)", fontsize=9, color=INK)
    ax.set_title("From one stop to the next: transition probabilities (%)", fontsize=11, color=INK, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    finish(fig, path, f"{month}, all lines pooled; cells under 0.5 % left blank.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM")
    args = parser.parse_args()
    result = json.loads((RESULTS / f"{args.month}.json").read_text(encoding="utf-8"))
    st = pd.read_parquet(RESULTS / f"{args.month}-stations.parquet")
    FIGURES.mkdir(exist_ok=True)
    already_present(result, args.month, FIGURES / f"{args.month}-already-present.png")
    stations(st, result, args.month, FIGURES / f"{args.month}-stations.png")
    transitions(result, args.month, FIGURES / f"{args.month}-transitions.png")
    print(sorted(p.name for p in FIGURES.glob(f"{args.month}-*.png")))


if __name__ == "__main__":
    main()
