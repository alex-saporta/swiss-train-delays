"""Propagation figures, from the outputs of trains.propagation.

    uv run python -m trains.figures 2026-06     # propagation figures of one month
    uv run python -m trains.figures grid        # stations and H3 over the grid period (after trains.h34)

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


def station_map(st, path):
    """Where delay is added over the grid period: one dot per station, area = hours added."""
    from trains.stations import latest, load_versions, locate
    day = pd.Timestamp("2025-05-01")
    located, _ = locate(pd.DataFrame({"BPUIC": st["BPUIC"], "BETRIEBSTAG": day}), load_versions(latest()))
    m = st.merge(located[["BPUIC", "lon", "lat"]], on="BPUIC", how="left").dropna(subset=["lon", "lat"])
    m = m[m["passages"] >= 1000].sort_values("added_s")
    fig, ax = plt.subplots(figsize=(7.2, 4.8), facecolor="#fcfcfb")
    hours = m["added_s"] / 3600
    per = m["per_passage_s"].clip(upper=120)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#86b6ef", "#2a78d6", "#0d366b"])
    sc = ax.scatter(m["lon"], m["lat"], s=4 + hours / hours.max() * 400, c=per, cmap=cmap, vmin=0, vmax=120,
                    edgecolors="#fcfcfb", linewidths=0.6, alpha=0.9)
    placed = []
    for _, r in m.sort_values("added_s", ascending=False).head(10).iterrows():
        if any(abs(r["lon"] - x) < 0.12 and abs(r["lat"] - y) < 0.08 for x, y in placed):
            continue  # a neighbour is already named (Zurich Hardbruecke next to Zurich HB)
        placed.append((r["lon"], r["lat"]))
        ax.annotate(r["name"], (r["lon"], r["lat"]), textcoords="offset points", xytext=(6, 6), fontsize=7.5, color=INK)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.01)
    cb.set_label("delay added per train passage (s, capped at 120)", fontsize=8, color=MUTED)
    cb.ax.tick_params(labelsize=8, colors=MUTED)
    ax.set_aspect(1 / np.cos(np.radians(46.8)))
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Where delay is added, November 2024 to October 2025", fontsize=11, color=INK, loc="left")
    finish(fig, path, f"{len(m):,} stations with 1,000 passages or more; dot area = hours added (steps of 60 s or more, origin included); stations next to a named one are not named.")


def top_stations(st, path, n=15):
    t = st.sort_values("added_s", ascending=False).head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), facecolor="#fcfcfb")
    ax.barh(t["name"], t["added_s"] / 3600, color=SERIES[0], height=0.7)
    for i, (_, r) in enumerate(t.iterrows()):
        ax.text(r["added_s"] / 3600, i, f"  {r['per_passage_s']:.0f} s per passage", va="center", fontsize=7.5, color=MUTED)
    ax.set_xlabel("hours of delay added", fontsize=9, color=INK)
    ax.tick_params(axis="y", labelsize=8.5, colors=INK)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"The {n} stations that add the most delay", fontsize=11, color=INK, loc="left")
    finish(fig, path, "November 2024 to October 2025; steps of 60 s or more, origin delay included.")


def h3_by_month(h34, path):
    per = h34["H3"]["per_month"]
    months = list(per)
    y = [100 * per[m]["share_present_at_origin"] for m in months]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), facecolor="#fcfcfb")
    ax.plot(range(len(months)), y, color=SERIES[0], linewidth=2, marker="o", markersize=5)
    ax.axhline(50, color=MUTED, linewidth=0.8, linestyle="--")
    ax.annotate("H3 threshold", (0, 50), textcoords="offset points", xytext=(2, 4), fontsize=8, color=MUTED)
    ax.set_xticks(range(len(months)), [m[2:] for m in months], fontsize=8)
    ax.set_ylabel("% of terminus delay present at origin", fontsize=9, color=INK)
    ax.set_ylim(0, 100)
    style(ax)
    ax.set_title("Terminus delay already present at departure, by month", fontsize=11, color=INK, loc="left")
    finish(fig, path, "Trips with a REAL terminus arrival 3 min late or more; sum of origin delays / sum of terminus delays.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM, or grid")
    args = parser.parse_args()
    if args.month == "grid":
        FIGURES.mkdir(exist_ok=True)
        st = pd.read_parquet(RESULTS / "grid-stations.parquet")
        station_map(st, FIGURES / "grid-station-map.png")
        top_stations(st, FIGURES / "grid-top-stations.png")
        h3_by_month(json.loads((RESULTS.parent / "h34.json").read_text(encoding="utf-8")), FIGURES / "grid-h3-by-month.png")
        print(sorted(p.name for p in FIGURES.glob("grid-*.png")))
        return
    result = json.loads((RESULTS / f"{args.month}.json").read_text(encoding="utf-8"))
    st = pd.read_parquet(RESULTS / f"{args.month}-stations.parquet")
    FIGURES.mkdir(exist_ok=True)
    already_present(result, args.month, FIGURES / f"{args.month}-already-present.png")
    stations(st, result, args.month, FIGURES / f"{args.month}-stations.png")
    transitions(result, args.month, FIGURES / f"{args.month}-transitions.png")
    print(sorted(p.name for p in FIGURES.glob(f"{args.month}-*.png")))


if __name__ == "__main__":
    main()
