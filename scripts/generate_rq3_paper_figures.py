"""Rebuild the two RQ3 manuscript figures from the pinned setpiece outputs.

From a setpiece checkout after the pipeline run:
    python scripts/generate_rq3_paper_figures.py --config configs/default.yaml --output paper/figures
The script can also be invoked from the paper source package with absolute paths.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

from setpiece.config import load_config
from setpiece.io import read_table
from setpiece.plots.pitch import GOAL_Y, PITCH_LENGTH
from setpiece.plots.snapshot import plot_snapshot
from setpiece.rq3.features import FEATURES, KEY, snapshot_players, visible_polygon, zones
from setpiece.rq3.geometry import points_in_polygon, zone_grid
from setpiece.rq3.report import representative_rows

PINNED_SHA = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
EXAMPLE_MATCH = 3869685
EXAMPLE_EVENT = "23ed67c0-9e72-433c-8ce4-f97e004a074c"
WORLDCUP = (43, 106)
ATTACK = "#B13F27"
DEFENCE = "#2458A6"
VISIBLE = "#AEC7C0"
EDGE = "#40645C"
INK = "#233841"
MISS = "#9F1D40"
HIGHLIGHT = "#DCEBE5"


def point(marker, color, label):
    return Line2D(
        [],
        [],
        linestyle="none",
        marker=marker,
        markersize=4.1,
        markerfacecolor=color,
        markeredgecolor=color,
        label=label,
    )


def visible_key():
    return Patch(facecolor=VISIBLE, edgecolor=EDGE, alpha=0.55, label="Visible area")


def player_keys():
    return [
        point("o", ATTACK, "Attacker"),
        point("o", DEFENCE, "Defender"),
        point("s", INK, "Keeper"),
    ]


def outline(ax, box, *, highlight=False, dashed=False):
    x0, x1, y0, y1 = box
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            linewidth=0.7,
            facecolor=HIGHLIGHT if highlight else "none",
            edgecolor=EDGE if highlight else INK,
            linestyle="--" if dashed else "-",
        )
    )


def shrink_snapshot(ax, row, cfg, *, xlim, ylim):
    plot_snapshot(row, row, ax, cfg)
    ax.get_legend().remove()
    for collection in ax.collections:
        collection.set_sizes(collection.get_sizes() * 0.54)
        collection.set_linewidth(0.37)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_axis_off()


def save_vector(fig, out):
    fig.savefig(out, bbox_inches="tight", pad_inches=0.025, metadata={"CreationDate": None})
    plt.close(fig)


def camera_figure(cfg, out):
    row = (
        read_table("corner_360", cfg, [WORLDCUP])
        .query("match_id == @EXAMPLE_MATCH and event_id == @EXAMPLE_EVENT")
        .iloc[0]
        .to_dict()
    )
    corner = (
        read_table("derived/rq1_corners", cfg, [WORLDCUP])
        .query("match_id == @EXAMPLE_MATCH and event_id == @EXAMPLE_EVENT")
        .iloc[0]
    )
    row["corner_side"] = corner.corner_side
    polygon = visible_polygon(row["visible_area"], row["corner_side"])
    xy, _, _ = snapshot_players(row["players"], row["corner_side"])
    boxes = zones(cfg)
    step = cfg.p("zone_grid_step")
    grid_by_zone = {name: zone_grid(*box, step) for name, box in boxes.items()}
    far_six = grid_by_zone["far_central_six"]
    far_visible = points_in_polygon(far_six, polygon)
    missed = far_six[~far_visible]
    if len(xy) != 18 or not points_in_polygon(xy, polygon).all():
        raise ValueError("The pinned example no longer has 18 of 18 players in the polygon")
    if len(far_six) != 77 or not np.array_equal(missed, [[120.0, 50.0]]):
        raise ValueError("The pinned example no longer has the expected uncovered grid point")
    grid = np.unique(np.concatenate(list(grid_by_zone.values())), axis=0)
    passed = points_in_polygon(grid, polygon)

    fig, (left, right) = plt.subplots(1, 2, figsize=(3.30, 2.06))
    fig.subplots_adjust(left=0.02, right=0.99, bottom=0.13, top=0.90, wspace=0.04)
    shrink_snapshot(left, row, cfg, xlim=(69, 122), ylim=(68, -2))
    left.set_title("(a) Recorded players", fontsize=8, pad=2)
    left.annotate(
        "Grid in (b)",
        xy=(102, 31),
        xytext=(77, 23),
        fontsize=6.8,
        color=INK,
        arrowprops={"arrowstyle": "->", "linewidth": 0.6, "color": INK},
    )
    right.add_patch(Polygon(polygon, facecolor=VISIBLE, edgecolor=EDGE, lw=0.8, alpha=0.50))
    for box in boxes.values():
        outline(right, box, dashed=True)
    right.scatter(*grid[passed].T, s=2.1, color=EDGE, linewidths=0, zorder=3)
    right.scatter(*grid[~passed].T, s=15, color=MISS, marker="x", linewidths=0.9, zorder=4)
    right.text(108, 29.4, "Deep", ha="center", va="bottom", fontsize=6.6, color=INK)
    right.text(117, 29.4, "Six-yard", ha="center", va="bottom", fontsize=6.6, color=INK)
    for y, name in [(35, "Near"), (45, "Far")]:
        right.text(101.5, y, name, ha="right", va="center", fontsize=6.6, color=INK)
    right.set(xlim=(97, 122), ylim=(52.5, 26.8), aspect="equal")
    right.set_axis_off()
    right.set_title("(b) Zone-visibility grid", fontsize=8, pad=2)
    fig.legend(
        handles=[*player_keys(), visible_key()],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=6.5,
        handlelength=1.0,
        columnspacing=1.15,
        handletextpad=0.3,
        bbox_to_anchor=(0.5, 0.006),
    )
    save_vector(fig, out)


def spatial_centroids(cfg, out):
    centers = read_table("derived/rq3_centroids", cfg).sort_values("label")
    features = read_table("derived/rq3_features", cfg)
    labels = read_table("derived/rq3_labels", cfg)[[*KEY, "label"]]
    assigned = features.merge(labels, on=KEY, validate="one_to_one")
    by_cluster = assigned.groupby("label", sort=True)
    if not np.array_equal(centers["n"].to_numpy(), by_cluster.size().to_numpy()):
        raise ValueError("Cluster sizes disagree with the pinned assignments")
    if not np.allclose(
        centers[FEATURES].to_numpy(float), by_cluster[FEATURES].mean().to_numpy(float)
    ):
        raise ValueError("Centroids disagree with the means of the pinned assignments")

    labels_for_examples = labels[["match_id", "event_id", "label"]]
    nearest = representative_rows(features, labels_for_examples, centers, n=1)
    pairs = list(
        nearest[["competition_id", "season_id"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    frame_fields = read_table("corner_360", cfg, pairs)[[*KEY, "visible_area", "players"]]
    examples = nearest.merge(frame_fields, on=KEY, validate="one_to_one").set_index("label")
    if len(examples) != len(centers):
        raise ValueError("Every cluster should have one observed example")

    boxes = zones(cfg)
    fig, axes = plt.subplots(
        2,
        len(centers),
        figsize=(6.65, 2.55),
        gridspec_kw={"height_ratios": [1.04, 1]},
        squeeze=False,
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.90, hspace=0.19, wspace=0.19)
    for col, center in enumerate(centers.to_dict("records")):
        ax = axes[0, col]
        label = center["label"]
        peak = max(boxes, key=lambda name: center[f"att_{name}"] + center[f"def_{name}"])
        for name, box in boxes.items():
            outline(ax, box, highlight=name == peak)
            x0, x1, y0, y1 = box
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            ax.text(
                x,
                y - 1.35,
                f"{center[f'att_{name}']:.1f} A",
                color=ATTACK,
                ha="center",
                va="center",
                fontsize=8.0,
                weight="semibold",
            )
            ax.text(
                x,
                y + 1.35,
                f"{center[f'def_{name}']:.1f} D",
                color=DEFENCE,
                ha="center",
                va="center",
                fontsize=8.0,
                weight="semibold",
            )
        for x, side in [(108, "Deep"), (117, "Six-yard")]:
            ax.text(x, 29.5, side, ha="center", va="bottom", fontsize=7.1, color=INK)
        if col == 0:
            for y, side in [(35, "Near"), (45, "Far")]:
                ax.text(101.2, y, side, ha="right", va="center", fontsize=7.1, color=INK)
        goal_low, goal_high = GOAL_Y
        ax.plot(
            [PITCH_LENGTH, 122, 122, PITCH_LENGTH],
            [goal_low, goal_low, goal_high, goal_high],
            color=INK,
            lw=0.85,
        )
        ax.set(xlim=(99, 123), ylim=(50.6, 27.0))
        ax.set_axis_off()
        ax.set_title(f"Cluster {label}  ($n={center['n']}$)", fontsize=8.7, pad=3)
        shrink_snapshot(
            axes[1, col], examples.loc[label].to_dict(), cfg, xlim=(98.5, 121.8), ylim=(52.5, 27.5)
        )
    fig.legend(
        handles=[
            *player_keys(),
            visible_key(),
            Patch(facecolor=HIGHLIGHT, edgecolor=EDGE, label="Highest mean occupancy"),
        ],
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=7.0,
        handlelength=1.0,
        columnspacing=1.5,
        handletextpad=0.4,
        bbox_to_anchor=(0.5, 0.01),
    )
    save_vector(fig, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config.resolve())
    if cfg.sha != PINNED_SHA:
        raise ValueError("Use the StatsBomb commit pinned in the manuscript")
    args.output.mkdir(parents=True, exist_ok=True)
    camera_figure(cfg, args.output / "rq3_camera_grid.pdf")
    spatial_centroids(cfg, args.output / "rq3_spatial_centroids.pdf")


if __name__ == "__main__":
    main()
