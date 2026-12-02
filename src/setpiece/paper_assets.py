"""Export LaTeX tables and vector PDF figures from the pipeline outputs."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from setpiece.config import Config
from setpiece.coverage import COVERAGE_COUNTS, build_coverage
from setpiece.io import read_table, write_manifest
from setpiece.plots.snapshot import plot_snapshot
from setpiece.rq1.figures import plot_attribute_bars
from setpiece.rq2.review import agreement
from setpiece.rq3.figures import save_cluster_profiles
from setpiece.rq3.report import EVENT_KEY, representative_rows
from setpiece.stages.forecast import _forecast_slice

_LATEX_SPECIAL = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
)


def to_booktabs(df: pd.DataFrame, caption: str, label: str) -> str:
    """Format a LaTeX table with escaped text cells and a booktabs tabular."""
    if not re.fullmatch(r"[A-Za-z0-9:._-]+", label):
        raise ValueError(f"invalid LaTeX table label: {label!r}")
    if df.empty:
        df = pd.DataFrame({"Status": ["No data"]})
    tabular = df.to_latex(index=False, escape=True, na_rep="--", float_format="%.3f")
    return (
        "\\begin{table}\n\\centering\n"
        f"\\caption{{{caption.translate(_LATEX_SPECIAL)}}}\n\\label{{{label}}}\n"
        f"{tabular}\\end{{table}}\n"
    )


def _review_agreement(cfg):
    folder = cfg.reports_dir / "review" / "rq2"
    paths = [folder / "labels_claude.csv", folder / "labels_chatgpt.csv"]
    if not all(p.is_file() for p in paths):
        return pd.DataFrame()
    result = agreement(*(pd.read_csv(path) for path in paths))
    return pd.DataFrame(result.items(), columns=["Statistic", "Value"])


def _paper_tables(cfg):
    def derived(name):
        return read_table(f"derived/{name}", cfg)

    coverage = build_coverage(cfg)
    counts = (
        coverage.groupby("slice_name")
        .agg(
            team_seasons=("team_id", "size"),
            **{name: (name, "sum") for name in COVERAGE_COUNTS},
            supported_backtests=("forecast_supported", "sum"),
        )
        .reset_index()
    )
    rq1 = derived("rq1_summary")
    delivery = rq1.groupby(["attribute", "category"], as_index=False)[["n", "denominator"]].sum()
    delivery["pct"] = (
        100 * delivery["n"] / delivery["denominator"].where(delivery["denominator"] > 0)
    )
    # These are corpus-weighted point estimates. Pooling team-level intervals would be invalid.
    delivery[["ci_lo", "ci_hi"]] = float("nan")
    rq2 = derived("rq2_summary")
    rates = rq2.groupby("measure", as_index=False)[
        ["numerator", "denominator", "n_incomplete"]
    ].sum()
    rates["value"] = rates["numerator"] / rates["denominator"].where(rates["denominator"] > 0)
    caps = derived("rq2_sensitivity")
    by_cap = [
        {
            "Cap variant": name.removeprefix("numerator_"),
            "Shots": caps[name].sum(),
            "Eligible corners": caps[f"denominator_{name.removeprefix('numerator_')}"].sum(),
        }
        for name in caps.columns
        if name.startswith("numerator_")
        and f"denominator_{name.removeprefix('numerator_')}" in caps.columns
    ]
    sensitivity = pd.DataFrame(by_cap)
    if len(sensitivity):
        sensitivity["Shots per corner"] = sensitivity["Shots"] / sensitivity[
            "Eligible corners"
        ].where(sensitivity["Eligible corners"] > 0)
    k_selection = derived("rq3_k_table").drop(columns="jaccard")
    rq3_sensitivity = derived("rq3_sensitivity")[
        ["profile", "status", "k", "eligible_snapshots", "shared_snapshots", "ari"]
    ].drop_duplicates()
    forecasts = derived("forecast_results")
    tables = {
        "corpus_coverage": (counts, "Coverage by configured competition-season"),
        "rq1_delivery": (delivery.drop(columns=["ci_lo", "ci_hi"]), "Corpus-weighted delivery mix"),
        "rq2_outcomes": (rates, "Outcomes per eligible corner across the corpus"),
        "rq2_agreement": (_review_agreement(cfg), "Independent AI label agreement for RQ2"),
        "rq2_sensitivity": (sensitivity, "Shots under the alternative chain caps"),
        "rq3_k_selection": (k_selection, "Central-box clustering model selection"),
        "rq3_sensitivity": (rq3_sensitivity, "Central-box clustering sensitivity"),
        "forecast_backtest": (
            forecasts[
                ["competition_id", "season_id", "method", "brier", "n_test_corners", "chosen"]
            ],
            "Historical forecast backtests by competition-season",
        ),
    }
    return tables, delivery, rates, forecasts


def _save_pdf(fig, path: Path):
    try:
        fig.savefig(path, format="pdf", bbox_inches="tight")
    finally:
        plt.close(fig)


def _representatives(cfg, out, centers):
    features = read_table("derived/rq3_features", cfg)
    labels = read_table("derived/rq3_labels", cfg)[[*EVENT_KEY, "label"]]
    rows = representative_rows(features, labels, centers, n=3)
    if rows.empty:
        return False
    pairs = list(
        rows[["competition_id", "season_id"]].drop_duplicates().itertuples(index=False, name=None)
    )
    frames = read_table("corner_360", cfg, pairs)
    rows = rows.merge(
        frames[[*EVENT_KEY, "visible_area", "players"]], on=EVENT_KEY, validate="one_to_one"
    )
    fig, axes = plt.subplots(len(centers), 3, figsize=(10, 3.1 * len(centers)), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for i, (label, group) in enumerate(rows.groupby("label")):
        for j, row in enumerate(group.to_dict("records")):
            ax = axes[i, j]
            ax.set_axis_on()
            plot_snapshot(row, row, ax, cfg)
            ax.set_title(f"Cluster {label} · Match {row['match_id']}")
    fig.tight_layout()
    _save_pdf(fig, out)
    return True


def _paper_figures(cfg, out, delivery, rates, forecasts):
    paths = []
    for attribute, name in [("coarse_zone", "rq1_zones"), ("technique", "rq1_technique")]:
        rows = delivery.loc[delivery["attribute"].eq(attribute)]
        if rows.empty:
            continue
        fig = plot_attribute_bars(rows, attribute, f"Corpus delivery mix · {attribute}")
        # The upstream team chart's withheld-interval note does not apply to a corpus aggregate.
        for notice in list(fig.texts):
            notice.remove()
        path = out / f"{name}.pdf"
        _save_pdf(fig, path)
        paths.append(path)
    eligible = rates.loc[rates["denominator"].gt(0)]
    if len(eligible):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(eligible["measure"].str.replace("_", " "), eligible["value"].astype(float))
        for i, row in enumerate(eligible.itertuples()):
            ax.annotate(
                f"{row.numerator}/{row.denominator}",
                (row.value, i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
            )
        ax.set_xlabel("Rate per eligible corner")
        path = out / "rq2_rates.pdf"
        _save_pdf(fig, path)
        paths.append(path)
    centers = read_table("derived/rq3_centroids", cfg)
    if len(centers):
        path = out / "rq3_centroids.pdf"
        save_cluster_profiles(centers, path)
        paths.append(path)
        path = out / "rq3_representatives.pdf"
        if _representatives(cfg, path, centers):
            paths.append(path)
    if len(forecasts):
        # Prefer the configured Premier League pilot. Otherwise choose the largest test set.
        ordered = forecasts.assign(
            pilot=forecasts["competition_id"].eq(2) & forecasts["season_id"].eq(27)
        ).sort_values(
            ["pilot", "n_test_corners", "competition_id", "season_id"],
            ascending=[False, False, True, True],
        )
        first = ordered.iloc[0]
        pair = (int(first.competition_id), int(first.season_id))
        sl = next(s for s in cfg.slices if (s.competition_id, s.season_id) == pair)
        corners = read_table("derived/rq1_corners", cfg, [pair])
        _, _, _, fig = _forecast_slice(sl, corners, cfg)
        if fig is not None:
            path = out / "forecast_reliability.pdf"
            _save_pdf(fig, path)
            paths.append(path)
    return paths


def run_paper_assets(cfg: Config) -> dict:
    tables, delivery, rates, forecasts = _paper_tables(cfg)
    folder = cfg.paper_dir / "tables"
    figures = cfg.paper_dir / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for key, (frame, caption) in tables.items():
        (folder / f"{key}.tex").write_text(
            to_booktabs(frame, caption, f"tab:{key}"), encoding="utf-8"
        )
    written = _paper_figures(cfg, figures, delivery, rates, forecasts)
    for name in (
        "rq1_zones",
        "rq1_technique",
        "rq2_rates",
        "rq3_centroids",
        "rq3_representatives",
        "forecast_reliability",
    ):
        path = figures / f"{name}.pdf"
        if path not in written:
            path.unlink(missing_ok=True)
    counts = {"tables": len(tables), "figures": [path.name for path in written]}
    write_manifest("paper-assets", cfg, counts)
    return counts
