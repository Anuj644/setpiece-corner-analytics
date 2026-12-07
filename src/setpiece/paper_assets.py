"""Export LaTeX tables and vector PDF figures from the pipeline outputs."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from setpiece.config import Config
from setpiece.coverage import TEAM_KEY, build_coverage
from setpiece.io import read_table, write_manifest
from setpiece.plots.snapshot import plot_snapshot
from setpiece.rq1.figures import plot_attribute_bars
from setpiece.rq2.review import agreement, rule_labels, rule_vs_consensus, sample_from_key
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


def to_booktabs(df: pd.DataFrame, caption: str, label: str, wide: bool = False) -> str:
    """Format a LaTeX table with escaped text cells and a booktabs tabular.

    ``wide`` uses ``table*``, which spans both columns of the two-column paper.
    """
    if not re.fullmatch(r"[A-Za-z0-9:._-]+", label):
        raise ValueError(f"invalid LaTeX table label: {label!r}")
    if df.empty:
        df = pd.DataFrame({"Status": ["No data"]})
    tabular = df.to_latex(index=False, escape=True, na_rep="--", float_format="%.3f")
    env = "table*" if wide else "table"
    return (
        f"\\begin{{{env}}}\n\\centering\n"
        f"\\caption{{{caption.translate(_LATEX_SPECIAL)}}}\n\\label{{{label}}}\n"
        f"{tabular}\\end{{{env}}}\n"
    )


# Tables too wide for one column of the two-column paper.
_WIDE_TABLES = {"corpus_coverage"}


def _review_agreement(cfg):
    folder = cfg.reports_dir / "review" / "rq2"
    paths = [folder / "labels_claude.csv", folder / "labels_chatgpt.csv"]
    if not all(p.is_file() for p in paths):
        return pd.DataFrame()
    result = agreement(*(pd.read_csv(path) for path in paths))
    return pd.DataFrame(result.items(), columns=["Statistic", "Value"])


_RULE_VARIANTS = {
    "15 s (main)": "derived/rq2_outcomes",
    "10 s": "derived/rq2_outcomes_cap10",
    "20 s": "derived/rq2_outcomes_cap20",
    "No cap": "derived/rq2_outcomes_nocap",
}
_RULE_STATISTICS = {
    "Last event exact": "boundary_exact",
    "Shots exact": "exact_shot_count",
    "Shots kappa": "kappa_shot_count",
    "Goals exact": "exact_goal",
    "Possession lost exact": "exact_lost_possession",
}


def _rule_agreement(cfg):
    """The chain rule at each cap against the G3 consensus; empty without the review files."""
    key_path = cfg.reports_dir / "review_key" / "rq2" / "key.csv"
    consensus_path = cfg.reports_dir / "review" / "rq2" / "labels_consensus.csv"
    if not (key_path.is_file() and consensus_path.is_file()):
        return pd.DataFrame(), 0
    key = pd.read_csv(key_path, dtype={"corner_event_id": str})
    consensus = pd.read_csv(consensus_path, dtype={"last_event_id": str})
    consensus = consensus[["review_id", "last_event_id", "shot_count", "goal", "lost_possession"]]
    table = pd.DataFrame({"Statistic": list(_RULE_STATISTICS)})
    n = 0
    for variant, name in _RULE_VARIANTS.items():
        rule = rule_labels(sample_from_key(key, read_table(name, cfg)))
        result = rule_vs_consensus(rule, consensus)
        n = result["n"]
        table[variant] = [result[stat] for stat in _RULE_STATISTICS.values()]
    return table, n


def _delivery_mix(summary):
    """Use the full corpus denominator even for categories absent from some teams."""
    present = summary.loc[summary["denominator"].gt(0)]
    totals = (
        present.drop_duplicates([*TEAM_KEY, "attribute"]).groupby("attribute")["denominator"].sum()
    )
    mix = present.groupby(["attribute", "category"], as_index=False)["n"].sum()
    mix["denominator"] = mix["attribute"].map(totals)
    mix["pct"] = 100 * mix["n"] / mix["denominator"]
    # Team-level bootstrap intervals cannot be pooled.
    return mix.assign(ci_lo=float("nan"), ci_hi=float("nan"))


def _corpus_coverage(coverage, cfg):
    core = {(s.competition_id, s.season_id) for s in cfg.core_slices}
    mask = pd.MultiIndex.from_frame(coverage[TEAM_KEY[:2]]).isin(core)
    rows = []
    for label, part in (
        ("Full corpus", coverage),
        ("Core slices", coverage.loc[mask]),
        ("Expansion only", coverage.loc[~mask]),
    ):
        if not part.empty:
            rows.append(
                {
                    "Pool": label,
                    "Slices": len(part[TEAM_KEY[:2]].drop_duplicates()),
                    "Matches": part.matches_in_sample.sum() // 2,
                    "Corners": part.corners.sum(),
                    "Complete chains": part.complete_chains.sum(),
                    "Matched 360": part.matched_360.sum(),
                    "Eligible 360": part.zone_eligible_360.sum(),
                }
            )
    return pd.DataFrame(rows)


def _paper_tables(cfg):
    def derived(name):
        return read_table(f"derived/{name}", cfg)

    counts = _corpus_coverage(build_coverage(cfg), cfg)
    delivery = _delivery_mix(derived("rq1_summary"))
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
    rule_agreement, n_reviewed = _rule_agreement(cfg)
    tables = {
        "corpus_coverage": (counts, "Coverage of the core and expanded corpus"),
        "rq1_delivery": (delivery.drop(columns=["ci_lo", "ci_hi"]), "Corpus-weighted delivery mix"),
        "rq2_outcomes": (rates, "Outcomes per eligible corner across the corpus"),
        "rq2_agreement": (_review_agreement(cfg), "Independent AI label agreement for RQ2"),
        "rq2_rule_agreement": (
            rule_agreement,
            f"RQ2 chain rule against the consensus labels of {n_reviewed} reviewed phases",
        ),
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
            to_booktabs(frame, caption, f"tab:{key}", wide=key in _WIDE_TABLES), encoding="utf-8"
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
