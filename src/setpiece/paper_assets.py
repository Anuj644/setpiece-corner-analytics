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


def to_booktabs(
    df: pd.DataFrame, caption: str, label: str, wide: bool = False, tight: bool = False
) -> str:
    """Format a LaTeX table with escaped text cells and a booktabs tabular.

    ``wide`` uses ``table*``, which spans both columns of the two-column paper. ``tight`` drops the
    padding outside the first and last column (``@{}...@{}``), for a table that is close to the
    column width.
    """
    if not re.fullmatch(r"[A-Za-z0-9:._-]+", label):
        raise ValueError(f"invalid LaTeX table label: {label!r}")
    if df.empty:
        df = pd.DataFrame({"Status": ["No data"]})
    tabular = df.to_latex(index=False, escape=True, na_rep="--", float_format="%.3f")
    if tight:
        tabular = re.sub(
            r"\\begin\{tabular\}\{([^}]*)\}", r"\\begin{tabular}{@{}\1@{}}", tabular, 1
        )
    env = "table*" if wide else "table"
    return (
        f"\\begin{{{env}}}\n\\centering\n"
        f"\\caption{{{caption.translate(_LATEX_SPECIAL)}}}\n\\label{{{label}}}\n"
        f"{tabular}\\end{{{env}}}\n"
    )


# Tables too wide for one column of the two-column paper.
_WIDE_TABLES = {"corpus_coverage"}
# Tables that fit one column only without the outer column padding.
_TIGHT_TABLES = {"rq2_outcomes"}

_RQ3_PROFILES = {
    "tight": "Tighter visibility screen",
    "no_keeper": "No goalkeepers",
    "ge16": "At least 16 players",
    "poly80": "Polygon consistency 80%",
    "poly100": "Polygon consistency 100%",
    "all_360": "All 360 slices",
}


def _rq3_k_table(k_table: pd.DataFrame) -> pd.DataFrame:
    """The RQ3 model-selection table with readable column names (Jaccard is left out)."""
    return pd.DataFrame(
        {
            "k": k_table["k"].to_numpy(),
            "Silhouette": k_table["silhouette"].to_numpy(),
            "Mean ARI": k_table["mean_ari"].to_numpy(),
            "Selected": ["Yes" if bool(v) else "" for v in k_table["selected"]],
        }
    )


def _rq3_sensitivity_table(sensitivity: pd.DataFrame) -> pd.DataFrame:
    """The RQ3 sensitivity rows, one per variant, with readable names.

    The status column is kept only when some variant did not run (a status other than ``ok``).
    """
    rows = sensitivity[
        ["profile", "status", "k", "eligible_snapshots", "shared_snapshots", "ari"]
    ].drop_duplicates()
    out = pd.DataFrame(
        {
            "Variant": [_RQ3_PROFILES.get(p, str(p).replace("_", " ")) for p in rows["profile"]],
            "Status": rows["status"].to_numpy(),
            "k": rows["k"].to_numpy(),
            "Eligible": rows["eligible_snapshots"].to_numpy(),
            "Shared": rows["shared_snapshots"].to_numpy(),
            "ARI": rows["ari"].to_numpy(),
        }
    )
    if out["Status"].eq("ok").all():
        out = out.drop(columns="Status")
    return out


_AGREEMENT_STATISTICS = {
    "Last event exact": "boundary_exact",
    "Shots exact": "exact_shot_count",
    "Shots kappa": "kappa_shot_count",
    "Goals exact": "exact_goal",
    "Goals kappa": "kappa_goal",
    "Possession lost exact": "exact_lost_possession",
    "Possession lost kappa": "kappa_lost_possession",
}


def _review_agreement(cfg):
    """The two AI labellings of the RQ2 review sample against each other; empty without them."""
    folder = cfg.reports_dir / "review" / "rq2"
    paths = [folder / "labels_claude.csv", folder / "labels_chatgpt.csv"]
    if not all(p.is_file() for p in paths):
        return pd.DataFrame(), 0
    result = agreement(*(pd.read_csv(path) for path in paths))
    rows = [(label, result[key]) for label, key in _AGREEMENT_STATISTICS.items()]
    return pd.DataFrame(rows, columns=["Statistic", "Value"]), result["n"]


_RQ2_MEASURES = {
    "shots_per_corner": "Shots per corner",
    "pct_corners_with_shot": "Share of corners with a shot",
    "goals_per_corner": "Goals per corner",
    "losses_per_corner": "Possession losses per corner",
    "defending_restarts_per_corner": "Defending restarts per corner",
}
_CAP_LABELS = {"cap10": "10 s", "cap20": "20 s", "nocap": "No cap"}
_END_REASONS = {
    "stoppage": "Ball out of play, foul or offside",
    "time_cap": "15-second cap",
    "possession_change": "Possession change",
    "restart": "Restart",
    "goal": "Goal",
    "new_corner": "Another corner",
    "period_end": "End of the period",
}


def _rq2_outcome_table(rates):
    """The corpus RQ2 rates with readable labels, in a fixed order."""
    order = list(_RQ2_MEASURES)
    shown = rates.loc[rates["measure"].isin(order)].copy()
    shown = shown.assign(_order=shown["measure"].map(order.index)).sort_values("_order")
    return pd.DataFrame(
        {
            "Measure": shown["measure"].map(_RQ2_MEASURES).to_numpy(),
            "Count": shown["numerator"].to_numpy(),
            "Eligible corners": shown["denominator"].to_numpy(),
            "Rate": shown["value"].to_numpy(),
        }
    )


def _rq2_cap_table(caps, rates):
    """Shots per corner at the main cap, then at each alternative cap."""
    if "measure" in caps.columns:
        caps = caps.loc[caps["measure"] == "shots_per_corner"]
    main = rates.loc[rates["measure"] == "shots_per_corner"]
    rows = []
    if len(main):
        rows.append(
            {
                "Cap": "15 s (main)",
                "Shots": main["numerator"].sum(),
                "Eligible corners": main["denominator"].sum(),
            }
        )
    for name in caps.columns:
        variant = name.removeprefix("numerator_")
        if name.startswith("numerator_") and f"denominator_{variant}" in caps.columns:
            rows.append(
                {
                    "Cap": _CAP_LABELS.get(variant, variant),
                    "Shots": caps[name].sum(),
                    "Eligible corners": caps[f"denominator_{variant}"].sum(),
                }
            )
    table = pd.DataFrame(rows)
    if len(table):
        eligible = table["Eligible corners"]
        table["Shots per corner"] = table["Shots"] / eligible.where(eligible > 0)
    return table


def _rq2_end_reasons(outcomes):
    """How the main phase ends, most common first."""
    counts = outcomes["end_reason"].astype("string").value_counts()
    return pd.DataFrame(
        {
            "Phase ends at": [_END_REASONS.get(r, r.replace("_", " ")) for r in counts.index],
            "Corners": counts.to_numpy(),
            "Share": (counts / counts.sum()).to_numpy(),
        }
    )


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
    sensitivity = _rq2_cap_table(derived("rq2_sensitivity"), rates)
    labeller_agreement, n_labelled = _review_agreement(cfg)
    k_selection = _rq3_k_table(derived("rq3_k_table"))
    rq3_sensitivity = _rq3_sensitivity_table(derived("rq3_sensitivity"))
    forecasts = derived("forecast_results")
    rule_agreement, n_reviewed = _rule_agreement(cfg)
    tables = {
        "corpus_coverage": (counts, "Coverage of the core and expanded corpus"),
        "rq1_delivery": (delivery.drop(columns=["ci_lo", "ci_hi"]), "Corpus-weighted delivery mix"),
        "rq2_outcomes": (
            _rq2_outcome_table(rates),
            "Outcomes per eligible corner across the corpus",
        ),
        "rq2_agreement": (
            labeller_agreement,
            f"Agreement between the two AI-assisted labellings of the {n_labelled} RQ2 phases",
        ),
        "rq2_rule_agreement": (
            rule_agreement,
            (
                f"RQ2 chain rule against the consensus labels of {n_reviewed} reviewed phases. "
                "In the cap variants, possession lost is recomputed on that capped chain; the "
                "paper's possession measure uses the uncapped chain"
            ),
        ),
        "rq2_sensitivity": (sensitivity, "Shots per corner at each chain cap"),
        "rq2_end_reasons": (
            _rq2_end_reasons(derived("rq2_outcomes")),
            "How the 15-second phase after a corner ends",
        ),
        "rq3_k_selection": (
            k_selection,
            (
                "Central-box clustering model selection. Mean ARI compares 100 refits on 80% of "
                "matches with the full fit"
            ),
        ),
        "rq3_sensitivity": (
            rq3_sensitivity,
            (
                "Central-box clustering sensitivity at the selected k. ARI compares each variant "
                "with the primary fit on their shared snapshots"
            ),
        ),
        # forecast_backtest.tex is curated by hand from derived/forecast_results (nine slices)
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


_MIX_CATEGORIES = {
    "central": "Central",
    "outside_box": "Outside box",
    "near": "Near",
    "far": "Far",
    "Unknown": "Not recorded",
}
_MIX_TITLES = {
    "coarse_zone": "Corpus delivery mix by area",
    "technique": "Corpus delivery mix by swing",
}


def _corpus_mix_rows(delivery: pd.DataFrame, attribute: str) -> pd.DataFrame:
    """The corpus delivery rows of ``attribute``, with readable category names for the paper."""
    rows = delivery.loc[delivery["attribute"].eq(attribute)].copy()
    rows["category"] = [_MIX_CATEGORIES.get(c, c) for c in rows["category"].astype(str)]
    return rows


def _paper_figures(cfg, out, delivery, rates, forecasts):
    paths = []
    for attribute, name in [("coarse_zone", "rq1_zones"), ("technique", "rq1_technique")]:
        rows = _corpus_mix_rows(delivery, attribute)
        if rows.empty:
            continue
        fig = plot_attribute_bars(rows, attribute, _MIX_TITLES[attribute])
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
            to_booktabs(
                frame,
                caption,
                f"tab:{key}",
                wide=key in _WIDE_TABLES,
                tight=key in _TIGHT_TABLES,
            ),
            encoding="utf-8",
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
