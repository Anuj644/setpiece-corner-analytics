"""Build a team-season dossier directly from the pipeline's output tables."""

from datetime import UTC, datetime
from io import StringIO

import matplotlib.pyplot as plt

from setpiece.config import Config
from setpiece.coverage import TEAM_KEY, build_coverage
from setpiece.io import read_table
from setpiece.plots.snapshot import plot_snapshot
from setpiece.rq3.report import EVENT_KEY, representative_rows

_SETUP_ZONES = {
    "near_central_six": "on the corner-taker’s side close to goal",
    "near_central_deep": "on the corner-taker’s side farther from goal",
    "far_central_six": "on the opposite side close to goal",
    "far_central_deep": "on the opposite side farther from goal",
}


def _team(table, team_id):
    return table.loc[table["team_id"].eq(team_id)]


def _records(table):
    return table.astype(object).where(table.notna(), None).to_dict("records")


def _svg(text):
    return "\n".join(line.rstrip() for line in text[text.index("<svg") :].splitlines())


def _forecast(cfg, pair, team_id):
    team = _team(read_table("derived/forecast_team", cfg, [pair]), team_id)
    if team.empty or not team["supported"].fillna(False).iloc[0]:
        return None
    results = read_table("derived/forecast_results", cfg, [pair])
    chosen = results.loc[results["chosen"]].iloc[0]
    return {
        **_records(team)[0],
        "method": chosen["method"],
        "as_of_date": chosen["as_of_date"],
        "brier": _records(results),
    }


def _setup_highlight(shares, centers, representatives):
    centers = {str(row["label"]): row for row in centers.to_dict("records")}
    ranked = sorted(
        (row for row in shares if row["n"] and str(row["cluster"]) in centers),
        key=lambda row: -row["n"],
    )
    if not ranked:
        return None
    leading = ranked[0]
    center = centers[str(leading["cluster"])]
    peak = max(center[f"def_{zone}"] for zone in _SETUP_ZONES)
    return {
        **leading,
        "tied": len(ranked) > 1 and leading["n"] == ranked[1]["n"],
        "defender_zones": [
            name
            for zone, name in _SETUP_ZONES.items()
            if center[f"def_{zone}"] == peak and peak > 0
        ],
        "representative": next(
            (row for row in representatives if str(row["label"]) == str(leading["cluster"])), None
        ),
    }


def _spatial(cfg, pair, team_id):
    def own(name):
        return _team(read_table(f"derived/{name}", cfg, [pair]), team_id)

    funnel = _records(own("rq3_funnel"))[0]
    features = own("rq3_features").query("zone_eligible")
    labels = read_table("derived/rq3_labels", cfg, [pair])
    centers = read_table("derived/rq3_centroids", cfg)
    supported = centers.loc[centers["supported"]]
    examples = representative_rows(
        features,
        labels.loc[labels["label"].isin(supported["label"]), [*EVENT_KEY, "label"]],
        supported,
    )
    if examples.empty:
        examples = features.sort_values(EVENT_KEY).head(3).assign(label=None)
    frames = read_table("corner_360", cfg, [pair])
    rows = examples.merge(
        frames[[*EVENT_KEY, "visible_area", "players"]], on=EVENT_KEY, validate="one_to_one"
    )
    if len(rows) != len(examples):
        raise ValueError("dossier snapshots missing from corner_360; rerun ingest and rq3")
    reps = []
    for row in rows.to_dict("records"):
        fig, ax = plt.subplots(figsize=(4.5, 5))
        plot_snapshot(row, row, ax, cfg)
        ax.set_title(f"{row['team_name']} | match {row['match_id']}")
        out = StringIO()
        fig.savefig(out, format="svg", bbox_inches="tight")
        plt.close(fig)
        reps.append(
            {**{k: row[k] for k in (*TEAM_KEY, *EVENT_KEY, "label")}, "svg": _svg(out.getvalue())}
        )
    shares = _records(own("rq3_team_shares"))
    highlight = _setup_highlight(shares, supported, reps)
    return {
        "funnel": funnel,
        "shares": shares,
        "representatives": reps,
        "highlight": highlight,
        "featured": (highlight and highlight["representative"]) or next(iter(reps), None),
        "pool": cfg.p("rq3_pool"),
        "outside_primary_pool": cfg.p("rq3_pool") == "core_360"
        and pair not in {(s.competition_id, s.season_id) for s in cfg.core_slices if s.has_360},
    }


def build_context(cfg: Config, competition_id: int, season_id: int, team_id: int) -> dict:
    """Assemble the selected sample, evidence and config definitions for rendering."""
    pair = (competition_id, season_id)
    selection = build_coverage(cfg).set_index(TEAM_KEY)
    key = (*pair, team_id)
    if key not in selection.index:
        raise ValueError(f"unknown dossier team-season {key}")
    header = {
        **selection.loc[key].to_dict(),
        **dict(zip(TEAM_KEY, key)),
        "sha": cfg.sha,
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    def own(name):
        return _team(read_table(f"derived/{name}", cfg, [pair]), team_id)

    dates = own("rq1_corners")["match_date"].dropna()
    header["date_min"] = dates.min() if len(dates) else None
    header["date_max"] = dates.max() if len(dates) else None
    stem = f"{competition_id}_{season_id}_{team_id}"
    plots = cfg.reports_dir / "figures" / "rq1"
    delivery_rows = _records(own("rq1_summary"))
    coarse = [row for row in delivery_rows if row["attribute"] == "coarse_zone" and row["n"]]
    most_deliveries = max((row["n"] for row in coarse), default=0)
    delivery = {
        "rows": delivery_rows,
        "leading_zones": [row for row in coarse if row["n"] == most_deliveries],
        "figures": [
            {"name": p.stem.removeprefix(f"{stem}_"), "svg": _svg(p.read_text(encoding="utf-8"))}
            for p in sorted(plots.glob(f"{stem}_*.svg"))
        ],
    }
    consistency_file = cfg.processed_dir / "derived" / "rq1_consistency.parquet"
    sensitivity = _records(own("rq2_sensitivity"))
    outcomes = {r["measure"]: r for r in _records(own("rq2_summary"))}
    outcomes.update(
        end_reasons=_records(own("rq2_end_reasons")),
        sensitivity=sensitivity[0] if sensitivity else None,
        by_delivery=_records(read_table("derived/rq2_by_delivery", cfg, [pair])),
    )
    return {
        "header": header,
        "delivery": delivery,
        "forecast": _forecast(cfg, pair, team_id),
        "consistency": (_records(own("rq1_consistency")) or None)
        if consistency_file.is_file()
        else None,
        "outcomes": outcomes,
        "spatial": _spatial(cfg, pair, team_id) if header["spatial_available"] else None,
        "shot_window_seconds": cfg.p("cap_seconds"),
        "possession_window_seconds": cfg.p("possession_cap_seconds"),
        "bootstrap_min_matches": cfg.p("bootstrap_min_matches"),
        "definitions": [
            {"name": name, "value": param.value, "status": param.status, "note": param.note}
            for name, param in cfg.params.items()
        ],
    }
