"""Build a team-season dossier directly from the pipeline's output tables."""

from datetime import UTC, datetime
from io import StringIO

import matplotlib.pyplot as plt

from setpiece.config import Config
from setpiece.coverage import TEAM_KEY, build_coverage
from setpiece.io import read_table
from setpiece.plots.snapshot import plot_snapshot
from setpiece.rq3.report import EVENT_KEY, representative_rows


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
    return {
        "funnel": funnel,
        "shares": _records(own("rq3_team_shares")),
        "representatives": reps,
        "pool": cfg.p("rq3_pool"),
        "outside_primary_pool": cfg.p("rq3_pool") == "core_360"
        and pair not in {(s.competition_id, s.season_id) for s in cfg.core_slices if s.has_360},
        "caveat": "Camera coverage and the visibility screen can change the delivery mix. "
        "Compare ground deliveries among all corners and among eligible snapshots. "
        "The cluster shares describe the fitted pool.",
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
    delivery = {
        "rows": _records(own("rq1_summary")),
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
        "bootstrap_min_matches": cfg.p("bootstrap_min_matches"),
        "definitions": [
            {"name": name, "value": param.value, "status": param.status, "note": param.note}
            for name, param in cfg.params.items()
        ],
    }
