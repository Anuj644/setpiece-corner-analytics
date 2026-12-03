"""Sample labels and team-season sample tables (Task 11).

``sample_label`` produces a human-readable string that describes how much of a
team's season is covered by the corpus slice.  It reads ``expected_matches`` (leagues)
and ``tournament_matches`` (tournaments) from the slice config — never from counting
distinct teams in the data.  A tournament is labelled full only when the slice holds at
least as many distinct matches as the whole tournament has (spec 4.2: an incomplete
sample is never presented as full).

``team_sample_table`` builds one row per (team-season) in the events table,
counting each team's distinct matches and attaching the label.
"""

from __future__ import annotations

import pandas as pd

from setpiece.config import Config, Slice
from setpiece.io import read_table


def sample_label(
    matches_in_sample: int,
    kind: str,
    expected_matches: int | None,
    *,
    tournament_matches: int | None = None,
    slice_matches: int | None = None,
) -> str:
    """Human-readable coverage label for one team-season.

    League: ``"complete_season"``, ``"incomplete_season (k of n)"`` or
    ``"season_length_unknown (k matches)"``.  Tournament: ``"full_tournament"`` when the slice
    holds at least ``tournament_matches`` distinct matches, ``"partial_tournament (k matches)"``
    when it holds fewer, ``"tournament_size_unknown (k matches)"`` when ``tournament_matches`` is
    None.  ``k`` is ``matches_in_sample`` throughout.

    Parameters
    ----------
    matches_in_sample:
        Number of distinct matches the team appears in within the slice.
    kind:
        ``"league"`` or ``"tournament"``.
    expected_matches:
        The number of fixtures a team plays in a full season of this league
        (from the slice config, **not** derived from the data).  ``None`` for
        tournaments and for leagues whose season length hasn't been verified.
    tournament_matches:
        Tournaments only: the number of matches in the whole tournament (from the slice config).
        ``None`` while unknown.  Ignored for leagues.
    slice_matches:
        Tournaments only: the number of distinct matches the slice holds (all teams).  Required
        when ``tournament_matches`` is set; ``ValueError`` if it is missing then.  Ignored for
        leagues.
    """
    if kind == "tournament":
        if tournament_matches is None:
            return f"tournament_size_unknown ({matches_in_sample} matches)"
        if slice_matches is None:
            raise ValueError("slice_matches is needed to tell a full tournament from a partial one")
        if slice_matches >= tournament_matches:
            return "full_tournament"
        return f"partial_tournament ({matches_in_sample} matches)"
    # League
    if expected_matches is None:
        return f"season_length_unknown ({matches_in_sample} matches)"
    if matches_in_sample >= expected_matches:
        return "complete_season"
    return f"incomplete_season ({matches_in_sample} of {expected_matches})"


TEAM_SAMPLE_COLUMNS: list[str] = [
    "competition_id",
    "season_id",
    "team_id",
    "team_name",
    "matches_in_sample",
    "sample_label",
]
TEAM_SAMPLE_DTYPES: dict[str, str] = {
    "competition_id": "Int64",
    "season_id": "Int64",
    "team_id": "Int64",
    "team_name": "string",
    "matches_in_sample": "Int64",
    "sample_label": "string",
}
_SLICE = ["competition_id", "season_id"]
TEAM_KEY = [*_SLICE, "team_id"]
FUNNEL_COLUMNS = {
    "matched": "matched_360",
    "screened": "screened_360",
    "zone_eligible": "zone_eligible_360",
}
COVERAGE_COUNTS = ["corners", "complete_chains", "incomplete_chains", *FUNNEL_COLUMNS.values()]
COVERAGE_COLUMNS = [
    *_SLICE,
    "slice_name",
    *TEAM_SAMPLE_COLUMNS[2:],
    *COVERAGE_COUNTS,
    "forecast_supported",
    "spatial_available",
]


def team_sample_table(
    events: pd.DataFrame,
    slices: list[Slice],
) -> pd.DataFrame:
    """One row per (competition_id, season_id, team_id) in *events*.

    ``matches_in_sample`` is the number of distinct match_ids in which a team appears as home or
    away (``home_team_id`` / ``away_team_id``, the match-context columns of the events table).
    ``team_name`` is null for a team whose name no event carries. For a tournament, the slice's
    distinct match count in *events* is compared with the slice's ``tournament_matches`` (see
    ``sample_label``). A slice of *events* that is not in *slices* raises ``ValueError``: its
    season length is unknown, and guessing "league" would publish a wrong label.

    Columns: competition_id, season_id, team_id, team_name, matches_in_sample, sample_label.
    """
    if events.empty:
        return pd.DataFrame(columns=TEAM_SAMPLE_COLUMNS).astype(TEAM_SAMPLE_DTYPES)

    matches = events[["match_id", *_SLICE, "home_team_id", "away_team_id"]].drop_duplicates(
        "match_id"
    )
    sides = [
        matches[["match_id", *_SLICE]].assign(team_id=matches[col])
        for col in ("home_team_id", "away_team_id")
    ]
    long = pd.concat(sides).dropna(subset=["team_id"])
    counts = (
        long.groupby([*_SLICE, "team_id"])["match_id"]
        .nunique()
        .rename("matches_in_sample")
        .reset_index()
    )

    names = events[[*_SLICE, "team_id", "team_name"]]
    names = names.dropna(subset=["team_id", "team_name"]).drop_duplicates([*_SLICE, "team_id"])
    table = counts.merge(names, how="left", on=[*_SLICE, "team_id"])

    slice_map = {(s.competition_id, s.season_id): s for s in slices}
    unknown = {(int(c), int(s)) for c, s in zip(table["competition_id"], table["season_id"])} - set(
        slice_map
    )
    if unknown:
        raise ValueError(f"events from slices that are not in the config: {sorted(unknown)}")
    per_slice = matches.groupby(_SLICE)["match_id"].nunique()
    slice_matches = {(int(c), int(s)): int(n) for (c, s), n in per_slice.items()}
    table["sample_label"] = [
        sample_label(
            int(n),
            slice_map[int(c), int(s)].kind,
            slice_map[int(c), int(s)].expected_matches,
            tournament_matches=slice_map[int(c), int(s)].tournament_matches,
            slice_matches=slice_matches[int(c), int(s)],
        )
        for c, s, n in zip(table["competition_id"], table["season_id"], table["matches_in_sample"])
    ]
    table = table.sort_values([*_SLICE, "team_id"]).reset_index(drop=True)
    return table[TEAM_SAMPLE_COLUMNS].astype(TEAM_SAMPLE_DTYPES)


def build_coverage(cfg: Config) -> pd.DataFrame:
    """Join the stage outputs onto every configured team-season in the sample."""
    names = {(sl.competition_id, sl.season_id): sl.name for sl in cfg.slices}
    slices = list(names)
    samples = read_table("derived/team_samples", cfg, slices)[TEAM_SAMPLE_COLUMNS].copy()
    corners = read_table("derived/rq1_corners", cfg, slices)
    chains = read_table("derived/rq2_outcomes", cfg, slices)
    funnel = read_table("derived/rq3_funnel", cfg, slices)
    forecast = read_table("derived/forecast_team", cfg, slices)
    counts = corners.groupby(TEAM_KEY).size().rename("corners").reset_index()
    chain_counts = (
        chains.assign(
            complete_chains=chains["outcome_status"].eq("complete").astype("Int64"),
            incomplete_chains=chains["outcome_status"].ne("complete").astype("Int64"),
        )
        .groupby(TEAM_KEY, as_index=False)[["complete_chains", "incomplete_chains"]]
        .sum()
    )
    parts = (
        counts,
        chain_counts,
        funnel[[*TEAM_KEY, *FUNNEL_COLUMNS]].rename(columns=FUNNEL_COLUMNS),
        forecast[[*TEAM_KEY, "supported"]].rename(columns={"supported": "forecast_supported"}),
    )
    for part in parts:
        samples = samples.merge(part, on=TEAM_KEY, how="left", validate="one_to_one")
    samples[COVERAGE_COUNTS] = samples[COVERAGE_COUNTS].fillna(0).astype("Int64")
    if not (samples.complete_chains + samples.incomplete_chains).eq(samples.corners).all():
        raise ValueError("RQ1 corners and RQ2 chain counts differ; rerun rq1 and rq2")
    samples["forecast_supported"] = samples["forecast_supported"].astype("boolean").fillna(False)
    samples["spatial_available"] = samples["zone_eligible_360"].gt(0)
    samples["slice_name"] = [names[c, s] for c, s in samples[_SLICE].itertuples(index=False)]
    return samples[COVERAGE_COLUMNS].sort_values(TEAM_KEY, ignore_index=True)


def rank_candidates(coverage: pd.DataFrame) -> pd.DataFrame:
    """Order each route by the available evidence, then by stable team-season keys."""
    ranked = coverage.assign(route=coverage["spatial_available"].map({True: "A", False: "B"}))
    return ranked.sort_values(
        ["route", "zone_eligible_360", "corners", "matches_in_sample", *TEAM_KEY],
        ascending=[True, False, False, False, True, True, True],
        ignore_index=True,
    )


def run_coverage(cfg: Config) -> dict:
    table = build_coverage(cfg)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.reports_dir / "coverage.csv", index=False)
    rank_candidates(table).to_csv(cfg.reports_dir / "coverage_candidates.csv", index=False)
    return {"team_seasons": len(table)}
