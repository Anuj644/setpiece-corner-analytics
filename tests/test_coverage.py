"""Tests for sample labels and team sample table (Task 11)."""

import pandas as pd
import pytest
from helpers import events_df

from setpiece.config import Slice
from setpiece.coverage import TEAM_SAMPLE_COLUMNS, sample_label, team_sample_table
from setpiece.io import write_table


def test_labels():
    assert sample_label(34, "league", 34) == "complete_season"
    assert sample_label(35, "league", 38) == "incomplete_season (35 of 38)"
    assert sample_label(2, "league", 34) == "incomplete_season (2 of 34)"
    assert sample_label(7, "league", None) == "season_length_unknown (7 matches)"
    assert sample_label(3, "tournament", None) == "tournament_size_unknown (3 matches)"


def test_complete_season_when_matches_exceed_expected():
    # A team that plays more than expected (e.g. cups don't affect league count)
    assert sample_label(39, "league", 38) == "complete_season"


def test_tournament_without_a_total_is_never_full():
    # No total for the tournament: the label cannot claim the slice holds all of it
    assert sample_label(7, "tournament", None) == "tournament_size_unknown (7 matches)"
    assert sample_label(7, "tournament", None, slice_matches=64) == (
        "tournament_size_unknown (7 matches)"
    )


def test_tournament_is_full_only_when_the_slice_holds_every_match():
    assert sample_label(7, "tournament", None, tournament_matches=64, slice_matches=64) == (
        "full_tournament"
    )
    # a team knocked out early played few matches, but the slice still holds the whole tournament
    assert sample_label(3, "tournament", None, tournament_matches=64, slice_matches=64) == (
        "full_tournament"
    )
    assert sample_label(3, "tournament", None, tournament_matches=64, slice_matches=65) == (
        "full_tournament"
    )


def test_tournament_with_missing_matches_is_partial():
    # one match of a 125-match Champions League season
    assert sample_label(1, "tournament", None, tournament_matches=125, slice_matches=1) == (
        "partial_tournament (1 matches)"
    )
    assert sample_label(6, "tournament", None, tournament_matches=64, slice_matches=63) == (
        "partial_tournament (6 matches)"
    )


def test_tournament_with_a_total_but_no_slice_count_is_an_error():
    with pytest.raises(ValueError, match="slice_matches"):
        sample_label(7, "tournament", None, tournament_matches=64)


def test_league_labels_ignore_the_tournament_arguments():
    for n, expected, label in [
        (34, 34, "complete_season"),
        (2, 34, "incomplete_season (2 of 34)"),
        (7, None, "season_length_unknown (7 matches)"),
    ]:
        assert sample_label(n, "league", expected, tournament_matches=1, slice_matches=1) == label
        assert sample_label(n, "league", expected, tournament_matches=99, slice_matches=1) == label


def test_label_uses_config_not_team_count():
    # 19 distinct teams in the data, but the league season is 38 matches per team
    ev = events_df(
        [
            {
                "match_id": m,
                "event_id": f"e{m}",
                "event_index": 1,
                "competition_id": 11,
                "season_id": 90,
                "team_id": 1,
                "home_team_id": 1,
                "away_team_id": 2 + m % 18,
            }
            for m in range(35)
        ]
    )
    t = team_sample_table(
        ev,
        [Slice(11, 90, "La Liga 2020/21", "league", True, expected_matches=38)],
    )
    assert t.set_index("team_id").loc[1, "sample_label"] == "incomplete_season (35 of 38)"


def test_team_sample_table_columns():
    ev = events_df(
        [
            {
                "match_id": 1,
                "event_id": "a",
                "event_index": 1,
                "competition_id": 43,
                "season_id": 106,
                "team_id": 10,
                "home_team_id": 10,
                "away_team_id": 20,
            },
            {
                "match_id": 2,
                "event_id": "b",
                "event_index": 1,
                "competition_id": 43,
                "season_id": 106,
                "team_id": 20,
                "home_team_id": 10,
                "away_team_id": 20,
            },
        ]
    )
    slices = [Slice(43, 106, "FIFA World Cup 2022", "tournament", True)]
    t = team_sample_table(ev, slices)
    expected_cols = {
        "competition_id",
        "season_id",
        "team_id",
        "team_name",
        "matches_in_sample",
        "sample_label",
    }
    assert expected_cols <= set(t.columns)


def test_team_sample_table_matches_in_sample():
    # Team 1 appears in matches 1, 2, 3 (home or away).  Team 2 only in match 1.
    ev = events_df(
        [
            {
                "match_id": 1,
                "event_id": "a",
                "event_index": 1,
                "competition_id": 9,
                "season_id": 281,
                "team_id": 1,
                "home_team_id": 1,
                "away_team_id": 2,
                "team_name": "Team A",
            },
            {
                "match_id": 2,
                "event_id": "b",
                "event_index": 1,
                "competition_id": 9,
                "season_id": 281,
                "team_id": 1,
                "home_team_id": 1,
                "away_team_id": 3,
                "team_name": "Team A",
            },
            {
                "match_id": 3,
                "event_id": "c",
                "event_index": 1,
                "competition_id": 9,
                "season_id": 281,
                "team_id": 1,
                "home_team_id": 4,
                "away_team_id": 1,
                "team_name": "Team A",
            },
        ]
    )
    slices = [Slice(9, 281, "Bundesliga 2023/24", "league", True, expected_matches=34)]
    t = team_sample_table(ev, slices)
    row = t.set_index("team_id").loc[1]
    assert row["matches_in_sample"] == 3
    assert row["sample_label"] == "incomplete_season (3 of 34)"


def test_team_sample_table_unknown_slice_raises():
    ev = events_df(
        [
            {
                "match_id": 1,
                "event_id": "a",
                "event_index": 1,
                "competition_id": 99,
                "season_id": 1,
                "team_id": 1,
                "home_team_id": 1,
                "away_team_id": 2,
            }
        ]
    )
    with pytest.raises(ValueError, match="not in the config"):
        team_sample_table(ev, [Slice(43, 106, "FIFA World Cup 2022", "tournament", True)])


def test_team_sample_table_unnamed_team_is_null_and_empty_input_is_typed():
    ev = events_df(
        [
            {
                "match_id": 1,
                "event_id": "a",
                "event_index": 1,
                "competition_id": 43,
                "season_id": 106,
                "team_id": 1,
                "home_team_id": 1,
                "away_team_id": 2,
            }
        ]
    )
    slices = [Slice(43, 106, "FIFA World Cup 2022", "tournament", True)]
    t = team_sample_table(ev, slices).set_index("team_id")
    assert pd.isna(t.loc[2, "team_name"]) and pd.isna(t.loc[1, "team_name"])
    empty = team_sample_table(ev.iloc[0:0], slices)
    assert empty.empty and list(empty.columns) == TEAM_SAMPLE_COLUMNS


def test_team_sample_table_tournament_label():
    ev = events_df(
        [
            {
                "match_id": m,
                "event_id": f"e{m}",
                "event_index": 1,
                "competition_id": 43,
                "season_id": 106,
                "team_id": 1,
                "home_team_id": 1,
                "away_team_id": 2,
            }
            for m in range(7)
        ]
    )
    slices = [Slice(43, 106, "FIFA World Cup 2022", "tournament", True)]
    t = team_sample_table(ev, slices)
    assert t.set_index("team_id").loc[1, "sample_label"] == "tournament_size_unknown (7 matches)"


def tournament_events(competition_id, season_id, fixtures):
    """Two events per match (one by each side) for ``fixtures``: ``[(match_id, home, away)]``."""
    return [
        {
            "match_id": match_id,
            "event_id": f"{match_id}-{team}",
            "event_index": i,
            "competition_id": competition_id,
            "season_id": season_id,
            "team_id": team,
            "home_team_id": home,
            "away_team_id": away,
        }
        for match_id, home, away in fixtures
        for i, team in enumerate((home, away), start=1)
    ]


def test_team_sample_table_tells_a_full_tournament_from_a_partial_one():
    # Slice A holds all 3 matches of its tournament; slice B holds 2 of its 3. Counted over both
    # slices together (5 matches) B would wrongly reach its total, so the count is per slice.
    full = tournament_events(55, 43, [(1, 10, 20), (2, 10, 30), (3, 20, 30)])
    partial = tournament_events(72, 30, [(4, 40, 50), (5, 40, 60)])
    slices = [
        Slice(55, 43, "Euro A", "tournament", True, tournament_matches=3),
        Slice(72, 30, "Cup B", "tournament", True, tournament_matches=3),
    ]
    t = team_sample_table(events_df(full + partial), slices).set_index("team_id")
    assert t.loc[[10, 20, 30], "sample_label"].tolist() == ["full_tournament"] * 3
    assert t.loc[[40, 50, 60], "matches_in_sample"].tolist() == [2, 1, 1]
    assert t.loc[[40, 50, 60], "sample_label"].tolist() == [
        "partial_tournament (2 matches)",
        "partial_tournament (1 matches)",
        "partial_tournament (1 matches)",
    ]


def test_a_team_with_one_match_of_a_full_tournament_is_full():
    # team 99 went out after one match; the slice still holds every match of the tournament
    ev = events_df(tournament_events(43, 106, [(1, 10, 99), (2, 10, 20), (3, 10, 30)]))
    slices = [Slice(43, 106, "FIFA World Cup 2022", "tournament", True, tournament_matches=3)]
    t = team_sample_table(ev, slices).set_index("team_id")
    assert t.loc[99, "matches_in_sample"] == 1
    assert t.loc[99, "sample_label"] == "full_tournament"
    assert t.loc[10, "sample_label"] == "full_tournament"


def test_one_match_of_a_long_tournament_is_partial():
    # the open data holds one match of a Champions League season
    ev = events_df(tournament_events(16, 4, [(1, 10, 20)]))
    slices = [
        Slice(16, 4, "Champions League 2018/2019", "tournament", False, tournament_matches=125)
    ]
    t = team_sample_table(ev, slices).set_index("team_id")
    assert t["sample_label"].tolist() == ["partial_tournament (1 matches)"] * 2


@pytest.fixture
def cfg_tmp_with_all_derived(cfg_tmp):
    keys = ["competition_id", "season_id", "team_id"]
    teams = pd.DataFrame([(9, 281, 904), (2, 27, 1), (2, 27, 2)], columns=keys)
    samples = teams.assign(
        team_name=["Leverkusen", "PL team", "Zero corners"],
        matches_in_sample=[12, 25, 3],
        sample_label="sample",
    )
    corners = teams.iloc[[0, 0, 1]].reset_index(drop=True)
    tables = {
        "team_samples": samples,
        "rq1_corners": corners,
        "rq2_outcomes": corners.assign(outcome_status=["complete", "incomplete", "complete"]),
        "rq3_funnel": teams.assign(matched=[2, 0, 0], screened=[2, 0, 0], zone_eligible=[1, 0, 0]),
        "forecast_team": teams.iloc[[1]].assign(supported=True),
    }
    for table, frame in tables.items():
        write_table(frame, f"derived/{table}", cfg_tmp, None)
    return cfg_tmp


def test_coverage_columns_and_spatial_flag(cfg_tmp_with_all_derived):
    from setpiece import coverage

    cov = coverage.build_coverage(cfg_tmp_with_all_derived)
    assert (cov.corners >= cov.complete_chains).all()
    assert (cov.spatial_available == (cov.zone_eligible_360 > 0)).all()
    assert not cov.query("competition_id == 2").spatial_available.any()
    assert cov.set_index("team_id").loc[904, "incomplete_chains"] == 1
    assert cov.set_index("team_id").loc[1, "forecast_supported"]
    assert cov.set_index("team_id").loc[2, "corners"] == 0


def test_rank_candidates_orders_within_route(cfg_tmp_with_all_derived):
    from setpiece import coverage

    ranked = coverage.rank_candidates(coverage.build_coverage(cfg_tmp_with_all_derived))
    assert ranked.route.tolist() == ["A", "B", "B"]
    assert (ranked.route == "A").eq(ranked.spatial_available).all()
    assert ranked.query("route == 'A'").zone_eligible_360.is_monotonic_decreasing
    assert ranked.query("route == 'B'").corners.is_monotonic_decreasing
