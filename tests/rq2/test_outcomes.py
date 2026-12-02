import dataclasses
import json

import pandas as pd
import pytest
from rq2_helpers import SLICES, corner, ev_, tl, write_rq1_inputs

from setpiece.config import Slice
from setpiece.io import read_table, write_table
from setpiece.rq2 import chains
from setpiece.rq2.chains import (
    POSSESSION_COLUMNS,
    RQ2_COLUMNS,
    ChainResult,
    Restarts,
    build_rq2_outcomes,
    restarts_from,
    with_possession_from,
)
from setpiece.rq2.diagnostics import opponent_action_within
from setpiece.stages import rq2 as rq2_stage
from setpiece.stages.rq2 import run_rq2

RS = Restarts(["Throw-in", "Goal Kick", "Free Kick", "Kick Off"], ["Free Kick", "Penalty", "Corner"], ["Referee Ball-Drop"])

# The columns of rq2_outcomes that come from the possession_cap_seconds chain (decision 2026-11-30).
POSS = ["lost_possession", "restart_team", "restart_type"]


def cut_by_the_cap():
    """One match of slice 43/106 whose chains end differently at 15 s and with no cap.

    ``a`` (team 10): a pass at 12 s, a saved shot at 18 s, a turnover at 25 s. At 15 s a time cap
    without a shot; uncapped a shot and a lost possession.
    ``b`` (team 10): a pass at 10 s, a pass out of play at 18 s, the defending team's goal kick. At
    15 s a time cap; uncapped a stoppage with a defending restart.
    ``c`` (team 20): a goal at 5 s, the same at every cap.
    ``d`` (team 10): a pass at 10 s, another at 35 s, a turnover at 40 s. A time cap at 15, 20 and
    30 s; uncapped a lost possession.
    Every uncapped chain ends cleanly, so each chain is complete at every cap.
    """
    match = tl(
        corner(t=0, id="a"),
        ev_(t=12, type="Pass", id="a1"),
        ev_(t=18, type="Shot", shot_outcome="Saved", id="a2"),
        ev_(t=25, type="Pass", team=20, poss=6, poss_team=20, id="a3"),
        corner(t=100, poss=7, id="b"),
        ev_(t=110, type="Pass", poss=7, id="b1"),
        ev_(t=118, type="Pass", poss=7, out=True, id="b2"),
        ev_(t=140, type="Pass", pass_type="Goal Kick", team=20, poss=8, poss_team=20, id="b3"),
        corner(t=200, team=20, poss=9, poss_team=20, id="c"),
        ev_(t=205, type="Shot", team=20, poss=9, poss_team=20, shot_outcome="Goal", id="c1"),
        ev_(t=220, type="Pass", pass_type="Kick Off", poss=10, id="c2"),
        corner(t=300, poss=11, id="d"),
        ev_(t=310, type="Pass", poss=11, id="d1"),
        ev_(t=335, type="Pass", poss=11, id="d2"),
        ev_(t=340, type="Pass", team=20, poss=12, poss_team=20, id="d3"),
        ev_(t=350, type="Half End", team=20, poss=12, poss_team=20, id="end"),
    )
    ids = {"competition_id": 43, "season_id": 106}
    return match.assign(**{k: pd.array([v] * len(match), dtype="Int64") for k, v in ids.items()})


def plain(series):
    """``series`` as a list, every null as None."""
    return [None if pd.isna(v) else v for v in series]


def test_one_row_per_corner_no_cross_match(two_match_events):
    out = build_rq2_outcomes(two_match_events, 15, RS)
    corners = two_match_events.query("event_type == 'Pass' and pass_type == 'Corner'")
    assert len(out) == len(corners)
    for _, r in out.iterrows():
        ids = set(two_match_events.query("match_id == @r.match_id").event_id)
        assert set(r.included_event_ids) <= ids

def test_durations_nonnegative(two_match_events):
    assert (build_rq2_outcomes(two_match_events, 15, RS).sequence_duration_seconds.dropna() >= 0).all()


# --- build_rq2_outcomes -------------------------------------------------------------------


EXPECTED_DTYPES = {
    "match_id": "Int64", "corner_event_id": "string", "last_included_event_id": "string",
    "included_event_ids": "object", "n_events": "Int64", "sequence_duration_seconds": "Float64",
    "end_reason": "string", "restart_type": "string", "restart_team": "string", "shot_count": "Int64",
    "first_shot_event_id": "string", "goal": "boolean", "goal_event_id": "string",
    "lost_possession": "boolean", "penalty_awarded": "boolean", "opponent_action_count": "Int64",
    "outcome_status": "string", "competition_id": "Int64", "season_id": "Int64", "team_id": "Int64",
}


def test_columns_are_the_spec_columns_in_order():
    assert RQ2_COLUMNS == [
        "match_id", "corner_event_id", "last_included_event_id", "included_event_ids", "n_events",
        "sequence_duration_seconds", "end_reason", "restart_type", "restart_team", "shot_count",
        "first_shot_event_id", "goal", "goal_event_id", "lost_possession", "penalty_awarded",
        "opponent_action_count", "outcome_status", "competition_id", "season_id", "team_id",
    ]
    assert RQ2_COLUMNS[2:-3] == [f.name for f in dataclasses.fields(ChainResult)]


def test_dtypes(two_match_events):
    out = build_rq2_outcomes(two_match_events, 15, RS)
    assert list(out.columns) == RQ2_COLUMNS
    assert {c: str(t) for c, t in out.dtypes.items()} == EXPECTED_DTYPES
    assert out.index.equals(pd.RangeIndex(4))


def test_rows_follow_the_chain_rule_and_carry_the_corner_row_ids(two_match_events):
    out = build_rq2_outcomes(two_match_events, 15, RS).set_index("corner_event_id")
    assert list(out.index) == ["m1-c1", "m1-c2", "m2-c1", "m2-c2"]
    first = out.loc["m1-c1"]
    assert (first.match_id, first.competition_id, first.season_id, first.team_id) == (1, 43, 106, 10)
    assert list(first.included_event_ids) == ["m1-p1", "m1-s1", "m1-clr"]
    assert (first.last_included_event_id, first.n_events, first.sequence_duration_seconds) == ("m1-clr", 3, 6.0)
    assert (first.end_reason, first.restart_type, first.restart_team) == ("stoppage", "Goal Kick", "defending")
    assert (first.shot_count, first.first_shot_event_id, first.goal) == (1, "m1-s1", False)
    assert pd.isna(first.goal_event_id)
    assert (first.lost_possession, first.penalty_awarded, first.opponent_action_count) == (False, False, 1)
    assert first.outcome_status == "complete"

    repeat = out.loc["m1-c2"]  # the last events of match 1: the walk must not run into match 2
    assert (repeat.team_id, list(repeat.included_event_ids)) == (20, ["m1-p2"])
    assert (repeat.end_reason, repeat.outcome_status) == ("timeline_end", "incomplete")
    assert pd.isna(repeat.restart_type)

    scored = out.loc["m2-c1"]
    assert (scored.match_id, scored.competition_id, scored.season_id, scored.team_id) == (2, 9, 281, 30)
    assert list(scored.included_event_ids) == ["m2-opp", "m2-goal"]
    assert (scored.end_reason, scored.goal, scored.goal_event_id, scored.shot_count) == ("goal", True, "m2-goal", 1)
    assert (scored.opponent_action_count, scored.sequence_duration_seconds) == (1, 6.0)

    lost = out.loc["m2-c2"]
    assert (lost.team_id, list(lost.included_event_ids), lost.last_included_event_id) == (40, [], "m2-c2")
    assert (lost.end_reason, lost.lost_possession, lost.n_events, lost.sequence_duration_seconds) == ("defending_control", True, 0, 0.0)


def test_nulls_stay_null(two_match_events):
    out = build_rq2_outcomes(two_match_events, 15, RS)
    assert out.restart_type.isna().sum() == 3 and out.first_shot_event_id.isna().sum() == 2
    assert out.goal_event_id.isna().sum() == 3 and out.restart_team.isna().sum() == 3


def test_null_duration_stays_null_in_the_frame():
    ev = tl(corner(t=0, id="c"), ev_(t=None, type="Pass"), ev_(t=3, type="Half End"))
    out = build_rq2_outcomes(ev, 15, RS)
    assert out.sequence_duration_seconds.isna().tolist() == [True]
    assert str(out.sequence_duration_seconds.dtype) == "Float64"
    assert out.n_events[0] == 1 and out.outcome_status[0] == "incomplete"


def test_cap_is_passed_to_every_chain():
    ev = tl(corner(t=0, id="c"), ev_(t=12, type="Pass"), ev_(t=18, type="Shot", shot_outcome="Saved"), ev_(t=30, type="Half End"))
    by_cap = {cap: build_rq2_outcomes(ev, cap, RS).iloc[0] for cap in (10, 15, 20, None)}
    assert {cap: (r.shot_count, r.end_reason) for cap, r in by_cap.items()} == {
        10: (0, "time_cap"), 15: (0, "time_cap"), 20: (1, "period_end"), None: (1, "period_end")}


def test_input_row_order_and_index_do_not_matter(two_match_events):
    expected = build_rq2_outcomes(two_match_events, 15, RS)
    shuffled = two_match_events.sample(frac=1, random_state=3)
    assert list(shuffled.index) != list(two_match_events.index)
    pd.testing.assert_frame_equal(build_rq2_outcomes(shuffled, 15, RS), expected)


def test_events_are_not_modified(two_match_events):
    before = two_match_events.copy()
    build_rq2_outcomes(two_match_events.sample(frac=1, random_state=1), 15, RS)
    build_rq2_outcomes(two_match_events, 15, RS)
    pd.testing.assert_frame_equal(two_match_events, before)


def test_no_corners_gives_an_empty_frame_with_the_columns(two_match_events):
    for events in (two_match_events[two_match_events.pass_type != "Corner"], two_match_events.iloc[:0]):
        out = build_rq2_outcomes(events, 15, RS)
        assert len(out) == 0 and list(out.columns) == RQ2_COLUMNS
        assert {c: str(t) for c, t in out.dtypes.items()} == EXPECTED_DTYPES


def test_corner_with_null_ids_keeps_the_nulls():
    ev = tl(corner(t=0, id="c", team=None, poss=None), ev_(t=2, type="Half End")).assign(
        match_id=pd.array([None, None], dtype="Int64"))
    r = build_rq2_outcomes(ev, 15, RS).iloc[0]
    assert pd.isna(r.match_id) and pd.isna(r.team_id) and pd.isna(r.competition_id) and pd.isna(r.season_id)
    assert (r.corner_event_id, r.end_reason, r.outcome_status) == ("c", "period_end", "incomplete")


def test_new_corner_by_the_other_team_is_a_defending_restart():
    ev = tl(corner(t=0), corner(t=20, team=20, poss=6, poss_team=20, id="c2"))
    out = build_rq2_outcomes(ev, 15, RS)
    assert list(out.end_reason) == ["new_corner", "timeline_end"]
    assert (out.restart_type[0], out.restart_team[0]) == ("Corner", "defending")


# --- with_possession_from -----------------------------------------------------------------


def capped_and_uncapped():
    """``build_rq2_outcomes`` of ``cut_by_the_cap`` at 15 s and with no cap."""
    events = cut_by_the_cap()
    return build_rq2_outcomes(events, 15, RS), build_rq2_outcomes(events, None, RS)


def test_the_possession_columns_are_the_three_of_the_decision():
    assert POSSESSION_COLUMNS == POSS


def test_the_fixture_chains_differ_at_15_s_and_uncapped():
    capped, uncapped = capped_and_uncapped()
    assert list(capped.corner_event_id) == list(uncapped.corner_event_id) == ["a", "b", "c", "d"]
    assert list(capped.end_reason) == ["time_cap", "time_cap", "goal", "time_cap"]
    assert list(uncapped.end_reason) == ["defending_control", "stoppage", "goal", "defending_control"]
    assert list(capped.lost_possession) == [False, False, False, False]
    assert list(uncapped.lost_possession) == [True, False, False, True]
    assert plain(capped.restart_type) == plain(capped.restart_team) == [None] * 4
    assert plain(uncapped.restart_type) == [None, "Goal Kick", None, None]
    assert plain(uncapped.restart_team) == [None, "defending", None, None]
    assert list(capped.shot_count) == [0, 0, 1, 0] and list(uncapped.shot_count) == [1, 0, 1, 0]
    assert (capped.outcome_status == "complete").all() and (uncapped.outcome_status == "complete").all()


def test_with_possession_from_takes_exactly_the_three_columns():
    capped, uncapped = capped_and_uncapped()
    out = with_possession_from(capped, uncapped)
    assert list(out.columns) == list(capped.columns)
    assert out.dtypes.equals(capped.dtypes)
    pd.testing.assert_frame_equal(out.drop(columns=POSS), capped.drop(columns=POSS))
    pd.testing.assert_frame_equal(out[POSS], uncapped[POSS])


def test_with_possession_from_modifies_neither_input():
    capped, uncapped = capped_and_uncapped()
    before = capped.copy(), uncapped.copy()
    out = with_possession_from(capped, uncapped)
    pd.testing.assert_frame_equal(capped, before[0])
    pd.testing.assert_frame_equal(uncapped, before[1])
    assert out is not capped and out is not uncapped


def test_with_possession_from_goes_by_position_and_keeps_the_index_of_capped():
    capped, uncapped = capped_and_uncapped()
    capped.index = [10, 11, 12, 13]
    uncapped.index = [3, 2, 1, 0]  # the same rows in the same order, other labels
    out = with_possession_from(capped, uncapped)
    assert list(out.index) == [10, 11, 12, 13]
    assert list(out.lost_possession) == [True, False, False, True]
    assert plain(out.restart_type) == [None, "Goal Kick", None, None]


def test_with_possession_from_of_a_table_and_itself_is_the_table():
    capped, _ = capped_and_uncapped()
    pd.testing.assert_frame_equal(with_possession_from(capped, capped), capped)


def test_with_possession_from_needs_the_same_corners():
    capped, uncapped = capped_and_uncapped()
    other = uncapped.assign(corner_event_id=pd.array(["a", "b", "c", "x"], dtype="string"))
    with pytest.raises(ValueError, match="corners"):
        with_possession_from(capped, other)
    with pytest.raises(ValueError, match="corners"):
        with_possession_from(capped, uncapped.iloc[:3])  # one corner fewer
    with pytest.raises(ValueError, match="corners"):
        with_possession_from(capped.iloc[:3], uncapped)  # one corner more


def test_with_possession_from_needs_the_same_order():
    capped, uncapped = capped_and_uncapped()
    with pytest.raises(ValueError, match="order"):
        with_possession_from(capped, uncapped.iloc[[1, 0, 2, 3]])


def test_with_possession_from_needs_the_same_outcome_status():
    capped, uncapped = capped_and_uncapped()
    other = uncapped.assign(
        outcome_status=pd.array(["complete", "incomplete", "complete", "complete"], dtype="string")
    )
    with pytest.raises(ValueError, match="outcome_status.*b"):
        with_possession_from(capped, other)


def test_with_possession_from_compares_nulls_as_values():
    capped, uncapped = capped_and_uncapped()
    no_id = pd.array([None, "b", "c", "d"], dtype="string")
    out = with_possession_from(capped.assign(corner_event_id=no_id), uncapped.assign(corner_event_id=no_id))
    assert list(out.lost_possession) == [True, False, False, True]  # a null in both is the same
    with pytest.raises(ValueError, match="corners"):
        with_possession_from(capped.assign(corner_event_id=no_id), uncapped)
    no_status = pd.array([None, "complete", "complete", "complete"], dtype="string")
    with pytest.raises(ValueError, match="outcome_status"):
        with_possession_from(capped, uncapped.assign(outcome_status=no_status))
    with pytest.raises(ValueError, match="outcome_status"):
        with_possession_from(capped.assign(outcome_status=no_status), uncapped)


# --- restarts_from ------------------------------------------------------------------------


def test_restarts_from_reads_the_config(cfg):
    restarts = restarts_from(cfg)
    assert isinstance(restarts, Restarts) and restarts == Restarts.from_config(cfg) == RS


def test_restarts_from_is_defined_in_chains():
    assert chains.restarts_from is restarts_from


# --- opponent_action_within ---------------------------------------------------------------


def test_opponent_action_per_corner_in_match_order(two_match_events):
    flags = opponent_action_within(two_match_events, 15)
    assert list(flags.index) == ["m1-c1", "m1-c2", "m2-c1", "m2-c2"]
    assert flags.dtype == bool and list(flags) == [True, False, True, False]
    assert list(opponent_action_within(two_match_events.sample(frac=1, random_state=5), 15)) == list(flags)


def opp(*events):
    """The flags for a one-match timeline that starts with a corner by team 10."""
    return list(opponent_action_within(tl(corner(t=100, id="c"), *events), 15))


def test_opponent_window_is_inclusive_and_never_looks_back():
    assert opp(ev_(t=115, type="Pass", team=20)) == [True]
    assert opp(ev_(t=115.001, type="Pass", team=20)) == [False]
    assert opp(ev_(t=100, type="Pass", team=20)) == [True]
    assert opp(ev_(t=99, type="Pass", team=20)) == [False]  # stamped before the corner: not clamped to 0


def test_opponent_action_needs_the_other_team_in_the_same_possession_and_period():
    assert opp(ev_(t=102, type="Pass", team=10)) == [False]
    assert opp(ev_(t=102, type="Pass", team=20, poss=6, poss_team=20)) == [False]
    assert opp(ev_(t=102, type="Pass", team=20, period=2)) == [False]
    assert opp(ev_(t=102, type="Pass", team=None)) == [False]
    assert opp(ev_(t=102, type="Pass", team=20, poss=None)) == [False]
    assert opp(ev_(t=None, type="Pass", team=20)) == [False]
    assert opp(ev_(t=102, type="Pass", team=20)) == [True]


def test_opponent_action_ignores_stoppages_and_event_types_in_between():
    assert opp(ev_(t=101, type="Clearance", team=10, out=True), ev_(t=110, type="Ball Receipt*", team=20)) == [True]
    assert opp(ev_(t=101, type="Foul Committed", team=10), ev_(t=105, type="Duel", team=20)) == [True]


def test_opponent_action_does_not_leave_the_match_or_look_at_earlier_events():
    before = tl(ev_(t=95, type="Pass", team=20), corner(t=100, id="c"))
    assert list(opponent_action_within(before, 15)) == [False]
    after = tl(corner(t=100, id="d"), ev_(t=101, type="Pass", team=20)).assign(match_id=pd.array([2, 2], dtype="Int64"))
    two = pd.concat([before.assign(event_id=["a0", "a1"]), after])
    assert list(opponent_action_within(two, 15)) == [False, True]


def test_opponent_action_seconds_parameter_and_no_corners(two_match_events):
    assert int(opponent_action_within(two_match_events, 2).sum()) == 0
    assert int(opponent_action_within(two_match_events, 3).sum()) == 1
    assert int(opponent_action_within(two_match_events, 300).sum()) == 2
    empty = opponent_action_within(two_match_events.iloc[:0], 15)
    assert len(empty) == 0 and empty.dtype == bool


# --- run_rq2 ------------------------------------------------------------------------------


def test_run_rq2_writes_the_main_table_and_one_per_cap_sensitivity_entry(rq2_cfg):
    run_rq2(rq2_cfg)
    derived = rq2_cfg.processed_dir / "derived"
    # the summaries sit beside them (tests/rq2/test_rq2_summaries.py), next to rq1's own tables
    assert sorted(p.name for p in derived.glob("rq2_outcomes*")) == [
        "rq2_outcomes.parquet", "rq2_outcomes_cap10.parquet", "rq2_outcomes_cap20.parquet",
        "rq2_outcomes_nocap.parquet"]
    out = read_table("derived/rq2_outcomes", rq2_cfg)
    assert list(out.columns) == RQ2_COLUMNS and len(out) == 4
    assert {c: str(t) for c, t in out.dtypes.items()} == EXPECTED_DTYPES
    assert list(out.corner_event_id) == ["m1-c1", "m1-c2", "m2-c1", "m2-c2"]
    assert list(out.competition_id) == [43, 43, 9, 9]


def test_run_rq2_reads_one_configured_slice_at_a_time(rq2_cfg, monkeypatch):
    seen = []
    real = rq2_stage.read_table

    def spy(table, cfg, slices=None):
        seen.append((table, slices))
        return real(table, cfg, slices)

    monkeypatch.setattr(rq2_stage, "read_table", spy)
    run_rq2(rq2_cfg)
    # rq1's two tables whole, once each and before any chain is built, then the events one slice at
    # a time
    assert seen == [
        ("derived/team_samples", None), ("derived/rq1_corners", None),
        ("events", [(43, 106)]), ("events", [(9, 281)])]


def test_run_rq2_variants_use_their_own_caps(cfg_tmp):
    one = tl(corner(t=0, id="c"), ev_(t=12, type="Pass"), ev_(t=18, type="Shot", shot_outcome="Saved"), ev_(t=30, type="Half End"))
    cfg = dataclasses.replace(cfg_tmp, slices=SLICES[:1])
    write_table(one, "events", cfg, (43, 106))
    write_rq1_inputs(cfg)
    counts = run_rq2(cfg)
    assert {name: c["shots"] for name, c in counts.items()} == {
        "rq2_outcomes": 0, "rq2_outcomes_cap10": 0, "rq2_outcomes_cap20": 1, "rq2_outcomes_nocap": 1}
    for name, shots in [("rq2_outcomes_cap10", 0), ("rq2_outcomes_cap20", 1), ("rq2_outcomes_nocap", 1)]:
        assert int(read_table(f"derived/{name}", cfg).shot_count.sum()) == shots


def test_run_rq2_counts_and_manifest(rq2_cfg):
    counts = run_rq2(rq2_cfg)
    assert list(counts) == ["rq2_outcomes", "rq2_outcomes_cap10", "rq2_outcomes_cap20", "rq2_outcomes_nocap"]
    assert counts["rq2_outcomes"] == {"corners": 4, "complete": 3, "shots": 2, "goals": 1}
    assert all(type(v) is int for c in counts.values() for v in c.values())
    manifest = json.loads((rq2_cfg.processed_dir / "manifests" / "rq2.json").read_text(encoding="utf-8"))
    assert manifest["stage"] == "rq2"
    assert {k: v for k, v in manifest["counts"].items() if k != "summary_rows"} == {
        **counts, "slice_corners": {"43/106": 2, "9/281": 2}}


def test_run_rq2_manifest_records_the_corners_of_each_slice(cfg_tmp, two_match_events, monkeypatch):
    cfg = dataclasses.replace(cfg_tmp, slices=list(SLICES))
    events = two_match_events[two_match_events.event_id != "m1-c2"]  # slice 43/106 keeps one corner
    for (comp, season), part in events.groupby(["competition_id", "season_id"]):
        write_table(part.reset_index(drop=True), "events", cfg, (int(comp), int(season)))
    write_rq1_inputs(cfg)
    written = {}
    real = rq2_stage.write_manifest
    monkeypatch.setattr(rq2_stage, "write_manifest", lambda stage, cfg, counts: written.update(counts) or real(stage, cfg, counts))
    counts = run_rq2(cfg)
    assert written["slice_corners"] == {"43/106": 1, "9/281": 2}
    assert all(type(n) is int for n in written["slice_corners"].values())
    assert counts["rq2_outcomes"]["corners"] == 3 and "slice_corners" not in counts
    manifest = json.loads((cfg.processed_dir / "manifests" / "rq2.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["slice_corners"] == {"43/106": 1, "9/281": 2}
    assert {k: v for k, v in manifest["counts"].items() if k not in ("slice_corners", "summary_rows")} == counts


def test_run_rq2_rebuilds_whole_from_the_configured_slices(rq2_cfg):
    run_rq2(rq2_cfg)
    run_rq2(dataclasses.replace(rq2_cfg, slices=SLICES[1:]))  # the other partition stays on disk
    out = read_table("derived/rq2_outcomes_nocap", rq2_cfg)
    assert list(out.corner_event_id) == ["m2-c1", "m2-c2"]


def test_run_rq2_cap_sensitivity_comes_from_the_config(rq2_cfg):
    sensitivity = dataclasses.replace(rq2_cfg.params["cap_sensitivity"], value=[7.5, None])
    counts = run_rq2(dataclasses.replace(rq2_cfg, params={**rq2_cfg.params, "cap_sensitivity": sensitivity}))
    assert list(counts) == ["rq2_outcomes", "rq2_outcomes_cap7.5", "rq2_outcomes_nocap"]
    assert (rq2_cfg.processed_dir / "derived" / "rq2_outcomes_cap7.5.parquet").is_file()


def test_run_rq2_without_slices_raises(rq2_cfg):
    with pytest.raises(ValueError, match="no slices"):
        run_rq2(dataclasses.replace(rq2_cfg, slices=[]))


def test_run_rq2_slice_with_no_events_on_disk_raises_and_writes_nothing(rq2_cfg, monkeypatch):
    missing = Slice(78, 12, "Missing League 2099/00", "league", True, 34)
    cfg = dataclasses.replace(rq2_cfg, slices=[*SLICES, missing])
    reads = []
    real = rq2_stage.read_table
    monkeypatch.setattr(rq2_stage, "read_table", lambda *a, **k: reads.append(a) or real(*a, **k))
    with pytest.raises(FileNotFoundError, match=r"78/12.*Missing League 2099/00"):
        run_rq2(cfg)
    assert reads == []  # refused before any slice was read
    assert not list((cfg.processed_dir / "derived").glob("rq2_*"))  # rq1's tables are all there is
    assert not (cfg.processed_dir / "manifests" / "rq2.json").exists()


def test_run_rq2_names_every_missing_slice_and_needs_no_events_table_to_say_so(cfg_tmp):
    cfg = dataclasses.replace(cfg_tmp, slices=list(SLICES))  # no events written at all
    with pytest.raises(FileNotFoundError, match=r"43/106.*9/281"):
        run_rq2(cfg)
    assert not (cfg.processed_dir / "derived").exists()


def test_run_rq2_slice_without_corners_still_writes_a_table(cfg_tmp, two_match_events):
    cfg = dataclasses.replace(cfg_tmp, slices=SLICES[:1])
    quiet = two_match_events[two_match_events.pass_type != "Corner"]
    write_table(quiet[quiet.competition_id == 43].reset_index(drop=True), "events", cfg, (43, 106))
    write_rq1_inputs(cfg)
    counts = run_rq2(cfg)
    assert counts["rq2_outcomes"] == {"corners": 0, "complete": 0, "shots": 0, "goals": 0}
    out = read_table("derived/rq2_outcomes", cfg)
    assert len(out) == 0 and list(out.columns) == RQ2_COLUMNS


# --- run_rq2: possession and restarts from the possession_cap_seconds chain ----------------


@pytest.fixture
def cut_cfg(cfg_tmp):
    """``cfg_tmp`` with slice 43/106 only, its events those of ``cut_by_the_cap``, and rq1's tables."""
    cfg = dataclasses.replace(cfg_tmp, slices=SLICES[:1])
    write_table(cut_by_the_cap(), "events", cfg, (43, 106))
    write_rq1_inputs(cfg)
    return cfg


def with_param(cfg, name, value):
    return dataclasses.replace(cfg, params={**cfg.params, name: dataclasses.replace(cfg.params[name], value=value)})


def written(cfg, name):
    """``derived/<name>``, its lists as lists again (``read_table`` gives numpy arrays)."""
    out = read_table(f"derived/{name}", cfg)
    return out.assign(included_event_ids=out.included_event_ids.map(list))


FLAG = "defending_control_ends_shot_chain"


def built(cfg, cap):
    """``build_rq2_outcomes`` of the events on disk at ``cap``, as the stage builds a shot chain:
    a single-cap chain table, with R1 only if ``defending_control_ends_shot_chain`` says so."""
    return build_rq2_outcomes(read_table("events", cfg), cap, restarts_from(cfg), defending_control=cfg.p(FLAG))


def possession_built(cfg, cap):
    """The possession chain at ``cap``: R1 always ends it (option B, 2026-12-01)."""
    return build_rq2_outcomes(read_table("events", cfg), cap, restarts_from(cfg), defending_control=True)


def r1_everywhere(cfg):
    """``cfg`` with R1 ending the shot chains too (the rule before option B)."""
    return with_param(cfg, FLAG, True)


def spy_on_builds(monkeypatch):
    """``(cap, defending_control)`` of every ``build_rq2_outcomes`` call the stage makes, in order."""
    calls = []
    real = rq2_stage.build_rq2_outcomes

    def spy(events, cap, restarts, defending_control=True):
        calls.append((cap, defending_control))
        return real(events, cap, restarts, defending_control=defending_control)

    monkeypatch.setattr(rq2_stage, "build_rq2_outcomes", spy)
    return calls


def test_the_possession_cap_is_a_locked_config_param_without_a_cap(cfg):
    param = cfg.params["possession_cap_seconds"]
    assert param.value is None and param.status == "locked"
    assert cfg.p("cap_seconds") == 15


def test_run_rq2_main_table_has_possession_and_restarts_uncapped_and_the_rest_at_15_s(cut_cfg):
    run_rq2(cut_cfg)
    main = written(cut_cfg, "rq2_outcomes")
    assert list(main.columns) == RQ2_COLUMNS and list(main.corner_event_id) == ["a", "b", "c", "d"]
    # the uncapped chain: a and d lost the ball after 15 s, b's stoppage gave a defending goal kick
    assert list(main.lost_possession) == [True, False, False, True]
    assert plain(main.restart_type) == [None, "Goal Kick", None, None]
    assert plain(main.restart_team) == [None, "defending", None, None]
    # the 15 s chain: a's shot at 18 s does not count, and the end point is the one at 15 s
    assert list(main.shot_count) == [0, 0, 1, 0] and list(main.goal) == [False, False, True, False]
    assert list(main.end_reason) == ["time_cap", "time_cap", "goal", "time_cap"]
    assert list(main.last_included_event_id) == ["a1", "b1", "c1", "d1"]
    capped, uncapped = built(cut_cfg, 15), possession_built(cut_cfg, None)
    pd.testing.assert_frame_equal(main.drop(columns=POSS), capped.drop(columns=POSS))
    pd.testing.assert_frame_equal(main[POSS], uncapped[POSS])


def test_run_rq2_cap_variants_stay_single_cap_chains(cut_cfg):
    run_rq2(cut_cfg)
    for name, cap in [("rq2_outcomes_cap10", 10), ("rq2_outcomes_cap20", 20), ("rq2_outcomes_nocap", None)]:
        pd.testing.assert_frame_equal(written(cut_cfg, name), built(cut_cfg, cap))


def test_run_rq2_with_r1_everywhere_reuses_the_no_cap_variant_for_possession(cut_cfg, monkeypatch):
    caps = spy_on_builds(monkeypatch)
    run_rq2(r1_everywhere(cut_cfg))
    assert caps == [(15, True), (10, True), (20, True), (None, True)]  # one build per table, none extra


def test_run_rq2_builds_the_possession_chain_with_r1_and_the_shot_chains_without(cut_cfg, monkeypatch):
    caps = spy_on_builds(monkeypatch)
    run_rq2(cut_cfg)
    assert caps == [(15, False), (10, False), (20, False), (None, False), (None, True)]


def test_run_rq2_summaries_count_losses_and_restarts_uncapped_and_shots_at_15_s(cut_cfg):
    run_rq2(cut_cfg)
    summary = read_table("derived/rq2_summary", cut_cfg).set_index(["team_id", "measure"])
    numerators = {
        team: {m: int(summary.loc[(team, m), "numerator"]) for m in summary.loc[team].index}
        for team in (10, 20)
    }
    assert numerators[10] == {
        "shots_per_corner": 0, "pct_corners_with_shot": 0, "goals_per_corner": 0,
        "losses_per_corner": 2, "defending_restarts_per_corner": 1}
    assert numerators[20] == {
        "shots_per_corner": 1, "pct_corners_with_shot": 1, "goals_per_corner": 1,
        "losses_per_corner": 0, "defending_restarts_per_corner": 0}
    assert (summary["denominator"] == summary["n_corners"]).all()  # every chain complete


def test_run_rq2_end_reasons_describe_the_15_s_chain(cut_cfg):
    run_rq2(cut_cfg)
    reasons = read_table("derived/rq2_end_reasons", cut_cfg)
    rows = sorted(
        (int(r.team_id), r.end_reason, None if pd.isna(r.restart_type) else r.restart_type,
         None if pd.isna(r.restart_team) else r.restart_team, int(r.n))
        for r in reasons.itertuples()
    )  # fmt: skip
    # b's time cap stays a time cap without a restart: the restart columns of the 15 s chain
    assert rows == [(10, "time_cap", None, None, 3), (20, "goal", None, None, 1)]


def test_run_rq2_with_the_possession_cap_equal_to_cap_seconds_changes_nothing(cut_cfg, monkeypatch):
    cfg = r1_everywhere(with_param(cut_cfg, "possession_cap_seconds", 15))
    caps = spy_on_builds(monkeypatch)
    counts = run_rq2(cfg)
    assert caps == [(15, True), (10, True), (20, True), (None, True)]
    pd.testing.assert_frame_equal(written(cfg, "rq2_outcomes"), built(cfg, 15))
    for name, cap in [("rq2_outcomes_cap10", 10), ("rq2_outcomes_cap20", 20), ("rq2_outcomes_nocap", None)]:
        pd.testing.assert_frame_equal(written(cfg, name), built(cfg, cap))
    assert counts["rq2_outcomes"] == {"corners": 4, "complete": 4, "shots": 1, "goals": 1}
    summary = read_table("derived/rq2_summary", cfg).set_index(["team_id", "measure"])
    assert int(summary.loc[(10, "losses_per_corner"), "numerator"]) == 0
    assert int(summary.loc[(10, "defending_restarts_per_corner"), "numerator"]) == 0


def test_run_rq2_possession_cap_of_a_sensitivity_variant_reuses_it(cut_cfg, monkeypatch):
    cfg = r1_everywhere(with_param(cut_cfg, "possession_cap_seconds", 20))
    caps = spy_on_builds(monkeypatch)
    run_rq2(cfg)
    assert caps == [(15, True), (10, True), (20, True), (None, True)]
    main = written(cfg, "rq2_outcomes")
    pd.testing.assert_frame_equal(main[POSS], built(cfg, 20)[POSS])
    pd.testing.assert_frame_equal(main.drop(columns=POSS), built(cfg, 15).drop(columns=POSS))


def test_run_rq2_possession_cap_outside_the_variants_is_built_once_and_not_written(cut_cfg, monkeypatch):
    cfg = with_param(cut_cfg, "possession_cap_seconds", 30)
    caps = spy_on_builds(monkeypatch)
    counts = run_rq2(cfg)
    assert caps == [(15, False), (10, False), (20, False), (None, False), (30, True)]  # once per slice, after the tables
    main = written(cfg, "rq2_outcomes")
    assert list(main.lost_possession) == [True, False, False, False]  # d loses the ball at 40 s
    pd.testing.assert_frame_equal(main[POSS], possession_built(cfg, 30)[POSS])
    pd.testing.assert_frame_equal(main.drop(columns=POSS), built(cfg, 15).drop(columns=POSS))
    derived = cfg.processed_dir / "derived"
    assert sorted(p.name for p in derived.glob("rq2_outcomes*")) == [
        "rq2_outcomes.parquet", "rq2_outcomes_cap10.parquet", "rq2_outcomes_cap20.parquet",
        "rq2_outcomes_nocap.parquet"]
    tables = ["rq2_outcomes", "rq2_outcomes_cap10", "rq2_outcomes_cap20", "rq2_outcomes_nocap"]
    assert list(counts) == tables
    manifest = json.loads((cfg.processed_dir / "manifests" / "rq2.json").read_text(encoding="utf-8"))
    assert sorted(manifest["counts"]) == sorted([*tables, "slice_corners", "summary_rows"])


def test_run_rq2_builds_the_extra_possession_chain_slice_by_slice(rq2_cfg, monkeypatch):
    cfg = with_param(rq2_cfg, "possession_cap_seconds", 30)
    caps = spy_on_builds(monkeypatch)
    run_rq2(cfg)
    assert caps == [(15, False), (10, False), (20, False), (None, False), (30, True)] * 2  # two slices


# --- option B (2026-12-01): R1 ends the possession chain only ---------------------------------


@pytest.fixture
def brief_control_cfg(cfg_tmp):
    """Slice 43/106 with one corner: the defence carries the ball inside the corner's possession,
    is dispossessed, and the attackers score at 5 s; then the kick-off."""
    match = tl(
        corner(t=0, id="c"),
        ev_(t=2, type="Carry", team=20, id="dc"),
        ev_(t=3, type="Dispossessed", team=20, id="dd"),
        ev_(t=5, type="Shot", shot_outcome="Goal", id="g"),
        ev_(t=30, type="Pass", pass_type="Kick Off", team=20, poss=6, poss_team=20, id="ko"),
    )
    ids = {"competition_id": 43, "season_id": 106}
    match = match.assign(**{k: pd.array([v] * len(match), dtype="Int64") for k, v in ids.items()})
    cfg = dataclasses.replace(cfg_tmp, slices=SLICES[:1])
    write_table(match, "events", cfg, (43, 106))
    write_rq1_inputs(cfg)
    return cfg


def test_run_rq2_counts_the_goal_after_brief_defending_control_and_the_loss(brief_control_cfg):
    run_rq2(brief_control_cfg)
    main = written(brief_control_cfg, "rq2_outcomes")
    assert (bool(main.goal[0]), int(main.shot_count[0]), main.end_reason[0]) == (True, 1, "goal")
    assert bool(main.lost_possession[0]) is True  # from the R1 possession chain
    for name in ("rq2_outcomes_cap10", "rq2_outcomes_cap20", "rq2_outcomes_nocap"):
        variant = written(brief_control_cfg, name)
        assert (bool(variant.goal[0]), variant.end_reason[0], bool(variant.lost_possession[0])) == (
            True, "goal", False), name
    reasons = read_table("derived/rq2_end_reasons", brief_control_cfg)
    assert list(reasons.end_reason) == ["goal"]


def test_run_rq2_with_r1_everywhere_drops_that_goal(brief_control_cfg):
    run_rq2(r1_everywhere(brief_control_cfg))
    main = written(brief_control_cfg, "rq2_outcomes")
    assert (bool(main.goal[0]), int(main.shot_count[0]), main.end_reason[0], bool(main.lost_possession[0])) == (
        False, 0, "defending_control", True)


def test_run_rq2_stops_before_writing_when_a_status_differs_without_the_cap(cfg_tmp):
    # complete at 15 s (a time cap), incomplete uncapped (the timeline ends): the helper refuses
    one = tl(corner(t=0, id="c"), ev_(t=20, type="Pass", id="late"))
    cfg = dataclasses.replace(cfg_tmp, slices=SLICES[:1])
    write_table(one, "events", cfg, (43, 106))
    write_rq1_inputs(cfg)
    with pytest.raises(ValueError, match="outcome_status"):
        run_rq2(cfg)
    assert not list((cfg.processed_dir / "derived").glob("rq2_*"))
    assert not (cfg.processed_dir / "manifests" / "rq2.json").exists()
