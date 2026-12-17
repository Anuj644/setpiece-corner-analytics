import dataclasses

import pytest
from rq2_helpers import corner, ev_, tl

from setpiece.config import Param
from setpiece.rq2.chains import END_REASONS, ChainResult, Restarts, build_chain, parse_timestamp
from setpiece.rq2.figures import END_REASON_COLOURS

CAP = 15
RS = Restarts(["Throw-in", "Goal Kick", "Free Kick", "Kick Off"], ["Free Kick", "Penalty", "Corner"], ["Referee Ball-Drop"])

def test_period_end():
    ev = tl(corner(t=0), ev_(t=2, type="Clearance", team=20), ev_(t=3, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert r.end_reason == "period_end" and r.n_events == 1 and r.outcome_status == "complete"

def test_new_corner_excluded():
    r = build_chain(tl(corner(t=0), ev_(t=3, type="Clearance", team=20), corner(t=30, id="c2")), 0, CAP, RS)
    assert r.end_reason == "new_corner" and "c2" not in r.included_event_ids

def test_possession_change_lost_and_not_lost():
    lost = tl(corner(t=0, poss=5), ev_(t=4, type="Pass", team=20, poss=6, poss_team=20))
    kept = tl(corner(t=0, poss=5), ev_(t=4, type="Pass", team=10, poss=6, poss_team=10))
    assert build_chain(lost, 0, CAP, RS).lost_possession is True
    assert build_chain(kept, 0, CAP, RS).lost_possession is False

def test_restart_excluded():
    r = build_chain(tl(corner(t=0), ev_(t=5, type="Pass", pass_type="Throw-in", team=10)), 0, CAP, RS)
    assert r.end_reason == "restart" and r.n_events == 0

def test_goal_kick_is_restart_not_lost_possession():
    # real data: every restart also starts a new possession, so the restart check must win
    ev = tl(corner(t=0, poss=5), ev_(t=6, type="Pass", pass_type="Goal Kick", team=20, poss=6, poss_team=20))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.restart_team, r.lost_possession) == ("restart", "Goal Kick", "defending", False)

def test_attacking_throw_in_is_restart_for_attacking_team():
    ev = tl(corner(t=0, poss=5), ev_(t=6, type="Pass", pass_type="Throw-in", team=10, poss=6, poss_team=10))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.restart_team) == ("restart", "attacking")

def test_free_kick_shot_and_ball_drop_are_restarts():
    a = tl(corner(t=0, poss=5), ev_(t=9, type="Shot", shot_type="Free Kick", shot_outcome="Saved", team=10, poss=6, poss_team=10))
    b = tl(corner(t=0, poss=5), ev_(t=9, type="Referee Ball-Drop", team=20, poss=6, poss_team=20))
    assert build_chain(a, 0, CAP, RS).shot_count == 0 and build_chain(a, 0, CAP, RS).end_reason == "restart"
    assert build_chain(b, 0, CAP, RS).restart_type == "Referee Ball-Drop"

def test_stoppage_records_the_restart_that_follows():
    ev = tl(corner(t=0, poss=5), ev_(t=3, type="Clearance", team=20, poss=5, out=True),
            ev_(t=20, type="Pass", pass_type="Goal Kick", team=20, poss=6, poss_team=20))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.restart_team, r.lost_possession) == ("stoppage", "Goal Kick", "defending", False)
    again = tl(corner(t=0, poss=5), ev_(t=3, type="Clearance", team=20, poss=5, out=True), corner(t=40, id="c2", poss=6))
    assert (build_chain(again, 0, CAP, RS).restart_type, build_chain(again, 0, CAP, RS).restart_team) == ("Corner", "attacking")

def test_no_cap_runs_to_end_of_possession():
    ev = tl(corner(t=0, poss=5), ev_(t=10, type="Pass", team=10, poss=5), ev_(t=40, type="Shot", team=10, poss=5, shot_outcome="Saved"),
            ev_(t=41, type="Goal Keeper", team=20, poss=6, poss_team=20))
    assert build_chain(ev, 0, CAP, RS).shot_count == 0 and build_chain(ev, 0, CAP, RS).end_reason == "time_cap"
    r = build_chain(ev, 0, None, RS)
    assert (r.shot_count, r.end_reason, r.lost_possession) == (1, "possession_change", True)

def test_time_cap():
    r = build_chain(tl(corner(t=0), ev_(t=10, type="Pass", team=10), ev_(t=16, type="Pass", team=10)), 0, CAP, RS)
    assert r.end_reason == "time_cap" and r.n_events == 1

def test_goal_included_and_counted_once_with_out():
    r = build_chain(tl(corner(t=0), ev_(t=2, type="Shot", team=10, shot_outcome="Goal", out=True, id="g")), 0, CAP, RS)
    assert (r.end_reason, r.goal, r.goal_event_id, r.shot_count) == ("goal", True, "g", 1)

def test_own_goal_for_counts_once():
    r = build_chain(tl(corner(t=0), ev_(t=2, type="Own Goal Against", team=20),
                       ev_(t=2, type="Own Goal For", team=10, id="og")), 0, CAP, RS)
    assert r.goal is True and r.goal_event_id == "og" and r.shot_count == 0

def test_stoppage_out_included():
    r = build_chain(tl(corner(t=0), ev_(t=3, type="Clearance", team=20, out=True, id="x")), 0, CAP, RS)
    assert r.end_reason == "stoppage" and r.last_included_event_id == "x" and r.opponent_action_count == 1

def test_foul_with_advantage_continues():
    r = build_chain(tl(corner(t=0), ev_(t=2, type="Foul Committed", team=20, foul_advantage=True),
                       ev_(t=3, type="Shot", team=10, shot_outcome="Saved")), 0, CAP, RS)
    assert r.shot_count == 1

def test_penalty_flagged_not_counted():
    r = build_chain(tl(corner(t=0), ev_(t=2, type="Foul Committed", team=20,
                                         details={"foul_committed": {"penalty": True}}),
                       ev_(t=60, type="Shot", team=10, shot_type="Penalty", shot_outcome="Goal")), 0, CAP, RS)
    assert r.penalty_awarded is True and r.goal is False and r.end_reason == "stoppage"

def test_timeline_end_incomplete():
    r = build_chain(tl(corner(t=0), ev_(t=2, type="Pass", team=10)), 0, CAP, RS)
    assert r.end_reason == "timeline_end" and r.outcome_status == "incomplete"

def test_null_possession_incomplete():
    r = build_chain(tl(corner(t=0), ev_(t=2, type="Pass", team=10, poss=None), ev_(t=3, type="Half End")), 0, CAP, RS)
    assert r.outcome_status == "incomplete"

def test_defender_shot_not_counted():
    r = build_chain(tl(corner(t=0), ev_(t=2, type="Shot", team=20, shot_outcome="Off T"),
                       ev_(t=3, type="Half End")), 0, CAP, RS)
    assert r.shot_count == 0


# --- Rulings and extra coverage -----------------------------------------------------------


def test_chain_result_has_the_outcome_fields_of_the_spec():
    assert [f.name for f in dataclasses.fields(ChainResult)] == [
        "last_included_event_id", "included_event_ids", "n_events", "sequence_duration_seconds",
        "end_reason", "restart_type", "restart_team", "shot_count", "first_shot_event_id", "goal",
        "goal_event_id", "lost_possession", "penalty_awarded", "opponent_action_count",
        "outcome_status",
    ]


def test_result_values_are_plain_python_types():
    ev = tl(corner(t=0), ev_(t=2, type="Shot", team=10, shot_outcome="Goal", id="g"))
    r = build_chain(ev, 0, CAP, RS)
    assert type(r.goal) is bool and type(r.lost_possession) is bool and type(r.penalty_awarded) is bool
    assert type(r.n_events) is int and type(r.shot_count) is int and type(r.opponent_action_count) is int
    assert type(r.sequence_duration_seconds) is float
    assert all(type(i) is str for i in r.included_event_ids) and type(r.last_included_event_id) is str


def test_parse_timestamp():
    assert parse_timestamp("00:00:00.000") == 0.0
    assert parse_timestamp("00:12:03.250") == pytest.approx(723.25)
    assert parse_timestamp("01:00:00.000") == 3600.0


def test_corner_alone_has_no_included_events():
    r = build_chain(tl(corner(t=0, id="c1")), 0, CAP, RS)
    assert (r.last_included_event_id, r.included_event_ids, r.n_events) == ("c1", [], 0)
    assert (r.sequence_duration_seconds, r.end_reason, r.outcome_status) == (0.0, "timeline_end", "incomplete")


def test_included_events_exclude_the_corner_and_measure_the_duration():
    ev = tl(corner(t=100, id="c1"), ev_(t=102, type="Pass", id="a"), ev_(t=104.5, type="Clearance", team=20, id="b"),
            ev_(t=106, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.included_event_ids, r.n_events, r.last_included_event_id) == (["a", "b"], 2, "b")
    assert r.sequence_duration_seconds == pytest.approx(4.5) and r.opponent_action_count == 1


def test_time_cap_is_strictly_greater():
    ev = tl(corner(t=0), ev_(t=15, type="Pass"), ev_(t=15.001, type="Pass"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.n_events, r.sequence_duration_seconds) == ("time_cap", 1, 15.0)


def test_time_cap_ends_with_no_restart_info():
    r = build_chain(tl(corner(t=0), ev_(t=16, type="Pass")), 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.restart_team) == ("time_cap", None, None)


def test_restart_is_checked_before_the_time_cap():
    r = build_chain(tl(corner(t=0), ev_(t=16, type="Pass", pass_type="Throw-in")), 0, CAP, RS)
    assert (r.end_reason, r.restart_type) == ("restart", "Throw-in")


def test_negative_elapsed_time_is_zero():
    ev = tl(corner(t=10), ev_(t=8, type="Pass"), ev_(t=9, type="Half End"))
    r = build_chain(ev, 0, 0, RS)  # a zero cap still keeps a step backwards
    assert (r.n_events, r.sequence_duration_seconds, r.end_reason) == (1, 0.0, "period_end")
    later = tl(corner(t=10), ev_(t=8, type="Pass"), ev_(t=12, type="Pass"), ev_(t=13, type="Half End"))
    assert build_chain(later, 0, CAP, RS).sequence_duration_seconds == pytest.approx(2.0)


def test_null_timestamp_is_incomplete_and_skips_the_cap():
    ev = tl(corner(t=0), ev_(t=None, type="Pass"), ev_(t=3, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.n_events, r.end_reason, r.outcome_status) == (1, "period_end", "incomplete")


def test_null_last_timestamp_keeps_the_duration_null():
    # the duration is the last included event's time; when the source gave none it stays null
    ev = tl(corner(t=0), ev_(t=2, type="Pass"), ev_(t=None, type="Pass"), ev_(t=5, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.n_events, r.sequence_duration_seconds, r.outcome_status) == (2, None, "incomplete")
    only = build_chain(tl(corner(t=0), ev_(t=None, type="Pass"), ev_(t=3, type="Half End")), 0, CAP, RS)
    assert (only.n_events, only.sequence_duration_seconds) == (1, None)
    no_corner_time = build_chain(tl(corner(t=None), ev_(t=2, type="Pass"), ev_(t=3, type="Half End")), 0, CAP, RS)
    assert (no_corner_time.n_events, no_corner_time.sequence_duration_seconds) == (1, None)


def test_a_corner_with_no_timestamp_cannot_be_capped_so_it_is_incomplete_with_no_duration():
    # no event is included, so nothing else marks the chain: the corner's own null time must,
    # and the duration is unknown (null), not the 0.0 of a corner whose time is known
    endings = [
        ev_(t=3, type="Half End"),  # period_end
        ev_(t=4, type="Pass", pass_type="Goal Kick", team=20, poss=6, poss_team=20),  # restart
        ev_(t=4, type="Ball Receipt*", team=20, poss=6, poss_team=20),  # possession_change
        ev_(t=4, type="Pass", team=20, poss=6, poss_team=20),  # defending_control
        corner(t=5, id="again"),  # new_corner
    ]
    for ending in endings:
        r = build_chain(tl(corner(t=None), ending), 0, CAP, RS)
        assert r.n_events == 0 and r.end_reason != "timeline_end"
        assert (r.outcome_status, r.sequence_duration_seconds) == ("incomplete", None)
        known = build_chain(tl(corner(t=0), ending), 0, CAP, RS)  # the same chain with a time
        assert (known.outcome_status, known.sequence_duration_seconds) == ("complete", 0.0)


def test_a_known_last_timestamp_after_a_null_one_is_measured():
    ev = tl(corner(t=0), ev_(t=None, type="Pass"), ev_(t=4, type="Pass"), ev_(t=5, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.n_events, r.sequence_duration_seconds, r.outcome_status) == (2, 4.0, "incomplete")


def test_a_corner_with_no_team_or_period_is_incomplete():
    # nothing here was invented: the chain is still built, but it is not called complete
    no_team = tl(corner(t=0, team=None), ev_(t=2, type="Pass", team=20), ev_(t=3, type="Half End"))
    r = build_chain(no_team, 0, CAP, RS)
    assert (r.end_reason, r.n_events, r.outcome_status) == ("period_end", 1, "incomplete")
    no_period = tl(corner(t=0, period=None), ev_(t=2, type="Pass", period=None), ev_(t=3, type="Half End", period=None))
    r = build_chain(no_period, 0, CAP, RS)
    assert (r.end_reason, r.n_events, r.outcome_status) == ("period_end", 1, "incomplete")
    next_event_has_a_period = tl(corner(t=0, period=None), ev_(t=2, type="Pass"))
    r = build_chain(next_event_has_a_period, 0, CAP, RS)
    assert (r.end_reason, r.n_events, r.outcome_status) == ("period_end", 0, "incomplete")


def test_a_corner_with_team_period_and_possession_can_still_be_complete():
    ev = tl(corner(t=0), ev_(t=2, type="Pass"), ev_(t=3, type="Half End"))
    assert build_chain(ev, 0, CAP, RS).outcome_status == "complete"


def test_next_period_ends_the_chain():
    ev = tl(corner(t=0), ev_(t=1, type="Pass", period=2))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.n_events, r.restart_type, r.outcome_status) == ("period_end", 0, None, "complete")


def test_stoppage_look_ahead_stops_at_the_period_end():
    out = ev_(t=3, type="Clearance", team=20, out=True)
    next_period = tl(corner(t=0), out, ev_(t=1, type="Pass", pass_type="Goal Kick", team=20, period=2))
    half_end = tl(corner(t=0), out, ev_(t=4, type="Half End"), ev_(t=5, type="Pass", pass_type="Goal Kick", team=20))
    for ev in (next_period, half_end):
        r = build_chain(ev, 0, CAP, RS)
        assert (r.end_reason, r.restart_type, r.restart_team) == ("stoppage", None, None)


def test_stoppage_look_ahead_skips_other_events_and_has_no_cap():
    ev = tl(corner(t=0), ev_(t=3, type="Shot", shot_outcome="Off T"), ev_(t=4, type="Goal Keeper", team=20, out=True),
            ev_(t=30, type="Ball Out", team=20), ev_(t=50, type="Pass", pass_type="Throw-in", team=10, poss=6))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.restart_team) == ("stoppage", "Throw-in", "attacking")


def test_stoppage_after_foul_offside_and_advantage_flag():
    for kind, adv in [("Foul Committed", False), ("Foul Committed", None), ("Offside", None)]:
        r = build_chain(tl(corner(t=0), ev_(t=2, type=kind, team=20, foul_advantage=adv, id="x")), 0, CAP, RS)
        assert (r.end_reason, r.last_included_event_id) == ("stoppage", "x"), (kind, adv)


def test_goal_by_the_defending_team_does_not_end_the_chain():
    ev = tl(corner(t=0), ev_(t=2, type="Shot", team=20, shot_outcome="Goal"), ev_(t=3, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.goal, r.goal_event_id, r.shot_count, r.end_reason) == (False, None, 0, "period_end")


def test_shots_are_counted_and_the_first_is_named():
    ev = tl(corner(t=0), ev_(t=2, type="Shot", shot_outcome="Blocked", id="s1"), ev_(t=3, type="Clearance", team=20),
            ev_(t=4, type="Shot", shot_outcome="Saved", id="s2"), ev_(t=5, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.shot_count, r.first_shot_event_id, r.goal, r.goal_event_id) == (2, "s1", False, None)
    assert build_chain(tl(corner(t=0), ev_(t=2, type="Half End")), 0, CAP, RS).first_shot_event_id is None


def test_a_corner_shot_is_a_restart_not_a_shot_of_the_chain():
    # G7 (2026-12-02): like a free-kick shot, a corner taken straight at goal restarts play, so it
    # belongs to the new corner; before G7 it counted as a shot of the chain (none does in the corpus)
    ev = tl(corner(t=0), ev_(t=2, type="Shot", shot_type="Corner", shot_outcome="Off T"), ev_(t=3, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.shot_count) == ("restart", "Corner", 0)


def test_older_possession_id_is_still_a_change():
    ev = tl(corner(t=0, poss=5), ev_(t=2, type="Ball Receipt*", team=20, poss=3, poss_team=20))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.n_events, r.lost_possession) == ("possession_change", 0, True)


def test_ball_receipt_with_an_older_id_after_a_ball_drop():
    # real data: a Ball Receipt* right after a Referee Ball-Drop can carry an older possession_id
    ev = tl(corner(t=0, poss=5), ev_(t=9, type="Referee Ball-Drop", team=20, poss=6, poss_team=20),
            ev_(t=9, type="Ball Receipt*", team=20, poss=4, poss_team=20))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.n_events) == ("restart", "Referee Ball-Drop", 0)


def test_null_possession_event_is_included_not_a_change():
    ev = tl(corner(t=0), ev_(t=2, type="Clearance", team=20, poss=None, poss_team=None), ev_(t=3, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.n_events, r.lost_possession, r.outcome_status) == ("period_end", 1, False, "incomplete")


def test_corner_without_possession_id_skips_the_possession_check():
    ev = tl(corner(t=0, poss=None), ev_(t=2, type="Pass", team=10, poss=7), ev_(t=3, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.n_events, r.outcome_status) == ("period_end", 1, "incomplete")


def test_lost_possession_needs_the_defending_team():
    ev = tl(corner(t=0), ev_(t=2, type="Ball Receipt*", team=20, poss=6, poss_team=None))
    assert build_chain(ev, 0, CAP, RS).lost_possession is False


def test_unknown_team_is_neither_an_opponent_nor_a_restart_side():
    ev = tl(corner(t=0), ev_(t=2, type="Pass", team=None), ev_(t=3, type="Pass", pass_type="Throw-in", team=None, poss=6))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.opponent_action_count, r.end_reason, r.restart_type, r.restart_team) == (0, "restart", "Throw-in", None)


def test_penalty_lookup_by_side_and_guards():
    def run(*events):
        return build_chain(tl(corner(t=0), *events, ev_(t=9, type="Half End")), 0, CAP, RS).penalty_awarded

    won = ev_(t=2, type="Foul Won", team=10, details={"foul_won": {"penalty": True}})
    assert run(won) is True
    assert run(ev_(t=2, type="Foul Won", team=20, details={"foul_won": {"penalty": True}})) is False
    assert run(ev_(t=2, type="Foul Committed", team=10, details={"foul_committed": {"penalty": True}})) is False
    assert run(ev_(t=2, type="Foul Committed", team=20, details={"foul_committed": {"penalty": False}})) is False
    assert run(ev_(t=2, type="Foul Committed", team=20, details={"foul_committed": {"card": "Yellow"}})) is False
    assert run(ev_(t=2, type="Foul Committed", team=20, details={"other": 1})) is False
    assert run(ev_(t=2, type="Foul Committed", team=20, details={"foul_committed": None})) is False
    assert run(ev_(t=2, type="Foul Committed", team=20)) is False  # details null


def test_penalty_after_the_chain_ended_is_not_flagged():
    ev = tl(corner(t=0), ev_(t=2, type="Pass", team=20, poss=6, poss_team=20),
            ev_(t=3, type="Foul Committed", team=20, poss=6, details={"foul_committed": {"penalty": True}}))
    assert build_chain(ev, 0, CAP, RS).penalty_awarded is False


def test_walk_starts_at_corner_pos_and_leaves_the_frame_alone():
    ev = tl(ev_(t=0, type="Pass", team=20, poss=4, poss_team=20), ev_(t=1, type="Half End"),
            corner(t=100, id="c1"), ev_(t=102, type="Pass", id="a"), ev_(t=103, type="Half End"))
    before = ev.copy()
    r = build_chain(ev, 2, CAP, RS)
    assert (r.included_event_ids, r.end_reason, r.last_included_event_id) == (["a"], "period_end", "a")
    assert ev.equals(before) and list(ev.index) == list(before.index)


def test_corner_pos_out_of_range():
    ev = tl(corner(t=0))
    for pos in (1, -1):
        with pytest.raises(IndexError):
            build_chain(ev, pos, CAP, RS)


def test_restarts_match_names_the_restart_type():
    ev = tl(ev_(t=0, type="Pass", pass_type="Throw-in"), ev_(t=0, type="Pass", pass_type="Free Kick"),
            ev_(t=0, type="Shot", shot_type="Free Kick"), ev_(t=0, type="Shot", shot_type="Penalty"),
            ev_(t=0, type="Referee Ball-Drop"), ev_(t=0, type="Pass", pass_type="Corner"),
            ev_(t=0, type="Pass", pass_type="Penalty"), ev_(t=0, type="Shot", shot_type="Throw-in"),
            ev_(t=0, type="Shot", shot_type="Open Play"), ev_(t=0, type="Pass"), ev_(t=0, type="Throw-in"))
    assert [RS.match(row) for _, row in ev.iterrows()] == [
        "Throw-in", "Free Kick", "Free Kick", "Penalty", "Referee Ball-Drop", None, None, None, None, None, None,
    ]


def test_restarts_from_config_reads_the_three_params(cfg):
    assert Restarts.from_config(cfg) == RS
    params = {**cfg.params,
              "restart_pass_types": Param(["Kick Off"], "locked", ""),
              "restart_shot_types": Param(["Penalty"], "locked", ""),
              "restart_event_types": Param(["Referee Ball-Drop", "Half Start"], "locked", "")}
    r = Restarts.from_config(dataclasses.replace(cfg, params=params))
    assert (r.pass_types, r.shot_types, r.event_types) == (["Kick Off"], ["Penalty"], ["Referee Ball-Drop", "Half Start"])
    ev = tl(ev_(t=0, type="Pass", pass_type="Throw-in"), ev_(t=0, type="Pass", pass_type="Kick Off"),
            ev_(t=0, type="Shot", shot_type="Free Kick"), ev_(t=0, type="Half Start"))
    assert [r.match(row) for _, row in ev.iterrows()] == [None, "Kick Off", None, "Half Start"]


def test_a_corner_taken_as_a_shot_is_a_restart(cfg):
    # G7 (2026-12-02): StatsBomb records a corner taken straight at goal as a Shot with shot_type
    # Corner and no Corner pass; two corners in the corpus restart this way after a stoppage.
    rs = Restarts.from_config(cfg)
    after_stoppage = tl(corner(t=0, poss=5), ev_(t=3, type="Clearance", team=20, poss=5, out=True),
                        ev_(t=40, type="Shot", shot_type="Corner", shot_outcome="Goal", team=10, poss=6, poss_team=10),
                        ev_(t=90, type="Pass", pass_type="Kick Off", team=20, poss=7, poss_team=20))
    r = build_chain(after_stoppage, 0, CAP, rs)
    assert (r.end_reason, r.restart_type, r.restart_team, r.goal) == ("stoppage", "Corner", "attacking", False)


def test_new_corner_restart_side_is_the_side_of_the_next_corner_taker():
    again = tl(corner(t=0), ev_(t=3, type="Clearance", team=20), corner(t=30, id="c2", team=20, poss=6, poss_team=20))
    r = build_chain(again, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.restart_team) == ("new_corner", "Corner", "defending")
    same = tl(corner(t=0), ev_(t=3, type="Clearance", team=20), corner(t=30, id="c2", team=10, poss=6))
    assert build_chain(same, 0, CAP, RS).restart_team == "attacking"
    unknown = tl(corner(t=0), corner(t=30, id="c2", team=None, poss=6))
    r = build_chain(unknown, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.restart_team) == ("new_corner", "Corner", None)


# --- R1: the defence takes control while the possession_id stays the corner's ---------------------

# The defending team's controlled actions (R1, team decision 2026-11-30 after G3), each by team 20
# inside the corner's possession (possession_id 5, possession team 10).
CONTROLLED = {
    "recovery": ev_(t=4, type="Ball Recovery", team=20, id="x"),
    "recovery, other details": ev_(t=4, type="Ball Recovery", team=20, id="x", details={"under_pressure": True}),
    "recovery, failure false": ev_(t=4, type="Ball Recovery", team=20, id="x",
                                   details={"ball_recovery": {"recovery_failure": False}}),
    "completed pass": ev_(t=4, type="Pass", team=20, id="x"),
    "completed recovery pass": ev_(t=4, type="Pass", pass_type="Recovery", team=20, id="x"),
    "completed interception pass": ev_(t=4, type="Pass", pass_type="Interception", team=20, id="x"),
    "carry": ev_(t=4, type="Carry", team=20, id="x"),
    "tackle won": ev_(t=4, type="Duel", team=20, id="x",
                      details={"duel": {"type": {"id": 11, "name": "Tackle"}, "outcome": {"id": 4, "name": "Won"}}}),
    "tackle success in play": ev_(t=4, type="Duel", team=20, id="x",
                                  details={"duel": {"type": {"name": "Tackle"}, "outcome": {"name": "Success In Play"}}}),
}

# Defending-team actions that are not control: the chain runs on past them. A keeper who holds the
# ball is among them: the keeper clause of R1 was left out, as it moved lost_possession and restart
# counts on the real data (a held save before an injury stoppage or a half end, then a drop ball).
NOT_CONTROLLED = {
    "keeper collects": ev_(t=4, type="Goal Keeper", team=20, id="x",
                           details={"goalkeeper": {"type": {"name": "Collected"}, "outcome": {"name": "Success"}}}),
    "keeper holds a save": ev_(t=4, type="Goal Keeper", team=20, id="x",
                               details={"goalkeeper": {"type": {"name": "Shot Saved"}, "outcome": {"name": "Success"}}}),
    "clearance": ev_(t=4, type="Clearance", team=20, id="x"),
    "block": ev_(t=4, type="Block", team=20, id="x"),
    "failed recovery": ev_(t=4, type="Ball Recovery", team=20, id="x",
                           details={"ball_recovery": {"recovery_failure": True}}),
    "incomplete pass": ev_(t=4, type="Pass", team=20, pass_outcome="Incomplete", id="x"),
    "incomplete recovery pass": ev_(t=4, type="Pass", pass_type="Recovery", team=20, pass_outcome="Incomplete", id="x"),
    "pass of unknown outcome": ev_(t=4, type="Pass", team=20, pass_outcome="Unknown", id="x"),
    "interception won": ev_(t=4, type="Interception", team=20, id="x", details={"interception": {"outcome": {"name": "Won"}}}),
    "interception success in play": ev_(t=4, type="Interception", team=20, id="x",
                                        details={"interception": {"outcome": {"name": "Success In Play"}}}),
    "interception lost": ev_(t=4, type="Interception", team=20, id="x",
                             details={"interception": {"outcome": {"name": "Lost In Play"}}}),
    "tackle lost": ev_(t=4, type="Duel", team=20, id="x",
                       details={"duel": {"type": {"name": "Tackle"}, "outcome": {"name": "Lost In Play"}}}),
    "aerial duel": ev_(t=4, type="Duel", team=20, id="x", details={"duel": {"type": {"name": "Aerial Lost"}}}),
    "duel without details": ev_(t=4, type="Duel", team=20, id="x"),
    "keeper parry": ev_(t=4, type="Goal Keeper", team=20, id="x",
                        details={"goalkeeper": {"type": {"name": "Shot Saved"}, "outcome": {"name": "In Play Danger"}}}),
    "keeper punch": ev_(t=4, type="Goal Keeper", team=20, id="x",
                        details={"goalkeeper": {"type": {"name": "Punch"}, "outcome": {"name": "In Play Safe"}}}),
    "keeper collects twice": ev_(t=4, type="Goal Keeper", team=20, id="x",
                                 details={"goalkeeper": {"type": {"name": "Collected"}, "outcome": {"name": "Collected Twice"}}}),
    "keeper faces a shot": ev_(t=4, type="Goal Keeper", team=20, id="x",
                               details={"goalkeeper": {"type": {"name": "Shot Faced"}, "outcome": {"name": "No Touch"}}}),
    "keeper without details": ev_(t=4, type="Goal Keeper", team=20, id="x"),
    "pressure": ev_(t=4, type="Pressure", team=20, id="x"),
    "ball receipt": ev_(t=4, type="Ball Receipt*", team=20, id="x"),
}


def with_after(action):
    """A corner, an attacking pass ``a``, ``action``, an attacking saved shot ``s`` and the half end."""
    return tl(corner(t=0, id="c"), ev_(t=2, type="Pass", id="a"), action,
              ev_(t=6, type="Shot", shot_outcome="Saved", id="s"), ev_(t=7, type="Half End"))


@pytest.mark.parametrize("name", list(CONTROLLED))
def test_a_defending_controlled_action_ends_the_chain_before_it(name):
    for cap in (CAP, None):
        r = build_chain(with_after(CONTROLLED[name]), 0, cap, RS)
        assert (r.end_reason, r.lost_possession, r.included_event_ids, r.last_included_event_id) == (
            "defending_control", True, ["a"], "a"), name
        assert (r.shot_count, r.opponent_action_count, r.restart_type, r.restart_team) == (0, 0, None, None)
        assert (r.n_events, r.sequence_duration_seconds, r.goal, r.outcome_status) == (1, 2.0, False, "complete")


@pytest.mark.parametrize("name", list(NOT_CONTROLLED))
def test_a_defending_action_that_is_not_control_leaves_the_chain_running(name):
    r = build_chain(with_after(NOT_CONTROLLED[name]), 0, CAP, RS)
    assert (r.end_reason, r.included_event_ids, r.shot_count, r.lost_possession) == (
        "period_end", ["a", "x", "s"], 1, False), name
    assert r.opponent_action_count == 1


@pytest.mark.parametrize("name", list(CONTROLLED))
def test_the_same_actions_by_the_attacking_team_change_nothing(name):
    mine = {**CONTROLLED[name], "team": 10}
    r = build_chain(with_after(mine), 0, CAP, RS)
    assert (r.end_reason, r.included_event_ids, r.shot_count, r.lost_possession) == (
        "period_end", ["a", "x", "s"], 1, False), name
    assert r.opponent_action_count == 0


@pytest.mark.parametrize("name", list(CONTROLLED))
def test_without_defending_control_a_controlled_action_leaves_the_chain_running(name):
    # option B (2026-12-01): the shot chains run on through the defence's controlled action
    r = build_chain(with_after(CONTROLLED[name]), 0, CAP, RS, defending_control=False)
    assert (r.end_reason, r.included_event_ids, r.shot_count, r.lost_possession) == (
        "period_end", ["a", "x", "s"], 1, False), name
    assert r.opponent_action_count == 1


def test_without_defending_control_a_goal_after_a_brief_defensive_carry_counts():
    # corner, the defence carries the ball inside the corner's possession, the attackers score at 5 s
    ev = tl(corner(t=0, id="c"), ev_(t=2, type="Carry", team=20, id="dc"),
            ev_(t=3, type="Dispossessed", team=20, id="dd"), ev_(t=5, type="Shot", shot_outcome="Goal", id="g"),
            ev_(t=30, type="Pass", pass_type="Kick Off", team=20, poss=6, poss_team=20))
    with_r1 = build_chain(ev, 0, CAP, RS)
    assert (with_r1.end_reason, with_r1.goal, with_r1.shot_count, with_r1.lost_possession) == (
        "defending_control", False, 0, True)
    without = build_chain(ev, 0, CAP, RS, defending_control=False)
    assert (without.end_reason, without.goal, without.shot_count, without.lost_possession) == (
        "goal", True, 1, False)
    assert without.included_event_ids == ["dc", "dd", "g"] and without.goal_event_id == "g"


def test_without_defending_control_a_possession_change_still_ends_the_chain():
    ev = tl(corner(t=0, id="c"), ev_(t=2, type="Pass", id="a"),
            ev_(t=4, type="Pass", team=20, poss=6, poss_team=20, id="p"), ev_(t=6, type="Half End"))
    r = build_chain(ev, 0, CAP, RS, defending_control=False)
    assert (r.end_reason, r.included_event_ids, r.lost_possession) == ("possession_change", ["a"], True)


def test_a_dispossessed_and_won_tackle_pair_ends_at_the_dispossessed():
    # StatsBomb logs the attacker's Dispossessed first, the defender's won tackle at the same moment
    tackle = {"duel": {"type": {"name": "Tackle"}, "outcome": {"name": "Won"}}}
    ev = tl(corner(t=0, id="c"), ev_(t=2, type="Pass", id="a"), ev_(t=3, type="Dispossessed", id="d"),
            ev_(t=3, type="Duel", team=20, details=tackle, id="tk"), ev_(t=4, type="Carry", team=20, id="cr"),
            ev_(t=5, type="Pass", team=20, poss=6, poss_team=20, id="p"))
    for cap in (CAP, None):
        r = build_chain(ev, 0, cap, RS)
        assert (r.end_reason, r.last_included_event_id, r.included_event_ids) == ("defending_control", "d", ["a", "d"])
        assert (r.lost_possession, r.opponent_action_count) == (True, 0)


def test_only_the_first_controlled_action_counts_and_earlier_defending_touches_stay():
    ev = tl(corner(t=0, id="c"), ev_(t=1, type="Clearance", team=20, id="clr"), ev_(t=2, type="Shot", shot_outcome="Blocked", id="s"),
            ev_(t=3, type="Block", team=20, id="b"), ev_(t=4, type="Ball Recovery", team=20, id="x"),
            ev_(t=5, type="Pass", team=20, id="y"), ev_(t=6, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.included_event_ids, r.shot_count, r.first_shot_event_id) == (
        "defending_control", ["clr", "s", "b"], 1, "s")
    assert (r.lost_possession, r.opponent_action_count) == (True, 2)


def test_defending_control_comes_after_the_restart_and_new_corner_checks():
    restart = tl(corner(t=0), ev_(t=4, type="Pass", pass_type="Free Kick", team=20, poss=6, poss_team=20))
    r = build_chain(restart, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.restart_team, r.lost_possession) == ("restart", "Free Kick", "defending", False)
    again = tl(corner(t=0), corner(t=4, team=20, poss=6, poss_team=20, id="c2"))
    r = build_chain(again, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.restart_team, r.lost_possession) == ("new_corner", "Corner", "defending", False)
    half = tl(corner(t=0), ev_(t=4, type="Carry", team=20, period=2))
    assert build_chain(half, 0, CAP, RS).end_reason == "period_end"


def test_defending_control_comes_before_the_possession_and_cap_checks():
    # the R1 check sits where the spec puts it: before the possession_id check and the time cap
    new_possession = tl(corner(t=0), ev_(t=4, type="Pass", team=20, poss=6, poss_team=20, id="p"))
    r = build_chain(new_possession, 0, CAP, RS)
    assert (r.end_reason, r.lost_possession, r.n_events) == ("defending_control", True, 0)
    late = tl(corner(t=0), ev_(t=10, type="Pass", id="a"), ev_(t=20, type="Ball Recovery", team=20, id="x"))
    for cap in (CAP, None):
        r = build_chain(late, 0, cap, RS)
        assert (r.end_reason, r.lost_possession, r.included_event_ids) == ("defending_control", True, ["a"])
    late_other = tl(corner(t=0), ev_(t=10, type="Pass", id="a"), ev_(t=20, type="Clearance", team=20, id="x"))
    assert build_chain(late_other, 0, CAP, RS).end_reason == "time_cap"


def test_defending_control_needs_both_teams_known():
    no_team = tl(corner(t=0), ev_(t=2, type="Carry", team=None, id="x"), ev_(t=3, type="Half End"))
    r = build_chain(no_team, 0, CAP, RS)
    assert (r.end_reason, r.included_event_ids, r.lost_possession) == ("period_end", ["x"], False)
    no_corner_team = tl(corner(t=0, team=None), ev_(t=2, type="Carry", team=20, id="x"), ev_(t=3, type="Half End"))
    r = build_chain(no_corner_team, 0, CAP, RS)
    assert (r.end_reason, r.included_event_ids, r.lost_possession) == ("period_end", ["x"], False)


def test_every_end_reason_has_its_own_figure_colour():
    assert "defending_control" in END_REASONS and len(set(END_REASONS)) == len(END_REASONS) == 9
    assert set(END_REASON_COLOURS) == set(END_REASONS)
    assert len(set(END_REASON_COLOURS.values())) == len(END_REASON_COLOURS)


def test_defending_control_with_a_null_possession_id_still_ends_the_chain():
    ev = tl(corner(t=0), ev_(t=2, type="Carry", team=20, poss=None, poss_team=None, id="x"), ev_(t=3, type="Half End"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.n_events, r.lost_possession, r.outcome_status) == ("defending_control", 0, True, "complete")


# --- a pass with outcome Out or Pass Offside is a stoppage ---------------------------------


@pytest.mark.parametrize("outcome,restart", [("Out", "Throw-in"), ("Pass Offside", "Free Kick")])
def test_a_pass_out_or_offside_ends_the_chain_after_itself_as_a_stoppage(outcome, restart):
    # StatsBomb sets no out flag on such a pass; the receipt and admin events logged after it are
    # not play, and the restart that follows is recorded as for any stoppage
    ev = tl(corner(t=0, id="c"), ev_(t=2, type="Pass", id="a"), ev_(t=5, type="Pass", pass_outcome=outcome, id="p"),
            ev_(t=6, type="Ball Receipt*", id="rec"), ev_(t=40, type="Substitution", team=20, id="sub"),
            ev_(t=50, type="Pass", pass_type=restart, team=20, poss=6, poss_team=20, id="r"))
    for cap in (CAP, None):
        r = build_chain(ev, 0, cap, RS)
        assert (r.end_reason, r.included_event_ids, r.last_included_event_id) == ("stoppage", ["a", "p"], "p"), cap
        assert (r.restart_type, r.restart_team, r.lost_possession) == (restart, "defending", False)
        assert (r.sequence_duration_seconds, r.outcome_status) == (5.0, "complete")


def test_a_defending_pass_out_is_a_stoppage_not_control():
    ev = tl(corner(t=0), ev_(t=3, type="Pass", team=20, pass_outcome="Out", id="p"),
            ev_(t=4, type="Ball Recovery", team=20, id="x"),
            ev_(t=20, type="Pass", pass_type="Throw-in", team=10, poss=6, poss_team=10))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.included_event_ids, r.lost_possession) == ("stoppage", ["p"], False)
    assert (r.restart_type, r.restart_team, r.opponent_action_count) == ("Throw-in", "attacking", 1)


def test_a_stoppage_pass_before_a_new_corner_records_the_corner():
    ev = tl(corner(t=0), ev_(t=3, type="Pass", pass_outcome="Out", id="p"), corner(t=30, poss=6, id="c2"))
    r = build_chain(ev, 0, CAP, RS)
    assert (r.end_reason, r.restart_type, r.restart_team) == ("stoppage", "Corner", "attacking")


def test_other_pass_outcomes_are_not_a_stoppage():
    for outcome in ("Incomplete", "Unknown"):
        ev = tl(corner(t=0), ev_(t=2, type="Pass", pass_outcome=outcome, id="p"),
                ev_(t=3, type="Shot", shot_outcome="Saved", id="s"), ev_(t=4, type="Half End"))
        r = build_chain(ev, 0, CAP, RS)
        assert (r.end_reason, r.included_event_ids, r.shot_count) == ("period_end", ["p", "s"], 1), outcome


def test_a_stoppage_pass_past_the_cap_is_cut_by_the_cap():
    ev = tl(corner(t=0), ev_(t=10, type="Pass", id="a"), ev_(t=16, type="Pass", pass_outcome="Out", id="p"),
            ev_(t=30, type="Pass", pass_type="Throw-in", team=20, poss=6, poss_team=20))
    capped = build_chain(ev, 0, CAP, RS)
    assert (capped.end_reason, capped.restart_type, capped.included_event_ids) == ("time_cap", None, ["a"])
    r = build_chain(ev, 0, None, RS)
    assert (r.end_reason, r.last_included_event_id, r.restart_type) == ("stoppage", "p", "Throw-in")
