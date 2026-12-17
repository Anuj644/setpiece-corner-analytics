import pytest

from setpiece.io import read_table
from setpiece.rq2.chains import build_rq2_outcomes, restarts_from
from setpiece.rq2.diagnostics import opponent_action_within


@pytest.mark.data
def test_audit_opponent_action_844(cfg):
    ev = read_table("events", cfg, [(9, 281), (11, 90), (7, 235)])
    assert int(opponent_action_within(ev, 15).sum()) == 844

@pytest.mark.data
@pytest.mark.parametrize("cap,shots,goals", [(10, 306, 29), (15, 343, 34), (20, 365, 37), (None, 414, 45)])
def test_audit_slice_shot_totals_by_cap(cfg, cap, shots, goals):
    # measured 2026-11-10 by local_docs/verification/2026-11-10/verify2.py, which implements spec §8.1 as amended;
    # the shot chain the rq2 stage reports (option B, 2026-12-01: R1 does not end it) still gives them
    ev = read_table("events", cfg, [(9, 281), (11, 90), (7, 235)])
    out = build_rq2_outcomes(ev, cap, restarts_from(cfg), cfg.p("defending_control_ends_shot_chain"))
    assert (int(out.shot_count.sum()), int(out.goal.sum())) == (shots, goals)
    assert (out.outcome_status == "complete").all()

@pytest.mark.data
def test_audit_slice_end_reasons_at_15s(cfg):
    ev = read_table("events", cfg, [(9, 281), (11, 90), (7, 235)])
    out = build_rq2_outcomes(ev, 15, restarts_from(cfg), cfg.p("defending_control_ends_shot_chain"))
    # Re-pinned 2026-12-01 after PR #19: a pass with outcome Out or Pass Offside is a stoppage
    # (2026-11-10: time_cap 295, stoppage 206, restart 154, period_end 12; 124 defending goal kicks).
    assert out.end_reason.value_counts().to_dict() == {
        "time_cap": 283, "stoppage": 260, "possession_change": 242, "restart": 113,
        "goal": 34, "new_corner": 22, "period_end": 11}
    assert int(out.lost_possession.sum()) == 239
    r = out[out.end_reason == "restart"]
    assert int(((r.restart_type == "Goal Kick") & (r.restart_team == "defending")).sum()) == 103

@pytest.mark.data
def test_audit_slice_possession_chain_with_r1(cfg):
    # the chain rq2_outcomes takes lost_possession from: no cap, R1 on (measured 2026-12-01; it equals
    # the main table of the rerun before option B, corner by corner)
    ev = read_table("events", cfg, [(9, 281), (11, 90), (7, 235)])
    out = build_rq2_outcomes(ev, cfg.p("possession_cap_seconds"), restarts_from(cfg), defending_control=True)
    assert int(out.lost_possession.sum()) == 434
    assert int((out.end_reason == "defending_control").sum()) == 330
