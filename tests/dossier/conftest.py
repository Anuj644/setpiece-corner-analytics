import pandas as pd
import pytest

from setpiece.io import write_table
from setpiece.rq3.features import FEATURES

LEV = (9, 281, 904)
PL = (2, 27, 1)


@pytest.fixture
def ctx_cfg(cfg_tmp):
    teams = pd.DataFrame(
        [LEV, PL, (9, 281, 905)], columns=["competition_id", "season_id", "team_id"]
    ).assign(team_name=["LEV & Co.", "PL team", "Other team"])
    corners = teams.assign(
        match_id=[1, 2, 1],
        event_id=["lev", "pl", "other"],
        match_date="2024-01-10",
        corner_side="left",
    )
    spatial = corners.iloc[[0, 2]].assign(zone_eligible=True, **dict.fromkeys(FEATURES, 1))
    samples = teams.assign(matches_in_sample=[4, 5, 4], sample_label="sample")
    summary = teams.assign(
        measure="shots_per_corner",
        numerator=[1, 0, 0],
        denominator=[1, 0, 1],
        value=[1.0, float("nan"), 0.0],
        n_incomplete=[0, 1, 0],
        n_matches=[1, 0, 1],
        ci_lo=float("nan"),
        ci_hi=float("nan"),
    )
    tables = {
        "team_samples": samples,
        "rq1_corners": corners,
        "rq1_summary": teams.assign(
            attribute="coarse_zone",
            category="near",
            n=1,
            denominator=1,
            pct=100,
            ci_lo=40.25,
            ci_hi=100,
        ),
        "rq2_outcomes": corners.assign(outcome_status=["complete", "incomplete", "complete"]),
        "rq2_summary": summary,
        "rq2_sensitivity": teams.assign(measure="shots_per_corner", denominator=1, sensitive=False),
        "rq2_end_reasons": teams.assign(
            end_reason="goal", n=1, n_corners=1, share=1.0, ci_lo=0.4025, ci_hi=1.0
        ),
        "rq2_by_delivery": summary.iloc[:1]
        .drop(columns="team_id")
        .assign(attribute="height", category="high"),
        "rq3_funnel": teams.assign(
            corners=1,
            matched=[1, 0, 1],
            screened=[1, 0, 1],
            zone_eligible=[1, 0, 1],
            excluded=[0, 1, 0],
            ground_all=0,
            ground_eligible=0,
        ),
        "rq3_features": spatial,
        "rq3_labels": spatial[["competition_id", "season_id", "match_id", "event_id"]].assign(
            label=0
        ),
        "rq3_centroids": pd.DataFrame(
            [{"label": 0, "supported": True, **dict.fromkeys(FEATURES, 1)}]
        ),
        "rq3_team_shares": teams.iloc[[0, 2]].assign(cluster="0", n=1, denominator=1, share=1.0),
        "forecast_team": teams.iloc[[0]].assign(
            supported=True, n_test_corners=20, p_left=0.4, p_right=0.5
        ),
        "forecast_results": teams.iloc[[0]].assign(
            method="league_side", chosen=True, as_of_date="2024-01-01", brier=0.23
        ),
    }
    raw = spatial[["competition_id", "season_id", "match_id", "event_id"]].assign(
        visible_area=[[100, 25, 120, 25, 120, 55, 100, 55]] * 2,
        players=[[{"x": 117.0, "y": 37.0, "teammate": True, "actor": False, "keeper": False}]] * 2,
    )
    for name, frame in tables.items():
        write_table(frame, f"derived/{name}", cfg_tmp, None)
    write_table(raw, "corner_360", cfg_tmp, None)
    return cfg_tmp
