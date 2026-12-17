"""Short-corner cutoff sensitivity table (G2 follow-up)."""

import dataclasses

import pandas as pd
import pytest

from setpiece.coverage import team_sample_table
from setpiece.io import read_table
from setpiece.rq1.corners import build_rq1_corners
from setpiece.rq1.summaries import (
    SHORT_SENSITIVITY_COLUMNS,
    short_cutoff_sensitivity,
    summarise_rq1,
)
from setpiece.stages.rq1 import run_rq1


def _with(cfg, **values):
    params = dict(cfg.params)
    for name, value in values.items():
        params[name] = dataclasses.replace(params[name], value=value)
    return dataclasses.replace(cfg, params=params)


@pytest.fixture
def setup(cfg_tmp_with_events, stage_events):
    cfg = _with(cfg_tmp_with_events, short_max_length=10, short_max_length_sensitivity=[14, 20])
    rq1 = build_rq1_corners(stage_events, cfg)
    samples = team_sample_table(stage_events, cfg.slices)
    return cfg, rq1, samples


def test_one_row_per_team_and_cutoff(setup):
    cfg, rq1, samples = setup
    out = short_cutoff_sensitivity(rq1, samples, cfg)
    assert list(out.columns) == SHORT_SENSITIVITY_COLUMNS
    assert len(out) == 2 * 3  # 2 teams x (main + 2 variants)
    assert out.groupby("team_id")["short_max_length"].apply(sorted).tolist() == [[10, 14, 20]] * 2
    assert out.loc[out["is_main"], "short_max_length"].unique().tolist() == [10]


def test_counts_follow_the_cutoff(setup):
    cfg, rq1, samples = setup
    out = short_cutoff_sensitivity(rq1, samples, cfg).set_index(["team_id", "short_max_length"])
    # per team and match: ground 6 and 15, one high pass, one without height (unknown)
    assert out.loc[(1, 10), "n_short"] == 3
    assert out.loc[(1, 14), "n_short"] == 3
    assert out.loc[(1, 20), "n_short"] == 6
    assert (out["n_unknown"] == 3).all()
    assert (out["denominator"] == 12).all()
    assert out.loc[(1, 20), "pct"] == pytest.approx(50.0)


def test_main_row_matches_summary(setup):
    cfg, rq1, samples = setup
    out = short_cutoff_sensitivity(rq1, samples, cfg)
    summary = summarise_rq1(rq1, samples, cfg)
    proxy = summary[(summary["attribute"] == "short_corner_proxy") & (summary["category"] == "True")]
    main = out[out["is_main"]].sort_values("team_id")
    assert main["n_short"].tolist() == proxy.sort_values("team_id")["n"].tolist()
    assert main["pct"].tolist() == pytest.approx(proxy.sort_values("team_id")["pct"].tolist())


def test_team_without_corners_has_null_share(setup):
    cfg, rq1, samples = setup
    extra = samples.iloc[[0]].assign(team_id=99, team_name="No Corners")
    out = short_cutoff_sensitivity(rq1, pd.concat([samples, extra], ignore_index=True), cfg)
    none = out[out["team_id"] == 99]
    assert len(none) == 3
    assert (none["denominator"] == 0).all() and none["pct"].isna().all()


def test_stage_writes_sensitivity_table(cfg_tmp_with_events):
    cfg = cfg_tmp_with_events
    run_rq1(cfg)
    out = read_table("derived/rq1_short_sensitivity", cfg)
    assert list(out.columns) == SHORT_SENSITIVITY_COLUMNS
    n_cutoffs = 1 + len(cfg.p("short_max_length_sensitivity"))
    assert len(out) == 2 * n_cutoffs
