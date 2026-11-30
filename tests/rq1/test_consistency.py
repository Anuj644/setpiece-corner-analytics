"""Delivery-consistency permutation test (Task 36, extension a)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from setpiece.io import read_table
from setpiece.rq1.consistency import (
    CONSISTENCY_COLUMNS,
    benjamini_hochberg,
    chi2_stat,
    permutation_test,
    run_consistency,
)
from setpiece.stages.rq1 import run_rq1


def _corners(match_id, technique):
    return pd.DataFrame({"match_id": match_id, "technique": technique})


def test_identical_matches_high_p():
    df = _corners(np.repeat(range(10), 6), ["Inswinging", "Outswinging"] * 30)
    _, p = permutation_test(df, "technique", 500, seed=1)
    assert p > 0.5


def test_divergent_matches_low_p():
    df = _corners(np.repeat(range(10), 6), ["Inswinging"] * 30 + ["Outswinging"] * 30)
    _, p = permutation_test(df, "technique", 500, seed=1)
    assert p < 0.01


def test_same_seed_same_result():
    df = _corners(np.repeat(range(6), 4), ["a", "b", "a", "a"] * 6)
    assert permutation_test(df, "technique", 200, seed=3) == permutation_test(df, "technique", 200, seed=3)


def test_single_category_has_no_test():
    df = _corners(np.repeat(range(4), 3), ["a"] * 12)
    stat, p = permutation_test(df, "technique", 50, seed=1)
    assert np.isnan(stat) and np.isnan(p)


def test_chi2_known_value_and_zero_column_dropped():
    table = np.array([[10, 0, 0], [0, 10, 0]])
    assert chi2_stat(table) == pytest.approx(20.0)
    assert chi2_stat(np.array([[10, 0], [0, 10]])) == pytest.approx(20.0)


def test_bh_known_values():
    assert benjamini_hochberg([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])


def test_bh_keeps_nan_and_caps_at_one():
    out = benjamini_hochberg([0.9, np.nan, 0.8])
    assert np.isnan(out[1])
    assert out[0] <= 1.0 and out[2] <= 1.0


def test_run_consistency_filters_by_min_matches(cfg_tmp_with_events):
    cfg = cfg_tmp_with_events
    run_rq1(cfg)
    rq1 = read_table("derived/rq1_corners", cfg)
    samples = read_table("derived/team_samples", cfg)
    # the fixture has 3 matches per team: below consistency_min_matches (10)
    assert run_consistency(rq1, samples, cfg).empty
    param = dataclasses.replace(cfg.params["consistency_min_matches"], value=3)
    low = dataclasses.replace(cfg, params={**cfg.params, "consistency_min_matches": param})
    out = run_consistency(rq1, samples, low)
    assert list(out.columns) == CONSISTENCY_COLUMNS
    assert set(out["attribute"]) == {"technique", "coarse_zone"}
    assert len(out) == 4  # 2 teams x 2 attributes


def test_stage_writes_consistency_only_when_asked(cfg_tmp_with_events):
    cfg = cfg_tmp_with_events
    run_rq1(cfg)
    assert not (cfg.processed_dir / "derived" / "rq1_consistency.parquet").exists()
    counts = run_rq1(cfg, with_consistency=True)
    assert counts["consistency_rows"] == 0  # 3 matches per team, below the minimum of 10
    out = read_table("derived/rq1_consistency", cfg)
    assert list(out.columns) == CONSISTENCY_COLUMNS


def test_cli_flag_is_parsed():
    from setpiece.cli import build_parser

    assert build_parser().parse_args(["rq1", "--with-consistency"]).with_consistency is True
    assert build_parser().parse_args(["rq1"]).with_consistency is False
