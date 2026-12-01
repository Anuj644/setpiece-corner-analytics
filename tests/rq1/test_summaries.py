"""Tests for RQ1 team summaries (Task 14)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from helpers import corner_row, events_df

from setpiece.rq1.corners import RQ1_CORNERS_COLUMNS, build_rq1_corners
from setpiece.rq1.summaries import SUMMARY_COLUMNS, SUMMARY_DTYPES, summarise_rq1
from setpiece.stats import match_bootstrap_ratio


def with_min_matches(cfg, n):
    """``cfg`` with ``bootstrap_min_matches`` set to ``n``."""
    param = cfg.params["bootstrap_min_matches"]
    params = {**cfg.params, "bootstrap_min_matches": dataclasses.replace(param, value=n)}
    return dataclasses.replace(cfg, params=params)


def corners_in_matches(n_matches, cfg):
    """``rq1_corners`` of team 1 (slice 9/281) in matches 1 to ``n_matches``.

    Match ``k`` has ``k`` inswinging corners and one outswinging, so the share of inswingers
    differs from match to match and the matches that are resampled change the interval.
    """
    rows = []
    for k in range(1, n_matches + 1):
        for c, technique in enumerate(["Inswinging"] * k + ["Outswinging"]):
            rows.append(corner_row(event_id=f"m{k}c{c}", match_id=k, technique=technique))
    return build_rq1_corners(events_df(rows), cfg)


def per_match_inswingers(n_matches):
    """The per-match numerator (inswingers) and denominator (corners) of ``corners_in_matches``."""
    num = np.arange(1, n_matches + 1, dtype=float)
    return num, num + 1


def sampled(samples, matches_in_sample):
    """``samples`` with team 1 playing ``matches_in_sample`` matches (teams 2 and 3 keep 3)."""
    return samples.assign(matches_in_sample=pd.array([matches_in_sample, 3, 3], dtype="Int64"))


def team1_inswinging(summary):
    rows = summary[(summary.team_id == 1) & (summary.category == "Inswinging")]
    assert len(rows) == 1
    return rows.iloc[0]


def bootstrap_pct(num, den, cfg):
    lo, hi = match_bootstrap_ratio(num, den, cfg.p("bootstrap_reps"), cfg.seed)
    return lo * 100.0, hi * 100.0


def test_n_matches_follows_denominator_as_a_count_column():
    assert SUMMARY_COLUMNS[SUMMARY_COLUMNS.index("denominator") + 1] == "n_matches"
    assert SUMMARY_DTYPES["n_matches"] == SUMMARY_DTYPES["denominator"] == "Int64"


def test_interval_resamples_every_match_in_the_sample_with_idle_matches_as_zero(samples, cfg):
    """Spec 6.3: the matches of the sample without a corner of the team enter as (0, 0)."""
    s = summarise_rq1(corners_in_matches(5, cfg), sampled(samples, 8), cfg)  # 3 idle matches
    r = team1_inswinging(s)
    num, den = per_match_inswingers(5)
    padded = bootstrap_pct(np.r_[num, np.zeros(3)], np.r_[den, np.zeros(3)], cfg)
    assert (r.ci_lo, r.ci_hi) == padded
    assert padded != bootstrap_pct(num, den, cfg)  # so a summary that skipped them would fail
    assert r.n_matches == 5 and r.denominator == 20 and r.matches_in_sample == 8


def test_a_team_season_without_idle_matches_keeps_the_unpadded_interval(samples, cfg):
    r = team1_inswinging(summarise_rq1(corners_in_matches(5, cfg), sampled(samples, 5), cfg))
    assert (r.ci_lo, r.ci_hi) == bootstrap_pct(*per_match_inswingers(5), cfg)


def test_interval_is_nan_below_bootstrap_min_matches_informative_matches(samples, cfg):
    four = summarise_rq1(corners_in_matches(4, cfg), sampled(samples, 4), cfg)
    five = summarise_rq1(corners_in_matches(5, cfg), sampled(samples, 5), cfg)
    four, five = four[four.team_id == 1], five[five.team_id == 1]
    assert (four.n_matches == 4).all() and four.ci_lo.isna().all() and four.ci_hi.isna().all()
    assert (five.n_matches == 5).all() and five.ci_lo.notna().all() and five.ci_hi.notna().all()
    assert four.pct.notna().all()  # the share itself is still published


def test_the_minimum_counts_matches_with_a_corner_not_matches_in_sample(samples, cfg):
    r = team1_inswinging(summarise_rq1(corners_in_matches(4, cfg), sampled(samples, 9), cfg))
    assert r.n_matches == 4 and pd.isna(r.ci_lo) and pd.isna(r.ci_hi)


def test_the_minimum_is_the_bootstrap_min_matches_parameter(samples, cfg):
    def inswinging(n_matches, config):
        rq1 = corners_in_matches(n_matches, config)
        return team1_inswinging(summarise_rq1(rq1, sampled(samples, n_matches), config))

    assert cfg.p("bootstrap_min_matches") == 5
    assert pd.notna(inswinging(4, with_min_matches(cfg, 4)).ci_lo)
    assert pd.isna(inswinging(5, with_min_matches(cfg, 6)).ci_lo)


def test_null_matches_in_sample_raises(samples, cfg):
    rq1 = corners_in_matches(5, cfg)
    null_1 = samples.assign(matches_in_sample=pd.array([pd.NA, 3, 3], dtype="Int64"))
    with pytest.raises(ValueError, match=r"matches_in_sample is null.*9/281/1"):
        summarise_rq1(rq1, null_1, cfg)
    # team 3 took no corner, but a null sample size is never guessed (as in RQ2)
    null_3 = samples.assign(matches_in_sample=pd.array([5, 3, pd.NA], dtype="Int64"))
    with pytest.raises(ValueError, match=r"matches_in_sample is null.*9/281/3"):
        summarise_rq1(rq1, null_3, cfg)


def test_more_matches_with_corners_than_matches_in_sample_raises(samples, cfg):
    with pytest.raises(ValueError, match=r"9/281/1.*corners in 5 matches.*matches_in_sample is 4"):
        summarise_rq1(corners_in_matches(5, cfg), sampled(samples, 4), cfg)


def test_pct_sums_and_unknown_kept(rq1_two_teams, samples, cfg):
    rq1 = build_rq1_corners(rq1_two_teams, cfg)
    s = summarise_rq1(rq1, samples, cfg)
    g = s[(s.team_id == 1) & (s.attribute == "technique")]
    assert g.pct.sum() == pytest.approx(100.0)
    assert "Unknown" in set(g.category)
    assert (s.n <= s.denominator).all()
    assert (g.denominator == len(rq1.query("team_id == 1"))).all()


def test_ci_is_ordered_and_in_range(rq1_two_teams, samples, cfg):
    rq1 = build_rq1_corners(rq1_two_teams, cfg)
    s = summarise_rq1(rq1, samples, with_min_matches(cfg, 3))  # the fixture has 3 matches a team
    ok = s.dropna(subset=["ci_lo"])
    assert not ok.empty
    assert ((0 <= ok.ci_lo) & (ok.ci_lo <= ok.ci_hi) & (ok.ci_hi <= 100)).all()


def test_zero_denominator_rows(samples, cfg):
    empty = pd.DataFrame(columns=RQ1_CORNERS_COLUMNS)
    s = summarise_rq1(empty, samples, cfg)
    assert (s.denominator == 0).all() and s.pct.isna().all() and (s.n_matches == 0).all()


def test_team_with_no_corners_gets_none_category(rq1_two_teams, samples, cfg):
    rq1 = build_rq1_corners(rq1_two_teams, cfg)
    s = summarise_rq1(rq1, samples, cfg)
    # Team 3 has no corners in rq1_two_teams.
    g = s[s.team_id == 3]
    assert (g.category == "none").all()
    assert (g.n == 0).all()
    assert (g.denominator == 0).all()
    assert (g.n_matches == 0).all() and g.ci_lo.isna().all() and g.ci_hi.isna().all()
    assert (s[s.team_id != 3].n_matches == 3).all()  # teams 1 and 2: a corner in all 3 matches
