"""Delivery-consistency test (Task 36, extension a).

Question: does a team deliver its corners the same way from match to match? For one team-season
and one attribute, the match-by-category count table is tested against the null that the labels
are exchangeable across the team's corners (match sizes fixed), by a permutation test on the
chi-squared statistic. P-values are then adjusted over all tests by Benjamini-Hochberg.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from setpiece.config import Config

CONSISTENCY_ATTRIBUTES: list[str] = ["technique", "coarse_zone"]

CONSISTENCY_COLUMNS: list[str] = [
    "competition_id",
    "season_id",
    "team_id",
    "team_name",
    "attribute",
    "n_matches",
    "n_corners",
    "chi2",
    "p_value",
    "p_adjusted",
]

CONSISTENCY_DTYPES: dict[str, str] = {
    "competition_id": "Int64",
    "season_id": "Int64",
    "team_id": "Int64",
    "team_name": "string",
    "attribute": "string",
    "n_matches": "Int64",
    "n_corners": "Int64",
    "chi2": "Float64",
    "p_value": "Float64",
    "p_adjusted": "Float64",
}
assert list(CONSISTENCY_DTYPES) == CONSISTENCY_COLUMNS


def chi2_stat(table: np.ndarray) -> float:
    """Pearson chi-squared of a match x category count table; all-zero columns are dropped."""
    table = np.asarray(table, dtype=float)
    table = table[:, table.sum(axis=0) > 0]
    total = table.sum()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
    return float(((table - expected) ** 2 / expected).sum())


def permutation_test(
    corners_team: pd.DataFrame, attribute: str, n_perm: int, seed: int
) -> tuple[float, float]:
    """``(chi2, p)`` of one team-season's corners; ``(nan, nan)`` when there is nothing to test.

    Labels are shuffled across the corners of the team-season, match sizes stay fixed.
    ``p = (1 + #{perm >= observed}) / (1 + n_perm)``. Nothing to test: fewer than two matches or
    fewer than two categories.
    """
    labels = corners_team[attribute].astype("string").fillna("Unknown").to_numpy()
    match_codes = pd.factorize(corners_team["match_id"].to_numpy())[0]
    label_codes, categories = pd.factorize(labels)
    n_match, n_cat = int(match_codes.max()) + 1, len(categories)
    if n_match < 2 or n_cat < 2:
        return float("nan"), float("nan")

    def stat(codes: np.ndarray) -> float:
        counts = np.bincount(match_codes * n_cat + codes, minlength=n_match * n_cat)
        return chi2_stat(counts.reshape(n_match, n_cat))

    observed = stat(label_codes)
    rng = np.random.default_rng(seed)
    at_least = sum(stat(rng.permutation(label_codes)) >= observed - 1e-12 for _ in range(n_perm))
    return observed, (1 + at_least) / (1 + n_perm)


def benjamini_hochberg(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (capped at 1); NaN stays NaN and is not counted."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    m = len(valid)
    if m == 0:
        return out
    order = valid[np.argsort(p[valid], kind="stable")]
    scaled = p[order] * m / np.arange(1, m + 1)
    out[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return out


def run_consistency(rq1: pd.DataFrame, samples: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per (team-season with enough matches, attribute) with its adjusted p-value."""
    min_matches = cfg.p("consistency_min_matches")
    n_perm = cfg.p("consistency_perms")
    eligible = samples[samples["matches_in_sample"] >= min_matches]

    rows: list[dict] = []
    for _, s in eligible.iterrows():
        team = rq1[
            (rq1["competition_id"] == s["competition_id"])
            & (rq1["season_id"] == s["season_id"])
            & (rq1["team_id"] == s["team_id"])
        ]
        if team.empty:
            continue
        for attribute in CONSISTENCY_ATTRIBUTES:
            chi2, p = permutation_test(team, attribute, n_perm, cfg.seed)
            rows.append(
                {
                    "competition_id": s["competition_id"],
                    "season_id": s["season_id"],
                    "team_id": s["team_id"],
                    "team_name": s["team_name"],
                    "attribute": attribute,
                    "n_matches": team["match_id"].nunique(),
                    "n_corners": len(team),
                    "chi2": chi2,
                    "p_value": p,
                    "p_adjusted": np.nan,
                }
            )
    table = pd.DataFrame(rows, columns=CONSISTENCY_COLUMNS)
    table["p_adjusted"] = benjamini_hochberg(table["p_value"].to_numpy(dtype=float))
    return table.astype(CONSISTENCY_DTYPES)
