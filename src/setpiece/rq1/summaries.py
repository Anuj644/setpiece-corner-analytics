"""RQ1 team-season distribution summaries with bootstrap CIs (Task 14).

Long-format table: one row per (team-season, attribute, category).
Every published share carries its numerator, denominator and CI.

Intervals resample the matches of the sample (spec 6.3): the per-match counts of a category and of
all the team's corners, padded with ``(0, 0)`` for the team-season's matches without a corner of
its own (``matches_in_sample`` of them in all), go to ``match_bootstrap_ratio``. With fewer than
``bootstrap_min_matches`` matches where the team took a corner the interval is NaN: two matches
give only the min-max of two match shares, and one a zero-width interval that looks precise. Every
row says how many matches it rests on (``n_matches``, the matches where the team took a corner).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from setpiece.config import Config
from setpiece.stats import match_bootstrap_ratio

ATTRIBUTES: list[str] = [
    "technique",
    "pass_height",
    "corner_side",
    "short_corner_proxy",
    "coarse_zone",
    "fine_zone",
    "pass_body_part",
]

SUMMARY_COLUMNS: list[str] = [
    "competition_id",
    "season_id",
    "team_id",
    "team_name",
    "matches_in_sample",
    "sample_label",
    "attribute",
    "category",
    "n",
    "denominator",
    "n_matches",
    "pct",
    "ci_lo",
    "ci_hi",
]


# Column -> dtype of the table; ``category`` is always text, whatever the attribute holds.
SUMMARY_DTYPES: dict[str, str] = {
    "competition_id": "Int64",
    "season_id": "Int64",
    "team_id": "Int64",
    "team_name": "string",
    "matches_in_sample": "Int64",
    "sample_label": "string",
    "attribute": "string",
    "category": "string",
    "n": "Int64",
    "denominator": "Int64",
    "n_matches": "Int64",
    "pct": "Float64",
    "ci_lo": "Float64",
    "ci_hi": "Float64",
}
assert list(SUMMARY_DTYPES) == SUMMARY_COLUMNS


def _key(*parts) -> str:
    """``"9/281/1"``: the slice and team of a team-season, as the errors name it."""
    return "/".join(str(p) for p in parts)


def _sample_size(name: str, matches_in_sample, n_matches_with_corners: int) -> int:
    """``matches_in_sample`` as an int; ``ValueError`` if it is null or too small."""
    if pd.isna(matches_in_sample):
        raise ValueError(f"matches_in_sample is null for team-season {name}")
    size = int(matches_in_sample)
    if n_matches_with_corners > size:
        raise ValueError(
            f"team-season {name} has corners in {n_matches_with_corners} matches "
            f"but matches_in_sample is {size}"
        )
    return size


def _padded(values, size: int) -> np.ndarray:
    """``values`` followed by zeros, ``size`` long (the matches without a corner)."""
    out = np.zeros(size, dtype=float)
    out[: len(values)] = np.asarray(values, dtype=float)
    return out


def _interval(num: np.ndarray, den: np.ndarray, cfg: Config) -> tuple[float, float]:
    """``(ci_lo, ci_hi)`` of the share in percent; NaN below ``bootstrap_min_matches``.

    The minimum counts the matches with ``den > 0`` (the informative ones).
    """
    if int((den > 0).sum()) < cfg.p("bootstrap_min_matches"):
        return float("nan"), float("nan")
    lo, hi = match_bootstrap_ratio(num, den, cfg.p("bootstrap_reps"), cfg.seed)
    return lo * 100.0, hi * 100.0


def summarise_rq1(
    rq1: pd.DataFrame,
    samples: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """Long-format summary table with bootstrap CIs on category shares.

    ``n_matches`` is the number of matches where the team took a corner. The interval resamples
    all ``matches_in_sample`` matches of the team-season (those without a corner as ``(0, 0)``)
    and is NaN for fewer than ``bootstrap_min_matches`` matches with a corner. A team-season
    without corners has one ``"none"`` row per attribute, with ``n_matches`` 0.

    Parameters
    ----------
    rq1:
        ``rq1_corners`` DataFrame (from ``build_rq1_corners``).
    samples:
        ``team_sample_table`` output (Task 11).
    cfg:
        Config (for ``bootstrap_reps``, ``bootstrap_min_matches`` and ``seed``).

    Returns
    -------
    DataFrame with columns ``SUMMARY_COLUMNS``.

    Raises
    ------
    ValueError
        If a team-season's ``matches_in_sample`` is null, or smaller than the number of matches
        where the team took a corner.
    """
    rows: list[dict] = []

    for _, srow in samples.iterrows():
        comp_id = srow["competition_id"]
        seas_id = srow["season_id"]
        team_id = srow["team_id"]
        team_name = srow["team_name"]
        matches_in_sample = srow["matches_in_sample"]
        sample_label = srow["sample_label"]

        team_corners = rq1[
            (rq1["competition_id"] == comp_id)
            & (rq1["season_id"] == seas_id)
            & (rq1["team_id"] == team_id)
        ]

        denominator = len(team_corners)

        # Per-match denominator for bootstrap, padded with the matches without a corner.
        per_match_den = team_corners.groupby("match_id").size().to_numpy()
        size = _sample_size(
            _key(comp_id, seas_id, team_id), matches_in_sample, len(per_match_den)
        )
        den = _padded(per_match_den, size)
        n_matches = int((den > 0).sum())

        for attr in ATTRIBUTES:
            if denominator == 0:
                # No corners for this team-season.
                rows.append(
                    {
                        "competition_id": comp_id,
                        "season_id": seas_id,
                        "team_id": team_id,
                        "team_name": team_name,
                        "matches_in_sample": matches_in_sample,
                        "sample_label": sample_label,
                        "attribute": attr,
                        "category": "none",
                        "n": 0,
                        "denominator": 0,
                        "n_matches": 0,
                        "pct": np.nan,
                        "ci_lo": np.nan,
                        "ci_hi": np.nan,
                    }
                )
                continue

            # Fill nulls with "Unknown".
            # Text first: a boolean column (short_corner_proxy) cannot be filled with a string,
            # and every category must be text so that all attributes share one Arrow column.
            cats = team_corners[attr].astype("string").fillna("Unknown")
            value_counts = cats.value_counts()

            # Grouped by match like the denominator, so both are in the same match order.
            per_match = team_corners.assign(_cat=cats.values).groupby("match_id")

            for cat, n_cat in value_counts.items():
                pct_val = (n_cat / denominator) * 100.0

                # Per-match counts for this category for bootstrap.
                per_match_num = (
                    per_match["_cat"]
                    .apply(lambda x, c=cat: int((x == c).sum()))
                    .to_numpy()
                )

                lo_pct, hi_pct = _interval(_padded(per_match_num, size), den, cfg)

                rows.append(
                    {
                        "competition_id": comp_id,
                        "season_id": seas_id,
                        "team_id": team_id,
                        "team_name": team_name,
                        "matches_in_sample": matches_in_sample,
                        "sample_label": sample_label,
                        "attribute": attr,
                        "category": str(cat),
                        "n": int(n_cat),
                        "denominator": int(denominator),
                        "n_matches": n_matches,
                        "pct": pct_val,
                        "ci_lo": lo_pct,
                        "ci_hi": hi_pct,
                    }
                )

    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS).astype(SUMMARY_DTYPES)


# Short-corner cutoff sensitivity (G2): the short share of every team-season at the main cutoff
# ``short_max_length`` and at each cutoff of ``short_max_length_sensitivity``.
SHORT_SENSITIVITY_COLUMNS: list[str] = [
    "competition_id",
    "season_id",
    "team_id",
    "team_name",
    "matches_in_sample",
    "sample_label",
    "short_max_length",
    "is_main",
    "n_short",
    "n_unknown",
    "denominator",
    "n_matches",
    "pct",
    "ci_lo",
    "ci_hi",
]

SHORT_SENSITIVITY_DTYPES: dict[str, str] = {
    "competition_id": "Int64",
    "season_id": "Int64",
    "team_id": "Int64",
    "team_name": "string",
    "matches_in_sample": "Int64",
    "sample_label": "string",
    "short_max_length": "Float64",
    "is_main": "boolean",
    "n_short": "Int64",
    "n_unknown": "Int64",
    "denominator": "Int64",
    "n_matches": "Int64",
    "pct": "Float64",
    "ci_lo": "Float64",
    "ci_hi": "Float64",
}
assert list(SHORT_SENSITIVITY_DTYPES) == SHORT_SENSITIVITY_COLUMNS


def short_cutoff_sensitivity(
    rq1: pd.DataFrame, samples: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    """One row per (team-season, cutoff): the short-corner share at that cutoff, with its CI.

    The cutoffs are ``short_max_length`` (``is_main``) and each of
    ``short_max_length_sensitivity``. A corner is short at cutoff ``L`` when it is a Ground Pass
    with ``pass_length <= L``, as in ``short_corner_proxy``; ``n_unknown`` counts the corners
    whose proxy is null (no pass height, or a ground pass without a length). The denominator is
    every corner of the team-season, as in ``summarise_rq1``, so the main row equals its
    ``short_corner_proxy == "True"`` row. The interval is the padded match bootstrap of
    ``summarise_rq1``.
    """
    main = cfg.p("short_max_length")
    cutoffs = [(float(main), True)] + [
        (float(c), False) for c in cfg.p("short_max_length_sensitivity")
    ]
    rows: list[dict] = []
    for _, srow in samples.iterrows():
        team = rq1[
            (rq1["competition_id"] == srow["competition_id"])
            & (rq1["season_id"] == srow["season_id"])
            & (rq1["team_id"] == srow["team_id"])
        ]
        height = team["pass_height"]
        length = team["pass_length"].astype("Float64")
        ground = height.eq("Ground Pass").fillna(False).to_numpy(dtype=bool)
        unknown = (height.isna() | (height.eq("Ground Pass") & length.isna())).fillna(True)
        unknown = unknown.to_numpy(dtype=bool)
        match_ids = team["match_id"].to_numpy()
        per_match_den = team.groupby("match_id").size()
        size = _sample_size(
            _key(srow["competition_id"], srow["season_id"], srow["team_id"]),
            srow["matches_in_sample"],
            len(per_match_den),
        )
        den = _padded(per_match_den.to_numpy(), size)
        for cutoff, is_main in cutoffs:
            short = ground & (length <= cutoff).fillna(False).to_numpy(dtype=bool)
            n = len(team)
            if n == 0:
                pct, lo, hi = np.nan, np.nan, np.nan
            else:
                per_match_num = (
                    pd.Series(short.astype(int), index=match_ids)
                    .groupby(level=0)
                    .sum()
                    .reindex(per_match_den.index)
                    .to_numpy()
                )
                pct = short.sum() / n * 100.0
                lo, hi = _interval(_padded(per_match_num, size), den, cfg)
            rows.append(
                {
                    "competition_id": srow["competition_id"],
                    "season_id": srow["season_id"],
                    "team_id": srow["team_id"],
                    "team_name": srow["team_name"],
                    "matches_in_sample": srow["matches_in_sample"],
                    "sample_label": srow["sample_label"],
                    "short_max_length": cutoff,
                    "is_main": is_main,
                    "n_short": int(short.sum()),
                    "n_unknown": int(unknown.sum()),
                    "denominator": n,
                    "n_matches": int((den > 0).sum()),
                    "pct": pct,
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
    return pd.DataFrame(rows, columns=SHORT_SENSITIVITY_COLUMNS).astype(SHORT_SENSITIVITY_DTYPES)
