"""Paper figure for RQ2: shots per corner for every team-season with an interval.

    .venv/Scripts/python scripts/rq2_team_seasons_figure.py [configs/default.yaml]

Reads ``derived/rq2_sensitivity`` (written by ``python -m setpiece rq2``) and writes
``paper/figures/rq2_team_seasons.pdf``. Team-seasons are sorted by their 15-second rate, with the
95% match-bootstrap interval; cap-sensitive team-seasons are drawn in orange. The dashed line is the corpus rate (shots / corners).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from setpiece.config import load_config
from setpiece.io import read_table


def main(config_path: str = "configs/default.yaml") -> None:
    cfg = load_config(config_path)
    sens = read_table("derived/rq2_sensitivity", cfg)
    shots = sens[(sens["measure"] == "shots_per_corner") & sens["ci_lo"].notna()]
    shots = shots.sort_values("value_main", kind="stable").reset_index(drop=True)
    corpus = sens.loc[sens["measure"] == "shots_per_corner"]
    corpus_rate = corpus["numerator"].sum() / corpus["denominator"].sum()

    flagged = shots["sensitive"].fillna(False).astype(bool)
    x = range(len(shots))
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for mask, colour, label in [
        (~flagged, "#4c72b0", "Team-season"),
        (flagged, "#dd8452", "Cap-sensitive"),
    ]:
        idx = [i for i in x if mask.iloc[i]]
        sub = shots.loc[idx]
        ax.vlines(idx, sub["ci_lo"], sub["ci_hi"], color=colour, alpha=0.35, lw=0.6)
        ax.plot(idx, sub["value_main"], "o", ms=1.6, color=colour, label=label)
    ax.axhline(corpus_rate, ls="--", lw=0.8, color="black", label=f"Corpus {corpus_rate:.3f}")

    ax.set_xlabel(f"Team-seasons with an interval, sorted (n = {len(shots)})", fontsize=7)
    ax.set_ylabel("Shots per corner (15 s)", fontsize=7)
    ax.set_xticks([])
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.5, loc="upper left", frameon=False)
    fig.tight_layout()
    out = Path("paper/figures/rq2_team_seasons.pdf")
    fig.savefig(out, metadata={"CreationDate": None})
    print(
        f"wrote {out}: {len(shots)} team-seasons, {int(flagged.sum())} cap-sensitive, "
        f"median {shots['value_main'].median():.2f}, corpus {corpus_rate:.3f}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
