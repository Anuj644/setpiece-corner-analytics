# setpiece-corner-analytics

Reproducible corner-kick analytics on StatsBomb Open Data. The pipeline fetches the open data at a pinned revision, ingests and quality-checks it, and builds the corner-kick analyses and report assets from a single command-line entry point, so every stage can be rerun from a clean checkout.

## Setup

Windows:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
```

macOS / Linux:

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
```

## Run

```
python -m setpiece all
python -m setpiece --help
```

The full run executes `fetch`, `ingest`, `qa`, `rq1`, `forecast`, `rq2`,
`rq3`, `coverage`, `dossier` and `paper-assets` in that order. Each stage is also
available separately. `review-export rq1`, `review-export rq2` and `review-export rq3`
generate review material. The six dossier team-seasons are listed under `dossier.teams`
in `configs/default.yaml`; a run rewrites `reports/dossiers/`, and `git diff` then shows
any difference from the committed dossiers (the generation and run time stamps always
change).

The download and processed tables need about 3 GB of disk (1.5 GB each). On a Windows
laptop, the stages from `fetch` to `forecast` took about 35 minutes in the 2026-12-01
run; a first download can take longer.

### Paper

`paper-assets` writes the paper's generated tables and figures. Three figures come from
scripts that read the pipeline outputs; run them after `python -m setpiece all`:

```
python scripts/generate_rq3_paper_figures.py --config configs/default.yaml --output paper/figures
python scripts/rq2_team_seasons_figure.py
```

`paper/tables/forecast_backtest.tex` is curated by hand from `derived/forecast_results`
(nine slices), so `paper-assets` leaves it alone. The paper source is `paper/main.tex`
(ACM `acmart`, sigconf); build it with pdflatex and bibtex, or upload the `paper/` folder
to Overleaf.

| Output | Location |
| --- | --- |
| Pinned cache, ingested tables, derived tables and manifests | `data/raw/`, `data/processed/` |
| RQ figures and review material | `reports/figures/`, `reports/review/` |
| Team-season coverage and ranked candidates | `reports/coverage.csv`, `reports/coverage_candidates.csv` |
| Self-contained dossiers and index | `reports/dossiers/` |
| Booktabs tables and vector PDF figures | `paper/tables/`, `paper/figures/` |

The default config enables catalogue expansion. The five core slices are FIFA World
Cup 2022, Premier League 2015/16, Bundesliga 2023/24, La Liga 2020/21 and Ligue 1
2022/23. With expansion enabled, the pinned catalogue yields 80 competition-seasons,
3,961 matches, 38,799 corner passes and 2,468 exact corner-to-360 matches. The
`ingest` manifest and expansion data tests verify these totals. Set
`corpus_expansion.value.enabled` to false in a separate config to run the core slices.

## Test

```
python -m pytest
python -m pytest -m data
ruff check src tests
```

`pytest -m data` needs the pinned data from a full run.

CI: GitHub Actions planned (future work).

## RQ3 central-box positioning

Run `fetch`, `ingest`, `qa` and `rq1` first to build the pinned corner inputs. Then run:

```
python -m pytest tests/rq3
python -m pytest -m data tests/data/test_rq3_audit.py
python -m setpiece rq3
python -m setpiece review-export rq3
```

The RQ3 tests cover boundary-inclusive geometry, mirrored left and right corners, null
counts in obscured zones, profile filters, whole-match stability refits, match-bootstrap
team intervals, and the CLI exports. A run writes eight `rq3_*.parquet` tables to
`data/processed/derived/`. The tables include the team-season eligibility funnel, model
selection, assignments, centroid descriptions, same-k sensitivity comparisons, and
camera coverage by cluster. Cluster-profile and example-corner figures go to
`reports/figures/rq3/`.

With the default configuration and pinned core slices, 507 of 940 matched 360 snapshots
passed screening and showed all four central zones. The model selected three clusters
from `k = 2` through `k = 5` by ranking silhouette scores among fits that passed the
whole-match stability check.
Team cluster shares use each team's eligible snapshots as the denominator. Use the
eligibility funnel to see how many corners had a snapshot and how many passed screening.

The data test checks 569 World Cup corners, 300 frames, 286 frames with at least 16
players, and 140 frames showing all four areas. For the three audited clubs and the
documented zone grid, the `rq3` stage verifies 366 screened, 211 central-zone-visible,
and 48 full-box-visible snapshots. These are the project's own counts: the earlier
audit's zone-visibility figures (261 and 62) used an unknown zone geometry and do not
reproduce, as the paper notes. It writes the counts and status to
`reports/rq3/audit_reproduction.csv` and the RQ3 manifest.

The RQ3 review export writes three representative images per cluster when available and a
seeded sample of up to 30 eligible snapshots under `reports/review/rq3/`. Reviewers
fill in a copy of `review.csv` to record camera alignment, orientation, and zone-count
checks. The AI-assisted review evidence, checked by the team, is recorded separately
from the automated checks.

## Attribution

Data provided by StatsBomb Open Data at revision
`4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. See the upstream repository for
its [attribution requirements and terms](https://github.com/statsbomb/open-data).
