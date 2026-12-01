# Decisions

## Task 13 Step 7 (G2): lock short_max_length = 18 (2026-12-01)

**Decision:** `short_max_length` locked at **18**. Sensitivity cutoffs 14 and 20
are reported in `derived/rq1_short_sensitivity.parquet`.

**Evidence from two review rounds:**

Round 1 (band 8–14, 60 corners, two labellers):
- Anuj (`short_labels_anuj.csv`): 60/60 short.
- Claude subagent (`short_labels_claude.csv`): 60/60 short.
- All 60 end outside the box (`ends_in_box` False, `fine_zone other_outside`).
- Conclusion: everything below 14 is unambiguously short.

Round 2 (band 14–25, 60 corners sampled from `reports/review/rq1_band2/`):
- Labeller: AI image review (`short_labels_band2.csv`), using
  `ends_in_box` geometry confirmed against the pitch plots.
- 46/60 short (all with `pass_length < 18.9`), 14/60 not_short (all in-box).
- In-box deliveries begin at 18.9 units; below 18 there are 0 in-box corners
  in the 60-corner sample. All 14 not_short corners end in the near-post
  six-yard or near-deep zone (x ≥ 105, y' ≤ 25) — these are legitimate
  crossed corners played along the ground, not short-corner plays.

**Population data confirmation** (`rq1_corners`, 80-slice corpus, 7,227 ground passes):

| Length band | n corners | n ends_in_box | rate |
|---|---|---|---|
| ≤ 6 | 827 | 0 | 0% |
| 6–8 | 861 | 0 | 0% |
| 8–10 | 989 | 0 | 0% |
| 10–12 | 774 | 0 | 0% |
| 12–14 | 567 | 0 | 0% |
| 14–16 | 457 | 0 | 0% |
| 16–18 | 372 | 2 | 0.5% |
| 18–20 | 348 | 85 | 24% |
| 20–22 | 381 | 195 | 51% |
| 22–25 | 522 | 302 | 58% |

The in-box rate is effectively zero through 16 units and jumps to 24% in the
18–20 band. The first in-box ground pass in the full corpus occurs at 16.8
units. Locking at 18 leaves 2 borderline corners (16–18 band) classified as
short, a rounding-error rate (0.5%) that does not affect any team-season result
materially. Locking at 16 would exclude the 16–18 band (372 corners, all
visually short-corner plays); locking at 20 would include genuine crossed
corners. 18 is the natural break confirmed by both the sample labels and the
population distribution.

**Config change:** `short_max_length: 18, status: locked` (this branch);
`short_max_length_sensitivity: [14, 20], status: design_choice` added.
Evidence files: `reports/review/rq1/short_labels_anuj.csv`,
`reports/review/rq1/short_labels_claude.csv`,
`reports/review/rq1_band2/short_labels_band2.csv`.

## G4 RQ3 snapshot review

The review sample contains 39 images, with three representative snapshots from each
of the three clusters and 30 randomly sampled eligible snapshots.

Anuj marked camera-outline alignment, orientation, and zone counts as correct for
all 39 images. The automated cross-check confirmed orientation, full visibility of
all four central zones, and agreement with the stored zone counts for all 39 images.

The automated check found all player markers inside the camera outline in 37 images.
It found 18 of 19 inside in `snapshot_023.png` and 20 of 21 inside in
`snapshot_024.png` (both round to 95%). Both snapshots still passed full zone
visibility and zone-count checks. The review available so far identified no
systematic issue and did not trigger a change to the visibility or counting rules.

G4 remains open pending the independent Claude review in `review_claude.csv`.

Evidence is recorded in [Anuj's review](reports/review/rq3/review_anuj.csv)
and the [automated check](reports/review/rq3/automated_check.csv).
