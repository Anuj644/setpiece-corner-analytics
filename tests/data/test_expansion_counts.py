"""The measured size of the expanded corpus (plan Task 9b Step 8, gate G1).

``expected_counts.json`` holds, per configured slice, the matches, events, corner passes and corner
passes with a 360 frame measured on 2026-11-30 at the pinned revision. A change means the source,
the ingestion or the corrupt-file list changed.
"""

import json
from pathlib import Path

import pytest

from setpiece.io import read_table

pytestmark = pytest.mark.data

EXPECTED = json.loads((Path(__file__).parent / "expected_counts.json").read_text(encoding="utf-8"))


def test_every_configured_slice_has_expected_counts(cfg):
    assert sorted(EXPECTED) == sorted(f"{s.competition_id}/{s.season_id}" for s in cfg.slices)


def test_expansion_totals(cfg):
    totals = {k: sum(v[k] for v in EXPECTED.values()) for k in EXPECTED["43/106"]}
    assert totals == {"matches": 3961, "events": 13_911_986, "corner_passes": 38_799,
                      "corners_with_360": 2468}  # fmt: skip


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_expansion_counts_are_stable(cfg, key):
    c, s = map(int, key.split("/"))
    ev = read_table("events", cfg, [(c, s)])
    corners = int(((ev.event_type == "Pass") & (ev.pass_type == "Corner")).sum())
    try:
        with_360 = len(read_table("corner_360", cfg, [(c, s)]))
    except FileNotFoundError:  # a slice without 360 data has no corner_360 partition
        with_360 = 0
    got = {"matches": ev.match_id.nunique(), "events": len(ev), "corner_passes": corners,
           "corners_with_360": with_360}  # fmt: skip
    assert got == EXPECTED[key]
