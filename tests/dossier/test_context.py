import pandas as pd
from conftest import LEV, PL


def test_spatial_none_without_360(ctx_cfg):
    from setpiece.dossier.context import build_context

    assert build_context(ctx_cfg, *PL)["spatial"] is None


def test_only_own_snapshots(ctx_cfg):
    from setpiece.dossier.context import build_context

    rows = build_context(ctx_cfg, *LEV)["spatial"]["representatives"]
    assert [row["event_id"] for row in rows] == ["lev"]
    assert all(row["team_id"] == LEV[-1] and "<svg" in row["svg"] for row in rows)


def test_numbers_come_from_tables(ctx_cfg):
    from setpiece.dossier.context import build_context

    table = pd.read_parquet(ctx_cfg.processed_dir / "derived" / "rq2_summary.parquet")
    outcome = build_context(ctx_cfg, *LEV)["outcomes"]["shots_per_corner"]
    assert outcome["value"] == table.query("team_id == 904").value.iloc[0]


def test_definitions_from_config(ctx_cfg):
    from setpiece.dossier.context import build_context

    definitions = {row["name"]: row for row in build_context(ctx_cfg, *LEV)["definitions"]}
    assert definitions["cap_seconds"]["value"] == ctx_cfg.p("cap_seconds")
    assert definitions["cap_seconds"]["status"] == ctx_cfg.params["cap_seconds"].status


def test_dossier_zero_eligible_section(ctx_cfg):
    from setpiece.dossier.context import build_context

    assert build_context(ctx_cfg, *PL)["outcomes"]["shots_per_corner"]["denominator"] == 0
