from dataclasses import replace

from setpiece.dossier.context import build_context


def test_dossier_contains_sections_and_is_self_contained(ctx_cfg):
    from setpiece.dossier.render import render_dossier

    full = render_dossier(build_context(ctx_cfg, 9, 281, 904))
    for heading in ("Delivery", "Outcomes", "Static setups", "Definitions and limitations"):
        assert heading in full
    assert "LEV &amp; Co." in full
    assert "<svg" in full
    assert 'src="http' not in full and 'href="http' not in full
    assert "<script src=" not in full
    assert "as-of-date probability" in full
    absent = render_dossier(build_context(ctx_cfg, 2, 27, 1))
    assert "Spatial data unavailable for this team-season." in absent
    assert "as-of-date probability" not in absent
    assert "0 eligible of 1 corners" in absent


def test_dossier_stage_writes_index_and_selected_team(ctx_cfg):
    from setpiece.stages.dossier import run_dossier

    cfg = replace(ctx_cfg, dossier_teams=[{"competition_id": 9, "season_id": 281, "team_id": 904}])
    assert run_dossier(cfg)["dossiers"] == 1
    root = cfg.reports_dir / "dossiers"
    files = [p for p in root.glob("*.html") if p.name != "index.html"]
    assert len(files) == 1
    assert files[0].name in (root / "index.html").read_text(encoding="utf-8")
