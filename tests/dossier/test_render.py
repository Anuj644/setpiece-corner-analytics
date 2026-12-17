from dataclasses import replace

from setpiece.dossier.context import build_context


def test_dossier_contains_sections_and_is_self_contained(ctx_cfg):
    from setpiece.dossier.render import render_dossier

    full = render_dossier(build_context(ctx_cfg, 9, 281, 904))
    for heading in (
        "What to watch for",
        "Delivery",
        "Outcomes",
        "Player setups at the kick",
        "Definitions and analysis settings",
    ):
        assert heading in full
    assert "LEV &amp; Co." in full
    assert "<svg" in full
    assert 'src="http' not in full and 'href="http' not in full
    assert "<script src=" not in full
    assert "40.0% from the left" in full
    assert "50.0% from the right" in full
    assert 'Historical backtest as of <time datetime="2024-01-01">2024-01-01</time>' in full
    assert "<td>Delivery area</td><td>Near-post area</td>" in full
    assert "<td>Goal scored</td><td>—</td><td>—</td>" in full
    assert full.count("40.2%–100.0%") == 2
    assert "The table below uses the shot-and-goal phase, capped at 15 seconds" in full
    assert ctx_cfg.params["cap_seconds"].note not in full
    # One team rate and one competition breakdown, even when the sensitivity row names the measure.
    assert full.count("<td>Shots per corner</td>") == 2
    assert "<td>Shots per corner</td><td>—</td>" not in full
    absent = render_dossier(build_context(ctx_cfg, 2, 27, 1))
    assert "Spatial data unavailable for this team-season." in absent
    assert "This team-season has no supported historical estimate." in absent
    assert "A shot rate is unavailable for this sample." in absent
    assert "0 of 1 corners" in absent
    assert "This sample covers 5 matches. That is the minimum" in absent


def test_dossier_stage_writes_index_and_selected_team(ctx_cfg):
    from setpiece.stages.dossier import run_dossier

    cfg = replace(ctx_cfg, dossier_teams=[{"competition_id": 9, "season_id": 281, "team_id": 904}])
    assert run_dossier(cfg)["dossiers"] == 1
    root = cfg.reports_dir / "dossiers"
    files = [p for p in root.glob("*.html") if p.name != "index.html"]
    assert len(files) == 1
    assert files[0].name in (root / "index.html").read_text(encoding="utf-8")
