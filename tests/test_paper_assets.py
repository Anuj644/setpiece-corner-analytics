import pandas as pd


def test_booktabs_and_escaping():
    from setpiece.paper_assets import to_booktabs

    tex = to_booktabs(
        pd.DataFrame({"team": ["Paris Saint-Germain & co"], "n": [170]}), "Cap", "tab:x"
    )
    assert "\\toprule" in tex and "\\bottomrule" in tex and "\\&" in tex and "\\label{tab:x}" in tex


def test_delivery_mix_includes_teams_without_the_category_in_denominator():
    from setpiece.paper_assets import _delivery_mix

    source = pd.DataFrame(
        [(1, 1, 10, "technique", "Inswinging", 8, 8), (1, 1, 20, "technique", "Unknown", 2, 2)],
        columns=[
            "competition_id",
            "season_id",
            "team_id",
            "attribute",
            "category",
            "n",
            "denominator",
        ],
    )
    mix = _delivery_mix(source).set_index("category")
    assert mix.loc["Inswinging", "denominator"] == 10
    assert mix.loc["Inswinging", "pct"] == 80


def test_stage_writes_expected_files(cfg_tmp_one_slice, fake_session_with_fixtures):
    from setpiece.paper_assets import run_paper_assets
    from setpiece.sources import Fetcher
    from setpiece.stages.forecast import run_forecast
    from setpiece.stages.ingest import run_fetch, run_ingest
    from setpiece.stages.rq1 import run_rq1
    from setpiece.stages.rq2 import run_rq2
    from setpiece.stages.rq3 import run_rq3

    cfg = cfg_tmp_one_slice
    fetcher = Fetcher(cfg, fake_session_with_fixtures)
    run_fetch(cfg, fetcher)
    run_ingest(cfg, fetcher)
    run_rq1(cfg)
    run_forecast(cfg)
    run_rq2(cfg)
    run_rq3(cfg)
    assert run_paper_assets(cfg)["tables"] == 8
    tables = cfg.paper_dir / "tables"
    assert (tables / "rq2_outcomes.tex").exists()
    assert "No data" in (tables / "forecast_backtest.tex").read_text(encoding="utf-8")
    assert (cfg.paper_dir / "figures" / "rq1_zones.pdf").read_bytes().startswith(b"%PDF")
