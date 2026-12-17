import pandas as pd
import pytest


def test_booktabs_and_escaping():
    from setpiece.paper_assets import to_booktabs

    tex = to_booktabs(
        pd.DataFrame({"team": ["Paris Saint-Germain & co"], "n": [170]}), "Cap", "tab:x"
    )
    assert "\\toprule" in tex and "\\bottomrule" in tex and "\\&" in tex and "\\label{tab:x}" in tex
    assert tex.startswith("\\begin{table}\n") and tex.endswith("\\end{table}\n")


def test_a_wide_table_spans_both_columns():
    from setpiece.paper_assets import to_booktabs

    tex = to_booktabs(pd.DataFrame({"n": [1]}), "Cap", "tab:x", wide=True)
    assert tex.startswith("\\begin{table*}\n") and tex.endswith("\\end{table*}\n")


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
    assert run_paper_assets(cfg)["tables"] == 9
    tables = cfg.paper_dir / "tables"
    assert (tables / "rq2_outcomes.tex").exists()
    # the paper's forecast table is curated by hand from derived/forecast_results
    assert not (tables / "forecast_backtest.tex").exists()
    assert "\\begin{tabular}{@{}lrrr@{}}" in (tables / "rq2_outcomes.tex").read_text(
        encoding="utf-8"
    )
    assert "No data" in (tables / "rq2_rule_agreement.tex").read_text(encoding="utf-8")
    assert "Phase ends at" in (tables / "rq2_end_reasons.tex").read_text(encoding="utf-8")
    coverage = (tables / "corpus_coverage.tex").read_text(encoding="utf-8")
    assert coverage.startswith("\\begin{table*}") and coverage.endswith("\\end{table*}\n")
    assert (tables / "rq2_outcomes.tex").read_text(encoding="utf-8").startswith("\\begin{table}")
    assert (cfg.paper_dir / "figures" / "rq1_zones.pdf").read_bytes().startswith(b"%PDF")


def test_rule_agreement_compares_each_cap_with_the_consensus(cfg_tmp, monkeypatch):
    from setpiece import paper_assets

    corners = ["c1", "c2", "c3", "c4"]

    def outcomes(shots):
        return pd.DataFrame(
            {
                "corner_event_id": corners,
                "outcome_status": ["complete"] * 4,
                "last_included_event_id": ["e1", "e2", "e3", "e4"],
                "shot_count": shots,
                "goal": [0, 0, 1, 0],
                "lost_possession": [1, 0, 0, 1],
            }
        )

    tables = {
        "derived/rq2_outcomes": outcomes([0, 1, 2, 0]),
        "derived/rq2_outcomes_cap10": outcomes([0, 0, 2, 0]),
        "derived/rq2_outcomes_cap20": outcomes([0, 1, 2, 0]),
        "derived/rq2_outcomes_nocap": outcomes([0, 1, 2, 0]),
    }
    monkeypatch.setattr(paper_assets, "read_table", lambda name, cfg: tables[name])
    key_dir = cfg_tmp.reports_dir / "review_key" / "rq2"
    labels_dir = cfg_tmp.reports_dir / "review" / "rq2"
    key_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    pd.DataFrame(
        {"review_id": [4, 3, 2, 1], "corner_event_id": corners, "stratum": ["other"] * 4}
    ).to_csv(key_dir / "key.csv", index=False)
    pd.DataFrame(
        {
            "review_id": [1, 2, 3, 4],
            "corner_event_id": ["c4", "c3", "c2", "c1"],
            "last_event_id": ["e4", "e3", "e2", "x"],
            "shot_count": [0, 2, 1, 0],
            "goal": [0, 1, 0, 0],
            "lost_possession": [1, 0, 0, 1],
        }
    ).to_csv(labels_dir / "labels_consensus.csv", index=False)

    table, n = paper_assets._rule_agreement(cfg_tmp)

    assert n == 4
    rows = table.set_index("Statistic")
    assert list(rows.columns) == ["15 s (main)", "10 s", "20 s", "No cap"]
    assert rows.loc["Last event exact", "15 s (main)"] == 0.75
    assert rows.loc["Shots exact", "15 s (main)"] == 1.0
    assert rows.loc["Shots exact", "10 s"] == 0.75
    assert rows.loc["Goals exact", "No cap"] == 1.0
    assert rows.loc["Possession lost exact", "20 s"] == 1.0


def test_rule_agreement_is_empty_without_the_review_files(cfg_tmp):
    from setpiece.paper_assets import _rule_agreement

    table, n = _rule_agreement(cfg_tmp)
    assert table.empty and n == 0


def test_rq2_outcome_table_has_readable_labels_in_a_fixed_order():
    from setpiece.paper_assets import _rq2_outcome_table

    rates = pd.DataFrame(
        {
            "measure": ["goals_per_corner", "shots_per_corner"],
            "numerator": [3, 40],
            "denominator": [100, 100],
            "n_incomplete": [0, 0],
            "value": [0.03, 0.4],
        }
    )
    table = _rq2_outcome_table(rates)
    assert table.columns.tolist() == ["Measure", "Count", "Eligible corners", "Rate"]
    assert table["Measure"].tolist() == ["Shots per corner", "Goals per corner"]
    assert table["Count"].tolist() == [40, 3]


def test_rq2_cap_table_starts_with_the_main_cap():
    from setpiece.paper_assets import _rq2_cap_table

    rates = pd.DataFrame(
        {"measure": ["shots_per_corner"], "numerator": [40], "denominator": [100], "value": [0.4]}
    )
    caps = pd.DataFrame(
        {
            "numerator_cap10": [30],
            "denominator_cap10": [100],
            "numerator_nocap": [50],
            "denominator_nocap": [100],
        }
    )
    table = _rq2_cap_table(caps, rates)
    assert table["Cap"].tolist() == ["15 s (main)", "10 s", "No cap"]
    assert table["Shots"].tolist() == [40, 30, 50]
    assert table["Shots per corner"].tolist() == [0.4, 0.3, 0.5]


def test_rq2_end_reasons_counts_each_ending_once():
    from setpiece.paper_assets import _rq2_end_reasons

    outcomes = pd.DataFrame(
        {"end_reason": ["stoppage", "time_cap", "stoppage", "goal", "something_new"]}
    )
    table = _rq2_end_reasons(outcomes)
    assert table["Phase ends at"].tolist()[0] == "Ball out of play, foul or offside"
    assert table["Corners"].tolist() == [2, 1, 1, 1]
    assert "something new" in table["Phase ends at"].tolist()
    assert table["Share"].sum() == pytest.approx(1.0)


def test_labeller_agreement_has_readable_statistics(cfg_tmp):
    from setpiece.paper_assets import _review_agreement

    folder = cfg_tmp.reports_dir / "review" / "rq2"
    folder.mkdir(parents=True)
    labels = pd.DataFrame(
        {
            "review_id": [1, 2],
            "corner_event_id": ["c1", "c2"],
            "last_event_id": ["e1", "e2"],
            "shot_count": [0, 1],
            "goal": [0, 0],
            "lost_possession": [1, 0],
        }
    )
    labels.to_csv(folder / "labels_claude.csv", index=False)
    labels.assign(last_event_id=["e1", "x"]).to_csv(folder / "labels_chatgpt.csv", index=False)

    table, n = _review_agreement(cfg_tmp)

    assert n == 2
    rows = table.set_index("Statistic")["Value"]
    assert rows["Last event exact"] == 0.5 and rows["Shots exact"] == 1.0
    assert "n" not in rows.index


def test_rq3_k_table_has_readable_labels():
    from setpiece.paper_assets import _rq3_k_table

    k = pd.DataFrame(
        {
            "k": [2, 3],
            "silhouette": [0.19, 0.2],
            "mean_ari": [0.7, 0.86],
            "jaccard": [0.8, 0.9],
            "selected": [False, True],
        }
    )
    out = _rq3_k_table(k)
    assert list(out.columns) == ["k", "Silhouette", "Mean ARI", "Selected"]
    assert list(out["Selected"]) == ["", "Yes"]


def test_rq3_sensitivity_table_has_readable_labels_and_drops_an_all_ok_status():
    from setpiece.paper_assets import _rq3_sensitivity_table

    raw = pd.DataFrame(
        {
            "profile": ["tight", "ge16", "tight"],
            "status": ["ok", "ok", "ok"],
            "k": [3, 3, 3],
            "eligible_snapshots": [244, 496, 244],
            "shared_snapshots": [244, 496, 244],
            "ari": [0.676, 0.982, 0.676],
        }
    )
    out = _rq3_sensitivity_table(raw)
    assert list(out.columns) == ["Variant", "k", "Eligible", "Shared", "ARI"]
    assert list(out["Variant"]) == ["Tighter visibility screen", "At least 16 players"]
    failed = raw.assign(status=["ok", "too_few", "ok"])
    assert "Status" in _rq3_sensitivity_table(failed).columns


def test_tight_table_drops_the_outer_column_padding():
    from setpiece.paper_assets import to_booktabs

    tex = to_booktabs(pd.DataFrame({"a": ["x"], "b": [1]}), "Cap", "tab:t", tight=True)
    assert "\\begin{tabular}{@{}lr@{}}" in tex


def test_corpus_mix_rows_use_readable_categories():
    from setpiece.paper_assets import _corpus_mix_rows

    delivery = pd.DataFrame(
        {
            "attribute": ["coarse_zone", "coarse_zone", "technique"],
            "category": ["outside_box", "central", "Unknown"],
            "pct": [20.0, 80.0, 5.0],
        }
    )
    zones = _corpus_mix_rows(delivery, "coarse_zone")
    assert list(zones["category"]) == ["Outside box", "Central"]
    assert list(_corpus_mix_rows(delivery, "technique")["category"]) == ["Not recorded"]
