import hashlib
from dataclasses import replace

import pandas as pd

from setpiece.sources import Fetcher


def hash_dir(path):
    digest = hashlib.sha256()
    for table in sorted(path.glob("*.parquet")):
        digest.update(table.name.encode())
        digest.update(pd.read_parquet(table).to_csv(index=False).encode())
    return digest.hexdigest()


def test_two_runs_identical(cfg_tmp_one_slice, fake_session_with_fixtures, capsys):
    from setpiece.stages.all import run_all

    cfg = replace(cfg_tmp_one_slice, dossier_teams=[])
    fetcher = Fetcher(cfg, fake_session_with_fixtures)
    assert run_all(cfg, fetcher) == 0
    first = hash_dir(cfg.processed_dir / "derived")
    assert run_all(cfg, fetcher) == 0
    assert hash_dir(cfg.processed_dir / "derived") == first
    assert "no dossier teams selected (gate G5)" in capsys.readouterr().err
    candidates = pd.read_csv(cfg.reports_dir / "coverage_candidates.csv")
    assert not candidates.forecast_supported.any()
    assert (cfg.paper_dir / "tables" / "rq3_k_selection.tex").is_file()
