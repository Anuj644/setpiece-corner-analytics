"""Run the complete pipeline in dependency order."""

import sys

from setpiece.config import Config, expand_slices
from setpiece.coverage import run_coverage
from setpiece.paper_assets import run_paper_assets
from setpiece.qa import run_qa
from setpiece.sources import Fetcher
from setpiece.stages.dossier import NoDossierTeams, run_dossier
from setpiece.stages.forecast import run_forecast
from setpiece.stages.ingest import run_fetch, run_ingest
from setpiece.stages.rq1 import run_rq1
from setpiece.stages.rq2 import run_rq2
from setpiece.stages.rq3 import run_rq3


def run_all(cfg: Config, fetcher: Fetcher | None = None) -> int:
    """Refresh each dependency and stop on failure. An empty G5 selection is a warning."""
    print("setpiece all: fetch", flush=True)
    run_fetch(cfg, fetcher)
    if cfg.catalogue_pending:
        cfg = expand_slices(cfg)
    print("setpiece all: ingest", flush=True)
    run_ingest(cfg, fetcher)
    print("setpiece all: qa", flush=True)
    qa = run_qa(cfg)
    if qa.errors:
        for error in qa.errors:
            print(f"qa error: {error}", file=sys.stderr)
        return 1
    for name, run in (
        ("rq1", run_rq1),
        ("forecast", run_forecast),
        ("rq2", run_rq2),
        ("rq3", run_rq3),
        ("coverage", run_coverage),
        ("dossier", run_dossier),
        ("paper-assets", run_paper_assets),
    ):
        print(f"setpiece all: {name}", flush=True)
        try:
            run(cfg)
        except NoDossierTeams as exc:
            print(f"warning: {exc}", file=sys.stderr)
    return 0
