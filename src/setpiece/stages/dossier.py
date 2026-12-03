"""Generate the approved team-season dossiers and an index."""

import re
import unicodedata

from setpiece.config import Config
from setpiece.coverage import TEAM_KEY
from setpiece.dossier.context import build_context
from setpiece.dossier.render import render_dossier, render_index
from setpiece.io import write_manifest

NO_DOSSIER_TEAMS = "no dossier teams selected (gate G5)"


class NoDossierTeams(ValueError):
    """No team-seasons have been approved at G5."""


def _slug(value: str) -> str:
    text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def run_dossier(cfg: Config) -> dict:
    if not cfg.dossier_teams:
        raise NoDossierTeams(NO_DOSSIER_TEAMS)
    entries = []
    documents = {}
    for selection in cfg.dossier_teams:
        key = [selection[name] for name in TEAM_KEY]
        ctx = build_context(cfg, *key)
        header = ctx["header"]
        team = _slug(header["team_name"] or "") or f"team-{key[-1]}"
        filename = f"{team}_{key[0]}-{key[1]}.html"
        if filename in documents:
            raise ValueError(f"duplicate dossier filename: {filename}")
        documents[filename] = render_dossier(ctx)
        entries.append({**header, "filename": filename})
    documents["index.html"] = render_index(entries)
    out = cfg.reports_dir / "dossiers"
    out.mkdir(parents=True, exist_ok=True)
    for filename, html in documents.items():
        (out / filename).write_text(html, encoding="utf-8")
    counts = {"dossiers": len(entries), "files": list(documents)}
    write_manifest("dossier", cfg, counts)
    return counts
