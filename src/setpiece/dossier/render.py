"""Render dossiers and their index using the package's local templates."""

from jinja2 import Environment, PackageLoader, select_autoescape

_ENV = Environment(
    loader=PackageLoader("setpiece.dossier"),
    autoescape=select_autoescape(enabled_extensions=("j2",)),
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_dossier(ctx: dict) -> str:
    return _ENV.get_template("dossier.html.j2").render(**ctx)


def render_index(entries: list[dict]) -> str:
    return _ENV.get_template("index.html.j2").render(entries=entries)
