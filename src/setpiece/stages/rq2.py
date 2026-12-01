"""The ``rq2`` stage: ``events`` -> ``rq2_outcomes``, one row per corner, at four time caps, and
the summaries of the main table.

The main table has the name ``rq2_outcomes``. Its ``lost_possession``, ``restart_team`` and
``restart_type`` come from the chain at ``possession_cap_seconds`` (``null``, no cap, by default:
team decision 2026-11-30, after G3), every other column (shots, goals, the end point and
``end_reason``, ``outcome_status``, the ids) from the chain at ``cap_seconds`` (15 s). An open-play
loss and a defending restart, the two ways the defence gets the ball, are thus measured on the same
chain, and a chain cut by the 15 s cap does not lose the loss or restart that ends it later. Each
``cap_sensitivity`` entry gives one more table (``rq2_outcomes_cap10``, ``rq2_outcomes_cap20``,
``rq2_outcomes_nocap`` for the default config, ``null`` meaning no cap), and these are pure
single-cap chains: every column comes from that one cap. All of them are written under
``derived/``.

R1 (the defending team's first controlled action, ``defending_control``) always ends the chain at
``possession_cap_seconds``. ``defending_control_ends_shot_chain`` says whether it also ends the
main chain and the variants; it is false (option B, decision of 2026-12-01 after the G3 spot
check), so shots, goals, the end point and ``end_reason`` run on through a brief defensive touch
of the ball and the possession chain is built once more per slice and never written. With it true,
the chain at ``possession_cap_seconds`` is the variant of the same cap when there is one (the
``nocap`` table by default, the main chain itself when it equals ``cap_seconds``, which leaves the
main table a pure ``cap_seconds`` table); otherwise it is built once more per slice and never
written.

A chain never crosses a match, so ``events`` is read one configured slice at a time and the outcomes
of the slices are stacked afterwards. Every table is rebuilt whole from the configured slices.

The summaries need ``derived/team_samples`` and ``derived/rq1_corners`` from the ``rq1`` stage
(team-seasons and matches played, delivery types and dates): ``rq2_summary``, ``rq2_sensitivity``,
``rq2_by_delivery`` and ``rq2_end_reasons``, with the figures in ``reports/figures/rq2/``. Those
two tables are read before any chain is built, and everything is computed in memory first: the
outcome tables, the four summary tables, the figures (their folder emptied just before they are
drawn) and the manifest are written only then, the manifest last. A data-dependent failure
(a missing input, a team-season or corner that the rq1 tables do not know, a corner whose
``outcome_status`` differs between the two chains of the main table) therefore leaves every
file untouched. An error raised while writing (a full disk, an SVG held open by a viewer when the
figure folder is removed, a figure that cannot be drawn) can leave new tables next to the old
manifest.

``rq2_summary`` and ``rq2_by_delivery`` read the main table, so losses and defending restarts per
corner follow the ``possession_cap_seconds`` chain, shots and goals the ``cap_seconds`` one.
``rq2_end_reasons`` (and its figure) describes the ``cap_seconds`` chain alone: ``end_reason``
with that chain's own ``restart_type`` and ``restart_team``, so a time cap never shows the restart
of a later end point, and its defending restarts can differ from ``defending_restarts_per_corner``
in ``rq2_summary``. Each variant's summary, read by ``rq2_sensitivity``, is that of its own chain.
"""

import shutil

import pandas as pd

from setpiece.config import Config
from setpiece.io import list_partitions, read_table, write_manifest, write_table
from setpiece.rq2.chains import build_rq2_outcomes, restarts_from, with_possession_from
from setpiece.rq2.figures import save_rq2_figures
from setpiece.rq2.summaries import (
    end_reason_table,
    rates_by_delivery,
    sensitivity_flags,
    summarise_rq2,
)

MAIN_TABLE = "rq2_outcomes"


def _variants(cfg: Config) -> dict[str, float | None]:
    """The table name of every cap variant, main one first, mapped to its ``cap_seconds``."""
    variants: dict[str, float | None] = {MAIN_TABLE: cfg.p("cap_seconds")}
    for cap in cfg.p("cap_sensitivity"):
        suffix = "nocap" if cap is None else f"cap{cap:g}"
        variants[f"{MAIN_TABLE}_{suffix}"] = cap
    return variants


def _counts(outcomes: pd.DataFrame) -> dict[str, int]:
    """Corners, complete chains, attacking shots and goals of one table, as plain ints."""
    return {
        "corners": len(outcomes),
        "complete": int((outcomes["outcome_status"] == "complete").sum()),
        "shots": int(outcomes["shot_count"].sum()),
        "goals": int(outcomes["goal"].sum()),
    }


def _read_rq1_inputs(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``derived/team_samples`` and ``derived/rq1_corners``; a missing one says to run rq1 first."""
    tables = []
    for name in ("team_samples", "rq1_corners"):
        try:
            tables.append(read_table(f"derived/{name}", cfg))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"derived/{name} is missing: run rq1 first") from exc
    return tables[0], tables[1]


def run_rq2(cfg: Config) -> dict[str, dict[str, int]]:
    """Write ``derived/rq2_outcomes`` and its cap variants, then the summaries of the main table.

    The main table is the ``cap_seconds`` chain with ``lost_possession``, ``restart_team`` and
    ``restart_type`` taken from the ``possession_cap_seconds`` chain (``with_possession_from``);
    the variants are single-cap chains. R1 ends the possession chain, and the others only when
    ``defending_control_ends_shot_chain`` is true. ``rq2_end_reasons`` is computed from the
    ``cap_seconds`` chain before that swap, the other summaries from the main table (see the
    module docstring).

    Returns ``{table: {corners, complete, shots, goals}}`` of the outcome tables. The ``rq2``
    manifest holds those counts, under ``slice_corners`` the number of corners of each slice
    (``"<competition>/<season>"``) and under ``summary_rows`` the rows of ``rq2_summary``,
    ``rq2_sensitivity``, ``rq2_by_delivery`` and ``rq2_end_reasons``.
    ``ValueError`` if the config has no slices, ``FileNotFoundError`` naming the slices whose
    ``events`` partition is not on disk (a read would give an empty frame, so a missing slice would
    pass for one without corners), ``FileNotFoundError`` saying to run rq1 first if ``team_samples``
    or ``rq1_corners`` is missing, ``ValueError`` from ``with_possession_from`` if a corner's
    ``outcome_status`` differs between the two chains (complete at ``cap_seconds``, incomplete at
    ``possession_cap_seconds``), and the errors of the summaries (a chain whose team-season or
    corner rq1 does not know, null ids). For each of these nothing has been written: all tables
    are computed in memory before the first write. An error raised while writing (disk, an SVG
    locked by a viewer during the removal of the figure folder, a figure that cannot be drawn) can
    leave new tables next to the old manifest, which is written last.
    """
    if not cfg.slices:
        raise ValueError("no slices configured")
    on_disk = set(list_partitions("events", cfg))
    missing = [s for s in cfg.slices if (s.competition_id, s.season_id) not in on_disk]
    if missing:
        names = ", ".join(f"{s.competition_id}/{s.season_id} ({s.name})" for s in missing)
        raise FileNotFoundError(f"no 'events' partition for the configured slice(s) {names}")
    samples, rq1 = _read_rq1_inputs(cfg)  # before minutes of chain building, not after

    restarts = restarts_from(cfg)
    variants = _variants(cfg)
    possession_cap = cfg.p("possession_cap_seconds")
    # R1 always ends the possession chain; the shot chains (main and variants) only if this says so
    shot_r1 = cfg.p("defending_control_ends_shot_chain")
    # the variant built at that cap anyway, the main chain first, if it was built with R1 too;
    # None: one more build per slice
    possession_variant = (
        next((n for n, cap in variants.items() if cap == possession_cap), None) if shot_r1 else None
    )
    pieces: dict[str, list[pd.DataFrame]] = {name: [] for name in variants}
    capped_pieces: list[pd.DataFrame] = []  # the main table before the swap, for rq2_end_reasons
    slice_corners: dict[str, int] = {}
    for slice in cfg.slices:
        events = read_table("events", cfg, [(slice.competition_id, slice.season_id)])
        built = {
            name: build_rq2_outcomes(events, cap, restarts, defending_control=shot_r1)
            for name, cap in variants.items()
        }
        if possession_variant is None:
            possession = build_rq2_outcomes(
                events, possession_cap, restarts, defending_control=True
            )
        else:
            possession = built[possession_variant]
        capped = built[MAIN_TABLE]
        capped_pieces.append(capped)
        if possession is not capped:  # the same cap leaves the main table as it is
            built[MAIN_TABLE] = with_possession_from(capped, possession)
        for name, outcomes in built.items():
            pieces[name].append(outcomes)
        # one row per corner pass whatever the cap, so any variant gives the slice's corners
        slice_corners[f"{slice.competition_id}/{slice.season_id}"] = len(capped)
        del events, built, possession  # a big league season is gigabytes; keep only the slice's
    outcomes_by_name = {
        name: pd.concat(frames, ignore_index=True) for name, frames in pieces.items()
    }
    capped_main = pd.concat(capped_pieces, ignore_index=True)
    del pieces, capped_pieces
    counts = {name: _counts(outcomes) for name, outcomes in outcomes_by_name.items()}

    summaries = {name: summarise_rq2(o, samples, cfg) for name, o in outcomes_by_name.items()}
    summary = summaries[MAIN_TABLE]
    alternatives = {
        name.removeprefix(f"{MAIN_TABLE}_"): s
        for name, s in summaries.items()
        if name != MAIN_TABLE
    }
    main = outcomes_by_name[MAIN_TABLE]
    tables = {
        "rq2_summary": summary,
        "rq2_sensitivity": sensitivity_flags(summary, alternatives),
        "rq2_by_delivery": rates_by_delivery(main, rq1, cfg),
        # the cap_seconds chain alone: a time cap never shows the restart of a later end point
        "rq2_end_reasons": end_reason_table(capped_main, samples, cfg),
    }

    # Everything is computed: from here on only writes.
    for name, outcomes in outcomes_by_name.items():
        write_table(outcomes, f"derived/{name}", cfg, None)
    for name, table in tables.items():
        write_table(table, f"derived/{name}", cfg, None)
    fig_dir = cfg.reports_dir / "figures" / "rq2"
    try:
        shutil.rmtree(fig_dir)  # no figure of an earlier run outlives this one; a locked one raises
    except FileNotFoundError:
        pass
    save_rq2_figures(summary, tables["rq2_end_reasons"], rq1, cfg, fig_dir)

    summary_rows = {name: len(table) for name, table in tables.items()}
    write_manifest(
        "rq2", cfg, {**counts, "slice_corners": slice_corners, "summary_rows": summary_rows}
    )
    return counts
