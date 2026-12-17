"""The RQ2 chain rule (spec section 8.1): how the phase after one corner ends.

``build_chain`` walks forward from a corner through the events of one match, in ``event_index``
order, and stops at the first ending. It reads only the rows from the corner onward, a few columns
at a time, so its cost depends on the length of the chain and not on the size of the match.

Two rules of the team decision of 2026-11-30 (after G3) close gaps of the StatsBomb possession and
stoppage records. R1: the defending team's first controlled action (``is_defending_control``) ends
the chain as ``defending_control``, a lost possession, even when the ``possession_id`` stays the
corner's. And a pass with outcome ``Out`` or ``Pass Offside`` (``DEAD_BALL_PASS_OUTCOMES``), which
never carries the ``out`` flag, is a stoppage like an event that does. Since 2026-12-01 (option B)
the ``rq2`` stage applies R1 to the possession chain only: ``build_chain`` and
``build_rq2_outcomes`` take ``defending_control=False`` for the shot chains.

Values read out of the nullable ``events`` dtypes are normalised once, at the row boundary: any
null (``pd.NA``, NaN, None) becomes None and numpy scalars become Python ones, so the rule is
written against plain values.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from setpiece.config import Config

CORNER = "Corner"
HALF_END = "Half End"

# Every ``end_reason`` a chain can have, in the order of the checks of ``build_chain``.
END_REASONS = (
    "period_end", "new_corner", "restart", "defending_control", "possession_change", "time_cap",
    "goal", "stoppage", "timeline_end",
)  # fmt: skip

# R1 (team decision 2026-11-30, after G3): what counts as the defending team taking control.
TACKLE_WON_OUTCOMES = frozenset({"Won", "Success In Play"})  # ``duel.outcome`` of a won Tackle
# ``pass_outcome`` of a pass that puts the ball out of play; StatsBomb sets no ``out`` flag on it
DEAD_BALL_PASS_OUTCOMES = frozenset({"Out", "Pass Offside"})

# The columns the walk reads, in the field order of ``_Row``.
_COLUMNS = (
    "event_id", "period", "timestamp", "event_type", "team_id", "possession_id",
    "possession_team_id", "out", "foul_advantage", "pass_type", "pass_outcome", "shot_type",
    "shot_outcome", "event_details",
)  # fmt: skip


class _Row(NamedTuple):
    event_id: str | None
    period: int | None
    timestamp: str | None
    event_type: str | None
    team_id: int | None
    possession_id: int | None
    possession_team_id: int | None
    out: bool | None
    foul_advantage: bool | None
    pass_type: str | None
    pass_outcome: str | None
    shot_type: str | None
    shot_outcome: str | None
    event_details: str | None


def _scalar(value: Any) -> Any:
    """``value`` as a plain Python scalar, or None for any kind of null."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    return None if pd.isna(value) else value


def parse_timestamp(ts: str) -> float:
    """Seconds in ``"HH:MM:SS.fff"`` form."""
    hours, minutes, seconds = ts.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


@dataclass
class Restarts:
    """The event kinds that restart play after a dead ball, from the ``restart_*`` config params."""

    pass_types: list[str]
    shot_types: list[str]
    event_types: list[str]

    @classmethod
    def from_config(cls, cfg: Config) -> Restarts:
        return cls(
            list(cfg.p("restart_pass_types")),
            list(cfg.p("restart_shot_types")),
            list(cfg.p("restart_event_types")),
        )

    def match(self, row: Any) -> str | None:
        """The restart's type name, or None if ``row`` (a row, or a ``Series``) is not a restart.

        A restart is a Pass whose ``pass_type`` is in ``pass_types``, a Shot whose ``shot_type`` is
        in ``shot_types``, or an event whose ``event_type`` is in ``event_types``.
        """
        event_type = _scalar(row.event_type)
        if event_type == "Pass":
            pass_type = _scalar(row.pass_type)
            if pass_type is not None and pass_type in self.pass_types:
                return pass_type
        elif event_type == "Shot":
            shot_type = _scalar(row.shot_type)
            if shot_type is not None and shot_type in self.shot_types:
                return shot_type
        if event_type is not None and event_type in self.event_types:
            return event_type
        return None


@dataclass
class ChainResult:
    """The ``rq2_outcomes`` fields of spec 8.2 other than ``match_id`` and ``corner_event_id``."""

    last_included_event_id: str
    included_event_ids: list[str]  # the corner itself is not one of them
    n_events: int
    # null when the last included event has no time, or the corner has none and nothing is included
    sequence_duration_seconds: float | None
    end_reason: str  # one of END_REASONS
    restart_type: str | None
    restart_team: str | None  # "attacking" or "defending"
    shot_count: int  # attacking-team shots only
    first_shot_event_id: str | None
    goal: bool
    goal_event_id: str | None
    # an open-play turnover (defending control, or a new possession of the defending team), never
    # a restart
    lost_possession: bool
    penalty_awarded: bool
    opponent_action_count: int
    outcome_status: str  # "complete" or "incomplete"


def _rows_from(match_events: pd.DataFrame, start: int) -> Iterator[_Row]:
    """The rows from position ``start`` on, built one at a time (nothing past a stop is read)."""
    if start < 0:
        raise IndexError(f"corner_pos {start} is negative")
    tail = match_events.iloc[start:]
    for values in zip(*(tail[column] for column in _COLUMNS)):
        yield _Row(*map(_scalar, values))


def _is_corner_pass(e: _Row) -> bool:
    return e.event_type == "Pass" and e.pass_type == CORNER


def _is_attacking(e: _Row, attacking: int | None) -> bool:
    return attacking is not None and e.team_id == attacking


def _side(e: _Row, attacking: int | None) -> str | None:
    """``attacking`` or ``defending`` from ``e.team_id``; None if either team is unknown."""
    if e.team_id is None or attacking is None:
        return None
    return "attacking" if e.team_id == attacking else "defending"


def _elapsed(e: _Row, corner_seconds: float | None) -> float | None:
    """Seconds from the corner to ``e``, a step backwards counting as 0; None if a time is null."""
    if corner_seconds is None or e.timestamp is None:
        return None
    return max(0.0, parse_timestamp(e.timestamp) - corner_seconds)


def _detail(e: _Row, key: str) -> dict:
    """The ``key`` block of ``e.event_details`` (a JSON object), or ``{}`` if there is none."""
    if e.event_details is None:
        return {}
    details = json.loads(e.event_details)
    block = details.get(key) if isinstance(details, dict) else None
    return block if isinstance(block, dict) else {}


def _name(block: dict, key: str) -> str | None:
    """``block[key]["name"]``, the way StatsBomb names a type or outcome; None if absent."""
    value = block.get(key)
    return value.get("name") if isinstance(value, dict) else None


def _penalty_flag(e: _Row, attacking: int | None) -> bool:
    """A defending-team foul with ``foul_committed.penalty``, or an attacking one with ``foul_won``."""
    if e.event_details is None or e.team_id is None or attacking is None:
        return False
    if e.event_type == "Foul Committed" and e.team_id != attacking:
        key = "foul_committed"
    elif e.event_type == "Foul Won" and e.team_id == attacking:
        key = "foul_won"
    else:
        return False
    return _detail(e, key).get("penalty") is True


def is_defending_control(e: _Row, attacking: int | None) -> bool:
    """Whether ``e`` is the defending team taking control of the ball (R1).

    The defending team is any known team other than ``attacking``. Its controlled actions are a
    Ball Recovery not marked ``ball_recovery.recovery_failure``, a completed Pass (no
    ``pass_outcome``; restart and corner passes never get here, ``build_chain`` stops at them
    first), a Carry, and a Duel of type Tackle with outcome Won or Success In Play. Clearances,
    blocks, Interception events, failed recoveries, incomplete passes and Goal Keeper events are
    not. A keeper's catch is left out on purpose: the keeper clause of R1 moved lost_possession and
    restart counts on the real data (a held save before an injury stoppage or a half end, then a
    drop ball), not only end points, so the chain runs on to the keeper's next action.
    """
    if e.team_id is None or attacking is None or e.team_id == attacking:
        return False
    kind = e.event_type
    if kind == "Carry":
        return True
    if kind == "Pass":
        return e.pass_outcome is None
    if kind == "Ball Recovery":
        return _detail(e, "ball_recovery").get("recovery_failure") is not True
    if kind == "Duel":
        duel = _detail(e, "duel")
        return _name(duel, "type") == "Tackle" and _name(duel, "outcome") in TACKLE_WON_OUTCOMES
    return False


def _is_stoppage(e: _Row) -> bool:
    """Whether play stops after ``e``: the ``out`` flag, a pass out of play or offside (no flag),
    a foul without advantage, an Offside event."""
    return bool(
        e.out
        or (e.event_type == "Pass" and e.pass_outcome in DEAD_BALL_PASS_OUTCOMES)
        or (e.event_type == "Foul Committed" and not e.foul_advantage)
        or e.event_type == "Offside"
    )


def build_chain(
    match_events: pd.DataFrame,
    corner_pos: int,
    cap_seconds: float | None,
    restarts: Restarts,
    defending_control: bool = True,
) -> ChainResult:
    """How the phase after the corner at position ``corner_pos`` ends (spec 8.1).

    ``match_events`` is one match sorted by ``event_index`` and ``corner_pos`` the positional index
    of the corner in it. ``cap_seconds=None`` means no time cap. The checks run in the order of the
    spec: period end, new corner, restart, defending control (``is_defending_control``, whatever
    the event's ``possession_id``; skipped when ``defending_control`` is false, as for the shot
    chains of option B, decision of 2026-12-01), possession change, time cap; the event that meets
    one is left out. Then the included event may end the chain as a goal or a stoppage (the ``out`` flag, a
    pass with a ``DEAD_BALL_PASS_OUTCOMES`` outcome, a foul without advantage, an Offside).
    ``lost_possession`` is true for a defending-control ending, and for a possession change to a
    possession of the defending team.
    """
    rows = _rows_from(match_events, corner_pos)
    corner = next(rows, None)
    if corner is None:
        raise IndexError(f"corner_pos {corner_pos} is past the end of the match")
    attacking = corner.team_id
    corner_seconds = parse_timestamp(corner.timestamp) if corner.timestamp is not None else None
    # Without a possession_id on the corner, no event can be said to change possession; without
    # its team_id the attacking side is unknown, and without its period the end of the period is;
    # without its timestamp no event can be capped or timed.
    incomplete = (
        corner.possession_id is None
        or attacking is None
        or corner.period is None
        or corner_seconds is None
    )

    included: list[_Row] = []
    # The duration is that of the last included event, 0.0 while none is: unknown, never 0.0,
    # when the corner has no time to measure from.
    last_elapsed: float | None = 0.0 if corner_seconds is not None else None
    end_reason = "timeline_end"
    excluded: _Row | None = None  # the event that ended the chain, if it was left out
    for e in rows:
        if e.period != corner.period or e.event_type == HALF_END:
            end_reason, excluded = "period_end", e
            break
        if _is_corner_pass(e):
            end_reason, excluded = "new_corner", e
            break
        if restarts.match(e) is not None:  # before the possession check: restarts open a possession
            end_reason, excluded = "restart", e
            break
        # R1: StatsBomb often keeps the corner's possession_id after the defence has the ball
        if defending_control and is_defending_control(e, attacking):
            end_reason, excluded = "defending_control", e
            break
        if (
            corner.possession_id is not None
            and e.possession_id is not None
            and e.possession_id != corner.possession_id
        ):
            end_reason, excluded = "possession_change", e
            break
        elapsed = _elapsed(e, corner_seconds)
        if cap_seconds is not None and elapsed is not None and elapsed > cap_seconds:
            end_reason, excluded = "time_cap", e
            break

        included.append(e)
        last_elapsed = elapsed
        if e.possession_id is None or elapsed is None:
            incomplete = True
        if _is_attacking(e, attacking) and (
            (e.event_type == "Shot" and e.shot_outcome == "Goal") or e.event_type == "Own Goal For"
        ):
            end_reason = "goal"
            break
        if _is_stoppage(e):
            end_reason = "stoppage"
            break
    if end_reason == "timeline_end":
        incomplete = True

    # How play resumes, for a dead-ball ending only.
    restart_type = restart_team = None
    if end_reason == "restart":
        restart_type, restart_team = restarts.match(excluded), _side(excluded, attacking)
    elif end_reason == "new_corner":
        restart_type, restart_team = CORNER, _side(excluded, attacking)
    elif end_reason == "stoppage":
        for e in rows:  # the events after the stoppage; no time cap, same period
            if e.period != corner.period or e.event_type == HALF_END:
                break
            kind = CORNER if _is_corner_pass(e) else restarts.match(e)
            if kind is not None:
                restart_type, restart_team = kind, _side(e, attacking)
                break

    shots = [e for e in included if e.event_type == "Shot" and _is_attacking(e, attacking)]
    goal = end_reason == "goal"
    return ChainResult(
        last_included_event_id=included[-1].event_id if included else corner.event_id,
        included_event_ids=[e.event_id for e in included],
        n_events=len(included),
        sequence_duration_seconds=last_elapsed,
        end_reason=end_reason,
        restart_type=restart_type,
        restart_team=restart_team,
        shot_count=len(shots),
        first_shot_event_id=shots[0].event_id if shots else None,
        goal=goal,
        goal_event_id=included[-1].event_id if goal else None,
        lost_possession=(
            end_reason == "defending_control"
            or (
                end_reason == "possession_change"
                and excluded.possession_team_id is not None
                and attacking is not None
                and excluded.possession_team_id != attacking
            )
        ),
        penalty_awarded=any(_penalty_flag(e, attacking) for e in included),
        opponent_action_count=sum(
            1 for e in included if e.team_id is not None and e.team_id != attacking
        ),
        outcome_status="incomplete" if incomplete else "complete",
    )


def restarts_from(cfg: Config) -> Restarts:
    """The restart kinds named by the ``restart_*`` params of ``cfg`` (see ``Restarts.from_config``)."""
    return Restarts.from_config(cfg)


# --- the rq2_outcomes table (spec 8.2) -----------------------------------------------------------

RQ2_COLUMNS = [
    "match_id",
    "corner_event_id",
    *(field.name for field in dataclasses.fields(ChainResult)),
    "competition_id",
    "season_id",
    "team_id",
]
RQ2_DTYPES: dict[str, str] = {
    "match_id": "Int64",
    "corner_event_id": "string",
    "last_included_event_id": "string",
    "included_event_ids": "object",  # list of event_id strings
    "n_events": "Int64",
    "sequence_duration_seconds": "Float64",
    "end_reason": "string",
    "restart_type": "string",
    "restart_team": "string",
    "shot_count": "Int64",
    "first_shot_event_id": "string",
    "goal": "boolean",
    "goal_event_id": "string",
    "lost_possession": "boolean",
    "penalty_awarded": "boolean",
    "opponent_action_count": "Int64",
    "outcome_status": "string",
    "competition_id": "Int64",
    "season_id": "Int64",
    "team_id": "Int64",  # the corner taker
}
assert list(RQ2_DTYPES) == RQ2_COLUMNS


def iter_match_corners(events: pd.DataFrame) -> Iterator[tuple[pd.DataFrame, np.ndarray]]:
    """Each match of ``events`` in ``match_id`` order, with the positions of its corner passes.

    The match is sorted by ``event_index`` (stable, nulls last) and given a fresh ``RangeIndex``, so
    the positions index it directly, as ``build_chain`` expects. A corner pass is a Pass whose
    ``pass_type`` is ``Corner``; a match without one gives an empty position array. A null
    ``match_id`` is a match of its own. ``events`` itself is not modified.
    """
    for _, match in events.groupby("match_id", sort=True, dropna=False):
        match = match.sort_values("event_index", kind="stable").reset_index(drop=True)
        corners = ((match["event_type"] == "Pass") & (match["pass_type"] == CORNER)).fillna(False)
        yield match, np.flatnonzero(corners.to_numpy(dtype=bool))


def build_rq2_outcomes(
    events: pd.DataFrame,
    cap_seconds: float | None,
    restarts: Restarts,
    defending_control: bool = True,
) -> pd.DataFrame:
    """One row per corner pass of ``events``: how its phase ends (``RQ2_COLUMNS``, ``RQ2_DTYPES``).

    The matches are handled one at a time, in ``match_id`` order and within a match in
    ``event_index`` order, so a chain never reaches into another match. ``competition_id``,
    ``season_id`` and ``team_id`` (the corner taker) are those of the corner row. Nulls stay null.
    ``cap_seconds=None`` means no time cap. ``defending_control`` false leaves R1 out (see
    ``build_chain``). No corners gives an empty frame with the columns.
    """
    columns: dict[str, list] = {name: [] for name in RQ2_COLUMNS}
    chain_fields = [field.name for field in dataclasses.fields(ChainResult)]
    for match, positions in iter_match_corners(events):
        corners = match.iloc[positions]
        for pos, *ids in zip(
            positions, corners["match_id"], corners["event_id"], corners["competition_id"],
            corners["season_id"], corners["team_id"],
        ):  # fmt: skip
            match_id, event_id, competition_id, season_id, team_id = map(_scalar, ids)
            result = build_chain(match, int(pos), cap_seconds, restarts, defending_control)
            columns["match_id"].append(match_id)
            columns["corner_event_id"].append(event_id)
            for name in chain_fields:
                columns[name].append(getattr(result, name))
            columns["competition_id"].append(competition_id)
            columns["season_id"].append(season_id)
            columns["team_id"].append(team_id)
    return pd.DataFrame(
        {name: pd.Series(columns[name], dtype=RQ2_DTYPES[name]) for name in RQ2_COLUMNS}
    )


# The columns of the main rq2_outcomes table that come from the chain at possession_cap_seconds
# (team decision 2026-11-30, after G3): the two ways the defence gets the ball, an open-play loss
# and a defending restart, are measured on the same chain.
POSSESSION_COLUMNS = ["lost_possession", "restart_team", "restart_type"]


def _plain_values(series: pd.Series) -> list[Any]:
    """``series`` as a list of plain values, any null as None (so nulls compare as equal)."""
    return [_scalar(value) for value in series]


def with_possession_from(capped: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """``capped`` with ``lost_possession``, ``restart_team`` and ``restart_type`` from ``other``.

    Both are ``build_rq2_outcomes`` tables of the same events at two caps: ``capped`` at
    ``cap_seconds`` gives every other column (shots, goals, the end point, ``end_reason``, ids,
    ``outcome_status``), ``other`` at ``possession_cap_seconds`` gives the ``POSSESSION_COLUMNS``.
    The values are taken by position, never aligned on the index; the result keeps the index,
    column order and dtypes of ``capped`` and is a new frame (neither input is modified).

    ``ValueError`` unless both have the same corners (``corner_event_id``) in the same order and
    the same ``outcome_status`` for each corner, a null being equal to a null only. Nothing is
    filled or reordered.
    """
    mine, theirs = _plain_values(capped["corner_event_id"]), _plain_values(other["corner_event_id"])
    counted, counted_other = Counter(mine), Counter(theirs)
    if counted != counted_other:
        unmatched = (counted - counted_other) + (counted_other - counted)
        raise ValueError(
            f"with_possession_from: the tables have different corners ({len(mine)} and "
            f"{len(theirs)} rows; e.g. {next(iter(unmatched))!r} is not in both as often)"
        )
    if mine != theirs:
        row = next(i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b)
        raise ValueError(
            f"with_possession_from: the tables have the same corners in a different order "
            f"(row {row}: {mine[row]!r} and {theirs[row]!r})"
        )
    statuses = zip(_plain_values(capped["outcome_status"]), _plain_values(other["outcome_status"]))
    differ = [(c, a, b) for c, (a, b) in zip(mine, statuses) if a != b]
    if differ:
        corner_id, a, b = differ[0]
        raise ValueError(
            f"with_possession_from: {len(differ)} corner(s) have a different outcome_status in "
            f"the two tables (first: {corner_id!r}, {a!r} and {b!r})"
        )
    out = capped.copy()
    for column in POSSESSION_COLUMNS:
        out[column] = pd.Series(other[column].array, index=out.index).astype(capped[column].dtype)
    return out
