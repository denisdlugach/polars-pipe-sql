"""Pipe syntax (``|>``) for Polars SQL.

Each pipe step becomes one ordinary Polars query over the previous step's
LazyFrame. Steps therefore apply in exactly the order they are written, and every
expression is parsed by Polars itself rather than translated from another dialect.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import polars as pl
from polars.exceptions import SQLInterfaceError

__all__ = ["pipe_sql"]

_CURRENT = "__pipe__"  # table name that holds the previous step's result

_TOKEN = re.compile(
    r"""
      [eE]'(?:[^'\\]|\\.|'')*'                                  # escape string
    | '(?:[^']|'')*' | "(?:[^"]|"")*" | `[^`]*`                 # quoted
    | \$(?P<tag>\w*)\$.*?\$(?P=tag)\$                           # dollar-quoted
    | --[^\n]* | /\*.*?\*/                                      # comments
    | \|> | \w+ | \s+ | .
    """,
    re.S | re.X,
)
_IDENT = r'(?:\w+|"(?:[^"]|"")+")'
_PASSTHROUGH = re.compile(
    r"(?:WHERE|ORDER\s+BY|LIMIT|OFFSET|UNION|INTERSECT|EXCEPT"
    r"|(?:(?:INNER|LEFT|RIGHT|FULL|CROSS|SEMI|ANTI|OUTER|NATURAL)\s+)*JOIN)\b",
    re.I,
)


def _tokens(sql: str) -> Iterator[tuple[str, int]]:
    """Yield (token, bracket depth), with each comment replaced by a space."""
    depth = 0
    for match in _TOKEN.finditer(sql):
        token = match[0]
        if token.startswith(("--", "/*")):
            token = " "
        depth += (token in "([{") - (token in ")]}")
        yield token, depth


def _split(sql: str, separator: str) -> list[str]:
    """Split on a token, ignoring it in brackets, strings and comments."""
    parts = [""]
    for token, depth in _tokens(sql):
        if depth == 0 and token.upper() == separator:
            parts.append("")
        else:
            parts[-1] += token
    return [part.strip() for part in parts]


def _split_items(sql: str) -> list[str]:
    return [item for item in _split(sql, ",") if item]


def _split_group_by(sql: str) -> tuple[str, str | None]:
    """Split ``aggregates GROUP BY keys``; keys are None if there is no GROUP BY."""
    tokens = list(_tokens(sql))
    for i, (token, depth) in enumerate(tokens):
        if depth == 0 and token.upper() == "GROUP":
            for j in range(i + 1, len(tokens)):
                if not tokens[j][0].isspace():
                    if tokens[j][0].upper() == "BY":
                        before = "".join(t for t, _ in tokens[:i])
                        return before, "".join(t for t, _ in tokens[j + 1 :])
                    break
    return sql, None


def _split_cte(sql: str) -> tuple[str, str]:
    """Split a leading ``WITH ...`` from the query that follows it."""
    if not re.match(r"WITH\b", sql, re.I):
        return "", sql
    tokens = list(_tokens(sql))
    for i, (token, depth) in enumerate(tokens):
        if depth == 0 and token.upper() in ("SELECT", "FROM", "VALUES"):
            prefix = "".join(t for t, _ in tokens[:i])
            return prefix, "".join(t for t, _ in tokens[i:])
    return "", sql


def _identifier(sql: str) -> str:
    if not re.fullmatch(_IDENT, sql):
        msg = f"expected a column name in the pipe step, found: {sql!r}"
        raise SQLInterfaceError(msg)
    return sql[1:-1].replace('""', '"') if sql.startswith('"') else sql


def _aggregate(args: str, source: str) -> str:
    aggregates, group_by = _split_group_by(args)
    if group_by is None:
        return f"SELECT {aggregates} FROM {source}"

    columns, keys = _split_items(group_by), []
    for column in columns:
        key = _split(column, "AS")[0]
        # As written these would group by a constant, or need a different output.
        if key.isdigit() or re.match(r"(ALL$|(ROLLUP|CUBE|GROUPING)\b)", key, re.I):
            msg = f"GROUP BY {key} is not supported in a pipe AGGREGATE step"
            raise SQLInterfaceError(msg)
        keys.append(key)
    select = ", ".join([*columns, *_split_items(aggregates)])
    return f"SELECT {select} FROM {source} GROUP BY {', '.join(keys)}"


def _set(args: str, source: str) -> str:
    replacements = []
    for assignment in _split_items(args):
        column, *value = _split(assignment, "=")
        if not value:
            msg = f"expected `column = value` in the SET step, found: {assignment!r}"
            raise SQLInterfaceError(msg)
        replacements.append(f"({'='.join(value)}) AS {column}")
    return f"SELECT * REPLACE ({', '.join(replacements)}) FROM {source}"


def _run(ctx: pl.SQLContext[Any], query: str) -> pl.LazyFrame:
    head, *steps = _split(query, "|>")
    if steps:
        steps[-1] = steps[-1].rstrip("; \t\r\n")

    lf = ctx.execute(head, eager=False)
    # Steps can refer to the WITH tables too, so each one repeats the prefix.
    cte, body = _split_cte(head)
    match = re.fullmatch(rf"FROM\s+({_IDENT})(?:\s+(?:AS\s+)?({_IDENT}))?", body.strip(), re.I)
    alias = (match[2] or match[1]) if match else None

    for step in steps:
        parsed = re.fullmatch(r"(\w+)\s*(.*)", step, re.S)
        if parsed is None:
            msg = f"expected a pipe operator after |>, found: {step!r}"
            raise SQLInterfaceError(msg)
        operator, args = parsed[1].upper(), parsed[2]
        source = f"{_CURRENT} AS {alias}" if alias else _CURRENT

        if operator == "AS":
            _identifier(args)
            alias = args
            continue
        if operator == "DROP":
            lf = lf.drop([_identifier(c) for c in _split_items(args)], strict=True)
            continue
        if operator == "RENAME":
            pairs = [_split(item, "AS") for item in _split_items(args)]
            if any(len(pair) != 2 for pair in pairs):
                msg = f"expected `old AS new` in the RENAME step, found: {args!r}"
                raise SQLInterfaceError(msg)
            names = {_identifier(old): _identifier(new) for old, new in pairs}
            lf = lf.rename(names, strict=True)
            continue

        if _PASSTHROUGH.match(step):
            sql = f"SELECT * FROM {source} {step}"
        elif operator == "EXTEND":
            sql = f"SELECT *, {args} FROM {source}"
        elif operator == "SET":
            sql = _set(args, source)
        elif operator == "DISTINCT" and not args:
            sql = f"SELECT DISTINCT * FROM {source}"
        # The steps below produce a new table, so the old table name stops applying.
        elif operator == "SELECT":
            sql, alias = f"SELECT {args} FROM {source}", None
        elif operator == "AGGREGATE":
            sql, alias = _aggregate(args, source), None
        elif operator in ("PIVOT", "UNPIVOT"):
            sql, alias = f"SELECT * FROM {_CURRENT} {step}", None
        else:
            msg = f"unsupported pipe operator: {operator}"
            raise SQLInterfaceError(msg)

        ctx.register(_CURRENT, lf)
        lf = ctx.execute(f"{cte} {sql}", eager=False)
    return lf


def pipe_sql(query: str, /, *, eager: bool = False, **frames: Any) -> Any:
    """Run a SQL query that may use pipe syntax.

    Tables are looked up in ``frames`` first, then among the caller's variables,
    as in ``pl.sql``. Returns a LazyFrame, or a DataFrame if ``eager`` is true.

    >>> df = pl.DataFrame({"x": [1, 2, 3]})
    >>> pipe_sql("FROM df |> WHERE x > 1 |> AGGREGATE SUM(x) AS s", eager=True).item()
    5
    """
    lf = _run(pl.SQLContext(frames, register_globals=True), query)
    return lf.collect() if eager else lf


class _FramePipeSQL:
    """``frame.pipe_sql(query)``: the frame is the table ``self``, as in ``df.sql``."""

    def __init__(self, frame: pl.DataFrame | pl.LazyFrame) -> None:
        self._frame = frame

    def __call__(self, query: str, /, **frames: Any) -> Any:
        """Run a pipe query on this frame; it may start with ``|>`` directly."""
        if _split(query, "|>")[0] == "":
            query = f"FROM self {query}"
        lf = _run(pl.SQLContext({**frames, "self": self._frame}), query)
        return lf.collect() if isinstance(self._frame, pl.DataFrame) else lf


# If Polars ever ships its own `pipe_sql`, leave it alone.
if not hasattr(pl.DataFrame, "pipe_sql"):
    pl.api.register_dataframe_namespace("pipe_sql")(_FramePipeSQL)
if not hasattr(pl.LazyFrame, "pipe_sql"):
    pl.api.register_lazyframe_namespace("pipe_sql")(_FramePipeSQL)
if not hasattr(pl, "pipe_sql"):
    pl.pipe_sql = pipe_sql  # type: ignore[attr-defined]
