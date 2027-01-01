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
_QUALIFIED = rf"{_IDENT}(?:\s*\.\s*{_IDENT})*"
_PASSTHROUGH = re.compile(r"(?:WHERE|ORDER\s+BY|LIMIT|OFFSET)\b", re.I)
_JOIN = re.compile(
    r"(?:(?:INNER|LEFT|RIGHT|FULL|CROSS|SEMI|ANTI|OUTER|NATURAL)\s+)*JOIN\b", re.I
)
_SET_OPERATION = re.compile(r"((?:UNION|INTERSECT|EXCEPT)\b[\w\s]*)(.*)", re.I | re.S)
_ORDER_SUFFIX = re.compile(
    r"(?<!\bAS)(?<!\s)\s+"
    r"((?:ASC|DESC)(?:\s+NULLS\s+(?:FIRST|LAST))?|NULLS\s+(?:FIRST|LAST))$",
    re.I,
)
_GROUPING_SETS = re.compile(r"(?:ROLLUP|CUBE|GROUPING\s+SETS)\s*(?=\()", re.I)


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


def _has_pipe(sql: str) -> bool:
    return any(token == "|>" for token, _ in _tokens(sql))


def _in_parentheses(sql: str) -> bool:
    """Whether one pair of parentheses encloses the whole text."""
    depths = [depth for _, depth in _tokens(sql)]
    return sql.startswith("(") and depths[-1] == 0 and 0 not in depths[:-1]


def _split_with(sql: str) -> tuple[list[str], str]:
    """Split ``WITH a AS (...), ... query`` into its definitions and the query."""
    tokens = list(_tokens(sql))
    if tokens[0][0].upper() != "WITH":
        return [], sql
    for i, (token, depth) in enumerate(tokens):
        if depth == 0 and token.upper() in ("SELECT", "FROM", "VALUES"):
            definitions = "".join(t for t, _ in tokens[1:i])
            return _split_items(definitions), "".join(t for t, _ in tokens[i:])
    msg = "expected SELECT, FROM or VALUES after the WITH clause"
    raise SQLInterfaceError(msg)


def _split_group_by(sql: str) -> tuple[str, str, bool]:
    """Split ``aggregates GROUP [AND ORDER] BY keys``, noting if it also orders."""
    tokens = list(_tokens(sql))
    for i, (token, depth) in enumerate(tokens):
        if depth == 0 and token.upper() == "GROUP":
            before, after = ("".join(t for t, _ in part) for part in (tokens[:i], tokens[i:]))
            match = re.match(r"GROUP(\s+AND\s+ORDER)?\s+BY\b", after, re.I)
            if match:
                return before, after[match.end() :], match[1] is not None
    return sql, "", False


def _split_order_suffix(sql: str) -> tuple[str, str | None]:
    match = _ORDER_SUFFIX.search(sql)
    return (sql[: match.start()], match[1]) if match else (sql, None)


def _identifier(sql: str) -> str:
    if not re.fullmatch(_IDENT, sql):
        msg = f"expected a name in the pipe query, found: {sql!r}"
        raise SQLInterfaceError(msg)
    return sql[1:-1].replace('""', '"') if sql.startswith('"') else sql


def _head_alias(sql: str) -> str | None:
    """The name of the table in ``FROM table [AS] alias``; None for anything else."""
    match = re.match(r"FROM\b\s*(.*)", sql, re.I | re.S)
    if match is None:
        return None
    table = match[1]
    if re.fullmatch(_IDENT, table):
        return table
    match = re.fullmatch(rf"(.*?)\s*(?:\bAS\b\s*)?({_IDENT})", table, re.I | re.S)
    if match and (re.fullmatch(_QUALIFIED, match[1]) or _in_parentheses(match[1])):
        return match[2]
    return None


def _renames(args: str) -> dict[str, str]:
    names = {}
    for item in _split_items(args):
        match = re.fullmatch(rf"({_IDENT})\s+(?:AS\s+)?({_IDENT})", item, re.I)
        if match is None or match[2].upper() == "AS":
            msg = f"expected `old AS new` in the RENAME step, found: {item!r}"
            raise SQLInterfaceError(msg)
        names[_identifier(match[1])] = _identifier(match[2])
    return names


def _assignments(args: str) -> dict[str, str]:
    values = {}
    for item in _split_items(args):
        column, *value = _split(item, "=")
        if not value:
            msg = f"expected `column = value` in the SET step, found: {item!r}"
            raise SQLInterfaceError(msg)
        values[column] = "=".join(value)
    return values


def _extended_names(args: str) -> set[str]:
    """Names that an EXTEND step gives to its columns."""
    matches = (re.search(rf"[\w)\]\"']\s+({_IDENT})$", item) for item in _split_items(args))
    return {_identifier(match[1]) for match in matches if match}


def _grouping_columns(sql: str) -> Iterator[str]:
    """The columns inside ROLLUP, CUBE or GROUPING SETS, in order."""
    for item in _split_items(_GROUPING_SETS.sub("", sql, count=1)[1:-1]):
        if _GROUPING_SETS.match(item) or _in_parentheses(item):
            yield from _grouping_columns(item)
        elif re.fullmatch(_QUALIFIED, item):
            yield item
        else:
            msg = f"expected a column in {sql!r}, found: {item!r}; add it with EXTEND first"
            raise SQLInterfaceError(msg)


def _aggregate(args: str, source: str) -> str:
    aggregates, group_by, ordered = _split_group_by(args)
    columns: list[str] = []
    keys: list[str] = []
    order: list[str] = []

    for item in _split_items(group_by):
        column, suffix = _split_order_suffix(item)
        key = _split(column, "AS")[0]
        keys.append(key)
        if key.isdigit() or key.upper() == "ALL":  # a number would be a constant
            msg = f"GROUP BY {key} is not supported in a pipe AGGREGATE step"
            raise SQLInterfaceError(msg)
        if _GROUPING_SETS.match(key) or key == "()":
            if ordered or suffix or column != key:
                msg = f"{key} can't have an alias or an order; add an ORDER BY step"
                raise SQLInterfaceError(msg)
            columns += (c for c in _grouping_columns(key) if c not in columns)
            continue
        if _in_parentheses(key) and len(_split_items(key[1:-1])) > 1:
            msg = f"grouping by the tuple {key} is not supported"
            raise SQLInterfaceError(msg)
        if column not in columns:
            columns.append(column)
        if ordered or suffix:
            order.append(f"{columns.index(column) + 1} {suffix or ''}")

    for item in _split_items(aggregates):
        column, suffix = _split_order_suffix(item)
        columns.append(column)
        if suffix:
            order.append(f"{len(columns)} {suffix}")

    sql = f"SELECT {', '.join(columns)} FROM {source}"
    if keys:
        sql += f" GROUP BY {', '.join(keys)}"
    if order:
        sql += f" ORDER BY {', '.join(order)}"
    return sql


def _check_references(sql: str, alias: str, changed: set[str]) -> None:
    """Reject ``alias.column`` if a step has changed that column.

    In pipe syntax a table name keeps meaning the rows as they were when they were
    named, and those values are no longer available.
    """
    changed = {name.lower() for name in changed}
    tokens = [token for token, _ in _tokens(sql) if not token.isspace()]
    for table, dot, column in zip(tokens, tokens[1:], tokens[2:]):
        if table.lower() == alias.lower() and dot == "." and column.strip('"').lower() in changed:
            msg = (
                f"{table}.{column} means the value before an earlier pipe step changed it, which"
                f" is not supported; use {column}, or name the current table with `|> AS {alias}`"
            )
            raise SQLInterfaceError(msg)


class _Runner:
    """Runs a query, replacing each pipe query inside it with a registered table."""

    def __init__(self, ctx: pl.SQLContext[Any]) -> None:
        self._ctx = ctx
        self._count = 0

    def run(self, sql: str) -> pl.LazyFrame:
        if not _has_pipe(sql):
            return self._ctx.execute(sql, eager=False)

        outer: dict[str, pl.LazyFrame] = {}  # tables hidden by this query's WITH names
        local: list[str] = []
        try:
            definitions, body = _split_with("".join(token for token, _ in _tokens(sql)).strip())
            self._define(definitions, outer, local)
            head, *steps = _split(body, "|>")
            if not steps:
                return self._ctx.execute(self._resolve(head), eager=False)
            if not re.match(r"(?:SELECT|FROM|VALUES)\b|\(", head, re.I):
                msg = f"a pipe query must start with FROM or SELECT, found: {head!r}"
                raise SQLInterfaceError(msg)
            steps[-1] = steps[-1].rstrip("; \t\r\n")

            head = self._resolve(head)
            lf = self._ctx.execute(head, eager=False)
            alias = _head_alias(head)
            changed: set[str] = set()  # columns changed since the table got its alias
            for step in steps:
                parsed = re.fullmatch(r"(\w+)\s*(.*)", step, re.S)
                if parsed is None:
                    msg = f"expected a pipe operator after |>, found: {step!r}"
                    raise SQLInterfaceError(msg)
                operator, args = parsed[1].upper(), parsed[2]
                if operator == "AS":
                    _identifier(args)
                    alias, changed = args, set()
                elif operator == "WITH":
                    self._define(_split_items(args), outer, local)
                else:
                    step = self._resolve(step)
                    if alias:
                        _check_references(step, alias, changed)
                    lf = self._step(lf, step, alias, changed)
                    # These produce a new table, so the old name stops applying.
                    if operator in ("SELECT", "AGGREGATE", "PIVOT", "UNPIVOT"):
                        alias = None
            return lf
        finally:
            for name in local:
                self._ctx.unregister(name)
            for name, frame in outer.items():
                self._ctx.register(name, frame)

    def _step(
        self, lf: pl.LazyFrame, step: str, alias: str | None, changed: set[str]
    ) -> pl.LazyFrame:
        operator, args = re.fullmatch(r"(\w+)\s*(.*)", step, re.S).groups()  # type: ignore[union-attr]
        operator = operator.upper()

        if operator == "DROP":
            columns = [_identifier(column) for column in _split_items(args)]
            changed.update(columns, "*")
            return lf.drop(columns, strict=True)
        if operator == "RENAME":
            names = _renames(args)
            changed.update(names, names.values(), "*")
            return lf.rename(names, strict=True)
        if match := _SET_OPERATION.match(step):
            operation, queries = match.groups()
            items = _split_items(queries) if queries.startswith("(") else [queries]
            if len(items) > 1 and not all(_in_parentheses(item) for item in items):
                msg = f"each query after {operation.strip()} must be in parentheses"
                raise SQLInterfaceError(msg)
            for item in items:
                sql = f"SELECT * FROM {self._register(lf)} {operation} {item}"
                lf = self._ctx.execute(sql, eager=False)
            return lf

        table = self._register(lf)
        source = f"{table} AS {alias}" if alias else table
        if _PASSTHROUGH.match(step):
            sql = f"SELECT * FROM {source} {step}"
        elif _JOIN.match(step):
            changed.add("*")
            sql = f"SELECT * FROM {source} {step}"
        elif operator == "SELECT":
            sql = f"SELECT {args} FROM {source}"
        elif operator == "EXTEND":
            changed.update(_extended_names(args), "*")
            sql = f"SELECT *, {args} FROM {source}"
        elif operator == "SET":
            values = _assignments(args)
            changed.update(map(_identifier, values), "*")
            replacements = ", ".join(f"({value}) AS {column}" for column, value in values.items())
            sql = f"SELECT * REPLACE ({replacements}) FROM {source}"
        elif operator == "AGGREGATE":
            sql = _aggregate(args, source)
        elif operator == "DISTINCT" and not args:
            sql = f"SELECT DISTINCT * FROM {source}"
        elif operator in ("PIVOT", "UNPIVOT"):
            sql = f"SELECT * FROM {table} {step}"
        else:
            msg = f"unsupported pipe operator: {operator}"
            raise SQLInterfaceError(msg)
        return self._ctx.execute(sql, eager=False)

    def _register(self, lf: pl.LazyFrame) -> str:
        self._count += 1
        name = f"__pipe_{self._count}__"
        self._ctx.register(name, lf)
        return name

    def _define(
        self, definitions: list[str], outer: dict[str, pl.LazyFrame], local: list[str]
    ) -> None:
        """Register WITH tables, remembering any table that they hide."""
        for definition in definitions:
            match = re.match(_IDENT, definition)
            if match is None or re.match(r"RECURSIVE\s+(?!AS\b)", definition, re.I):
                msg = f"unsupported WITH definition: {definition!r}"
                raise SQLInterfaceError(msg)
            sql = f"WITH {self._resolve(definition)} SELECT * FROM {match[0]}"
            lf = self._ctx.execute(sql, eager=False)
            name = _identifier(match[0])
            for table in self._ctx.tables():
                if table.lower() == name.lower():  # Polars ignores case in table names
                    if table in local:
                        local.remove(table)
                    else:
                        outer[table] = self._ctx.execute(f'SELECT * FROM "{table}"', eager=False)
                    self._ctx.unregister(table)
            self._ctx.register(name, lf)
            local.append(name)

    def _resolve(self, sql: str) -> str:
        """Replace every pipe query in parentheses with a query on its result."""
        if not _has_pipe(sql):
            return "".join(token for token, _ in _tokens(sql))
        result, tokens = "", list(_tokens(sql))
        i = 0
        while i < len(tokens):
            token, depth = tokens[i]
            result += token
            i += 1
            if token != "(":
                continue
            end = next((j for j in range(i, len(tokens)) if tokens[j][1] < depth), len(tokens))
            content = "".join(t for t, _ in tokens[i:end]).strip()
            is_query = len(_split(content, "|>")) > 1 or re.match(r"WITH\b", content, re.I)
            if is_query and _has_pipe(content):
                result += f"SELECT * FROM {self._register(self.run(content))}"
            else:
                result += self._resolve(content)
            i = end
        return result


def pipe_sql(query: str, /, *, eager: bool = False, **frames: Any) -> Any:
    """Run a SQL query that may use pipe syntax.

    Tables are looked up in ``frames`` first, then among the caller's variables,
    as in ``pl.sql``. Returns a LazyFrame, or a DataFrame if ``eager`` is true.

    >>> df = pl.DataFrame({"x": [1, 2, 3]})
    >>> pipe_sql("FROM df |> WHERE x > 1 |> AGGREGATE SUM(x) AS s", eager=True).item()
    5
    """
    lf = _Runner(pl.SQLContext(frames, register_globals=True)).run(query)
    return lf.collect() if eager else lf


class _FramePipeSQL:
    """``frame.pipe_sql(query)``: the frame is the table ``self``, as in ``df.sql``."""

    def __init__(self, frame: pl.DataFrame | pl.LazyFrame) -> None:
        self._frame = frame

    def __call__(self, query: str, /, **frames: Any) -> Any:
        """Run a pipe query on this frame; it may start with ``|>`` directly."""
        if _split(query, "|>")[0] == "":
            query = f"FROM self {query}"
        lf = _Runner(pl.SQLContext({**frames, "self": self._frame})).run(query)
        return lf.collect() if isinstance(self._frame, pl.DataFrame) else lf


# If Polars ever ships its own `pipe_sql`, leave it alone.
if not hasattr(pl.DataFrame, "pipe_sql"):
    pl.api.register_dataframe_namespace("pipe_sql")(_FramePipeSQL)
if not hasattr(pl.LazyFrame, "pipe_sql"):
    pl.api.register_lazyframe_namespace("pipe_sql")(_FramePipeSQL)
if not hasattr(pl, "pipe_sql"):
    pl.pipe_sql = pipe_sql  # type: ignore[attr-defined]
