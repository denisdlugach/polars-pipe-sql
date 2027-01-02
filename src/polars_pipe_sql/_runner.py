"""Runs a pipe query on Polars.

Each pipe step becomes one ordinary Polars query over the previous step's
LazyFrame. Steps therefore apply in exactly the order they are written, and every
expression is parsed by Polars itself rather than translated from another dialect.
"""

from __future__ import annotations

import re
from typing import Any

import polars as pl
from polars.exceptions import SQLInterfaceError

from polars_pipe_sql._parser import (
    _GROUPING_SETS,
    _IDENT,
    _assignments,
    _extended_names,
    _grouping_columns,
    _has_pipe,
    _head_alias,
    _identifier,
    _in_parentheses,
    _renames,
    _split,
    _split_group_by,
    _split_items,
    _split_order_suffix,
    _split_with,
    _tokens,
)

_PASSTHROUGH = re.compile(r"(?:WHERE|ORDER\s+BY|LIMIT|OFFSET)\b", re.I)
_JOIN = re.compile(
    r"(?:(?:INNER|LEFT|RIGHT|FULL|CROSS|SEMI|ANTI|OUTER|NATURAL)\s+)*JOIN\b", re.I
)
_SET_OPERATION = re.compile(r"((?:UNION|INTERSECT|EXCEPT)\b[\w\s]*)(.*)", re.I | re.S)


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
