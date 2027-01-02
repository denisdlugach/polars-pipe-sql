"""Splits pipe query text into steps, and reads the names and lists inside them."""

from __future__ import annotations

import re
from collections.abc import Iterator

from polars.exceptions import SQLInterfaceError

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
