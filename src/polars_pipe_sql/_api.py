"""The public functions. Importing this module adds them to Polars."""

from __future__ import annotations

from typing import Any

import polars as pl

from polars_pipe_sql._parser import _split
from polars_pipe_sql._runner import _Runner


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
