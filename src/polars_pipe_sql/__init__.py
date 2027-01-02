"""Pipe syntax (``|>``) for Polars SQL.

Importing this package adds ``pl.pipe_sql``, ``df.pipe_sql`` and ``lf.pipe_sql``.
"""

from polars_pipe_sql._api import pipe_sql

__all__ = ["pipe_sql"]
