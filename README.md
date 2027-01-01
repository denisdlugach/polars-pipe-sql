# polars-pipe-sql

[![Tests](https://github.com/denisdlugach/polars-pipe-sql/actions/workflows/tests.yml/badge.svg)](https://github.com/denisdlugach/polars-pipe-sql/actions/workflows/tests.yml)

Pipe syntax (`|>`) for [Polars](https://pola.rs) SQL.

This is an unofficial package. It is not affiliated with or endorsed by Polars or Google.

```python
import polars as pl
import polars_pipe_sql  # adds pl.pipe_sql, df.pipe_sql and lf.pipe_sql

sales = pl.DataFrame({
    "region": ["north", "north", "south", "south"],
    "quarter": ["Q1", "Q2", "Q1", "Q2"],
    "amount": [10, 20, 30, 40],
})

pl.pipe_sql("""
    FROM sales
    |> WHERE amount > 10
    |> AGGREGATE SUM(amount) AS total GROUP BY region
    |> ORDER BY total DESC
""", eager=True)
```

```
shape: (2, 2)
┌────────┬───────┐
│ region ┆ total │
│ ---    ┆ ---   │
│ str    ┆ i64   │
╞════════╪═══════╡
│ south  ┆ 70    │
│ north  ┆ 20    │
└────────┴───────┘
```

Polars parses `|>` but rejects it with `pipe operators are not supported`, and it has
no plugin hook for SQL syntax. This package runs each pipe step as an ordinary Polars
query over the previous step's LazyFrame. Steps apply in the order you write them,
queries stay lazy, and filters and column selections still reach the scan.

## Install

```
pip install polars-pipe-sql
```

It needs Python 3.11 and Polars 2.2.0, or later. Earlier versions lack some of the SQL it relies on.

## Usage

`pl.pipe_sql(query, eager=False, **frames)` finds tables among your variables, as
`pl.sql` does, or in the keyword arguments. It returns a LazyFrame unless `eager=True`.

`df.pipe_sql(query, **frames)` runs on one frame. The query can start with `|>`, or
with `FROM self`. Pass any other tables by keyword. A DataFrame gives a DataFrame and a
LazyFrame gives a LazyFrame.

```python
regions = pl.DataFrame({"region": ["north", "south"], "manager": ["Ana", "Bo"]})

sales.pipe_sql("|> JOIN regions USING (region) |> SELECT manager, amount", regions=regions)
sales.lazy().pipe_sql("|> PIVOT(SUM(amount) FOR quarter IN ('Q1', 'Q2'))").collect()
```

If you would rather not use an attribute added to `pl`, import the function:

```python
from polars_pipe_sql import pipe_sql
```

`pl.sql` and `SQLContext` are not changed.

## Operators

| Operator | Notes |
|---|---|
| `WHERE`, `ORDER BY`, `LIMIT [OFFSET]` | |
| `SELECT [DISTINCT]`, `DISTINCT` | |
| `EXTEND expr AS name` | Adds columns. Use `SET` to replace one. |
| `SET col = expr`, `DROP col`, `RENAME old [AS] new` | A column that doesn't exist is an error. |
| `AGGREGATE ... [GROUP BY ...]` | Grouping columns come first. Keys can have aliases. |
| `[INNER \| LEFT \| ...] JOIN` | |
| `UNION`, `INTERSECT`, `EXCEPT` | Takes one or more queries: `UNION ALL (q1), (q2)`. |
| `WITH name AS (...)` | Names a query for later steps. |
| `PIVOT`, `UNPIVOT` | `PIVOT` needs a literal list of values. |
| `AS name` | Names the current table for later steps. |

`AGGREGATE` can also sort. Use `GROUP AND ORDER BY`, or put `ASC` or `DESC` on a grouping
column or an aggregate. It accepts `ROLLUP`, `CUBE` and `GROUPING SETS` of plain columns.

```python
sales.pipe_sql("|> AGGREGATE SUM(amount) AS total DESC GROUP BY region")
```

Subqueries and `WITH` queries can use pipes too:

```python
sales.pipe_sql("""
    |> WHERE amount > (FROM self |> AGGREGATE AVG(amount) AS a)
    |> JOIN (FROM regions |> WHERE manager <> 'Ana') AS r USING (region)
    |> SELECT manager, amount
""", regions=regions)
```

## Differences from GoogleSQL

Expressions are Polars SQL, so its functions, types and defaults apply. For example,
NULLs sort last in ascending order, where GoogleSQL sorts them first.

These raise an error:

- `CALL`, `TABLESAMPLE`, `MATCH_RECOGNIZE`, `WINDOW`, `RECURSIVE UNION`, `ASSERT`,
  `DESCRIBE`, `IF`, `FORK`, `TEE`, `FINISH`, `CREATE TABLE`, `INSERT` and `EXPORT DATA`.
- `table.column` after a step has changed that column. In GoogleSQL it means the original
  value, which is no longer available. Use the plain column name, or `|> AS name` first.
- `table.column` for a joined table in a later step. Use the plain column name.
- A pipe subquery that refers to the outer query's columns. Use a `SELECT` subquery.
- `WITH RECURSIVE`, and `GROUP BY` with positions, `ALL` or a tuple.

Query parameters are not supported.

## Development

```
pip install -e . pytest
pytest
```

To release, raise `version` in `pyproject.toml` and publish a GitHub release with the
matching tag, such as `v0.1.0`. GitHub Actions then tests, builds and uploads it to PyPI.

## License

[MIT](https://github.com/denisdlugach/polars-pipe-sql/blob/main/LICENSE)
