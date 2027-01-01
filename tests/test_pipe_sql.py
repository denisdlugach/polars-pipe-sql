from __future__ import annotations

import polars as pl
import pytest
from polars import col
from polars.exceptions import ColumnNotFoundError, PolarsError, SQLInterfaceError
from polars.testing import assert_frame_equal

from polars_pipe_sql import pipe_sql

DF = pl.DataFrame({"cat": ["a", "a", "b", "b"], "q": ["Q1", "Q2", "Q1", "Q2"], "x": [1, 2, 3, 4]})
DIM = pl.DataFrame({"cat": ["a", "b"], "name": ["Alpha", "Beta"]})


def check(query: str, expected: pl.DataFrame | dict, *, ordered: bool = False) -> None:
    result = pipe_sql(query, eager=True, df=DF, dim=DIM)
    if isinstance(expected, dict):
        expected = pl.DataFrame(expected)
    assert_frame_equal(result, expected, check_dtypes=False, check_row_order=ordered)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("FROM df |> WHERE x > 1", DF.filter(col.x > 1)),
        ("from df |> where x > 1", DF.filter(col.x > 1)),
        ("SELECT cat, x FROM df |> WHERE x > 1", DF.select("cat", "x").filter(col.x > 1)),
        ("SELECT * FROM df WHERE x > 1", DF.filter(col.x > 1)),
        ("FROM df |> SELECT cat, x * 2 AS y", DF.select("cat", y=col.x * 2)),
        ("FROM df |> SELECT DISTINCT cat", {"cat": ["a", "b"]}),
        ("FROM df |> SELECT cat |> DISTINCT", {"cat": ["a", "b"]}),
        ("FROM df |> EXTEND x * 2 AS y |> WHERE y > 4", DF.with_columns(y=col.x * 2).filter(col.y > 4)),
        ("FROM df |> EXTEND SUM(x) OVER (PARTITION BY cat) AS s", DF.with_columns(s=col.x.sum().over("cat"))),
        ("FROM df |> SET x = x * 10", DF.with_columns(col.x * 10)),
        ("FROM df |> SET x = CASE WHEN x = 1 THEN 0 ELSE x END", DF.with_columns(pl.Series("x", [0, 2, 3, 4]))),
        ("FROM df |> SET x = x + 1, q = CAST(x AS VARCHAR)", DF.with_columns(x=col.x + 1, q=col.x.cast(pl.String))),
        ("FROM df |> DROP x, q", DF.drop("x", "q")),
        ("FROM df |> RENAME x AS z, q AS \"my q\"", DF.rename({"x": "z", "q": "my q"})),
        ("FROM df |> WHERE x = 1 |> UNION ALL (SELECT * FROM df WHERE x = 4)", DF.filter(col.x.is_in([1, 4]))),
        ("FROM df |> SELECT x;", DF.select("x")),
    ],
)
def test_operators(query: str, expected: pl.DataFrame | dict) -> None:
    check(query, expected)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("FROM df |> AGGREGATE SUM(x) AS s, MIN(x) AS m", {"s": [10], "m": [1]}),
        ("FROM df |> AGGREGATE SUM(x) AS s GROUP BY cat", {"cat": ["a", "b"], "s": [3, 7]}),
        ("FROM df |> AGGREGATE SUM(x) AS s GROUP BY df.cat", {"cat": ["a", "b"], "s": [3, 7]}),
        ("FROM df |> AGGREGATE SUM(x) AS s GROUP BY cat |> WHERE s > 3", {"cat": ["b"], "s": [7]}),
        ("FROM df |> AGGREGATE SUM(x) AS s GROUP BY x % 2 AS odd", {"odd": [0, 1], "s": [6, 4]}),
        ("FROM df |> AGGREGATE GROUP BY cat", {"cat": ["a", "b"]}),
        ("FROM df |> AGGREGATE SUM(x) AS s\n  GROUP\n  BY cat, q", DF.rename({"x": "s"})),
        # GROUP BY inside a string is data
        ("FROM df |> AGGREGATE MAX('GROUP BY') AS s GROUP BY cat", {"cat": ["a", "b"], "s": ["GROUP BY"] * 2}),
    ],
)
def test_aggregate(query: str, expected: dict) -> None:
    check(query, expected)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("FROM df |> JOIN dim USING (cat) |> SELECT name, x |> WHERE x > 3", {"name": ["Beta"], "x": [4]}),
        ("FROM df |> LEFT JOIN dim ON df.cat = dim.cat |> SELECT name, x |> WHERE x < 2", {"name": ["Alpha"], "x": [1]}),
        ('FROM "df" |> WHERE "df".x > 3', DF.filter(col.x > 3)),
        ("FROM df AS t |> WHERE t.x > 3", DF.filter(col.x > 3)),
        ("FROM df |> AS t |> WHERE t.x > 3", DF.filter(col.x > 3)),
        # `df` still means the original table, not the filtered one
        ("FROM df |> WHERE x = 1 |> JOIN df AS d2 ON df.cat = d2.cat |> AGGREGATE COUNT(*) AS n", {"n": [2]}),
        # a WITH table is visible in later steps and wins over a frame of the same name
        ("WITH dim AS (SELECT 1 AS x) FROM df |> JOIN dim USING (x) |> SELECT x", {"x": [1]}),
        ("WITH t AS (SELECT * FROM df) FROM t |> WHERE t.x > 3", DF.filter(col.x > 3)),
    ],
)
def test_tables(query: str, expected: pl.DataFrame | dict) -> None:
    check(query, expected)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("FROM df |> ORDER BY x DESC", DF.reverse()),
        ("FROM df |> ORDER BY x |> LIMIT 2 |> WHERE x > 1", DF.filter(col.x == 2)),
        ("FROM df |> ORDER BY x |> LIMIT 2 |> AGGREGATE SUM(x) AS s", {"s": [3]}),
        ("FROM df |> ORDER BY x |> LIMIT 2 |> ORDER BY x DESC", DF.head(2).reverse()),
        ("FROM df |> ORDER BY x |> LIMIT 2 OFFSET 1", DF.slice(1, 2)),
    ],
)
def test_steps_apply_in_written_order(query: str, expected: pl.DataFrame | dict) -> None:
    check(query, expected, ordered=True)


@pytest.mark.parametrize(
    "literal", ["'|> x'", "'it''s |> x'", "E'it\\'s |> x'", "$$a |> b$$", "$t$a |> b$t$"]
)
def test_pipe_inside_string(literal: str) -> None:
    check(f"FROM df |> WHERE cat <> {literal} |> WHERE x = 1", DF.head(1))


def test_pipe_inside_comment() -> None:
    check("FROM df -- |> nope\n |> WHERE x = 1 /* |> nope */ |> LIMIT 1 -- end", DF.head(1))


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("FROM df |> PIVOT(SUM(x) FOR q IN ('Q1', 'Q2'))", {"cat": ["a", "b"], "Q1": [1, 3], "Q2": [2, 4]}),
        (
            "FROM df |> ORDER BY x |> LIMIT 2 |> PIVOT(SUM(x) FOR q IN ('Q1', 'Q2')) |> EXTEND Q1 + Q2 AS t",
            {"cat": ["a"], "Q1": [1], "Q2": [2], "t": [3]},
        ),
        ("FROM df |> PIVOT(SUM(x) FOR q IN ('Q1', 'Q2')) |> UNPIVOT(x FOR q IN (Q1, Q2))", DF),
    ],
)
def test_pivot(query: str, expected: pl.DataFrame | dict) -> None:
    check(query, expected)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM (FROM df |> WHERE x > 1)",  # nested pipes
        "FROM df |> TABLESAMPLE 10",
        "FROM df |> |> WHERE x > 1",
        "FROM df |> AGGREGATE SUM(x) AS s GROUP BY 1",  # would group by a constant
        "FROM df |> AGGREGATE SUM(x) AS s GROUP BY ALL",
        "FROM df |> AGGREGATE SUM(x) AS s GROUP BY ROLLUP(cat)",
        "FROM df |> AGGREGATE SUM(x) AS s GROUP AND ORDER BY cat",
        "FROM df |> RENAME x",
        "FROM df |> SET x",
        "FROM df |> JOIN dim ON df.cat = dim.cat |> WHERE dim.name = 'Alpha'",
        "FROM missing_table |> WHERE x > 1",
    ],
)
def test_unsupported_raises(query: str) -> None:
    with pytest.raises(SQLInterfaceError):
        pipe_sql(query, df=DF, dim=DIM).collect()


@pytest.mark.parametrize("step", ["DROP nope", "RENAME nope AS z"])
def test_misspelled_column_raises(step: str) -> None:
    with pytest.raises(ColumnNotFoundError):
        pipe_sql(f"FROM df |> {step}", df=DF).collect()


def test_misspelled_set_column_raises() -> None:
    with pytest.raises(PolarsError):
        pipe_sql("FROM df |> SET nope = 1", df=DF).collect()


def test_caller_variables() -> None:
    local_frame = pl.DataFrame({"z": [1, 2]})
    assert pl.pipe_sql("FROM local_frame |> WHERE z > 1", eager=True)["z"].to_list() == [2]
    # keyword frames win over variables, and both can be used together
    other = pl.DataFrame({"z": [5]})
    query = "FROM local_frame |> UNION ALL (SELECT * FROM other)"
    assert sorted(pl.pipe_sql(query, eager=True, local_frame=other)["z"]) == [5, 5]


def test_frame_methods() -> None:
    assert_frame_equal(DF.pipe_sql("|> WHERE x > 3"), DF.filter(col.x > 3))
    assert_frame_equal(DF.pipe_sql(" -- note\n |> WHERE self.x > 3"), DF.filter(col.x > 3))
    assert_frame_equal(DF.pipe_sql("FROM self |> DROP x"), DF.drop("x"))
    joined = DF.pipe_sql("|> JOIN dim USING (cat) |> SELECT name |> DISTINCT", dim=DIM)
    assert sorted(joined["name"]) == ["Alpha", "Beta"]
    lazy = DF.lazy().pipe_sql("|> WHERE x > 3")
    assert isinstance(lazy, pl.LazyFrame)
    assert_frame_equal(lazy.collect(), DF.filter(col.x > 3))


def test_frame_methods_do_not_read_caller_variables() -> None:
    dim = DIM  # noqa: F841
    with pytest.raises(SQLInterfaceError):
        DF.pipe_sql("|> JOIN dim USING (cat)")


def test_filter_and_columns_are_pushed_into_the_scan(tmp_path) -> None:
    DF.write_parquet(tmp_path / "df.parquet")
    lf = pl.scan_parquet(tmp_path / "df.parquet")
    plan = pipe_sql("FROM lf |> EXTEND x * 2 AS y |> WHERE x > 1 |> SELECT x").explain()
    assert "PROJECT 1/3 COLUMNS" in plan
    assert "SELECTION:" in plan
    assert "FILTER" not in plan
