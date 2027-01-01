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
        "FROM df |> TABLESAMPLE 10",
        "FROM df |> |> WHERE x > 1",
        "FROM df |> AGGREGATE SUM(x) AS s GROUP BY 1",  # would group by a constant
        "FROM df |> AGGREGATE SUM(x) AS s GROUP BY ALL",
        "FROM df |> RENAME x",
        "FROM df |> SET x",
        "FROM df |> JOIN dim ON df.cat = dim.cat |> WHERE dim.name = 'Alpha'",
        "FROM missing_table |> WHERE x > 1",
        "FROM df |> RENAME x AS",
        "FROM df |> UNION ALL (SELECT * FROM df), SELECT * FROM df",
        "FROM df |> AGGREGATE SUM(x) AS s GROUP AND ORDER BY ROLLUP(cat)",
        "FROM df |> AGGREGATE SUM(x) AS s GROUP BY ROLLUP(x % 2)",  # needs EXTEND first
        "FROM df |> AGGREGATE SUM(x) AS s GROUP BY (cat, q)",
        "WITH RECURSIVE t AS (SELECT 1 AS x) FROM t |> LIMIT 1",
        "CREATE TABLE t AS FROM df |> LIMIT 1",
        "WITH t AS (SELECT 1 AS x)",
        # a correlated pipe subquery: must not read the whole of df instead
        "FROM df |> WHERE EXISTS (FROM dim |> WHERE dim.cat = df.cat)",
    ],
)
def test_unsupported_raises(query: str) -> None:
    with pytest.raises(SQLInterfaceError):
        pipe_sql(query, df=DF, dim=DIM).collect()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # grouping columns with a suffix sort first, then aggregates
        ("AGGREGATE SUM(x) AS s GROUP AND ORDER BY cat DESC", {"cat": ["b", "a"], "s": [7, 3]}),
        ("AGGREGATE SUM(x) AS s GROUP BY cat DESC", {"cat": ["b", "a"], "s": [7, 3]}),
        ("AGGREGATE SUM(x) AS s DESC GROUP BY cat", {"cat": ["b", "a"], "s": [7, 3]}),
        ("AGGREGATE SUM(x) DESC NULLS LAST GROUP BY cat", {"cat": ["b", "a"], "x": [7, 3]}),
        (
            "AGGREGATE SUM(x) AS s GROUP AND ORDER BY q DESC, cat",
            {"q": ["Q2", "Q2", "Q1", "Q1"], "cat": ["a", "b", "a", "b"], "s": [2, 4, 1, 3]},
        ),
        (
            "AGGREGATE MAX(x) AS m DESC GROUP BY cat, q DESC",
            {"cat": ["b", "a", "b", "a"], "q": ["Q2", "Q2", "Q1", "Q1"], "m": [4, 2, 3, 1]},
        ),
        ("AGGREGATE COUNT(*) AS n GROUP AND ORDER BY x % 2 AS odd DESC", {"odd": [1, 0], "n": [2, 2]}),
        ("AGGREGATE MAX('x DESC') AS m GROUP AND ORDER BY cat", {"cat": ["a", "b"], "m": ["x DESC"] * 2}),
    ],
)
def test_aggregate_ordering(query: str, expected: dict) -> None:
    check(f"FROM df |> {query}", expected, ordered=True)


@pytest.mark.parametrize(
    ("group_by", "expected"),
    [
        ("ROLLUP(cat)", {"cat": ["a", "b", None], "s": [3, 7, 10]}),
        ("df.cat, ROLLUP(q)", {"cat": ["a"] * 3 + ["b"] * 3, "q": ["Q1", "Q2", None] * 2, "s": [1, 2, 3, 3, 4, 7]}),
        ("CUBE(cat, q)", {"cat": ["a"] * 3 + ["b"] * 3 + [None] * 3, "q": ["Q1", "Q2", None] * 3, "s": [1, 2, 3, 3, 4, 7, 4, 6, 10]}),
        ("GROUPING SETS ((cat), q, ())", {"cat": ["a", "b", None, None, None], "q": [None, None, "Q1", "Q2", None], "s": [3, 7, 4, 6, 10]}),
        ("()", {"s": [10]}),
    ],
)
def test_grouping_sets(group_by: str, expected: dict) -> None:
    check(f"FROM df |> AGGREGATE SUM(x) AS s GROUP BY {group_by}", expected)


def test_documented_examples() -> None:
    """Examples and results from the GoogleSQL pipe syntax reference."""
    produce = pl.DataFrame(
        {
            "item": ["apples", "carrots", "apples", "bananas"],
            "sales": [2, 8, 7, 5],
            "category": ["fruit", "vegetable", "fruit", "fruit"],
        }
    )
    result = produce.pipe_sql("|> AGGREGATE SUM(sales) AS total ASC GROUP BY item, category DESC")
    assert result.rows() == [("carrots", "vegetable", 8), ("bananas", "fruit", 5), ("apples", "fruit", 9)]
    result = produce.pipe_sql("|> AGGREGATE SUM(sales) AS total GROUP AND ORDER BY category, item DESC")
    assert result.rows() == [("fruit", "bananas", 5), ("fruit", "apples", 9), ("vegetable", "carrots", 8)]
    result = pipe_sql("SELECT 1 AS key |> WITH t AS (SELECT 1 AS key, 'my_value' AS value) |> INNER JOIN t USING (key)", eager=True)
    assert result.select("key", "value").rows() == [(1, "my_value")]
    # parentheses decide the order of the two EXCEPTs
    assert pipe_sql("SELECT 1 AS n |> EXCEPT ALL (SELECT 1 |> EXCEPT ALL (SELECT 1))", eager=True).rows() == [(1,)]
    assert pipe_sql("SELECT 1 AS n |> EXCEPT ALL (SELECT 1), (SELECT 1)", eager=True).rows() == []


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("FROM df |> RENAME x z, q \"my q\"", DF.rename({"x": "z", "q": "my q"})),
        ("FROM df |> RENAME x AS q, q AS x", DF.rename({"x": "q", "q": "x"})),
        ("FROM df |> SELECT x |> UNION ALL (SELECT 8), (SELECT 9 AS x)", {"x": [1, 2, 3, 4, 8, 9]}),
        ("FROM df |> SELECT x |> EXCEPT DISTINCT (SELECT 1), (SELECT 4)", {"x": [2, 3]}),
        ("FROM df |> SELECT x |> UNION ALL SELECT x + 1 FROM df WHERE x IN (4, 5)", {"x": [1, 2, 3, 4, 5]}),
    ],
)
def test_rename_and_set_operations(query: str, expected: pl.DataFrame | dict) -> None:
    check(query, expected)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT * FROM (FROM df |> WHERE x > 1)", DF.filter(col.x > 1)),
        ("SELECT t.x FROM (FROM df |> WHERE x > 1) AS t WHERE t.x < 3", {"x": [2]}),
        ("FROM (FROM df |> WHERE x > 1) AS t |> WHERE t.x < 3", DF.filter(col.x == 2)),
        ("(FROM df |> WHERE x > 1) |> WHERE x < 3", DF.filter(col.x == 2)),
        ("FROM df |> WHERE cat IN (FROM dim |> WHERE name = 'Beta' |> SELECT cat)", DF.filter(col.x > 2)),
        ("FROM df |> WHERE x = (FROM df |> AGGREGATE MAX(x) AS m)", DF.filter(col.x == 4)),
        ("FROM df |> WHERE x >= COALESCE((FROM df |> AGGREGATE MAX(x) AS m), 0)", DF.filter(col.x == 4)),
        ("FROM df |> JOIN (FROM dim |> RENAME name AS n) AS d USING (cat) |> SELECT n, x |> WHERE x = 1", {"n": ["Alpha"], "x": [1]}),
        ("FROM df |> SELECT x |> UNION ALL (FROM df |> WHERE x = 1 |> SELECT x), (SELECT 9)", {"x": [1, 2, 3, 4, 1, 9]}),
        ("SELECT * FROM (SELECT * FROM (FROM df |> WHERE x > 1) |> WHERE x < 4) |> WHERE x <> 2", DF.filter(col.x == 3)),
        # an ordinary correlated subquery still works, also around a pipe query
        ("FROM df |> WHERE EXISTS (SELECT 1 FROM dim WHERE dim.cat = df.cat AND name = 'Beta')", DF.filter(col.x > 2)),
        (
            "FROM df |> WHERE EXISTS (SELECT 1 FROM (FROM dim |> WHERE name = 'Beta') AS d WHERE d.cat = df.cat)",
            DF.filter(col.x > 2),
        ),
    ],
)
def test_pipes_in_subqueries(query: str, expected: pl.DataFrame | dict) -> None:
    check(query, expected)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("WITH t AS (FROM df |> WHERE x > 1) SELECT * FROM t", DF.filter(col.x > 1)),
        ("WITH a AS (FROM df |> WHERE x > 1), b AS (FROM a |> WHERE x < 4) FROM b |> WHERE x <> 2", DF.filter(col.x == 3)),
        ("WITH t(k) AS (FROM df |> SELECT x) FROM t |> WHERE k = 1", {"k": [1]}),
        ("FROM df |> WITH t AS (SELECT 1 AS x), |> JOIN t USING (x) |> SELECT cat, x", {"cat": ["a"], "x": [1]}),
        ("FROM df |> WITH t AS (FROM df |> WHERE x = 4) |> WHERE x = 1 |> UNION ALL (FROM t)", DF.filter(col.x.is_in([1, 4]))),
        ("-- note\n WITH t AS (FROM df |> WHERE x > 1) /* note */ FROM t |> WHERE t.x < 3 -- end", DF.filter(col.x == 2)),
        # names hide frames, whatever their case
        ("WITH DIM AS (SELECT 1 AS x) FROM df |> JOIN dim USING (x) |> SELECT x", {"x": [1]}),
        ("WITH df AS (SELECT * FROM df WHERE x > 2) FROM df |> WHERE x < 4", DF.filter(col.x == 3)),
        ("FROM df |> WITH df AS (SELECT 9 AS x) |> SELECT x |> UNION ALL (FROM df)", {"x": [1, 2, 3, 4, 9]}),
        ("WITH t AS (SELECT 1 AS x), T AS (SELECT 2 AS x) FROM t |> LIMIT 1", {"x": [2]}),
        # and stop applying where their query ends
        ("FROM (WITH df AS (SELECT 9 AS x) FROM df |> LIMIT 1) |> UNION ALL (FROM df |> SELECT x)", {"x": [9, 1, 2, 3, 4]}),
    ],
)
def test_with(query: str, expected: pl.DataFrame | dict) -> None:
    check(query, expected)


def test_with_name_is_not_visible_outside_its_query() -> None:
    with pytest.raises(SQLInterfaceError):
        pipe_sql("FROM (WITH t AS (SELECT 9 AS x) FROM t |> LIMIT 1) |> UNION ALL (FROM t)", eager=True)


@pytest.mark.parametrize(
    "steps",
    [
        "SET x = x * 10 |> WHERE df.x > 5",
        "SET x = x * 10 |> EXTEND 1 AS one |> WHERE DF . X > 5",
        "RENAME x AS q, q AS x |> WHERE df.x > 5",
        "DROP x |> EXTEND 1 AS x |> WHERE df.x = 1",
        "EXTEND x * 2 AS x |> WHERE df.x > 5",
        "EXTEND x * 2 AS y |> SELECT df.*",
        "JOIN dim USING (cat) |> SELECT df.*",
    ],
)
def test_table_name_means_the_original_values(steps: str) -> None:
    """``df.x`` is the value before SET, which is gone, so it must not give the new one."""
    with pytest.raises(SQLInterfaceError, match="earlier pipe step"):
        check(f"FROM df |> {steps}", DF)


def test_table_name_after_changes() -> None:
    check("FROM df |> SET x = x * 10 |> WHERE df.cat = 'b' AND x > 30", DF.filter(col.x == 4).with_columns(x=40))
    check("FROM df |> SET x = x * 10 |> AS df |> WHERE df.x > 30", DF.filter(col.x == 4).with_columns(x=40))
    check("FROM df |> SET x = x * 10 |> WHERE q <> 'df.x' AND x > 30", DF.filter(col.x == 4).with_columns(x=40))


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
