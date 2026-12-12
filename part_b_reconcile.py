"""Recompute selected Part B queries in pandas and DuckDB and compare results."""

# SQLite rounds exact halves away from zero, while pandas rounds ties to even.
# This can produce a 0.01 difference, e.g. q08 subscriber S1861 (-15.63 vs -15.62).

import csv
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path("outputs")
TOLERANCE = 0.01 + 1e-9


def _read_sources():
    subscribers = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv", keep_default_na=False)
    subscribers["monthly_charges_inr"] = pd.to_numeric(
        subscribers["monthly_charges_inr"], errors="raise"
    )
    subscribers["churned"] = pd.to_numeric(subscribers["churned"], errors="raise")
    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"], errors="coerce"
    )
    usage["data_gb"] = pd.to_numeric(usage["data_gb"], errors="raise")
    return subscribers, plans, tickets, usage


def pandas_q02(subscribers):
    summary = subscribers.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churned_count=("churned", "sum"),
    )
    summary["churn_rate_pct"] = (
        summary["churned_count"] * 100.0 / summary["subscribers"]
    )
    return summary[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values(
        "plan_id", kind="mergesort"
    ).reset_index(drop=True)


def pandas_q03(plans, subscribers):
    merged = plans[["plan_id", "plan_name"]].merge(
        subscribers[["plan_id", "subscriber_id"]],
        on="plan_id",
        how="left",
        sort=False,
    )
    result = merged.groupby(["plan_id", "plan_name"], as_index=False, sort=True).agg(
        subscribers=("subscriber_id", "count")
    )
    return result[["plan_id", "plan_name", "subscribers"]].sort_values(
        "plan_id", kind="mergesort"
    ).reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(
        tickets.loc[tickets["category"].eq("billing"), "subscriber_id"].dropna()
    )
    router = set(
        tickets.loc[
            tickets["text"].str.contains("router", case=False, regex=False, na=False),
            "subscriber_id",
        ].dropna()
    )
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers):
    ranked = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    ranked["rnk"] = ranked.groupby("city")["monthly_charges_inr"].rank(
        method="min", ascending=False
    ).astype(int)
    ranked["dense_rnk"] = ranked.groupby("city")["monthly_charges_inr"].rank(
        method="dense", ascending=False
    ).astype(int)
    ranked["city_avg_charges_inr"] = ranked.groupby("city")[
        "monthly_charges_inr"
    ].transform("mean")
    ranked = ranked.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked["row_num"] = ranked.groupby("city", sort=False).cumcount() + 1
    ranked = ranked.loc[ranked["row_num"] <= 3, [
        "city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk",
        "dense_rnk", "city_avg_charges_inr",
    ]]
    return ranked.sort_values(["city", "row_num"], kind="mergesort").reset_index(drop=True)


def pandas_q08(usage):
    ordered = usage[["subscriber_id", "month", "data_gb"]].sort_values(
        ["subscriber_id", "month"], kind="mergesort"
    ).reset_index(drop=True)
    grouped = ordered.groupby("subscriber_id", sort=False)["data_gb"]
    ordered["usage_sep_gb"] = grouped.shift(1)
    ordered["usage_3m_avg_gb"] = grouped.transform(
        lambda values: values.rolling(window=3, min_periods=1).mean()
    )
    october = ordered.loc[ordered["month"].eq("2026-10")].copy()
    october["usage_change_pct"] = (
        100.0 * (october["data_gb"] - october["usage_sep_gb"])
        / october["usage_sep_gb"]
    ).round(2)
    october["usage_3m_avg_gb"] = october["usage_3m_avg_gb"].round(2)
    return october.rename(columns={"data_gb": "usage_oct_gb"})[
        ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
    ].sort_values("subscriber_id", kind="mergesort").reset_index(drop=True)


def duckdb_q07(subscribers):
    import duckdb

    duckdb.register("subscribers_df", subscribers)
    try:
        return duckdb.sql("""
            SELECT city,
                   subscriber_id,
                   monthly_charges_inr,
                   ROW_NUMBER() OVER (
                       PARTITION BY city
                       ORDER BY monthly_charges_inr DESC, subscriber_id ASC
                   ) AS row_num,
                   RANK() OVER (
                       PARTITION BY city ORDER BY monthly_charges_inr DESC
                   ) AS rnk,
                   DENSE_RANK() OVER (
                       PARTITION BY city ORDER BY monthly_charges_inr DESC
                   ) AS dense_rnk,
                   AVG(monthly_charges_inr) OVER (
                       PARTITION BY city
                   ) AS city_avg_charges_inr
            FROM subscribers_df
            QUALIFY row_num <= 3
            ORDER BY city, row_num
        """).df()
    finally:
        duckdb.unregister("subscribers_df")


def duckdb_q08(usage):
    import duckdb

    duckdb.register("monthly_usage_df", usage)
    try:
        return duckdb.sql("""
            WITH usage_window AS (
                SELECT subscriber_id,
                       month,
                       data_gb,
                       LAG(data_gb) OVER (
                           PARTITION BY subscriber_id ORDER BY month
                       ) AS usage_sep_gb,
                       AVG(data_gb) OVER (
                           PARTITION BY subscriber_id ORDER BY month
                           ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                       ) AS usage_3m_avg_gb
                FROM monthly_usage_df
            )
            SELECT subscriber_id,
                   data_gb AS usage_oct_gb,
                   usage_sep_gb,
                   ROUND(100.0 * (data_gb - usage_sep_gb) / usage_sep_gb, 2)
                       AS usage_change_pct,
                   ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
            FROM usage_window
            WHERE month = '2026-10'
            ORDER BY subscriber_id
        """).df()
    finally:
        duckdb.unregister("monthly_usage_df")


def _frames_match(sql_frame, other_frame):
    if list(sql_frame.columns) != list(other_frame.columns):
        return False
    if sql_frame.shape != other_frame.shape:
        return False
    left = sql_frame.reset_index(drop=True)
    right = other_frame.reset_index(drop=True)
    for column in left.columns:
        for a, b in zip(left[column], right[column]):
            a_missing = pd.isna(a)
            b_missing = pd.isna(b)
            if a_missing or b_missing:
                if not (a_missing and b_missing):
                    return False
            elif isinstance(a, (int, float, np.number)) and isinstance(
                b, (int, float, np.number)
            ):
                if not np.isclose(float(a), float(b), atol=TOLERANCE, rtol=0):
                    return False
            elif a != b:
                return False
    return True


def _query_texts():
    text = Path("queries.sql").read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {
        name: sql.strip().rstrip(";")
        for name, sql in zip(parts[1::2], parts[2::2])
    }


def _sqlite_query(sql):
    connection = sqlite3.connect("data/care.db")
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        return pd.read_sql_query(sql, connection)
    finally:
        connection.close()


def _timed(function):
    start = time.perf_counter()
    result = function()
    return result, time.perf_counter() - start


def _write_csv(path, rows, columns):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    import duckdb  # noqa: F401 - required for q07 and q08 engine timing

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    subscribers, plans, tickets, usage = _read_sources()
    queries = _query_texts()

    q01_unpaged_sql = re.sub(
        r"\bLIMIT\s+\d+\s+OFFSET\s+\d+\s*;?\s*$",
        "",
        queries["q01_filter"],
        flags=re.I,
    )
    q01_count = int(_sqlite_query(
        f"SELECT COUNT(*) AS n FROM ({q01_unpaged_sql}) AS q01_unpaged"
    ).iloc[0, 0])
    Path("outputs/q01_unpaged_rows.txt").write_text(f"{q01_count}\n", encoding="utf-8")

    pandas_functions = {
        "q02_plan_summary": lambda: pandas_q02(subscribers),
        "q03_plan_leftjoin": lambda: pandas_q03(plans, subscribers),
        "q05_set_operations": lambda: pandas_q05(tickets),
        "q07_top_per_city": lambda: pandas_q07(subscribers),
        "q08_usage_trend": lambda: pandas_q08(usage),
    }
    pandas_results = {}
    timings = []
    for query, function in pandas_functions.items():
        result, elapsed = _timed(function)
        pandas_results[query] = result
        if query in {"q07_top_per_city", "q08_usage_trend"}:
            timings.append({"engine": "pandas", "query": query, "seconds": elapsed})

    duckdb_q07_result, duckdb_q07_seconds = _timed(lambda: duckdb_q07(subscribers))
    duckdb_q08_result, duckdb_q08_seconds = _timed(lambda: duckdb_q08(usage))
    timings.extend([
        {"engine": "DuckDB", "query": "q07_top_per_city", "seconds": duckdb_q07_seconds},
        {"engine": "DuckDB", "query": "q08_usage_trend", "seconds": duckdb_q08_seconds},
    ])

    reconciliation_rows = []
    for query in pandas_functions:
        sql_result, elapsed = _timed(lambda q=query: _sqlite_query(queries[q]))
        if query in {"q07_top_per_city", "q08_usage_trend"}:
            timings.append({"engine": "SQLite", "query": query, "seconds": elapsed})
        other_result = pandas_results[query]
        reconciliation_rows.append({
            "query": query,
            "engine": "pandas",
            "rows_sql": len(sql_result),
            "rows_other": len(other_result),
            "match": _frames_match(sql_result, other_result),
        })

    sql_q07 = _sqlite_query(queries["q07_top_per_city"])
    reconciliation_rows.append({
        "query": "q07_top_per_city",
        "engine": "duckdb",
        "rows_sql": len(sql_q07),
        "rows_other": len(duckdb_q07_result),
        "match": _frames_match(sql_q07, duckdb_q07_result),
    })
    _write_csv(
        "outputs/sql_pandas_reconciliation.csv",
        reconciliation_rows,
        ["query", "engine", "rows_sql", "rows_other", "match"],
    )
    _write_csv("outputs/engine_comparison.csv", timings, ["engine", "query", "seconds"])

    print("q01 unpaged rows:", q01_count)
    print("Reconciliation:", reconciliation_rows)
    print("Engine timings:", timings)
    if q01_count != 31:
        raise AssertionError(f"q01 unpaged count should be 31, got {q01_count}")
    if not all(row["match"] for row in reconciliation_rows):
        raise AssertionError("One or more SQL engine reconciliations did not match")
    if len(timings) != 6:
        raise AssertionError(f"Expected six engine timings, got {len(timings)}")


if __name__ == "__main__":
    main()
