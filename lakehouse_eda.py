"""
Lakehouse Exploratory Data Analysis (EDA)

Reads Parquet files (or Delta/Iceberg tables via DuckDB) from a local path
or S3/ADLS URI and produces a structured EDA report.

Usage:
    python lakehouse_eda.py --path <table_path> [options]

Examples:
    python lakehouse_eda.py --path ./data/orders/
    python lakehouse_eda.py --path s3://my-bucket/lakehouse/orders/
    python lakehouse_eda.py --path ./data/orders/ --format delta
    python lakehouse_eda.py --path ./data/orders/ --sample 50000 --output report.txt
"""

import argparse
import sys
import textwrap
from pathlib import Path

import duckdb
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _connect(path: str, fmt: str) -> tuple[duckdb.DuckDBPyConnection, str]:
    """Return a DuckDB connection and the FROM clause for the target table."""
    con = duckdb.connect()

    if fmt == "delta":
        con.execute("INSTALL delta; LOAD delta;")
        from_clause = f"delta_scan('{path}')"
    elif fmt == "iceberg":
        con.execute("INSTALL iceberg; LOAD iceberg;")
        from_clause = f"iceberg_scan('{path}')"
    else:
        # Generic: Parquet files, a directory, or a glob pattern
        if Path(path).is_dir() or path.startswith("s3://") or path.startswith("az://"):
            from_clause = f"read_parquet('{path}/**/*.parquet', hive_partitioning=true)"
        else:
            from_clause = f"read_parquet('{path}')"

    return con, from_clause


def _section(title: str) -> str:
    bar = "=" * 60
    return f"\n{bar}\n  {title}\n{bar}\n"


# ---------------------------------------------------------------------------
# EDA steps
# ---------------------------------------------------------------------------

def schema_overview(con: duckdb.DuckDBPyConnection, from_clause: str) -> pd.DataFrame:
    return con.execute(f"DESCRIBE SELECT * FROM {from_clause} LIMIT 0").df()


def row_count(con: duckdb.DuckDBPyConnection, from_clause: str) -> int:
    return con.execute(f"SELECT COUNT(*) FROM {from_clause}").fetchone()[0]


def sample_rows(con: duckdb.DuckDBPyConnection, from_clause: str, n: int = 5) -> pd.DataFrame:
    return con.execute(f"SELECT * FROM {from_clause} USING SAMPLE {n}").df()


def null_summary(con: duckdb.DuckDBPyConnection, from_clause: str, columns: list[str]) -> pd.DataFrame:
    total = con.execute(f"SELECT COUNT(*) FROM {from_clause}").fetchone()[0]
    rows = []
    for col in columns:
        null_count = con.execute(
            f'SELECT COUNT(*) FROM {from_clause} WHERE "{col}" IS NULL'
        ).fetchone()[0]
        rows.append(
            {
                "column": col,
                "null_count": null_count,
                "null_pct": round(null_count / total * 100, 2) if total else 0,
            }
        )
    return pd.DataFrame(rows)


def numeric_stats(con: duckdb.DuckDBPyConnection, from_clause: str, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame()
    col_exprs = ", ".join(
        f'MIN("{c}"), MAX("{c}"), AVG("{c}"), STDDEV_POP("{c}"), '
        f'PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY "{c}"), '
        f'PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY "{c}"), '
        f'PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY "{c}")'
        for c in columns
    )
    row = con.execute(f"SELECT {col_exprs} FROM {from_clause}").fetchone()

    records = []
    for i, col in enumerate(columns):
        base = i * 7
        records.append(
            {
                "column": col,
                "min": row[base],
                "max": row[base + 1],
                "mean": round(row[base + 2], 4) if row[base + 2] is not None else None,
                "stddev": round(row[base + 3], 4) if row[base + 3] is not None else None,
                "p25": row[base + 4],
                "p50": row[base + 5],
                "p75": row[base + 6],
            }
        )
    return pd.DataFrame(records)


def cardinality_summary(con: duckdb.DuckDBPyConnection, from_clause: str, columns: list[str], top_n: int = 5) -> dict:
    result = {}
    for col in columns:
        card = con.execute(
            f'SELECT COUNT(DISTINCT "{col}") FROM {from_clause}'
        ).fetchone()[0]
        top = con.execute(
            f'SELECT "{col}", COUNT(*) AS cnt FROM {from_clause} '
            f'GROUP BY 1 ORDER BY cnt DESC LIMIT {top_n}'
        ).df()
        result[col] = {"cardinality": card, "top_values": top}
    return result


def partition_summary(con: duckdb.DuckDBPyConnection, from_clause: str, columns: list[str]) -> pd.DataFrame:
    """Row counts per partition column (heuristic: cols with low cardinality)."""
    if not columns:
        return pd.DataFrame()
    group_by = ", ".join(f'"{c}"' for c in columns)
    return con.execute(
        f"SELECT {group_by}, COUNT(*) AS row_count FROM {from_clause} "
        f"GROUP BY {group_by} ORDER BY row_count DESC LIMIT 50"
    ).df()


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def render_report(
    path: str,
    fmt: str,
    total_rows: int,
    schema: pd.DataFrame,
    sample: pd.DataFrame,
    nulls: pd.DataFrame,
    num_stats: pd.DataFrame,
    cardinality: dict,
    partition_cols: list[str],
    partitions: pd.DataFrame,
) -> str:
    lines = []

    lines.append(_section("LAKEHOUSE EDA REPORT"))
    lines.append(f"  Path   : {path}")
    lines.append(f"  Format : {fmt}")
    lines.append(f"  Rows   : {total_rows:,}")
    lines.append(f"  Columns: {len(schema)}\n")

    lines.append(_section("SCHEMA"))
    lines.append(schema.to_string(index=False))

    lines.append(_section("SAMPLE ROWS (5 random)"))
    with pd.option_context("display.max_columns", None, "display.width", 120):
        lines.append(sample.to_string(index=False))

    lines.append(_section("NULL SUMMARY"))
    lines.append(nulls.to_string(index=False))

    if not num_stats.empty:
        lines.append(_section("NUMERIC STATISTICS"))
        lines.append(num_stats.to_string(index=False))

    if cardinality:
        lines.append(_section("CARDINALITY & TOP VALUES (categorical / string columns)"))
        for col, info in cardinality.items():
            lines.append(f"\n  [{col}]  distinct values: {info['cardinality']:,}")
            lines.append(
                textwrap.indent(info["top_values"].to_string(index=False), "    ")
            )

    if not partitions.empty:
        lines.append(_section(f"PARTITION DISTRIBUTION  ({', '.join(partition_cols)})"))
        lines.append(partitions.to_string(index=False))

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

NUMERIC_TYPES = {
    "TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT", "HUGEINT",
    "FLOAT", "DOUBLE", "DECIMAL", "REAL", "NUMERIC",
}
CATEGORICAL_TYPES = {"VARCHAR", "TEXT", "CHAR", "BOOLEAN", "DATE", "TIMESTAMP", "UUID"}


def classify_columns(schema: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_cols, cat_cols = [], []
    for _, row in schema.iterrows():
        dtype = str(row.get("column_type", row.get("dtype", ""))).upper().split("(")[0]
        col = row.get("column_name", row.get("name", ""))
        if any(dtype.startswith(t) for t in NUMERIC_TYPES):
            numeric_cols.append(col)
        else:
            cat_cols.append(col)
    return numeric_cols, cat_cols


def detect_partition_cols(schema: pd.DataFrame, cat_cols: list[str], con, from_clause: str) -> list[str]:
    """Heuristic: categorical columns with very low cardinality (≤ 200 distinct values)."""
    partition_cols = []
    for col in cat_cols:
        card = con.execute(
            f'SELECT COUNT(DISTINCT "{col}") FROM {from_clause}'
        ).fetchone()[0]
        if card <= 200:
            partition_cols.append(col)
    return partition_cols


def run(args: argparse.Namespace) -> None:
    print(f"Connecting to {args.path!r} (format={args.format}) …")
    con, from_clause = _connect(args.path, args.format)

    # Optionally limit analysis to a sample
    if args.sample:
        analysis_clause = (
            f"(SELECT * FROM {from_clause} USING SAMPLE {args.sample} ROWS)"
        )
        print(f"Sampling {args.sample:,} rows for analysis …")
    else:
        analysis_clause = from_clause

    print("Reading schema …")
    schema = schema_overview(con, from_clause)

    print("Counting rows …")
    total_rows = row_count(con, from_clause)

    print("Fetching sample rows …")
    sample = sample_rows(con, analysis_clause)

    numeric_cols, cat_cols = classify_columns(schema)

    print("Computing null counts …")
    all_cols = list(schema.get("column_name", schema.get("name", schema.iloc[:, 0])))
    nulls = null_summary(con, analysis_clause, all_cols)

    print("Computing numeric statistics …")
    num_stats = numeric_stats(con, analysis_clause, numeric_cols) if numeric_cols else pd.DataFrame()

    print("Computing cardinality for categorical columns …")
    cardinality = cardinality_summary(con, analysis_clause, cat_cols, top_n=5)

    print("Detecting partition columns …")
    partition_cols = detect_partition_cols(schema, cat_cols, con, analysis_clause)
    partitions = partition_summary(con, analysis_clause, partition_cols) if partition_cols else pd.DataFrame()

    report = render_report(
        path=args.path,
        fmt=args.format,
        total_rows=total_rows,
        schema=schema,
        sample=sample,
        nulls=nulls,
        num_stats=num_stats,
        cardinality=cardinality,
        partition_cols=partition_cols,
        partitions=partitions,
    )

    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"\nReport written to {args.output}")
    else:
        print(report)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exploratory Data Analysis for lakehouse tables",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--path", required=True,
        help="Path or URI to the table (directory, glob, or file)",
    )
    parser.add_argument(
        "--format", default="parquet",
        choices=["parquet", "delta", "iceberg"],
        help="Table format (default: parquet)",
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Limit analysis to N randomly sampled rows (default: full scan)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Write the report to this file instead of stdout",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
