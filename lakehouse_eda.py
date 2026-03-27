"""
Lakehouse Exploratory Data Analysis (EDA)

Connects to the Remitly lakehouse via Trino using OAuth2 browser-based
authentication and runs a structured EDA profile on any table.

Usage:
    python lakehouse_eda.py --table <schema.table> [options]

Examples:
    # Preprod (default)
    python lakehouse_eda.py --table payments.transactions

    # Production
    python lakehouse_eda.py --table payments.transactions --env prod

    # Limit analysis to a random sample, save report to file
    python lakehouse_eda.py --table payments.transactions --sample 500000 --output report.txt

    # Fully-qualified name (overrides --env catalog)
    python lakehouse_eda.py --table lakehouse.payments.transactions
"""

import argparse
import textwrap
from pathlib import Path

import pandas as pd
import trino
from trino.auth import OAuth2Authentication


# ---------------------------------------------------------------------------
# Environment config
# ---------------------------------------------------------------------------

ENVIRONMENTS = {
    "preprod": {
        "host": "lakehouse-router-preprod.us-west-2.remitly.com",
        "port": 443,
        "catalog": "lakehouse",
    },
    "prod": {
        "host": "lakehouse-router-prod.us-west-2.remitly.com",
        "port": 443,
        "catalog": "lakehouse",
    },
}


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

class _MemoryTokenCache:
    """In-memory OAuth2 token cache (cleared when the process exits)."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def get_token_from_cache(self, key: str) -> str | None:
        return self._store.get(key)

    def save_token_to_cache(self, key: str, token: str) -> None:
        self._store[key] = token


# Module-level cache so the token survives across multiple queries in one run.
_TOKEN_CACHE = _MemoryTokenCache()


def connect(env: str) -> trino.dbapi.Connection:
    cfg = ENVIRONMENTS[env]
    return trino.dbapi.connect(
        host=cfg["host"],
        port=cfg["port"],
        http_scheme="https",
        auth=OAuth2Authentication(token_cache=_TOKEN_CACHE),
        catalog=cfg["catalog"],
        session_properties={"timezone": "UTC"},
    )


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------

def _query(conn: trino.dbapi.Connection, sql: str) -> pd.DataFrame:
    cur = conn.cursor()
    cur.execute(sql)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    return pd.DataFrame(rows, columns=cols)


def _scalar(conn: trino.dbapi.Connection, sql: str):
    cur = conn.cursor()
    cur.execute(sql)
    return cur.fetchone()[0]


def _resolve_table(table: str, catalog: str) -> str:
    """Ensure the table reference is fully qualified (catalog.schema.table)."""
    parts = table.split(".")
    if len(parts) == 3:
        return table
    if len(parts) == 2:
        return f"{catalog}.{table}"
    raise ValueError(
        f"--table must be 'schema.table' or 'catalog.schema.table', got: {table!r}"
    )


def _sample_clause(table_ref: str, sample_rows: int | None, total_rows: int) -> str:
    """Return a FROM clause that scans either the full table or a BERNOULLI sample."""
    if sample_rows is None or sample_rows >= total_rows:
        return table_ref
    pct = max(0.001, min(100.0, sample_rows / total_rows * 100))
    return f"{table_ref} TABLESAMPLE BERNOULLI ({pct:.4f})"


# ---------------------------------------------------------------------------
# EDA steps
# ---------------------------------------------------------------------------

def get_schema(conn: trino.dbapi.Connection, table_ref: str) -> pd.DataFrame:
    # SHOW COLUMNS returns: Column, Type, Extra, Comment
    return _query(conn, f"SHOW COLUMNS FROM {table_ref}")


def get_row_count(conn: trino.dbapi.Connection, table_ref: str) -> int:
    return _scalar(conn, f"SELECT COUNT(*) FROM {table_ref}")


def get_sample_rows(conn: trino.dbapi.Connection, table_ref: str, n: int = 5) -> pd.DataFrame:
    return _query(conn, f"SELECT * FROM {table_ref} ORDER BY rand() LIMIT {n}")


def get_null_summary(
    conn: trino.dbapi.Connection, from_clause: str, columns: list[str], total_rows: int
) -> pd.DataFrame:
    null_exprs = ", ".join(
        f"SUM(CASE WHEN \"{c}\" IS NULL THEN 1 ELSE 0 END)" for c in columns
    )
    sql = f"SELECT {null_exprs} FROM {from_clause}"
    row = conn.cursor()
    row.execute(sql)
    counts = row.fetchone()

    records = []
    for col, null_count in zip(columns, counts):
        records.append(
            {
                "column": col,
                "null_count": null_count,
                "null_pct": round(null_count / total_rows * 100, 2) if total_rows else 0,
            }
        )
    return pd.DataFrame(records)


def get_numeric_stats(
    conn: trino.dbapi.Connection, from_clause: str, columns: list[str]
) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame()

    # One pass: all columns in a single query
    exprs = ", ".join(
        f'MIN("{c}") AS "{c}__min", '
        f'MAX("{c}") AS "{c}__max", '
        f'AVG(CAST("{c}" AS DOUBLE)) AS "{c}__avg", '
        f'STDDEV(CAST("{c}" AS DOUBLE)) AS "{c}__std", '
        f'approx_percentile(CAST("{c}" AS DOUBLE), 0.25) AS "{c}__p25", '
        f'approx_percentile(CAST("{c}" AS DOUBLE), 0.50) AS "{c}__p50", '
        f'approx_percentile(CAST("{c}" AS DOUBLE), 0.75) AS "{c}__p75"'
        for c in columns
    )
    df = _query(conn, f"SELECT {exprs} FROM {from_clause}")
    row = df.iloc[0]

    records = []
    for col in columns:
        def _v(suffix):
            v = row.get(f"{col}__{suffix}")
            return round(float(v), 4) if v is not None else None

        records.append(
            {
                "column": col,
                "min": row.get(f"{col}__min"),
                "max": row.get(f"{col}__max"),
                "mean": _v("avg"),
                "stddev": _v("std"),
                "p25": _v("p25"),
                "p50": _v("p50"),
                "p75": _v("p75"),
            }
        )
    return pd.DataFrame(records)


def get_cardinality(
    conn: trino.dbapi.Connection, from_clause: str, columns: list[str], top_n: int = 5
) -> dict:
    result = {}
    for col in columns:
        card = _scalar(
            conn, f'SELECT approx_distinct("{col}") FROM {from_clause}'
        )
        top = _query(
            conn,
            f'SELECT "{col}" AS value, COUNT(*) AS cnt '
            f'FROM {from_clause} GROUP BY 1 ORDER BY cnt DESC LIMIT {top_n}',
        )
        result[col] = {"cardinality": card, "top_values": top}
    return result


def get_partition_distribution(
    conn: trino.dbapi.Connection,
    table_ref: str,
    partition_cols: list[str],
) -> pd.DataFrame:
    """Row counts per partition key directly from table metadata."""
    if not partition_cols:
        return pd.DataFrame()
    group_by = ", ".join(f'"{c}"' for c in partition_cols)
    return _query(
        conn,
        f"SELECT {group_by}, COUNT(*) AS row_count "
        f"FROM {table_ref} "
        f"GROUP BY {group_by} ORDER BY row_count DESC LIMIT 50",
    )


# ---------------------------------------------------------------------------
# Column classification (Trino types)
# ---------------------------------------------------------------------------

NUMERIC_PREFIXES = (
    "tinyint", "smallint", "integer", "int", "bigint", "real",
    "double", "decimal", "numeric", "float",
)


def classify_columns(schema: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_cols, cat_cols = [], []
    for _, row in schema.iterrows():
        col = row["Column"]
        dtype = str(row["Type"]).lower().split("(")[0].strip()
        if any(dtype.startswith(p) for p in NUMERIC_PREFIXES):
            numeric_cols.append(col)
        else:
            cat_cols.append(col)
    return numeric_cols, cat_cols


def detect_partition_cols(
    conn: trino.dbapi.Connection, from_clause: str, cat_cols: list[str]
) -> list[str]:
    """Heuristic: string/date columns with ≤ 200 distinct values."""
    result = []
    for col in cat_cols:
        card = _scalar(conn, f'SELECT approx_distinct("{col}") FROM {from_clause}')
        if card <= 200:
            result.append(col)
    return result


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def _section(title: str) -> str:
    bar = "=" * 60
    return f"\n{bar}\n  {title}\n{bar}\n"


def render_report(
    env: str,
    table_ref: str,
    total_rows: int,
    sampled_rows: int | None,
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
    lines.append(f"  Table      : {table_ref}")
    lines.append(f"  Environment: {env}")
    lines.append(f"  Total rows : {total_rows:,}")
    if sampled_rows:
        lines.append(f"  Analysed   : ~{sampled_rows:,} rows (BERNOULLI sample)")
    lines.append(f"  Columns    : {len(schema)}\n")

    lines.append(_section("SCHEMA"))
    lines.append(schema[["Column", "Type"]].to_string(index=False))

    lines.append(_section("SAMPLE ROWS (5 random)"))
    with pd.option_context("display.max_columns", None, "display.width", 120):
        lines.append(sample.to_string(index=False))

    lines.append(_section("NULL SUMMARY"))
    lines.append(nulls.to_string(index=False))

    if not num_stats.empty:
        lines.append(_section("NUMERIC STATISTICS"))
        lines.append(num_stats.to_string(index=False))

    if cardinality:
        lines.append(_section("CARDINALITY & TOP VALUES (non-numeric columns)"))
        for col, info in cardinality.items():
            lines.append(f"\n  [{col}]  approx distinct: {info['cardinality']:,}")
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

def run(args: argparse.Namespace) -> None:
    cfg = ENVIRONMENTS[args.env]
    table_ref = _resolve_table(args.table, cfg["catalog"])

    print(f"Connecting to {cfg['host']} (env={args.env}) …")
    print("A browser window will open for OAuth2 authentication on the first query.\n")
    conn = connect(args.env)

    print("Reading schema …")
    schema = get_schema(conn, table_ref)
    all_cols = schema["Column"].tolist()
    numeric_cols, cat_cols = classify_columns(schema)

    print("Counting rows …")
    total_rows = get_row_count(conn, table_ref)

    from_clause = _sample_clause(table_ref, args.sample, total_rows)
    sampled = args.sample if args.sample and args.sample < total_rows else None
    if sampled:
        print(f"Using BERNOULLI sample (~{sampled:,} rows) for analysis …")

    print("Fetching sample rows …")
    sample_df = get_sample_rows(conn, table_ref)

    print("Computing null counts …")
    analysis_rows = sampled or total_rows
    nulls = get_null_summary(conn, from_clause, all_cols, analysis_rows)

    print("Computing numeric statistics …")
    num_stats = get_numeric_stats(conn, from_clause, numeric_cols)

    print("Computing cardinality for non-numeric columns …")
    cardinality = get_cardinality(conn, from_clause, cat_cols, top_n=5)

    print("Detecting partition columns …")
    partition_cols = detect_partition_cols(conn, from_clause, cat_cols)
    partitions = get_partition_distribution(conn, table_ref, partition_cols)

    report = render_report(
        env=args.env,
        table_ref=table_ref,
        total_rows=total_rows,
        sampled_rows=sampled,
        schema=schema,
        sample=sample_df,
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
        description="Exploratory Data Analysis for the Remitly lakehouse",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--table", required=True,
        help="Table to profile: 'schema.table' or 'catalog.schema.table'",
    )
    parser.add_argument(
        "--env", default="preprod", choices=["preprod", "prod"],
        help="Lakehouse environment (default: preprod)",
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Target number of rows for BERNOULLI sampling (default: full scan)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Write the report to this file instead of stdout",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
