import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import duckdb

from tools.snowflake_conn import enable_utf8_stdout

enable_utf8_stdout()

con = duckdb.connect("data/business.duckdb", read_only=True)

tables = ["sales", "marketing_spend", "customers"]

for table in tables:
    df = con.execute(f"SELECT * FROM {table}").fetchdf()
    df.to_csv(f"data/{table}.csv", index=False)
    print(f"✅ Exported {table} — {len(df)} rows")

con.close()