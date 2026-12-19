"""
Loads data/*.csv into Snowflake.

Run from the project root:
  python tools/upload_to_snowflake.py
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from snowflake.connector.pandas_tools import write_pandas

from tools.snowflake_conn import get_connection, enable_utf8_stdout

enable_utf8_stdout()

TABLES = ["sales", "marketing_spend", "customers"]

conn = get_connection()

for table in TABLES:
    df = pd.read_csv(f"data/{table}.csv")

    # quote_identifiers=False so columns are created as normal uppercase
    # Snowflake identifiers (SEGMENT, REGION, ...). With the default True,
    # pandas' lowercase headers become case-sensitive "segment" columns that
    # unquoted SQL can never resolve.
    success, nchunks, nrows, _ = write_pandas(
        conn, df, table.upper(),
        auto_create_table=True,
        overwrite=True,
        quote_identifiers=False,
    )
    print(f"✅ Uploaded {table} — {nrows} rows")

conn.close()
