"""
One-time bootstrap: creates the database and schema the agent queries.

Run from the project root:
  python setup_snowflake.py
"""

import os

from tools.snowflake_conn import get_connection, enable_utf8_stdout

enable_utf8_stdout()

DATABASE = os.environ.get("SNOWFLAKE_DATABASE", "RESEARCH_AGENT_DB")
SCHEMA = os.environ.get("SNOWFLAKE_SCHEMA", "ANALYST")

# include_db=False: the database doesn't exist yet on a first run, so
# connecting *to* it would fail.
conn = get_connection(include_db=False)
cursor = conn.cursor()

cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DATABASE}")
print("✅ Database created")

cursor.execute(f"USE DATABASE {DATABASE}")

cursor.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
print("✅ Schema created")

cursor.execute(f"USE SCHEMA {SCHEMA}")

print("\n✅ Setup complete!")
print(f"Database: {DATABASE}")
print(f"Schema: {SCHEMA}")

cursor.close()
conn.close()
