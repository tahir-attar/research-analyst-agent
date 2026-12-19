"""
Connectivity smoke test. Run from the project root:
  python test_snowflake.py
"""

from tools.snowflake_conn import get_connection, enable_utf8_stdout

enable_utf8_stdout()

conn = get_connection(include_db=False)
cursor = conn.cursor()

cursor.execute("SHOW DATABASES")
rows = cursor.fetchall()
print("Your databases:")
for row in rows:
    print(" -", row[1])  # row[1] is the database name

cursor.close()
conn.close()
