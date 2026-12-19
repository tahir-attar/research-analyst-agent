"""
SQL Tool: lets the agent query Snowflake instead of local DuckDB.
Safety: read-only. Only SELECT/WITH statements are permitted.

Also exposes describe_table, so when a query fails on a bad column name the
critic's "inspect the schema" replan has an actual tool to call instead of
guessing again.
"""

from langchain_core.tools import tool

from tools.snowflake_conn import get_connection, get_schema_name

SCHEMA_DESCRIPTION = """
Column names are ordinary uppercase Snowflake identifiers, so unquoted SQL
works normally (segment, SEGMENT and "SEGMENT" all resolve). If a query ever
fails with "invalid identifier", call describe_table to get the real columns
rather than guessing.

Available tables:

SALES(order_id, order_date, region, product, category, units, unit_price, revenue, customer_segment)
  - region: North | South | East | West
  - product: Widget Pro | Widget Lite | CloudSync | DataGuard | SupportPlus
  - category: Hardware | Software | Services
  - customer_segment: SMB | Mid-Market | Enterprise

MARKETING_SPEND(campaign_id, start_date, end_date, channel, region, product_category, spend, impressions, clicks)
  - channel: Search Ads | Social Ads | Email | Affiliate | Events

CUSTOMERS(customer_id, segment, region, signup_date, churned)
  - segment: SMB | Mid-Market | Enterprise
  - churned: boolean
"""


def _is_read_only(query: str) -> bool:
    q = query.strip().lower()
    return q.startswith("select") or q.startswith("with")


def _as_markdown(columns, rows) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(str(val) for val in row) + " |" for row in rows]
    return "\n".join([header, separator] + body)


@tool("sql_query")
def sql_query(query: str) -> str:
    """
    Run a read-only SQL query against Snowflake business database
    and return results as a markdown table. Only SELECT/WITH statements are
    permitted. Use this tool to pull sales, marketing spend, or customer data.

    Args:
        query: A Snowflake SQL SELECT statement.
    """
    if not _is_read_only(query):
        return "ERROR: Only SELECT/WITH (read-only) queries are permitted."

    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(query)
        results = cursor.fetchmany(40)
        columns = [desc[0] for desc in cursor.description]
        cursor.close()
        conn.close()
    except Exception as e:
        return (
            f"ERROR executing query: {e}\n\n"
            "Hint: call describe_table to confirm the real table and column "
            "names before retrying."
        )

    if not results:
        return "Query returned 0 rows."

    return _as_markdown(columns, results)


@tool("describe_table")
def describe_table(table_name: str) -> str:
    """
    List the real column names and data types of a table in the business
    database. Call this when a SQL query fails with "invalid identifier" or
    when you are unsure a column exists. Pass an empty string to list every
    table and its columns.

    Args:
        table_name: Table to describe (e.g. "customers"), or "" for all tables.
    """
    schema = get_schema_name()
    where = "table_schema = %s"
    params = [schema]
    if table_name.strip():
        where += " AND UPPER(table_name) = UPPER(%s)"
        params.append(table_name.strip())

    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            f"""
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE {where}
            ORDER BY table_name, ordinal_position
            """,
            params,
        )
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
    except Exception as e:
        return f"ERROR describing table: {e}"

    if not rows:
        return (
            f"No table named '{table_name}' found in schema {schema}. "
            "Call describe_table with an empty string to list all tables."
        )

    return _as_markdown(["TABLE_NAME", "COLUMN_NAME", "DATA_TYPE"], rows)


def get_schema_description() -> str:
    return SCHEMA_DESCRIPTION
