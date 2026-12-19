"""
Single source of truth for the Snowflake connection.

Credentials come from environment variables (loaded from .env if present) so
they never live in source. Every module that touches Snowflake goes through
get_connection() here -- previously the same user/password was pasted into
five separate files.
"""

import os
import sys

import snowflake.connector
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

_REQUIRED = ("SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD", "SNOWFLAKE_ACCOUNT")


def enable_utf8_stdout() -> None:
    """
    Make print() safe for emoji on Windows consoles.

    Windows defaults stdout to cp1252, which raises UnicodeEncodeError on
    characters like the check mark used in this project's scripts. Scripts
    with emoji in their output call this first.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def get_config(include_db: bool = True) -> dict:
    """Build the connector kwargs from env vars.

    Args:
        include_db: False for bootstrap scripts that run before the database
            and schema exist (setup_snowflake.py, test_snowflake.py).
    """
    missing = [k for k in _REQUIRED if not os.environ.get(k)]
    if missing:
        raise RuntimeError(
            f"Missing Snowflake credentials: {', '.join(missing)}. "
            "Copy .env.example to .env and fill it in."
        )

    config = {
        "user": os.environ["SNOWFLAKE_USER"],
        "password": os.environ["SNOWFLAKE_PASSWORD"],
        "account": os.environ["SNOWFLAKE_ACCOUNT"],
    }
    if include_db:
        config.update({
            "warehouse": os.environ.get("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH"),
            "database": os.environ.get("SNOWFLAKE_DATABASE", "RESEARCH_AGENT_DB"),
            "schema": os.environ.get("SNOWFLAKE_SCHEMA", "ANALYST"),
        })
    return config


def get_connection(include_db: bool = True):
    return snowflake.connector.connect(**get_config(include_db))


def get_schema_name() -> str:
    return os.environ.get("SNOWFLAKE_SCHEMA", "ANALYST")
