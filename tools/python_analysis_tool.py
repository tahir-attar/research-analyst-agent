"""
Python Analysis Tool: lets the agent run pandas/matplotlib code for
calculations, aggregations, and chart generation that go beyond what SQL
conveniently expresses (e.g. % change, correlations, plots).

SAFETY NOTE: this executes model-generated Python. For a local demo this
runs in-process with a restricted globals dict and a timeout. For anything
beyond a personal demo (client-facing, shared server), run this inside a
Docker/gVisor sandbox instead of in-process exec. Do NOT expose this tool
on a multi-tenant or internet-facing deployment as-is.
"""

import io
import os
import contextlib
import threading
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from langchain_core.tools import tool

from tools.snowflake_conn import get_connection

CHART_OUTPUT_DIR = "outputs/charts"

os.makedirs(CHART_OUTPUT_DIR, exist_ok=True)

_chart_counter = {"n": 0}


class TimeoutException(Exception):
    pass


def _load_tables():
    conn = get_connection()
    cursor = conn.cursor()
    
    def fetch(table):
        cursor.execute(f"SELECT * FROM {table}")
        rows = cursor.fetchall()
        cols = [desc[0] for desc in cursor.description]
        return pd.DataFrame(rows, columns=cols)
    
    sales = fetch("SALES")
    marketing_spend = fetch("MARKETING_SPEND")
    customers = fetch("CUSTOMERS")
    
    cursor.close()
    conn.close()
    return sales, marketing_spend, customers


@tool("python_analysis")
def python_analysis(code: str) -> str:
    """
    Execute Python (pandas/matplotlib) code for analysis that's awkward in
    SQL: percent-change calculations, correlations, multi-step aggregation,
    or generating a chart. The dataframes `sales`, `marketing_spend`, and
    `customers` are pre-loaded as pandas DataFrames — do not re-load them.

    To save a chart, call `save_chart(fig, "descriptive_name")` — it will
    be saved to outputs/charts/ and the path returned.

    Print anything you want returned to stdout; the tool returns captured
    stdout. Code runs with a 10 second timeout and no filesystem/network
    access beyond the chart save helper.

    Args:
        code: Python code to execute. `sales`, `marketing_spend`,
              `customers` DataFrames and `pd`, `plt`, `save_chart` are
              available in scope.
    """
    sales, marketing_spend, customers = _load_tables()

    def save_chart(fig, name: str) -> str:
        _chart_counter["n"] += 1
        path = os.path.join(CHART_OUTPUT_DIR, f"{_chart_counter['n']:02d}_{name}.png")
        fig.savefig(path, bbox_inches="tight", dpi=120)
        plt.close(fig)
        return path

    safe_globals = {
        "pd": pd,
        "plt": plt,
        "sales": sales,
        "marketing_spend": marketing_spend,
        "customers": customers,
        "save_chart": save_chart,
        "__builtins__": {
            "len": len, "range": range, "sum": sum, "min": min, "max": max,
            "round": round, "sorted": sorted, "list": list, "dict": dict,
            "print": print, "enumerate": enumerate, "zip": zip, "abs": abs,
            "float": float, "int": int, "str": str,
        },
    }

    stdout = io.StringIO()
    # Thread-based timeout so this works on Windows (signal.SIGALRM is
    # Unix-only). We run the user code in a worker thread and wait up to
    # 10s for it. Note: a hung thread can't be force-killed in Python, so
    # this bounds *waiting*, not the thread itself -- fine for a local demo
    # where the risk is a slow query, not malicious infinite loops. For a
    # hardened deployment, use the Docker/gVisor sandbox mentioned above.
    result_holder = {"error": None}

    def _run():
        try:
            with contextlib.redirect_stdout(stdout):
                exec(code, safe_globals)
        except Exception as e:
            result_holder["error"] = f"ERROR executing code: {type(e).__name__}: {e}"

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=10)

    if worker.is_alive():
        return "ERROR: Code execution timed out (10s limit)"
    if result_holder["error"]:
        return result_holder["error"]

    output = stdout.getvalue().strip()
    return output if output else "(code executed with no printed output)"