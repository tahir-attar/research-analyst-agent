"""
Generates a synthetic sales + marketing dataset and loads it into a local
DuckDB file so the agent's SQL tool has something realistic to query.

Tables:
  - sales(order_id, order_date, region, product, category, units, unit_price, revenue, customer_segment)
  - marketing_spend(campaign_id, start_date, end_date, channel, region, product_category, spend, impressions, clicks)
  - customers(customer_id, segment, region, signup_date, churned)

Run:
  python generate_sample_data.py
Produces:
  ./business.duckdb
"""

import duckdb
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

REGIONS = ["North", "South", "East", "West"]
PRODUCTS = {
    "Widget Pro": "Hardware",
    "Widget Lite": "Hardware",
    "CloudSync": "Software",
    "DataGuard": "Software",
    "SupportPlus": "Services",
}
SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]
CHANNELS = ["Search Ads", "Social Ads", "Email", "Affiliate", "Events"]

# ---------- sales ----------
n_orders = 6000
start = datetime(2024, 1, 1)
dates = [start + timedelta(days=int(d)) for d in np.random.randint(0, 550, n_orders)]

# Deliberately inject a Q3 2025 signup/revenue dip in "South" region + "Widget Lite"
# so the agent has something real to discover.
rows = []
for i in range(n_orders):
    d = dates[i]
    region = np.random.choice(REGIONS, p=[0.3, 0.35, 0.2, 0.15])
    product = np.random.choice(list(PRODUCTS.keys()))
    category = PRODUCTS[product]
    segment = np.random.choice(SEGMENTS, p=[0.5, 0.35, 0.15])

    base_units = np.random.poisson(8) + 1
    unit_price = {
        "Widget Pro": 120, "Widget Lite": 45, "CloudSync": 300,
        "DataGuard": 250, "SupportPlus": 80,
    }[product]

    # inject dip: July-Sept 2025, South region, Widget Lite -> demand drops ~55%
    dip = (
        region == "South"
        and product == "Widget Lite"
        and datetime(2025, 7, 1) <= d <= datetime(2025, 9, 30)
    )
    units = max(int(base_units * (0.45 if dip else 1.0)), 0)
    revenue = round(units * unit_price * np.random.uniform(0.95, 1.05), 2)

    rows.append([i + 1, d.date().isoformat(), region, product, category, units, unit_price, revenue, segment])

sales = pd.DataFrame(rows, columns=[
    "order_id", "order_date", "region", "product", "category",
    "units", "unit_price", "revenue", "customer_segment"
])

# ---------- marketing spend ----------
camp_rows = []
cid = 1
d = start
while d < datetime(2025, 7, 1) + timedelta(days=180):
    for region in REGIONS:
        for channel in CHANNELS:
            spend_base = np.random.uniform(2000, 9000)
            # cut South region's Widget Lite-driving channels (Search/Social) in Q3 2025
            cut = (
                region == "South"
                and channel in ("Search Ads", "Social Ads")
                and datetime(2025, 7, 1) <= d <= datetime(2025, 9, 30)
            )
            spend = spend_base * (0.4 if cut else 1.0)
            impressions = int(spend * np.random.uniform(20, 40))
            clicks = int(impressions * np.random.uniform(0.01, 0.04))
            camp_rows.append([
                cid, d.date().isoformat(), (d + timedelta(days=30)).date().isoformat(),
                channel, region, np.random.choice(["Hardware", "Software", "Services"]),
                round(spend, 2), impressions, clicks
            ])
            cid += 1
    d += timedelta(days=30)

marketing = pd.DataFrame(camp_rows, columns=[
    "campaign_id", "start_date", "end_date", "channel", "region",
    "product_category", "spend", "impressions", "clicks"
])

# ---------- customers ----------
n_customers = 2500
cust_rows = []
for i in range(n_customers):
    signup = start + timedelta(days=int(np.random.randint(0, 550)))
    region = np.random.choice(REGIONS)
    segment = np.random.choice(SEGMENTS, p=[0.5, 0.35, 0.15])
    churn_boost = region == "South" and datetime(2025, 7, 1) <= signup <= datetime(2025, 9, 30)
    churned = np.random.random() < (0.35 if churn_boost else 0.12)
    cust_rows.append([i + 1, segment, region, signup.date().isoformat(), churned])

customers = pd.DataFrame(cust_rows, columns=[
    "customer_id", "segment", "region", "signup_date", "churned"
])

# ---------- write to DuckDB ----------
# Cast date columns to proper DATE type (not just ISO strings) so downstream
# SQL can use date functions like strftime/date_trunc without manual casts.
con = duckdb.connect("business.duckdb")
con.execute("CREATE OR REPLACE TABLE sales AS SELECT * REPLACE (order_date::DATE AS order_date) FROM sales")
con.execute("""
    CREATE OR REPLACE TABLE marketing_spend AS
    SELECT * REPLACE (start_date::DATE AS start_date, end_date::DATE AS end_date)
    FROM marketing
""")
con.execute("CREATE OR REPLACE TABLE customers AS SELECT * REPLACE (signup_date::DATE AS signup_date) FROM customers")
con.close()

print("Created business.duckdb with tables: sales, marketing_spend, customers")
print(f"  sales: {len(sales)} rows")
print(f"  marketing_spend: {len(marketing)} rows")
print(f"  customers: {len(customers)} rows")
print("\nHint for demo: ask the agent about the Q3 2025 dip in South region Widget Lite sales.")
