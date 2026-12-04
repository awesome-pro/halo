"""Deterministic multi-domain task generators with disjoint train/dev/fresh-unseen/OOD families.

Every task is procedurally generated from a seeded RNG, paired with a verified ground-truth reference
solution, and deterministically verifiable locally with zero external API calls.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import sqlite3
from decimal import Decimal, ROUND_HALF_UP
from typing import Any


def _d2(val: Decimal) -> float:
    return float(val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


# =============================================================================
# DOMAIN 1: Multi-Table SQLite Analytics & Edge-Case Querying (sql_analytics)
# =============================================================================

def _run_sqlite(ddl_and_inserts: str, query: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(ddl_and_inserts)
        cur = conn.execute(query)
        cols = [d[0].lower() for d in (cur.description or [])]
        rows = cur.fetchall()
        return cols, rows
    finally:
        conn.close()


def _gen_sql_ecommerce(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    regions = ["NA", "EU", "APAC", "LATAM"]
    tiers = ["standard", "pro", "enterprise"]
    min_orders = rng.choice([1, 2, 3])
    cutoff = rng.choice(["2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01"])
    top_k = rng.choice([3, 4, 5, 6, 8, 10])
    exclude_tier = rng.choice([None, "standard", "pro", "enterprise"])

    ddl = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    tier TEXT NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    discount_pct REAL
);
CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    qty INTEGER NOT NULL,
    unit_price REAL NOT NULL
);
CREATE TABLE refunds (
    refund_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    refund_amount REAL
);
"""
    stmts = [ddl.strip()]
    n_cust = rng.randint(10, 14)
    for cid in range(1, n_cust + 1):
        stmts.append(
            f"INSERT INTO customers VALUES ({cid}, 'Cust_{cid}', '{rng.choice(regions)}', '{rng.choice(tiers)}');"
        )
    oid = 1
    iid = 1
    rid = 1
    months = ["01", "02", "03", "04", "05", "06", "07", "08"]
    for cid in range(1, n_cust + 1):
        k_ord = rng.randint(1, 6)
        for _ in range(k_ord):
            m = rng.choice(months)
            day = f"{rng.randint(1, 28):02d}"
            status = rng.choices(["completed", "cancelled", "pending"], weights=[72, 18, 10])[0]
            disc = "NULL" if rng.random() < 0.3 else str(rng.choice([0.0, 5.0, 10.0, 15.0]))
            stmts.append(f"INSERT INTO orders VALUES ({oid}, {cid}, '2026-{m}-{day}', '{status}', {disc});")
            for _ in range(rng.randint(1, 3)):
                qty = rng.randint(1, 5)
                price = round(rng.choice([19.5, 45.0, 80.0, 120.25, 250.0]), 2)
                stmts.append(f"INSERT INTO order_items VALUES ({iid}, {oid}, {qty}, {price});")
                iid += 1
            if status == "completed" and rng.random() < 0.35:
                amt = "NULL" if rng.random() < 0.25 else str(round(rng.uniform(5.0, 60.0), 2))
                stmts.append(f"INSERT INTO refunds VALUES ({rid}, {oid}, {amt});")
                rid += 1
            oid += 1

    script = "\n".join(stmts)
    tier_clause = f" AND c.tier != '{exclude_tier}'" if exclude_tier else ""
    tier_text = f" Exclude customers whose tier is '{exclude_tier}'." if exclude_tier else ""

    ref_sql = f"""
WITH order_gross AS (
    SELECT
        o.order_id,
        o.customer_id,
        SUM(oi.qty * oi.unit_price) * (1.0 - COALESCE(o.discount_pct, 0.0) / 100.0) AS discounted_gross
    FROM orders o
    JOIN order_items oi ON oi.order_id = o.order_id
    WHERE o.status = 'completed' AND o.order_date >= '{cutoff}'
    GROUP BY o.order_id, o.customer_id, o.discount_pct
),
order_refund AS (
    SELECT order_id, SUM(COALESCE(refund_amount, 0.0)) AS total_refund
    FROM refunds
    GROUP BY order_id
),
cust_net AS (
    SELECT
        c.customer_id,
        c.region,
        COUNT(og.order_id) AS completed_orders,
        ROUND(SUM(og.discounted_gross - COALESCE(r.total_refund, 0.0)), 2) AS net_revenue
    FROM customers c
    JOIN order_gross og ON og.customer_id = c.customer_id
    LEFT JOIN order_refund r ON r.order_id = og.order_id
    WHERE 1=1{tier_clause}
    GROUP BY c.customer_id, c.region
    HAVING COUNT(og.order_id) >= {min_orders}
)
SELECT customer_id, region, completed_orders, net_revenue
FROM cust_net
ORDER BY net_revenue DESC, customer_id ASC
LIMIT {top_k};
""".strip()

    cols, rows = _run_sqlite(script, ref_sql)
    if len(rows) < 2:
        # guarantee non-trivial rows by lowering min_orders to 1
        min_orders = 1
        ref_sql = ref_sql.replace(f"HAVING COUNT(og.order_id) >= {2}", "HAVING COUNT(og.order_id) >= 1").replace(
            f"HAVING COUNT(og.order_id) >= {3}", "HAVING COUNT(og.order_id) >= 1"
        )
        cols, rows = _run_sqlite(script, ref_sql)

    prompt = (
        "Write a single valid SQLite query for the schema below.\n\n"
        f"Schema:\n```sql\n{ddl.strip()}\n```\n\n"
        "Requirements:\n"
        f"- Include only orders with `status = 'completed'` and `order_date >= '{cutoff}'`.\n"
        "- For each qualifying order, compute `discounted_gross = SUM(qty * unit_price) * (1.0 - COALESCE(discount_pct, 0.0) / 100.0)`.\n"
        "- Subtract total refunds per order (`COALESCE(refund_amount, 0.0)`, summed per `order_id` before joining so multiple refunds do not duplicate order totals).\n"
        f"- Aggregate per customer (`customer_id`, `region`), keeping only customers with at least {min_orders} qualifying completed orders.{tier_text}\n"
        "- Round `net_revenue` to 2 decimal places (`ROUND(..., 2)`).\n"
        f"- Output exact columns: `customer_id, region, completed_orders, net_revenue`.\n"
        f"- Sort by `net_revenue DESC, customer_id ASC` and return at most {top_k} rows.\n\n"
        "Return ONLY the SQL query inside a ```sql ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "sql_analytics",
        "family": "ecommerce_ledger",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"setup_sql": script, "expected_cols": cols, "expected_rows": rows},
        "reference_answer": f"```sql\n{ref_sql}\n```",
    }


def _gen_sql_incidents(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    tiers = ["tier0", "tier1", "tier2"]
    target_tier = rng.choice(["tier0", "tier1", "tier2"])
    min_sev = rng.choice([1, 2, 3])
    min_dur = rng.choice([0.0, 5.0, 10.0, 15.0, 20.0])
    top_k = rng.choice([3, 4, 5, 6, 8])
    ddl = """
CREATE TABLE services (
    service_id INTEGER PRIMARY KEY,
    service_name TEXT NOT NULL,
    tier TEXT NOT NULL,
    slo_minutes REAL NOT NULL
);
CREATE TABLE incidents (
    incident_id INTEGER PRIMARY KEY,
    service_id INTEGER NOT NULL,
    severity INTEGER NOT NULL,
    duration_min REAL,
    resolved INTEGER NOT NULL
);
"""
    stmts = [ddl.strip()]
    n_svc = rng.randint(8, 12)
    for sid in range(1, n_svc + 1):
        t = rng.choice(tiers) if sid > 3 else target_tier
        slo = rng.choice([30.0, 45.0, 60.0, 90.0])
        stmts.append(f"INSERT INTO services VALUES ({sid}, 'svc_{sid}', '{t}', {slo});")
    iid = 1
    for sid in range(1, n_svc + 1):
        for _ in range(rng.randint(1, 5)):
            sev = rng.randint(1, 4)
            res = rng.choices([1, 0], weights=[80, 20])[0]
            dur = "NULL" if (res == 0 or rng.random() < 0.15) else str(round(rng.uniform(10.0, 140.0), 1))
            stmts.append(f"INSERT INTO incidents VALUES ({iid}, {sid}, {sev}, {dur}, {res});")
            iid += 1
    script = "\n".join(stmts)
    if difficulty == "hard":
        ref_sql = f"""
SELECT
    s.service_id,
    s.service_name,
    COUNT(CASE WHEN i.resolved = 1 AND i.severity >= {min_sev} AND i.duration_min IS NOT NULL AND i.duration_min >= {min_dur} THEN 1 END) AS qual_incidents,
    ROUND(COALESCE(AVG(CASE WHEN i.resolved = 1 AND i.severity >= {min_sev} AND i.duration_min >= {min_dur} THEN i.duration_min END), 0.0), 2) AS avg_mttr,
    SUM(CASE WHEN i.resolved = 1 AND i.severity >= {min_sev} AND i.duration_min >= {min_dur} AND i.duration_min > s.slo_minutes THEN 1 ELSE 0 END) AS slo_breaches
FROM services s
LEFT JOIN incidents i ON i.service_id = s.service_id
WHERE s.tier = '{target_tier}'
GROUP BY s.service_id, s.service_name
ORDER BY slo_breaches DESC, avg_mttr DESC, s.service_id ASC
LIMIT {top_k};
""".strip()
        extra_req = (
            f"- Filter `services` to `tier = '{target_tier}'`, keeping ALL services in that tier via `LEFT JOIN` even if they have 0 qualifying incidents.\n"
            f"- A qualifying incident has `resolved = 1`, `severity >= {min_sev}`, `duration_min IS NOT NULL`, and `duration_min >= {min_dur}`.\n"
            "- Compute `qual_incidents` (count of qualifying incidents), `avg_mttr` (`ROUND(COALESCE(AVG(duration_min), 0.0), 2)` over qualifying incidents), "
            "and `slo_breaches` (count of qualifying incidents where `duration_min > s.slo_minutes`).\n"
            "- Output exact columns: `service_id, service_name, qual_incidents, avg_mttr, slo_breaches`.\n"
            f"- Sort by `slo_breaches DESC, avg_mttr DESC, service_id ASC` and return at most {top_k} rows."
        )
    else:
        ref_sql = f"""
SELECT
    s.service_id,
    s.tier,
    COUNT(i.incident_id) AS resolved_high_sev,
    ROUND(AVG(i.duration_min), 2) AS avg_mttr
FROM services s
JOIN incidents i ON i.service_id = s.service_id
WHERE i.resolved = 1 AND i.severity >= {min_sev} AND i.duration_min IS NOT NULL AND i.duration_min >= {min_dur}
GROUP BY s.service_id, s.tier
ORDER BY avg_mttr DESC, s.service_id ASC
LIMIT {top_k};
""".strip()
        extra_req = (
            f"- Join `services` and `incidents`, keeping only rows with `resolved = 1`, `severity >= {min_sev}`, `duration_min IS NOT NULL`, and `duration_min >= {min_dur}`.\n"
            "- Aggregate by `service_id, tier` to compute `resolved_high_sev = COUNT(incident_id)` and `avg_mttr = ROUND(AVG(duration_min), 2)`.\n"
            "- Output exact columns: `service_id, tier, resolved_high_sev, avg_mttr`.\n"
            f"- Sort by `avg_mttr DESC, service_id ASC` and return at most {top_k} rows."
        )
    cols, rows = _run_sqlite(script, ref_sql)
    prompt = (
        "Write a single valid SQLite query for the schema below.\n\n"
        f"Schema:\n```sql\n{ddl.strip()}\n```\n\n"
        f"Requirements:\n{extra_req}\n\n"
        "Return ONLY the SQL query inside a ```sql ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "sql_analytics",
        "family": "cloud_incidents",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"setup_sql": script, "expected_cols": cols, "expected_rows": rows},
        "reference_answer": f"```sql\n{ref_sql}\n```",
    }


def _gen_sql_fintech(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    ddl = """
CREATE TABLE fx_rates (
    currency TEXT PRIMARY KEY,
    to_usd REAL NOT NULL
);
CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    owner_type TEXT NOT NULL,
    currency TEXT NOT NULL
);
CREATE TABLE transfers (
    transfer_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    direction TEXT NOT NULL,
    amount REAL NOT NULL,
    fee REAL,
    status TEXT NOT NULL
);
CREATE TABLE holds (
    hold_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    hold_amount REAL NOT NULL,
    active INTEGER NOT NULL
);
"""
    stmts = [
        ddl.strip(),
        "INSERT INTO fx_rates VALUES ('USD', 1.0), ('EUR', 1.1), ('GBP', 1.25), ('JPY', 0.0065);",
    ]
    currencies = ["USD", "EUR", "GBP", "JPY"]
    owners = ["retail", "business"]
    target_owner = rng.choice(owners)
    min_tx_amt = rng.choice([0.0, 50.0, 100.0, 200.0, 300.0])
    top_k = rng.choice([3, 4, 5, 6, 8])
    exclude_cur = rng.choice([None, "JPY", "GBP", "EUR"])
    n_acc = rng.randint(8, 12)
    for aid in range(1, n_acc + 1):
        ow = target_owner if aid <= 5 else rng.choice(owners)
        cur = rng.choice(currencies)
        stmts.append(f"INSERT INTO accounts VALUES ({aid}, '{ow}', '{cur}');")
    tid = 1
    hid = 1
    for aid in range(1, n_acc + 1):
        for _ in range(rng.randint(2, 6)):
            d = rng.choice(["in", "out"])
            amt = round(rng.uniform(100.0, 2000.0), 2)
            fee = "NULL" if rng.random() < 0.3 else str(round(rng.uniform(1.0, 25.0), 2))
            st = rng.choices(["settled", "reversed", "pending"], weights=[75, 15, 10])[0]
            stmts.append(f"INSERT INTO transfers VALUES ({tid}, {aid}, '{d}', {amt}, {fee}, '{st}');")
            tid += 1
        for _ in range(rng.randint(0, 2)):
            hamt = round(rng.uniform(50.0, 400.0), 2)
            act = rng.choice([0, 1])
            stmts.append(f"INSERT INTO holds VALUES ({hid}, {aid}, {hamt}, {act});")
            hid += 1
    script = "\n".join(stmts)
    cur_clause = f" AND a.currency != '{exclude_cur}'" if exclude_cur else ""
    cur_text = f" Exclude accounts in currency `'{exclude_cur}'`." if exclude_cur else ""
    ref_sql = f"""
WITH tx_agg AS (
    SELECT
        account_id,
        SUM(CASE WHEN direction = 'in' THEN amount - COALESCE(fee, 0.0)
                 WHEN direction = 'out' THEN -(amount + COALESCE(fee, 0.0))
                 ELSE 0.0 END) AS net_local
    FROM transfers
    WHERE status = 'settled' AND amount >= {min_tx_amt}
    GROUP BY account_id
),
hold_agg AS (
    SELECT account_id, SUM(hold_amount) AS active_hold_local
    FROM holds
    WHERE active = 1
    GROUP BY account_id
)
SELECT
    a.account_id,
    a.currency,
    ROUND((COALESCE(t.net_local, 0.0) - COALESCE(h.active_hold_local, 0.0)) * fx.to_usd, 2) AS available_usd
FROM accounts a
JOIN fx_rates fx ON fx.currency = a.currency
LEFT JOIN tx_agg t ON t.account_id = a.account_id
LEFT JOIN hold_agg h ON h.account_id = a.account_id
WHERE a.owner_type = '{target_owner}'{cur_clause}
ORDER BY available_usd DESC, a.account_id ASC
LIMIT {top_k};
""".strip()
    cols, rows = _run_sqlite(script, ref_sql)
    prompt = (
        "Write a single valid SQLite query for the schema below.\n\n"
        f"Schema:\n```sql\n{ddl.strip()}\n```\n\n"
        "Requirements:\n"
        f"- Select accounts with `owner_type = '{target_owner}'` (keep accounts with zero qualifying transfers or holds via `LEFT JOIN`).{cur_text}\n"
        f"- Over `transfers` with `status = 'settled'` and `amount >= {min_tx_amt}`, compute per-account `net_local`: `direction = 'in'` contributes `+(amount - COALESCE(fee, 0.0))`, `direction = 'out'` contributes `-(amount + COALESCE(fee, 0.0))`.\n"
        "- Over `holds` with `active = 1`, compute per-account `active_hold_local = SUM(hold_amount)`.\n"
        "- Convert `(COALESCE(net_local, 0.0) - COALESCE(active_hold_local, 0.0))` to USD by multiplying by `fx_rates.to_usd`, rounded to 2 decimal places as `available_usd`.\n"
        "- Output exact columns: `account_id, currency, available_usd`.\n"
        f"- Sort by `available_usd DESC, account_id ASC` and return at most {top_k} rows.\n\n"
        "Return ONLY the SQL query inside a ```sql ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "sql_analytics",
        "family": "fintech_transfers",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"setup_sql": script, "expected_cols": cols, "expected_rows": rows},
        "reference_answer": f"```sql\n{ref_sql}\n```",
    }


def _gen_sql_fresh_supply_chain(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    """Fresh UNSEEN schema family reserved strictly for fresh_unseen split."""
    ddl = """
CREATE TABLE carriers (
    carrier_id INTEGER PRIMARY KEY,
    carrier_name TEXT NOT NULL,
    region TEXT NOT NULL
);
CREATE TABLE shipments (
    shipment_id INTEGER PRIMARY KEY,
    carrier_id INTEGER NOT NULL,
    promised_hours REAL NOT NULL,
    transit_hours REAL,
    delivered INTEGER NOT NULL
);
CREATE TABLE customs_events (
    event_id INTEGER PRIMARY KEY,
    shipment_id INTEGER NOT NULL,
    delay_hours REAL
);
"""
    stmts = [ddl.strip()]
    regions = ["EMEA", "NA", "APAC", "LATAM"]
    target_region = rng.choice(regions)
    grace_hours = rng.choice([0.0, 1.0, 2.0, 4.0, 6.0])
    min_deliv = rng.choice([1, 2])
    top_k = rng.choice([3, 4, 5, 6])
    n_c = rng.randint(6, 9)
    for cid in range(1, n_c + 1):
        reg = target_region if cid <= 4 else rng.choice(regions)
        stmts.append(f"INSERT INTO carriers VALUES ({cid}, 'Carrier_{cid}', '{reg}');")
    sid = 1
    eid = 1
    for cid in range(1, n_c + 1):
        for _ in range(rng.randint(2, 5)):
            prom = rng.choice([24.0, 48.0, 72.0])
            deliv = rng.choices([1, 0], weights=[80, 20])[0]
            tr = "NULL" if deliv == 0 else str(round(rng.uniform(18.0, 90.0), 1))
            stmts.append(f"INSERT INTO shipments VALUES ({sid}, {cid}, {prom}, {tr}, {deliv});")
            for _ in range(rng.randint(0, 2)):
                dh = "NULL" if rng.random() < 0.25 else str(round(rng.uniform(2.0, 18.0), 1))
                stmts.append(f"INSERT INTO customs_events VALUES ({eid}, {sid}, {dh});")
                eid += 1
            sid += 1
    script = "\n".join(stmts)
    ref_sql = f"""
WITH cust_delay AS (
    SELECT shipment_id, SUM(COALESCE(delay_hours, 0.0)) AS customs_hours
    FROM customs_events
    GROUP BY shipment_id
),
ship_eval AS (
    SELECT
        s.carrier_id,
        s.shipment_id,
        (s.transit_hours - COALESCE(cd.customs_hours, 0.0)) AS carrier_hours,
        s.promised_hours
    FROM shipments s
    LEFT JOIN cust_delay cd ON cd.shipment_id = s.shipment_id
    WHERE s.delivered = 1 AND s.transit_hours IS NOT NULL
)
SELECT
    c.carrier_id,
    c.carrier_name,
    COUNT(se.shipment_id) AS delivered_count,
    ROUND(100.0 * SUM(CASE WHEN se.carrier_hours <= se.promised_hours + {grace_hours} THEN 1 ELSE 0 END) / COUNT(se.shipment_id), 2) AS on_time_pct
FROM carriers c
JOIN ship_eval se ON se.carrier_id = c.carrier_id
WHERE c.region = '{target_region}'
GROUP BY c.carrier_id, c.carrier_name
HAVING COUNT(se.shipment_id) >= {min_deliv}
ORDER BY on_time_pct DESC, delivered_count DESC, c.carrier_id ASC
LIMIT {top_k};
""".strip()
    cols, rows = _run_sqlite(script, ref_sql)
    prompt = (
        "Write a single valid SQLite query for the schema below.\n\n"
        f"Schema:\n```sql\n{ddl.strip()}\n```\n\n"
        "Requirements:\n"
        f"- Evaluate carriers in `region = '{target_region}'` over shipments with `delivered = 1` and `transit_hours IS NOT NULL`.\n"
        "- A carrier is NOT blamed for customs delays: for each shipment, compute `customs_hours = SUM(COALESCE(delay_hours, 0.0))` per `shipment_id` (0.0 if no customs events), and `carrier_hours = transit_hours - customs_hours`.\n"
        f"- A shipment is on-time iff `carrier_hours <= promised_hours + {grace_hours}` (including `{grace_hours}`h grace buffer).\n"
        f"- Aggregate per carrier keeping those with `delivered_count >= {min_deliv}`: `delivered_count` and `on_time_pct = ROUND(100.0 * on_time_count / delivered_count, 2)`.\n"
        "- Output exact columns: `carrier_id, carrier_name, delivered_count, on_time_pct`.\n"
        f"- Sort by `on_time_pct DESC, delivered_count DESC, carrier_id ASC` and return at most {top_k} rows.\n\n"
        "Return ONLY the SQL query inside a ```sql ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "sql_analytics",
        "family": "fresh_supply_chain",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"setup_sql": script, "expected_cols": cols, "expected_rows": rows},
        "reference_answer": f"```sql\n{ref_sql}\n```",
    }


def _gen_sql_fresh_clinical(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    """Second fresh UNSEEN schema family reserved strictly for fresh_unseen split."""
    ddl = """
CREATE TABLE sites (
    site_id INTEGER PRIMARY KEY,
    country TEXT NOT NULL,
    target_doses INTEGER NOT NULL
);
CREATE TABLE patients (
    patient_id INTEGER PRIMARY KEY,
    site_id INTEGER NOT NULL,
    withdrawn INTEGER NOT NULL
);
CREATE TABLE doses (
    dose_id INTEGER PRIMARY KEY,
    patient_id INTEGER NOT NULL,
    mg REAL NOT NULL,
    valid INTEGER NOT NULL
);
"""
    stmts = [ddl.strip()]
    n_sites = rng.randint(5, 8)
    countries = ["US", "DE", "JP"]
    min_mg = rng.choice([0.0, 25.0, 50.0])
    excl_country = rng.choice([None, "US", "DE", "JP"])
    top_k = rng.choice([3, 4, 5, 6, 8])
    for sid in range(1, n_sites + 1):
        stmts.append(f"INSERT INTO sites VALUES ({sid}, '{rng.choice(countries)}', {rng.choice([3, 4])});")
    pid = 1
    did = 1
    for sid in range(1, n_sites + 1):
        for _ in range(rng.randint(3, 6)):
            w = rng.choices([0, 1], weights=[75, 25])[0]
            stmts.append(f"INSERT INTO patients VALUES ({pid}, {sid}, {w});")
            for _ in range(rng.randint(1, 5)):
                mg = rng.choice([25.0, 50.0, 75.0])
                v = rng.choices([1, 0], weights=[82, 18])[0]
                stmts.append(f"INSERT INTO doses VALUES ({did}, {pid}, {mg}, {v});")
                did += 1
            pid += 1
    script = "\n".join(stmts)
    c_clause = f"WHERE s.country != '{excl_country}'" if excl_country else ""
    c_text = f" Exclude sites in country `'{excl_country}'`." if excl_country else ""
    ref_sql = f"""
WITH patient_doses AS (
    SELECT
        p.patient_id,
        p.site_id,
        COUNT(CASE WHEN d.valid = 1 AND d.mg >= {min_mg} THEN 1 END) AS valid_doses,
        COALESCE(SUM(CASE WHEN d.valid = 1 AND d.mg >= {min_mg} THEN d.mg ELSE 0.0 END), 0.0) AS valid_mg
    FROM patients p
    LEFT JOIN doses d ON d.patient_id = p.patient_id
    WHERE p.withdrawn = 0
    GROUP BY p.patient_id, p.site_id
)
SELECT
    s.site_id,
    s.country,
    COUNT(pd.patient_id) AS active_patients,
    SUM(CASE WHEN pd.valid_doses >= s.target_doses THEN 1 ELSE 0 END) AS adherent_patients,
    ROUND(COALESCE(AVG(pd.valid_mg), 0.0), 2) AS avg_valid_mg
FROM sites s
LEFT JOIN patient_doses pd ON pd.site_id = s.site_id
{c_clause}
GROUP BY s.site_id, s.country
ORDER BY adherent_patients DESC, avg_valid_mg DESC, s.site_id ASC
LIMIT {top_k};
""".strip()
    cols, rows = _run_sqlite(script, ref_sql)
    prompt = (
        "Write a single valid SQLite query for the schema below.\n\n"
        f"Schema:\n```sql\n{ddl.strip()}\n```\n\n"
        "Requirements:\n"
        f"- Consider only active patients (`withdrawn = 0`). Keep all qualifying sites via `LEFT JOIN`.{c_text}\n"
        f"- For each active patient, count `valid_doses` (`valid = 1` and `mg >= {min_mg}`) and sum `valid_mg` (`mg` where `valid = 1` and `mg >= {min_mg}`, 0.0 if none).\n"
        "- An active patient is adherent iff `valid_doses >= sites.target_doses`.\n"
        "- Aggregate per site: `site_id`, `country`, `active_patients`, `adherent_patients`, and `avg_valid_mg` (`ROUND(COALESCE(AVG(valid_mg), 0.0), 2)`).\n"
        f"- Sort by `adherent_patients DESC, avg_valid_mg DESC, site_id ASC` and return at most {top_k} rows.\n\n"
        "Return ONLY the SQL query inside a ```sql ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "sql_analytics",
        "family": "fresh_clinical",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"setup_sql": script, "expected_cols": cols, "expected_rows": rows},
        "reference_answer": f"```sql\n{ref_sql}\n```",
    }


# =============================================================================
# DOMAIN 2: Strict JSON Policy Engine & Billing/Audit Calculation (json_policy)
# =============================================================================

def _gen_json_tiered_invoice(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    tax_rate = Decimal(rng.choice(["0.07", "0.08", "0.095", "0.10"]))
    rebate_threshold = Decimal(rng.choice(["500", "800", "1000"]))
    rebate_pct = Decimal(rng.choice(["0.05", "0.08", "0.10"]))
    credit_limit = Decimal(rng.choice(["900", "1200", "1600"]))
    tax_exempt = rng.choice([True, False])
    n_lines = rng.randint(5, 8) if difficulty == "hard" else rng.randint(4, 6)

    skus = [f"SKU-{i:02d}" for i in range(1, n_lines + 1)]
    if rng.random() < 0.5:
        skus[-1] = skus[0]  # deliberate duplicate SKU flag!

    lines = []
    for idx in range(n_lines):
        qty = rng.randint(1, 12)
        unit = Decimal(str(rng.choice([24.50, 39.00, 55.25, 85.00, 110.00, 145.50])))
        promo = rng.choice([0, 0, 10, 15, 20])
        taxable = rng.choice([True, True, False])
        lines.append(
            {
                "line_id": f"L{idx+1}",
                "sku": skus[idx],
                "qty": qty,
                "unit_price": float(unit),
                "promo_pct": promo,
                "taxable": taxable,
            }
        )

    # Exact Decimal ground truth
    subtotal = Decimal("0")
    taxable_sub = Decimal("0")
    seen_skus = set()
    flags = set()
    for ln in lines:
        if ln["sku"] in seen_skus:
            flags.add("DUPLICATE_SKU")
        seen_skus.add(ln["sku"])
        gross = Decimal(str(ln["qty"])) * Decimal(str(ln["unit_price"]))
        net_line = (gross * (Decimal("100") - Decimal(str(ln["promo_pct"]))) / Decimal("100")).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        subtotal += net_line
        if ln["taxable"]:
            taxable_sub += net_line

    volume_rebate = Decimal("0.00")
    if subtotal >= rebate_threshold:
        volume_rebate = (subtotal * rebate_pct).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    # Proportional rebate reduction on taxable share
    taxable_after_rebate = taxable_sub
    if volume_rebate > 0 and subtotal > 0:
        taxable_rebate = (volume_rebate * taxable_sub / subtotal).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        taxable_after_rebate = taxable_sub - taxable_rebate

    tax_due = Decimal("0.00") if tax_exempt else (taxable_after_rebate * tax_rate).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    grand_total = (subtotal - volume_rebate + tax_due).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if grand_total > credit_limit:
        flags.add("EXCEEDS_CREDIT_LIMIT")
    if volume_rebate > 0:
        flags.add("VOLUME_REBATE_APPLIED")

    expected = {
        "subtotal": _d2(subtotal),
        "volume_rebate": _d2(volume_rebate),
        "tax_due": _d2(tax_due),
        "grand_total": _d2(grand_total),
        "flags": sorted(flags),
    }

    prompt = (
        "Compute the exact invoice audit JSON following every rule below (round intermediate monetary amounts "
        "HALF_UP to 2 decimal places at each step specified).\n\n"
        f"Policy:\n"
        f"- Customer `tax_exempt`: {tax_exempt}\n"
        f"- `tax_rate`: {float(tax_rate)} (applies only to taxable items if not `tax_exempt`)\n"
        f"- `volume_rebate`: if `subtotal >= {float(rebate_threshold)}`, apply `{float(rebate_pct)} * subtotal` (rounded HALF_UP to 2 dp), else `0.0`.\n"
        f"- `taxable_after_rebate`: if `volume_rebate > 0`, subtract `ROUND_HALF_UP(volume_rebate * taxable_subtotal / subtotal, 2)` from `taxable_subtotal`.\n"
        f"- `tax_due`: `0.0` if `tax_exempt` else `ROUND_HALF_UP(taxable_after_rebate * tax_rate, 2)`.\n"
        f"- `grand_total = ROUND_HALF_UP(subtotal - volume_rebate + tax_due, 2)`.\n"
        f"- `credit_limit`: {float(credit_limit)}.\n"
        "- Flags (sorted alphabetically, unique):\n"
        "  * `DUPLICATE_SKU` if any `sku` appears more than once.\n"
        "  * `VOLUME_REBATE_APPLIED` if `volume_rebate > 0`.\n"
        "  * `EXCEEDS_CREDIT_LIMIT` if `grand_total > credit_limit`.\n"
        "- Per line: `net_line = ROUND_HALF_UP(qty * unit_price * (100 - promo_pct) / 100, 2)`.\n\n"
        f"Lines:\n```json\n{json.dumps(lines, indent=2)}\n```\n\n"
        "Return ONLY a JSON object with exact keys `subtotal`, `volume_rebate`, `tax_due`, `grand_total`, `flags` inside ```json ... ```."
    )
    return {
        "id": task_id,
        "domain": "json_policy",
        "family": "tiered_invoice",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"expected_json": expected},
        "reference_answer": f"```json\n{json.dumps(expected, indent=2)}\n```",
    }


def _gen_json_cloud_billing(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    # Progressive brackets on GPU-hours + storage + egress + credit + budget alert
    gpu_hours = rng.randint(60, 420)
    storage_tb = rng.randint(5, 60)
    egress_tb = rng.randint(1, 25)
    t1_cap = rng.choice([100, 120])
    t2_cap = rng.choice([250, 300])
    r1 = Decimal(rng.choice(["2.50", "3.00"]))
    r2 = Decimal(rng.choice(["2.00", "2.40"]))
    r3 = Decimal(rng.choice(["1.60", "1.90"]))
    storage_rate = Decimal(rng.choice(["20.00", "25.00"]))
    free_egress = rng.choice([5, 10])
    egress_rate = Decimal(rng.choice(["40.00", "50.00"]))
    credit = Decimal(rng.choice(["100.00", "250.00", "400.00"]))
    budget = Decimal(rng.choice(["600.00", "900.00", "1200.00"]))

    h1 = min(gpu_hours, t1_cap)
    h2 = min(max(gpu_hours - t1_cap, 0), t2_cap - t1_cap)
    h3 = max(gpu_hours - t2_cap, 0)
    gpu_cost = Decimal(h1) * r1 + Decimal(h2) * r2 + Decimal(h3) * r3
    storage_cost = Decimal(storage_tb) * storage_rate
    egress_cost = Decimal(max(egress_tb - free_egress, 0)) * egress_rate
    gross = gpu_cost + storage_cost + egress_cost
    credits_used = min(gross, credit)
    net_bill = gross - credits_used
    alerts = []
    if net_bill > budget:
        alerts.append("OVER_BUDGET")
    if egress_tb > free_egress:
        alerts.append("EGRESS_SURCHARGE")
    if gpu_hours > t2_cap:
        alerts.append("TIER3_GPU_DISCOUNT")
    alerts.sort()

    expected = {
        "gpu_cost": _d2(gpu_cost),
        "storage_cost": _d2(storage_cost),
        "egress_cost": _d2(egress_cost),
        "credits_used": _d2(credits_used),
        "net_bill": _d2(net_bill),
        "alerts": alerts,
    }
    prompt = (
        "Calculate the exact monthly cloud bill JSON.\n\n"
        f"Usage: `gpu_hours={gpu_hours}`, `storage_tb={storage_tb}`, `egress_tb={egress_tb}`.\n"
        "Pricing rules:\n"
        f"- Progressive GPU tiers: first `{t1_cap}` hrs @ `${float(r1)}/hr`; next `{t2_cap - t1_cap}` hrs (up to `{t2_cap}`) @ `${float(r2)}/hr`; remaining hrs above `{t2_cap}` @ `${float(r3)}/hr`.\n"
        f"- Storage: `${float(storage_rate)}/TB`.\n"
        f"- Egress: first `{free_egress}` TB free; each TB above `{free_egress}` @ `${float(egress_rate)}/TB`.\n"
        f"- Available credits: `${float(credit)}` (applied up to total gross; `net_bill = gross - credits_used`).\n"
        f"- Budget threshold: `${float(budget)}`.\n"
        "- Alerts (sorted alphabetically):\n"
        f"  * `OVER_BUDGET` if `net_bill > {float(budget)}`\n"
        f"  * `EGRESS_SURCHARGE` if `egress_tb > {free_egress}`\n"
        f"  * `TIER3_GPU_DISCOUNT` if `gpu_hours > {t2_cap}`\n\n"
        "Return ONLY a JSON object with exact keys `gpu_cost`, `storage_cost`, `egress_cost`, `credits_used`, `net_bill`, `alerts` inside ```json ... ```."
    )
    return {
        "id": task_id,
        "domain": "json_policy",
        "family": "cloud_billing",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"expected_json": expected},
        "reference_answer": f"```json\n{json.dumps(expected, indent=2)}\n```",
    }


def _gen_json_fresh_insurance(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    """Fresh UNSEEN policy family reserved strictly for fresh_unseen split."""
    deductible = Decimal(rng.choice(["500", "1000", "1500"]))
    oop_max = Decimal(rng.choice(["2500", "3500", "4500"]))
    in_coins = Decimal(rng.choice(["0.20", "0.25"]))
    out_coins = Decimal(rng.choice(["0.40", "0.50"]))
    ded_met = Decimal(rng.choice(["0", "300", "500"]))
    oop_met = ded_met + Decimal(rng.choice(["0", "400", "800"]))

    claims = []
    n_claims = rng.randint(4, 6)
    for i in range(n_claims):
        claims.append(
            {
                "claim_id": f"C{i+1}",
                "allowed_amount": float(rng.choice([250, 600, 950, 1400, 2200, 3100])),
                "in_network": rng.choice([True, True, False]),
                "covered": rng.choices([True, False], weights=[85, 15])[0],
            }
        )

    rem_ded = max(Decimal("0"), deductible - ded_met)
    rem_oop = max(Decimal("0"), oop_max - oop_met)
    patient_total = Decimal("0.00")
    insurer_total = Decimal("0.00")
    denied_ids = []
    for c in claims:
        amt = Decimal(str(c["allowed_amount"]))
        if not c["covered"]:
            denied_ids.append(c["claim_id"])
            patient_total += amt
            continue
        if c["in_network"]:
            d_part = min(amt, rem_ded)
            rem_ded -= d_part
            after_d = amt - d_part
            coins_part = (after_d * in_coins).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            p_share = min(d_part + coins_part, rem_oop)
            rem_oop -= p_share
            patient_total += p_share
            insurer_total += amt - p_share
        else:
            # Out-of-network does NOT count toward in-network OOP max; patient pays out_coins
            p_share = (amt * out_coins).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            patient_total += p_share
            insurer_total += amt - p_share

    expected = {
        "patient_total": _d2(patient_total),
        "insurer_total": _d2(insurer_total),
        "oop_max_reached": rem_oop == Decimal("0"),
        "denied_claims": sorted(denied_ids),
    }
    prompt = (
        "Adjudicate the ordered sequence of insurance claims below and output the exact JSON summary.\n\n"
        f"Plan parameters:\n"
        f"- In-network annual `deductible = {float(deductible)}` (`prior_deductible_met = {float(ded_met)}`)\n"
        f"- In-network annual `oop_max = {float(oop_max)}` (`prior_oop_met = {float(oop_met)}`)\n"
        f"- In-network patient coinsurance rate after deductible: `{float(in_coins)}`\n"
        f"- Out-of-network patient coinsurance rate (flat, bypasses deductible & does NOT count toward `oop_max`): `{float(out_coins)}`\n"
        "- Process claims strictly in list order:\n"
        "  * If `covered` is `false`: insurer pays `0`, patient pays full `allowed_amount` (does not affect deductible or `oop_max`), add `claim_id` to `denied_claims`.\n"
        "  * If `covered` is `true` and `in_network` is `true`: apply remaining deductible `d = min(allowed, rem_ded)`; compute `coins = ROUND_HALF_UP((allowed - d) * in_coins, 2)`; cap `p_share = min(d + coins, rem_oop)`; deduct `p_share` from `rem_oop`; insurer pays `allowed - p_share`.\n"
        "  * If `covered` is `true` and `in_network` is `false`: `p_share = ROUND_HALF_UP(allowed * out_coins, 2)`, insurer pays `allowed - p_share`.\n\n"
        f"Claims:\n```json\n{json.dumps(claims, indent=2)}\n```\n\n"
        "Return ONLY a JSON object with exact keys `patient_total`, `insurer_total`, `oop_max_reached`, `denied_claims` (sorted) inside ```json ... ```."
    )
    return {
        "id": task_id,
        "domain": "json_policy",
        "family": "fresh_insurance",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"expected_json": expected},
        "reference_answer": f"```json\n{json.dumps(expected, indent=2)}\n```",
    }


# =============================================================================
# DOMAIN 3: Parameterized Algorithmic & Systems Python Functions (py_algo)
# =============================================================================

def _gen_py_interval_cooldown(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    cooldown = rng.randint(0, 12)
    min_val = rng.randint(0, 6)
    keep_mode = rng.choice(["max_priority", "sum_weight", "min_priority"])
    if keep_mode == "max_priority":
        merge_line = "if p > out[-1][2]: out[-1][2] = p"
        agg_desc = "keep the **maximum** third value (`priority`) across all intervals merged into the cluster"
    elif keep_mode == "min_priority":
        merge_line = "if p < out[-1][2]: out[-1][2] = p"
        agg_desc = "keep the **minimum** third value (`priority`) across all intervals merged into the cluster"
    else:
        merge_line = "out[-1][2] += p"
        agg_desc = "set the third value to the **sum** of weights across all intervals merged into the cluster"
    ref_code = f"""
def coalesce_windows(intervals):
    \"\"\"Filter intervals with value >= {min_val}, merge if next.start <= cur.end + {cooldown}.\"\"\"
    filtered = [x for x in intervals if x[2] >= {min_val}]
    if not filtered:
        return []
    ordered = sorted(filtered, key=lambda x: (x[0], x[1]))
    out = [list(ordered[0])]
    for s, e, p in ordered[1:]:
        if s <= out[-1][1] + {cooldown}:
            if e > out[-1][1]:
                out[-1][1] = e
            {merge_line}
        else:
            out.append([s, e, p])
    return [tuple(x) for x in out]
""".strip()

    # Build deterministic randomized + edge-case tests using reference implementation
    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    fn = ns["coalesce_windows"]
    cases = [
        [],
        [(5, 10, min_val + 3)],
        [(10, 12, min_val + 4), (1, 5, min_val + 2), (5 + cooldown, 8, min_val + 9), (2, 4, max(0, min_val - 1))],
        [(1, 4, min_val + 1), (4 + cooldown + 1, 7, min_val + 5), (2, 3, min_val + 10)],
        [(0, 2, min_val + 1), (2 + cooldown, 4, min_val + 2), (4 + cooldown, 6, min_val + 3), (6 + cooldown + 1, 8, min_val + 4)],
    ]
    for _ in range(8):
        pts = [(rng.randint(0, 30), rng.randint(0, 8), rng.randint(0, 20)) for _ in range(rng.randint(3, 12))]
        cases.append([(a, a + d, v) for a, d, v in pts])
    test_pairs = [(c, fn(c)) for c in cases]
    test_script = (
        "tests = " + repr(test_pairs) + "\n"
        "for inp, exp in tests:\n"
        "    got = coalesce_windows(list(inp))\n"
        "    assert got == exp, f'Failed for {inp}: got {got}, expected {exp}'\n"
    )
    prompt = (
        "Implement a Python function `coalesce_windows(intervals)` with the exact specification below:\n"
        "- `intervals` is a list of 3-tuples `(start, end, value)` of integers (`start <= end`).\n"
        f"- First drop any interval whose `value < {min_val}`.\n"
        f"- Sort remaining intervals by `(start, end)` and merge any interval whose `start <= current_end + {cooldown}` into the current merged window (extending `current_end = max(current_end, end)`).\n"
        f"- When merging, {agg_desc}.\n"
        "- Return a list of 3-tuples `(start, end, agg_value)` sorted by `start` ascending. Return `[]` if none remain.\n"
        "- Do not mutate the caller's input list.\n\n"
        "Return ONLY the Python function inside a ```python ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "py_algo",
        "family": "interval_cooldown",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"test_script": test_script},
        "reference_answer": f"```python\n{ref_code}\n```",
    }


def _gen_py_rate_limiter(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    capacity = rng.randint(5, 25)
    refill_per_sec = rng.randint(1, 6)
    vip_mult = rng.choice([2, 3, 4])
    start_pct = rng.choice([50, 100])
    ref_code = f"""
def simulate_rate_limiter(events, vip_keys=()):
    \"\"\"Token-bucket rate limiter. Capacity={capacity} ({vip_mult}x for vip_keys), start={start_pct}%, refill={refill_per_sec}/sec.\"\"\"
    vip_set = set(vip_keys)
    state = {{}}
    results = []
    for ts, key, cost in events:
        cap = {capacity} * ({vip_mult} if key in vip_set else 1)
        if key not in state:
            tokens, last_ts = float(cap) * ({start_pct} / 100.0), ts
        else:
            tokens, last_ts = state[key]
            dt = max(0, ts - last_ts)
            tokens = min(float(cap), tokens + dt * {refill_per_sec})
            last_ts = ts
        if tokens >= cost:
            tokens -= cost
            results.append(True)
        else:
            results.append(False)
        state[key] = (tokens, last_ts)
    return results
""".strip()
    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    fn = ns["simulate_rate_limiter"]
    cases = [
        ([], []),
        ([(0, "a", capacity), (0, "a", 1), (1, "a", refill_per_sec)], []),
        ([(0, "v", capacity * vip_mult), (0, "v", 1), (2, "v", refill_per_sec * 2)], ["v"]),
    ]
    for _ in range(9):
        t = 0
        evs = []
        vips = ["k0"] if rng.random() < 0.6 else []
        for _ in range(rng.randint(6, 15)):
            t += rng.choice([0, 0, 1, 2, 5])
            k = rng.choice(["k0", "k1", "k2"])
            c = rng.randint(1, capacity + 2)
            evs.append((t, k, c))
        cases.append((evs, vips))
    test_pairs = [(c, fn(c[0], c[1])) for c in cases]
    test_script = (
        "tests = " + repr(test_pairs) + "\n"
        "for (evs, vips), exp in tests:\n"
        "    got = simulate_rate_limiter(list(evs), list(vips))\n"
        "    assert got == exp, f'Failed: got {got}, expected {exp}'\n"
    )
    prompt = (
        "Implement a Python function `simulate_rate_limiter(events, vip_keys=())`:\n"
        "- `events` is a chronologically ordered list of `(timestamp_sec, key, cost)` tuples (integers, `cost >= 1`).\n"
        f"- Each key has an independent token bucket with capacity = `{capacity}` (or `{capacity * vip_mult}` if `key in vip_keys`), initialized at its first seen event to `{start_pct}%` of its capacity (`cap * {start_pct / 100.0}`).\n"
        f"- On each subsequent event for `key`, refill `max(0, ts - last_ts) * {refill_per_sec}` tokens, capped at that key's capacity, and update `last_ts = ts`.\n"
        "- If `tokens >= cost`, subtract `cost` and append `True`; otherwise do NOT consume tokens and append `False`.\n"
        "- Return the list of booleans corresponding to `events`.\n\n"
        "Return ONLY the Python function inside a ```python ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "py_algo",
        "family": "token_bucket_limiter",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"test_script": test_script},
        "reference_answer": f"```python\n{ref_code}\n```",
    }


def _gen_py_dag_scheduler(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    tie_rule = rng.choice(["lex_asc", "priority_desc", "shortest_first"])
    overhead = rng.randint(0, 18)
    if tie_rule == "lex_asc":
        ref_code = f"""
import heapq

def schedule_dag(tasks, deps, max_parallel):
    \"\"\"Return (total_time, completion_order) or None if cyclic. Lex smallest first; per-task launch overhead={overhead}.\"\"\"
    dur = dict(tasks)
    indeg = {{k: 0 for k in dur}}
    adj = {{k: [] for k in dur}}
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    ready = [k for k, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    running = []
    now = 0
    done = []
    while ready or running:
        while ready and len(running) < max_parallel:
            t = heapq.heappop(ready)
            heapq.heappush(running, (now + dur[t] + {overhead}, t))
        if not running:
            break
        now = running[0][0]
        finished_now = []
        while running and running[0][0] == now:
            _, t = heapq.heappop(running)
            finished_now.append(t)
        finished_now.sort()
        for t in finished_now:
            done.append(t)
            for nxt in adj[t]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    heapq.heappush(ready, nxt)
    if len(done) != len(dur):
        return None
    return (now, done)
""".strip()
        tie_desc = "When multiple tasks are ready, pick the **lexicographically smallest `task_id`** first; when multiple tasks finish simultaneously, record them in lexicographical order."
    elif tie_rule == "shortest_first":
        ref_code = f"""
import heapq

def schedule_dag(tasks, deps, max_parallel):
    \"\"\"Shortest duration first (tie: lex smallest task_id); per-task launch overhead={overhead}.\"\"\"
    dur = dict(tasks)
    indeg = {{k: 0 for k in dur}}
    adj = {{k: [] for k in dur}}
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    ready = [(dur[k], k) for k, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    running = []
    now = 0
    done = []
    while ready or running:
        while ready and len(running) < max_parallel:
            _, t = heapq.heappop(ready)
            heapq.heappush(running, (now + dur[t] + {overhead}, t))
        if not running:
            break
        now = running[0][0]
        finished_now = []
        while running and running[0][0] == now:
            _, t = heapq.heappop(running)
            finished_now.append(t)
        finished_now.sort()
        for t in finished_now:
            done.append(t)
            for nxt in adj[t]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    heapq.heappush(ready, (dur[nxt], nxt))
    if len(done) != len(dur):
        return None
    return (now, done)
""".strip()
        tie_desc = "When multiple tasks are ready, pick the **shortest `duration`** first (breaking ties by lexicographically smallest `task_id`); when multiple tasks finish simultaneously, record them in lexicographical order."
    else:
        ref_code = f"""
import heapq

def schedule_dag(tasks, deps, max_parallel):
    \"\"\"tasks: (task_id, duration, priority). Highest priority first (tie: lex smallest); overhead={overhead}.\"\"\"
    info = {{t: (d, p) for t, d, p in tasks}}
    indeg = {{t: 0 for t in info}}
    adj = {{t: [] for t in info}}
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    ready = [(-info[t][1], t) for t, deg in indeg.items() if deg == 0]
    heapq.heapify(ready)
    running = []
    now = 0
    done = []
    while ready or running:
        while ready and len(running) < max_parallel:
            _, t = heapq.heappop(ready)
            heapq.heappush(running, (now + info[t][0] + {overhead}, t))
        if not running:
            break
        now = running[0][0]
        finished_now = []
        while running and running[0][0] == now:
            _, t = heapq.heappop(running)
            finished_now.append(t)
        finished_now.sort()
        for t in finished_now:
            done.append(t)
            for nxt in adj[t]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    heapq.heappush(ready, (-info[nxt][1], nxt))
    if len(done) != len(info):
        return None
    return (now, done)
""".strip()
        tie_desc = "Input `tasks` are 3-tuples `(task_id, duration, priority)`. When multiple tasks are ready, pick the **highest `priority`** first (breaking ties by lexicographically smallest `task_id`); when multiple tasks finish simultaneously, record them in lexicographical order."

    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    fn = ns["schedule_dag"]
    cases = []
    if tie_rule != "priority_desc":
        cases.append(([("a", 2), ("b", 3)], [("a", "b"), ("b", "a")], 2))
        cases.append(([], [], 2))
        for _ in range(9):
            n = rng.randint(4, 9)
            tks = [(f"t{i}", rng.randint(1, 7)) for i in range(n)]
            dps = []
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.35:
                        dps.append((f"t{i}", f"t{j}"))
            cases.append((tks, dps, rng.randint(1, 3)))
    else:
        cases.append(([("a", 2, 5), ("b", 3, 1)], [("a", "b"), ("b", "a")], 2))
        cases.append(([], [], 2))
        for _ in range(9):
            n = rng.randint(4, 9)
            tks = [(f"t{i}", rng.randint(1, 7), rng.randint(1, 5)) for i in range(n)]
            dps = []
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.35:
                        dps.append((f"t{i}", f"t{j}"))
            cases.append((tks, dps, rng.randint(1, 3)))

    test_pairs = [(c, fn(*c)) for c in cases]
    test_script = (
        "tests = " + repr(test_pairs) + "\n"
        "for (tks, dps, mp), exp in tests:\n"
        "    got = schedule_dag(list(tks), list(dps), mp)\n"
        "    assert got == exp, f'Failed: got {got}, expected {exp}'\n"
    )
    t_sig = "`tasks` is a list of `(task_id, duration)` tuples" if tie_rule != "priority_desc" else "`tasks` is a list of `(task_id, duration, priority)` tuples"
    prompt = (
        "Implement a Python function `schedule_dag(tasks, deps, max_parallel)`:\n"
        f"- {t_sig} (positive integer durations), `deps` is a list of `(prereq, dependent)` edges, and `max_parallel >= 1` is the worker cap.\n"
        f"- Each task takes `duration + {overhead}` time units from launch to completion (including `{overhead}` startup overhead).\n"
        "- A task becomes ready once all its prerequisites have finished (at the exact timestamp they finish).\n"
        f"- {tie_desc}\n"
        "- Launch ready tasks immediately whenever fewer than `max_parallel` tasks are running.\n"
        "- If a cycle prevents completing all tasks, return `None`. Otherwise return `(total_makespan, completion_order)` (for empty `tasks`, return `(0, [])`).\n\n"
        "Return ONLY the Python function inside a ```python ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "py_algo",
        "family": "dag_scheduler",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"test_script": test_script},
        "reference_answer": f"```python\n{ref_code}\n```",
    }


def _gen_py_log_window(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    window = rng.randint(4, 25)
    min_err = rng.randint(2, 6)
    alert_code = rng.choice([500, 502, 503, 504])
    ref_code = f"""
from collections import deque

def detect_error_bursts(logs):
    \"\"\"Return sorted unique service names that hit >= {min_err} logs with status >= {alert_code} inside any inclusive window of length {window}.\"\"\"
    by_svc = {{}}
    for ts, svc, status in logs:
        if status >= {alert_code}:
            by_svc.setdefault(svc, []).append(ts)
    flagged = []
    for svc, times in by_svc.items():
        times.sort()
        q = deque()
        for t in times:
            q.append(t)
            while q and t - q[0] > {window}:
                q.popleft()
            if len(q) >= {min_err}:
                flagged.append(svc)
                break
    return sorted(flagged)
""".strip()
    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    fn = ns["detect_error_bursts"]
    cases = [[], [(10, "s1", alert_code), (10 + window, "s1", alert_code)]]
    for _ in range(9):
        logs = []
        for _ in range(rng.randint(8, 22)):
            logs.append((rng.randint(0, 60), rng.choice(["auth", "pay", "edge", "db"]), rng.choice([200, 404, 500, 502, 503, 504])))
        cases.append(logs)
    test_pairs = [(c, fn(c)) for c in cases]
    test_script = (
        "tests = " + repr(test_pairs) + "\n"
        "for logs, exp in tests:\n"
        "    got = detect_error_bursts(list(logs))\n"
        "    assert got == exp, f'Failed: got {got}, expected {exp}'\n"
    )
    prompt = (
        "Implement `detect_error_bursts(logs)`:\n"
        "- `logs` is a possibly unsorted list of `(timestamp, service_name, status_code)` integer/string tuples.\n"
        f"- An error event is any log with `status_code >= {alert_code}`.\n"
        f"- A service triggers a burst alert iff it has at least `{min_err}` error events whose timestamps lie within an inclusive window of span `{window}` (i.e., `max_ts - min_ts <= {window}`).\n"
        "- Return a sorted list of unique triggered `service_name` strings.\n\n"
        "Return ONLY the Python function inside a ```python ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "py_algo",
        "family": "log_window_burst",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"test_script": test_script},
        "reference_answer": f"```python\n{ref_code}\n```",
    }


def _gen_py_ledger_settlement(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    fee_bps = rng.choice([10, 25, 50, 75, 100, 150])
    min_fee = rng.randint(1, 15)
    overdraft_limit = rng.randint(0, 200)
    ref_code = f"""
def settle_ledger(balances, transfers):
    \"\"\"Settle transfers (tx_id, src, dst, amount) with idempotency, fee=max({min_fee}, amount*{fee_bps}//10000), overdraft=-{overdraft_limit}.\"\"\"
    bal = dict(balances)
    seen = set()
    accepted = []
    for tx_id, src, dst, amount in transfers:
        if tx_id in seen or amount <= 0 or src == dst:
            continue
        seen.add(tx_id)
        fee = max({min_fee}, (amount * {fee_bps}) // 10000)
        if bal.get(src, 0) - (amount + fee) >= -{overdraft_limit}:
            bal[src] = bal.get(src, 0) - (amount + fee)
            bal[dst] = bal.get(dst, 0) + amount
            accepted.append(tx_id)
    return (bal, accepted)
""".strip()
    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    fn = ns["settle_ledger"]
    cases = [({"A": 500, "B": 100}, [("t1", "A", "B", 200), ("t1", "A", "B", 200), ("t2", "B", "A", 9999)])]
    for _ in range(9):
        b = {f"U{i}": rng.randint(0, 1000) for i in range(4)}
        txs = []
        for k in range(rng.randint(6, 14)):
            tid = f"tx{k if rng.random() > 0.15 else max(0, k - 1)}"
            s, d = rng.choice(list(b)), rng.choice(list(b))
            txs.append((tid, s, d, rng.randint(-10, 600)))
        cases.append((b, txs))
    test_pairs = [(c, fn(c[0], c[1])) for c in cases]
    test_script = (
        "tests = " + repr(test_pairs) + "\n"
        "for (b, txs), exp in tests:\n"
        "    got = settle_ledger(dict(b), list(txs))\n"
        "    assert got == exp, f'Failed: got {got}, expected {exp}'\n"
    )
    prompt = (
        "Implement `settle_ledger(balances, transfers)` using exact integer arithmetic:\n"
        "- `balances` is a dict `{account_id: int_cents}` (do not mutate caller dict). Missing accounts start at `0`.\n"
        "- `transfers` is a list of `(tx_id, src, dst, amount)` tuples processed in order.\n"
        "- Ignore any transfer if `tx_id` was already processed (idempotency — even if a prior attempt with that `tx_id` was rejected for insufficient funds), or `amount <= 0`, or `src == dst`.\n"
        f"- Compute integer fee `fee = max({min_fee}, (amount * {fee_bps}) // 10000)`.\n"
        f"- Accept the transfer iff `bal.get(src, 0) - (amount + fee) >= -{overdraft_limit}`. If accepted, subtract `amount + fee` from `src`, add `amount` to `dst`, and append `tx_id` to `accepted`.\n"
        "- Return `(final_balances_dict, accepted_tx_ids)`.\n\n"
        "Return ONLY the Python function inside a ```python ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "py_algo",
        "family": "ledger_settlement",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"test_script": test_script},
        "reference_answer": f"```python\n{ref_code}\n```",
    }


def _gen_py_fresh_lru_ttl(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    """Fresh UNSEEN Python systems family reserved strictly for fresh_unseen split."""
    max_weight = rng.randint(10, 40)
    max_entries = rng.randint(3, 8)
    ref_code = f"""
from collections import OrderedDict

def run_weighted_ttl_cache(ops):
    \"\"\"Weighted LRU cache with TTL, max_entries={max_entries}, and pinned keys; max_weight={max_weight}.\"\"\"
    cap = {max_weight}
    max_n = {max_entries}
    store = OrderedDict()  # key -> [val, weight, exp_ts, pinned]
    cur_weight = 0
    out = []

    def purge(now):
        nonlocal cur_weight
        expired = [k for k, v in store.items() if v[2] is not None and now >= v[2]]
        for k in expired:
            cur_weight -= store.pop(k)[1]

    for op in ops:
        kind = op[0]
        now = op[1]
        purge(now)
        if kind == "get":
            k = op[2]
            if k in store:
                store.move_to_end(k)
                out.append(store[k][0])
            else:
                out.append(None)
        elif kind == "put":
            _, _, k, val, w, ttl, pinned = op
            exp = None if ttl is None else now + ttl
            if k in store:
                cur_weight -= store.pop(k)[1]
            while cur_weight + w > cap or len(store) >= max_n:
                victim = None
                for ck, cv in store.items():
                    if not cv[3]:
                        victim = ck
                        break
                if victim is None:
                    break
                cur_weight -= store.pop(victim)[1]
            if cur_weight + w <= cap and len(store) < max_n:
                store[k] = [val, w, exp, pinned]
                cur_weight += w
                out.append(True)
            else:
                out.append(False)
        elif kind == "size":
            out.append(cur_weight)
    return out
""".strip()
    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    fn = ns["run_weighted_ttl_cache"]
    cases = [
        [("put", 0, "a", 1, max_weight, 5, True), ("put", 1, "b", 2, 1, None, False), ("get", 5, "a"), ("put", 5, "b", 2, 1, None, False), ("size", 5)],
    ]
    for _ in range(9):
        t = 0
        ops = []
        keys = ["k1", "k2", "k3", "k4", "k5", "k6"]
        for _ in range(rng.randint(8, 16)):
            t += rng.choice([0, 1, 2, 4])
            act = rng.choices(["put", "get", "size"], weights=[55, 35, 10])[0]
            if act == "put":
                ops.append(("put", t, rng.choice(keys), rng.randint(1, 99), rng.randint(2, max_weight // 2 + 2), rng.choice([None, 3, 6]), rng.random() < 0.25))
            elif act == "get":
                ops.append(("get", t, rng.choice(keys)))
            else:
                ops.append(("size", t))
        cases.append(ops)
    test_pairs = [(c, fn(c)) for c in cases]
    test_script = (
        "tests = " + repr(test_pairs) + "\n"
        "for ops, exp in tests:\n"
        "    got = run_weighted_ttl_cache(list(ops))\n"
        "    assert got == exp, f'Failed: got {got}, expected {exp}'\n"
    )
    prompt = (
        f"Implement `run_weighted_ttl_cache(ops)` for a weighted LRU cache with `max_weight = {max_weight}` and `max_entries = {max_entries}`:\n"
        "- Before executing each op at timestamp `now`, purge all entries whose `expire_at is not None and now >= expire_at` (freeing their weight; even pinned entries expire on TTL).\n"
        "- Operations:\n"
        "  * `('get', now, key)`: if present, mark as most-recently-used and append its `value`; else append `None`.\n"
        "  * `('put', now, key, value, weight, ttl, pinned)`: `expire_at = None if ttl is None else now + ttl`. If `key` already exists, remove the old entry first (freeing its weight). Then while `cur_weight + weight > max_weight` OR `len(store) >= max_entries`, evict the least-recently-used **unpinned** entry (`pinned == False`). If after evicting all possible unpinned entries `cur_weight + weight <= max_weight` and `len(store) < max_entries`, insert as MRU and append `True`; otherwise do not insert and append `False`.\n"
        "  * `('size', now)`: append current total weight `cur_weight`.\n"
        "- Return the list of outputs for all ops.\n\n"
        "Return ONLY the Python function inside a ```python ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "py_algo",
        "family": "fresh_lru_ttl",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"test_script": test_script},
        "reference_answer": f"```python\n{ref_code}\n```",
    }


def _gen_py_fresh_circuit_breaker(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    """Second fresh UNSEEN Python family reserved strictly for fresh_unseen split."""
    fail_thresh = rng.randint(2, 5)
    cooldown = rng.randint(4, 20)
    half_open_ok = rng.choice([1, 2])
    ref_code = f"""
def simulate_circuit_breaker(events):
    \"\"\"States: CLOSED, OPEN, HALF_OPEN. fail_thresh={fail_thresh}, cooldown={cooldown}, half_open_ok={half_open_ok}.\"\"\"
    state = "CLOSED"
    consec_fail = 0
    ho_ok = 0
    open_until = 0
    out = []
    for ts, outcome in events:
        if state == "OPEN":
            if ts >= open_until:
                state = "HALF_OPEN"
                ho_ok = 0
            else:
                out.append(("REJECTED", "OPEN"))
                continue
        if state == "HALF_OPEN":
            if outcome == "ok":
                ho_ok += 1
                if ho_ok >= {half_open_ok}:
                    state = "CLOSED"
                    consec_fail = 0
                    ho_ok = 0
                out.append(("ALLOWED", state))
            else:
                state = "OPEN"
                ho_ok = 0
                open_until = ts + {cooldown}
                out.append(("ALLOWED", "OPEN"))
        else:
            if outcome == "ok":
                consec_fail = 0
                out.append(("ALLOWED", "CLOSED"))
            else:
                consec_fail += 1
                if consec_fail >= {fail_thresh}:
                    state = "OPEN"
                    open_until = ts + {cooldown}
                out.append(("ALLOWED", state))
    return out
""".strip()
    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    fn = ns["simulate_circuit_breaker"]
    cases = []
    for _ in range(10):
        t = 0
        evs = []
        for _ in range(rng.randint(8, 16)):
            t += rng.choice([1, 2, 3, 6])
            evs.append((t, rng.choices(["ok", "fail"], weights=[45, 55])[0]))
        cases.append(evs)
    test_pairs = [(c, fn(c)) for c in cases]
    test_script = (
        "tests = " + repr(test_pairs) + "\n"
        "for evs, exp in tests:\n"
        "    got = simulate_circuit_breaker(list(evs))\n"
        "    assert got == exp, f'Failed: got {got}, expected {exp}'\n"
    )
    prompt = (
        "Implement `simulate_circuit_breaker(events)` for a service circuit breaker:\n"
        f"- Parameters: `fail_threshold = {fail_thresh}`, `cooldown = {cooldown}`, `half_open_successes_required = {half_open_ok}`.\n"
        "- Starts in `'CLOSED'` with `consec_fail = 0`.\n"
        "- `events` is a chronologically ordered list of `(timestamp, outcome)` where `outcome` is `'ok'` or `'fail'`.\n"
        "- Rules for each event at `ts`:\n"
        "  * If state is `'OPEN'` and `ts < open_until`: append `('REJECTED', 'OPEN')` and do not inspect `outcome`.\n"
        "  * If state is `'OPEN'` and `ts >= open_until`: transition to `'HALF_OPEN'` (`ho_ok = 0`) before handling this request.\n"
        f"  * In `'HALF_OPEN'`: request is `'ALLOWED'`; if `outcome == 'ok'`, increment `ho_ok` and if `ho_ok >= {half_open_ok}`, move to `'CLOSED'` (`consec_fail = 0`); if `'fail'`, move back to `'OPEN'` with `open_until = ts + cooldown`. Append `('ALLOWED', new_state)`.\n"
        "  * In `'CLOSED'`: request is `'ALLOWED'`; if `'ok'`, set `consec_fail = 0`; if `'fail'`, increment `consec_fail` and if `consec_fail >= fail_threshold`, move to `'OPEN'` with `open_until = ts + cooldown`. Append `('ALLOWED', new_state)`.\n"
        "- Return the list of `(decision, state_after)` tuples.\n\n"
        "Return ONLY the Python function inside a ```python ... ``` block in your final answer."
    )
    return {
        "id": task_id,
        "domain": "py_algo",
        "family": "fresh_circuit_breaker",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {"test_script": test_script},
        "reference_answer": f"```python\n{ref_code}\n```",
    }


# =============================================================================
# DOMAIN 4: Operations Research & Exact Constraint Optimization (or_constraints)
# =============================================================================

def _gen_or_constrained_routing(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    n_nodes = 8 if difficulty == "hard" else 7
    nodes = [f"N{i}" for i in range(n_nodes)]
    src, dst = "N0", f"N{n_nodes - 1}"
    waypoint = f"N{rng.randint(2, n_nodes - 3)}"
    min_cap = rng.choice([5, 6, 7])

    # Build connected directed graph with guaranteed feasible path through waypoint
    while True:
        edges = []
        edge_set = set()
        # Backbone guaranteeing src -> waypoint -> dst with cap >= min_cap
        mid1 = [n for n in nodes[1:-1] if n != waypoint]
        rng.shuffle(mid1)
        path_nodes = [src, mid1[0], waypoint, mid1[1], dst]
        for a, b in zip(path_nodes, path_nodes[1:]):
            w = rng.randint(4, 15)
            c = rng.randint(min_cap, min_cap + 5)
            edges.append({"u": a, "v": b, "cost": w, "cap": c})
            edge_set.add((a, b))
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i == j or (nodes[i], nodes[j]) in edge_set:
                    continue
                if rng.random() < 0.35:
                    w = rng.randint(2, 18)
                    c = rng.randint(min_cap - 3, min_cap + 6)
                    edges.append({"u": nodes[i], "v": nodes[j], "cost": w, "cap": c})
                    edge_set.add((nodes[i], nodes[j]))

        # Exact shortest simple path from src -> dst passing through waypoint using edges with cap >= min_cap
        adj: dict[str, list[tuple[str, int]]] = {n: [] for n in nodes}
        for e in edges:
            if e["cap"] >= min_cap:
                adj[e["u"]].append((e["v"], e["cost"]))

        best_cost = 10**9
        best_path: list[str] | None = None

        def dfs(u: str, visited: set[str], seen_wp: bool, cost: int, path: list[str]) -> None:
            nonlocal best_cost, best_path
            if cost >= best_cost:
                return
            if u == dst:
                if seen_wp:
                    best_cost = cost
                    best_path = list(path)
                return
            for v, w in adj[u]:
                if v not in visited:
                    visited.add(v)
                    path.append(v)
                    dfs(v, visited, seen_wp or (v == waypoint), cost + w, path)
                    path.pop()
                    visited.remove(v)

        dfs(src, {src}, False, 0, [src])
        if best_path is not None:
            break

    expected = {"min_cost": best_cost, "path": best_path}
    prompt = (
        f"Find the minimum-cost **simple path** (no repeated nodes) from `{src}` to `{dst}` that:\n"
        f"1. Visits mandatory waypoint `{waypoint}`.\n"
        f"2. Uses ONLY directed edges with `cap >= {min_cap}`.\n\n"
        f"Directed edges (`u -> v`, `cost`, `cap`):\n```json\n{json.dumps(edges)}\n```\n\n"
        "Return ONLY a JSON object `{\"min_cost\": <int>, \"path\": [\"N0\", ..., \""
        + dst
        + "\"]}` inside ```json ... ```."
    )
    return {
        "id": task_id,
        "domain": "or_constraints",
        "family": "constrained_routing",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {
            "kind": "constrained_routing",
            "src": src,
            "dst": dst,
            "waypoint": waypoint,
            "min_cap": min_cap,
            "edges": edges,
            "optimal_cost": best_cost,
        },
        "reference_answer": f"```json\n{json.dumps(expected)}\n```",
    }


def _gen_or_quota_knapsack(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    n_items = 9 if difficulty == "hard" else 8
    cats = ["A", "B", "C"]
    while True:
        items = []
        for i in range(n_items):
            items.append(
                {
                    "id": f"I{i+1}",
                    "cat": cats[i % 3],
                    "weight": rng.randint(2, 9),
                    "value": rng.randint(5, 30),
                }
            )
        budget = rng.randint(15, 24)
        # Mutual exclusion pairs
        excl = []
        for _ in range(2):
            a, b = rng.sample([it["id"] for it in items], 2)
            pair = sorted([a, b])
            if pair not in excl:
                excl.append(pair)
        # Require at least 1 item from each category A, B, C
        best_val = -1
        best_sel: list[str] = []
        excl_idx = [(int(a[1:]) - 1, int(b[1:]) - 1) for a, b in excl]
        for mask in range(1, 1 << n_items):
            w = 0
            v = 0
            cset = set()
            ok = True
            for a, b in excl_idx:
                if ((mask >> a) & 1) and ((mask >> b) & 1):
                    ok = False
                    break
            if not ok:
                continue
            for i in range(n_items):
                if (mask >> i) & 1:
                    w += items[i]["weight"]
                    if w > budget:
                        ok = False
                        break
                    v += items[i]["value"]
                    cset.add(items[i]["cat"])
            if ok and len(cset) == 3 and v > best_val:
                best_val = v
                best_sel = [items[i]["id"] for i in range(n_items) if (mask >> i) & 1]
        if best_val > 0:
            break

    expected = {"max_value": best_val, "selected": best_sel}
    prompt = (
        f"Select a subset of items maximizing total `value` subject to:\n"
        f"1. Total `weight <= {budget}`.\n"
        "2. At least **1 item from each category** (`A`, `B`, `C`).\n"
        f"3. Mutually exclusive pairs (cannot select both): `{json.dumps(excl)}`.\n\n"
        f"Items:\n```json\n{json.dumps(items)}\n```\n\n"
        "Return ONLY a JSON object `{\"max_value\": <int>, \"selected\": [\"I1\", ...]}` inside ```json ... ```."
    )
    return {
        "id": task_id,
        "domain": "or_constraints",
        "family": "quota_knapsack",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {
            "kind": "quota_knapsack",
            "items": items,
            "budget": budget,
            "excl": excl,
            "optimal_value": best_val,
        },
        "reference_answer": f"```json\n{json.dumps(expected)}\n```",
    }


def _gen_or_fresh_shift_rostering(rng: random.Random, task_id: str, difficulty: str) -> dict[str, Any]:
    """Fresh UNSEEN OR family reserved strictly for fresh_unseen split."""
    n_shifts = 5
    n_workers = 4
    workers = [f"W{i+1}" for i in range(n_workers)]
    shifts = [f"S{i+1}" for i in range(n_shifts)]
    while True:
        wages = {w: [rng.randint(10, 35) for _ in range(n_shifts)] for w in workers}
        max_shifts = {w: rng.choice([2, 3]) for w in workers}
        # Qualified matrix (each worker qualified for 3-5 shifts)
        qual = {}
        for w in workers:
            q = sorted(rng.sample(range(n_shifts), rng.randint(3, n_shifts)))
            qual[w] = [shifts[i] for i in q]
        # Exact optimal assignment: 1 worker per shift, no consecutive shifts for same worker!
        best_cost = 10**9
        best_assign: dict[str, str] | None = None
        for comb in itertools.product(workers, repeat=n_shifts):
            ok = True
            cnt = {w: 0 for w in workers}
            cost = 0
            for s_idx, w in enumerate(comb):
                if shifts[s_idx] not in qual[w]:
                    ok = False
                    break
                if s_idx > 0 and comb[s_idx - 1] == w:
                    ok = False
                    break
                cnt[w] += 1
                if cnt[w] > max_shifts[w]:
                    ok = False
                    break
                cost += wages[w][s_idx]
            if ok and cost < best_cost:
                best_cost = cost
                best_assign = {shifts[i]: comb[i] for i in range(n_shifts)}
        if best_assign is not None:
            break

    expected = {"min_cost": best_cost, "assignment": best_assign}
    spec = {
        "shifts": shifts,
        "workers": [
            {"id": w, "max_shifts": max_shifts[w], "qualified_shifts": qual[w], "cost_per_shift": dict(zip(shifts, wages[w]))}
            for w in workers
        ],
    }
    prompt = (
        "Assign exactly 1 worker to each shift `S1..S5` minimizing total wage cost subject to:\n"
        "1. Worker must be in `qualified_shifts` for that shift.\n"
        "2. No worker may work **two consecutive shifts** (e.g., `S1` and `S2`).\n"
        "3. Each worker works at most `max_shifts` shifts total.\n\n"
        f"Specification:\n```json\n{json.dumps(spec, indent=2)}\n```\n\n"
        "Return ONLY a JSON object `{\"min_cost\": <int>, \"assignment\": {\"S1\": \"W1\", ...}}` inside ```json ... ```."
    )
    return {
        "id": task_id,
        "domain": "or_constraints",
        "family": "fresh_shift_rostering",
        "difficulty": difficulty,
        "prompt": prompt,
        "verifier_data": {
            "kind": "fresh_shift_rostering",
            "spec": spec,
            "optimal_cost": best_cost,
        },
        "reference_answer": f"```json\n{json.dumps(expected)}\n```",
    }


# =============================================================================
# DOMAIN 5 (EVAL-ONLY): Out-of-Domain Math & Formal Code-Tracing Retention
# =============================================================================

def _gen_ood_quant_math(rng: random.Random, task_id: str) -> dict[str, Any]:
    kind = rng.choice(["compound_work", "modular_seq", "mixture_ratio", "combinatorics"])
    if kind == "compound_work":
        a = rng.randint(6, 14)
        b = rng.randint(8, 18)
        t_alone = rng.randint(2, min(a, b) - 2)
        # Machine A runs for t_alone hours, then A & B together finish. Total minutes?
        # Ensure exact integer minutes by picking LCM-friendly values
        rem_num = a - t_alone
        # time together = (rem_num / a) / (1/a + 1/b) = rem_num * b / (a + b)
        # Scale by (a + b) * 60 so let's ask for exact rounded integer or pick clean pairs!
        while (rem_num * b * 60) % (a + b) != 0:
            a = rng.randint(4, 15)
            b = rng.randint(4, 18)
            t_alone = rng.randint(1, a - 1)
            rem_num = a - t_alone
        total_min = t_alone * 60 + (rem_num * b * 60) // (a + b)
        prompt = (
            f"Pump A can fill a tank alone in {a} hours. Pump B can fill the same tank alone in {b} hours. "
            f"Pump A runs alone for {t_alone} hours, after which Pump B is also turned on and both run together until the tank is completely full. "
            "How many total **minutes** (from start to finish) does it take to fill the tank? "
            "Put your final integer answer inside \\boxed{}."
        )
        ans = str(total_min)
    elif kind == "modular_seq":
        mod = rng.choice([17, 19, 23, 29, 31])
        a = rng.randint(2, mod - 2)
        b = rng.randint(1, mod - 1)
        x0 = rng.randint(1, mod - 1)
        steps = rng.randint(9, 14)
        x = x0
        for _ in range(steps):
            x = (a * x + b) % mod
        prompt = (
            f"A sequence is defined by $x_0 = {x0}$ and $x_{{n+1}} = ({a} x_n + {b}) \\bmod {mod}$ for $n \\ge 0$. "
            f"Compute the exact value of $x_{{{steps}}}$. Put your final integer answer inside \\boxed{{}}."
        )
        ans = str(x)
    elif kind == "mixture_ratio":
        # Mix V1 liters of c1% with V2 liters of c2%, evaporate E liters of pure water -> find final % (exact int)
        while True:
            v1 = rng.choice([20, 30, 40, 50])
            v2 = rng.choice([20, 30, 40, 60])
            c1 = rng.choice([10, 15, 20, 25, 30])
            c2 = rng.choice([25, 30, 40, 45, 50])
            evap = rng.choice([10, 20, 25])
            total_v = v1 + v2 - evap
            solute_100 = v1 * c1 + v2 * c2
            if total_v > 0 and solute_100 % total_v == 0 and solute_100 // total_v <= 90:
                pct = solute_100 // total_v
                break
        prompt = (
            f"A chemist mixes {v1} L of a {c1}% salt solution with {v2} L of a {c2}% salt solution, "
            f"then boils off {evap} L of pure water (no salt evaporates). "
            "What is the exact salt concentration percentage (as an integer) of the resulting solution? "
            "Put your final integer answer inside \\boxed{}."
        )
        ans = str(pct)
    else:
        n = rng.randint(7, 11)
        k = rng.randint(3, 5)
        excl = rng.randint(2, 3)
        # Choose k people from n where a specific pair cannot both be chosen
        val = math.comb(n, k) - math.comb(n - 2, k - 2)
        prompt = (
            f"A committee of {k} engineers must be chosen from {n} candidates, "
            "except that two specific candidates (Alice and Bob) refuse to serve together on the same committee. "
            "How many valid distinct committees can be formed? Put your final integer answer inside \\boxed{}."
        )
        ans = str(val)

    return {
        "id": task_id,
        "domain": "ood_retention",
        "family": f"ood_math_{kind}",
        "difficulty": "medium",
        "prompt": prompt,
        "verifier_data": {"expected_boxed": ans},
        "reference_answer": f"\\boxed{{{ans}}}",
    }


def _gen_ood_code_trace(rng: random.Random, task_id: str) -> dict[str, Any]:
    arr = [rng.randint(-6, 12) for _ in range(rng.randint(6, 8))]
    mod_v = rng.choice([3, 4, 5])
    k_mul = rng.choice([2, 3])
    code = (
        f"arr = {arr}\n"
        "acc = 0\n"
        "stack = []\n"
        "for i, x in enumerate(arr):\n"
        f"    if (x + i) % {mod_v} == 0:\n"
        "        if stack:\n"
        "            acc += stack.pop() * 2\n"
        "        else:\n"
        "            acc -= x\n"
        "    elif x > 0:\n"
        f"        stack.append(x + i)\n"
        f"        acc += x // {k_mul}\n"
        "    else:\n"
        "        acc += len(stack) - x\n"
        "result = acc + sum(stack)\n"
    )
    ns: dict[str, Any] = {}
    exec(code, ns)
    ans = str(ns["result"])
    prompt = (
        "Trace the exact final integer value of `result` after executing the Python snippet below:\n\n"
        f"```python\n{code.strip()}\n```\n\n"
        "Put your final integer answer inside \\boxed{}."
    )
    return {
        "id": task_id,
        "domain": "ood_retention",
        "family": "ood_code_trace",
        "difficulty": "medium",
        "prompt": prompt,
        "verifier_data": {"expected_boxed": ans},
        "reference_answer": f"\\boxed{{{ans}}}",
    }


def generate_split(split_name: str, seed: int, exclude_prompts: set[str] | None = None) -> list[dict[str, Any]]:
    """Generate deterministic disjoint splits: train (320), dev (120), fresh_unseen (80), ood_retention (120)."""
    rng = random.Random(seed)
    seen = set(exclude_prompts or ())
    tasks: list[dict[str, Any]] = []

    def _draw_unique(gen_fn, task_id: str, *args) -> dict[str, Any]:
        for _ in range(400):
            item = gen_fn(rng, task_id, *args)
            if item["prompt"] not in seen:
                seen.add(item["prompt"])
                return item
        raise RuntimeError(f"Could not draw unique prompt for {task_id}")

    if split_name in ("train", "dev"):
        per_domain = 80 if split_name == "train" else 30
        sql_gens = [_gen_sql_ecommerce, _gen_sql_incidents, _gen_sql_fintech]
        json_gens = [_gen_json_tiered_invoice, _gen_json_cloud_billing]
        py_gens = [
            _gen_py_interval_cooldown,
            _gen_py_rate_limiter,
            _gen_py_dag_scheduler,
            _gen_py_log_window,
            _gen_py_ledger_settlement,
        ]
        or_gens = [_gen_or_constrained_routing, _gen_or_quota_knapsack]
        # Interleave domains cleanly so any prefix slice is balanced 25/25/25/25
        for i in range(per_domain):
            diff = "hard" if i % 2 == 1 else "medium"
            tasks.append(_draw_unique(sql_gens[i % len(sql_gens)], f"{split_name}_sql_{i:03d}", diff))
            tasks.append(_draw_unique(json_gens[i % len(json_gens)], f"{split_name}_json_{i:03d}", diff))
            tasks.append(_draw_unique(py_gens[i % len(py_gens)], f"{split_name}_py_{i:03d}", diff))
            tasks.append(_draw_unique(or_gens[i % len(or_gens)], f"{split_name}_or_{i:03d}", diff))
        return tasks

    if split_name == "fresh_unseen":
        per_domain = 20
        for i in range(per_domain):
            gen = _gen_sql_fresh_supply_chain if i % 2 == 0 else _gen_sql_fresh_clinical
            tasks.append(_draw_unique(gen, f"fresh_sql_{i:03d}", "hard"))
        for i in range(per_domain):
            tasks.append(_draw_unique(_gen_json_fresh_insurance, f"fresh_json_{i:03d}", "hard"))
        for i in range(per_domain):
            gen = _gen_py_fresh_lru_ttl if i % 2 == 0 else _gen_py_fresh_circuit_breaker
            tasks.append(_draw_unique(gen, f"fresh_py_{i:03d}", "hard"))
        for i in range(per_domain):
            tasks.append(_draw_unique(_gen_or_fresh_shift_rostering, f"fresh_or_{i:03d}", "hard"))
        return tasks

    if split_name == "ood_retention":
        for i in range(60):
            tasks.append(_draw_unique(_gen_ood_quant_math, f"ood_math_{i:03d}"))
        for i in range(60):
            tasks.append(_draw_unique(_gen_ood_code_trace, f"ood_trace_{i:03d}"))
        return tasks

    raise ValueError(f"Unknown split: {split_name}")
