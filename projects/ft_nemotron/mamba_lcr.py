"""Long-context multi-document state reconciliation benchmark targeting Nemotron-3.5 Mamba-2 hybrid recall (AA-LCR).

Generates 5K-7.5K token multi-document corpora (18-22 chronologically interleaved documents) with:
  1. policy_amendment_lcr  — Chained regional/category cap overrides, cross-entity references, repeals & future cutoffs
  2. incident_timeline_lcr — Multi-service timezone-shifted logs, false-alarm retractions, interval unions & errata
  3. ledger_reconcile_lcr  — Near-identical entity distractors, seat/rate deltas, FX conversions, voids & credit memos

100% deterministic Python ground truth; zero API keys; zero LLM judges.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object from assistant final text."""
    if not text:
        return None
    matches = _JSON_FENCE_RE.findall(text)
    for cand in reversed(matches):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Fallback: scan balanced braces from the end
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for st in reversed(starts):
        depth = 0
        for en in range(st, len(text)):
            if text[en] == "{":
                depth += 1
            elif text[en] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[st : en + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
                    break
    return None


def _noise_paragraph(rng: random.Random, topic_seed: int) -> str:
    """Realistic enterprise operational prose to create authentic 5K-6.5K token SSM state pressure."""
    clauses = [
        f"Quarterly variance audit Q{(topic_seed % 4) + 1} noted nominal latency drift across regional relays ({rng.randint(14, 88)} ms p95, {rng.randint(120, 290)} ms p99) with zero SLA breach under baseline telemetry across primary and standby zones.",
        f"Cross-functional signoff from Finance Operations desk #{rng.randint(102, 988)} confirmed standard archival retention of 7 years in cold object storage with SHA-256 manifest verification performed nightly at 02:00 UTC.",
        f"Internal compliance check REF-{rng.randint(10000, 99999)} verified SOC2 Type II evidence hashes, rotated non-production staging credentials on schedule, and logged zero exception tickets during the automated control sweep.",
        f"Procurement committee meeting minutes recorded {rng.randint(3, 19)} open renewal questionnaires across secondary EMEA and APAC subsidiaries pending outside counsel redlines on standard indemnification language.",
        f"Infrastructure capacity forecast allocated {rng.randint(120, 640)} reserved compute units for batch analytics backfill jobs running outside peak business hours under dedicated cost-center tagging.",
        f"Regional tax advisory bulletin TX-{rng.randint(200, 899)} reminded cost-center owners to attach purchase-order references and cost-allocation codes to quarterly reconciliation workbooks prior to close.",
        f"Enterprise risk review ERM-{rng.randint(400, 999)} confirmed failover drills between secondary data centers completed within the {rng.randint(8, 22)}-minute recovery-time objective with zero orphaned journal entries.",
        f"Vendor governance review VG-{rng.randint(100, 599)} audited tier-2 SaaS sub-processors, updated data-processing addenda for annual ISO-27001 recertification, and archived signed attestations in the central vault.",
    ]
    rng.shuffle(clauses)
    return " ".join(clauses[:2])


# ===========================================================================
# Sub-family 1: Policy Amendment Chain Reconciliation (8 tasks)
# ===========================================================================

def _build_policy_amendment_tasks(seed: int, count: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + 11)
    regions = ["NA-East", "NA-West", "EU-Central", "EU-North"]
    cats = ["cloud", "vendor", "travel", "equipment"]
    roles = ["team_lead", "manager", "director", "vp_finance", "cfo"]
    tasks: list[dict[str, Any]] = []

    for i in range(count):
        target_reg = regions[i % len(regions)]
        ref_reg = regions[(i + 1) % len(regions)]
        target_cat = cats[(i + 1) % len(cats)]
        other_cat = cats[(i + 2) % len(cats)]
        query_date = "2026-04-15"

        # Initial caps for all (region, cat)
        caps: dict[tuple[str, str], int] = {
            (r, c): rng.choice([8000, 10000, 12000, 15000, 18000, 20000])
            for r in regions
            for c in cats
        }
        approvers: dict[tuple[str, str], str] = {
            (r, c): rng.choice(roles[:3]) for r in regions for c in cats
        }

        docs: list[tuple[str, str, str]] = []  # (doc_id, eff_date, text)
        # Doc 1: Base Policy Manual
        base_lines = [f"- {r} / {c}: cap=${caps[(r, c)]:,} USD, approver={approvers[(r, c)]}" for r in regions for c in cats]
        docs.append(
            (
                "MEMO-01",
                "2026-01-05",
                "ANNUAL EXPENDITURE POLICY BASELINE (MEMO-01, Effective 2026-01-05)\n"
                + "\n".join(base_lines)
                + "\n\n"
                + _noise_paragraph(rng, i * 31 + 1),
            )
        )

        # Track exact state transitions for target AND ref_reg
        active_events: list[dict[str, Any]] = []
        memo_num = 2

        def _add_distractor(date_str: str) -> None:
            nonlocal memo_num
            mid = f"MEMO-{memo_num:02d}"
            memo_num += 1
            dr = rng.choice([r for r in regions if r not in (target_reg, ref_reg)])
            dc = rng.choice([c for c in cats if c != target_cat])
            delta = rng.choice([-1500, -750, 1250, 2500, 3000])
            new_role = rng.choice(roles)
            caps[(dr, dc)] = max(1000, caps[(dr, dc)] + delta)
            approvers[(dr, dc)] = new_role
            txt = (
                f"REGIONAL POLICY UPDATE ({mid}, Effective {date_str})\n"
                f"Applies ONLY to region {dr}, category {dc}: adjust expenditure cap by {delta:+,} USD "
                f"(new cap ${caps[(dr, dc)]:,} USD) and update required approver to `{new_role}`.\n"
                f"Note: {target_reg} / {target_cat} is explicitly unchanged by this directive.\n"
                + _noise_paragraph(rng, memo_num * 17 + i)
                + " "
                + _noise_paragraph(rng, memo_num * 23 + i)
            )
            docs.append((mid, date_str, txt))

        # 2 early distractors
        _add_distractor("2026-01-14")
        _add_distractor("2026-01-22")

        # Update ref_reg / target_cat (will be cross-referenced later!)
        mid_ref = f"MEMO-{memo_num:02d}"
        memo_num += 1
        ref_delta = rng.choice([2000, 3500, -1500, 4000])
        caps[(ref_reg, target_cat)] += ref_delta
        docs.append(
            (
                mid_ref,
                "2026-02-01",
                f"REGIONAL ADJUSTMENT ({mid_ref}, Effective 2026-02-01)\n"
                f"For {ref_reg} / {target_cat}, adjust expenditure cap by {ref_delta:+,} USD from baseline "
                f"(supersedes MEMO-01 for {ref_reg} / {target_cat}).\n"
                + _noise_paragraph(rng, memo_num * 13 + i)
                + " "
                + _noise_paragraph(rng, memo_num * 29 + i),
            )
        )

        # Target Amendment A (will STAY active): percentage increase + role bump
        _add_distractor("2026-02-08")
        mid_a = f"MEMO-{memo_num:02d}"
        memo_num += 1
        pct_a = rng.choice([10, 15, 20, 25])
        role_a = roles[3]
        cap_after_a = round(caps[(target_reg, target_cat)] * (100 + pct_a) / 100)
        docs.append(
            (
                mid_a,
                "2026-02-14",
                f"EXPENDITURE AMENDMENT A ({mid_a}, Effective 2026-02-14)\n"
                f"For {target_reg} / {target_cat}, increase the current cap by +{pct_a}% (rounded to nearest dollar) "
                f"and elevate required approver to `{role_a}`.\n"
                + _noise_paragraph(rng, memo_num * 19 + i)
                + " "
                + _noise_paragraph(rng, memo_num * 37 + i),
            )
        )
        active_events.append({"id": mid_a, "cap": cap_after_a, "role": role_a})

        _add_distractor("2026-02-20")
        _add_distractor("2026-02-26")

        # Target Amendment B (WILL BE REPEALED LATER!): flat jump + cfo
        mid_b = f"MEMO-{memo_num:02d}"
        memo_num += 1
        flat_b = rng.choice([4500, 6000, -3000])
        docs.append(
            (
                mid_b,
                "2026-03-03",
                f"TEMPORARY EMERGENCY OVERRIDE ({mid_b}, Effective 2026-03-03)\n"
                f"For {target_reg} / {target_cat}, shift the cap by {flat_b:+,} USD and require `cfo` approval.\n"
                + _noise_paragraph(rng, memo_num * 41 + i)
                + " "
                + _noise_paragraph(rng, memo_num * 43 + i),
            )
        )

        _add_distractor("2026-03-09")
        _add_distractor("2026-03-14")

        # Cross-reference update to ref_reg again!
        mid_ref2 = f"MEMO-{memo_num:02d}"
        memo_num += 1
        ref_delta2 = rng.choice([-1000, 1500, 2500])
        caps[(ref_reg, target_cat)] += ref_delta2
        docs.append(
            (
                mid_ref2,
                "2026-03-18",
                f"MID-QUARTER REALIGNMENT ({mid_ref2}, Effective 2026-03-18)\n"
                f"For {ref_reg} / {target_cat}, adjust its current expenditure cap by {ref_delta2:+,} USD.\n"
                + _noise_paragraph(rng, memo_num * 47 + i)
                + " "
                + _noise_paragraph(rng, memo_num * 53 + i),
            )
        )

        # Repeal of Amendment B! Restores state to post-A (and keeps A active!)
        mid_rep = f"MEMO-{memo_num:02d}"
        memo_num += 1
        docs.append(
            (
                mid_rep,
                "2026-03-24",
                f"PARTIAL REPEAL NOTICE ({mid_rep}, Effective 2026-03-24)\n"
                f"Emergency override {mid_b} is hereby RESCINDED IN FULL for {target_reg} / {target_cat}, "
                f"restoring the cap and approver established immediately prior to {mid_b} (preserving {mid_a}).\n"
                + _noise_paragraph(rng, memo_num * 59 + i)
                + " "
                + _noise_paragraph(rng, memo_num * 61 + i),
            )
        )

        _add_distractor("2026-03-29")
        _add_distractor("2026-04-02")

        # Target Amendment C (BEFORE cutoff 2026-04-15): Cross-entity formula OR delta off restored post-A cap!
        mid_c = f"MEMO-{memo_num:02d}"
        memo_num += 1
        if i % 2 == 0:
            offset_c = rng.choice([-1200, 800, 1500, -750])
            final_cap = caps[(ref_reg, target_cat)] + offset_c
            final_role = roles[2 if i % 4 == 0 else 4]
            c_desc = (
                f"For {target_reg} / {target_cat}, set the expenditure cap equal to the current active cap of "
                f"{ref_reg} / {target_cat} plus ({offset_c:+,} USD), and set required approver to `{final_role}`."
            )
        else:
            delta_c = rng.choice([1750, -1250, 2250, -900])
            final_cap = cap_after_a + delta_c
            final_role = role_a  # unchanged!
            c_desc = (
                f"For {target_reg} / {target_cat}, apply a net adjustment of {delta_c:+,} USD to the currently active "
                f"cap (retaining the currently active approver role without change)."
            )
        docs.append(
            (
                mid_c,
                "2026-04-08",
                f"Q2 HARMONIZATION DIRECTIVE ({mid_c}, Effective 2026-04-08)\n{c_desc}\n"
                + _noise_paragraph(rng, memo_num * 67 + i)
                + " "
                + _noise_paragraph(rng, memo_num * 71 + i),
            )
        )

        _add_distractor("2026-04-12")

        # Trap Memo D: Effective AFTER query_date (2026-05-01 > 2026-04-15) — MUST BE IGNORED!
        mid_fut = f"MEMO-{memo_num:02d}"
        memo_num += 1
        fut_cap = final_cap + rng.choice([5000, -4000])
        docs.append(
            (
                mid_fut,
                "2026-05-01",
                f"ADVANCE SCHEDULED POLICY CHANGE ({mid_fut}, Effective 2026-05-01)\n"
                f"Starting 2026-05-01, {target_reg} / {target_cat} cap will change to ${fut_cap:,} USD with approver `cfo`. "
                f"Do not apply prior to 2026-05-01.\n"
                + _noise_paragraph(rng, memo_num * 73 + i),
            )
        )

        # Add 4 more trailing distractors so the corpus reaches ~5.0K-6.5K tokens (20 docs)
        _add_distractor("2026-04-14")
        _add_distractor("2026-04-14")
        _add_distractor("2026-04-15")
        _add_distractor("2026-04-15")

        # Out-of-order archival presentation: keep MEMO-01 first, shuffle the rest deterministically so the model must reconcile by Effective date, NOT reading order!
        rest = docs[1:]
        rng.shuffle(rest)
        presented_docs = [docs[0]] + rest
        corpus = "\n\n" + ("\n" + "=" * 72 + "\n").join(
            f"[DOCUMENT {d_id} | Effective: {dt}]\n{txt}" for d_id, dt, txt in presented_docs
        )

        # Governing memo is mid_c; active net non-repealed target amendments effective <= query_date = 2 (mid_a + mid_c; mid_b was repealed; mid_fut is after cutoff)
        expected = {
            "effective_cap_usd": int(final_cap),
            "approver_role": final_role,
            "governing_memo_id": mid_c,
            "active_amendment_count": 2,
        }
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a precision enterprise policy analyst. Read every document carefully, reconcile all "
                    "effective dates, cross-entity formulas, and repeals, and return ONLY the exact reconciled JSON "
                    "inside a ```json ... ``` block after your reasoning."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Reconcile the exact policy rules in effect on **{query_date}** for region **`{target_reg}`** "
                    f"and category **`{target_cat}`** from the {len(docs)} documents below.\n\n"
                    f"Rules:\n"
                    f"- Ignore any document whose Effective date is strictly after `{query_date}`.\n"
                    f"- A rescinded/repealed amendment is removed from history as if it never applied, and does NOT count toward `active_amendment_count`.\n"
                    f"- `active_amendment_count` counts ONLY non-repealed post-baseline amendments (`MEMO-02+`) directly targeting `{target_reg}` / `{target_cat}` with effective date `<= {query_date}` (do not count the baseline MEMO-01 or repeal notices).\n"
                    f"- `governing_memo_id` is the latest active amendment directly setting/adjusting `{target_reg}` / `{target_cat}` on or before `{query_date}`.\n\n"
                    f"Return JSON with exact keys: `effective_cap_usd` (integer), `approver_role` (string), `governing_memo_id` (string), `active_amendment_count` (integer).\n"
                    f"{corpus}"
                ),
            },
        ]
        tasks.append(
            {
                "task_id": f"lcr_pol_{i + 1:02d}",
                "track": "mamba_lcr",
                "family": "policy_amendment_lcr",
                "prompt": prompt,
                "expected": expected,
                "oracle_output": f"```json\n{json.dumps(expected, indent=2)}\n```",
            }
        )
    return tasks


# ===========================================================================
# Sub-family 2: Distributed Incident Timeline & Overlap Union (8 tasks)
# ===========================================================================

def _build_incident_timeline_tasks(seed: int, count: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + 29)
    services = ["checkout-api", "ledger-sync", "auth-edge", "search-ranker"]
    components = ["redis-shard-04", "pg-bouncer-eu", "envoy-ingress", "kafka-broker-09", "dns-resolver-az2"]
    tzs = [("UTC", 0), ("UTC-5", -5), ("UTC+2", 2), ("UTC+9", 9)]
    tasks: list[dict[str, Any]] = []

    def _fmt_local(utc_min: int, tz_name: str, off_h: int) -> str:
        loc = utc_min + off_h * 60
        day = 10 + (loc // 1440)
        rem = loc % 1440
        return f"2026-03-{day:02d} {rem // 60:02d}:{rem % 60:02d} {tz_name}"

    for i in range(count):
        target_svc = services[i % len(services)]
        other_svcs = [s for s in services if s != target_svc]
        root_comp = components[(i * 2 + 1) % len(components)]
        false_comp = components[(i * 2 + 3) % len(components)]

        # Create 3 valid target incidents (2 overlapping + 1 disjoint) + 1 retracted target alert + 1 erratum adjustment
        s1 = rng.choice([600, 630, 660])   # 10:00-11:00 UTC
        d1 = rng.choice([45, 52, 60])
        s2 = s1 + rng.choice([20, 25, 30])  # overlaps with incident 1!
        d2 = rng.choice([50, 58, 65])
        s3 = rng.choice([920, 960, 1000])   # disjoint afternoon outage
        d3_orig = rng.choice([40, 48, 55])
        erratum_delta = rng.choice([-12, -15, 10, -8])
        d3_final = d3_orig + erratum_delta

        # Retracted alert
        s_ret = 780
        d_ret = 75

        # Compute exact merged UTC interval union of valid incidents: [s1, s1+d1], [s2, s2+d2], [s3, s3+d3_final]
        intervals = sorted([(s1, s1 + d1), (s2, s2 + d2), (s3, s3 + d3_final)])
        merged: list[list[int]] = []
        for a, b in intervals:
            if not merged or a > merged[-1][1]:
                merged.append([a, b])
            else:
                merged[-1][1] = max(merged[-1][1], b)
        total_merged_min = sum(b - a for a, b in merged)

        # Tiered SLA credit rule
        if total_merged_min < 60:
            sla_credit = 0
        elif total_merged_min < 100:
            sla_credit = 2500
        elif total_merged_min < 140:
            sla_credit = 6000
        else:
            sla_credit = 12500

        entries: list[str] = []
        ev_id = 1

        def _add_noise_entry() -> None:
            nonlocal ev_id
            osvc = rng.choice(other_svcs)
            tz_n, tz_o = rng.choice(tzs)
            st = rng.randint(500, 1100)
            dur = rng.randint(15, 95)
            entries.append(
                f"[LOG-{ev_id:02d} | Service: {osvc}]\n"
                f"Incident INC-OTHER-{ev_id:02d} observed from {_fmt_local(st, tz_n, tz_o)} to {_fmt_local(st + dur, tz_n, tz_o)} "
                f"(duration {dur} min). Suspected component: {rng.choice(components)}.\n"
                + _noise_paragraph(rng, ev_id * 19 + i)
                + " "
                + _noise_paragraph(rng, ev_id * 23 + i)
            )
            ev_id += 1

        for _ in range(3):
            _add_noise_entry()

        # Target INC-1 in non-UTC tz
        tz1_n, tz1_o = tzs[1]
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc}]\n"
            f"CONFIRMED OUTAGE `INC-T1` on `{target_svc}`: outage window {_fmt_local(s1, tz1_n, tz1_o)} to {_fmt_local(s1 + d1, tz1_n, tz1_o)}. "
            f"Initial triage blamed `{false_comp}` (pending deep trace).\n"
            + _noise_paragraph(rng, ev_id * 31 + i)
        )
        ev_id += 1

        for _ in range(2):
            _add_noise_entry()

        # Retracted INC-R
        tzr_n, tzr_o = tzs[2]
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc}]\n"
            f"AUTOMATED ALERT `INC-T-RET` on `{target_svc}`: reported outage {_fmt_local(s_ret, tzr_n, tzr_o)} to {_fmt_local(s_ret + d_ret, tzr_n, tzr_o)} "
            f"({d_ret} min).\n" + _noise_paragraph(rng, ev_id * 37 + i)
        )
        ev_id += 1

        for _ in range(2):
            _add_noise_entry()

        # Target INC-2 in another tz (overlaps INC-1 in UTC!)
        tz2_n, tz2_o = tzs[3]
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc}]\n"
            f"CONFIRMED OUTAGE `INC-T2` on `{target_svc}`: secondary regional probe logged downtime "
            f"{_fmt_local(s2, tz2_n, tz2_o)} to {_fmt_local(s2 + d2, tz2_n, tz2_o)}.\n"
            + _noise_paragraph(rng, ev_id * 41 + i)
        )
        ev_id += 1

        for _ in range(2):
            _add_noise_entry()

        # Target INC-3
        tz3_n, tz3_o = tzs[2]
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc}]\n"
            f"CONFIRMED OUTAGE `INC-T3` on `{target_svc}`: afternoon degradation from "
            f"{_fmt_local(s3, tz3_n, tz3_o)} to {_fmt_local(s3 + d3_orig, tz3_n, tz3_o)} (initially logged as {d3_orig} min).\n"
            + _noise_paragraph(rng, ev_id * 43 + i)
        )
        ev_id += 1

        for _ in range(2):
            _add_noise_entry()

        # Retraction notice for INC-T-RET
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc} | RETRACTION]\n"
            f"POSTMORTEM AUDIT: Alert `INC-T-RET` on `{target_svc}` was a synthetic probe scraper bug — ZERO customer impact. "
            f"Retract `INC-T-RET` completely from downtime and incident counts.\n"
            + _noise_paragraph(rng, ev_id * 53 + i)
        )
        ev_id += 1

        for _ in range(2):
            _add_noise_entry()

        # Postmortem Erratum updating INC-T3 duration & root cause
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc} | FINAL POSTMORTEM ERRATUM]\n"
            f"1. Root cause correction for `{target_svc}`: `{false_comp}` was healthy; verified root cause component across all valid incidents is `{root_comp}`.\n"
            f"2. Timestamp audit on `INC-T3`: adjust `INC-T3` end time by {erratum_delta:+d} minutes (revised duration = {d3_final} min; does not overlap INC-T1/INC-T2).\n"
            + _noise_paragraph(rng, ev_id * 59 + i)
        )
        ev_id += 1

        _add_noise_entry()

        expected = {
            "merged_downtime_min": int(total_merged_min),
            "sla_credit_usd": int(sla_credit),
            "valid_incident_count": 3,
            "root_cause_component": root_comp,
        }
        # Shuffle log entries deterministically to simulate asynchronous multi-region log ingestion!
        rng.shuffle(entries)
        corpus = "\n\n" + ("\n" + "=" * 72 + "\n").join(entries)
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are an SRE Reliability Analyst. Convert all timestamps to UTC, exclude retracted false alarms, "
                    "apply all postmortem errata, merge overlapping outage intervals (union, never double-count overlap!), "
                    "and return exact JSON inside ```json ... ```."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Reconcile the exact SLA outage metrics for service **`{target_svc}`** from the {len(entries)} logs below.\n\n"
                    f"SLA Credit Schedule (based on `merged_downtime_min`):\n"
                    f"- `< 60 min` -> `$0`\n"
                    f"- `60 to 99 min` -> `$2,500`\n"
                    f"- `100 to 139 min` -> `$6,000`\n"
                    f"- `>= 140 min` -> `$12,500`\n\n"
                    f"Return JSON with exact keys: `merged_downtime_min` (integer), `sla_credit_usd` (integer), "
                    f"`valid_incident_count` (integer, counting valid non-retracted incidents for `{target_svc}`), `root_cause_component` (string).\n"
                    f"{corpus}"
                ),
            },
        ]
        tasks.append(
            {
                "task_id": f"lcr_inc_{i + 1:02d}",
                "track": "mamba_lcr",
                "family": "incident_timeline_lcr",
                "prompt": prompt,
                "expected": expected,
                "oracle_output": f"```json\n{json.dumps(expected, indent=2)}\n```",
            }
        )
    return tasks


# ===========================================================================
# Sub-family 3: Cross-Contract Entity & Ledger State Tracking (8 tasks)
# ===========================================================================

def _build_ledger_reconcile_tasks(seed: int, count: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + 47)
    # Near-identical names intentionally stress Mamba-2 SSM entity separation!
    entity_groups = [
        ["Apex BioLabs", "Apex BioSystems", "Apex Diagnostics", "Atlas BioLabs"],
        ["Vanguard Cloud Inc", "Vanguard Compute Inc", "Vanguard Cyber Inc", "Valiant Cloud Inc"],
        ["Meridian Freight LLC", "Meridian Fleet LLC", "Meridian Finance LLC", "Mariner Freight LLC"],
        ["Solstice Energy Corp", "Solstice Engineering Corp", "Solstice Envirotech", "Solaris Energy Corp"],
    ]
    tasks: list[dict[str, Any]] = []

    for i in range(count):
        group = entity_groups[i % len(entity_groups)]
        target = group[0]
        distractors = group[1:]

        init_seats = rng.choice([80, 100, 120, 150])
        seat_rate = rng.choice([42, 48, 55, 60])
        seat_add = rng.choice([30, 45, 60])
        seat_cut = rng.choice([10, 15, 20])
        active_seats = init_seats + seat_add - seat_cut

        eur_rate = round(rng.uniform(1.08, 1.15), 2)
        eur_addon = rng.choice([4000, 5500, 7200])
        eur_addon_usd = round(eur_addon * eur_rate, 2)
        voided_inv_amt = rng.choice([3200, 4800, 6100])
        credit_memo = rng.choice([1250, 1800, 2400])

        # Volume discount tier on base seat subtotal (NOT on EUR add-on):
        # < 120 seats -> "standard" (0%), 120..169 -> "silver" (10%), >= 170 -> "gold" (15%)
        if active_seats >= 170:
            tier, disc = "gold", 0.15
        elif active_seats >= 120:
            tier, disc = "silver", 0.10
        else:
            tier, disc = "standard", 0.0

        seat_sub = round(active_seats * seat_rate * (1.0 - disc), 2)
        net_total = round(seat_sub + eur_addon_usd - credit_memo, 2)

        docs: list[str] = []
        dnum = 1

        def _dist_doc() -> None:
            nonlocal dnum
            ent = rng.choice(distractors)
            did = f"DOC-{dnum:02d}"
            dnum += 1
            docs.append(
                f"[{did} | Account: {ent}]\n"
                f"Account `{ent}` change order: seats adjusted by {rng.choice(['+40', '-25', '+75'])}, "
                f"unit rate ${rng.choice([39, 52, 68])}/seat, EUR add-on €{rng.choice([3000, 8000])}, "
                f"credit memo ${rng.choice([900, 2100])}.\n"
                + _noise_paragraph(rng, dnum * 23 + i)
                + " "
                + _noise_paragraph(rng, dnum * 29 + i)
            )

        # DOC-01: FX & Discount Table
        docs.append(
            f"[DOC-{dnum:02d} | GLOBAL BILLING RATES & DISCOUNT SCHEDULE]\n"
            f"Binding Q1 FX Conversion Rate: 1 EUR = {eur_rate:.2f} USD.\n"
            f"Volume Discount Tiers (applied ONLY to active seat subtotal `active_seats * seat_rate`, BEFORE adding USD-converted EUR add-ons and subtracting credit memos):\n"
            f"- `< 120 active seats`: tier=`standard` (0% discount)\n"
            f"- `120 to 169 active seats`: tier=`silver` (10% discount)\n"
            f"- `>= 170 active seats`: tier=`gold` (15% discount)\n"
            + _noise_paragraph(rng, 101 + i)
        )
        dnum += 1

        _dist_doc(); _dist_doc()

        # Target MSA
        docs.append(
            f"[DOC-{dnum:02d} | Account: {target} | MSA]\n"
            f"Master Agreement for `{target}`: initial `active_seats = {init_seats}` at `${seat_rate}` USD/seat.\n"
            + _noise_paragraph(rng, dnum * 17 + i)
        )
        dnum += 1

        _dist_doc(); _dist_doc()

        # Target Seat Add
        docs.append(
            f"[DOC-{dnum:02d} | Account: {target} | SOW-ADD]\n"
            f"Expansion Order for `{target}`: add `+{seat_add}` active seats at the MSA seat rate.\n"
            + _noise_paragraph(rng, dnum * 19 + i)
        )
        dnum += 1

        _dist_doc(); _dist_doc()

        # Target Disputed Invoice (will be voided later!)
        void_id = f"DOC-{dnum:02d}"
        docs.append(
            f"[{void_id} | Account: {target} | INVOICE]\n"
            f"Supplemental Onboarding Charge for `{target}`: `${voided_inv_amt}` USD.\n"
            + _noise_paragraph(rng, dnum * 31 + i)
        )
        dnum += 1

        _dist_doc()

        # Target EUR Add-on
        docs.append(
            f"[DOC-{dnum:02d} | Account: {target} | EU-ADDON]\n"
            f"Regional Compliance Module for `{target}`: flat fee `€{eur_addon}` EUR (convert using DOC-01 FX rate; not subject to seat volume discount).\n"
            + _noise_paragraph(rng, dnum * 37 + i)
        )
        dnum += 1

        _dist_doc(); _dist_doc()

        # Target Seat Reduction
        docs.append(
            f"[DOC-{dnum:02d} | Account: {target} | SOW-MOD]\n"
            f"Mid-term Seat Reduction for `{target}`: remove `-{seat_cut}` active seats.\n"
            + _noise_paragraph(rng, dnum * 41 + i)
        )
        dnum += 1

        _dist_doc()

        # Target Credit Memo + Void Notice
        docs.append(
            f"[DOC-{dnum:02d} | Account: {target} | CREDIT & VOID]\n"
            f"1. `{void_id}` (`${voided_inv_amt}` USD) for `{target}` is VOIDED IN FULL (do not include in net total).\n"
            f"2. Issue credit memo of `-${credit_memo}` USD against `{target}`'s final net total.\n"
            + _noise_paragraph(rng, dnum * 43 + i)
        )
        dnum += 1

        _dist_doc(); _dist_doc()

        expected = {
            "active_seats": int(active_seats),
            "net_total_usd": round(float(net_total), 2),
            "voided_doc_ids": [void_id],
            "discount_tier": tier,
        }
        # Keep DOC-01 global FX table first, shuffle remaining documents to stress cross-doc entity recall!
        rest_docs = docs[1:]
        rng.shuffle(rest_docs)
        corpus = "\n\n" + ("\n" + "=" * 72 + "\n").join([docs[0]] + rest_docs)
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a Commercial Contract Reconciliation Analyst. Strictly distinguish near-identical company names, "
                    "apply exact billing/FX/discount/void rules, and output exact JSON inside ```json ... ```."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Reconcile the exact final contract state for **`{target}`** ONLY (ignore all similarly named accounts!) "
                    f"from the {len(docs)} documents below.\n\n"
                    f"Return JSON with exact keys: `active_seats` (integer), `net_total_usd` (number rounded to 2 decimals), "
                    f"`voided_doc_ids` (sorted list of voided doc IDs for `{target}`), `discount_tier` (`standard`, `silver`, or `gold`).\n"
                    f"{corpus}"
                ),
            },
        ]
        tasks.append(
            {
                "task_id": f"lcr_led_{i + 1:02d}",
                "track": "mamba_lcr",
                "family": "ledger_reconcile_lcr",
                "prompt": prompt,
                "expected": expected,
                "oracle_output": f"```json\n{json.dumps(expected, indent=2)}\n```",
            }
        )
    return tasks


def build_mamba_lcr_pilot_24(seed: int = 101) -> list[dict[str, Any]]:
    return (
        _build_policy_amendment_tasks(seed=seed, count=8)
        + _build_incident_timeline_tasks(seed=seed, count=8)
        + _build_ledger_reconcile_tasks(seed=seed, count=8)
    )


def verify_mamba_lcr(task: dict[str, Any], final_text: str) -> dict[str, Any]:
    """100% deterministic JSON field verifier for `mamba_lcr`."""
    exp = task["expected"]
    got = extract_json_object(final_text)
    if got is None:
        return {
            "strict_pass": False,
            "reward": 0.0,
            "fields_matched": 0,
            "fields_total": len(exp),
            "error": "no_valid_json_object",
        }
    matched = 0
    mismatches: list[str] = []
    for k, ev in exp.items():
        if k not in got:
            mismatches.append(f"missing:{k}")
            continue
        gv = got[k]
        ok = False
        if isinstance(ev, int) and not isinstance(ev, bool):
            try:
                ok = abs(float(gv) - float(ev)) <= 1e-6
            except Exception:
                ok = False
        elif isinstance(ev, float):
            try:
                ok = abs(float(gv) - ev) <= 0.02
            except Exception:
                ok = False
        elif isinstance(ev, str):
            ok = str(gv).strip().lower() == ev.strip().lower()
        elif isinstance(ev, list):
            if isinstance(gv, list):
                ok = sorted(str(x).strip().upper() for x in gv) == sorted(str(x).strip().upper() for x in ev)
        if ok:
            matched += 1
        else:
            mismatches.append(f"mismatch:{k}:got={gv!r}:exp={ev!r}")

    strict = matched == len(exp)
    reward = 1.0 if strict else round(0.5 * (matched / max(1, len(exp))), 4)
    return {
        "strict_pass": strict,
        "reward": reward,
        "fields_matched": matched,
        "fields_total": len(exp),
        "mismatches": mismatches,
    }
