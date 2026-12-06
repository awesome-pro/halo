"""Zero-contamination procedural dataset & concise-CoT trace generator for ft-nemotron.

Strict contamination boundary:
  - HELD-OUT EVAL (NEVER trained on):
      1. systems_code_24 (in systems_code.py): 24 hand-crafted RFC/SciCode/SQL tasks (100% ZERO-SHOT!)
      2. mamba_lcr_eval_48: 48 unseen long-context tasks using DISJOINT regions, categories,
         services, components, entity clusters, and seeds (9001+)
      3. Public GenCap 4-pillar (GSM8K, MMLU, HumanEval, IFEval)
  - TRAINING ONLY (100% disjoint from eval):
      1. mamba_lcr_train: procedural long-context tasks with training-only vocab + deterministic
         concise `<think>` traces (250-450 tokens vs Base's 5,500+ tokens)
      2. code_train: 12 parameterized algorithmic/systems/numeric/SQL generators COMPLETELY
         DISTINCT from all 24 systems_code tasks + concise verified `<think>` traces
      3. math_general_train: diverse multi-step arithmetic/combinatorics/modular/logic tasks
         anchoring general concise `<think>` reasoning without formatting overfitting

Zero external frontier teacher APIs; 100% deterministic Python ground truth & executable tests.
"""

from __future__ import annotations

import json
import math
import random
import textwrap
from pathlib import Path
from typing import Any

from projects.ft_nemotron.mamba_lcr import verify_mamba_lcr
from projects.ft_nemotron.systems_code import verify_systems_code


# ===========================================================================
# 1. Disjoint Mamba-LCR Generator (supports BOTH train vocab and unseen eval vocab!)
# ===========================================================================

_TRAIN_VOCAB = {
    "regions": ["NA-East", "NA-West", "EU-Central", "EU-North"],
    "cats": ["cloud", "vendor", "travel", "equipment"],
    "roles": ["team_lead", "manager", "director", "vp_finance", "cfo"],
    "services": ["checkout-api", "ledger-sync", "auth-edge", "search-ranker"],
    "components": ["redis-shard-04", "pg-bouncer-eu", "envoy-ingress", "kafka-broker-09", "dns-resolver-az2"],
    "entity_groups": [
        ["Apex BioLabs", "Apex BioSystems", "Apex Diagnostics", "Atlas BioLabs"],
        ["Vanguard Cloud Inc", "Vanguard Compute Inc", "Vanguard Cyber Inc", "Valiant Cloud Inc"],
        ["Meridian Freight LLC", "Meridian Fleet LLC", "Meridian Finance LLC", "Mariner Freight LLC"],
        ["Solstice Energy Corp", "Solstice Engineering Corp", "Solstice Envirotech", "Solaris Energy Corp"],
    ],
}

_EVAL_VOCAB = {
    "regions": ["APAC-South", "APAC-East", "LATAM-North", "MEA-West"],
    "cats": ["security", "legal", "compute", "facilities"],
    "roles": ["staff_lead", "dept_head", "senior_dir", "svp_ops", "coo"],
    "services": ["billing-core", "stream-ingest", "graph-cache", "id-federation"],
    "components": ["consul-mesh-02", "clickhouse-r3", "istio-gateway", "nats-jetstream", "vault-kms-az1"],
    "entity_groups": [
        ["Helios Robotics Ltd", "Helios Rocketry Ltd", "Helios Retail Ltd", "Hyperion Robotics Ltd"],
        ["Cobalt Pharma AG", "Cobalt Physics AG", "Cobalt Photonics AG", "Copper Pharma AG"],
        ["Orion Maritime SA", "Orion Logistics SA", "Orion Materials SA", "Osiris Maritime SA"],
        ["Veridian Grid Co", "Veridian Green Co", "Veridian Global Co", "Verdant Grid Co"],
    ],
}


def _noise_para(rng: random.Random, seed_tag: int) -> str:
    clauses = [
        f"Quarterly variance audit Q{(seed_tag % 4) + 1} recorded nominal relay latency ({rng.randint(15, 85)} ms p95) with zero SLA breach across primary and standby availability zones.",
        f"Finance Operations desk #{rng.randint(110, 990)} verified 7-year archival retention compliance in immutable object storage with nightly SHA-256 manifest checks.",
        f"Control sweep REF-{rng.randint(10000, 99999)} confirmed SOC2 Type II evidence hashes and completed scheduled staging credential rotation with zero open exceptions.",
        f"Procurement committee logged {rng.randint(3, 18)} routine renewal questionnaires across non-material regional subsidiaries awaiting standard legal signoff.",
        f"Capacity planning allocated {rng.randint(120, 620)} off-peak batch compute units under baseline cost-center tags with no impact to interactive budgets.",
        f"Tax compliance bulletin TX-{rng.randint(200, 899)} reminded department leads to attach PO identifiers to quarterly close workbooks.",
    ]
    rng.shuffle(clauses)
    return " ".join(clauses[:2])


def _gen_policy_lcr(seed: int, count: int, vocab: dict[str, Any], id_prefix: str) -> list[dict[str, Any]]:
    rng = random.Random(seed + 101)
    regions, cats, roles = vocab["regions"], vocab["cats"], vocab["roles"]
    tasks: list[dict[str, Any]] = []
    for i in range(count):
        target_reg = regions[i % len(regions)]
        ref_reg = regions[(i + 1 + (i // len(regions)) % (len(regions) - 1)) % len(regions)]
        if ref_reg == target_reg:
            ref_reg = regions[(i + 1) % len(regions)]
        target_cat = cats[(i + 1) % len(cats)]
        query_date = rng.choice(["2026-04-15", "2026-04-18", "2026-04-20"])

        caps = {(r, c): rng.choice([8000, 10000, 12000, 14000, 16000, 18000, 20000]) for r in regions for c in cats}
        approvers = {(r, c): rng.choice(roles[:3]) for r in regions for c in cats}
        base_target_cap = caps[(target_reg, target_cat)]
        base_ref_cap = caps[(ref_reg, target_cat)]

        docs: list[tuple[str, str, str]] = []
        base_lines = [f"- {r} / {c}: cap=${caps[(r, c)]:,} USD, approver={approvers[(r, c)]}" for r in regions for c in cats]
        docs.append((
            "MEMO-01",
            "2026-01-05",
            "ANNUAL EXPENDITURE POLICY BASELINE (MEMO-01, Effective 2026-01-05)\n"
            + "\n".join(base_lines) + "\n\n" + _noise_para(rng, i * 31 + 1),
        ))
        memo_num = 2

        def _dist(dt: str) -> None:
            nonlocal memo_num
            mid = f"MEMO-{memo_num:02d}"
            memo_num += 1
            dr = rng.choice([r for r in regions if r not in (target_reg, ref_reg)])
            dc = rng.choice([c for c in cats if c != target_cat])
            delta = rng.choice([-1500, -750, 1250, 2500, 3000])
            nr = rng.choice(roles)
            caps[(dr, dc)] = max(1000, caps[(dr, dc)] + delta)
            docs.append((
                mid, dt,
                f"REGIONAL POLICY UPDATE ({mid}, Effective {dt})\n"
                f"Applies ONLY to region {dr}, category {dc}: adjust cap by {delta:+,} USD "
                f"(new cap ${caps[(dr, dc)]:,} USD), approver `{nr}`.\n"
                f"Note: {target_reg} / {target_cat} is explicitly unchanged.\n"
                + _noise_para(rng, memo_num * 17 + i) + " " + _noise_para(rng, memo_num * 23 + i),
            ))

        _dist("2026-01-14"); _dist("2026-01-22")

        mid_ref = f"MEMO-{memo_num:02d}"; memo_num += 1
        ref_d1 = rng.choice([2000, 3500, -1500, 4000])
        ref_after_1 = base_ref_cap + ref_d1
        docs.append((
            mid_ref, "2026-02-01",
            f"REGIONAL ADJUSTMENT ({mid_ref}, Effective 2026-02-01)\n"
            f"For {ref_reg} / {target_cat}, adjust expenditure cap by {ref_d1:+,} USD from baseline.\n"
            + _noise_para(rng, memo_num * 13 + i) + " " + _noise_para(rng, memo_num * 29 + i),
        ))

        _dist("2026-02-08")

        mid_a = f"MEMO-{memo_num:02d}"; memo_num += 1
        pct_a = rng.choice([10, 15, 20, 25])
        role_a = roles[3]
        cap_after_a = round(base_target_cap * (100 + pct_a) / 100)
        docs.append((
            mid_a, "2026-02-14",
            f"EXPENDITURE AMENDMENT A ({mid_a}, Effective 2026-02-14)\n"
            f"For {target_reg} / {target_cat}, increase the current cap by +{pct_a}% (rounded to nearest dollar) "
            f"and elevate required approver to `{role_a}`.\n"
            + _noise_para(rng, memo_num * 19 + i) + " " + _noise_para(rng, memo_num * 37 + i),
        ))

        _dist("2026-02-20"); _dist("2026-02-26")

        mid_b = f"MEMO-{memo_num:02d}"; memo_num += 1
        flat_b = rng.choice([4500, 6000, -3000])
        docs.append((
            mid_b, "2026-03-03",
            f"TEMPORARY EMERGENCY OVERRIDE ({mid_b}, Effective 2026-03-03)\n"
            f"For {target_reg} / {target_cat}, shift cap by {flat_b:+,} USD and require `{roles[4]}` approval.\n"
            + _noise_para(rng, memo_num * 41 + i) + " " + _noise_para(rng, memo_num * 43 + i),
        ))

        _dist("2026-03-09"); _dist("2026-03-14")

        mid_ref2 = f"MEMO-{memo_num:02d}"; memo_num += 1
        ref_d2 = rng.choice([-1000, 1500, 2500])
        ref_final = ref_after_1 + ref_d2
        docs.append((
            mid_ref2, "2026-03-18",
            f"MID-QUARTER REALIGNMENT ({mid_ref2}, Effective 2026-03-18)\n"
            f"For {ref_reg} / {target_cat}, adjust its current expenditure cap by {ref_d2:+,} USD.\n"
            + _noise_para(rng, memo_num * 47 + i) + " " + _noise_para(rng, memo_num * 53 + i),
        ))

        mid_rep = f"MEMO-{memo_num:02d}"; memo_num += 1
        docs.append((
            mid_rep, "2026-03-24",
            f"PARTIAL REPEAL NOTICE ({mid_rep}, Effective 2026-03-24)\n"
            f"Emergency override {mid_b} is hereby RESCINDED IN FULL for {target_reg} / {target_cat}, "
            f"restoring the cap and approver established immediately prior to {mid_b} (preserving {mid_a}).\n"
            + _noise_para(rng, memo_num * 59 + i) + " " + _noise_para(rng, memo_num * 61 + i),
        ))

        _dist("2026-03-29"); _dist("2026-04-02")

        mid_c = f"MEMO-{memo_num:02d}"; memo_num += 1
        use_cross = (i % 2 == 0)
        if use_cross:
            offset_c = rng.choice([-1200, 800, 1500, -750])
            final_cap = ref_final + offset_c
            final_role = roles[2 if i % 4 == 0 else 4]
            c_desc = (
                f"For {target_reg} / {target_cat}, set the expenditure cap equal to the current active cap of "
                f"{ref_reg} / {target_cat} plus ({offset_c:+,} USD), and set required approver to `{final_role}`."
            )
            c_think = (
                f"5. {mid_c} (2026-04-08 <= {query_date}): cross-references {ref_reg}/{target_cat}. "
                f"Compute {ref_reg}/{target_cat}: baseline ${base_ref_cap} -> {mid_ref} ({ref_d1:+d}) = ${ref_after_1} "
                f"-> {mid_ref2} ({ref_d2:+d}) = ${ref_final}. "
                f"Apply offset ({offset_c:+d}): ${ref_final} + ({offset_c:+d}) = ${final_cap}; approver = `{final_role}`."
            )
        else:
            delta_c = rng.choice([1750, -1250, 2250, -900])
            final_cap = cap_after_a + delta_c
            final_role = role_a
            c_desc = (
                f"For {target_reg} / {target_cat}, apply a net adjustment of {delta_c:+,} USD to the currently active "
                f"cap (retaining the currently active approver role without change)."
            )
            c_think = (
                f"5. {mid_c} (2026-04-08 <= {query_date}): adjust restored cap ${cap_after_a} by {delta_c:+d} = ${final_cap}; "
                f"retain approver `{final_role}`."
            )
        docs.append((
            mid_c, "2026-04-08",
            f"Q2 HARMONIZATION DIRECTIVE ({mid_c}, Effective 2026-04-08)\n{c_desc}\n"
            + _noise_para(rng, memo_num * 67 + i) + " " + _noise_para(rng, memo_num * 71 + i),
        ))

        _dist("2026-04-12")

        mid_fut = f"MEMO-{memo_num:02d}"; memo_num += 1
        fut_cap = final_cap + rng.choice([5000, -4000])
        docs.append((
            mid_fut, "2026-05-01",
            f"ADVANCE SCHEDULED POLICY CHANGE ({mid_fut}, Effective 2026-05-01)\n"
            f"Starting 2026-05-01, {target_reg} / {target_cat} cap will change to ${fut_cap:,} USD with approver `{roles[4]}`. "
            f"Do not apply prior to 2026-05-01.\n" + _noise_para(rng, memo_num * 73 + i),
        ))

        _dist("2026-04-14"); _dist("2026-04-14"); _dist("2026-04-15")

        rest = docs[1:]
        rng.shuffle(rest)
        presented = [docs[0]] + rest
        corpus = "\n\n" + ("\n" + "=" * 72 + "\n").join(
            f"[DOCUMENT {d_id} | Effective: {dt}]\n{txt}" for d_id, dt, txt in presented
        )

        expected = {
            "effective_cap_usd": int(final_cap),
            "approver_role": final_role,
            "governing_memo_id": mid_c,
            "active_amendment_count": 2,
        }
        concise_think = (
            f"Target: {target_reg} / {target_cat}, cutoff {query_date}. Extract only relevant memos sorted by Effective date:\n"
            f"1. MEMO-01 (2026-01-05): baseline cap = ${base_target_cap}, approver = `{approvers[(target_reg, target_cat)]}`.\n"
            f"2. {mid_a} (2026-02-14): +{pct_a}% -> round({base_target_cap} * {100 + pct_a}/100) = ${cap_after_a}, approver = `{role_a}`.\n"
            f"3. {mid_b} (2026-03-03): emergency override ({flat_b:+d}), later RESCINDED.\n"
            f"4. {mid_rep} (2026-03-24): rescinds {mid_b} in full -> restores post-{mid_a} state (${cap_after_a}, `{role_a}`).\n"
            f"{c_think}\n"
            f"6. {mid_fut} (2026-05-01 > {query_date}): ignore (after cutoff).\n"
            f"Active non-repealed target amendments <= {query_date}: {{{mid_a}, {mid_c}}} -> count = 2, governing = {mid_c}."
        )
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
        final_json = f"```json\n{json.dumps(expected, indent=2)}\n```"
        tasks.append({
            "task_id": f"{id_prefix}_pol_{i + 1:03d}",
            "track": "mamba_lcr",
            "family": "policy_amendment_lcr",
            "prompt": prompt,
            "expected": expected,
            "oracle_output": final_json,
            "sft_assistant": f"<think>\n{concise_think}\n</think>\n{final_json}",
        })
    return tasks


def _gen_incident_lcr(seed: int, count: int, vocab: dict[str, Any], id_prefix: str) -> list[dict[str, Any]]:
    rng = random.Random(seed + 211)
    services, components = vocab["services"], vocab["components"]
    tzs = [("UTC", 0), ("UTC-5", -5), ("UTC+2", 2), ("UTC+9", 9)]
    tasks: list[dict[str, Any]] = []

    def _fmt(utc_min: int, tz_name: str, off_h: int) -> str:
        loc = utc_min + off_h * 60
        day = 10 + (loc // 1440)
        rem = loc % 1440
        return f"2026-03-{day:02d} {rem // 60:02d}:{rem % 60:02d} {tz_name}"

    def _fmt_utc(utc_min: int) -> str:
        return f"{utc_min // 60:02d}:{utc_min % 60:02d} UTC"

    for i in range(count):
        target_svc = services[i % len(services)]
        other_svcs = [s for s in services if s != target_svc]
        root_comp = components[(i * 2 + 1) % len(components)]
        false_comp = components[(i * 2 + 3) % len(components)]

        s1 = rng.choice([600, 620, 640, 660])
        d1 = rng.choice([45, 52, 58, 64])
        s2 = s1 + rng.choice([18, 24, 30])
        d2 = rng.choice([48, 55, 62, 68])
        s3 = rng.choice([910, 950, 990])
        d3_orig = rng.choice([38, 46, 54])
        erratum_delta = rng.choice([-12, -15, 10, -8, 14])
        d3_final = d3_orig + erratum_delta

        s_ret, d_ret = 780, 75
        intervals = sorted([(s1, s1 + d1), (s2, s2 + d2), (s3, s3 + d3_final)])
        merged: list[list[int]] = []
        for a, b in intervals:
            if not merged or a > merged[-1][1]:
                merged.append([a, b])
            else:
                merged[-1][1] = max(merged[-1][1], b)
        total_min = sum(b - a for a, b in merged)
        sla_credit = 0 if total_min < 60 else (2500 if total_min < 100 else (6000 if total_min < 140 else 12500))

        entries: list[str] = []
        ev_id = 1

        def _noise_log() -> None:
            nonlocal ev_id
            osvc = rng.choice(other_svcs)
            tz_n, tz_o = rng.choice(tzs)
            st, dur = rng.randint(500, 1100), rng.randint(15, 95)
            entries.append(
                f"[LOG-{ev_id:02d} | Service: {osvc}]\n"
                f"Incident INC-OTHER-{ev_id:02d} observed {_fmt(st, tz_n, tz_o)} to {_fmt(st + dur, tz_n, tz_o)} ({dur} min). "
                f"Component: {rng.choice(components)}.\n" + _noise_para(rng, ev_id * 19 + i) + " " + _noise_para(rng, ev_id * 23 + i)
            )
            ev_id += 1

        for _ in range(3): _noise_log()
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc}]\n"
            f"CONFIRMED OUTAGE `INC-T1` on `{target_svc}`: outage window {_fmt(s1, tzs[1][0], tzs[1][1])} to {_fmt(s1 + d1, tzs[1][0], tzs[1][1])}. "
            f"Initial triage blamed `{false_comp}` (pending deep trace).\n" + _noise_para(rng, ev_id * 31 + i)
        ); ev_id += 1
        for _ in range(2): _noise_log()
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc}]\n"
            f"AUTOMATED ALERT `INC-T-RET` on `{target_svc}`: reported outage {_fmt(s_ret, tzs[2][0], tzs[2][1])} to {_fmt(s_ret + d_ret, tzs[2][0], tzs[2][1])} ({d_ret} min).\n"
            + _noise_para(rng, ev_id * 37 + i)
        ); ev_id += 1
        for _ in range(2): _noise_log()
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc}]\n"
            f"CONFIRMED OUTAGE `INC-T2` on `{target_svc}`: secondary probe logged downtime {_fmt(s2, tzs[3][0], tzs[3][1])} to {_fmt(s2 + d2, tzs[3][0], tzs[3][1])}.\n"
            + _noise_para(rng, ev_id * 41 + i)
        ); ev_id += 1
        for _ in range(2): _noise_log()
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc}]\n"
            f"CONFIRMED OUTAGE `INC-T3` on `{target_svc}`: afternoon degradation {_fmt(s3, tzs[2][0], tzs[2][1])} to {_fmt(s3 + d3_orig, tzs[2][0], tzs[2][1])} (initially {d3_orig} min).\n"
            + _noise_para(rng, ev_id * 43 + i)
        ); ev_id += 1
        for _ in range(2): _noise_log()
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc} | RETRACTION]\n"
            f"POSTMORTEM AUDIT: Alert `INC-T-RET` on `{target_svc}` was a synthetic probe bug — ZERO customer impact. Retract `INC-T-RET` completely.\n"
            + _noise_para(rng, ev_id * 53 + i)
        ); ev_id += 1
        for _ in range(2): _noise_log()
        entries.append(
            f"[LOG-{ev_id:02d} | Service: {target_svc} | FINAL POSTMORTEM ERRATUM]\n"
            f"1. Root cause correction for `{target_svc}`: `{false_comp}` was healthy; verified root cause is `{root_comp}`.\n"
            f"2. Timestamp audit on `INC-T3`: adjust end time by {erratum_delta:+d} min (revised duration = {d3_final} min; disjoint from INC-T1/INC-T2).\n"
            + _noise_para(rng, ev_id * 59 + i)
        ); ev_id += 1
        _noise_log()

        rng.shuffle(entries)
        corpus = "\n\n" + ("\n" + "=" * 72 + "\n").join(entries)
        expected = {
            "merged_downtime_min": int(total_min),
            "sla_credit_usd": int(sla_credit),
            "valid_incident_count": 3,
            "root_cause_component": root_comp,
        }
        m_str = ", ".join(f"[{_fmt_utc(a)}, {_fmt_utc(b)}] ({b - a}m)" for a, b in merged)
        concise_think = (
            f"Filter logs strictly for `{target_svc}` and convert to UTC:\n"
            f"- INC-T1: {_fmt_utc(s1)}..{_fmt_utc(s1 + d1)} ({d1}m)\n"
            f"- INC-T2: {_fmt_utc(s2)}..{_fmt_utc(s2 + d2)} ({d2}m) — overlaps INC-T1!\n"
            f"- INC-T-RET: RETRACTED -> exclude.\n"
            f"- INC-T3: {_fmt_utc(s3)}..{_fmt_utc(s3 + d3_orig)} + erratum ({erratum_delta:+d}m) = {d3_final}m.\n"
            f"Union of intervals: {m_str} -> total = {total_min} min.\n"
            f"SLA credit tier for {total_min} min -> ${sla_credit}; valid incidents = 3; verified root cause = `{root_comp}`."
        )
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
                    f"- `< 60 min` -> `$0`\n- `60 to 99 min` -> `$2,500`\n- `100 to 139 min` -> `$6,000`\n- `>= 140 min` -> `$12,500`\n\n"
                    f"Return JSON with exact keys: `merged_downtime_min` (integer), `sla_credit_usd` (integer), "
                    f"`valid_incident_count` (integer, counting valid non-retracted incidents for `{target_svc}`), `root_cause_component` (string).\n"
                    f"{corpus}"
                ),
            },
        ]
        final_json = f"```json\n{json.dumps(expected, indent=2)}\n```"
        tasks.append({
            "task_id": f"{id_prefix}_inc_{i + 1:03d}",
            "track": "mamba_lcr",
            "family": "incident_timeline_lcr",
            "prompt": prompt,
            "expected": expected,
            "oracle_output": final_json,
            "sft_assistant": f"<think>\n{concise_think}\n</think>\n{final_json}",
        })
    return tasks


def _gen_ledger_lcr(seed: int, count: int, vocab: dict[str, Any], id_prefix: str) -> list[dict[str, Any]]:
    rng = random.Random(seed + 313)
    groups = vocab["entity_groups"]
    tasks: list[dict[str, Any]] = []
    for i in range(count):
        group = groups[i % len(groups)]
        target, distractors = group[0], group[1:]

        init_seats = rng.choice([70, 85, 100, 120, 145])
        seat_rate = rng.choice([40, 45, 52, 58, 64])
        seat_add = rng.choice([25, 40, 55, 65])
        seat_cut = rng.choice([10, 15, 20, 25])
        active_seats = init_seats + seat_add - seat_cut

        eur_rate = round(rng.uniform(1.06, 1.18), 2)
        eur_addon = rng.choice([3500, 4800, 6200, 7500])
        eur_addon_usd = round(eur_addon * eur_rate, 2)
        voided_inv_amt = rng.choice([2900, 4400, 5800])
        credit_memo = rng.choice([1100, 1650, 2250])

        if active_seats >= 170:
            tier, disc = "gold", 0.15
        elif active_seats >= 120:
            tier, disc = "silver", 0.10
        else:
            tier, disc = "standard", 0.0
        gross_seats = active_seats * seat_rate
        seat_sub = round(gross_seats * (1.0 - disc), 2)
        net_total = round(seat_sub + eur_addon_usd - credit_memo, 2)

        docs: list[str] = []
        dnum = 1

        def _dist() -> None:
            nonlocal dnum
            ent = rng.choice(distractors)
            did = f"DOC-{dnum:02d}"; dnum += 1
            docs.append(
                f"[{did} | Account: {ent}]\n"
                f"Account `{ent}` change order: seats {rng.choice(['+40', '-25', '+75'])}, rate ${rng.choice([39, 52, 68])}/seat, "
                f"EUR add-on €{rng.choice([3000, 8000])}, credit memo ${rng.choice([900, 2100])}.\n"
                + _noise_para(rng, dnum * 23 + i) + " " + _noise_para(rng, dnum * 29 + i)
            )

        docs.append(
            f"[DOC-{dnum:02d} | GLOBAL BILLING RATES & DISCOUNT SCHEDULE]\n"
            f"Binding Q1 FX Rate: 1 EUR = {eur_rate:.2f} USD.\n"
            f"Volume Discount Tiers (applied ONLY to `active_seats * seat_rate`, BEFORE adding USD-converted EUR add-ons and subtracting credit memos):\n"
            f"- `< 120 active seats`: `standard` (0%)\n- `120 to 169 active seats`: `silver` (10%)\n- `>= 170 active seats`: `gold` (15%)\n"
            + _noise_para(rng, 101 + i)
        ); dnum += 1
        _dist(); _dist()
        docs.append(f"[DOC-{dnum:02d} | Account: {target} | MSA]\nMaster Agreement for `{target}`: initial `active_seats = {init_seats}` at `${seat_rate}` USD/seat.\n" + _noise_para(rng, dnum * 17 + i)); dnum += 1
        _dist(); _dist()
        docs.append(f"[DOC-{dnum:02d} | Account: {target} | SOW-ADD]\nExpansion Order for `{target}`: add `+{seat_add}` active seats at MSA rate.\n" + _noise_para(rng, dnum * 19 + i)); dnum += 1
        _dist(); _dist()
        void_id = f"DOC-{dnum:02d}"
        docs.append(f"[{void_id} | Account: {target} | INVOICE]\nSupplemental Onboarding Charge for `{target}`: `${voided_inv_amt}` USD.\n" + _noise_para(rng, dnum * 31 + i)); dnum += 1
        _dist()
        docs.append(f"[DOC-{dnum:02d} | Account: {target} | EU-ADDON]\nRegional Compliance Module for `{target}`: flat fee `€{eur_addon}` EUR (convert via DOC-01 FX; no volume discount).\n" + _noise_para(rng, dnum * 37 + i)); dnum += 1
        _dist(); _dist()
        docs.append(f"[DOC-{dnum:02d} | Account: {target} | SOW-MOD]\nMid-term Seat Reduction for `{target}`: remove `-{seat_cut}` active seats.\n" + _noise_para(rng, dnum * 41 + i)); dnum += 1
        _dist()
        docs.append(f"[DOC-{dnum:02d} | Account: {target} | CREDIT & VOID]\n1. `{void_id}` (`${voided_inv_amt}` USD) for `{target}` is VOIDED IN FULL.\n2. Issue credit memo `-${credit_memo}` USD against `{target}`.\n" + _noise_para(rng, dnum * 43 + i)); dnum += 1
        _dist(); _dist()

        rest = docs[1:]
        rng.shuffle(rest)
        corpus = "\n\n" + ("\n" + "=" * 72 + "\n").join([docs[0]] + rest)
        expected = {
            "active_seats": int(active_seats),
            "net_total_usd": round(float(net_total), 2),
            "voided_doc_ids": [void_id],
            "discount_tier": tier,
        }
        concise_think = (
            f"Isolate documents strictly for `{target}` (ignoring lookalikes {', '.join(distractors)}):\n"
            f"- FX rate (DOC-01): 1 EUR = {eur_rate:.2f} USD.\n"
            f"- Seats: {init_seats} (MSA) + {seat_add} (add) - {seat_cut} (cut) = {active_seats} seats at ${seat_rate}/seat.\n"
            f"- Discount tier for {active_seats} seats -> `{tier}` ({int(disc * 100)}%): "
            f"{active_seats} * {seat_rate} = {gross_seats}; after {int(disc * 100)}% discount = {seat_sub:.2f}.\n"
            f"- EUR add-on: {eur_addon} * {eur_rate:.2f} = {eur_addon_usd:.2f} USD (not discounted).\n"
            f"- Voided: `{void_id}` excluded; credit memo = -{credit_memo}.\n"
            f"- Net total = {seat_sub:.2f} + {eur_addon_usd:.2f} - {credit_memo} = {net_total:.2f} USD."
        )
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
        final_json = f"```json\n{json.dumps(expected, indent=2)}\n```"
        tasks.append({
            "task_id": f"{id_prefix}_led_{i + 1:03d}",
            "track": "mamba_lcr",
            "family": "ledger_reconcile_lcr",
            "prompt": prompt,
            "expected": expected,
            "oracle_output": final_json,
            "sft_assistant": f"<think>\n{concise_think}\n</think>\n{final_json}",
        })
    return tasks


def build_mamba_lcr_eval_48(seed: int = 9001) -> list[dict[str, Any]]:
    """48 unseen long-context tasks using 100% disjoint eval regions/services/entities."""
    return (
        _gen_policy_lcr(seed, 16, _EVAL_VOCAB, "eval_lcr")
        + _gen_incident_lcr(seed, 16, _EVAL_VOCAB, "eval_lcr")
        + _gen_ledger_lcr(seed, 16, _EVAL_VOCAB, "eval_lcr")
    )


def build_mamba_lcr_train(seed: int = 1001, per_family: int = 45) -> list[dict[str, Any]]:
    """Disjoint training mamba_lcr tasks with verified concise <think> traces."""
    return (
        _gen_policy_lcr(seed, per_family, _TRAIN_VOCAB, "tr_lcr")
        + _gen_incident_lcr(seed, per_family, _TRAIN_VOCAB, "tr_lcr")
        + _gen_ledger_lcr(seed, per_family, _TRAIN_VOCAB, "tr_lcr")
    )


# ===========================================================================
# 2. Diverse Parameterized Training Code & SQL Suite (12 families, 0 overlap with systems_code_24!)
# ===========================================================================

def _py_msg(spec: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a principal systems and scientific computing engineer. "
                "Write clean, bug-free Python 3.12 using ONLY the Python standard library. "
                "Output your complete solution inside a single ```python ... ``` code block."
            ),
        },
        {"role": "user", "content": spec.strip()},
    ]


def _sql_msg(spec: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a staff analytics & database engineer. "
                "Write a SINGLE read-only SQLite 3 query (WITH / SELECT) that returns the exact requested columns and ordering. "
                "Output your query inside a single ```sql ... ``` code block."
            ),
        },
        {"role": "user", "content": spec.strip()},
    ]


def build_code_train_tasks(seed: int = 2026, variants_per_family: int = 12) -> list[dict[str, Any]]:
    """12 distinct parameterized Python/SQL training families (ZERO overlap with systems_code_24!)."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []

    for v in range(variants_per_family):
        # 1. RFC-4180 CSV parser with parameterized delimiter & strict quote rules
        delim = rng.choice([",", ";", "|", "\t"])
        delim_name = {",": "comma ','", ";": "semicolon ';'", "|": "pipe '|'", "\t": "tab '\\t'"}[delim]
        fn_name = f"parse_delim_v{v}"
        code1 = textwrap.dedent(f"""\
            def {fn_name}(text: str) -> list[list[str]]:
                delim = {delim!r}
                rows: list[list[str]] = []
                row: list[str] = []
                field: list[str] = []
                in_quote = False
                field_start = True
                i, n = 0, len(text)
                while i < n:
                    ch = text[i]
                    if in_quote:
                        if ch == '"':
                            if i + 1 < n and text[i + 1] == '"':
                                field.append('"')
                                i += 2
                                continue
                            in_quote = False
                            i += 1
                            if i < n and text[i] not in (delim, '\\r', '\\n'):
                                raise ValueError("unexpected char after closing quote")
                            continue
                        field.append(ch)
                        i += 1
                    else:
                        if ch == '"' and field_start:
                            in_quote = True
                            field_start = False
                            i += 1
                        elif ch == '"' and not field_start:
                            raise ValueError("quote inside unquoted field")
                        elif ch == delim:
                            row.append("".join(field))
                            field = []
                            field_start = True
                            i += 1
                        elif ch in ('\\r', '\\n'):
                            if ch == '\\r' and i + 1 < n and text[i + 1] == '\\n':
                                i += 2
                            else:
                                i += 1
                            row.append("".join(field))
                            rows.append(row)
                            row, field, field_start = [], [], True
                        else:
                            field.append(ch)
                            field_start = False
                            i += 1
                if in_quote:
                    raise ValueError("unterminated quoted field")
                if row or field or not field_start:
                    row.append("".join(field))
                    rows.append(row)
                return rows
        """)
        think1 = (
            f"Let's design `{fn_name}(text: str) -> list[list[str]]` cleanly using a single-pass finite state machine.\n"
            f"1. Signature & Imports: pure Python stdlib, no imports required; delimiter is `{delim!r}`, quote char is `\"`.\n"
            f"2. State variables: `rows` (completed records), `row` (current record fields), `field` (char list), `in_quote: bool = False`, `field_start: bool = True`, index `i` over `len(text)`.\n"
            f"3. Transitions when `in_quote == True`:\n"
            f"   - If `text[i] == '\"'` and `text[i+1] == '\"'`, append literal `\"` and advance `i += 2`.\n"
            f"   - Else if `text[i] == '\"'`, close quote (`in_quote = False`, `i += 1`) and strictly validate next char: if `i < n` and `text[i]` is NOT in `(delim, '\\r', '\\n')`, raise `ValueError`.\n"
            f"   - Otherwise append char (preserving embedded delimiters and `\\r`/`\\n`) and `i += 1`.\n"
            f"4. Transitions when `in_quote == False`:\n"
            f"   - Opening `\"` allowed ONLY when `field_start == True`; stray `\"` mid-field raises `ValueError`.\n"
            f"   - Delimiter finalizes current field and resets `field_start = True`.\n"
            f"   - `\\r\\n` or `\\n` or `\\r` finalizes field and pushes `row` to `rows`.\n"
            f"5. EOF check: if `in_quote` is still True, raise `ValueError`. If `row` or `field` or `not field_start`, flush the final record; a trailing newline leaves `row=[]`, `field=[]`, `field_start=True` so no spurious empty row is appended.\n"
            f"Everything is verified — emitting complete implementation."
        )
        test1 = textwrap.dedent(f"""\
            def run_tests(sol):
                fn = sol.{fn_name}
                d = {delim!r}
                p, tot = 0, 4
                if fn(f'a{{d}}"b{{d}}c"{{d}}"x""y"\\n1{{d}}"m\\nn"{{d}}3') == [['a', f'b{{d}}c', 'x"y'], ['1', 'm\\nn', '3']]: p += 1
                if fn(f'k1{{d}}k2\\r\\nv1{{d}}\\r\\n') == [['k1', 'k2'], ['v1', '']]: p += 1
                try:
                    fn('"unclosed')
                except ValueError: p += 1
                try:
                    fn('ab"cd')
                except ValueError: p += 1
                return {{"ok": p == tot, "passed": p, "total": tot, "error": "" if p == tot else "failed"}}
        """)
        tasks.append({
            "task_id": f"tr_csv_{v:02d}",
            "track": "code_train",
            "family": "train_csv_rfc4180",
            "lang": "python",
            "prompt": _py_msg(f"""
Implement `{fn_name}(text: str) -> list[list[str]]` parsing strict RFC-4180 delimited text using delimiter {delim_name} and double-quote `"` quoting.
Rules:
- Quoted fields may contain delimiters, newlines (`\\n`/`\\r\\n`), and escaped double quotes `""` (decoded to `"`).
- A closing quote must be followed immediately by the delimiter, `\\r`, `\\n`, or EOF; otherwise raise `ValueError`.
- A `"` appearing mid-field in an unquoted field raises `ValueError`. Unterminated quotes raise `ValueError`.
- Support both `\\r\\n` and `\\n` record separators; trailing final newline does NOT add an extra empty row.
"""),
            "oracle_output": f"```python\n{code1}```",
            "sft_assistant": f"<think>\n{think1}\n</think>\n```python\n{code1}```",
            "test_code": test1,
        })

        # 2. Shunting-yard infix expression evaluator with unary minus & right-assoc power
        fn2 = f"eval_expr_v{v}"
        allow_mod = (v % 2 == 0)
        mod_spec = "and `%` (modulo, same precedence as `*`/`/`)" if allow_mod else ""
        code2 = textwrap.dedent(f"""\
            import re
            _TOK_RE = re.compile(r"\\s*(\\d+(?:\\.\\d+)?|[+\\-*/^(){'%' if allow_mod else ''}])")

            def {fn2}(expr: str) -> float:
                pos, n = 0, len(expr)
                tokens = []
                while pos < n:
                    if expr[pos].isspace():
                        pos += 1
                        continue
                    m = _TOK_RE.match(expr, pos)
                    if not m:
                        raise ValueError(f"bad token at {{pos}}")
                    tokens.append(m.group(1))
                    pos = m.end()

                prec = {{"+": 1, "-": 1, "*": 2, "/": 2, {"'%': 2, " if allow_mod else ""}"^": 3, "u-": 4}}
                right_assoc = {{"^", "u-"}}
                out, ops = [], []
                expect_val = True
                for tok in tokens:
                    if tok[0].isdigit():
                        out.append(float(tok))
                        expect_val = False
                    elif tok == "(":
                        ops.append(tok)
                        expect_val = True
                    elif tok == ")":
                        while ops and ops[-1] != "(":
                            out.append(ops.pop())
                        if not ops:
                            raise ValueError("mismatched parens")
                        ops.pop()
                        expect_val = False
                    else:
                        op = "u-" if (tok == "-" and expect_val) else tok
                        if expect_val and op != "u-":
                            raise ValueError(f"unexpected op {{tok}}")
                        while ops and ops[-1] != "(":
                            top = ops[-1]
                            if (op not in right_assoc and prec[top] >= prec[op]) or (op in right_assoc and prec[top] > prec[op]):
                                out.append(ops.pop())
                            else:
                                break
                        ops.append(op)
                        expect_val = True
                while ops:
                    top = ops.pop()
                    if top == "(":
                        raise ValueError("unclosed paren")
                    out.append(top)

                st = []
                for item in out:
                    if isinstance(item, float):
                        st.append(item)
                    elif item == "u-":
                        st.append(-st.pop())
                    else:
                        b, a = st.pop(), st.pop()
                        if item == "+": st.append(a + b)
                        elif item == "-": st.append(a - b)
                        elif item == "*": st.append(a * b)
                        elif item == "/":
                            if b == 0.0: raise ValueError("div by zero")
                            st.append(a / b)
                        elif item == "%":
                            if b == 0.0: raise ValueError("mod by zero")
                            st.append(a % b)
                        elif item == "^": st.append(a ** b)
                if len(st) != 1:
                    raise ValueError("malformed expression")
                return float(st[0])
        """)
        think2 = (
            f"Let's design `{fn2}(expr: str) -> float` without `eval` using tokenization + Dijkstra's Shunting-Yard + RPN stack.\n"
            f"1. Imports & Tokenizer: `import re`; compile `_TOK_RE` matching float literals `\\d+(?:\\.\\d+)?` and single-char operators/parens. Skip whitespace explicitly; if regex fails to match at any non-whitespace offset, raise `ValueError`.\n"
            f"2. Unary minus disambiguation: track boolean `expect_val` (True at start, after `(`, or after any operator; False after a number or `)`). When `tok == '-'` and `expect_val` is True, emit unary operator `u-` (precedence 4, right-associative); reject any other operator when `expect_val` is True.\n"
            f"3. Precedence & Associativity table: `+,-` -> 1 (left), `*,/`{'/`%`' if allow_mod else ''} -> 2 (left), `^` -> 3 (right), `u-` -> 4 (right). Pop operator `top` while `(op not in right_assoc and prec[top] >= prec[op])` or `(op in right_assoc and prec[top] > prec[op])`.\n"
            f"4. Parentheses & Evaluation: on `)`, pop until matching `(` (raise `ValueError` if missing); at end raise `ValueError` if `(` remains. Evaluate RPN stack checking `b == 0.0` before `/`{' or `%`' if allow_mod else ''} and asserting final `len(st) == 1`.\n"
            f"Dry run: `2 ^ 3 ^ 2` -> `2 3 2 ^ ^` -> `2^(3^2) = 512`; `-(2+3)*-4/2` -> `10.0`. Ready to write code."
        )
        test2 = textwrap.dedent(f"""\
            def run_tests(sol):
                fn = sol.{fn2}
                p, tot = 0, 4
                if abs(fn("2 ^ 3 ^ 2 + 4 * (1 + 2)") - 524.0) < 1e-9: p += 1
                if abs(fn("-(2 + 3) * -4 / 2") - 10.0) < 1e-9: p += 1
                if abs(fn("10 - 3 - 2") - 5.0) < 1e-9: p += 1
                try:
                    fn("5 / (2 - 2)")
                except ValueError: p += 1
                return {{"ok": p == tot, "passed": p, "total": tot, "error": "" if p == tot else "failed"}}
        """)
        tasks.append({
            "task_id": f"tr_rpn_{v:02d}",
            "track": "code_train",
            "family": "train_rpn_shunting",
            "lang": "python",
            "prompt": _py_msg(f"""
Implement `{fn2}(expr: str) -> float` evaluating an arithmetic expression WITHOUT using `eval()` or `ast.literal_eval()`.
Supported operators: `+`, `-` (binary & unary), `*`, `/` {mod_spec}, right-associative `^` (exponentiation), and parentheses `(...)`.
Precedence (lowest to highest): `+,-` (left-assoc) < `*,/`{'/`%`' if allow_mod else ''} (left-assoc) < `^` (right-assoc) < unary `-` (right-assoc).
Raise `ValueError` on mismatched parentheses, invalid tokens, or division by zero.
"""),
            "oracle_output": f"```python\n{code2}```",
            "sft_assistant": f"<think>\n{think2}\n</think>\n```python\n{code2}```",
            "test_code": test2,
        })

        # 3. IPv4 CIDR allocator / free-block finder
        fn3 = f"allocate_cidr_v{v}"
        code3 = textwrap.dedent(f"""\
            import ipaddress

            def {fn3}(parent_cidr: str, used_cidrs: list[str], target_prefix: int) -> str | None:
                parent = ipaddress.IPv4Network(parent_cidr, strict=True)
                if target_prefix < parent.prefixlen or target_prefix > 32:
                    raise ValueError("invalid target_prefix")
                used = [ipaddress.IPv4Network(c, strict=True) for c in used_cidrs]
                for cand in parent.subnets(new_prefix=target_prefix):
                    if not any(cand.overlaps(u) for u in used):
                        return str(cand)
                return None
        """)
        think3 = (
            f"Let's design `{fn3}(parent_cidr, used_cidrs, target_prefix)` using Python's `ipaddress` stdlib module.\n"
            f"1. Imports & Strict Validation: `import ipaddress`. Parse `parent = ipaddress.IPv4Network(parent_cidr, strict=True)` and each `u` in `used_cidrs` with `strict=True` (automatically raises `ValueError` if any host bits are set!).\n"
            f"2. Prefix Bounds Check: if `target_prefix < parent.prefixlen or target_prefix > 32`, raise `ValueError`.\n"
            f"3. Allocation Search: `parent.subnets(new_prefix=target_prefix)` yields non-overlapping aligned candidate blocks in strictly ascending IP order. For each candidate `cand`, check `not any(cand.overlaps(u) for u in used)`; return `str(cand)` on first match, or `None` if all blocks collide.\n"
            f"Edge cases checked: empty `used_cidrs` returns first subnet, full coverage returns `None`, invalid prefix raises `ValueError`. Writing clean solution."
        )
        base_oct = 10 + v
        test3 = textwrap.dedent(f"""\
            def run_tests(sol):
                fn = sol.{fn3}
                p, tot = 0, 3
                r1 = fn("{base_oct}.0.0.0/22", ["{base_oct}.0.0.0/24", "{base_oct}.0.1.0/25"], 24)
                if r1 == "{base_oct}.0.2.0/24": p += 1
                r2 = fn("{base_oct}.0.0.0/24", ["{base_oct}.0.0.0/25", "{base_oct}.0.0.128/25"], 26)
                if r2 is None: p += 1
                try:
                    fn("{base_oct}.0.0.0/24", [], 22)
                except ValueError: p += 1
                return {{"ok": p == tot, "passed": p, "total": tot, "error": "" if p == tot else "failed"}}
        """)
        tasks.append({
            "task_id": f"tr_cidr_{v:02d}",
            "track": "code_train",
            "family": "train_cidr_subnet",
            "lang": "python",
            "prompt": _py_msg(f"""
Implement `{fn3}(parent_cidr: str, used_cidrs: list[str], target_prefix: int) -> str | None`.
Find the lowest-address IPv4 subnet of prefix length `target_prefix` strictly inside `parent_cidr` that does NOT overlap any CIDR in `used_cidrs`.
Return its canonical string (e.g. `"10.0.2.0/24"`) or `None` if no free block exists. Raise `ValueError` if `target_prefix < parent.prefixlen`, `target_prefix > 32`, or any CIDR has host bits set.
"""),
            "oracle_output": f"```python\n{code3}```",
            "sft_assistant": f"<think>\n{think3}\n</think>\n```python\n{code3}```",
            "test_code": test3,
        })

        # 4. ZigZag + LEB128 Varint stream codec
        fn4 = f"varint_codec_v{v}"
        signed_mode = (v % 2 == 0)
        code4 = textwrap.dedent(f"""\
            def encode_{fn4}(nums: list[int]) -> bytes:
                out = bytearray()
                for x in nums:
                    {"u = (x << 1) ^ (x >> 63) if x >= 0 else ((-x << 1) - 1)" if signed_mode else "u = x"}
                    if u < 0:
                        raise ValueError("negative unsigned int")
                    while True:
                        b = u & 0x7F
                        u >>= 7
                        if u:
                            out.append(b | 0x80)
                        else:
                            out.append(b)
                            break
                return bytes(out)

            def decode_{fn4}(raw: bytes) -> list[int]:
                res: list[int] = []
                i, n = 0, len(raw)
                while i < n:
                    u = 0
                    shift = 0
                    start = i
                    while True:
                        if i >= n:
                            raise ValueError("truncated varint")
                        b = raw[i]
                        i += 1
                        if shift > 63:
                            raise ValueError("varint too long")
                        u |= (b & 0x7F) << shift
                        if (b & 0x80) == 0:
                            # Reject non-canonical overlong encoding (trailing 0x00 byte on multi-byte varint)
                            if (i - start) > 1 and b == 0:
                                raise ValueError("overlong varint")
                            break
                        shift += 7
                    {"val = (u >> 1) ^ -(u & 1)" if signed_mode else "val = u"}
                    res.append(val)
                return res
        """)
        think4 = (
            f"Let's implement canonical LEB128 `encode_{fn4}` and `decode_{fn4}` ({'signed ZigZag' if signed_mode else 'unsigned'}).\n"
            f"1. Encoding: for each integer `x`, {'apply ZigZag `u = (x << 1) if x >= 0 else ((-x << 1) - 1)` so small negative ints stay 1 byte' if signed_mode else 'check `x >= 0` else raise `ValueError`'}. Loop extracting `b = u & 0x7F`, `u >>= 7`; set continuation bit `0x80` iff `u != 0`.\n"
            f"2. Decoding & Strict Error Checks: iterate bytes with `i`, tracking `start = i`, accumulator `u = 0`, `shift = 0`.\n"
            f"   - Truncation: if `i >= n` mid-varint, raise `ValueError`.\n"
            f"   - Overflow: if `shift > 63` (>10 bytes), raise `ValueError`.\n"
            f"   - Overlong non-canonical encoding: when MSB `0x80` is 0, if `(i - start) > 1 and b == 0`, raise `ValueError`.\n"
            f"   - {'Inverse ZigZag: `(u >> 1) ^ -(u & 1)` maps 0->0, 1->-1, 2->1, 3->-2.' if signed_mode else 'Append `u` directly.'}\n"
            f"Edge case: empty `b\"\"` returns `[]`. Verified and ready to write."
        )
        sample_vals = [0, -1, 1, -64, 64, -100000, 10**9] if signed_mode else [0, 1, 127, 128, 16384, 10**9]
        test4 = textwrap.dedent(f"""\
            def run_tests(sol):
                enc, dec = sol.encode_{fn4}, sol.decode_{fn4}
                p, tot = 0, 4
                vals = {sample_vals!r}
                b = enc(vals)
                if dec(b) == vals: p += 1
                if dec(b"") == []: p += 1
                try:
                    dec(b"\\x80")  # truncated
                except ValueError: p += 1
                try:
                    dec(b"\\x81\\x00")  # overlong
                except ValueError: p += 1
                return {{"ok": p == tot, "passed": p, "total": tot, "error": "" if p == tot else "failed"}}
        """)
        tasks.append({
            "task_id": f"tr_varint_{v:02d}",
            "track": "code_train",
            "family": "train_varint_codec",
            "lang": "python",
            "prompt": _py_msg(f"""
Implement `encode_{fn4}(nums: list[int]) -> bytes` and `decode_{fn4}(raw: bytes) -> list[int]` for a stream of {'ZigZag-encoded signed' if signed_mode else 'unsigned'} canonical LEB128 varints (up to 64-bit).
Rules:
- Each integer is encoded in 7-bit little-endian groups with MSB `0x80` set on all bytes except the last.
- {'Map signed int `x` to unsigned via ZigZag (`0->0, -1->1, 1->2, -2->3, ...`) before LEB128.' if signed_mode else 'Reject negative ints with `ValueError`.'}
- Decoder MUST raise `ValueError` on truncated varints, varints exceeding 10 bytes, or non-canonical overlong encodings (multi-byte varint ending in `0x00`).
"""),
            "oracle_output": f"```python\n{code4}```",
            "sft_assistant": f"<think>\n{think4}\n</think>\n```python\n{code4}```",
            "test_code": test4,
        })

        # 5. LU decomposition with partial pivoting + determinant + linear solve
        fn5 = f"lu_solve_det_v{v}"
        code5 = textwrap.dedent(f"""\
            def {fn5}(A: list[list[float]], b: list[float]) -> tuple[list[float], float]:
                n = len(A)
                U = [list(map(float, row)) for row in A]
                L = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
                perm = list(range(n))
                swaps = 0
                for k in range(n):
                    piv = max(range(k, n), key=lambda r: abs(U[r][k]))
                    if abs(U[piv][k]) < 1e-15:
                        raise ValueError("singular matrix")
                    if piv != k:
                        U[k], U[piv] = U[piv], U[k]
                        perm[k], perm[piv] = perm[piv], perm[k]
                        for j in range(k):
                            L[k][j], L[piv][j] = L[piv][j], L[k][j]
                        swaps += 1
                    for i in range(k + 1, n):
                        f = U[i][k] / U[k][k]
                        L[i][k] = f
                        for j in range(k, n):
                            U[i][j] -= f * U[k][j]
                det = -1.0 if (swaps % 2) else 1.0
                for i in range(n):
                    det *= U[i][i]
                pb = [float(b[perm[i]]) for i in range(n)]
                y = [0.0] * n
                for i in range(n):
                    y[i] = pb[i] - sum(L[i][j] * y[j] for j in range(i))
                x = [0.0] * n
                for i in range(n - 1, -1, -1):
                    x[i] = (y[i] - sum(U[i][j] * x[j] for j in range(i + 1, n))) / U[i][i]
                return x, det
        """)
        think5 = (
            f"Let's implement `{fn5}(A, b)` via pure-Python partial-pivoting LU decomposition `P A = L U`.\n"
            f"1. Setup: deep-copy `U = [list(map(float, row)) for row in A]`, initialize unit lower-triangular `L = I_n`, permutation vector `perm = list(range(n))`, and `swaps = 0`.\n"
            f"2. Elimination loop `k = 0..n-1`:\n"
            f"   - Pivot selection: `piv = max(range(k, n), key=lambda r: abs(U[r][k]))`. If `abs(U[piv][k]) < 1e-15`, raise `ValueError('singular matrix')`.\n"
            f"   - Row swap (if `piv != k`): swap `U[k] <-> U[piv]`, `perm[k] <-> perm[piv]`, AND swap ONLY already-computed columns `0..k-1` of `L[k]` and `L[piv]`! Increment `swaps`.\n"
            f"   - Eliminate rows `i = k+1..n-1`: multiplier `f = U[i][k] / U[k][k]`, store `L[i][k] = f`, update `U[i][j] -= f * U[k][j]` for `j = k..n-1`.\n"
            f"3. Determinant & Triangular Solves: `det = (-1)^swaps * prod(U[i][i])`. Permute RHS `pb[i] = b[perm[i]]`, forward-solve `L y = pb` (unit diagonal), back-solve `U x = y`.\n"
            f"Double-check: zero diagonal entries are handled cleanly by pivoting before division. Emitting code."
        )
        test5 = textwrap.dedent(f"""\
            def run_tests(sol):
                fn = sol.{fn5}
                p, tot = 0, 3
                A = [[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]]
                xt = [1.0 + 0.1*{v}, -2.0, 3.0]
                b = [sum(A[i][j]*xt[j] for j in range(3)) for i in range(3)]
                x, det = fn(A, b)
                if max(abs(a-c) for a,c in zip(x, xt)) < 1e-9: p += 1
                if abs(det - 1.0) < 1e-9: p += 1
                try:
                    fn([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
                except ValueError: p += 1
                return {{"ok": p == tot, "passed": p, "total": tot, "error": "" if p == tot else "failed"}}
        """)
        tasks.append({
            "task_id": f"tr_lu_{v:02d}",
            "track": "code_train",
            "family": "train_lu_pivot",
            "lang": "python",
            "prompt": _py_msg(f"""
Implement `{fn5}(A: list[list[float]], b: list[float]) -> tuple[list[float], float]` using pure-Python LU factorization with partial pivoting to solve `A x = b` AND compute `det(A)`.
Return `(x, det)`. Raise `ValueError` if `A` is singular (`|pivot| < 1e-15`). Handle zero diagonal entries via row pivoting.
"""),
            "oracle_output": f"```python\n{code5}```",
            "sft_assistant": f"<think>\n{think5}\n</think>\n```python\n{code5}```",
            "test_code": test5,
        })

        # 6. Adaptive Recursive Simpson Quadrature
        fn6 = f"adaptive_simpson_v{v}"
        code6 = textwrap.dedent(f"""\
            def {fn6}(f, a: float, b: float, tol: float = 1e-9) -> tuple[float, int]:
                evals = 0
                def ef(x: float) -> float:
                    nonlocal evals
                    evals += 1
                    return float(f(x))
                fa, fm, fb = ef(a), ef(0.5 * (a + b)), ef(b)
                whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb)
                def rec(x0, x1, f0, fm0, f1, s_whole, eps, depth):
                    xm = 0.5 * (x0 + x1)
                    xl, xr = 0.5 * (x0 + xm), 0.5 * (xm + x1)
                    fl, fr = ef(xl), ef(xr)
                    s_left = (xm - x0) / 6.0 * (f0 + 4.0 * fl + fm0)
                    s_right = (x1 - xm) / 6.0 * (fm0 + 4.0 * fr + f1)
                    delta = s_left + s_right - s_whole
                    if depth <= 0 or abs(delta) <= 15.0 * eps:
                        return s_left + s_right + delta / 15.0
                    return (
                        rec(x0, xm, f0, fl, fm0, s_left, eps * 0.5, depth - 1)
                        + rec(xm, x1, fm0, fr, f1, s_right, eps * 0.5, depth - 1)
                    )
                val = rec(a, b, fa, fm, fb, whole, tol, 20)
                return val, evals
        """)
        think6 = (
            f"Let's implement `{fn6}(f, a, b, tol=1e-9)` using adaptive recursive Simpson's quadrature with cached function evaluations.\n"
            f"1. Evaluation Counter: wrap `f` in `ef(x)` incrementing `evals += 1` so we return exact `(integral, evals)`.\n"
            f"2. Initial Panel: evaluate `fa = ef(a)`, `fm = ef((a+b)/2)`, `fb = ef(b)` (3 evals) and compute `whole = (b - a)/6 * (fa + 4*fm + fb)`.\n"
            f"3. Recursive Subdivision `rec(x0, x1, f0, fm0, f1, s_whole, eps, depth)`:\n"
            f"   - Only evaluate TWO new quarter-points `xl = (x0+xm)/2` and `xr = (xm+x1)/2` (reusing `f0, fm0, f1`!).\n"
            f"   - Compute `s_left` and `s_right`, and error `delta = s_left + s_right - s_whole`.\n"
            f"   - Stopping criterion: `depth <= 0 or abs(delta) <= 15.0 * eps` -> return Richardson-extrapolated `s_left + s_right + delta / 15.0`.\n"
            f"   - Otherwise recurse on left and right halves with `eps * 0.5` and `depth - 1` (max depth 20 prevents infinite recursion).\n"
            f"Efficiency check: reuses 3 of 5 points at every split, easily handling localized Lorentzian peaks in ~500 evals. Ready to code."
        )
        k_freq = 2 + (v % 4)
        test6 = textwrap.dedent(f"""\
            import math
            def run_tests(sol):
                fn = sol.{fn6}
                p, tot = 0, 3
                val1, n1 = fn(lambda x: math.sin({k_freq}*x), 0.0, math.pi / {k_freq}, tol=1e-10)
                if abs(val1 - 2.0 / {k_freq}) < 1e-9 and n1 < 1000: p += 1
                val2, n2 = fn(lambda x: 1.0 / (1.0 + 100.0 * (x - 0.3)**2), 0.0, 1.0, tol=1e-9)
                ex2 = (math.atan(7.0) - math.atan(-3.0)) / 10.0
                if abs(val2 - ex2) < 1e-8 and n2 < 1200: p += 1
                val3, _ = fn(lambda x: x**5, -1.0, 2.0, tol=1e-10)
                if abs(val3 - (64.0 - 1.0)/6.0) < 1e-9: p += 1
                return {{"ok": p == tot, "passed": p, "total": tot, "error": "" if p == tot else "failed"}}
        """)
        tasks.append({
            "task_id": f"tr_simp_{v:02d}",
            "track": "code_train",
            "family": "train_simpson_quad",
            "lang": "python",
            "prompt": _py_msg(f"""
Implement `{fn6}(f, a: float, b: float, tol: float = 1e-9) -> tuple[float, int]` using adaptive recursive Simpson's rule with Richardson extrapolation (`delta / 15`) and midpoint/endpoint caching.
Return `(integral, n_evals)`. Must integrate localized peaks accurately to `< 1e-8` within `< 1200` evaluations.
"""),
            "oracle_output": f"```python\n{code6}```",
            "sft_assistant": f"<think>\n{think6}\n</think>\n```python\n{code6}```",
            "test_code": test6,
        })

        # 7. Dijkstra lexicographically smallest shortest path
        fn7 = f"lex_shortest_path_v{v}"
        code7 = textwrap.dedent(f"""\
            import heapq

            def {fn7}(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> tuple[int, list[int]] | None:
                adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
                for u, w_v, w in edges:
                    adj[u].append((w_v, w))
                INF = 10**18
                best_dist = [INF] * n
                best_path: list[list[int] | None] = [None] * n
                best_dist[src] = 0
                best_path[src] = [src]
                pq: list[tuple[int, list[int], int]] = [(0, [src], src)]
                while pq:
                    d, path, u = heapq.heappop(pq)
                    if d > best_dist[u] or path != best_path[u]:
                        continue
                    if u == dst:
                        return d, path
                    for nxt, w in adj[u]:
                        nd = d + w
                        npath = path + [nxt]
                        if nd < best_dist[nxt] or (nd == best_dist[nxt] and (best_path[nxt] is None or npath < best_path[nxt])):
                            best_dist[nxt] = nd
                            best_path[nxt] = npath
                            heapq.heappush(pq, (nd, npath, nxt))
                return None
        """)
        think7 = (
            f"Let's implement `{fn7}(n, edges, src, dst)` for exact lexicographically smallest shortest path.\n"
            f"1. Imports & Graph: `import heapq`. Build adjacency list `adj[u].append((v, w))` for all directed edges `(u, v, w)` (parallel edges naturally handled).\n"
            f"2. Tie-Breaking Invariant: standard parent pointers fail if two equal-cost prefixes merge before diverging differently, OR work cleanly when we track `(best_dist[u], best_path[u])` directly in the heap.\n"
            f"3. Priority Queue State: push `(0, [src], src)`. Python compares tuples element-by-element: smaller distance first, then lexicographically smaller path list on ties! Skip stale entries (`d > best_dist[u] or path != best_path[u]`).\n"
            f"4. Early Termination & Edge Cases: since weights `w >= 0`, the first pop with `u == dst` is guaranteed optimal in both distance and lexicographic path order. If `src == dst`, immediately returns `(0, [src])`. If heap empties, return `None`.\n"
            f"Clean and bug-free — writing solution."
        )
        test7 = textwrap.dedent(f"""\
            def run_tests(sol):
                fn = sol.{fn7}
                p, tot = 0, 3
                edges = [(0,2,2),(2,4,3),(0,1,3),(1,4,2),(0,1,3),(1,3,1),(3,4,1)]
                # 0-2-4 cost 5; 0-1-4 cost 5; 0-1-3-4 cost 5 -> lex smallest is [0, 1, 3, 4]!
                if fn(5, edges, 0, 4) == (5, [0, 1, 3, 4]): p += 1
                if fn(3, [(0,1,4)], 0, 2) is None: p += 1
                if fn(3, [], 1, 1) == (0, [1]): p += 1
                return {{"ok": p == tot, "passed": p, "total": tot, "error": "" if p == tot else "failed"}}
        """)
        tasks.append({
            "task_id": f"tr_dijk_{v:02d}",
            "track": "code_train",
            "family": "train_dijkstra_kpath",
            "lang": "python",
            "prompt": _py_msg(f"""
Implement `{fn7}(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> tuple[int, list[int]] | None` on a directed graph with non-negative integer weights `(u, v, w)`.
Return `(min_distance, lex_smallest_path)` breaking equal-distance ties by lexicographically smallest vertex list (e.g. `[0, 1, 3, 4] < [0, 1, 4] < [0, 2, 4]`), or `None` if unreachable.
"""),
            "oracle_output": f"```python\n{code7}```",
            "sft_assistant": f"<think>\n{think7}\n</think>\n```python\n{code7}```",
            "test_code": test7,
        })

        # 8. Horner polynomial evaluation + Newton-Raphson + synthetic deflation
        fn8 = f"poly_real_roots_v{v}"
        code8 = textwrap.dedent(f"""\
            def {fn8}(coeffs: list[float], guesses: list[float], tol: float = 1e-11) -> list[float]:
                def eval_p_dp(c: list[float], x: float) -> tuple[float, float]:
                    p = c[0]
                    dp = 0.0
                    for a in c[1:]:
                        dp = dp * x + p
                        p = p * x + a
                    return p, dp

                def deflate(c: list[float], r: float) -> list[float]:
                    q = [c[0]]
                    for a in c[1:-1]:
                        q.append(q[-1] * r + a)
                    return q

                cur = [float(c) for c in coeffs]
                roots: list[float] = []
                for g in guesses:
                    if len(cur) <= 1:
                        break
                    x = float(g)
                    for _ in range(100):
                        p, dp = eval_p_dp(cur, x)
                        if abs(p) < tol:
                            break
                        if abs(dp) < 1e-15:
                            x += 1e-5
                            continue
                        nx = x - p / dp
                        if abs(nx - x) < tol:
                            x = nx
                            break
                        x = nx
                    # Polish on original polynomial to avoid deflation drift
                    for _ in range(10):
                        p, dp = eval_p_dp(coeffs, x)
                        if abs(dp) > 1e-15:
                            x -= p / dp
                    roots.append(x)
                    cur = deflate(cur, x)
                return sorted(roots)
        """)
        think8 = (
            f"Let's implement `{fn8}(coeffs, guesses, tol=1e-11)` for accurate real polynomial root-finding.\n"
            f"1. Combined Horner Helper `eval_p_dp(c, x)`: initialize `p = c[0], dp = 0.0`; for each remaining coefficient `a`, update `dp = dp * x + p` BEFORE `p = p * x + a`. Computes both `p(x)` and `p'(x)` accurately in O(d).\n"
            f"2. Synthetic Division `deflate(c, r)`: quotient `q = [c[0]]`, then `q.append(q[-1] * r + a)` for `a in c[1:-1]` (length drops by 1).\n"
            f"3. Newton-Raphson + Original-Polynomial Polishing:\n"
            f"   - On `cur` polynomial, iterate up to 100 Newton steps `x -= p / dp` (perturbing `x += 1e-5` if `|dp| < 1e-15` to escape stationary points), stopping when `|p| < tol` or `|nx - x| < tol`.\n"
            f"   - CRITICAL numerical stability step: polish `x` for 10 Newton steps on the ORIGINAL `coeffs` so accumulated deflation rounding error disappears before recording `x` and deflating `cur`.\n"
            f"4. Return `sorted(roots)`. Ready to emit complete Python code."
        )
        r_shift = 0.25 * (v % 5)
        test8 = textwrap.dedent(f"""\
            def run_tests(sol):
                fn = sol.{fn8}
                p, tot = 0, 2
                # Roots: -2+s, 0.5+s, 3+s
                r1, r2, r3 = -2.0 + {r_shift}, 0.5 + {r_shift}, 3.0 + {r_shift}
                c = [1.0, -(r1+r2+r3), r1*r2 + r2*r3 + r1*r3, -r1*r2*r3]
                got = fn(c, [-1.5, 0.2, 4.0])
                if len(got) == 3 and max(abs(a-b) for a,b in zip(got, sorted([r1,r2,r3]))) < 1e-9: p += 1
                # Linear polynomial
                if abs(fn([2.0, -5.0], [0.0])[0] - 2.5) < 1e-9: p += 1
                return {{"ok": p == tot, "passed": p, "total": tot, "error": "" if p == tot else "failed"}}
        """)
        tasks.append({
            "task_id": f"tr_poly_{v:02d}",
            "track": "code_train",
            "family": "train_poly_newton",
            "lang": "python",
            "prompt": _py_msg(f"""
Implement `{fn8}(coeffs: list[float], guesses: list[float], tol: float = 1e-11) -> list[float]` finding real roots of a polynomial given highest-degree-first coefficients `coeffs` and one initial guess per root.
Use Horner evaluation for `p(x)` and `p'(x)`, Newton-Raphson iteration, synthetic division deflation, and root polishing on the original polynomial. Return roots sorted ascending (accuracy `< 1e-9`).
"""),
            "oracle_output": f"```python\n{code8}```",
            "sft_assistant": f"<think>\n{think8}\n</think>\n```python\n{code8}```",
            "test_code": test8,
        })

        # 9. SQL: 7-day rolling revenue average over sparse calendar dates (recursive date spine!)
        win_days = 3 + (v % 3)  # 3, 4, or 5 day rolling window
        setup9 = f"""
CREATE TABLE sales (day_num INTEGER PRIMARY KEY, rev REAL NOT NULL);
INSERT INTO sales VALUES (1,{100+v*10}.0),(2,200.0),(4,300.0),(6,150.0),(7,250.0);
"""
        ora9 = f"""
WITH RECURSIVE spine(day_num) AS (
    SELECT MIN(day_num) FROM sales
    UNION ALL
    SELECT day_num + 1 FROM spine WHERE day_num < (SELECT MAX(day_num) FROM sales)
),
daily AS (
    SELECT sp.day_num, COALESCE(s.rev, 0.0) AS rev
    FROM spine sp LEFT JOIN sales s ON s.day_num = sp.day_num
)
SELECT day_num,
       ROUND(AVG(rev) OVER (ORDER BY day_num ROWS BETWEEN {win_days - 1} PRECEDING AND CURRENT ROW), 2) AS rolling_avg
FROM daily
ORDER BY day_num ASC
""".strip()
        think9 = (
            f"Let's design the SQLite 3 query for the {win_days}-day trailing rolling average over sparse calendar days.\n"
            f"1. Pitfall Check: `sales` may skip zero-revenue days, so a window `ROWS BETWEEN {win_days - 1} PRECEDING AND CURRENT ROW` directly on `sales` would average across non-contiguous days and give the wrong result!\n"
            f"2. Date Spine CTE: use `WITH RECURSIVE spine(day_num)` anchored at `SELECT MIN(day_num) FROM sales` stepping `day_num + 1` up to `(SELECT MAX(day_num) FROM sales)`.\n"
            f"3. Gap-Fill CTE: `daily` LEFT JOINs `spine sp` to `sales s` on `sp.day_num = s.day_num`, filling missing days with `COALESCE(s.rev, 0.0) AS rev`.\n"
            f"4. Final Window & Output Columns: compute `ROUND(AVG(rev) OVER (ORDER BY day_num ROWS BETWEEN {win_days - 1} PRECEDING AND CURRENT ROW), 2) AS rolling_avg`, selecting exact columns `(day_num, rolling_avg)` ordered by `day_num ASC`.\n"
            f"SQLite syntax & column aliases verified — emitting query."
        )
        tasks.append({
            "task_id": f"tr_sql_roll_{v:02d}",
            "track": "code_train",
            "family": "train_sql_rolling_avg",
            "lang": "sql",
            "prompt": _sql_msg(f"""
Write a SQLite 3 query computing the exact {win_days}-day trailing rolling average revenue across EVERY calendar day from `MIN(day_num)` to `MAX(day_num)` (missing days count as `0.0` revenue!).
Schema: `CREATE TABLE sales (day_num INTEGER PRIMARY KEY, rev REAL NOT NULL);`
Return columns: `day_num`, `rolling_avg` (rounded to 2 decimals), ordered by `day_num ASC`. (For the first fewer than {win_days} days, average over available days from `MIN(day_num)` through `day_num`.)
"""),
            "setup_sql": setup9,
            "oracle_sql": ora9,
            "oracle_output": f"```sql\n{ora9};\n```",
            "sft_assistant": f"<think>\n{think9}\n</think>\n```sql\n{ora9};\n```",
        })

        # 10. SQL: Top-N per department with DENSE_RANK ties + dept share %
        top_n = 2 if (v % 2 == 0) else 1
        setup10 = f"""
CREATE TABLE emp (emp_id INTEGER PRIMARY KEY, dept TEXT NOT NULL, salary REAL NOT NULL);
INSERT INTO emp VALUES (1,'eng',{150+v}.0),(2,'eng',{150+v}.0),(3,'eng',120.0),(4,'eng',90.0),(5,'ops',110.0),(6,'ops',80.0),(7,'ops',80.0);
"""
        ora10 = f"""
WITH ranked AS (
    SELECT emp_id, dept, salary,
           DENSE_RANK() OVER (PARTITION BY dept ORDER BY salary DESC) AS rnk,
           SUM(salary) OVER (PARTITION BY dept) AS dept_total
    FROM emp
)
SELECT dept, emp_id, salary, ROUND(100.0 * salary / dept_total, 2) AS pct_of_dept
FROM ranked
WHERE rnk <= {top_n}
ORDER BY dept ASC, salary DESC, emp_id ASC
""".strip()
        think10 = (
            f"Let's design the SQLite 3 query for top-{top_n} salary tiers per department plus full-department payroll share.\n"
            f"1. Pitfall Check: we MUST compute `dept_total = SUM(salary) OVER (PARTITION BY dept)` BEFORE filtering to `rnk <= {top_n}`; otherwise the denominator would only sum top earners.\n"
            f"2. CTE `ranked`: compute both `DENSE_RANK() OVER (PARTITION BY dept ORDER BY salary DESC) AS rnk` (includes ties in the top {top_n} distinct tiers) and `SUM(salary) OVER (PARTITION BY dept) AS dept_total`.\n"
            f"3. Outer SELECT: filter `WHERE rnk <= {top_n}`, select exact columns `dept, emp_id, salary, ROUND(100.0 * salary / dept_total, 2) AS pct_of_dept`, and order by `dept ASC, salary DESC, emp_id ASC`.\n"
            f"Double-check: zero ambiguous column names, floating-point `100.0 *` avoids integer division. Emitting query."
        )
        tasks.append({
            "task_id": f"tr_sql_topn_{v:02d}",
            "track": "code_train",
            "family": "train_sql_topn_ties",
            "lang": "sql",
            "prompt": _sql_msg(f"""
Write a SQLite 3 query returning employees in the top {top_n} distinct salary tiers per department (using `DENSE_RANK`, including ties), along with each employee's share of their full department payroll.
Schema: `CREATE TABLE emp (emp_id INTEGER PRIMARY KEY, dept TEXT NOT NULL, salary REAL NOT NULL);`
Return columns: `dept`, `emp_id`, `salary`, `pct_of_dept` (`ROUND(100.0 * salary / total_dept_salary, 2)`), ordered by `dept ASC, salary DESC, emp_id ASC`.
"""),
            "setup_sql": setup10,
            "oracle_sql": ora10,
            "oracle_output": f"```sql\n{ora10};\n```",
            "sft_assistant": f"<think>\n{think10}\n</think>\n```sql\n{ora10};\n```",
        })

        # 11. SQL: Consecutive active-day longest streak (gaps & islands)
        setup11 = f"""
CREATE TABLE logins (user_id INTEGER NOT NULL, day_num INTEGER NOT NULL);
INSERT INTO logins VALUES (1,1),(1,2),(1,2),(1,3),(1,5),(1,6),(2,10),(2,11),(2,12),(2,13),(3,{1+v});
"""
        ora11 = """
WITH dedup AS (
    SELECT DISTINCT user_id, day_num FROM logins
),
grp AS (
    SELECT user_id, day_num,
           day_num - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY day_num) AS island_key
    FROM dedup
),
streaks AS (
    SELECT user_id, island_key, COUNT(*) AS streak_len
    FROM grp
    GROUP BY user_id, island_key
)
SELECT user_id, MAX(streak_len) AS longest_streak
FROM streaks
GROUP BY user_id
ORDER BY user_id ASC
""".strip()
        think11 = (
            "Let's design the SQLite 3 gaps-and-islands query for each user's longest consecutive-day login streak.\n"
            "1. Deduplication CTE `dedup`: `SELECT DISTINCT user_id, day_num FROM logins` — critical so multiple logins on the same day never count as extra streak days.\n"
            "2. Island Key CTE `grp`: compute `day_num - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY day_num) AS island_key`. Consecutive integer days increment both `day_num` and `ROW_NUMBER()` by 1, yielding a constant `island_key`.\n"
            "3. Streak Aggregation CTE `streaks`: `GROUP BY user_id, island_key` with `COUNT(*) AS streak_len`.\n"
            "4. Final SELECT: `GROUP BY user_id` taking `MAX(streak_len) AS longest_streak`, ordered by `user_id ASC`.\n"
            "Syntax & column names verified — emitting query."
        )
        tasks.append({
            "task_id": f"tr_sql_streak_{v:02d}",
            "track": "code_train",
            "family": "train_sql_streak_islands",
            "lang": "sql",
            "prompt": _sql_msg("""
Write a SQLite 3 query computing each user's longest consecutive-day login streak (deduplicating multiple logins on the same `day_num`).
Schema: `CREATE TABLE logins (user_id INTEGER NOT NULL, day_num INTEGER NOT NULL);`
Return columns: `user_id`, `longest_streak`, ordered by `user_id ASC`.
"""),
            "setup_sql": setup11,
            "oracle_sql": ora11,
            "oracle_output": f"```sql\n{ora11};\n```",
            "sft_assistant": f"<think>\n{think11}\n</think>\n```sql\n{ora11};\n```",
        })

        # 12. SQL: Peak concurrent room bookings (event sweep-line in pure SQL!)
        setup12 = f"""
CREATE TABLE bookings (booking_id INTEGER PRIMARY KEY, room TEXT NOT NULL, start_min INTEGER NOT NULL, end_min INTEGER NOT NULL);
INSERT INTO bookings VALUES
  (1,'R1',10,50),(2,'R1',20,40),(3,'R1',30,60),(4,'R1',50,80),
  (5,'R2',{10+v},{30+v}),(6,'R2',{30+v},{50+v}),(7,'R2',{15+v},{40+v});
"""
        ora12 = """
WITH evs AS (
    SELECT room, start_min AS t, 1 AS delta FROM bookings
    UNION ALL
    SELECT room, end_min AS t, -1 AS delta FROM bookings
),
swept AS (
    SELECT room, t,
           SUM(delta) OVER (PARTITION BY room ORDER BY t ASC, delta ASC ROWS UNBOUNDED PRECEDING) AS active
    FROM evs
)
SELECT room, MAX(active) AS peak_concurrent
FROM swept
GROUP BY room
ORDER BY room ASC
""".strip()
        think12 = (
            "Let's design the SQLite 3 sweep-line query for peak concurrent half-open `[start_min, end_min)` bookings per room.\n"
            "1. Event Unpivot CTE `evs`: emit `(room, start_min AS t, +1 AS delta)` UNION ALL `(room, end_min AS t, -1 AS delta)`.\n"
            "2. Boundary Tie-Breaking (CRITICAL!): because intervals are half-open, `[10, 50)` ending at 50 and `[50, 80)` starting at 50 do NOT overlap. Therefore at equal `t`, we MUST process `-1` events BEFORE `+1` events using `ORDER BY t ASC, delta ASC`.\n"
            "3. Running Sweep CTE `swept`: `SUM(delta) OVER (PARTITION BY room ORDER BY t ASC, delta ASC ROWS UNBOUNDED PRECEDING) AS active` (explicit `ROWS UNBOUNDED PRECEDING` avoids peer-range grouping at equal `(t, delta)`).\n"
            "4. Final SELECT: `SELECT room, MAX(active) AS peak_concurrent FROM swept GROUP BY room ORDER BY room ASC`.\n"
            "All SQLite 3 window clauses valid and column names exact — emitting query."
        )
        tasks.append({
            "task_id": f"tr_sql_sweep_{v:02d}",
            "track": "code_train",
            "family": "train_sql_overlap_conflicts",
            "lang": "sql",
            "prompt": _sql_msg("""
Write a SQLite 3 query computing the peak number of simultaneously active bookings per `room`, treating booking intervals as half-open `[start_min, end_min)` (so `[10, 50)` and `[50, 80)` do NOT overlap!).
Schema: `CREATE TABLE bookings (booking_id INTEGER PRIMARY KEY, room TEXT NOT NULL, start_min INTEGER NOT NULL, end_min INTEGER NOT NULL);`
Return columns: `room`, `peak_concurrent`, ordered by `room ASC`.
"""),
            "setup_sql": setup12,
            "oracle_sql": ora12,
            "oracle_output": f"```sql\n{ora12};\n```",
            "sft_assistant": f"<think>\n{think12}\n</think>\n```sql\n{ora12};\n```",
        })

    return tasks


# ===========================================================================
# 3. General Concise Reasoning Anchor (Math / Combinatorics / Logic)
# ===========================================================================

def build_math_general_tasks(seed: int = 3030, count: int = 90) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for i in range(count):
        kind = i % 3
        if kind == 0:
            # Modular exponentiation + linear congruence word problem
            a = rng.randint(3, 19)
            e = rng.randint(15, 65)
            m = rng.choice([11, 13, 17, 19, 23, 29])
            b = rng.randint(2, m - 1)
            ans = (pow(a, e, m) + b * e) % m
            phi = m - 1
            e_red = e % phi
            p_val = pow(a, e_red, m)
            think = (
                f"Since {m} is prime and gcd({a}, {m}) = 1, by Fermat's Little Theorem {a}^{phi} ≡ 1 (mod {m}). "
                f"Reduce exponent: {e} = {e // phi}*{phi} + {e_red}, so {a}^{e} ≡ {a}^{e_red} ≡ {p_val} (mod {m}). "
                f"Second term: {b}*{e} = {b * e} ≡ {(b * e) % m} (mod {m}). Sum: ({p_val} + {(b * e) % m}) mod {m} = {ans}."
            )
            q = f"Compute the exact remainder when `({a}^{e} + {b} * {e})` is divided by `{m}`. Show brief reasoning and put the final integer inside `\\boxed{{...}}`."
        elif kind == 1:
            # Combinatorics inclusion-exclusion / committee count
            n_eng = rng.randint(5, 9)
            n_des = rng.randint(4, 7)
            k = rng.randint(4, 6)
            total = math.comb(n_eng + n_des, k)
            no_eng = math.comb(n_des, k) if n_des >= k else 0
            no_des = math.comb(n_eng, k) if n_eng >= k else 0
            ans = total - no_eng - no_des
            think = (
                f"Total ways to pick {k} from {n_eng + n_des} people: C({n_eng + n_des}, {k}) = {total}. "
                f"Subtract all-designer committees: C({n_des}, {k}) = {no_eng}, and all-engineer committees: C({n_eng}, {k}) = {no_des}. "
                f"Valid committees with >=1 of each = {total} - {no_eng} - {no_des} = {ans}."
            )
            q = f"A team has {n_eng} engineers and {n_des} designers. How many distinct {k}-person committees contain at least 1 engineer AND at least 1 designer? Put the final integer inside `\\boxed{{...}}`."
        else:
            # Multi-stage rate / work / compounding system
            p0 = rng.choice([200, 400, 500, 800, 1000])
            r1 = rng.choice([10, 15, 20, 25])
            r2 = rng.choice([10, 20, 25])
            fee = rng.choice([15, 25, 40, 50])
            v1 = p0 * (100 + r1) // 100
            v2 = v1 * (100 - r2) // 100
            ans = v2 - fee
            think = (
                f"Start with {p0}. Increase by {r1}%: {p0} * {100 + r1}/100 = {v1}. "
                f"Decrease by {r2}%: {v1} * {100 - r2}/100 = {v2}. Subtract fixed fee {fee}: {v2} - {fee} = {ans}."
            )
            q = f"An inventory fund starts at ${p0}. It grows by {r1}% in Q1, then drops by {r2}% in Q2, and finally pays a flat ${fee} custody fee. What is the exact final dollar value (integer)? Put the final integer inside `\\boxed{{...}}`."

        final_str = f"The exact answer is $\\boxed{{{ans}}}$."
        tasks.append({
            "task_id": f"tr_math_{i + 1:03d}",
            "track": "math_general",
            "family": "math_general_concise",
            "prompt": [
                {"role": "system", "content": "You are a concise mathematical reasoner. Solve accurately without rambling and put the final integer inside \\boxed{...}."},
                {"role": "user", "content": q},
            ],
            "expected_int": int(ans),
            "oracle_output": final_str,
            "sft_assistant": f"<think>\n{think}\n</think>\n{final_str}",
        })
    return tasks


def verify_math_general(task: dict[str, Any], final_text: str) -> dict[str, Any]:
    import re
    matches = re.findall(r"\\boxed\{(-?\d+)\}", final_text or "")
    if not matches:
        nums = re.findall(r"-?\d+", final_text or "")
        got = int(nums[-1]) if nums else None
    else:
        got = int(matches[-1])
    ok = got == task["expected_int"]
    return {"strict_pass": ok, "reward": 1.0 if ok else 0.0, "error": "" if ok else f"got={got}:exp={task['expected_int']}"}


def export_all_splits(out_dir: Path, seed: int = 2026) -> dict[str, Any]:
    """Generate and save all SFT JSONL + RL prompt JSONL + Eval JSONL splits cleanly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. mamba_lcr train: 45 per family = 135 tasks -> first 90 for SFT, remaining 45 + fresh 45 (seed+500) = 90 for RL!
    lcr_sft_tasks = build_mamba_lcr_train(seed=1001, per_family=30)    # 90 SFT
    lcr_rl_tasks = build_mamba_lcr_train(seed=1501, per_family=30)     # 90 disjoint RL

    # 2. code_train: 12 families x 10 variants = 120 SFT, plus 12 families x 8 variants (seed+500) = 96 disjoint RL!
    code_sft_tasks = build_code_train_tasks(seed=2001, variants_per_family=10)   # 120 SFT
    code_rl_tasks = build_code_train_tasks(seed=2501, variants_per_family=8)     # 96 disjoint RL

    # 3. math_general: 90 SFT + 60 disjoint RL
    math_sft_tasks = build_math_general_tasks(seed=3001, count=90)     # 90 SFT
    math_rl_tasks = build_math_general_tasks(seed=3501, count=60)      # 60 disjoint RL

    # Total SFT = 300 ultra-clean verified concise-<think> examples!
    # Total RL prompts = 246 disjoint verifiable prompts!
    sft_rows = []
    for t in lcr_sft_tasks + code_sft_tasks + math_sft_tasks:
        sft_rows.append({
            "task_id": t["task_id"],
            "track": t["track"],
            "family": t["family"],
            "messages": t["prompt"] + [{"role": "assistant", "content": t["sft_assistant"]}],
        })
    rng.shuffle(sft_rows)

    rl_tasks = lcr_rl_tasks + code_rl_tasks + math_rl_tasks
    rng.shuffle(rl_tasks)

    eval_lcr_48 = build_mamba_lcr_eval_48(seed=9001)

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    _dump(out_dir / "sft_train_300.jsonl", sft_rows)
    _dump(out_dir / "sft_train_300_cal.jsonl", sft_rows)
    _dump(out_dir / "rl_prompts_246.jsonl", rl_tasks)
    _dump(out_dir / "eval_mamba_lcr_48.jsonl", eval_lcr_48)

    meta = {
        "sft_total": len(sft_rows),
        "sft_by_track": {
            "mamba_lcr": len(lcr_sft_tasks),
            "code_train": len(code_sft_tasks),
            "math_general": len(math_sft_tasks),
        },
        "rl_prompts_total": len(rl_tasks),
        "rl_by_track": {
            "mamba_lcr": len(lcr_rl_tasks),
            "code_train": len(code_rl_tasks),
            "math_general": len(math_rl_tasks),
        },
        "eval_mamba_lcr_48": len(eval_lcr_48),
        "eval_systems_code_24_zero_shot": 24,
    }
    (out_dir / "splits_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/ft_nemotron_splits")
    print(json.dumps(export_all_splits(out), indent=2))
