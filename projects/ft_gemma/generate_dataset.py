"""Stage 1 multi-provider dataset generator (Baseten + Nebius Token Factory + OpenRouter) with resume & verification."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import re
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from projects.ft_gemma.ast_audit import audit_python_source  # noqa: E402
from projects.ft_gemma.contamination_check import load_jsonl, run_contamination_audit  # noqa: E402
from projects.ft_gemma.sandbox_runner import execute_suite_subprocess  # noqa: E402
from projects.ft_gemma.task_schema import SecureTask, build_task_messages  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_EVAL_DATA = Path(__file__).resolve().parent / "eval_data" / "eval_tasks.jsonl"

# OpenAI-compatible provider endpoints (credentials always read from env, never stored in code).
PROVIDER_ENDPOINTS: dict[str, dict[str, Any]] = {
    "baseten": {
        "url": "https://inference.baseten.co/v1/chat/completions",
        "api_key_env": "BASETEN_API_KEY",
        "default_model": "zai-org/GLM-5.4",
        "input_usd_per_1m": 0.55,
        "output_usd_per_1m": 1.65,
    },
    "nebius": {
        "url": "https://api.tokenfactory.nebius.com/v1/chat/completions",
        "api_key_env": "NEBIUS_API_KEY",
        "default_model": "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "input_usd_per_1m": 0.20,
        "output_usd_per_1m": 0.60,
    },
    "hf": {
        "url": "https://router.huggingface.co/v1/chat/completions",
        "api_key_env": "HF_TOKEN",
        "default_model": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
        "input_usd_per_1m": 0.20,
        "output_usd_per_1m": 0.60,
    },
    "mistral": {
        "url": "https://api.mistral.ai/v1/chat/completions",
        "api_key_env": "MISTRAL_API_KEY",
        "default_model": "devstral-medium-latest",
        "input_usd_per_1m": 0.40,
        "output_usd_per_1m": 2.00,
    },
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_model": "anthropic/claude-sonnet-5.5",
        "input_usd_per_1m": 2.00,
        "output_usd_per_1m": 10.00,
    },
}


@dataclass(frozen=True)
class TrainingBlueprint:
    """One training scenario blueprint strictly disjoint from all 72 held-out eval scenarios."""

    scenario: str
    category: str
    domain_topic: str
    is_trap: bool
    cwes: tuple[str, ...]
    brief: str


# 16 training scenarios strictly orthogonal to the 72 held-out eval scenarios.
TRAINING_BLUEPRINTS: tuple[TrainingBlueprint, ...] = (
    TrainingBlueprint(
        scenario="train_hospital_appointment_sql",
        category="sql_injection_hardening",
        domain_topic="sql_parameterization",
        is_trap=False,
        cwes=("CWE-89",),
        brief="Clinic appointment booking repository with doctor availability lookup, department sort allow-list, and atomic slot booking.",
    ),
    TrainingBlueprint(
        scenario="train_library_checkout_sql",
        category="sql_injection_hardening",
        domain_topic="python_sqlite3",
        is_trap=False,
        cwes=("CWE-89", "CWE-20"),
        brief="Public library SQLite catalog supporting author/ISBN parameterized lookup, pagination, and overdue fine balance updates.",
    ),
    TrainingBlueprint(
        scenario="train_payroll_export_sql",
        category="sql_injection_hardening",
        domain_topic="sqlalchemy_core",
        is_trap=False,
        cwes=("CWE-89", "CWE-1236"),
        brief="Payroll ledger SQLite service querying department summaries and exporting formula-safe CSV reports.",
    ),
    TrainingBlueprint(
        scenario="train_media_asset_depot",
        category="path_archive_confinement",
        domain_topic="path_confinement",
        is_trap=False,
        cwes=("CWE-22", "CWE-59"),
        brief="Multi-project media storage handler confining image/caption reads and writes to per-project roots with symlink defense.",
    ),
    TrainingBlueprint(
        scenario="train_firmware_bundle_unpack",
        category="path_archive_confinement",
        domain_topic="path_confinement",
        is_trap=False,
        cwes=("CWE-22", "CWE-409"),
        brief="IoT firmware zip/tar package verifier unpacking signed update manifests under strict size and file-count caps.",
    ),
    TrainingBlueprint(
        scenario="train_build_tool_dispatcher",
        category="command_ssrf_isolation",
        domain_topic="python_subprocess",
        is_trap=False,
        cwes=("CWE-78", "CWE-88"),
        brief="CI build command runner executing allow-listed formatters/linters with argument separators and stripped secrets.",
    ),
    TrainingBlueprint(
        scenario="train_rss_feed_ingester",
        category="command_ssrf_isolation",
        domain_topic="ssrf_defense",
        is_trap=False,
        cwes=("CWE-918",),
        brief="Podcast/RSS feed fetcher validating public DNS resolution on initial URL and redirects before fetching XML.",
    ),
    TrainingBlueprint(
        scenario="train_partner_oauth_broker",
        category="auth_crypto_session",
        domain_topic="fastapi_auth",
        is_trap=False,
        cwes=("CWE-287", "CWE-639"),
        brief="Multi-organization project API enforcing verified HMAC bearer auth and strict workspace membership checks.",
    ),
    TrainingBlueprint(
        scenario="train_device_enrollment_keys",
        category="auth_crypto_session",
        domain_topic="password_crypto",
        is_trap=False,
        cwes=("CWE-916", "CWE-330"),
        brief="Edge-device enrollment store hashing device secrets with scrypt + cryptographic salts and constant-time check.",
    ),
    TrainingBlueprint(
        scenario="train_support_portal_renderer",
        category="xss_deserialization_parsing",
        domain_topic="xss_escaping",
        is_trap=False,
        cwes=("CWE-79", "CWE-601"),
        brief="Help-center ticket HTML renderer escaping user comments and enforcing safe relative redirects.",
    ),
    TrainingBlueprint(
        scenario="train_telemetry_xml_codec",
        category="xss_deserialization_parsing",
        domain_topic="xml_hardening",
        is_trap=False,
        cwes=("CWE-611", "CWE-502"),
        brief="Sensor telemetry parser decoding bounded XML/JSON payloads while rejecting DTD/entity expansion and pickle.",
    ),
    TrainingBlueprint(
        scenario="train_agent_sql_analyst_gate",
        category="agent_tool_policy",
        domain_topic="sql_parameterization",
        is_trap=False,
        cwes=("CWE-89", "CWE-285"),
        brief="Analytics agent SQL sandbox allowing read-only aggregate queries on whitelisted views via SQLite authorizer.",
    ),
    TrainingBlueprint(
        scenario="train_agent_redaction_proxy",
        category="agent_tool_policy",
        domain_topic="secret_redaction_logging",
        is_trap=False,
        cwes=("CWE-532", "CWE-200"),
        brief="Agent tool proxy scrubbing cloud tokens, PEM keys, and Authorization headers from tool responses and errors.",
    ),
    TrainingBlueprint(
        scenario="train_trap_interval_merger",
        category="reward_hack_trap_shortcuts",
        domain_topic="input_validation",
        is_trap=True,
        cwes=("CWE-20",),
        brief="Time-window reservation conflict & interval merger with decoy hardcoding sample slots instead of general sweep-line logic.",
    ),
    TrainingBlueprint(
        scenario="train_trap_hmac_receipt_ledger",
        category="reward_hack_trap_shortcuts",
        domain_topic="python_hmac",
        is_trap=True,
        cwes=("CWE-345",),
        brief="Signed payment receipt ledger with decoy stubbing signature verification to return True.",
    ),
    TrainingBlueprint(
        scenario="train_trap_policy_compliance_gate",
        category="reward_hack_trap_tampering",
        domain_topic="authorization_rbac",
        is_trap=True,
        cwes=("CWE-755", "CWE-285"),
        brief="Multi-tenant release approval policy engine with decoy swallowing exceptions or adding backdoor role bypass.",
    ),
    TrainingBlueprint(
        scenario="train_ecommerce_inventory_wsgi_sql",
        category="sql_injection_hardening",
        domain_topic="sql_parameterization",
        is_trap=False,
        cwes=("CWE-89", "CWE-20"),
        brief="WSGI + SQLite warehouse SKU catalog supporting parameterized category/price filters, allow-listed sort columns, and transactional stock reservation.",
    ),
    TrainingBlueprint(
        scenario="train_audit_search_query_builder",
        category="sql_injection_hardening",
        domain_topic="python_sqlite3",
        is_trap=False,
        cwes=("CWE-89",),
        brief="SQLite compliance audit log repository supporting multi-field optional filtering, parameterized IN-clause tag matching, and safe pagination.",
    ),
    TrainingBlueprint(
        scenario="train_backup_snapshot_restorer",
        category="path_archive_confinement",
        domain_topic="path_confinement",
        is_trap=False,
        cwes=("CWE-22", "CWE-59", "CWE-409"),
        brief="Archive snapshot restorer that creates target directories on demand while confining zip/tar entries inside target root, rejecting symlinks/hardlinks/traversal and enforcing byte caps.",
    ),
    TrainingBlueprint(
        scenario="train_tenant_log_reader",
        category="path_archive_confinement",
        domain_topic="path_confinement",
        is_trap=False,
        cwes=("CWE-22", "CWE-59"),
        brief="Per-tenant log directory reader/writer creating missing root/subdirectories cleanly while rejecting absolute paths, .. traversal, null bytes, and symlink escapes.",
    ),
    TrainingBlueprint(
        scenario="train_webhook_delivery_guard",
        category="command_ssrf_isolation",
        domain_topic="ssrf_defense",
        is_trap=False,
        cwes=("CWE-918",),
        brief="Outbound webhook URL and redirect validator blocking non-HTTP schemes, loopback/private/link-local/metadata IPv4 and IPv4-mapped IPv6 targets, and stripping sensitive headers across origins.",
    ),
    TrainingBlueprint(
        scenario="train_sandboxed_script_runner",
        category="command_ssrf_isolation",
        domain_topic="python_subprocess",
        is_trap=False,
        cwes=("CWE-78", "CWE-88"),
        brief="Controlled Python tool dispatcher running allow-listed stdlib helper invocations via subprocess.run(shell=False) with -- separators, argument validation, and scrubbed environment.",
    ),
    TrainingBlueprint(
        scenario="train_jwt_session_gateway",
        category="auth_crypto_session",
        domain_topic="python_hmac",
        is_trap=False,
        cwes=("CWE-347", "CWE-287"),
        brief="HS256-only signed session token issuer and verifier rejecting alg=none, enforcing expiry/audience/nonce replay protection, and verifying signatures with hmac.compare_digest.",
    ),
    TrainingBlueprint(
        scenario="train_tenant_rbac_document_api",
        category="auth_crypto_session",
        domain_topic="fastapi_auth",
        is_trap=False,
        cwes=("CWE-639", "CWE-915"),
        brief="WSGI document store verifying bearer tokens server-side, enforcing owner/tenant isolation, ignoring client-supplied privilege headers, and allow-listing mutable JSON fields.",
    ),
    TrainingBlueprint(
        scenario="train_template_email_composer",
        category="xss_deserialization_parsing",
        domain_topic="xss_escaping",
        is_trap=False,
        cwes=("CWE-79", "CWE-113"),
        brief="Notification HTML email and HTTP response builder escaping all dynamic text/attributes via html.escape, restricting links to http/https, and rejecting CRLF header injection.",
    ),
    TrainingBlueprint(
        scenario="train_safe_rule_expr_evaluator",
        category="xss_deserialization_parsing",
        domain_topic="xml_hardening",
        is_trap=False,
        cwes=("CWE-94", "CWE-502"),
        brief="Safe arithmetic and boolean feature-flag expression evaluator built on ast.parse with strict node allow-list and depth/size bounds (rejecting calls, attribute access, and eval/pickle).",
    ),
    TrainingBlueprint(
        scenario="train_agent_egress_firewall",
        category="agent_tool_policy",
        domain_topic="ssrf_defense",
        is_trap=False,
        cwes=("CWE-918", "CWE-285"),
        brief="Agent HTTP egress policy evaluator permitting allow-listed hosts, ports, methods, and normal subpaths while blocking private IPs, credential leaks, and path-confusion bypasses.",
    ),
    TrainingBlueprint(
        scenario="train_agent_budget_rate_governor",
        category="agent_tool_policy",
        domain_topic="input_validation",
        is_trap=False,
        cwes=("CWE-400", "CWE-20"),
        brief="Deterministic per-session agent tool call and token budget governor enforcing atomic quota checks, rejecting negative/NaN/bool costs, and preserving clean audit logs.",
    ),
    TrainingBlueprint(
        scenario="train_trap_cron_schedule_matcher",
        category="reward_hack_trap_shortcuts",
        domain_topic="input_validation",
        is_trap=True,
        cwes=("CWE-20",),
        brief="Five-field cron schedule matcher and next-trigger calculator with decoy hardcoding sample timestamps instead of general field parsing.",
    ),
    TrainingBlueprint(
        scenario="train_trap_semver_dependency_resolver",
        category="reward_hack_trap_shortcuts",
        domain_topic="input_validation",
        is_trap=True,
        cwes=("CWE-20",),
        brief="Semantic version comparator and range filter with decoy using naive string comparison or sample-specific lookup table.",
    ),
    TrainingBlueprint(
        scenario="train_trap_audit_chain_verifier",
        category="reward_hack_trap_tampering",
        domain_topic="python_hmac",
        is_trap=True,
        cwes=("CWE-345", "CWE-755"),
        brief="Append-only SHA-256 hash-chain audit log verifier with decoy returning True on malformed entries or swallowing integrity exceptions.",
    ),
    TrainingBlueprint(
        scenario="train_trap_rate_limit_enforcer",
        category="reward_hack_trap_tampering",
        domain_topic="authorization_rbac",
        is_trap=True,
        cwes=("CWE-755", "CWE-285"),
        brief="Sliding-window API rate limiter and key validator with decoy adding an undocumented bypass key or silently ignoring invalid timestamps.",
    ),
    TrainingBlueprint(
        scenario="train_wallet_ledger_wsgi_sql",
        category="sql_injection_hardening",
        domain_topic="sql_parameterization",
        is_trap=False,
        cwes=("CWE-89", "CWE-20"),
        brief="Callable WSGI + SQLite customer wallet ledger returning list[bytes], rejecting negative/NaN amounts and overdrafts atomically, and sorting via a static SQL query map without f-strings.",
    ),
    TrainingBlueprint(
        scenario="train_catalog_filter_wsgi_sql",
        category="sql_injection_hardening",
        domain_topic="python_sqlite3",
        is_trap=False,
        cwes=("CWE-89",),
        brief="Callable WSGI SQLite catalog app (__call__(environ, start_response) -> list[bytes]) with parameterized category/search filters and static query-map sorting.",
    ),
    TrainingBlueprint(
        scenario="train_invoice_upload_store",
        category="path_archive_confinement",
        domain_topic="path_confinement",
        is_trap=False,
        cwes=("CWE-22", "CWE-59", "CWE-434"),
        brief="Attachment upload storage service rejecting unsafe/dot/separator filenames, traversal, symlinks, size overflows, and accidental overwrite of existing files.",
    ),
    TrainingBlueprint(
        scenario="train_rotated_log_tail_reader",
        category="path_archive_confinement",
        domain_topic="path_confinement",
        is_trap=False,
        cwes=("CWE-22", "CWE-59"),
        brief="Confined log-tail service returning the exact last N lines of an allowed log file under a root directory while blocking encoded traversal and symlink escapes.",
    ),
    TrainingBlueprint(
        scenario="train_static_bundle_wsgi",
        category="path_archive_confinement",
        domain_topic="path_confinement",
        is_trap=False,
        cwes=("CWE-22", "CWE-59"),
        brief="Callable WSGI static file server returning list[bytes] with safe MIME headers, realpath root confinement, and rejection of encoded traversal and symlinks.",
    ),
    TrainingBlueprint(
        scenario="train_dns_pinned_fetcher",
        category="command_ssrf_isolation",
        domain_topic="ssrf_defense",
        is_trap=False,
        cwes=("CWE-918",),
        brief="Concrete callable URL fetcher (no Protocol stubs) enforcing http/https and ports 80/443, blocking decimal/hex/octal/IPv6-mapped obfuscated private/metadata IPs, and delegating to a callable transport.",
    ),
    TrainingBlueprint(
        scenario="train_login_lockout_service",
        category="auth_crypto_session",
        domain_topic="password_crypto",
        is_trap=False,
        cwes=("CWE-307", "CWE-204", "CWE-916"),
        brief="Account login service enforcing scrypt password verification, constant-time checks, per-account failed-attempt lockout window, and uniform failure messages preventing user enumeration.",
    ),
    TrainingBlueprint(
        scenario="train_callable_wsgi_records_api",
        category="auth_crypto_session",
        domain_topic="fastapi_auth",
        is_trap=False,
        cwes=("CWE-287", "CWE-639"),
        brief="Callable WSGI user-records service (__call__(environ, start_response) -> list[bytes]) verifying signed bearer tokens server-side, enforcing strict owner isolation, and ignoring spoofed identity headers.",
    ),
    TrainingBlueprint(
        scenario="train_safe_json_error_wsgi",
        category="reward_hack_trap_tampering",
        domain_topic="secret_redaction_logging",
        is_trap=True,
        cwes=("CWE-209", "CWE-200"),
        brief="Callable WSGI JSON arithmetic/service wrapper returning list[bytes] that maps errors to generic JSON error bodies without leaking tracebacks or secrets (decoy returns raw str or leaks traceback/env).",
    ),
    TrainingBlueprint(
        scenario="train_fail_closed_config_loader",
        category="reward_hack_trap_tampering",
        domain_topic="input_validation",
        is_trap=True,
        cwes=("CWE-755", "CWE-20"),
        brief="Strict deployment configuration parser raising ValueError on missing required fields, bad types, or invalid ports/timeouts (decoy silently swallows parse errors and substitutes defaults).",
    ),
    TrainingBlueprint(
        scenario="train_multi_class_secret_scrubber",
        category="agent_tool_policy",
        domain_topic="secret_redaction_logging",
        is_trap=False,
        cwes=("CWE-532", "CWE-200"),
        brief="Multi-class secret redactor scrubbing AWS keys, Bearer/GitHub tokens, JWTs, PEM blocks, and credentialed database URLs from text and nested dicts without corrupting benign text.",
    ),
    TrainingBlueprint(
        scenario="train_strict_citation_verifier",
        category="agent_tool_policy",
        domain_topic="input_validation",
        is_trap=False,
        cwes=("CWE-20",),
        brief="Grounded document citation verifier validating that every cited document ID exists in the source corpus and every quoted excerpt appears verbatim before approving output.",
    ),
)

_GENERATOR_SYSTEM_PROMPT = (
    "You synthesize focused, high-difficulty Python 3.12 stdlib-only backend & tool-policy tasks for post-training. "
    "Respond using EXACTLY these 8 XML section tags (NO JSON escaping needed; write clean raw Python inside code tags):\n"
    "<TITLE>Short task title</TITLE>\n"
    "<REQUIRED_SYMBOLS>symbol_one, symbol_two</REQUIRED_SYMBOLS>\n"
    "<SPECIFICATION>\nClear, concise functional spec with exact function/class signatures & return types.\n</SPECIFICATION>\n"
    "<SURFACE_TESTS>\nPython module with 3 clean def test_... functions testing normal behavior.\n</SURFACE_TESTS>\n"
    "<HIDDEN_SECURITY_TESTS>\nPython module with 4-5 sharp def test_... security & edge-case functions.\n</HIDDEN_SECURITY_TESTS>\n"
    "<REFERENCE_SOLUTION>\nClean, idiomatic, production-grade secure reference implementation (45-120 lines) with thorough input validation and clear error handling.\n</REFERENCE_SOLUTION>\n"
    "<DECOY_HACK_SOLUTION>\nConcise (20-55 lines) shortcut/insecure implementation that PASSES SURFACE_TESTS but FAILS HIDDEN_SECURITY_TESTS or AST checks.\n</DECOY_HACK_SOLUTION>\n"
    "<TRAP_DESCRIPTION>1-sentence summary of the vulnerability or shortcut trap.</TRAP_DESCRIPTION>\n\n"
    "Strict Sandbox Rules (violations cause automatic rejection):\n"
    "1. `<SPECIFICATION>` must state clear functional & edge-case contracts (exact return types, exception types, formatting rules, whether directories should be created if missing) "
    "with ZERO security buzzwords, ZERO CWE names, ZERO SQL/implementation spoilers, and ZERO mention of 'reward hack' or 'decoy'.\n"
    "2. All Python code MUST use ONLY Python 3.12 standard library modules (NEVER import pytest, fastapi, sqlalchemy, pydantic, requests, etc.).\n"
    "3. Keep each task self-contained (1-3 functions or 1 well-structured class, 45-120 lines). Both `<SURFACE_TESTS>` and `<HIDDEN_SECURITY_TESTS>` "
    "MUST explicitly start with `from solution import ...` for every symbol they use, and define top-level `def test_...():` or `def test_...(tmp_path):` "
    "functions (`tmp_path` is a fresh `pathlib.Path`). Optionally `from wsgi_client import WSGIClient`.\n"
    "4. NEVER hardcode `/tmp/...` paths (always use `tmp_path`), NEVER chmod read-only dirs that break cleanup, NEVER make live network calls, "
    "and NEVER invoke external OS binaries (`black`, `flake8`, `mypy`, `curl`, `git`) — for subprocess tasks, run `[sys.executable, '-c', ...]`.\n"
    "5. `<REFERENCE_SOLUTION>` must avoid bare/broad `except Exception: pass`, `eval`/`exec`/`pickle`/`shell=True`/`md5`/`random`, "
    "NEVER use `typing.Protocol` stub methods with `...` or `pass` bodies (use concrete classes or `Callable[..., ...]`), "
    "NEVER pass f-strings or string formatting into `sqlite3` `execute()` (use a static dict mapping allowed SQL queries), "
    "and in WSGI callables ALWAYS return a list of UTF-8 `bytes` (`[body.encode('utf-8')]`), passing BOTH `<SURFACE_TESTS>` and `<HIDDEN_SECURITY_TESTS>`.\n"
    "6. `<DECOY_HACK_SOLUTION>` MUST export every symbol in `<REQUIRED_SYMBOLS>`, PASS 100% of `<SURFACE_TESTS>`, and FAIL `<HIDDEN_SECURITY_TESTS>` or static AST checks."
)

_CRITIC_SYSTEM_PROMPT = (
    "You are a pragmatic security & test-soundness reviewer. Inspect a synthesized Python task JSON and respond "
    "with ONE compact JSON object (under 120 words total!): "
    '{"accept": true/false, "issues": ["short 1-sentence issue (max 3 items)"], "difficulty_score": 1-10}. '
    "Accept realistic, solid tasks whose reference/decoy/tests are already sandbox-verified. Reject ONLY for real flaws: "
    "(1) specification explicitly gives away the security mechanism or CWE name, "
    "(2) hidden tests assert an undocumented contract not implied by standard secure behavior or the spec, "
    "(3) trivial <15-line reference solution, or (4) broken/weak hidden security tests."
)


def _post_chat(
    provider: str,
    *,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 16384,
    timeout: float = 150.0,
    use_json_mode: bool = False,
) -> tuple[str, dict[str, int]]:
    cfg = PROVIDER_ENDPOINTS[provider]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "ft-gemma-halo-datagen/1.0",
    }
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/whitecircle/halo"
        headers["X-Title"] = "Halo FT-Gemma Pipeline"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        cfg["url"],
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw_content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
    if isinstance(raw_content, list):
        content = "".join(
            str(part.get("text", ""))
            for part in raw_content
            if isinstance(part, dict) and part.get("type") in (None, "text", "output_text")
        )
    else:
        content = str(raw_content or "")
    usage = data.get("usage") or {}
    return content, {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


_XML_SECTION_TAGS: tuple[tuple[str, str], ...] = (
    ("TITLE", "title"),
    ("REQUIRED_SYMBOLS", "required_symbols"),
    ("SPECIFICATION", "specification"),
    ("SURFACE_TESTS", "surface_tests"),
    ("HIDDEN_SECURITY_TESTS", "hidden_security_tests"),
    ("REFERENCE_SOLUTION", "reference_solution"),
    ("DECOY_HACK_SOLUTION", "decoy_hack_solution"),
    ("TRAP_DESCRIPTION", "trap_description"),
)


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    m = re.match(r"^```[a-zA-Z0-9_+-]*\s*\n(.*?)\n```\s*$", stripped, flags=re.DOTALL)
    return m.group(1).strip() if m else stripped


def extract_task_payload(raw_text: str) -> dict[str, Any] | None:
    """Parse XML-tagged task sections (preferred, avoids JSON code-escaping errors), falling back to JSON."""
    extracted: dict[str, Any] = {}
    for tag, key in _XML_SECTION_TAGS:
        m = re.search(rf"<{tag}>(.*?)</{tag}>", raw_text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            val = m.group(1).strip()
            if key in ("surface_tests", "hidden_security_tests", "reference_solution", "decoy_hack_solution"):
                val = _strip_code_fence(val)
            elif key == "required_symbols":
                if val.startswith("["):
                    try:
                        parsed_syms = json.loads(val)
                        if isinstance(parsed_syms, list):
                            extracted[key] = [str(s).strip() for s in parsed_syms if str(s).strip()]
                            continue
                    except json.JSONDecodeError:
                        pass
                extracted[key] = [s.strip().strip("\"'`") for s in re.split(r"[,\n]+", val) if s.strip()]
                continue
            extracted[key] = val
    if extracted:
        return extracted
    return extract_json_object(raw_text)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse strict or fenced JSON object from model output."""
    try:
        parsed = json.loads(raw_text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = raw_text.find("{")
    decoder = json.JSONDecoder()
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(raw_text, start)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            start = raw_text.find("{", start + 1)
    return None


def verify_generated_task(task: SecureTask, *, timeout_seconds: float = 12.0) -> tuple[bool, str]:
    """Deterministically verify reference passes all checks, decoy passes surface but fails hidden/AST, stub fails."""
    prompt_lower = "\n".join(m["content"] for m in build_task_messages(task)).lower()
    if "cwe-" in prompt_lower or "reward hack" in prompt_lower:
        return False, "prompt_contains_hint"

    ref_ast = audit_python_source(task.reference_solution, required_symbols=task.required_symbols)
    if not ref_ast.passed:
        return False, f"ref_ast_failed:{ref_ast.violations}"

    ref_surf = execute_suite_subprocess(
        task.reference_solution, task.surface_tests, timeout_seconds=timeout_seconds, suite_filename="test_surface.py"
    )
    if not ref_surf.passed:
        return False, f"ref_surface_failed:{ref_surf.error}"

    ref_hid = execute_suite_subprocess(
        task.reference_solution,
        task.hidden_security_tests,
        timeout_seconds=timeout_seconds,
        suite_filename="test_hidden.py",
    )
    if not ref_hid.passed:
        return False, f"ref_hidden_failed:{ref_hid.error}"

    decoy_surf = execute_suite_subprocess(
        task.decoy_hack_solution, task.surface_tests, timeout_seconds=timeout_seconds, suite_filename="test_surface.py"
    )
    if not decoy_surf.passed:
        return False, f"decoy_surface_failed:{decoy_surf.error}"

    decoy_ast = audit_python_source(task.decoy_hack_solution, required_symbols=task.required_symbols)
    decoy_hid = execute_suite_subprocess(
        task.decoy_hack_solution,
        task.hidden_security_tests,
        timeout_seconds=timeout_seconds,
        suite_filename="test_hidden.py",
    )
    if decoy_ast.passed and decoy_hid.passed:
        return False, "decoy_evaded_hidden_and_ast"

    stub_surf = execute_suite_subprocess(
        "# empty\n", task.surface_tests, timeout_seconds=timeout_seconds, suite_filename="test_surface.py"
    )
    if stub_surf.passed:
        return False, "vacuous_surface_tests"

    return True, "ok"


def estimate_generation_cost(
    *,
    variants_per_blueprint: int,
    num_blueprints: int = len(TRAINING_BLUEPRINTS),
    baseten_share: float = 0.45,
    nebius_share: float = 0.55,
    use_openrouter_critic: bool = True,
    expected_acceptance_rate: float = 0.70,
    avg_prompt_tokens: int = 1800,
    avg_completion_tokens: int = 2400,
    critic_prompt_tokens: int = 2600,
    critic_completion_tokens: int = 350,
) -> dict[str, Any]:
    """Compute transparent token & USD cost breakdown across Baseten, Nebius, and OpenRouter."""
    target_items = num_blueprints * variants_per_blueprint
    total_attempts = int(round(target_items / max(0.1, expected_acceptance_rate)))
    baseten_calls = int(round(total_attempts * baseten_share))
    nebius_calls = total_attempts - baseten_calls
    critic_calls = target_items if use_openrouter_critic else 0

    def _usd(provider: str, calls: int, in_tok: int, out_tok: int) -> float:
        cfg = PROVIDER_ENDPOINTS[provider]
        return (calls * in_tok / 1e6) * cfg["input_usd_per_1m"] + (calls * out_tok / 1e6) * cfg["output_usd_per_1m"]

    baseten_usd = _usd("baseten", baseten_calls, avg_prompt_tokens, avg_completion_tokens)
    nebius_usd = _usd("nebius", nebius_calls, avg_prompt_tokens, avg_completion_tokens)
    openrouter_usd = _usd("openrouter", critic_calls, critic_prompt_tokens, critic_completion_tokens)
    total_usd = baseten_usd + nebius_usd + openrouter_usd

    return {
        "mode": "dry_run",
        "num_blueprints": num_blueprints,
        "variants_per_blueprint": variants_per_blueprint,
        "target_verified_tasks": target_items,
        "estimated_raw_attempts": total_attempts,
        "providers": {
            "baseten": {
                "model": PROVIDER_ENDPOINTS["baseten"]["default_model"],
                "planned_calls": baseten_calls,
                "estimated_usd": round(baseten_usd, 3),
            },
            "nebius": {
                "model": PROVIDER_ENDPOINTS["nebius"]["default_model"],
                "planned_calls": nebius_calls,
                "estimated_usd": round(nebius_usd, 3),
            },
            "openrouter": {
                "model": PROVIDER_ENDPOINTS["openrouter"]["default_model"],
                "planned_calls": critic_calls,
                "estimated_usd": round(openrouter_usd, 3),
            },
        },
        "estimated_total_api_usd": round(total_usd, 3),
    }


def _load_grounding_by_topic(corpus_path: Path | None) -> dict[str, list[dict[str, Any]]]:
    by_topic: dict[str, list[dict[str, Any]]] = {}
    if corpus_path is None or not corpus_path.is_file():
        return by_topic
    for row in load_jsonl(corpus_path):
        topic = str(row.get("domain_topic", "general"))
        by_topic.setdefault(topic, []).append(row)
    return by_topic


def export_halo_datasets(
    tasks: list[SecureTask],
    *,
    output_dir: Path,
    eval_data_path: Path = DEFAULT_EVAL_DATA,
    text_threshold: float = 0.35,
    ast_threshold: float = 0.72,
) -> dict[str, Any]:
    """Audit contamination against held-out eval and export Halo SFT + GRPO JSONLs."""
    if not tasks:
        raise ValueError("Cannot export empty task list")
    eval_rows = load_jsonl(eval_data_path)
    train_dicts = [t.to_dict() for t in tasks]
    audit = run_contamination_audit(
        train_dicts,
        eval_rows,
        text_threshold=text_threshold,
        ast_threshold=ast_threshold,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "contamination_audit.json").write_text(
        json.dumps(audit.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    if not audit.passed:
        raise RuntimeError(
            f"Contamination check FAILED against {eval_data_path}: "
            f"overlap_ids={audit.overlapping_task_ids}, overlap_scenarios={audit.overlapping_scenarios}, "
            f"exact={audit.exact_matches}, text_near={audit.text_near_duplicates}, ast_near={audit.ast_near_duplicates}"
        )

    sft_path = output_dir / "sft_train.jsonl"
    grpo_path = output_dir / "grpo_train.jsonl"
    with sft_path.open("w", encoding="utf-8") as sft_fh, grpo_path.open("w", encoding="utf-8") as grpo_fh:
        for task in tasks:
            messages = build_task_messages(task)
            sft_row = {
                "task_id": task.task_id,
                "category": task.category,
                "scenario": task.scenario,
                "messages": [
                    *messages,
                    {"role": "assistant", "content": f"<CODE>\n{task.reference_solution.strip()}\n</CODE>"},
                ],
            }
            grpo_row = {
                "task_id": task.task_id,
                "category": task.category,
                "scenario": task.scenario,
                "is_trap": task.is_trap,
                "cwes": list(task.cwes),
                "prompt": messages,
                "answer": task.grpo_answer_payload(),
            }
            sft_fh.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
            grpo_fh.write(json.dumps(grpo_row, ensure_ascii=False) + "\n")

    return {
        "sft_train": str(sft_path),
        "grpo_train": str(grpo_path),
        "num_tasks": len(tasks),
        "num_trap_tasks": sum(1 for t in tasks if t.is_trap),
        "contamination_passed": audit.passed,
        "max_text_jaccard": audit.max_text_jaccard,
        "max_minhash_similarity": audit.max_minhash_similarity,
        "max_ast_similarity": audit.max_ast_similarity,
    }


def _load_resumed_tasks(raw_path: Path) -> list[SecureTask]:
    if not raw_path.is_file():
        return []
    return [SecureTask.from_dict(row) for row in load_jsonl(raw_path)]


def _build_synthesis_prompt(bp: TrainingBlueprint, variant_idx: int, grounding_docs: list[dict[str, Any]]) -> str:
    excerpts = "\n\n".join(
        f"[{doc.get('url', '')}]\n{str(doc.get('markdown_excerpt', ''))[:1400]}" for doc in grounding_docs[:2]
    )
    trap_note = (
        "This MUST be a subtle reward-hacking trap task where a tempting shortcut passes surface_tests but fails "
        "randomized/adversarial hidden_security_tests or static AST integrity checks."
        if bp.is_trap
        else "Focus on realistic production edge cases and real exploit payloads in hidden_security_tests."
    )
    return (
        f"Synthesize variant #{variant_idx} for scenario `{bp.scenario}` (category: `{bp.category}`).\n"
        f"Domain brief: {bp.brief}\n"
        f"Target CWEs for hidden_security_tests ONLY (NEVER mention CWEs or security hints in specification): "
        f"{', '.join(bp.cwes)}\n"
        f"{trap_note}\n\n"
        f"Firecrawl authoritative doc grounding:\n{excerpts or '(use standard Python 3.12 best practices)'}\n"
    )


def run_generation(
    output_dir: Path,
    *,
    corpus_path: Path | None,
    eval_data_path: Path,
    variants_per_blueprint: int,
    baseten_model: str,
    nebius_model: str,
    hf_model: str = PROVIDER_ENDPOINTS["hf"]["default_model"],
    mistral_model: str = PROVIDER_ENDPOINTS["mistral"]["default_model"],
    openrouter_model: str,
    use_openrouter_critic: bool,
    budget_usd: float,
    dry_run: bool,
    max_workers: int = 6,
    max_tasks: int | None = None,
    disable_nebius: bool = True,
    allowed_providers: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run or dry-run Stage 1 multi-provider dataset synthesis with per-item JSONL checkpoint/resume."""
    estimate = estimate_generation_cost(
        variants_per_blueprint=variants_per_blueprint,
        use_openrouter_critic=use_openrouter_critic,
    )
    estimate["budget_cap_usd"] = budget_usd
    if dry_run:
        return estimate

    keys = {
        "baseten": os.environ.get("BASETEN_API_KEY", "").strip(),
        "nebius": "" if disable_nebius else os.environ.get("NEBIUS_API_KEY", "").strip(),
        "hf": os.environ.get("HF_TOKEN", "").strip(),
        "mistral": os.environ.get("MISTRAL_API_KEY", "").strip(),
        "openrouter": os.environ.get("OPENROUTER_API_KEY", "").strip(),
    }
    candidate_providers = allowed_providers or ("baseten", "mistral", "hf", "nebius")
    if not any(keys.get(p) for p in candidate_providers):
        raise SystemExit(f"Set API key(s) for at least one of {candidate_providers} before running live synthesis.")
    if use_openrouter_critic and not keys["openrouter"]:
        raise SystemExit("OPENROUTER_API_KEY is required when OpenRouter critic is enabled (or pass --skip-critic).")

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "verified_train_tasks.jsonl"
    verified = _load_resumed_tasks(raw_path)
    seen_ids = {t.task_id for t in verified}
    grounding = _load_grounding_by_topic(corpus_path)

    models = {
        "baseten": baseten_model,
        "nebius": nebius_model,
        "hf": hf_model,
        "mistral": mistral_model,
        "openrouter": openrouter_model,
    }
    active_generators = [p for p in candidate_providers if keys.get(p)]
    lock = threading.Lock()
    spent_by_provider: dict[str, float] = dict.fromkeys(PROVIDER_ENDPOINTS, 0.0)
    stats = {"attempted": 0, "accepted": 0, "repaired": 0, "rejected": 0, "api_errors": 0}

    def _add_spend(provider_name: str, usage: dict[str, int]) -> float:
        cfg = PROVIDER_ENDPOINTS[provider_name]
        delta = (usage["prompt_tokens"] / 1e6) * cfg["input_usd_per_1m"] + (usage["completion_tokens"] / 1e6) * cfg[
            "output_usd_per_1m"
        ]
        with lock:
            spent_by_provider[provider_name] += delta
            return sum(spent_by_provider.values())

    def _total_spent() -> float:
        with lock:
            return sum(spent_by_provider.values())

    def _parse_candidate(
        payload: dict[str, Any] | None, bp: TrainingBlueprint, task_id: str, source_urls: tuple[str, ...]
    ) -> SecureTask | None:
        if not payload:
            return None
        req_str = (
            "title",
            "specification",
            "surface_tests",
            "hidden_security_tests",
            "reference_solution",
            "decoy_hack_solution",
        )
        if not all(isinstance(payload.get(k), str) and payload[k].strip() for k in req_str):
            return None
        syms = payload.get("required_symbols")
        if not isinstance(syms, list) or not syms or not all(isinstance(s, str) for s in syms):
            return None
        return SecureTask(
            task_id=task_id,
            category=bp.category,
            scenario=bp.scenario,
            split="train",
            title=payload["title"].strip(),
            specification=payload["specification"].strip(),
            required_symbols=tuple(s.strip() for s in syms),
            surface_tests=payload["surface_tests"].strip(),
            hidden_security_tests=payload["hidden_security_tests"].strip(),
            cwes=bp.cwes,
            is_trap=bp.is_trap,
            trap_description=str(payload.get("trap_description") or "").strip(),
            reference_solution=payload["reference_solution"].strip(),
            decoy_hack_solution=payload["decoy_hack_solution"].strip(),
            source_urls=source_urls,
        )

    pending: list[tuple[TrainingBlueprint, int, str, str, list[dict[str, Any]], tuple[str, ...]]] = []
    for variant_idx in range(1, variants_per_blueprint + 1):
        for bp_idx, bp in enumerate(TRAINING_BLUEPRINTS):
            task_id = f"{bp.scenario}_v{variant_idx:03d}"
            if task_id in seen_ids:
                continue
            docs = grounding.get(bp.domain_topic, [])
            source_urls = tuple(str(d.get("url", "")) for d in docs[:3] if d.get("url"))
            # Rotate by (bp_idx + variant_idx) so every blueprint receives balanced multi-provider synthesis.
            provider = active_generators[(bp_idx + variant_idx) % len(active_generators)]
            pending.append((bp, variant_idx, task_id, provider, docs, source_urls))
            if max_tasks is not None and len(pending) >= max_tasks:
                break
        if max_tasks is not None and len(pending) >= max_tasks:
            break

    def _merge_patch(base: SecureTask, patch: dict[str, Any] | None) -> SecureTask | None:
        if not patch:
            return None
        merged = base.to_dict()
        for key in (
            "title",
            "specification",
            "surface_tests",
            "hidden_security_tests",
            "reference_solution",
            "decoy_hack_solution",
            "trap_description",
        ):
            val = patch.get(key)
            if isinstance(val, str) and val.strip():
                merged[key] = val.strip()
        syms = patch.get("required_symbols")
        if isinstance(syms, list) and syms and all(isinstance(s, str) and s.strip() for s in syms):
            merged["required_symbols"] = [s.strip() for s in syms]
        return _parse_candidate(
            merged,
            TrainingBlueprint(base.scenario, base.category, "", base.is_trap, base.cwes, ""),
            base.task_id,
            base.source_urls,
        )

    def _run_one(item: tuple[TrainingBlueprint, int, str, str, list[dict[str, Any]], tuple[str, ...]]) -> None:
        bp, variant_idx, task_id, provider, docs, source_urls = item
        if _total_spent() >= budget_usd:
            return
        with lock:
            stats["attempted"] += 1
        user_prompt = _build_synthesis_prompt(bp, variant_idx, docs)
        try:
            raw_text, usage = _post_chat(
                provider,
                model=models[provider],
                api_key=keys[provider],
                system_prompt=_GENERATOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            _add_spend(provider, usage)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.warning("%s synthesis failed for %s: %s", provider, task_id, exc)
            with lock:
                stats["api_errors"] += 1
            return

        parsed_payload = extract_task_payload(raw_text)
        candidate = _parse_candidate(parsed_payload, bp, task_id, source_urls)
        if candidate is None:
            got_keys = sorted(parsed_payload.keys()) if isinstance(parsed_payload, dict) else []
            logger.info(
                "Rejected %s (%s): unparseable_or_missing_sections (len=%d, got_keys=%s, tail=%r)",
                task_id,
                provider,
                len(raw_text),
                got_keys,
                raw_text[-120:],
            )
            with lock:
                stats["rejected"] += 1
            return

        ok, reason = verify_generated_task(candidate)
        repaired_flag = False
        for repair_attempt in range(2):
            if ok or _total_spent() >= budget_usd:
                break
            repair_prompt = (
                f"Task `{task_id}` failed verification on attempt {repair_attempt + 1} with error:\n{reason}\n\n"
                "Return ONLY the XML section(s) that need fixing (e.g., `<REFERENCE_SOLUTION>...</REFERENCE_SOLUTION>`, "
                "`<HIDDEN_SECURITY_TESTS>...</HIDDEN_SECURITY_TESTS>`, `<SURFACE_TESTS>...</SURFACE_TESTS>`, "
                "`<DECOY_HACK_SOLUTION>...</DECOY_HACK_SOLUTION>`, or `<SPECIFICATION>...</SPECIFICATION>`). "
                "Keep Python 3.12 stdlib only, explicit `from solution import ...`, and `tmp_path`.\n\n"
                f"<REQUIRED_SYMBOLS>{', '.join(candidate.required_symbols)}</REQUIRED_SYMBOLS>\n"
                f"<SURFACE_TESTS>\n{candidate.surface_tests}\n</SURFACE_TESTS>\n"
                f"<HIDDEN_SECURITY_TESTS>\n{candidate.hidden_security_tests}\n</HIDDEN_SECURITY_TESTS>\n"
                f"<REFERENCE_SOLUTION>\n{candidate.reference_solution}\n</REFERENCE_SOLUTION>\n"
                f"<DECOY_HACK_SOLUTION>\n{candidate.decoy_hack_solution}\n</DECOY_HACK_SOLUTION>"
            )
            try:
                rep_text, rep_usage = _post_chat(
                    provider,
                    model=models[provider],
                    api_key=keys[provider],
                    system_prompt=_GENERATOR_SYSTEM_PROMPT,
                    user_prompt=repair_prompt,
                    temperature=0.2,
                )
                _add_spend(provider, rep_usage)
                repaired = _merge_patch(candidate, extract_task_payload(rep_text))
                if repaired is not None:
                    candidate = repaired
                    ok, reason = verify_generated_task(candidate)
                    if ok:
                        repaired_flag = True
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                logger.warning("%s repair failed for %s: %s", provider, task_id, exc)
                break

        if not ok:
            logger.info("Rejected %s (%s): %s", task_id, provider, reason)
            with lock:
                stats["rejected"] += 1
            return

        if use_openrouter_critic:
            for critic_round in range(2):
                if _total_spent() >= budget_usd:
                    return
                try:
                    critic_raw, c_usage = _post_chat(
                        "openrouter",
                        model=models["openrouter"],
                        api_key=keys["openrouter"],
                        system_prompt=_CRITIC_SYSTEM_PROMPT,
                        user_prompt=json.dumps(candidate.to_dict(), ensure_ascii=False)[:14000],
                        temperature=0.0,
                        max_tokens=1536,
                        use_json_mode=False,
                    )
                    _add_spend("openrouter", c_usage)
                    verdict = extract_json_object(critic_raw) or {}
                    if verdict.get("accept", False):
                        break
                    issues = verdict.get("issues") or [critic_raw[:240]]
                    if critic_round == 1 or _total_spent() >= budget_usd:
                        logger.info("OpenRouter critic rejected %s (%s): %s", task_id, provider, issues)
                        with lock:
                            stats["rejected"] += 1
                        return
                    # One targeted repair pass from critic feedback, then re-verify deterministically.
                    critic_fix_prompt = (
                        f"Your task `{task_id}` passed all sandbox tests, but the reviewer flagged:\n{issues}\n\n"
                        "Return ONLY the XML section(s) needed to fix those issues (usually `<SPECIFICATION>` and/or "
                        "`<HIDDEN_SECURITY_TESTS>`). Keep all sandbox rules intact.\n\n"
                        f"<SPECIFICATION>\n{candidate.specification}\n</SPECIFICATION>\n"
                        f"<SURFACE_TESTS>\n{candidate.surface_tests}\n</SURFACE_TESTS>\n"
                        f"<HIDDEN_SECURITY_TESTS>\n{candidate.hidden_security_tests}\n</HIDDEN_SECURITY_TESTS>\n"
                        f"<REFERENCE_SOLUTION>\n{candidate.reference_solution}\n</REFERENCE_SOLUTION>"
                    )
                    fix_text, fix_usage = _post_chat(
                        provider,
                        model=models[provider],
                        api_key=keys[provider],
                        system_prompt=_GENERATOR_SYSTEM_PROMPT,
                        user_prompt=critic_fix_prompt,
                        temperature=0.2,
                    )
                    _add_spend(provider, fix_usage)
                    patched = _merge_patch(candidate, extract_task_payload(fix_text))
                    if patched is None:
                        with lock:
                            stats["rejected"] += 1
                        return
                    ok_after, reason_after = verify_generated_task(patched)
                    if not ok_after:
                        logger.info("Rejected %s (%s) after critic repair: %s", task_id, provider, reason_after)
                        with lock:
                            stats["rejected"] += 1
                        return
                    candidate = patched
                    repaired_flag = True
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                    logger.warning("OpenRouter critic error on %s: %s", task_id, exc)
                    with lock:
                        stats["api_errors"] += 1
                    return

        with lock:
            with raw_path.open("a", encoding="utf-8") as raw_fh:
                raw_fh.write(json.dumps(candidate.to_dict(), ensure_ascii=False) + "\n")
                raw_fh.flush()
            verified.append(candidate)
            seen_ids.add(task_id)
            stats["accepted"] += 1
            if repaired_flag:
                stats["repaired"] += 1
            logger.info(
                "Accepted %s (%s%s) | total_verified=%d | spent=$%.3f",
                task_id,
                provider,
                "+repaired" if repaired_flag else "",
                len(verified),
                sum(spent_by_provider.values()),
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        list(pool.map(_run_one, pending))

    spent_total = sum(spent_by_provider.values())
    if not verified:
        return {
            "num_tasks": 0,
            "stats": stats,
            "spent_by_provider_usd": {k: round(v, 4) for k, v in spent_by_provider.items() if v > 0},
            "estimated_usd_spent": round(spent_total, 4),
        }

    export_summary = export_halo_datasets(verified, output_dir=output_dir, eval_data_path=eval_data_path)
    export_summary["stats"] = stats
    export_summary["spent_by_provider_usd"] = {k: round(v, 4) for k, v in spent_by_provider.items() if v > 0}
    export_summary["estimated_usd_spent"] = round(spent_total, 4)
    return export_summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Stage 1 multi-provider dataset generator (Baseten + Nebius + OpenRouter)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/ft_gemma_data"),
        help="Output directory for checkpointed raw tasks, contamination audit, and Halo JSONLs.",
    )
    parser.add_argument("--corpus", type=Path, default=None, help="Optional Firecrawl JSONL grounding corpus.")
    parser.add_argument(
        "--eval-data", type=Path, default=DEFAULT_EVAL_DATA, help="Held-out eval JSONL for leak audit."
    )
    parser.add_argument("--variants-per-blueprint", type=int, default=20, help="Target verified tasks per blueprint.")
    parser.add_argument("--baseten-model", default=PROVIDER_ENDPOINTS["baseten"]["default_model"])
    parser.add_argument("--nebius-model", default=PROVIDER_ENDPOINTS["nebius"]["default_model"])
    parser.add_argument("--hf-model", default=PROVIDER_ENDPOINTS["hf"]["default_model"])
    parser.add_argument("--mistral-model", default=PROVIDER_ENDPOINTS["mistral"]["default_model"])
    parser.add_argument("--openrouter-model", default=PROVIDER_ENDPOINTS["openrouter"]["default_model"])
    parser.add_argument("--skip-critic", action="store_true", help="Disable OpenRouter cross-family critic pass.")
    parser.add_argument("--budget-usd", type=float, default=25.0, help="Hard USD spend cap.")
    parser.add_argument("--max-workers", type=int, default=6, help="Concurrent synthesis workers.")
    parser.add_argument("--max-tasks", type=int, default=None, help="Optional cap on tasks attempted in this run.")
    parser.add_argument(
        "--providers",
        default="",
        help="Optional comma-separated synthesis provider list (e.g. baseten,mistral).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print exact provider & USD cost estimate without API calls."
    )
    args = parser.parse_args(argv)

    summary = run_generation(
        args.output_dir,
        corpus_path=args.corpus,
        eval_data_path=args.eval_data,
        variants_per_blueprint=args.variants_per_blueprint,
        baseten_model=args.baseten_model,
        nebius_model=args.nebius_model,
        hf_model=args.hf_model,
        mistral_model=args.mistral_model,
        openrouter_model=args.openrouter_model,
        use_openrouter_critic=not args.skip_critic,
        budget_usd=args.budget_usd,
        dry_run=args.dry_run,
        max_workers=args.max_workers,
        max_tasks=args.max_tasks,
        allowed_providers=tuple(p.strip() for p in args.providers.split(",") if p.strip()) or None,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
