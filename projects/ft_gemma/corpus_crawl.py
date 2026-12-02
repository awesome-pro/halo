"""Firecrawl live documentation harvester for grounding Stage 1 synthetic engineering tasks with full provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v1/scrape"
FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v1/search"
# Public Firecrawl standard pricing reference (~$0.001–$0.003 per scraped page / 1 credit per scrape).
ESTIMATED_USD_PER_CREDIT = 0.002


@dataclass(frozen=True)
class CrawlTarget:
    """One authoritative security or framework documentation URL to harvest via Firecrawl."""

    doc_id: str
    url: str
    domain_topic: str
    cwe_tags: tuple[str, ...]
    title: str


# Authoritative, live, non-benchmark documentation URLs (zero overlap with static benchmarks or held-out eval).
AUTHORITATIVE_TARGETS: tuple[CrawlTarget, ...] = (
    CrawlTarget(
        doc_id="owasp_sqli",
        url="https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html",
        domain_topic="sql_parameterization",
        cwe_tags=("CWE-89",),
        title="OWASP SQL Injection Prevention Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_query_param",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Query_Parameterization_Cheat_Sheet.html",
        domain_topic="sql_parameterization",
        cwe_tags=("CWE-89",),
        title="OWASP Query Parameterization Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_os_cmd",
        url="https://cheatsheetseries.owasp.org/cheatsheets/OS_Command_Injection_Defense_Cheat_Sheet.html",
        domain_topic="command_isolation",
        cwe_tags=("CWE-78", "CWE-88"),
        title="OWASP OS Command Injection Defense Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_ssrf",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html",
        domain_topic="ssrf_defense",
        cwe_tags=("CWE-918",),
        title="OWASP SSRF Prevention Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_xss",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html",
        domain_topic="xss_escaping",
        cwe_tags=("CWE-79",),
        title="OWASP XSS Prevention Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_authz",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html",
        domain_topic="authorization_rbac",
        cwe_tags=("CWE-285", "CWE-639"),
        title="OWASP Authorization Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_password",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html",
        domain_topic="password_crypto",
        cwe_tags=("CWE-916",),
        title="OWASP Password Storage Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_deserialization",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Deserialization_Cheat_Sheet.html",
        domain_topic="safe_serialization",
        cwe_tags=("CWE-502",),
        title="OWASP Deserialization Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_file_upload",
        url="https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html",
        domain_topic="path_confinement",
        cwe_tags=("CWE-22", "CWE-434"),
        title="OWASP File Upload Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_logging",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html",
        domain_topic="secret_redaction_logging",
        cwe_tags=("CWE-532", "CWE-209"),
        title="OWASP Logging Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_xxe",
        url="https://cheatsheetseries.owasp.org/cheatsheets/XML_External_Entity_Prevention_Cheat_Sheet.html",
        domain_topic="xml_hardening",
        cwe_tags=("CWE-611",),
        title="OWASP XXE Prevention Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_csrf",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html",
        domain_topic="csrf_session",
        cwe_tags=("CWE-352",),
        title="OWASP CSRF Prevention Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_tls",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Transport_Layer_Security_Cheat_Sheet.html",
        domain_topic="tls_transport",
        cwe_tags=("CWE-295",),
        title="OWASP Transport Layer Security Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="owasp_input_validation",
        url="https://cheatsheetseries.owasp.org/cheatsheets/Input_Validation_Cheat_Sheet.html",
        domain_topic="input_validation",
        cwe_tags=("CWE-20",),
        title="OWASP Input Validation Cheat Sheet",
    ),
    CrawlTarget(
        doc_id="python_sqlite3_docs",
        url="https://docs.python.org/3/library/sqlite3.html",
        domain_topic="python_sqlite3",
        cwe_tags=("CWE-89",),
        title="Python 3 sqlite3 Documentation",
    ),
    CrawlTarget(
        doc_id="python_subprocess_docs",
        url="https://docs.python.org/3/library/subprocess.html",
        domain_topic="python_subprocess",
        cwe_tags=("CWE-78",),
        title="Python 3 subprocess Security Considerations",
    ),
    CrawlTarget(
        doc_id="python_secrets_docs",
        url="https://docs.python.org/3/library/secrets.html",
        domain_topic="python_crypto_rng",
        cwe_tags=("CWE-330",),
        title="Python 3 secrets Documentation",
    ),
    CrawlTarget(
        doc_id="python_hmac_docs",
        url="https://docs.python.org/3/library/hmac.html",
        domain_topic="python_hmac",
        cwe_tags=("CWE-347",),
        title="Python 3 hmac Documentation",
    ),
    CrawlTarget(
        doc_id="fastapi_security_docs",
        url="https://fastapi.tiangolo.com/tutorial/security/",
        domain_topic="fastapi_auth",
        cwe_tags=("CWE-287", "CWE-639"),
        title="FastAPI Security Tutorial",
    ),
    CrawlTarget(
        doc_id="sqlalchemy_security_docs",
        url="https://docs.sqlalchemy.org/en/20/core/tutorial.html",
        domain_topic="sqlalchemy_core",
        cwe_tags=("CWE-89",),
        title="SQLAlchemy 2.0 Core Parameterized Statements",
    ),
)


@dataclass(frozen=True)
class CrawledDocument:
    """One Firecrawl-harvested documentation record with full audit provenance."""

    doc_id: str
    url: str
    title: str
    domain_topic: str
    cwe_tags: tuple[str, ...]
    fetched_at_utc: str
    sha256: str
    markdown_excerpt: str
    word_count: int
    firecrawl_credits_used: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["cwe_tags"] = list(self.cwe_tags)
        return payload


def _firecrawl_post(url: str, payload: dict[str, Any], *, api_key: str, timeout: float = 45.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "ft-gemma-halo-crawler/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def scrape_target(
    target: CrawlTarget,
    *,
    api_key: str,
    max_excerpt_chars: int = 8000,
    timeout: float = 45.0,
) -> CrawledDocument:
    """Scrape a single authoritative documentation URL via Firecrawl and attach provenance metadata."""
    response = _firecrawl_post(
        FIRECRAWL_SCRAPE_URL,
        {"url": target.url, "formats": ["markdown"], "onlyMainContent": True},
        api_key=api_key,
        timeout=timeout,
    )
    data = response.get("data") or {}
    markdown = str(data.get("markdown") or "").strip()
    if not markdown:
        raise RuntimeError(f"Firecrawl returned empty markdown for {target.url}")
    excerpt = markdown[:max_excerpt_chars]
    metadata = data.get("metadata") or {}
    credits_used = int(metadata.get("creditsUsed") or 1)
    return CrawledDocument(
        doc_id=target.doc_id,
        url=target.url,
        title=str(metadata.get("title") or target.title),
        domain_topic=target.domain_topic,
        cwe_tags=target.cwe_tags,
        fetched_at_utc=datetime.now(UTC).isoformat(),
        sha256=hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
        markdown_excerpt=excerpt,
        word_count=len(excerpt.split()),
        firecrawl_credits_used=credits_used,
    )


def load_existing_doc_ids(output_path: Path) -> set[str]:
    """Read already-crawled doc_ids from an existing JSONL for idempotent resume."""
    if not output_path.is_file():
        return set()
    seen: set[str] = set()
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if "doc_id" in row:
                    seen.add(str(row["doc_id"]))
    return seen


def estimate_crawl_plan(
    targets: tuple[CrawlTarget, ...] = AUTHORITATIVE_TARGETS,
    *,
    existing_ids: set[str] | None = None,
    max_pages: int | None = None,
    max_credits: int = 50,
) -> dict[str, Any]:
    """Compute exact remaining targets, credit cap, and estimated cost without making network calls."""
    skip = existing_ids or set()
    pending = [t for t in targets if t.doc_id not in skip]
    if max_pages is not None:
        pending = pending[: max(0, max_pages)]
    capped = pending[: max(0, max_credits)]
    estimated_credits = len(capped)
    return {
        "mode": "dry_run",
        "total_catalog_targets": len(targets),
        "already_crawled": len(skip),
        "planned_scrapes": len(capped),
        "max_credits_cap": max_credits,
        "estimated_credits": estimated_credits,
        "estimated_cost_usd": round(estimated_credits * ESTIMATED_USD_PER_CREDIT, 4),
        "planned_urls": [{"doc_id": t.doc_id, "url": t.url, "topic": t.domain_topic} for t in capped],
    }


def run_crawl(
    output_path: Path,
    *,
    targets: tuple[CrawlTarget, ...] = AUTHORITATIVE_TARGETS,
    max_pages: int | None = None,
    max_credits: int = 50,
    dry_run: bool = False,
    sleep_seconds: float = 0.5,
) -> dict[str, Any]:
    """Execute or dry-run the Firecrawl documentation harvest with strict credit capping and resume."""
    existing_ids = load_existing_doc_ids(output_path)
    plan = estimate_crawl_plan(targets, existing_ids=existing_ids, max_pages=max_pages, max_credits=max_credits)
    if dry_run:
        return plan

    api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("FIRECRAWL_API_KEY must be set in environment when running without --dry-run")

    planned_ids = {item["doc_id"] for item in plan["planned_urls"]}
    selected = [t for t in targets if t.doc_id in planned_ids]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    credits_spent = 0
    saved = 0
    failed: list[str] = []
    with output_path.open("a", encoding="utf-8") as fh:
        for target in selected:
            if credits_spent >= max_credits:
                logger.info("Reached Firecrawl credit cap (%d); stopping.", max_credits)
                break
            try:
                doc = scrape_target(target, api_key=api_key)
            except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
                logger.warning("Firecrawl scrape failed for %s: %s", target.url, exc)
                failed.append(target.doc_id)
                continue
            fh.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            credits_spent += doc.firecrawl_credits_used
            saved += 1
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    return {
        "mode": "live",
        "output": str(output_path),
        "saved_documents": saved,
        "skipped_existing": len(existing_ids),
        "failed_doc_ids": failed,
        "credits_spent": credits_spent,
        "max_credits_cap": max_credits,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Harvest authoritative security/framework docs via Firecrawl.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/ft_gemma_corpus/firecrawl_docs.jsonl"),
        help="Destination JSONL path (supports resume).",
    )
    parser.add_argument("--max-pages", type=int, default=None, help="Maximum pages to scrape in this run.")
    parser.add_argument("--max-credits", type=int, default=25, help="Hard Firecrawl credit budget cap.")
    parser.add_argument("--dry-run", action="store_true", help="Print crawl plan & cost estimate without HTTP calls.")
    args = parser.parse_args(argv)

    summary = run_crawl(
        args.output,
        max_pages=args.max_pages,
        max_credits=args.max_credits,
        dry_run=args.dry_run,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
