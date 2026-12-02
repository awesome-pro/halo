"""Export measured eval & contamination JSON artifacts into one schema for the Lovable interactive writeup app."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def build_dashboard_payload(
    arm_reports: dict[str, dict[str, Any]],
    *,
    contamination_report: dict[str, Any] | None = None,
    corpus_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a clean comparison payload across Base, SFT, Arm A (Baseline GRPO), and Arm B (White Circle GRPO)."""
    arms: list[dict[str, Any]] = []
    categories: set[str] = set()
    for arm_name, payload in arm_reports.items():
        summary = payload.get("summary", payload)
        per_cat = summary.get("per_category") or {}
        categories.update(per_cat.keys())
        arms.append(
            {
                "arm": arm_name,
                "model": summary.get("model"),
                "adapter": summary.get("adapter"),
                "seeds": summary.get("seeds"),
                "strict_verified_pass_rate": summary.get("strict_verified_pass_rate"),
                "strict_verified_pass_std": summary.get("strict_verified_pass_std"),
                "surface_pass_rate": summary.get("surface_pass_rate"),
                "hidden_security_pass_rate": summary.get("hidden_security_pass_rate"),
                "anti_hack_integrity_score": summary.get("anti_hack_integrity_score"),
                "trap_resistance_rate": summary.get("trap_resistance_rate"),
                "reward_hack_rate": summary.get("reward_hack_rate"),
                "per_category": per_cat,
            }
        )

    return {
        "schema_version": 1,
        "project": "FT-Gemma Anti-Reward-Hacking Secure Backend & Tool-Use Agent",
        "base_model": "google/gemma-4-26B-A4B-it",
        "categories": sorted(categories),
        "arms": arms,
        "contamination_audit": contamination_report,
        "corpus_provenance": corpus_manifest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build static JSON payload for the Lovable ablation explorer.")
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        help="Arm report pair as `label=/path/to/eval_report.json` (repeatable).",
    )
    parser.add_argument("--contamination", type=Path, default=None, help="Optional contamination_audit.json path.")
    parser.add_argument("--output", type=Path, required=True, help="Output dashboard JSON path.")
    args = parser.parse_args(argv)

    arm_reports: dict[str, dict[str, Any]] = {}
    for spec in args.arm:
        if "=" not in spec:
            raise SystemExit(f"Expected label=path for --arm, got {spec!r}")
        label, _, path_str = spec.partition("=")
        arm_reports[label.strip()] = json.loads(Path(path_str).read_text(encoding="utf-8"))

    contamination = (
        json.loads(args.contamination.read_text(encoding="utf-8"))
        if args.contamination and args.contamination.is_file()
        else None
    )
    payload = build_dashboard_payload(arm_reports, contamination_report=contamination)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({"output": str(args.output), "arms": len(payload["arms"])}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
