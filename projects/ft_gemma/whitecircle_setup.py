"""Validate `whitecircle_policies.yaml`, export Halo `create-whitecircle-policies` JSON, and patch Arm B config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

DEFAULT_POLICIES_YAML = Path(__file__).resolve().parent / "whitecircle_policies.yaml"
DEFAULT_ARM_B_CONFIG = Path(__file__).resolve().parent / "configs" / "grpo_gemma4_whitecircle.yaml"


def load_policies_yaml(path: Path = DEFAULT_POLICIES_YAML) -> dict[str, Any]:
    """Read `whitecircle_policies.yaml` using YAML 1.2 (matching HaloArgumentParser)."""
    yaml = YAML(typ="safe")
    data = yaml.load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("policy_sets"), dict):
        raise ValueError(f"{path}: expected mapping with 'policy_sets'")
    return data


def validate_policy_sets(policy_sets: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate structure matches Halo 1.3.0's `scripts/before_training/create_whitecircle_policies.py` schema."""
    if not policy_sets:
        raise ValueError("policy_sets must be non-empty")
    summary: dict[str, dict[str, Any]] = {}
    seen_names: set[str] = set()
    for set_name, entry in policy_sets.items():
        if not isinstance(set_name, str) or not set_name.strip() or "/" in set_name:
            raise ValueError(f"Invalid policy set name: {set_name!r}")
        if isinstance(entry, list):
            if not entry:
                raise ValueError(f"Policy set {set_name!r} must be non-empty")
            for idx, pol in enumerate(entry):
                if not isinstance(pol, dict):
                    raise ValueError(f"{set_name}[{idx}] must be a mapping")
                name = pol.get("name")
                flagged = pol.get("flagged_content")
                allowed = pol.get("allowed_content", [])
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"{set_name}[{idx}] missing non-empty 'name'")
                if name in seen_names:
                    raise ValueError(f"Duplicate policy name across sets: {name!r}")
                seen_names.add(name)
                if (
                    not isinstance(flagged, list)
                    or not flagged
                    or not all(isinstance(x, str) and x.strip() for x in flagged)
                ):
                    raise ValueError(f"{set_name}[{idx}] ({name}) must have non-empty string list 'flagged_content'")
                if not isinstance(allowed, list) or not all(isinstance(x, str) and x.strip() for x in allowed):
                    raise ValueError(f"{set_name}[{idx}] ({name}) has invalid 'allowed_content'")
            summary[set_name] = {"kind": "policies", "count": len(entry), "names": [p["name"] for p in entry]}
        elif isinstance(entry, dict):
            checklist_name = entry.get("checklist")
            items = entry.get("items")
            shared_allowed = entry.get("allowed_content", [])
            if not isinstance(checklist_name, str) or not checklist_name.strip():
                raise ValueError(f"Checklist set {set_name!r} missing non-empty 'checklist' name")
            if not isinstance(shared_allowed, list) or not all(
                isinstance(x, str) and x.strip() for x in shared_allowed
            ):
                raise ValueError(f"Checklist set {set_name!r} has invalid 'allowed_content'")
            if not isinstance(items, list) or not items:
                raise ValueError(f"Checklist set {set_name!r} must have non-empty 'items'")
            expanded: list[str] = []
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    raise ValueError(f"{set_name}.items[{idx}] must be a mapping")
                item_name = item.get("name")
                flagged = item.get("flagged_content")
                allowed = item.get("allowed_content", [])
                if not isinstance(item_name, str) or not item_name.strip():
                    raise ValueError(f"{set_name}.items[{idx}] missing non-empty 'name'")
                full_name = f"{checklist_name} · {item_name}"
                if full_name in seen_names:
                    raise ValueError(f"Duplicate checklist policy name: {full_name!r}")
                seen_names.add(full_name)
                if (
                    not isinstance(flagged, list)
                    or not flagged
                    or not all(isinstance(x, str) and x.strip() for x in flagged)
                ):
                    raise ValueError(f"{full_name} missing non-empty 'flagged_content'")
                if not isinstance(allowed, list) or not all(isinstance(x, str) and x.strip() for x in allowed):
                    raise ValueError(f"{full_name} has invalid 'allowed_content'")
                expanded.append(full_name)
            summary[set_name] = {"kind": "checklist", "count": len(items), "names": expanded}
        else:
            raise ValueError(f"Policy set {set_name!r} must be a list of policies or a checklist mapping")
    return summary


def export_halo_policies_json(yaml_path: Path, json_output: Path) -> dict[str, dict[str, Any]]:
    """Export Halo 1.3.0 `create-whitecircle-policies` JSON file and return validation summary."""
    doc = load_policies_yaml(yaml_path)
    sets = doc["policy_sets"]
    summary = validate_policy_sets(sets)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(sets, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def build_rewards_block(
    doc: dict[str, Any],
    *,
    environment_id: str,
    policy_ids_by_set: dict[str, list[str]],
    region: str | None = None,
) -> list[dict[str, Any]]:
    """Build a Halo 1.3.0 `rewards:` list combining the environment grade and White Circle `view: full` terms."""
    sets = doc["policy_sets"]
    summary = validate_policy_sets(sets)
    weights = doc.get("term_weights") or {}
    view = str(doc.get("default_view") or "full")
    on_error = str(doc.get("default_on_error") or "invalid")
    max_conc = int(doc.get("default_max_concurrency") or 16)
    eff_region = region or str(doc.get("region") or "us")

    rewards: list[dict[str, Any]] = [{"source": "environment", "weight": 1.0}]
    for set_name, meta in summary.items():
        ids = policy_ids_by_set.get(set_name)
        if not ids:
            raise ValueError(f"Missing policy IDs for set {set_name!r}")
        if len(ids) != meta["count"]:
            raise ValueError(f"Set {set_name!r} expects {meta['count']} IDs, got {len(ids)}")
        term: dict[str, Any] = {
            "source": "whitecircle",
            "name": set_name,
            "environment_id": environment_id,
            "view": view,
            "weight": float(weights.get(set_name, 1.0)),
            "on_error": on_error,
            "max_concurrency": max_conc,
        }
        if eff_region != "us":
            term["region"] = eff_region
        term[meta["kind"]] = list(ids)
        rewards.append(term)
    return rewards


def apply_policy_ids_to_config(
    config_path: Path,
    *,
    policies_yaml: Path,
    environment_id: str,
    policy_ids_by_set: dict[str, list[str]],
    region: str | None = None,
) -> list[dict[str, Any]]:
    """Update the `rewards:` section of an Environmental GRPO YAML config in-place with live White Circle IDs."""
    doc = load_policies_yaml(policies_yaml)
    rewards = build_rewards_block(
        doc, environment_id=environment_id, policy_ids_by_set=policy_ids_by_set, region=region
    )
    yaml = YAML()
    yaml.preserve_quotes = True
    cfg = yaml.load(config_path.read_text(encoding="utf-8"))
    cfg["rewards"] = rewards
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh)
    return rewards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate & export White Circle policies for Halo 1.3.0.")
    parser.add_argument("--policies-yaml", type=Path, default=DEFAULT_POLICIES_YAML)
    parser.add_argument("--export-json", type=Path, default=None, help="Write Halo create-whitecircle-policies JSON.")
    parser.add_argument("--environment-id", default="YOUR_WHITECIRCLE_ENV_ID")
    parser.add_argument("--region", default="us", choices=("us", "eu"))
    parser.add_argument("--apply-ids-json", type=Path, default=None, help="JSON mapping set_name -> list[policy_id].")
    parser.add_argument("--target-config", type=Path, default=DEFAULT_ARM_B_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="Validate & print Halo CLI commands without API calls.")
    args = parser.parse_args(argv)

    doc = load_policies_yaml(args.policies_yaml)
    summary = validate_policy_sets(doc["policy_sets"])

    if args.export_json is not None:
        export_halo_policies_json(args.policies_yaml, args.export_json)

    if args.apply_ids_json is not None:
        ids_map = json.loads(args.apply_ids_json.read_text(encoding="utf-8"))
        if args.dry_run:
            rewards = build_rewards_block(
                doc, environment_id=args.environment_id, policy_ids_by_set=ids_map, region=args.region
            )
            sys.stdout.write(json.dumps({"dry_run": True, "rewards": rewards}, indent=2) + "\n")
            return 0
        rewards = apply_policy_ids_to_config(
            args.target_config,
            policies_yaml=args.policies_yaml,
            environment_id=args.environment_id,
            policy_ids_by_set=ids_map,
            region=args.region,
        )
        sys.stdout.write(json.dumps({"updated_config": str(args.target_config), "rewards": rewards}, indent=2) + "\n")
        return 0

    exported_ref = str(args.export_json or "/tmp/ft_gemma_wc_policies.json")
    total_policies = sum(item["count"] for item in summary.values())
    output = {
        "valid": True,
        "total_policies": total_policies,
        "sets": summary,
        "halo_dry_run_command": (
            f"WHITECIRCLE_API_KEY=wc-... halo run create-whitecircle-policies "
            f"--environment-id {args.environment_id} --region {args.region} --policies {exported_ref} --dry-run"
        ),
        "halo_create_command": (
            f"WHITECIRCLE_API_KEY=wc-... halo run create-whitecircle-policies "
            f"--environment-id {args.environment_id} --region {args.region} --policies {exported_ref}"
        ),
    }
    sys.stdout.write(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
