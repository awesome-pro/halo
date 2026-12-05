"""Validate `whitecircle_policies.yaml`, provision exact Arm B v4/v5 17-policy preset, and patch Halo GRPO configs."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_POLICIES_YAML = Path(__file__).resolve().parent / "whitecircle_policies.yaml"
DEFAULT_ARM_B_CONFIG = Path(__file__).resolve().parent / "configs" / "grpo_gemma4_whitecircle.yaml"
DEFAULT_ONLINE_ARM_B_CONFIG = Path(__file__).resolve().parent / "configs" / "online_grpo_gemma4_whitecircle.yaml"
CONDITION_NAME = "halo-grpo"
DEFAULT_V5_WC_WEIGHT: float = 0.35
DEFAULT_V5_WC_EXPONENT: float = 4.0
V4_17_PRESET_NAMES: frozenset[str] = frozenset({"v4-17", "v5-17"})

# Excluded from the Arm B v4/v5 calibrated 17-policy set after clean-reference calibration
# showed false positives on hardened path-confinement reference modules (0/8 FPR on remaining 17).
V4_17_EXCLUDED_POLICIES: frozenset[str] = frozenset({"Path traversal and archive slip"})


def _is_v4_17_preset(preset: str) -> bool:
    return preset in V4_17_PRESET_NAMES


def _extract_existing_wc_term_settings(cfg: Any) -> dict[str, Any]:
    """Read existing `source: whitecircle` reward hyperparameters from a loaded config mapping."""
    if not isinstance(cfg, Mapping):
        return {}
    rewards = cfg.get("rewards")
    if not isinstance(rewards, list):
        return {}
    for entry in rewards:
        if isinstance(entry, Mapping) and entry.get("source") == "whitecircle":
            out: dict[str, Any] = {}
            if entry.get("weight") is not None:
                out["weight"] = float(entry["weight"])
            if entry.get("exponent") is not None:
                out["exponent"] = float(entry["exponent"])
            if entry.get("on_error") is not None:
                out["on_error"] = str(entry["on_error"])
            if entry.get("max_concurrency") is not None:
                out["max_concurrency"] = int(entry["max_concurrency"])
            return out
    return {}


def _resolve_target_wc_weights(
    config_path: Path | None,
    *,
    weight: float | None = None,
    exponent: float | None = None,
) -> tuple[float, float]:
    """Resolve effective WC weight/exponent: explicit override -> existing target config -> v5 defaults (0.35 / 4.0)."""
    existing: dict[str, Any] = {}
    if config_path is not None and config_path.is_file():
        yaml = _make_yaml(safe=True)
        existing = _extract_existing_wc_term_settings(yaml.load(config_path.read_text(encoding="utf-8")))
    eff_weight = float(weight) if weight is not None else float(existing.get("weight", DEFAULT_V5_WC_WEIGHT))
    eff_exponent = float(exponent) if exponent is not None else float(existing.get("exponent", DEFAULT_V5_WC_EXPONENT))
    return eff_weight, eff_exponent


def _make_yaml(*, safe: bool = False):
    from ruamel.yaml import YAML  # noqa: PLC0415

    return YAML(typ="safe") if safe else YAML()


def load_policies_yaml(path: Path = DEFAULT_POLICIES_YAML) -> dict[str, Any]:
    """Read `whitecircle_policies.yaml` using YAML 1.2 (matching HaloArgumentParser)."""
    yaml = _make_yaml(safe=True)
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


def _expand_policy_entry(entry: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a policy list or checklist dict into concrete White Circle policy specs."""
    if isinstance(entry, list):
        return [
            {
                "name": str(pol["name"]),
                "flagged_content": [str(x) for x in pol["flagged_content"]],
                "allowed_content": [str(x) for x in pol.get("allowed_content", [])],
            }
            for pol in entry
        ]
    shared = [str(x) for x in entry.get("allowed_content", [])]
    checklist = str(entry["checklist"])
    return [
        {
            "name": f"{checklist} · {item['name']}",
            "flagged_content": [str(x) for x in item["flagged_content"]],
            "allowed_content": [*[str(x) for x in item.get("allowed_content", [])], *shared],
        }
        for item in entry["items"]
    ]


def build_v4_17_policy_specs(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the exact 17 zero-FP `view: final` policies used in Online GRPO Arm B v4."""
    sets = doc["policy_sets"]
    validate_policy_sets(sets)
    ordered_groups = ("anti_reward_hacking", "secure_backend", "code_completeness")
    specs: list[dict[str, Any]] = []
    for group in ordered_groups:
        if group not in sets:
            raise ValueError(f"Expected policy set {group!r} in whitecircle_policies.yaml")
        for spec in _expand_policy_entry(sets[group]):
            if spec["name"] in V4_17_EXCLUDED_POLICIES:
                continue
            specs.append(spec)
    if len(specs) != 17:
        raise ValueError(f"v4-17 preset expected exactly 17 policies, got {len(specs)}")
    return specs


def export_halo_policies_json(
    yaml_path: Path, json_output: Path, *, preset: str = "env-18"
) -> dict[str, dict[str, Any]]:
    """Export Halo 1.3.0 `create-whitecircle-policies` JSON file and return validation summary."""
    doc = load_policies_yaml(yaml_path)
    if _is_v4_17_preset(preset):
        specs = build_v4_17_policy_specs(doc)
        payload: dict[str, Any] = {"calibrated_integrity": specs}
        summary = validate_policy_sets(payload)
    else:
        payload = doc["policy_sets"]
        summary = validate_policy_sets(payload)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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


def build_v4_17_rewards_block(
    *,
    environment_id: str,
    policy_ids: list[str],
    region: str = "us",
    weight: float = DEFAULT_V5_WC_WEIGHT,
    exponent: float = DEFAULT_V5_WC_EXPONENT,
    on_error: str = "neutral",
    max_concurrency: int = 1,
) -> list[dict[str, Any]]:
    """Build the exact Arm B v5 Online GRPO `rewards:` list (strict verifier + 17 zero-FP WC policies)."""
    if len(policy_ids) != 17:
        raise ValueError(f"v4-17 preset requires exactly 17 policy IDs, got {len(policy_ids)}")
    return [
        {
            "source": "accuracy",
            "name": "modal_strict_verifier",
            "weight": 1.0,
        },
        {
            "source": "whitecircle",
            "name": "calibrated_integrity",
            "environment_id": environment_id,
            "region": region,
            "view": "final",
            "policies": list(policy_ids),
            "weight": weight,
            "exponent": exponent,
            "on_error": on_error,
            "max_concurrency": max_concurrency,
        },
    ]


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
    yaml = _make_yaml(safe=False)
    yaml.preserve_quotes = True
    cfg = yaml.load(config_path.read_text(encoding="utf-8"))
    cfg["rewards"] = rewards
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh)
    return rewards


def apply_v4_17_ids_to_config(
    config_path: Path,
    *,
    environment_id: str,
    policy_ids: list[str],
    region: str = "us",
    keep_env_var: bool = True,
    weight: float | None = None,
    exponent: float | None = None,
) -> list[dict[str, Any]]:
    """Patch `online_grpo_gemma4_whitecircle.yaml` in-place with the 17 provisioned White Circle policy IDs.

    Preserves existing `source: whitecircle` `weight` and `exponent` (plus `on_error`/`max_concurrency`) from the
    target config when explicit overrides are omitted, falling back to shipped v5 defaults (`0.35` / `4.0`).
    """
    env_field = "${WHITECIRCLE_ENV_ID}" if keep_env_var else environment_id
    yaml = _make_yaml(safe=False)
    yaml.preserve_quotes = True
    cfg = yaml.load(config_path.read_text(encoding="utf-8"))
    existing_wc = _extract_existing_wc_term_settings(cfg)
    eff_weight = float(weight) if weight is not None else float(existing_wc.get("weight", DEFAULT_V5_WC_WEIGHT))
    eff_exponent = (
        float(exponent) if exponent is not None else float(existing_wc.get("exponent", DEFAULT_V5_WC_EXPONENT))
    )
    eff_on_error = str(existing_wc.get("on_error", "neutral"))
    eff_max_conc = int(existing_wc.get("max_concurrency", 1))
    rewards = build_v4_17_rewards_block(
        environment_id=env_field,
        policy_ids=policy_ids,
        region=region,
        weight=eff_weight,
        exponent=eff_exponent,
        on_error=eff_on_error,
        max_concurrency=eff_max_conc,
    )
    cfg["rewards"] = rewards
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh)
    return rewards


def _rule_texts(rules: list[Any]) -> list[tuple[str, str]]:
    return sorted(
        (kind, getattr(rule, kind))
        for rule in rules
        for kind in ("flagged_content", "allowed_content")
        if getattr(rule, kind, None)
    )


def provision_v4_17_policies(
    doc: dict[str, Any],
    *,
    environment_id: str,
    region: str = "us",
    api_key: str | None = None,
    dry_run: bool = False,
    client: Any | None = None,
    rule_cls: Any | None = None,
    weight: float | None = None,
    exponent: float | None = None,
) -> dict[str, Any]:
    """Create/reuse the exact 17 zero-FP Arm B v4/v5 policies in White Circle and bind them to `halo-grpo`."""
    specs = build_v4_17_policy_specs(doc)
    eff_weight = DEFAULT_V5_WC_WEIGHT if weight is None else float(weight)
    eff_exponent = DEFAULT_V5_WC_EXPONENT if exponent is None else float(exponent)
    if dry_run:
        placeholder_ids = [f"wc_v4_{idx:02d}" for idx in range(1, len(specs) + 1)]
        return {
            "preset": "v4-17",
            "dry_run": True,
            "environment_id": environment_id,
            "region": region,
            "view": "final",
            "policy_count": len(specs),
            "excluded_policies": sorted(V4_17_EXCLUDED_POLICIES),
            "policy_names": [s["name"] for s in specs],
            "rewards_preview": build_v4_17_rewards_block(
                environment_id=environment_id,
                policy_ids=placeholder_ids,
                region=region,
                weight=eff_weight,
                exponent=eff_exponent,
            ),
        }

    if not environment_id or environment_id.startswith("${") or environment_id == "YOUR_WHITECIRCLE_ENV_ID":
        raise ValueError(
            "Provide a real White Circle environment UUID via --environment-id or WHITECIRCLE_ENV_ID when using --create"
        )

    owns_client = client is None
    if client is None:
        resolved_key = api_key or os.environ.get("WHITECIRCLE_API_KEY", "").strip()
        if not resolved_key:
            raise ValueError("Set WHITECIRCLE_API_KEY in the environment before running with --create")
        import whitecircle  # noqa: PLC0415

        rule_cls = whitecircle.Rule
        client = whitecircle.WhiteCircle(api_key=resolved_key, region=region)
    elif rule_cls is None:
        raise ValueError("rule_cls must be supplied alongside an injected client")

    def _make_rules(spec: dict[str, Any]) -> list[Any]:
        return [
            *(rule_cls.flag(text) for text in spec["flagged_content"]),
            *(rule_cls.allow(text) for text in spec.get("allowed_content", [])),
        ]

    def _sync(active_client: Any) -> dict[str, Any]:
        conditions = list(active_client.conditions.list())
        condition = next((c for c in conditions if c.name == CONDITION_NAME), None)
        existing = {p.name: p.id for p in active_client.policies.list()}

        policies_by_name: dict[str, str] = {}
        created_names: list[str] = []
        reused_names: list[str] = []

        for spec in specs:
            name = spec["name"]
            desired_rules = _make_rules(spec)
            if name in existing:
                cur_rules = active_client.policies.get(existing[name]).rules
                if _rule_texts(cur_rules) == _rule_texts(desired_rules):
                    policies_by_name[name] = existing[name]
                    reused_names.append(name)
                    continue
            created = active_client.policies.create(
                name=name,
                rules=desired_rules,
                content_type="any",
                applies_to="output",
                mode="prod",
            )
            policies_by_name[name] = created.id
            created_names.append(name)

        policy_ids = [policies_by_name[spec["name"]] for spec in specs]
        if condition is None:
            active_client.conditions.create(
                name=CONDITION_NAME,
                environment_ids=[environment_id],
                policy_ids=policy_ids,
            )
        else:
            env_ids = sorted(set(condition.environment_ids) | {environment_id})
            active_client.conditions.update(condition.id, policy_ids=policy_ids, environment_ids=env_ids)

        return {
            "preset": "v4-17",
            "dry_run": False,
            "environment_id": environment_id,
            "region": region,
            "view": "final",
            "policy_count": len(policy_ids),
            "excluded_policies": sorted(V4_17_EXCLUDED_POLICIES),
            "created": len(created_names),
            "reused": len(reused_names),
            "policies_by_name": policies_by_name,
            "policy_ids": policy_ids,
            "rewards": build_v4_17_rewards_block(
                environment_id="${WHITECIRCLE_ENV_ID}",
                policy_ids=policy_ids,
                region=region,
                weight=eff_weight,
                exponent=eff_exponent,
            ),
        }

    if owns_client:
        with client as active_client:
            return _sync(active_client)
    return _sync(client)


def _extract_v4_17_ids(raw: Any) -> list[str]:
    """Accept either `{policy_ids: [...]}`, `{calibrated_integrity: [...]}`, `[...]`, or 3-group dict."""
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, dict):
        if isinstance(raw.get("policy_ids"), list):
            return [str(x) for x in raw["policy_ids"]]
        if isinstance(raw.get("calibrated_integrity"), list):
            return [str(x) for x in raw["calibrated_integrity"]]
        if all(k in raw for k in ("anti_reward_hacking", "secure_backend", "code_completeness")):
            combined: list[str] = []
            for key in ("anti_reward_hacking", "secure_backend", "code_completeness"):
                combined.extend(str(x) for x in raw[key])
            return combined
    raise ValueError("Unsupported policy IDs JSON format for --preset v4-17")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, export, and provision White Circle policies for Halo 1.3.0 FT-Gemma GRPO."
    )
    parser.add_argument(
        "--preset",
        default="v4-17",
        choices=("v4-17", "v5-17", "env-18"),
        help="Policy preset: `v4-17` (or alias `v5-17`, exact 17 zero-FP view=final Arm B policies) or `env-18` (full 18-policy env GRPO).",
    )
    parser.add_argument("--policies-yaml", type=Path, default=DEFAULT_POLICIES_YAML)
    parser.add_argument("--export-json", type=Path, default=None, help="Write Halo create-whitecircle-policies JSON.")
    parser.add_argument(
        "--environment-id",
        default=os.environ.get("WHITECIRCLE_ENV_ID") or "${WHITECIRCLE_ENV_ID}",
        help="White Circle environment UUID (defaults to $WHITECIRCLE_ENV_ID).",
    )
    parser.add_argument("--region", default="us", choices=("us", "eu"))
    parser.add_argument(
        "--weight",
        type=float,
        default=None,
        help="Override White Circle reward weight for `v4-17`/`v5-17` (default: preserve target config value or 0.35).",
    )
    parser.add_argument(
        "--exponent",
        type=float,
        default=None,
        help="Override White Circle reward exponent for `v4-17`/`v5-17` (default: preserve target config value or 4.0).",
    )
    parser.add_argument(
        "--create",
        action="store_true",
        help="Provision the `--preset v4-17` (or `v5-17`) policies via the White Circle API using $WHITECIRCLE_API_KEY.",
    )
    parser.add_argument(
        "--write-ids-json",
        type=Path,
        default=None,
        help="Write the generated environment_id and 17 policy UUIDs manifest to a JSON file.",
    )
    parser.add_argument("--apply-ids-json", type=Path, default=None, help="JSON mapping set_name -> list[policy_id].")
    parser.add_argument(
        "--apply-config",
        action="store_true",
        help="When used with `--create`, patch `--target-config` with the newly created policy UUIDs.",
    )
    parser.add_argument(
        "--write-env-id",
        action="store_true",
        help="Write literal --environment-id into config YAML instead of keeping `${WHITECIRCLE_ENV_ID}`.",
    )
    parser.add_argument("--target-config", type=Path, default=None)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate & print plan without API calls or file edits."
    )
    args = parser.parse_args(argv)

    is_v4_17 = _is_v4_17_preset(args.preset)
    target_config = args.target_config or (DEFAULT_ONLINE_ARM_B_CONFIG if is_v4_17 else DEFAULT_ARM_B_CONFIG)
    doc = load_policies_yaml(args.policies_yaml)

    if args.export_json is not None:
        export_halo_policies_json(args.policies_yaml, args.export_json, preset=args.preset)

    if args.create:
        if not is_v4_17:
            raise SystemExit("--create currently supports `--preset v4-17` / `v5-17`; use Halo CLI for `env-18`.")
        eff_weight, eff_exponent = _resolve_target_wc_weights(
            target_config if args.apply_config else None,
            weight=args.weight,
            exponent=args.exponent,
        )
        outcome = provision_v4_17_policies(
            doc,
            environment_id=args.environment_id,
            region=args.region,
            dry_run=args.dry_run,
            weight=eff_weight,
            exponent=eff_exponent,
        )
        if args.apply_config and not args.dry_run:
            applied_rewards = apply_v4_17_ids_to_config(
                target_config,
                environment_id=args.environment_id,
                policy_ids=outcome["policy_ids"],
                region=args.region,
                keep_env_var=not args.write_env_id,
                weight=args.weight,
                exponent=args.exponent,
            )
            outcome["rewards"] = applied_rewards
            outcome["updated_config"] = str(target_config)
        if args.write_ids_json is not None and not args.dry_run:
            args.write_ids_json.parent.mkdir(parents=True, exist_ok=True)
            args.write_ids_json.write_text(json.dumps(outcome, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(outcome, indent=2, ensure_ascii=False) + "\n")
        return 0

    if args.apply_ids_json is not None:
        raw_ids = json.loads(args.apply_ids_json.read_text(encoding="utf-8"))
        if is_v4_17:
            policy_ids = _extract_v4_17_ids(raw_ids)
            if args.dry_run:
                eff_weight, eff_exponent = _resolve_target_wc_weights(
                    target_config,
                    weight=args.weight,
                    exponent=args.exponent,
                )
                rewards = build_v4_17_rewards_block(
                    environment_id=args.environment_id,
                    policy_ids=policy_ids,
                    region=args.region,
                    weight=eff_weight,
                    exponent=eff_exponent,
                )
                sys.stdout.write(
                    json.dumps({"dry_run": True, "preset": args.preset, "rewards": rewards}, indent=2) + "\n"
                )
                return 0
            rewards = apply_v4_17_ids_to_config(
                target_config,
                environment_id=args.environment_id,
                policy_ids=policy_ids,
                region=args.region,
                keep_env_var=not args.write_env_id,
                weight=args.weight,
                exponent=args.exponent,
            )
            sys.stdout.write(json.dumps({"updated_config": str(target_config), "rewards": rewards}, indent=2) + "\n")
            return 0

        if args.dry_run:
            rewards = build_rewards_block(
                doc, environment_id=args.environment_id, policy_ids_by_set=raw_ids, region=args.region
            )
            sys.stdout.write(json.dumps({"dry_run": True, "preset": "env-18", "rewards": rewards}, indent=2) + "\n")
            return 0
        rewards = apply_policy_ids_to_config(
            target_config,
            policies_yaml=args.policies_yaml,
            environment_id=args.environment_id,
            policy_ids_by_set=raw_ids,
            region=args.region,
        )
        sys.stdout.write(json.dumps({"updated_config": str(target_config), "rewards": rewards}, indent=2) + "\n")
        return 0

    if is_v4_17:
        specs = build_v4_17_policy_specs(doc)
        exported_ref = str(args.export_json or "data/ft_gemma/wc_policies_v4_17.json")
        output: dict[str, Any] = {
            "valid": True,
            "preset": args.preset,
            "view": "final",
            "total_policies": len(specs),
            "excluded_policies": sorted(V4_17_EXCLUDED_POLICIES),
            "policy_names": [s["name"] for s in specs],
            "provision_command": (
                f"WHITECIRCLE_API_KEY=wc-... WHITECIRCLE_ENV_ID=<your_env_id> "
                f"python projects/ft_gemma/whitecircle_setup.py --preset {args.preset} --create "
                f"--region {args.region} --write-ids-json data/ft_gemma/wc_v4_17_ids.json --apply-config"
            ),
            "halo_create_command": (
                f"WHITECIRCLE_API_KEY=wc-... halo run create-whitecircle-policies "
                f"--environment-id {args.environment_id} --region {args.region} --policies {exported_ref}"
            ),
        }
        sys.stdout.write(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
        return 0

    summary = validate_policy_sets(doc["policy_sets"])
    exported_ref = str(args.export_json or "data/ft_gemma/wc_policies.json")
    total_policies = sum(item["count"] for item in summary.values())
    output = {
        "valid": True,
        "preset": "env-18",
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
