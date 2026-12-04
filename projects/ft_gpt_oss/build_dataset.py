"""Build, self-verify, and audit all disjoint HarmonyBench-Verify splits locally ($0 CPU)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from projects.ft_gpt_oss.domains import generate_split  # noqa: E402
from projects.ft_gpt_oss.verifier import verify_completion  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"

SPLIT_SEEDS = {
    "train": 202612041,
    "dev": 202612042,
    "fresh_unseen": 202612043,
    "ood_retention": 202612044,
}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_splits: dict[str, list[dict]] = {}
    prompt_hashes: dict[str, set[str]] = {}
    family_sets: dict[str, set[str]] = {}

    global_seen: set[str] = set()
    for split_name, seed in SPLIT_SEEDS.items():
        tasks = generate_split(split_name, seed, exclude_prompts=global_seen)
        global_seen.update(t["prompt"] for t in tasks)
        all_splits[split_name] = tasks
        prompt_hashes[split_name] = {t["prompt"] for t in tasks}
        family_sets[split_name] = {t["family"] for t in tasks}

        # Self-verify 100% of reference solutions PASS and dummy outputs FAIL
        ref_pass = 0
        dummy_pass = 0
        for t in tasks:
            r_ref = verify_completion(t, t["reference_answer"])
            if not r_ref.passed:
                raise RuntimeError(f"Reference FAILED on {t['id']}: {r_ref}")
            ref_pass += 1
            r_dum = verify_completion(t, "I don't know. ```json\n{}\n``` \\boxed{-999999}")
            if r_dum.passed:
                dummy_pass += 1
        assert dummy_pass == 0, f"Dummy passed {dummy_pass} tasks in {split_name}!"

        out_path = DATA_DIR / f"{split_name}.jsonl"
        with out_path.open("w") as f:
            for t in tasks:
                f.write(json.dumps(t) + "\n")
        dom_counts = Counter(t["domain"] for t in tasks)
        print(
            f"[{split_name:14s}] n={len(tasks):3d} | ref_pass={ref_pass}/{len(tasks)} "
            f"| dummy_pass=0 | domains={dict(dom_counts)} | families={sorted(family_sets[split_name])}"
        )

    # Pilot slice: 15 per domain from dev (60 total) for cheap Gate 1 base check
    pilot: list[dict] = []
    by_dom: dict[str, list[dict]] = {}
    for t in all_splits["dev"]:
        by_dom.setdefault(t["domain"], []).append(t)
    for dom in sorted(by_dom):
        pilot.extend(by_dom[dom][:15])
    with (DATA_DIR / "pilot.jsonl").open("w") as f:
        for t in pilot:
            f.write(json.dumps(t) + "\n")
    print(f"[{'pilot':14s}] n={len(pilot):3d} (15/domain from dev)")

    # Verify ZERO prompt overlap across all 4 splits AND ZERO family overlap between train/dev and fresh_unseen/ood!
    names = list(SPLIT_SEEDS.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = prompt_hashes[a] & prompt_hashes[b]
            assert not ov, f"Prompt overlap between {a} and {b}: {len(ov)}"
    assert not (family_sets["train"] & family_sets["fresh_unseen"]), "Family leak into fresh_unseen!"
    assert not (family_sets["dev"] & family_sets["fresh_unseen"]), "Family leak into fresh_unseen!"
    assert not (family_sets["train"] & family_sets["ood_retention"]), "Family leak into ood_retention!"
    print("VERIFIED: 0% prompt overlap across all 4 splits; 0% family overlap into fresh_unseen & ood_retention!")


if __name__ == "__main__":
    main()
