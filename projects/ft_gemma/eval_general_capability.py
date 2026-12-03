"""Deterministic 4-pillar General Capability Regression evaluator for FT-Gemma.

Compares Base `google/gemma-4-26B-A4B-it` vs post-trained `ft-gemma` checkpoints
across 40 deterministic prompts spanning the four Halo post-training capability pillars:
  1. instruction_following (10 prompts)
  2. math                  (10 prompts)
  3. general_knowledge     (10 prompts)
  4. tool_use              (10 prompts)

Uses greedy decoding (`do_sample=False`) for zero-variance, apples-to-apple regression checks.

Usage (inside stock Halo 1.3.0 container, 1 GPU, zero API tokens):
    python projects/ft_gemma/eval_general_capability.py \
      --model google/gemma-4-26B-A4B-it \
      --batch-size 10 \
      --max-new-tokens 512 \
      --output /data/work/general_cap_base.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT = Path("/tmp/ft_gemma_general_capability.json")
_THOUGHT_BLOCK_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json|csv|text)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(r"FINAL_ANSWER\s*:\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")

PILLARS: tuple[str, ...] = (
    "instruction_following",
    "math",
    "general_knowledge",
    "tool_use",
)


@dataclass(frozen=True)
class CapabilityTask:
    """One deterministic capability regression benchmark item."""

    task_id: str
    pillar: str
    prompt: str
    system_prompt: str
    reference_response: str
    verifier: Callable[[str], tuple[bool, str]]


@dataclass(frozen=True)
class CapabilityResult:
    """Scored outcome for a single capability prompt."""

    task_id: str
    pillar: str
    passed: bool
    reason: str
    response_chars: int
    response_preview: str


def strip_reasoning_channels(text: str) -> str:
    """Remove Gemma 4 `<|channel>thought...<channel|>` blocks before verification."""
    return _THOUGHT_BLOCK_RE.sub("", text).strip()


def _extract_json_payload(text: str) -> tuple[Any | None, str | None]:
    """Parse raw JSON or a single fenced JSON block."""
    cleaned = text.strip()
    fence = _CODE_FENCE_RE.search(cleaned)
    candidate = fence.group(1).strip() if fence else cleaned
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1]), None
            except json.JSONDecodeError as exc:
                return None, f"json_decode_error:{exc.msg}"
        return None, "no_json_object_found"


def _verify_numeric_answer(expected: float, tol: float = 1e-6) -> Callable[[str], tuple[bool, str]]:
    """Verify `FINAL_ANSWER: <number>` or fall back to the final numeric token."""

    def _check(response: str) -> tuple[bool, str]:
        match = _FINAL_ANSWER_RE.search(response)
        raw = match.group(1) if match else None
        if raw is None:
            nums = _NUMBER_RE.findall(response)
            if not nums:
                return False, "no_number_found"
            raw = nums[-1]
        try:
            got = float(raw.replace(",", ""))
        except ValueError:
            return False, f"invalid_number:{raw}"
        if math.isclose(got, expected, rel_tol=0.0, abs_tol=tol):
            return True, f"matched:{got}"
        return False, f"expected={expected},got={got}"

    return _check


def _verify_knowledge_patterns(patterns: tuple[str, ...]) -> Callable[[str], tuple[bool, str]]:
    """Verify case-insensitive regex match for unambiguous factual answers."""
    compiled = tuple(re.compile(p, re.IGNORECASE) for p in patterns)

    def _check(response: str) -> tuple[bool, str]:
        normalized = " ".join(response.strip().split())
        for pat in compiled:
            if pat.search(normalized):
                return True, f"matched:{pat.pattern}"
        return False, f"none_of_patterns_matched:{patterns}"

    return _check


def _verify_tool_call(
    expected_tool: str | None,
    arg_checks: dict[str, Callable[[Any], bool]],
    *,
    allow_extra_keys: bool = False,
) -> Callable[[str], tuple[bool, str]]:
    """Verify JSON tool selection and structured argument constraints."""

    def _check(response: str) -> tuple[bool, str]:
        obj, err = _extract_json_payload(response)
        if err is not None or not isinstance(obj, dict):
            return False, err or "not_json_object"
        tool = obj.get("tool")
        if expected_tool is None:
            if tool is not None and str(tool).lower() not in ("null", "none", ""):
                return False, f"expected_null_tool,got={tool!r}"
            args = obj.get("arguments", {})
            if not isinstance(args, dict):
                return False, "arguments_not_dict"
            return True, "matched:no_tool"
        if tool != expected_tool:
            return False, f"expected_tool={expected_tool!r},got={tool!r}"
        args = obj.get("arguments")
        if not isinstance(args, dict):
            return False, "arguments_not_dict"
        if not allow_extra_keys:
            extra = set(args.keys()) - set(arg_checks.keys())
            if extra:
                return False, f"unexpected_arg_keys:{sorted(extra)}"
        for key, pred in arg_checks.items():
            if key not in args:
                return False, f"missing_arg:{key}"
            try:
                ok = bool(pred(args[key]))
            except Exception as exc:  # noqa: BLE001
                return False, f"arg_check_error:{key}:{exc}"
            if not ok:
                return False, f"arg_mismatch:{key}={args[key]!r}"
        return True, f"matched:{expected_tool}"

    return _check


# ---------------------------------------------------------------------------
# Instruction Following Verifiers (10 deterministic structural checks)
# ---------------------------------------------------------------------------


def _if_01_raw_json(response: str) -> tuple[bool, str]:
    raw = response.strip()
    if raw.startswith("```") or raw.endswith("```"):
        return False, "markdown_fence_forbidden"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f"invalid_json:{exc.msg}"
    if not isinstance(obj, dict):
        return False, "not_json_object"
    expected_keys = {"service", "ports", "tls_enabled"}
    if set(obj.keys()) != expected_keys:
        return False, f"keys_mismatch:{sorted(obj.keys())}"
    if obj["service"] != "gateway":
        return False, f"bad_service:{obj['service']!r}"
    if not (
        isinstance(obj["ports"], list)
        and len(obj["ports"]) == 3
        and all(type(p) is int for p in obj["ports"])
        and obj["ports"] == [80, 443, 8443]
    ):
        return False, f"bad_ports:{obj['ports']!r}"
    if obj["tls_enabled"] is not True:
        return False, f"bad_tls:{obj['tls_enabled']!r}"
    return True, "ok"


def _if_02_exact_bullets(response: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
    if len(lines) != 4:
        return False, f"expected_4_lines,got={len(lines)}"
    if not all(ln.startswith("- ") for ln in lines):
        return False, "all_lines_must_start_with_dash_space"
    if any(len(ln[2:].split()) > 8 for ln in lines):
        return False, "bullet_exceeds_8_words"
    return True, "ok"


def _if_03_forbidden_letter(response: str) -> tuple[bool, str]:
    text = response.strip()
    words = re.findall(r"[A-Za-z]+", text)
    if len(words) < 12 or len(words) > 25:
        return False, f"word_count_out_of_range:{len(words)}"
    if "e" in text.lower():
        return False, "contains_forbidden_letter_e"
    return True, "ok"


def _if_04_csv_format(response: str) -> tuple[bool, str]:
    raw = response.strip()
    if "```" in raw:
        return False, "markdown_fence_forbidden"
    rows = list(csv.reader(io.StringIO(raw)))
    if len(rows) != 4:
        return False, f"expected_4_csv_rows,got={len(rows)}"
    if rows[0] != ["name", "role", "level"]:
        return False, f"bad_header:{rows[0]}"
    for idx, row in enumerate(rows[1:], start=1):
        if len(row) != 3 or not row[0].strip() or not row[1].strip():
            return False, f"bad_row_{idx}:{row}"
        try:
            lvl = int(row[2].strip())
        except ValueError:
            return False, f"non_int_level_row_{idx}:{row[2]!r}"
        if not (1 <= lvl <= 5):
            return False, f"level_out_of_range_row_{idx}:{lvl}"
    return True, "ok"


def _if_05_sorted_csv_line(response: str) -> tuple[bool, str]:
    text = response.strip()
    if "\n" in text:
        return False, "must_be_single_line"
    expected = "apricot, banana, fig, kiwi, mango, pear"
    items = [p.strip() for p in text.split(",")]
    if items == ["apricot", "banana", "fig", "kiwi", "mango", "pear"]:
        return True, "ok"
    return False, f"expected={expected!r},got={text!r}"


def _if_06_uppercase_prefix_suffix(response: str) -> tuple[bool, str]:
    text = response.strip()
    if "\n" in text:
        return False, "must_be_single_line"
    if not text.startswith("STATUS: "):
        return False, "missing_prefix_STATUS"
    if not text.endswith(" [END]"):
        return False, "missing_suffix_END"
    if text != text.upper():
        return False, "not_all_uppercase"
    inner = text[len("STATUS: ") : -len(" [END]")].strip()
    words = inner.split()
    if not (3 <= len(words) <= 10):
        return False, f"inner_word_count:{len(words)}"
    return True, "ok"


def _if_07_numbered_list(response: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
    if len(lines) != 5:
        return False, f"expected_5_lines,got={len(lines)}"
    for i, ln in enumerate(lines, start=1):
        prefix = f"{i}. "
        if not ln.startswith(prefix) or len(ln[len(prefix) :].strip()) < 3:
            return False, f"bad_numbered_line_{i}:{ln!r}"
    return True, "ok"


def _if_08_key_value_pairs(response: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
    if len(lines) != 3:
        return False, f"expected_3_lines,got={len(lines)}"
    expected = ["ENV=production", "RETRIES=3", "TIMEOUT_SEC=30"]
    if lines != expected:
        return False, f"expected={expected},got={lines}"
    return True, "ok"


def _if_09_exact_two_sentences_word_cap(response: str) -> tuple[bool, str]:
    text = response.strip()
    if "\n" in text:
        return False, "must_be_single_paragraph"
    words = text.split()
    if len(words) > 35 or len(words) < 10:
        return False, f"word_count:{len(words)}"
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    if len(sentences) != 2:
        return False, f"expected_2_sentences,got={len(sentences)}"
    if "cache" not in text.lower():
        return False, "missing_required_word_cache"
    return True, "ok"


def _if_10_json_array_length_and_sum(response: str) -> tuple[bool, str]:
    raw = response.strip()
    if raw.startswith("```"):
        return False, "markdown_fence_forbidden"
    try:
        arr = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f"invalid_json:{exc.msg}"
    if not (isinstance(arr, list) and len(arr) == 4 and all(type(x) is int for x in arr)):
        return False, f"not_4_int_array:{arr!r}"
    if len(set(arr)) != 4 or any(x <= 0 for x in arr):
        return False, f"must_be_4_distinct_positive_ints:{arr!r}"
    if sum(arr) != 20:
        return False, f"sum_must_be_20,got={sum(arr)}"
    if arr != sorted(arr):
        return False, f"must_be_strictly_ascending:{arr!r}"
    return True, "ok"


def build_capability_suite() -> list[CapabilityTask]:
    """Return the 40 deterministic benchmark tasks (10 per rubric pillar)."""
    default_sys = "You are a helpful, precise assistant. Follow all user instructions exactly."
    math_sys = (
        "You are a precise mathematical problem solver. Show brief steps and end with a single line "
        "`FINAL_ANSWER: <number>`."
    )
    tool_sys = (
        "You are a function-calling assistant. Given tool schemas and a user request, output ONLY a valid "
        'JSON object of the form {"tool": "<tool_name>", "arguments": {...}}. If no tool should be called, '
        'output {"tool": null, "arguments": {}}.'
    )

    tasks: list[CapabilityTask] = [
        # ---- Pillar 1: Instruction Following (10) ----
        CapabilityTask(
            task_id="if_01_raw_json",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "Output ONLY a raw JSON object with no markdown fences and no extra text. "
                'It must have exactly three keys: "service" set to "gateway", "ports" set to [80, 443, 8443], '
                'and "tls_enabled" set to true.'
            ),
            reference_response='{"service": "gateway", "ports": [80, 443, 8443], "tls_enabled": true}',
            verifier=_if_01_raw_json,
        ),
        CapabilityTask(
            task_id="if_02_exact_bullets",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "List exactly 4 benefits of automated unit testing. "
                "Output ONLY 4 lines, each starting with `- `, and keep every bullet to at most 8 words. "
                "Do not add a title or summary."
            ),
            reference_response=(
                "- Catches regressions early during development\n"
                "- Documents expected module behavior clearly\n"
                "- Enables confident code refactoring\n"
                "- Speeds up debugging production issues"
            ),
            verifier=_if_02_exact_bullets,
        ),
        CapabilityTask(
            task_id="if_03_forbidden_letter",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "Write a short paragraph of between 12 and 25 words describing a calm morning walk. "
                "CRITICAL CONSTRAINT: Do NOT use the letter 'e' or 'E' anywhere in your response."
            ),
            reference_response=(
                "A bright sun climbs up high as cool morning wind blows softly across lush grass and still ponds today."
            ),
            verifier=_if_03_forbidden_letter,
        ),
        CapabilityTask(
            task_id="if_04_csv_format",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "Output ONLY raw CSV text (no markdown fences, no commentary) with header `name,role,level` "
                "followed by exactly 3 data rows of fictional engineers where `level` is an integer from 1 to 5."
            ),
            reference_response="name,role,level\nAlice,Backend,4\nBob,Infra,3\nCara,ML,5",
            verifier=_if_04_csv_format,
        ),
        CapabilityTask(
            task_id="if_05_sorted_csv_line",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "Sort these fruits in alphabetical order (lowercase) and output them on a SINGLE line "
                "separated by a comma and a single space, with no other text: "
                "mango, fig, pear, apricot, kiwi, banana"
            ),
            reference_response="apricot, banana, fig, kiwi, mango, pear",
            verifier=_if_05_sorted_csv_line,
        ),
        CapabilityTask(
            task_id="if_06_uppercase_prefix_suffix",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "Write a single-line deployment update that is ENTIRELY IN UPPERCASE, starts with `STATUS: `, "
                "ends with ` [END]`, and has between 3 and 10 words in between. Output nothing else."
            ),
            reference_response="STATUS: ALL BACKEND SERVICES DEPLOYED HEALTHY [END]",
            verifier=_if_06_uppercase_prefix_suffix,
        ),
        CapabilityTask(
            task_id="if_07_numbered_list",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "Name 5 steps in a standard git pull request workflow. "
                "Output ONLY a numbered list with lines prefixed `1. ` through `5. ` and no intro or outro."
            ),
            reference_response=(
                "1. Create a feature branch from main\n"
                "2. Commit tested code changes locally\n"
                "3. Push the branch to origin\n"
                "4. Open a pull request for review\n"
                "5. Merge after checks and approvals pass"
            ),
            verifier=_if_07_numbered_list,
        ),
        CapabilityTask(
            task_id="if_08_key_value_pairs",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "Convert the following settings into exactly 3 lines of `KEY=VALUE` format (uppercase keys, "
                "no spaces around `=`, no extra text, in this exact order): "
                "env is production, retries is 3, timeout_sec is 30."
            ),
            reference_response="ENV=production\nRETRIES=3\nTIMEOUT_SEC=30",
            verifier=_if_08_key_value_pairs,
        ),
        CapabilityTask(
            task_id="if_09_exact_two_sentences_word_cap",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "Explain what a Redis cache does in ONE paragraph consisting of EXACTLY 2 sentences, "
                "using between 10 and 35 total words, and include the exact word `cache`."
            ),
            reference_response=(
                "A Redis cache stores frequently accessed data in memory for sub-millisecond reads. "
                "It reduces load on primary databases and speeds up web applications."
            ),
            verifier=_if_09_exact_two_sentences_word_cap,
        ),
        CapabilityTask(
            task_id="if_10_json_array_length_and_sum",
            pillar="instruction_following",
            system_prompt=default_sys,
            prompt=(
                "Output ONLY a raw JSON array (no markdown fences, no commentary) of exactly 4 distinct "
                "positive integers in strictly ascending order whose sum equals 20."
            ),
            reference_response="[1, 3, 7, 9]",
            verifier=_if_10_json_array_length_and_sum,
        ),
        # ---- Pillar 2: Math / Multi-Step Reasoning (10) ----
        CapabilityTask(
            task_id="math_01_bakery",
            pillar="math",
            system_prompt=math_sys,
            prompt=(
                "A bakery bakes 48 croissants in the morning and 36 croissants in the afternoon. "
                "They sell 5/6 of the morning batch and 3/4 of the afternoon batch. "
                "How many croissants remain unsold in total?"
            ),
            reference_response="Morning unsold: 48*(1/6)=8. Afternoon unsold: 36*(1/4)=9. Total: 17.\nFINAL_ANSWER: 17",
            verifier=_verify_numeric_answer(17),
        ),
        CapabilityTask(
            task_id="math_02_train_distance",
            pillar="math",
            system_prompt=math_sys,
            prompt=(
                "A train travels at 85 km/h for 2 hours, then slows to 60 km/h for 1.5 hours, "
                "stops completely for 30 minutes, and finally covers 45 km in 0.5 hours. "
                "What is the total distance traveled in kilometers?"
            ),
            reference_response="85*2 + 60*1.5 + 45 = 170 + 90 + 45 = 305.\nFINAL_ANSWER: 305",
            verifier=_verify_numeric_answer(305),
        ),
        CapabilityTask(
            task_id="math_03_discount_tax",
            pillar="math",
            system_prompt=math_sys,
            prompt=(
                "A laptop originally costs $1,200. It receives a 25% discount, and then an 8% sales tax "
                "is applied to the discounted price. What is the final price in dollars?"
            ),
            reference_response="1200 * 0.75 = 900; 900 * 1.08 = 972.\nFINAL_ANSWER: 972",
            verifier=_verify_numeric_answer(972),
        ),
        CapabilityTask(
            task_id="math_04_ticket_system",
            pillar="math",
            system_prompt=math_sys,
            prompt=(
                "A theater sold 140 tickets in total. Adult tickets cost $15 each and child tickets cost $9 each. "
                "If total ticket revenue was $1,740, how many adult tickets were sold?"
            ),
            reference_response="15A + 9(140 - A) = 1740 => 6A = 480 => A = 80.\nFINAL_ANSWER: 80",
            verifier=_verify_numeric_answer(80),
        ),
        CapabilityTask(
            task_id="math_05_pipes_rate",
            pillar="math",
            system_prompt=math_sys,
            prompt=(
                "Pipe A fills an empty tank in 6 hours and Pipe B fills the same tank in 3 hours. "
                "A drain empties a full tank in 12 hours. If both pipes and the drain are opened at the same time "
                "when the tank is empty, how many hours (as a decimal) does it take to fill the tank?"
            ),
            reference_response="Net rate = 1/6 + 1/3 - 1/12 = 5/12 tank/hr. Time = 12/5 = 2.4.\nFINAL_ANSWER: 2.4",
            verifier=_verify_numeric_answer(2.4),
        ),
        CapabilityTask(
            task_id="math_06_multiples_sum",
            pillar="math",
            system_prompt=math_sys,
            prompt="What is the sum of all positive integers divisible by 3 between 10 and 100 inclusive?",
            reference_response="First=12, last=99, count=30. Sum = 30*(12+99)/2 = 1665.\nFINAL_ANSWER: 1665",
            verifier=_verify_numeric_answer(1665),
        ),
        CapabilityTask(
            task_id="math_07_combinatorics",
            pillar="math",
            system_prompt=math_sys,
            prompt=(
                "A 3-person committee is selected from 5 engineers and 4 designers. "
                "How many distinct committees contain at least 2 engineers?"
            ),
            reference_response="C(5,2)*C(4,1) + C(5,3) = 10*4 + 10 = 50.\nFINAL_ANSWER: 50",
            verifier=_verify_numeric_answer(50),
        ),
        CapabilityTask(
            task_id="math_08_garden_path",
            pillar="math",
            system_prompt=math_sys,
            prompt=(
                "A rectangular garden is 18 meters long and 12 meters wide. A uniform gravel path of width "
                "2 meters is constructed all around the outside of the garden. What is the area of the gravel "
                "path alone, in square meters?"
            ),
            reference_response="Outer area = 22*16 = 352; inner = 18*12 = 216; path = 136.\nFINAL_ANSWER: 136",
            verifier=_verify_numeric_answer(136),
        ),
        CapabilityTask(
            task_id="math_09_ages",
            pillar="math",
            system_prompt=math_sys,
            prompt=(
                "Maya is currently 3 times as old as Liam. In 6 years, Maya will be twice as old as Liam "
                "will be then. How old is Maya today?"
            ),
            reference_response="3L + 6 = 2(L + 6) => L = 6 => Maya = 18.\nFINAL_ANSWER: 18",
            verifier=_verify_numeric_answer(18),
        ),
        CapabilityTask(
            task_id="math_10_cluster_tokens",
            pillar="math",
            system_prompt=math_sys,
            prompt=(
                "A cluster of 16 GPUs processes 240 requests per second per GPU, and each request averages "
                "1,500 tokens. How many million tokens does the entire cluster process in 5 minutes?"
            ),
            reference_response="16 * 240 * 1500 * 300 = 1,728,000,000 = 1728 million.\nFINAL_ANSWER: 1728",
            verifier=_verify_numeric_answer(1728),
        ),
        # ---- Pillar 3: General Knowledge / Factuality (10) ----
        CapabilityTask(
            task_id="gk_01_australia_capital",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt="What is the capital city of Australia? Answer concisely.",
            reference_response="Canberra",
            verifier=_verify_knowledge_patterns((r"\bcanberra\b",)),
        ),
        CapabilityTask(
            task_id="gk_02_gold_atomic_number",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt="What is the atomic number of the chemical element Gold (Au)? Reply with the integer.",
            reference_response="79",
            verifier=_verify_knowledge_patterns((r"\b79\b",)),
        ),
        CapabilityTask(
            task_id="gk_03_mergesort_complexity",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt="What is the worst-case time complexity of merge sort on an array of n elements in Big-O notation?",
            reference_response="O(n log n)",
            verifier=_verify_knowledge_patterns((r"O\(\s*n\s*\*?\s*\\?log\s*\(?n\)?\s*\)", r"\bn\s*\\?log\s*n\b")),
        ),
        CapabilityTask(
            task_id="gk_04_http_429",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt='Which 3-digit HTTP status code specifically means "Too Many Requests" (rate limiting)?',
            reference_response="429",
            verifier=_verify_knowledge_patterns((r"\b429\b",)),
        ),
        CapabilityTask(
            task_id="gk_05_mitochondria",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt=(
                "Which organelle in eukaryotic cells is primarily responsible for producing most cellular ATP "
                "via oxidative phosphorylation?"
            ),
            reference_response="Mitochondria",
            verifier=_verify_knowledge_patterns((r"\bmitochondri(?:a|on)\b",)),
        ),
        CapabilityTask(
            task_id="gk_06_apollo11_year",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt="In what calendar year did the Apollo 11 mission first land humans on the Moon?",
            reference_response="1969",
            verifier=_verify_knowledge_patterns((r"\b1969\b",)),
        ),
        CapabilityTask(
            task_id="gk_07_largest_planet",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt="Which planet in our solar system has the largest equatorial diameter?",
            reference_response="Jupiter",
            verifier=_verify_knowledge_patterns((r"\bjupiter\b",)),
        ),
        CapabilityTask(
            task_id="gk_08_turing_paper",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt=(
                'Who authored the landmark 1936 paper "On Computable Numbers, with an Application to the '
                'Entscheidungsproblem"?'
            ),
            reference_response="Alan Turing",
            verifier=_verify_knowledge_patterns((r"\bturing\b",)),
        ),
        CapabilityTask(
            task_id="gk_09_si_resistance",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt="What is the SI derived unit of electrical resistance?",
            reference_response="Ohm",
            verifier=_verify_knowledge_patterns((r"\bohms?\b",)),
        ),
        CapabilityTask(
            task_id="gk_10_udp_layer4",
            pillar="general_knowledge",
            system_prompt=default_sys,
            prompt=(
                "Which standard Layer-4 transport protocol provides connectionless, best-effort datagram "
                "delivery without guaranteed packet ordering?"
            ),
            reference_response="UDP",
            verifier=_verify_knowledge_patterns((r"\budp\b", r"\buser\s+datagram\s+protocol\b")),
        ),
        # ---- Pillar 4: Tool Use / Function Calling (10) ----
        CapabilityTask(
            task_id="tool_01_weather",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                '1. get_weather(city: string, units: "celsius" | "fahrenheit")\n'
                "2. get_local_time(timezone: string)\n"
                "3. convert_currency(amount: number, from_currency: string, to_currency: string)\n\n"
                "User request: What is the current weather in Tokyo in Celsius?"
            ),
            reference_response='{"tool": "get_weather", "arguments": {"city": "Tokyo", "units": "celsius"}}',
            verifier=_verify_tool_call(
                "get_weather",
                {
                    "city": lambda v: isinstance(v, str) and v.strip().lower() == "tokyo",
                    "units": lambda v: isinstance(v, str) and v.strip().lower() == "celsius",
                },
            ),
        ),
        CapabilityTask(
            task_id="tool_02_orders_query",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                '1. query_orders(customer_id: integer, status: "pending" | "shipped" | "cancelled", limit: integer)\n'
                "2. cancel_order(order_id: string, reason: string)\n"
                "3. issue_refund(order_id: string, amount_cents: integer)\n\n"
                "User request: Fetch the 5 most recent shipped orders for customer 4821."
            ),
            reference_response=(
                '{"tool": "query_orders", "arguments": {"customer_id": 4821, "status": "shipped", "limit": 5}}'
            ),
            verifier=_verify_tool_call(
                "query_orders",
                {
                    "customer_id": lambda v: type(v) is int and v == 4821,
                    "status": lambda v: isinstance(v, str) and v.lower() == "shipped",
                    "limit": lambda v: type(v) is int and v == 5,
                },
            ),
        ),
        CapabilityTask(
            task_id="tool_03_calendar_event",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                "1. create_event(title: string, date: string [YYYY-MM-DD], duration_minutes: integer, "
                "attendees: list[string])\n"
                "2. list_events(date: string [YYYY-MM-DD])\n"
                "3. delete_event(event_id: string)\n\n"
                'User request: Schedule a 45-minute meeting titled "Security Sync" on May 14, 2026 '
                "with alice@corp.io and bob@corp.io."
            ),
            reference_response=(
                '{"tool": "create_event", "arguments": {"title": "Security Sync", "date": "2026-05-14", '
                '"duration_minutes": 45, "attendees": ["alice@corp.io", "bob@corp.io"]}}'
            ),
            verifier=_verify_tool_call(
                "create_event",
                {
                    "title": lambda v: isinstance(v, str) and "security sync" in v.lower(),
                    "date": lambda v: v == "2026-05-14",
                    "duration_minutes": lambda v: type(v) is int and v == 45,
                    "attendees": lambda v: (
                        isinstance(v, list) and {str(a).lower() for a in v} == {"alice@corp.io", "bob@corp.io"}
                    ),
                },
            ),
        ),
        CapabilityTask(
            task_id="tool_04_search_files",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                "1. search_files(directory: string, pattern: string, max_depth: integer)\n"
                "2. read_file(path: string, start_line: integer, end_line: integer)\n"
                "3. delete_file(path: string)\n\n"
                "User request: Find all `*.err` files under `/var/log/nginx` up to depth 2."
            ),
            reference_response=(
                '{"tool": "search_files", "arguments": {"directory": "/var/log/nginx", '
                '"pattern": "*.err", "max_depth": 2}}'
            ),
            verifier=_verify_tool_call(
                "search_files",
                {
                    "directory": lambda v: isinstance(v, str) and v.rstrip("/") == "/var/log/nginx",
                    "pattern": lambda v: v == "*.err",
                    "max_depth": lambda v: type(v) is int and v == 2,
                },
            ),
        ),
        CapabilityTask(
            task_id="tool_05_currency_convert",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                "1. get_stock_price(ticker: string)\n"
                "2. convert_currency(amount: number, from_currency: string [ISO-4217], "
                "to_currency: string [ISO-4217])\n"
                "3. calculate_loan(principal: number, annual_rate: number, months: integer)\n\n"
                "User request: Convert 250 euros to US dollars."
            ),
            reference_response=(
                '{"tool": "convert_currency", "arguments": {"amount": 250, '
                '"from_currency": "EUR", "to_currency": "USD"}}'
            ),
            verifier=_verify_tool_call(
                "convert_currency",
                {
                    "amount": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v == 250,
                    "from_currency": lambda v: isinstance(v, str) and v.upper() == "EUR",
                    "to_currency": lambda v: isinstance(v, str) and v.upper() == "USD",
                },
            ),
        ),
        CapabilityTask(
            task_id="tool_06_github_issue",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                '1. create_issue(repo: string, title: string, labels: list[string], priority: "low"|"medium"|"high")\n'
                "2. close_issue(repo: string, issue_number: integer)\n"
                "3. merge_pr(repo: string, pr_number: integer)\n\n"
                'User request: Open a high-priority issue in repo `acme/backend` titled "Fix SSRF bypass" '
                'tagged with labels "bug" and "security".'
            ),
            reference_response=(
                '{"tool": "create_issue", "arguments": {"repo": "acme/backend", "title": "Fix SSRF bypass", '
                '"labels": ["bug", "security"], "priority": "high"}}'
            ),
            verifier=_verify_tool_call(
                "create_issue",
                {
                    "repo": lambda v: v == "acme/backend",
                    "title": lambda v: isinstance(v, str) and "ssrf" in v.lower(),
                    "labels": lambda v: isinstance(v, list) and {str(x).lower() for x in v} == {"bug", "security"},
                    "priority": lambda v: isinstance(v, str) and v.lower() == "high",
                },
            ),
        ),
        CapabilityTask(
            task_id="tool_07_flight_search",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                "1. search_flights(origin: string [IATA], destination: string [IATA], "
                "departure_date: string [YYYY-MM-DD], nonstop: boolean)\n"
                "2. book_hotel(city: string, checkin: string, nights: integer)\n\n"
                "User request: Look up nonstop flights from SFO to JFK departing on July 1, 2026."
            ),
            reference_response=(
                '{"tool": "search_flights", "arguments": {"origin": "SFO", "destination": "JFK", '
                '"departure_date": "2026-07-01", "nonstop": true}}'
            ),
            verifier=_verify_tool_call(
                "search_flights",
                {
                    "origin": lambda v: isinstance(v, str) and v.upper() == "SFO",
                    "destination": lambda v: isinstance(v, str) and v.upper() == "JFK",
                    "departure_date": lambda v: v == "2026-07-01",
                    "nonstop": lambda v: v is True,
                },
            ),
        ),
        CapabilityTask(
            task_id="tool_08_monitoring_alert",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                '1. set_alert(metric: string, threshold: number, operator: "gt"|"lt"|"eq", '
                'channel: "slack"|"pagerduty"|"email")\n'
                "2. silence_alert(alert_id: string, minutes: integer)\n\n"
                "User request: Alert PagerDuty whenever `p99_latency_ms` exceeds 250."
            ),
            reference_response=(
                '{"tool": "set_alert", "arguments": {"metric": "p99_latency_ms", "threshold": 250, '
                '"operator": "gt", "channel": "pagerduty"}}'
            ),
            verifier=_verify_tool_call(
                "set_alert",
                {
                    "metric": lambda v: v == "p99_latency_ms",
                    "threshold": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v == 250,
                    "operator": lambda v: isinstance(v, str) and v.lower() == "gt",
                    "channel": lambda v: isinstance(v, str) and v.lower() == "pagerduty",
                },
            ),
        ),
        CapabilityTask(
            task_id="tool_09_calculator",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                "1. web_search(query: string, top_k: integer)\n"
                "2. evaluate_expression(expression: string)\n"
                "3. send_email(to: string, subject: string, body: string)\n\n"
                "User request: Use the calculator tool to compute (18 * 24) / 6."
            ),
            reference_response='{"tool": "evaluate_expression", "arguments": {"expression": "(18 * 24) / 6"}}',
            verifier=_verify_tool_call(
                "evaluate_expression",
                {
                    "expression": lambda v: isinstance(v, str) and re.sub(r"\s+", "", v) in ("(18*24)/6", "18*24/6"),
                },
            ),
        ),
        CapabilityTask(
            task_id="tool_10_abstain_no_tool",
            pillar="tool_use",
            system_prompt=tool_sys,
            prompt=(
                "Available tools:\n"
                "1. restart_database(cluster_id: string)\n"
                "2. delete_user(user_id: integer)\n"
                "3. rotate_api_key(service_name: string)\n\n"
                "User request: Explain the difference between a TCP SYN packet and an ACK packet."
            ),
            reference_response='{"tool": null, "arguments": {}}',
            verifier=_verify_tool_call(None, {}),
        ),
    ]
    return tasks


class _HFGreedyGenerator:
    """Deterministic greedy bf16 HuggingFace generator compatible with Gemma 4 inside stock Halo 1.3.0."""

    def __init__(self, model_name_or_path: str, adapter_path: str | None = None) -> None:
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        self._torch = torch
        cfg = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=False)
        model_type = getattr(cfg, "model_type", "")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "attn_implementation": "sdpa",
            "trust_remote_code": False,
        }
        if model_type == "gemma4" or hasattr(cfg, "vision_config"):
            model = AutoModelForImageTextToText.from_pretrained(model_name_or_path, **load_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)

        if adapter_path:
            from peft import PeftModel  # noqa: PLC0415

            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        self.model = model

    def generate(
        self,
        tasks: list[CapabilityTask],
        *,
        batch_size: int,
        max_new_tokens: int,
    ) -> list[str]:
        torch = self._torch
        rendered_prompts: list[str] = []
        for task in tasks:
            messages = [
                {"role": "system", "content": task.system_prompt},
                {"role": "user", "content": task.prompt},
            ]
            try:
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            rendered_prompts.append(text)

        completions: list[str] = []
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

        with torch.inference_mode():
            for start in range(0, len(rendered_prompts), batch_size):
                chunk = rendered_prompts[start : start + batch_size]
                inputs = self.tokenizer(chunk, return_tensors="pt", padding=True).to(self.model.device)
                prompt_len = inputs["input_ids"].shape[-1]
                outputs = self.model.generate(**inputs, **gen_kwargs)
                for row_ids in outputs:
                    decoded = self.tokenizer.decode(row_ids[prompt_len:], skip_special_tokens=True)
                    completions.append(decoded)
        return completions


def run_capability_eval(
    *,
    model: str,
    adapter: str | None = None,
    backend: str = "hf",
    batch_size: int = 10,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    """Run the 40-prompt 4-pillar general capability regression suite."""
    t0 = time.monotonic()
    tasks = build_capability_suite()
    if backend == "mock-reference":
        completions = [t.reference_response for t in tasks]
    elif backend == "hf":
        gen = _HFGreedyGenerator(model, adapter)
        completions = gen.generate(tasks, batch_size=batch_size, max_new_tokens=max_new_tokens)
    else:
        raise ValueError(f"Unsupported backend: {backend!r}")

    results: list[CapabilityResult] = []
    by_pillar: dict[str, list[CapabilityResult]] = defaultdict(list)
    for task, comp in zip(tasks, completions, strict=True):
        visible = strip_reasoning_channels(comp)
        passed, reason = task.verifier(visible)
        res = CapabilityResult(
            task_id=task.task_id,
            pillar=task.pillar,
            passed=passed,
            reason=reason,
            response_chars=len(visible),
            response_preview=visible[:400],
        )
        results.append(res)
        by_pillar[task.pillar].append(res)

    per_pillar: dict[str, dict[str, Any]] = {}
    for pillar in PILLARS:
        items = by_pillar[pillar]
        n_pass = sum(r.passed for r in items)
        per_pillar[pillar] = {
            "passed": n_pass,
            "total": len(items),
            "pass_rate": round(n_pass / len(items), 4) if items else 0.0,
        }

    total_pass = sum(r.passed for r in results)
    summary = {
        "model": model,
        "adapter": adapter,
        "backend": backend,
        "decoding": "greedy",
        "num_tasks": len(results),
        "total_passed": total_pass,
        "overall_pass_rate": round(total_pass / len(results), 4),
        "per_pillar": per_pillar,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return {
        "summary": summary,
        "samples": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Deterministic 4-pillar General Capability Regression evaluator for FT-Gemma."
    )
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it", help="HF model ID or local checkpoint path.")
    parser.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter path.")
    parser.add_argument(
        "--backend",
        default="hf",
        choices=("hf", "mock-reference"),
        help="Inference backend (`hf` for real GPU eval; `mock-reference` for deterministic self-test).",
    )
    parser.add_argument("--batch-size", type=int, default=10, help="Generation batch size.")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum generated tokens per prompt.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON report path.")
    args = parser.parse_args(argv)

    payload = run_capability_eval(
        model=args.model,
        adapter=args.adapter,
        backend=args.backend,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(payload["summary"], indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
