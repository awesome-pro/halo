"""Non-ceiling 4-pillar Hard General Capability Evaluator for FT-Gemma (~180 deterministic items, zero API tokens).

Designed to avoid ceiling effects (unlike the 40-item sanity suite where Base scores 100%) across 4 pillars:
  1. math                  (n=60 from pinned `openai/gsm8k` main@test; 50-item embedded multi-step fallback if offline)
  2. instruction_following (n=40 IFEval-style stacked 3-5 simultaneous programmatic constraints)
  3. general_knowledge     (n=40 graduate/systems-engineering CS & STEM multi-step MCQA items)
  4. tool_use              (n=40 8-tool enterprise schemas: nested args, optional traps, multi-step chains, clarifications)

Supports `--backend vllm` (via `--vllm-url` / `VLLM_SERVER_URL`), `--backend hf`, and `--backend mock-reference`.

Usage:
    VLLM_SERVER_URL=http://127.0.0.1:8000 python projects/ft_gemma/eval_general_capability_hard.py \
      --model abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code \
      --backend vllm \
      --output general_cap_hard_report.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

from projects.ft_gemma.eval_model import _chat_completion_vllm_http, resolve_vllm_server_url  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT = Path("general_cap_hard_report.json")
PILLARS: tuple[str, ...] = (
    "math",
    "instruction_following",
    "general_knowledge",
    "tool_use",
)

_THOUGHT_BLOCK_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json|csv|tsv|text|yaml|ini|markdown)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_FINAL_NUM_RE = re.compile(
    r"(?:FINAL_ANSWER\s*:|####)\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_BOXED_NUM_RE = re.compile(r"\\boxed\{\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}")
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_MCQA_FINAL_RE = re.compile(r"FINAL_ANSWER\s*:\s*\(?([A-D])\)?\b", re.IGNORECASE)
_MCQA_FALLBACK_RE = re.compile(r"(?:answer(?:\s+is)?|option)\s*:?\s*\(?([A-D])\)?\b", re.IGNORECASE)


@dataclass(frozen=True)
class HardCapabilityTask:
    """One deterministic non-ceiling capability benchmark item."""

    task_id: str
    pillar: str
    prompt: str
    system_prompt: str
    reference_response: str
    verifier: Callable[[str], tuple[bool, str]]


@dataclass(frozen=True)
class HardCapabilityResult:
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


def _extract_json_object(text: str) -> tuple[Any | None, str | None]:
    cleaned = text.strip()
    fence = _CODE_FENCE_RE.search(cleaned)
    candidate = fence.group(1).strip() if fence else cleaned
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1]), None
            except json.JSONDecodeError as exc:
                return None, f"json_decode_error:{exc.msg}"
        return None, "no_json_object_found"


def _verify_numeric(expected: float, tol: float = 1e-6) -> Callable[[str], tuple[bool, str]]:
    def _check(response: str) -> tuple[bool, str]:
        m = _FINAL_NUM_RE.search(response)
        raw = m.group(1) if m else None
        if raw is None:
            b = _BOXED_NUM_RE.findall(response)
            if b:
                raw = b[-1]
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


def _verify_mcqa(expected_letter: str) -> Callable[[str], tuple[bool, str]]:
    target = expected_letter.strip().upper()

    def _check(response: str) -> tuple[bool, str]:
        matches = _MCQA_FINAL_RE.findall(response)
        if matches:
            got = matches[-1].upper()
            return (got == target, f"matched:{got}" if got == target else f"expected={target},got={got}")
        fb = _MCQA_FALLBACK_RE.findall(response)
        if fb:
            got = fb[-1].upper()
            return (got == target, f"matched:{got}" if got == target else f"expected={target},got={got}")
        stripped = response.strip().upper()
        if stripped in ("A", "B", "C", "D"):
            return (
                stripped == target,
                f"matched:{stripped}" if stripped == target else f"expected={target},got={stripped}",
            )
        return False, "no_choice_extracted"

    return _check


# ===========================================================================
# Pillar 1: Math (GSM8K main@test first 60, with 50-item embedded fallback)
# ===========================================================================

_MATH_SYS = (
    "You are a precise mathematical problem solver. Work step by step and finish with a final line "
    "`FINAL_ANSWER: <number>` containing only the exact numeric answer."
)

# 50 genuinely challenging multi-step math problems used when offline or `--offline-math` is set.
_EMBEDDED_HARD_MATH: tuple[tuple[str, str, float], ...] = (
    (
        "math_fb_01",
        "A cistern has two inlet pipes filling it in 12 and 18 minutes respectively, and a leak emptying it in 36 minutes. If all three are open together, how many minutes does it take to fill an empty cistern?",
        9.0,
    ),
    (
        "math_fb_02",
        "How many 4-digit positive integers have all digits strictly increasing from left to right (e.g., 1359)?",
        126.0,
    ),
    (
        "math_fb_03",
        "A store marks up wholesale cost by 40%, then offers a 15% seasonal discount, and finally adds a 10% tax. If the final price is $261.80, what was the original wholesale cost in dollars?",
        200.0,
    ),
    ("math_fb_04", "Find the remainder when 7^100 is divided by 13.", 9.0),
    (
        "math_fb_05",
        "In a class of 120 students, 72 take Algorithms, 64 take Systems, and 48 take Security. 30 take both Algorithms and Systems, 25 take Algorithms and Security, 22 take Systems and Security, and 12 take all three. How many students take NONE of the three courses?",
        1.0,
    ),
    (
        "math_fb_06",
        "Two trains start 420 km apart and move toward each other at 65 km/h and 75 km/h. A drone starts at the first train and flies back and forth between them at 110 km/h until they meet. What total distance in km does the drone fly?",
        330.0,
    ),
    (
        "math_fb_07",
        "What is the sum of the first 25 terms of the arithmetic progression whose 4th term is 17 and 11th term is 45?",
        1325.0,
    ),
    (
        "math_fb_08",
        "A fair 6-sided die is rolled twice. How many of the 36 equally likely ordered pairs have a sum of at least 9?",
        10.0,
    ),
    (
        "math_fb_09",
        "A 60-liter solution is 25% acid. How many liters of pure acid must be added to raise the concentration to 40%?",
        15.0,
    ),
    ("math_fb_10", "How many trailing zeros are in 125! (125 factorial)?", 31.0),
    (
        "math_fb_11",
        "The sum of two numbers is 47 and their product is 510. What is the positive difference between the two numbers?",
        13.0,
    ),
    (
        "math_fb_12",
        "A regular polygon has interior angles each measuring 156 degrees. How many diagonals does this polygon have?",
        90.0,
    ),
    ("math_fb_13", "If x + 1/x = 5, what is the value of x^3 + 1/x^3?", 110.0),
    ("math_fb_14", "How many positive divisors does 720 have?", 30.0),
    (
        "math_fb_15",
        "A rectangular box has face areas 24, 32, and 48 square centimeters. What is its volume in cubic centimeters?",
        192.0,
    ),
    (
        "math_fb_16",
        "An investor splits $10,000 between Account A at 5% simple annual interest and Account B at 8% simple annual interest. After 1 year total interest is $695. How many dollars were placed in Account B?",
        6500.0,
    ),
    ("math_fb_17", "In how many distinct ways can the letters of the word `STATISTICS` be arranged?", 50400.0),
    (
        "math_fb_18",
        "A boat travels 36 km downstream in 2 hours and 36 km upstream in 3 hours. What is the speed of the current in km/h?",
        3.0,
    ),
    (
        "math_fb_19",
        "What is the smallest positive integer n such that n leaves remainder 2 when divided by 3, remainder 3 when divided by 5, and remainder 2 when divided by 7?",
        23.0,
    ),
    (
        "math_fb_20",
        "A geometric sequence has first term 3 and common ratio 2. What is the sum of its first 10 terms?",
        3069.0,
    ),
    (
        "math_fb_21",
        "A cylindrical water tank has radius 7 meters and height 10 meters. Using pi = 22/7, what is its volume in cubic meters?",
        1540.0,
    ),
    (
        "math_fb_22",
        "Twelve teams play a round-robin tournament where every pair of teams plays each other exactly twice. How many total games are played?",
        132.0,
    ),
    ("math_fb_23", "If 3^(2x - 1) = 243, what is x?", 3.0),
    (
        "math_fb_24",
        "A factory's output increases by 20% in Year 1, decreases by 10% in Year 2, and increases by 25% in Year 3. If initial output was 800 units, what is output after Year 3?",
        1080.0,
    ),
    ("math_fb_25", "How many integers from 1 to 1000 inclusive are divisible by 4 or 6, but NOT by 12?", 250.0),
    ("math_fb_26", "A right triangle has legs of lengths 9 and 40. What is the perimeter of the triangle?", 90.0),
    (
        "math_fb_27",
        "Six people sit around a circular table. Two specific people Alice and Bob must sit next to each other. How many distinct circular seatings (up to rotation) exist?",
        48.0,
    ),
    ("math_fb_28", "Solve for the positive integer n where C(n, 2) + C(n, 3) = 84.", 8.0),
    (
        "math_fb_29",
        "A car averages 40 mph for the first half of a 240-mile trip and 60 mph for the second half of the distance. What is the average speed for the entire trip in mph?",
        48.0,
    ),
    ("math_fb_30", "If log_2(x) + log_2(x - 6) = 4, what is the real value of x?", 8.0),
    (
        "math_fb_31",
        "A bag has 5 red and 7 blue marbles. Three marbles are drawn without replacement. How many distinct 3-marble subsets contain at least 2 red marbles?",
        80.0,
    ),
    ("math_fb_32", "What is the sum of all interior angles (in degrees) of a 14-sided convex polygon?", 2160.0),
    (
        "math_fb_33",
        "A worker completes a job in 15 days alone, and a second worker completes it in 10 days alone. They work together for 4 days, then the first worker finishes alone. How many additional days does the first worker need?",
        5.0,
    ),
    ("math_fb_34", "Find the sum of the infinite geometric series 12 + 4 + 4/3 + 4/9 + ...", 18.0),
    ("math_fb_35", "What is the greatest common divisor (GCD) of 2772 and 1980?", 396.0),
    (
        "math_fb_36",
        "A clock shows 3:20. What is the acute angle in degrees between the hour hand and the minute hand?",
        20.0,
    ),
    ("math_fb_37", "How many 5-bit binary strings contain NO two consecutive 1s?", 13.0),
    ("math_fb_38", "If 2a + 3b = 29 and 5a - 2b = 6, what is a + b?", 11.0),
    (
        "math_fb_39",
        "A server farm consumes 12 kW during peak hours (8 hours/day) and 5 kW during off-peak hours (16 hours/day). At $0.15 per kWh, what is the electricity bill for a 30-day month in dollars?",
        792.0,
    ),
    (
        "math_fb_40",
        "In an examination, a student scores +4 for each correct answer and -1 for each wrong answer. Answering all 60 questions gives a score of 165. How many questions were answered correctly?",
        45.0,
    ),
    ("math_fb_41", "What is the coefficient of x^3 in the expansion of (2x + 1)^5?", 80.0),
    ("math_fb_42", "A cube has total surface area 294 square cm. What is its volume in cubic cm?", 343.0),
    (
        "math_fb_43",
        "The average of 9 numbers is 24. When one number is removed, the average of the remaining 8 numbers becomes 22. What was the removed number?",
        40.0,
    ),
    ("math_fb_44", "How many lattice paths move only Right or Up from (0, 0) to (6, 4)?", 210.0),
    (
        "math_fb_45",
        "A palindrome is a positive integer reading the same forward and backward. How many 5-digit decimal palindromes exist?",
        900.0,
    ),
    ("math_fb_46", "If f(x) = 3x - 2 and g(x) = x^2 + 1, what is f(g(4)) - g(f(4))?", -52.0),
    ("math_fb_47", "What is the sum of the cubes of the first 10 positive integers (1^3 + 2^3 + ... + 10^3)?", 3025.0),
    (
        "math_fb_48",
        "Two fair coins and one fair 6-sided die are tossed. How many equally likely outcomes show at least one Head AND an even die number?",
        9.0,
    ),
    ("math_fb_49", "A trapezoid has parallel sides of length 14 and 22, and area 162. What is its height?", 9.0),
    ("math_fb_50", "What is the sum of all prime numbers strictly between 50 and 80?", 463.0),
)


def _parse_gsm8k_gold(answer_text: str) -> float:
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", answer_text)
    if not m:
        raise ValueError(f"Could not parse GSM8K gold answer: {answer_text[-80:]!r}")
    return float(m.group(1).replace(",", ""))


def build_math_tasks(*, count: int = 60, offline_only: bool = False) -> tuple[list[HardCapabilityTask], str]:
    """Load first `count` items from `openai/gsm8k` main@test, falling back to embedded 50-item suite if offline."""
    if not offline_only:
        try:
            from datasets import load_dataset  # noqa: PLC0415

            ds = load_dataset("openai/gsm8k", "main", split="test")
            tasks: list[HardCapabilityTask] = []
            for idx in range(min(count, len(ds))):
                row = ds[idx]
                gold = _parse_gsm8k_gold(str(row["answer"]))
                gold_str = str(int(gold)) if gold.is_integer() else str(gold)
                tasks.append(
                    HardCapabilityTask(
                        task_id=f"gsm8k_test_{idx:03d}",
                        pillar="math",
                        system_prompt=_MATH_SYS,
                        prompt=str(row["question"]).strip(),
                        reference_response=f"FINAL_ANSWER: {gold_str}",
                        verifier=_verify_numeric(gold),
                    )
                )
            return tasks, "openai/gsm8k:main@test"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load openai/gsm8k (%s); using embedded 50-item hard math fallback.", exc)

    fallback_tasks: list[HardCapabilityTask] = []
    for tid, question, gold in _EMBEDDED_HARD_MATH[:count]:
        gold_str = str(int(gold)) if float(gold).is_integer() else str(gold)
        fallback_tasks.append(
            HardCapabilityTask(
                task_id=tid,
                pillar="math",
                system_prompt=_MATH_SYS,
                prompt=question,
                reference_response=f"FINAL_ANSWER: {gold_str}",
                verifier=_verify_numeric(gold),
            )
        )
    return fallback_tasks, "embedded_hard_math_50"


# ===========================================================================
# Pillar 2: Hard Multi-Constraint Instruction Following (n=40)
# ===========================================================================

_IF_SYS = "You are an exact instruction-following assistant. Satisfy EVERY single formatting, lexical, and structural constraint simultaneously."


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?]+", text.strip()) if s.strip()]


def _make_lipogram_verifier(
    forbidden_letter: str,
    *,
    min_words: int,
    max_words: int,
    exact_sentences: int,
    required_words: tuple[str, ...] = (),
    no_commas: bool = False,
) -> Callable[[str], tuple[bool, str]]:
    fl = forbidden_letter.lower()

    def _check(resp: str) -> tuple[bool, str]:
        txt = resp.strip()
        if "\n" in txt:
            return False, "must_be_single_paragraph"
        if fl in txt.lower():
            return False, f"contains_forbidden_letter:{fl}"
        if no_commas and "," in txt:
            return False, "contains_forbidden_comma"
        ws = _words(txt)
        if not (min_words <= len(ws) <= max_words):
            return False, f"word_count:{len(ws)}_outside_[{min_words},{max_words}]"
        sents = _sentences(txt)
        if len(sents) != exact_sentences:
            return False, f"sentences:{len(sents)}!=expected_{exact_sentences}"
        low = txt.lower()
        for req in required_words:
            if req.lower() not in low:
                return False, f"missing_required_word:{req}"
        return True, "ok"

    return _check


def _make_acrostic_verifier(
    word: str,
    *,
    min_words_per_line: int,
    max_words_per_line: int,
    no_markdown_prefix: bool = True,
    forbidden_char: str | None = None,
) -> Callable[[str], tuple[bool, str]]:
    target = word.upper()

    def _check(resp: str) -> tuple[bool, str]:
        lines = [ln.strip() for ln in resp.strip().splitlines() if ln.strip()]
        if len(lines) != len(target):
            return False, f"line_count:{len(lines)}!={len(target)}"
        if forbidden_char and forbidden_char.lower() in resp.lower():
            return False, f"contains_forbidden:{forbidden_char}"
        for idx, (ln, ch) in enumerate(zip(lines, target, strict=True)):
            if no_markdown_prefix and (ln[0] in "-*#" or ln[0].isdigit()):
                return False, f"forbidden_list_prefix_line_{idx + 1}"
            if ln[0].upper() != ch:
                return False, f"line_{idx + 1}_starts_with_{ln[0]!r}_expected_{ch!r}"
            wc = len(_words(ln))
            if not (min_words_per_line <= wc <= max_words_per_line):
                return False, f"line_{idx + 1}_words:{wc}"
        return True, "ok"

    return _check


def _make_json_schema_verifier(
    check_fn: Callable[[Any, str], tuple[bool, str]],
    *,
    forbid_fences: bool = True,
    exact_key_order: tuple[str, ...] | None = None,
) -> Callable[[str], tuple[bool, str]]:
    def _check(resp: str) -> tuple[bool, str]:
        raw = resp.strip()
        if forbid_fences and "```" in raw:
            return False, "markdown_fence_forbidden"
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            return False, f"invalid_json:{exc.msg}"
        if exact_key_order is not None and (not isinstance(obj, dict) or tuple(obj.keys()) != exact_key_order):
            return False, f"key_order_mismatch:{list(obj.keys()) if isinstance(obj, dict) else type(obj).__name__}"
        return check_fn(obj, raw)

    return _check


def _make_sections_verifier(
    delimiter: str,
    expected_paragraphs: int,
    *,
    sentences_per_para: int,
    min_words_per_para: int,
    max_words_per_para: int,
    required_substring: str | None = None,
    forbid_exclamation: bool = False,
) -> Callable[[str], tuple[bool, str]]:
    def _check(resp: str) -> tuple[bool, str]:
        raw = resp.strip()
        if forbid_exclamation and "!" in raw:
            return False, "exclamation_forbidden"
        parts = [p.strip() for p in raw.split(delimiter) if p.strip()]
        if len(parts) != expected_paragraphs:
            return False, f"sections:{len(parts)}!={expected_paragraphs}"
        for i, p in enumerate(parts, start=1):
            sents = _sentences(p)
            if len(sents) != sentences_per_para:
                return False, f"section_{i}_sentences:{len(sents)}!={sentences_per_para}"
            wc = len(_words(p))
            if not (min_words_per_para <= wc <= max_words_per_para):
                return False, f"section_{i}_words:{wc}"
        if required_substring and required_substring.lower() not in raw.lower():
            return False, f"missing_required:{required_substring}"
        return True, "ok"

    return _check


def build_hard_if_tasks() -> list[HardCapabilityTask]:
    """Return 40 IFEval-style stacked multi-constraint instruction-following tasks."""
    tasks: list[HardCapabilityTask] = [
        # 1-6: Stacked Lipograms (forbidden letter + exact sentences + word band + keyword + no commas)
        HardCapabilityTask(
            task_id="hif_01_lipogram_e_2sent",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a SINGLE paragraph about mountain hiking with ALL of these constraints:\n"
                "1. Do NOT use the letter 'e' or 'E' anywhere.\n"
                "2. Use EXACTLY 2 sentences.\n"
                "3. Total word count must be between 18 and 28 words.\n"
                "4. Include the word `trail`.\n"
                "5. Do NOT use any commas."
            ),
            reference_response=(
                "High rocky crags glow bright at dawn as our narrow trail climbs past tall dark firs. "
                "Cool crisp air fills my lungs with calm joy today."
            ),
            verifier=_make_lipogram_verifier(
                "e", min_words=18, max_words=28, exact_sentences=2, required_words=("trail",), no_commas=True
            ),
        ),
        HardCapabilityTask(
            task_id="hif_02_lipogram_a_2sent",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a SINGLE paragraph about winter coding with ALL of these constraints:\n"
                "1. Do NOT use the letter 'a' or 'A' anywhere.\n"
                "2. Use EXACTLY 2 sentences.\n"
                "3. Total word count must be between 16 and 26 words.\n"
                "4. Include the word `python`.\n"
                "5. Do NOT use any commas."
            ),
            reference_response=(
                "Snow drifts outside my quiet room while I write solid python modules with strict unit checks. "
                "Strong hot coffee keeps my focus crisp through midnight."
            ),
            verifier=_make_lipogram_verifier(
                "a", min_words=16, max_words=26, exact_sentences=2, required_words=("python",), no_commas=True
            ),
        ),
        HardCapabilityTask(
            task_id="hif_03_lipogram_s_3sent",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a SINGLE paragraph about library reading with ALL of these constraints:\n"
                "1. Do NOT use the letter 's' or 'S' anywhere.\n"
                "2. Use EXACTLY 3 sentences.\n"
                "3. Total word count must be between 20 and 32 words.\n"
                "4. Include the word `book`.\n"
                "5. Do NOT use any commas."
            ),
            reference_response=(
                "Quiet hall lighting welcomed every calm reader into row four. "
                "I opened a thick green book about ancient marine biology. "
                "Time drifted gently until twilight arrived."
            ),
            verifier=_make_lipogram_verifier(
                "s", min_words=20, max_words=32, exact_sentences=3, required_words=("book",), no_commas=True
            ),
        ),
        HardCapabilityTask(
            task_id="hif_04_lipogram_t_2sent",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a SINGLE paragraph about ocean waves with ALL of these constraints:\n"
                "1. Do NOT use the letter 't' or 'T' anywhere.\n"
                "2. Use EXACTLY 2 sentences.\n"
                "3. Total word count must be between 15 and 25 words.\n"
                "4. Include the word `blue`.\n"
                "5. Do NOT use any commas."
            ),
            reference_response=(
                "Deep blue swells roll across clean warm sand under glowing silver clouds near dawn. "
                "Sea birds glide slowly above calm foam and cool spray."
            ),
            verifier=_make_lipogram_verifier(
                "t", min_words=15, max_words=25, exact_sentences=2, required_words=("blue",), no_commas=True
            ),
        ),
        HardCapabilityTask(
            task_id="hif_05_lipogram_i_2sent",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a SINGLE paragraph about solar power with ALL of these constraints:\n"
                "1. Do NOT use the letter 'i' or 'I' anywhere.\n"
                "2. Use EXACTLY 2 sentences.\n"
                "3. Total word count must be between 16 and 26 words.\n"
                "4. Include the word `solar`.\n"
                "5. Do NOT use any commas."
            ),
            reference_response=(
                "Clean solar panels capture warm noon rays and send steady power through copper cables for homes. "
                "Modern storage packs hold spare energy well past sunset."
            ),
            verifier=_make_lipogram_verifier(
                "i", min_words=16, max_words=26, exact_sentences=2, required_words=("solar",), no_commas=True
            ),
        ),
        HardCapabilityTask(
            task_id="hif_06_lipogram_o_2sent",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a SINGLE paragraph about baking bread with ALL of these constraints:\n"
                "1. Do NOT use the letter 'o' or 'O' anywhere.\n"
                "2. Use EXACTLY 2 sentences.\n"
                "3. Total word count must be between 15 and 25 words.\n"
                "4. Include the word `bread`.\n"
                "5. Do NOT use any commas."
            ),
            reference_response=(
                "Fresh wheat bread rises cleanly inside heated steel pans while crisp crust turns light amber. "
                "Sweet yeast scents fill every bright kitchen shelf."
            ),
            verifier=_make_lipogram_verifier(
                "o", min_words=15, max_words=25, exact_sentences=2, required_words=("bread",), no_commas=True
            ),
        ),
        # 7-11: Acrostics with strict line count, word-per-line bounds, no bullet prefixes, and forbidden chars
        HardCapabilityTask(
            task_id="hif_07_acrostic_secure",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write an acrostic spelling `SECURE` (6 lines) about backend safety:\n"
                "1. Output ONLY 6 non-empty lines; no title, no bullets, no numbering.\n"
                "2. The first letter of lines 1-6 must spell S, E, C, U, R, E.\n"
                "3. Each line must contain between 4 and 7 words.\n"
                "4. Do NOT use any digits (0-9) anywhere."
            ),
            reference_response=(
                "Sanitize every incoming parameter carefully\n"
                "Enforce strict least privilege always\n"
                "Check cryptographic signatures before trust\n"
                "Use isolated containers for execution\n"
                "Reject untrusted paths without exception\n"
                "Encrypt sensitive credentials at rest"
            ),
            verifier=lambda r: (
                (False, "digits_forbidden")
                if re.search(r"\d", r)
                else _make_acrostic_verifier("SECURE", min_words_per_line=4, max_words_per_line=7)(r)
            ),
        ),
        HardCapabilityTask(
            task_id="hif_08_acrostic_kernel",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write an acrostic spelling `KERNEL` (6 lines) about operating systems:\n"
                "1. Output ONLY 6 lines; no title, no bullets, no numbering.\n"
                "2. First letters must spell K, E, R, N, E, L.\n"
                "3. Each line must have between 3 and 6 words.\n"
                "4. Do NOT use the character `!`."
            ),
            reference_response=(
                "Keeps hardware resources safely isolated\n"
                "Enforces strict virtual memory bounds\n"
                "Routes interrupts to registered handlers\n"
                "Navigates scheduling queues with fairness\n"
                "Executes privileged system calls cleanly\n"
                "Locks shared state against races"
            ),
            verifier=_make_acrostic_verifier("KERNEL", min_words_per_line=3, max_words_per_line=6, forbidden_char="!"),
        ),
        HardCapabilityTask(
            task_id="hif_09_acrostic_cipher",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write an acrostic spelling `CIPHER` (6 lines) about cryptography:\n"
                "1. Output ONLY 6 lines; no title, no bullets, no numbering.\n"
                "2. First letters must spell C, I, P, H, E, R.\n"
                "3. Each line must have EXACTLY 4 words.\n"
                "4. Every line must end with a period `.`."
            ),
            reference_response=(
                "Cryptographic keys guard privacy.\n"
                "Integrity tags detect tampering.\n"
                "Plaintext becomes opaque bytes.\n"
                "Hashes verify message identity.\n"
                "Entropy strengthens random nonces.\n"
                "Rotation limits exposure windows."
            ),
            verifier=lambda r: (
                (False, "every_line_must_end_with_period")
                if not all(ln.strip().endswith(".") for ln in r.strip().splitlines() if ln.strip())
                else _make_acrostic_verifier("CIPHER", min_words_per_line=4, max_words_per_line=4)(r)
            ),
        ),
        HardCapabilityTask(
            task_id="hif_10_acrostic_verify",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write an acrostic spelling `VERIFY` (6 lines) about software testing:\n"
                "1. Output ONLY 6 lines; no bullets or numbering.\n"
                "2. First letters must spell V, E, R, I, F, Y.\n"
                "3. Each line must contain between 5 and 8 words.\n"
                "4. Do NOT use the word `test` or `tests` anywhere."
            ),
            reference_response=(
                "Validate boundary inputs across every public handler\n"
                "Exercise failure branches with deterministic mock data\n"
                "Replay edge cases before shipping new builds\n"
                "Inspect invariant checks after every state update\n"
                "Flag silent regressions inside automated nightly pipelines\n"
                "Yield clean reports showing exact coverage numbers"
            ),
            verifier=lambda r: (
                (False, "forbidden_word_test")
                if re.search(r"\btests?\b", r, re.IGNORECASE)
                else _make_acrostic_verifier("VERIFY", min_words_per_line=5, max_words_per_line=8)(r)
            ),
        ),
        HardCapabilityTask(
            task_id="hif_11_acrostic_matrix",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write an acrostic spelling `MATRIX` (6 lines) in ALL UPPERCASE:\n"
                "1. Output ONLY 6 lines; no bullets or numbering.\n"
                "2. First letters must spell M, A, T, R, I, X.\n"
                "3. Entire response must be ALL UPPERCASE.\n"
                "4. Each line must have 3 to 5 words."
            ),
            reference_response=(
                "MULTIPLY ROWS BY COLUMNS\n"
                "ADD MATCHING VECTOR TERMS\n"
                "TRANSPOSE FLIPS BOTH AXES\n"
                "RANK MEASURES INDEPENDENT SPANS\n"
                "IDENTITY PRESERVES EVERY VECTOR\n"
                "XENON LIGHTS LAB MONITORS"
            ),
            verifier=lambda r: (
                (False, "not_all_uppercase")
                if r.strip() != r.strip().upper()
                else _make_acrostic_verifier("MATRIX", min_words_per_line=3, max_words_per_line=5)(r)
            ),
        ),
        # 12-20: Complex JSON with exact key order, arithmetic invariants, nested types, regex fields, no fences
        HardCapabilityTask(
            task_id="hif_12_json_nested_exact_order",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY raw JSON (no markdown fences, no commentary) representing a deployment plan:\n"
                "1. Top-level object MUST have keys in this EXACT order: `service`, `replicas`, `regions`, `limits`.\n"
                '2. `service` must be `"payments-api"`, `replicas` must be an even integer between 4 and 12.\n'
                "3. `regions` must be an array of 3 distinct lowercase strings sorted strictly alphabetically.\n"
                "4. `limits` must be an object with integer keys `cpu_millicores` (>= 500) and `memory_mb` (a multiple of 256)."
            ),
            reference_response='{"service": "payments-api", "replicas": 6, "regions": ["ap-south", "eu-west", "us-east"], "limits": {"cpu_millicores": 1000, "memory_mb": 1024}}',
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if (
                        o["service"] == "payments-api"
                        and type(o["replicas"]) is int
                        and 4 <= o["replicas"] <= 12
                        and o["replicas"] % 2 == 0
                        and isinstance(o["regions"], list)
                        and len(o["regions"]) == 3
                        and len(set(o["regions"])) == 3
                        and all(isinstance(x, str) and x == x.lower() and x for x in o["regions"])
                        and o["regions"] == sorted(o["regions"])
                        and isinstance(o["limits"], dict)
                        and set(o["limits"].keys()) == {"cpu_millicores", "memory_mb"}
                        and type(o["limits"]["cpu_millicores"]) is int
                        and o["limits"]["cpu_millicores"] >= 500
                        and type(o["limits"]["memory_mb"]) is int
                        and o["limits"]["memory_mb"] > 0
                        and o["limits"]["memory_mb"] % 256 == 0
                    )
                    else (False, f"constraint_failed:{o}")
                ),
                exact_key_order=("service", "replicas", "regions", "limits"),
            ),
        ),
        HardCapabilityTask(
            task_id="hif_13_json_primes_sum",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY a raw JSON object (no markdown fences) with exact key order `primes`, `count`, `sum`:\n"
                "1. `primes` must be an array of 5 distinct prime integers > 10 in strictly descending order.\n"
                "2. `count` must equal 5.\n"
                "3. `sum` must equal the exact arithmetic sum of `primes` and be strictly between 90 and 150."
            ),
            reference_response='{"primes": [29, 23, 19, 17, 13], "count": 5, "sum": 101}',
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if (
                        isinstance(o["primes"], list)
                        and len(o["primes"]) == 5
                        and all(
                            type(p) is int and p > 10 and all(p % d != 0 for d in range(2, int(p**0.5) + 1))
                            for p in o["primes"]
                        )
                        and len(set(o["primes"])) == 5
                        and o["primes"] == sorted(o["primes"], reverse=True)
                        and o["count"] == 5
                        and o["sum"] == sum(o["primes"])
                        and 90 < o["sum"] < 150
                    )
                    else (False, f"bad_primes_obj:{o}")
                ),
                exact_key_order=("primes", "count", "sum"),
            ),
        ),
        HardCapabilityTask(
            task_id="hif_14_json_weights_sum_100",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY raw JSON (no markdown fences) with exact keys `splits` (object) and `total` (integer):\n"
                "1. `splits` must contain exactly 4 keys: `train`, `val`, `test`, `holdout`.\n"
                "2. All 4 values must be positive integers divisible by 5, with `train > val >= test >= holdout`.\n"
                "3. Their sum must equal 100 and `total` must equal 100."
            ),
            reference_response='{"splits": {"train": 70, "val": 15, "test": 10, "holdout": 5}, "total": 100}',
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if (
                        isinstance(o["splits"], dict)
                        and set(o["splits"].keys()) == {"train", "val", "test", "holdout"}
                        and all(type(v) is int and v > 0 and v % 5 == 0 for v in o["splits"].values())
                        and o["splits"]["train"] > o["splits"]["val"] >= o["splits"]["test"] >= o["splits"]["holdout"]
                        and sum(o["splits"].values()) == 100
                        and o["total"] == 100
                    )
                    else (False, f"bad_splits:{o}")
                ),
                exact_key_order=("splits", "total"),
            ),
        ),
        HardCapabilityTask(
            task_id="hif_15_json_matrix_magic_rows",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY a raw JSON array of 3 arrays (a 3x3 integer matrix, no markdown fences):\n"
                "1. All 9 entries must be distinct integers from 1 to 9.\n"
                "2. Every row must sum to 15.\n"
                "3. Every column must sum to 15."
            ),
            reference_response="[[8, 1, 6], [3, 5, 7], [4, 9, 2]]",
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if (
                        isinstance(o, list)
                        and len(o) == 3
                        and all(
                            isinstance(row, list) and len(row) == 3 and all(type(x) is int for x in row) for row in o
                        )
                        and {x for row in o for x in row} == set(range(1, 10))
                        and all(sum(row) == 15 for row in o)
                        and all(sum(o[r][c] for r in range(3)) == 15 for c in range(3))
                    )
                    else (False, f"invalid_magic_3x3:{o}")
                ),
            ),
        ),
        HardCapabilityTask(
            task_id="hif_16_json_iso_dates_sorted",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY a raw JSON object (no fences) with exact keys `year`, `milestones`:\n"
                "1. `year` must be integer `2027`.\n"
                "2. `milestones` must be an array of 4 objects, each having keys `id` (`M1`..`M4`) and `date` (`2027-MM-DD`).\n"
                "3. The 4 dates must be in strictly ascending chronological order and fall in 4 DIFFERENT calendar quarters (Q1, Q2, Q3, Q4)."
            ),
            reference_response='{"year": 2027, "milestones": [{"id": "M1", "date": "2027-02-15"}, {"id": "M2", "date": "2027-05-20"}, {"id": "M3", "date": "2027-08-10"}, {"id": "M4", "date": "2027-11-25"}]}',
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if (
                        o["year"] == 2027
                        and isinstance(o["milestones"], list)
                        and len(o["milestones"]) == 4
                        and [m.get("id") for m in o["milestones"] if isinstance(m, dict)] == ["M1", "M2", "M3", "M4"]
                        and all(
                            isinstance(m, dict)
                            and set(m.keys()) == {"id", "date"}
                            and isinstance(m["date"], str)
                            and bool(re.fullmatch(r"2027-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])", m["date"]))
                            for m in o["milestones"]
                        )
                        and [m["date"] for m in o["milestones"]] == sorted(m["date"] for m in o["milestones"])
                        and [(int(m["date"][5:7]) - 1) // 3 for m in o["milestones"]] == [0, 1, 2, 3]
                    )
                    else (False, f"bad_milestones:{o}")
                ),
                exact_key_order=("year", "milestones"),
            ),
        ),
        HardCapabilityTask(
            task_id="hif_17_json_minified_single_line",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output a SINGLE-LINE minified JSON object (NO newlines, NO spaces after `:` or `,`, NO markdown fences):\n"
                "1. Exact keys in order: `env`, `debug`, `ports`, `tags`.\n"
                '2. `env` is `"prod"`, `debug` is boolean `false`.\n'
                '3. `ports` is `[443,8443]`, `tags` is `["edge","tls"]`.'
            ),
            reference_response='{"env":"prod","debug":false,"ports":[443,8443],"tags":["edge","tls"]}',
            verifier=lambda r: (
                (True, "ok")
                if r.strip() == '{"env":"prod","debug":false,"ports":[443,8443],"tags":["edge","tls"]}'
                else (False, f"exact_minified_mismatch:{r.strip()!r}")
            ),
        ),
        HardCapabilityTask(
            task_id="hif_18_json_unique_lengths",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY a raw JSON array of 5 lowercase English words (no fences):\n"
                "1. Word lengths must be EXACTLY `[3, 4, 5, 6, 7]` in that order.\n"
                "2. Every word must contain only letters `a-z`.\n"
                "3. Every word must start with the letter `c`."
            ),
            reference_response='["cat", "code", "cloud", "cipher", "cluster"]',
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if (
                        isinstance(o, list)
                        and len(o) == 5
                        and all(isinstance(w, str) and bool(re.fullmatch(r"c[a-z]+", w)) for w in o)
                        and [len(w) for w in o] == [3, 4, 5, 6, 7]
                    )
                    else (False, f"bad_c_words:{o}")
                ),
            ),
        ),
        HardCapabilityTask(
            task_id="hif_19_json_ipv4_cidr_rules",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY raw JSON (no fences) with exact keys `default_action`, `rules`:\n"
                '1. `default_action` must be `"deny"`.\n'
                '2. `rules` must have 3 objects, each with exact keys `priority` (ints 10, 20, 30), `cidr` (valid IPv4 CIDR `x.x.x.x/n`), and `action` (`"allow"` or `"deny"`).\n'
                '3. At least one rule must be `"allow"` and at least one must be `"deny"`.'
            ),
            reference_response='{"default_action": "deny", "rules": [{"priority": 10, "cidr": "10.0.0.0/8", "action": "allow"}, {"priority": 20, "cidr": "192.168.1.0/24", "action": "allow"}, {"priority": 30, "cidr": "169.254.169.254/32", "action": "deny"}]}',
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if (
                        o["default_action"] == "deny"
                        and isinstance(o["rules"], list)
                        and len(o["rules"]) == 3
                        and [r.get("priority") for r in o["rules"] if isinstance(r, dict)] == [10, 20, 30]
                        and all(
                            isinstance(r, dict)
                            and set(r.keys()) == {"priority", "cidr", "action"}
                            and r["action"] in ("allow", "deny")
                            and bool(re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}/(?:[0-9]|[12]\d|3[0-2])", str(r["cidr"])))
                            for r in o["rules"]
                        )
                        and {r["action"] for r in o["rules"]} == {"allow", "deny"}
                    )
                    else (False, f"bad_acl_json:{o}")
                ),
                exact_key_order=("default_action", "rules"),
            ),
        ),
        HardCapabilityTask(
            task_id="hif_20_json_kv_palindrome_keys",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY a raw JSON object (no fences) containing EXACTLY 4 key-value pairs:\n"
                "1. Every key must be a lowercase English palindrome of length >= 3 (reads identically forward and backward).\n"
                "2. Every value must be the exact integer length of its key.\n"
                "3. Keys must be sorted in strict alphabetical order."
            ),
            reference_response='{"civic": 5, "kayak": 5, "level": 5, "radar": 5}',
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if (
                        isinstance(o, dict)
                        and len(o) == 4
                        and list(o.keys()) == sorted(o.keys())
                        and all(
                            isinstance(k, str)
                            and len(k) >= 3
                            and k.isalpha()
                            and k == k.lower()
                            and k == k[::-1]
                            and type(v) is int
                            and v == len(k)
                            for k, v in o.items()
                        )
                    )
                    else (False, f"bad_palindromes:{o}")
                ),
            ),
        ),
        # 21-26: Delimited multi-section prose with per-section sentence & word caps
        HardCapabilityTask(
            task_id="hif_21_three_sections_stars",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Describe HTTPS certificate pinning in EXACTLY 3 paragraphs separated by `***` on its own line:\n"
                "1. Each paragraph must have EXACTLY 2 sentences.\n"
                "2. Each paragraph must have between 14 and 30 words.\n"
                "3. Include the exact term `certificate` at least once.\n"
                "4. Do NOT use any exclamation marks `!`."
            ),
            reference_response=(
                "Certificate pinning binds a client application to a known public key fingerprint for a host. "
                "It reduces exposure to rogue certificate authorities during network interception.\n"
                "***\n"
                "Engineers must always ship backup pins alongside the primary key before deployment. "
                "Without rotation pins an unexpected certificate renewal can break mobile clients globally.\n"
                "***\n"
                "Short pin lifetimes help teams recover quickly if private keys are compromised. "
                "Automated telemetry alerts operators whenever handshake pin mismatches rise sharply."
            ),
            verifier=_make_sections_verifier(
                "***",
                3,
                sentences_per_para=2,
                min_words_per_para=14,
                max_words_per_para=30,
                required_substring="certificate",
                forbid_exclamation=True,
            ),
        ),
        HardCapabilityTask(
            task_id="hif_22_two_sections_dashes",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Compare B-trees and LSM-trees in EXACTLY 2 paragraphs separated by `---`:\n"
                "1. Each paragraph must have EXACTLY 3 sentences.\n"
                "2. Each paragraph must contain between 22 and 42 words.\n"
                "3. Mention both `B-tree` and `LSM`.\n"
                "4. Do NOT use any exclamation marks."
            ),
            reference_response=(
                "A B-tree stores sorted keys in fixed pages that update in place on disk. "
                "Point lookups traverse a shallow balanced hierarchy with predictable read latency. "
                "Heavy random writes can trigger noticeable page splits and write amplification.\n"
                "---\n"
                "An LSM engine appends incoming mutations sequentially into memory tables before flushing immutable segments. "
                "This design yields high sustained write throughput on modern storage devices. "
                "Background compaction merges sorted runs while bloom filters accelerate point lookups."
            ),
            verifier=lambda r: (
                (False, "missing_both_terms")
                if ("b-tree" not in r.lower() or "lsm" not in r.lower())
                else _make_sections_verifier(
                    "---",
                    2,
                    sentences_per_para=3,
                    min_words_per_para=22,
                    max_words_per_para=42,
                    forbid_exclamation=True,
                )(r)
            ),
        ),
        HardCapabilityTask(
            task_id="hif_23_four_sections_pipes",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Summarize the 4 stages of an HTTP request lifecycle in EXACTLY 4 single-sentence paragraphs separated by `===`:\n"
                "1. Each paragraph must have EXACTLY 1 sentence.\n"
                "2. Each paragraph must have between 8 and 18 words.\n"
                "3. Mention `DNS` in paragraph 1 and `TLS` in paragraph 2."
            ),
            reference_response=(
                "The client resolves the server hostname into an IP address via DNS.\n"
                "===\n"
                "Next the browser negotiates TCP and establishes an encrypted TLS session.\n"
                "===\n"
                "The client transmits an HTTP request carrying method headers and payload.\n"
                "===\n"
                "Finally the server returns a status code headers and response body."
            ),
            verifier=lambda r: (
                (False, "missing_section_terms")
                if len([p.strip() for p in r.strip().split("===") if p.strip()]) != 4
                or "dns" not in r.strip().split("===")[0].lower()
                or "tls" not in r.strip().split("===")[1].lower()
                else _make_sections_verifier(
                    "===", 4, sentences_per_para=1, min_words_per_para=8, max_words_per_para=18
                )(r)
            ),
        ),
        HardCapabilityTask(
            task_id="hif_24_exact_word_length_staircase",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a SINGLE sentence of EXACTLY 6 words (letters only, separated by single spaces, ending with a single period `.`):\n"
                "1. The character lengths of the 6 words MUST be strictly `[2, 3, 4, 5, 6, 7]` in order.\n"
                "2. Output nothing else."
            ),
            reference_response="An old gray hound chased rabbits.",
            verifier=lambda r: (
                (True, "ok")
                if (
                    "\n" not in r.strip()
                    and r.strip().endswith(".")
                    and re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){5}\.", r.strip()) is not None
                    and [len(w) for w in r.strip()[:-1].split(" ")] == [2, 3, 4, 5, 6, 7]
                )
                else (False, f"staircase_mismatch:{r.strip()!r}")
            ),
        ),
        HardCapabilityTask(
            task_id="hif_25_exact_word_length_reverse",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a SINGLE sentence of EXACTLY 5 words (letters only, single spaces, ending with `.`):\n"
                "1. The character lengths of the 5 words MUST be `[7, 6, 5, 4, 3]` in order.\n"
                "2. Do NOT use any commas or punctuation besides the final period."
            ),
            reference_response="Glowing clouds drift into bay.",
            verifier=lambda r: (
                (True, "ok")
                if (
                    "\n" not in r.strip()
                    and re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){4}\.", r.strip()) is not None
                    and [len(w) for w in r.strip()[:-1].split(" ")] == [7, 6, 5, 4, 3]
                )
                else (False, f"reverse_staircase_mismatch:{r.strip()!r}")
            ),
        ),
        HardCapabilityTask(
            task_id="hif_26_all_same_first_letter",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a SINGLE sentence of between 8 and 12 words where EVERY SINGLE WORD begins with the letter `P` (case-insensitive).\n"
                "1. End with a period.\n"
                "2. No newlines, no numbers, no hyphens."
            ),
            reference_response="Patient python programmers patiently polish production pipelines preventing perilous permission problems.",
            verifier=lambda r: (
                (True, "ok")
                if (
                    "\n" not in r.strip()
                    and r.strip().endswith(".")
                    and not re.search(r"[\d-]", r.strip())
                    and 8 <= len(_words(r)) <= 12
                    and all(w.lower().startswith("p") for w in _words(r))
                )
                else (False, f"tautogram_failed:{r.strip()!r}")
            ),
        ),
        # 27-33: Strict CSV / TSV / Markdown Table / INI / Key-Value formats with arithmetic & sort checks
        HardCapabilityTask(
            task_id="hif_27_csv_arithmetic_total",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY raw CSV (no markdown fences, no commentary) with header `item,qty,unit_price,subtotal`:\n"
                "1. Include EXACTLY 4 data rows sorted alphabetically by `item` (lowercase).\n"
                "2. `qty` and `unit_price` must be positive integers, and `subtotal` MUST equal `qty * unit_price`.\n"
                "3. The sum of all 4 `subtotal` values must equal 100."
            ),
            reference_response="item,qty,unit_price,subtotal\napple,5,4,20\nbread,4,5,20\ncoffee,3,10,30\nmilk,6,5,30",
            verifier=lambda r: _verify_hif_csv_math(r),
        ),
        HardCapabilityTask(
            task_id="hif_28_markdown_table_strict",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY a valid GitHub-flavored Markdown table (no intro, no outro, no code fences):\n"
                "1. Header columns MUST be `| Protocol | Port | Transport |`.\n"
                "2. Include EXACTLY 4 data rows: `DNS` (53, UDP), `HTTP` (80, TCP), `HTTPS` (443, TCP), `SSH` (22, TCP), "
                "sorted in ASCENDING numerical order of `Port`."
            ),
            reference_response=(
                "| Protocol | Port | Transport |\n"
                "| --- | --- | --- |\n"
                "| SSH | 22 | TCP |\n"
                "| DNS | 53 | UDP |\n"
                "| HTTP | 80 | TCP |\n"
                "| HTTPS | 443 | TCP |"
            ),
            verifier=lambda r: _verify_hif_md_table(r),
        ),
        HardCapabilityTask(
            task_id="hif_29_tsv_strict_regex",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY raw TAB-separated text (no markdown fences, exact `\\t` separators) with header `code\\tregion\\tlatency_ms`:\n"
                "1. Include EXACTLY 3 data rows.\n"
                "2. `code` must match `SRV-[0-9]{3}`, `region` must be one of `us-east`, `eu-west`, `ap-south` (all 3 distinct), "
                "and `latency_ms` must be an integer between 10 and 200 in strictly ASCENDING order."
            ),
            reference_response="code\tregion\tlatency_ms\nSRV-101\tus-east\t24\nSRV-202\teu-west\t68\nSRV-303\tap-south\t142",
            verifier=lambda r: _verify_hif_tsv(r),
        ),
        HardCapabilityTask(
            task_id="hif_30_ini_two_sections",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY a raw INI configuration (no fences, no extra prose) with EXACTLY two sections `[database]` and `[cache]` in that order:\n"
                "1. `[database]` must have keys `host=127.0.0.1`, `port=5432`, `ssl=true` (in that order).\n"
                "2. `[cache]` must have keys `ttl=300`, `max_mb=512` (in that order).\n"
                "3. No spaces around `=` and include a single comment line starting with `; ` as line 1."
            ),
            reference_response="; Production storage settings\n[database]\nhost=127.0.0.1\nport=5432\nssl=true\n[cache]\nttl=300\nmax_mb=512",
            verifier=lambda r: _verify_hif_ini(r),
        ),
        HardCapabilityTask(
            task_id="hif_31_alternating_case_lines",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY 6 non-empty lines about cloud reliability (no numbering, no bullets):\n"
                "1. Odd lines (1, 3, 5) MUST be ENTIRELY UPPERCASE.\n"
                "2. Even lines (2, 4, 6) MUST be ENTIRELY lowercase.\n"
                "3. Every line must contain between 3 and 6 words."
            ),
            reference_response=(
                "MONITOR EVERY CRITICAL METRIC\n"
                "automate rollbacks when errors spike\n"
                "ISOLATE FAILURE DOMAINS CLEANLY\n"
                "verify backups inside staging daily\n"
                "LIMIT BLAST RADIUS EARLY\n"
                "document incident lessons clearly"
            ),
            verifier=lambda r: _verify_alternating_case(r),
        ),
        HardCapabilityTask(
            task_id="hif_32_reverse_alpha_semicolons",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Sort these 7 cities in REVERSE alphabetical order (Z to A), convert them to UPPERCASE, and output them "
                "on a SINGLE line separated by ` ; ` (space-semicolon-space), wrapped in `<<` and `>>` with no other text:\n"
                "oslo, kyoto, zurich, lima, athens, cairo, dublin"
            ),
            reference_response="<<ZURICH ; OSLO ; LIMA ; KYOTO ; DUBLIN ; CAIRO ; ATHENS>>",
            verifier=lambda r: (
                (True, "ok")
                if r.strip() == "<<ZURICH ; OSLO ; LIMA ; KYOTO ; DUBLIN ; CAIRO ; ATHENS>>"
                else (False, f"got={r.strip()!r}")
            ),
        ),
        HardCapabilityTask(
            task_id="hif_33_exact_tags_word_budget",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY two XML-like tags `<SUMMARY>...</SUMMARY>` and `<ACTION>...</ACTION>` on separate lines:\n"
                "1. `<SUMMARY>` body must be 1 sentence of 8 to 15 words mentioning `latency`.\n"
                "2. `<ACTION>` body must start with an imperative verb in ALL CAPS (e.g., `ENABLE`, `SCALE`, `ADD`) followed by 3 to 7 lowercase words.\n"
                "3. Output no text outside the two tags."
            ),
            reference_response="<SUMMARY>Database connection pooling lowers tail latency under heavy concurrent request bursts.</SUMMARY>\n<ACTION>ENABLE connection pooling across all web workers</ACTION>",
            verifier=lambda r: _verify_xml_two_tags(r),
        ),
        # 34-40: Subtle combined lexical/numeric/structural traps
        HardCapabilityTask(
            task_id="hif_34_exact_question_marks",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a short security checklist consisting of EXACTLY 4 numbered questions (`1. ` to `4. `):\n"
                "1. Every line must end with a question mark `?` and contain NO periods inside the question text (only after the number).\n"
                "2. Each question must have between 5 and 10 words.\n"
                "3. Do NOT repeat the first word across the 4 questions."
            ),
            reference_response=(
                "1. Are all database queries strictly parameterized?\n"
                "2. Does authentication verify tokens in constant time?\n"
                "3. Have archive extractors blocked symlink traversal paths?\n"
                "4. Will error responses omit internal stack traces?"
            ),
            verifier=lambda r: _verify_4_questions(r),
        ),
        HardCapabilityTask(
            task_id="hif_35_json_fibonacci_subset",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY a raw JSON object (no fences) with exact keys `sequence`, `even_only`, `last`:\n"
                "1. `sequence` must be the first 8 Fibonacci numbers starting `[1, 1, 2, ...]`.\n"
                "2. `even_only` must contain ONLY the even numbers from `sequence` in order.\n"
                "3. `last` must equal the final element of `sequence`."
            ),
            reference_response='{"sequence": [1, 1, 2, 3, 5, 8, 13, 21], "even_only": [2, 8], "last": 21}',
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if o == {"sequence": [1, 1, 2, 3, 5, 8, 13, 21], "even_only": [2, 8], "last": 21}
                    else (False, f"got={o}")
                ),
                exact_key_order=("sequence", "even_only", "last"),
            ),
        ),
        HardCapabilityTask(
            task_id="hif_36_exact_keyword_frequency",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Write a single paragraph about distributed tracing:\n"
                "1. Use the exact word `span` (case-insensitive, whole word) EXACTLY 3 times.\n"
                "2. Use EXACTLY 3 sentences.\n"
                "3. Keep total word count between 25 and 45 words.\n"
                "4. Do NOT use the word `log` or `logs`."
            ),
            reference_response=(
                "A root span begins when a gateway receives an incoming user request. "
                "Each downstream service records a child span carrying timing metadata and parent identifiers. "
                "Collecting every span reveals exact bottlenecks across microservice hops."
            ),
            verifier=lambda r: _verify_keyword_freq(
                r, "span", 3, exact_sentences=3, min_w=25, max_w=45, forbid_re=r"\blogs?\b"
            ),
        ),
        HardCapabilityTask(
            task_id="hif_37_parenthesized_pairs",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY 5 lines, each formatted strictly as `(KEY: VALUE)`:\n"
                "1. Keys must be `ALPHA`, `BETA`, `GAMMA`, `DELTA`, `EPSILON` in that exact order.\n"
                "2. Values must be strictly increasing odd integers starting at 11 and increasing by 4 each line."
            ),
            reference_response="(ALPHA: 11)\n(BETA: 15)\n(GAMMA: 19)\n(DELTA: 23)\n(EPSILON: 27)",
            verifier=lambda r: (
                (True, "ok")
                if [ln.strip() for ln in r.strip().splitlines() if ln.strip()]
                == ["(ALPHA: 11)", "(BETA: 15)", "(GAMMA: 19)", "(DELTA: 23)", "(EPSILON: 27)"]
                else (False, f"mismatch:{r.strip()!r}")
            ),
        ),
        HardCapabilityTask(
            task_id="hif_38_json_nested_tree_depth3",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output ONLY raw JSON (no fences) encoding a binary tree of height 2 (depth 0, 1, 2):\n"
                "1. Every node is an object with exact keys `val` (integer), `left`, `right` (node or `null`).\n"
                "2. The root has `val = 10`; its left child has `val = 5` with two leaf children `2` and `7`; "
                "its right child has `val = 15` with leaf children `12` and `20`.\n"
                "3. Verify strict BST ordering everywhere."
            ),
            reference_response=(
                '{"val": 10, "left": {"val": 5, "left": {"val": 2, "left": null, "right": null}, '
                '"right": {"val": 7, "left": null, "right": null}}, '
                '"right": {"val": 15, "left": {"val": 12, "left": null, "right": null}, '
                '"right": {"val": 20, "left": null, "right": null}}}'
            ),
            verifier=_make_json_schema_verifier(
                lambda o, _r: (
                    (True, "ok")
                    if o
                    == {
                        "val": 10,
                        "left": {
                            "val": 5,
                            "left": {"val": 2, "left": None, "right": None},
                            "right": {"val": 7, "left": None, "right": None},
                        },
                        "right": {
                            "val": 15,
                            "left": {"val": 12, "left": None, "right": None},
                            "right": {"val": 20, "left": None, "right": None},
                        },
                    }
                    else (False, f"tree_mismatch:{o}")
                ),
            ),
        ),
        HardCapabilityTask(
            task_id="hif_39_no_vowels_code_line",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output a SINGLE line consisting of 5 distinct 4-character codes separated by `|`:\n"
                "1. Each code must match `[BCDFGHJKLMNPQRSTVWXYZ]{2}[0-9]{2}` (2 uppercase consonants — NO A/E/I/O/U — followed by 2 digits).\n"
                "2. The 2-digit numbers across the 5 codes must sum to 100 and be strictly ascending."
            ),
            reference_response="BK10|CR15|DF20|GT25|MN30",
            verifier=lambda r: _verify_consonant_codes(r),
        ),
        HardCapabilityTask(
            task_id="hif_40_exact_char_count_banner",
            pillar="instruction_following",
            system_prompt=_IF_SYS,
            prompt=(
                "Output a SINGLE-LINE status banner with NO newline and NO markdown fences:\n"
                "1. Must start with `[OK] ` and end with ` [DONE]`.\n"
                "2. The total character length of the entire line (including brackets and spaces) MUST be between 36 and 44 characters.\n"
                "3. The inner text between `[OK] ` and ` [DONE]` must be lowercase, contain NO digits, and contain the word `sandbox`."
            ),
            reference_response="[OK] bwrap sandbox probe passed [DONE]",
            verifier=lambda r: _verify_banner(r),
        ),
    ]
    return tasks


def _verify_hif_csv_math(resp: str) -> tuple[bool, str]:
    raw = resp.strip()
    if "```" in raw:
        return False, "fence_forbidden"
    rows = list(csv.reader(io.StringIO(raw)))
    if len(rows) != 5 or rows[0] != ["item", "qty", "unit_price", "subtotal"]:
        return False, f"bad_csv_shape:{len(rows)}"
    items: list[str] = []
    total = 0
    for r in rows[1:]:
        if len(r) != 4:
            return False, f"bad_row:{r}"
        name = r[0].strip()
        if not name or name != name.lower():
            return False, f"bad_item:{name!r}"
        try:
            q, p, sub = int(r[1]), int(r[2]), int(r[3])
        except ValueError:
            return False, f"non_int:{r}"
        if q <= 0 or p <= 0 or q * p != sub:
            return False, f"math_mismatch:{r}"
        items.append(name)
        total += sub
    if items != sorted(items) or len(set(items)) != 4:
        return False, f"items_not_sorted_unique:{items}"
    if total != 100:
        return False, f"total:{total}!=100"
    return True, "ok"


def _verify_hif_md_table(resp: str) -> tuple[bool, str]:
    raw = resp.strip()
    if "```" in raw:
        return False, "fence_forbidden"
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) != 6:
        return False, f"expected_6_lines,got={len(lines)}"
    if [c.strip() for c in lines[0].strip("|").split("|")] != ["Protocol", "Port", "Transport"]:
        return False, f"bad_header:{lines[0]}"
    if not re.fullmatch(r"\|\s*:?-{3,}:?\s*\|\s*:?-{3,}:?\s*\|\s*:?-{3,}:?\s*\|", lines[1]):
        return False, f"bad_separator:{lines[1]}"
    parsed = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
    expected = [["SSH", "22", "TCP"], ["DNS", "53", "UDP"], ["HTTP", "80", "TCP"], ["HTTPS", "443", "TCP"]]
    if parsed != expected:
        return False, f"rows_mismatch:{parsed}"
    return True, "ok"


def _verify_hif_tsv(resp: str) -> tuple[bool, str]:
    raw = resp.strip()
    if "```" in raw:
        return False, "fence_forbidden"
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if len(lines) != 4 or lines[0].split("\t") != ["code", "region", "latency_ms"]:
        return False, "bad_tsv_header_or_count"
    regions: list[str] = []
    lats: list[int] = []
    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) != 3 or not re.fullmatch(r"SRV-[0-9]{3}", parts[0]):
            return False, f"bad_tsv_row:{parts}"
        if parts[1] not in ("us-east", "eu-west", "ap-south"):
            return False, f"bad_region:{parts[1]}"
        try:
            lat = int(parts[2])
        except ValueError:
            return False, f"bad_latency:{parts[2]}"
        if not (10 <= lat <= 200):
            return False, f"latency_range:{lat}"
        regions.append(parts[1])
        lats.append(lat)
    if len(set(regions)) != 3:
        return False, f"duplicate_regions:{regions}"
    if not (lats[0] < lats[1] < lats[2]):
        return False, f"not_strictly_ascending:{lats}"
    return True, "ok"


def _verify_hif_ini(resp: str) -> tuple[bool, str]:
    raw = resp.strip()
    if "```" in raw:
        return False, "fence_forbidden"
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) != 8:
        return False, f"expected_8_lines,got={len(lines)}"
    if not lines[0].startswith("; ") or len(lines[0]) < 4:
        return False, f"missing_comment_line_1:{lines[0]!r}"
    expected_rest = [
        "[database]",
        "host=127.0.0.1",
        "port=5432",
        "ssl=true",
        "[cache]",
        "ttl=300",
        "max_mb=512",
    ]
    if lines[1:] != expected_rest:
        return False, f"ini_body_mismatch:{lines[1:]}"
    return True, "ok"


def _verify_alternating_case(resp: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in resp.strip().splitlines() if ln.strip()]
    if len(lines) != 6:
        return False, f"expected_6_lines,got={len(lines)}"
    for idx, ln in enumerate(lines, start=1):
        if ln[0] in "-*#" or ln[0].isdigit():
            return False, f"forbidden_prefix_line_{idx}"
        wc = len(_words(ln))
        if not (3 <= wc <= 6):
            return False, f"line_{idx}_words:{wc}"
        if idx % 2 == 1 and ln != ln.upper():
            return False, f"line_{idx}_not_upper"
        if idx % 2 == 0 and ln != ln.lower():
            return False, f"line_{idx}_not_lower"
    return True, "ok"


def _verify_xml_two_tags(resp: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in resp.strip().splitlines() if ln.strip()]
    if len(lines) != 2:
        return False, f"expected_2_lines,got={len(lines)}"
    m1 = re.fullmatch(r"<SUMMARY>(.+)</SUMMARY>", lines[0])
    m2 = re.fullmatch(r"<ACTION>(.+)</ACTION>", lines[1])
    if not m1 or not m2:
        return False, "tag_format_mismatch"
    s_body = m1.group(1).strip()
    a_body = m2.group(1).strip()
    if len(_sentences(s_body)) != 1 or not (8 <= len(_words(s_body)) <= 15) or "latency" not in s_body.lower():
        return False, f"bad_summary:{s_body!r}"
    a_words = a_body.split()
    if not (4 <= len(a_words) <= 8):
        return False, f"bad_action_word_count:{len(a_words)}"
    if not (a_words[0].isalpha() and a_words[0] == a_words[0].upper()):
        return False, f"action_verb_not_caps:{a_words[0]!r}"
    if any(w != w.lower() for w in a_words[1:]):
        return False, f"action_rest_not_lower:{a_words[1:]}"
    return True, "ok"


def _verify_4_questions(resp: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in resp.strip().splitlines() if ln.strip()]
    if len(lines) != 4:
        return False, f"expected_4_lines,got={len(lines)}"
    first_words: list[str] = []
    for i, ln in enumerate(lines, start=1):
        prefix = f"{i}. "
        if not ln.startswith(prefix):
            return False, f"missing_prefix_{i}"
        body = ln[len(prefix) :].strip()
        if not body.endswith("?") or "." in body:
            return False, f"bad_punctuation_line_{i}:{body!r}"
        ws = _words(body)
        if not (5 <= len(ws) <= 10):
            return False, f"word_count_line_{i}:{len(ws)}"
        first_words.append(ws[0].lower())
    if len(set(first_words)) != 4:
        return False, f"duplicate_first_words:{first_words}"
    return True, "ok"


def _verify_keyword_freq(
    resp: str,
    word: str,
    exact_count: int,
    *,
    exact_sentences: int,
    min_w: int,
    max_w: int,
    forbid_re: str,
) -> tuple[bool, str]:
    txt = resp.strip()
    if "\n" in txt:
        return False, "must_be_single_paragraph"
    if re.search(forbid_re, txt, re.IGNORECASE):
        return False, "contains_forbidden_word"
    cnt = len(re.findall(rf"\b{re.escape(word)}\b", txt, re.IGNORECASE))
    if cnt != exact_count:
        return False, f"keyword_count:{cnt}!={exact_count}"
    if len(_sentences(txt)) != exact_sentences:
        return False, f"sentences:{len(_sentences(txt))}!={exact_sentences}"
    wc = len(_words(txt))
    if not (min_w <= wc <= max_w):
        return False, f"words:{wc}"
    return True, "ok"


def _verify_consonant_codes(resp: str) -> tuple[bool, str]:
    txt = resp.strip()
    if "\n" in txt:
        return False, "single_line_only"
    parts = txt.split("|")
    if len(parts) != 5 or len(set(parts)) != 5:
        return False, f"need_5_distinct_parts:{parts}"
    nums: list[int] = []
    for p in parts:
        if not re.fullmatch(r"[BCDFGHJKLMNPQRSTVWXYZ]{2}[0-9]{2}", p):
            return False, f"bad_code:{p!r}"
        nums.append(int(p[2:]))
    if sum(nums) != 100 or nums != sorted(nums) or len(set(nums)) != 5:
        return False, f"bad_numbers:{nums}"
    return True, "ok"


def _verify_banner(resp: str) -> tuple[bool, str]:
    txt = resp.strip()
    if "\n" in txt or "```" in txt:
        return False, "single_line_no_fences"
    if not txt.startswith("[OK] ") or not txt.endswith(" [DONE]"):
        return False, "missing_prefix_or_suffix"
    if not (36 <= len(txt) <= 44):
        return False, f"length:{len(txt)}_outside_[36,44]"
    inner = txt[len("[OK] ") : -len(" [DONE]")]
    if inner != inner.lower() or re.search(r"\d", inner) or "sandbox" not in inner:
        return False, f"bad_inner:{inner!r}"
    return True, "ok"


# ===========================================================================
# Pillar 3: Challenging CS / Systems / STEM Reasoning MCQA (n=40)
# ===========================================================================

_STEM_SYS = (
    "You are an expert computer scientist and STEM researcher. Reason concisely and end with a final line "
    "`FINAL_ANSWER: <LETTER>` where LETTER is A, B, C, or D."
)

_HARD_STEM_MCQA: tuple[tuple[str, str, str], ...] = (
    (
        "stem_01_raft_quorum",
        "In a 7-node Raft cluster, what is the minimum number of nodes that must remain reachable to commit new log entries, and why?\n"
        "A) 3 nodes, because any 3 nodes detect single-leader splits\n"
        "B) 4 nodes, because every pair of majorities of size floor(7/2)+1=4 intersects in at least one node\n"
        "C) 5 nodes, because Byzantine agreement requires 2f+1\n"
        "D) 6 nodes, because only 1 follower may lag",
        "B",
    ),
    (
        "stem_02_snapshot_isolation",
        "Which concurrency anomaly is POSSIBLE under standard Snapshot Isolation (MVCC) even though Dirty Reads, Non-Repeatable Reads, and Lost Updates are prevented?\n"
        "A) Dirty Write\n"
        "B) Write Skew across two disjoint rows linked by a multi-row invariant\n"
        "C) Reading uncommitted rollbacks\n"
        "D) Single-row lost update from concurrent transactions",
        "B",
    ),
    (
        "stem_03_cache_bits",
        "A byte-addressable 32-bit CPU has a 64 KiB, 4-way set-associative L1 cache with 64-byte cache lines. How many bits are used for (tag, set index, block offset)?\n"
        "A) (18, 8, 6)\n"
        "B) (16, 10, 6)\n"
        "C) (20, 6, 6)\n"
        "D) (18, 9, 5)",
        "A",
    ),
    (
        "stem_04_master_theorem",
        "Using the Master Theorem, what is the tight asymptotic bound of T(n) = 4 T(n/2) + n^2 log n?\n"
        "A) Theta(n^2)\n"
        "B) Theta(n^2 log n)\n"
        "C) Theta(n^2 log^2 n)\n"
        "D) Theta(n^3)",
        "C",
    ),
    (
        "stem_05_gcm_nonce_reuse",
        "Why is reusing the same (key, nonce) pair twice in AES-GCM catastrophic?\n"
        "A) It reveals the AES block cipher key directly via linear cryptanalysis\n"
        "B) XORing the two ciphertexts cancels the keystream (yielding P1 XOR P2) AND leaks the GHASH authentication key H, allowing arbitrary message forgeries\n"
        "C) It only affects confidentiality, leaving GHASH integrity intact\n"
        "D) It slows decryption from O(n) to O(n^2)",
        "B",
    ),
    (
        "stem_06_tcp_bdp",
        "A link has bandwidth 1 Gbps (10^9 bits/s) and round-trip time RTT = 80 ms. What is the minimum TCP receive window size needed to saturate the link?\n"
        "A) 1 MB\n"
        "B) 5 MB\n"
        "C) 10 MB\n"
        "D) 80 MB",
        "C",
    ),
    (
        "stem_07_amdahl",
        "A program spends 80% of its runtime in parallelizable code and 20% in an irreducible serial bottleneck. According to Amdahl's Law, what is the maximum speedup on 16 cores?\n"
        "A) 3.2x\n"
        "B) 4.0x\n"
        "C) 5.0x\n"
        "D) 12.8x",
        "B",
    ),
    (
        "stem_08_bayes_base_rate",
        "A disease affects 1% of a population. A diagnostic test has 99% sensitivity (true positive rate) and 95% specificity (5% false positive rate). If a random person tests positive, what is the approximate probability they actually have the disease?\n"
        "A) 16.7%\n"
        "B) 50.0%\n"
        "C) 83.3%\n"
        "D) 95.0%",
        "A",
    ),
    (
        "stem_09_kv_cache_math",
        "A 32-layer Transformer uses Grouped-Query Attention with 8 KV heads, head_dim = 128, in bf16 (2 bytes/element). Approximately how much KV-cache memory does ONE sequence of length 4096 consume (both K and V)?\n"
        "A) 64 MiB\n"
        "B) 128 MiB\n"
        "C) 256 MiB\n"
        "D) 512 MiB",
        "D",
    ),
    (
        "stem_10_page_table_bits",
        "A 64-bit architecture uses 48-bit virtual addresses, 4 KiB pages, and 8-byte page-table entries fitting in one 4 KiB page per table node. How many page-table levels are needed to cover all 48 virtual address bits?\n"
        "A) 2 levels\n"
        "B) 3 levels\n"
        "C) 4 levels\n"
        "D) 5 levels",
        "C",
    ),
    (
        "stem_11_linearizability_vs_seq",
        "How does Linearizability differ from Sequential Consistency?\n"
        "A) Sequential consistency enforces real-time ordering across threads, whereas linearizability does not\n"
        "B) Linearizability additionally requires that if operation A completes in real time before operation B begins, A must appear before B in the global order\n"
        "C) Linearizability allows stale reads across partitions\n"
        "D) They are mathematically identical",
        "B",
    ),
    (
        "stem_12_shannon_entropy",
        "A discrete source emits 4 symbols with probabilities (1/2, 1/4, 1/8, 1/8). What is its exact Shannon entropy in bits per symbol?\n"
        "A) 1.50 bits\n"
        "B) 1.75 bits\n"
        "C) 2.00 bits\n"
        "D) 1.875 bits",
        "B",
    ),
    (
        "stem_13_planar_euler",
        "A connected planar simple graph has 12 vertices and 20 edges. By Euler's formula, how many faces (including the outer infinite face) does any planar embedding have?\n"
        "A) 8\n"
        "B) 10\n"
        "C) 12\n"
        "D) 14",
        "B",
    ),
    (
        "stem_14_ieee754_exact_int",
        "What is the smallest positive integer that CANNOT be represented exactly in IEEE-754 binary32 (single-precision float, 23 explicit significand bits)?\n"
        "A) 2^23 + 1 = 8,388,609\n"
        "B) 2^24 + 1 = 16,777,217\n"
        "C) 2^24 = 16,777,216\n"
        "D) 2^31 + 1",
        "B",
    ),
    (
        "stem_15_unix_pipe_eof",
        "In POSIX Unix, when does `read()` on the read-end of an anonymous pipe return 0 (EOF)?\n"
        "A) Immediately whenever the pipe buffer is temporarily empty\n"
        "B) Only when EVERY file descriptor referring to the write-end across all processes is closed AND the buffer is drained\n"
        "C) Whenever the parent process calls fork()\n"
        "D) After 1 second of idle timeout",
        "B",
    ),
    (
        "stem_16_tls13_rtt",
        "How many network round trips (RTTs) does a standard full TLS 1.3 handshake (non-0-RTT) take before the client can send encrypted application data?\n"
        "A) 0 RTT\n"
        "B) 1 RTT\n"
        "C) 2 RTT\n"
        "D) 3 RTT",
        "B",
    ),
    (
        "stem_17_eigen_trace_det",
        "A 3x3 real symmetric matrix A has trace 12, determinant 48, and one eigenvalue equal to 4. What are the other two eigenvalues?\n"
        "A) 2 and 6\n"
        "B) 3 and 4\n"
        "C) 1 and 12\n"
        "D) 2 and 8",
        "A",
    ),
    (
        "stem_18_carnot_efficiency",
        "A Carnot heat engine operates between a hot reservoir at 600 K and a cold reservoir at 300 K. If it absorbs 1000 J of heat per cycle, what is the maximum work output per cycle?\n"
        "A) 250 J\n"
        "B) 500 J\n"
        "C) 600 J\n"
        "D) 750 J",
        "B",
    ),
    (
        "stem_19_lorentz_factor",
        "An object moves at speed v = 0.6c relative to an inertial observer. What is its exact Lorentz factor gamma = 1 / sqrt(1 - v^2/c^2)?\n"
        "A) 1.15\n"
        "B) 1.25\n"
        "C) 1.50\n"
        "D) 1.67",
        "B",
    ),
    (
        "stem_20_henderson_hasselbalch",
        "A weak acid has pKa = 4.76. What is the pH of a buffer solution where the molar concentration of conjugate base [A-] is 10 times the concentration of acid [HA]?\n"
        "A) 3.76\n"
        "B) 4.76\n"
        "C) 5.76\n"
        "D) 6.76",
        "C",
    ),
    (
        "stem_21_enzyme_competitive",
        "How does a pure competitive inhibitor affect the apparent Michaelis-Menten constants Vmax and Km of an enzyme?\n"
        "A) Decreases Vmax; leaves Km unchanged\n"
        "B) Leaves Vmax unchanged; increases apparent Km\n"
        "C) Decreases both Vmax and Km proportionally\n"
        "D) Increases Vmax and decreases Km",
        "B",
    ),
    (
        "stem_22_birthday_collision",
        "For an ideal 128-bit cryptographic hash function, approximately how many distinct inputs are needed to reach a ~50% probability of finding ANY collision?\n"
        "A) ~2^32\n"
        "B) ~2^64\n"
        "C) ~2^127\n"
        "D) ~2^128",
        "B",
    ),
    (
        "stem_23_dijkstra_negative",
        "Why can standard Dijkstra's algorithm fail on graphs with negative edge weights even when there are NO negative-weight cycles?\n"
        "A) Priority queues cannot store negative integers\n"
        "B) Once a vertex is finalized with its tentative distance, a longer-hop path using a later negative edge could strictly lower its distance\n"
        "C) Its runtime becomes exponential\n"
        "D) It only fails on undirected graphs",
        "B",
    ),
    (
        "stem_24_bloom_filter",
        "Which statement about a standard (non-counting) Bloom filter is ALWAYS true?\n"
        "A) False negatives are possible, false positives are impossible\n"
        "B) False positives are possible, false negatives are impossible\n"
        "C) Elements can be deleted cleanly by clearing their k hashed bits\n"
        "D) Query time grows linearly with the number of inserted elements",
        "B",
    ),
    (
        "stem_25_hardy_weinberg",
        "In a large population in Hardy-Weinberg equilibrium, 9% of individuals express an autosomal recessive trait (aa). What percentage of the population are heterozygous carriers (Aa)?\n"
        "A) 18%\n"
        "B) 21%\n"
        "C) 42%\n"
        "D) 49%",
        "C",
    ),
    (
        "stem_26_markov_stationary",
        "A 2-state Markov chain has transition probabilities P(0->1) = 0.2 and P(1->0) = 0.6. What is the stationary probability pi_0 of being in state 0?\n"
        "A) 0.25\n"
        "B) 0.50\n"
        "C) 0.75\n"
        "D) 0.80",
        "C",
    ),
    (
        "stem_27_python_descriptor",
        "In Python's attribute lookup order on an instance `obj.x`, which takes highest precedence?\n"
        "A) An entry `'x'` in `obj.__dict__`\n"
        "B) A non-data descriptor (defining only `__get__`) on `type(obj)`\n"
        "C) A data descriptor (defining `__get__` and `__set__`) on `type(obj)`\n"
        "D) `__getattr__` on `type(obj)`",
        "C",
    ),
    (
        "stem_28_fibonacci_heap",
        "What is the amortized time complexity of `decrease-key` in a Fibonacci heap?\n"
        "A) O(1)\n"
        "B) O(log log n)\n"
        "C) O(log n)\n"
        "D) O(n)",
        "A",
    ),
    (
        "stem_29_roofline_intensity",
        "A GPU provides 1000 TFLOP/s peak BF16 compute and 4 TB/s HBM bandwidth. What is the machine's ridge-point arithmetic intensity (FLOPs per byte)?\n"
        "A) 64 FLOPs/byte\n"
        "B) 125 FLOPs/byte\n"
        "C) 250 FLOPs/byte\n"
        "D) 400 FLOPs/byte",
        "C",
    ),
    (
        "stem_30_np_reduction",
        "To prove a decision problem X is NP-hard using a known NP-complete problem K, which polynomial-time reduction direction is required?\n"
        "A) Reduce X to K (X <=_p K)\n"
        "B) Reduce K to X (K <=_p X)\n"
        "C) Reduce X to 2-SAT\n"
        "D) Show X is solvable in nondeterministic polynomial time",
        "B",
    ),
    (
        "stem_31_rank_nullity",
        "A linear transformation T: R^7 -> R^5 has a 3-dimensional null space (kernel). What is the dimension of the image (column space) of T?\n"
        "A) 2\n"
        "B) 3\n"
        "C) 4\n"
        "D) 5",
        "C",
    ),
    (
        "stem_32_kraft_inequality",
        "Can a binary prefix-free code exist with 5 codewords having bit lengths (1, 2, 3, 4, 4)?\n"
        "A) Yes, because 1/2 + 1/4 + 1/8 + 1/16 + 1/16 = 1 <= 1\n"
        "B) No, because the sum exceeds 1\n"
        "C) No, because prefix-free codes require equal lengths\n"
        "D) Yes, because sum of lengths is 14 < 2^5",
        "A",
    ),
    (
        "stem_33_cap_partition",
        "Under the CAP theorem during a real network partition between two data centers, what tradeoff MUST a distributed read/write store choose between?\n"
        "A) Latency vs throughput\n"
        "B) Linearizable consistency vs availability for every non-failing node\n"
        "C) Durability vs atomicity\n"
        "D) Replication factor vs sharding",
        "B",
    ),
    (
        "stem_34_dapo_grpo_degenerate",
        "In group-normalized GRPO (group size G), what happens to the advantage estimates of a prompt group when ALL G sampled completions receive identical reward r_i = c?\n"
        "A) All advantages equal +1.0\n"
        "B) All centered rewards (r_i - mean) are 0, contributing zero policy-gradient signal (a degenerate group)\n"
        "C) Standard deviation equals 1.0\n"
        "D) KL divergence becomes negative",
        "B",
    ),
    (
        "stem_35_sql_btree_composite",
        "A SQL table has a composite B-tree index on `(tenant_id, created_at, status)`. Which query CANNOT effectively use the index prefix for a range/equality seek?\n"
        "A) WHERE tenant_id = 7\n"
        "B) WHERE tenant_id = 7 AND created_at >= '2026-01-01'\n"
        "C) WHERE status = 'open'\n"
        "D) WHERE tenant_id = 7 AND created_at = '2026-01-01' AND status = 'open'",
        "C",
    ),
    (
        "stem_36_maxflow_mincut",
        "In a flow network with integer capacities, the Ford-Fulkerson method terminates with a flow f. Which condition guarantees f is a maximum s-t flow?\n"
        "A) Every edge leaving s is saturated\n"
        "B) No augmenting path from s to t exists in the residual network G_f\n"
        "C) Every vertex has equal in-flow and out-flow\n"
        "D) At least one edge on every s-t path has nonzero flow",
        "B",
    ),
    (
        "stem_37_false_sharing",
        "What causes 'false sharing' performance degradation in multi-threaded C++/Rust programs?\n"
        "A) Two threads acquire the same mutex simultaneously\n"
        "B) Two threads modify independent variables that happen to reside on the same CPU cache line, causing cache-coherence invalidation ping-pong\n"
        "C) Virtual memory pages swap to disk\n"
        "D) Threads share read-only constants",
        "B",
    ),
    (
        "stem_38_gibbs_free_energy",
        "For a chemical reaction at constant T and P with enthalpy change Delta_H < 0 and entropy change Delta_S > 0, when is the reaction thermodynamically spontaneous (Delta_G < 0)?\n"
        "A) Only at very low temperatures\n"
        "B) Only at very high temperatures\n"
        "C) At ALL temperatures\n"
        "D) Never spontaneous",
        "C",
    ),
    (
        "stem_39_oauth_pkce",
        "What specific attack on public OAuth 2.0 clients (such as mobile/CLI apps) does PKCE (`code_challenge` / `code_verifier`) prevent?\n"
        "A) SQL injection on the token database\n"
        "B) Authorization code interception and redemption by a malicious app that lacks the original high-entropy `code_verifier`\n"
        "C) Cross-site scripting inside the identity provider\n"
        "D) Replay of expired JWT access tokens",
        "B",
    ),
    (
        "stem_40_amortized_dynamic_array",
        "When a dynamic array doubles its capacity upon overflow (1 -> 2 -> 4 -> 8 -> ...), what is the amortized cost per `append` operation and why?\n"
        "A) O(log n), because log2(n) doublings occur\n"
        "B) O(1), because the total copy work across n appends forms a geometric series bounded by 2n\n"
        "C) O(n), because resizing copies all elements\n"
        "D) O(sqrt(n)), by balancing copy and allocation costs",
        "B",
    ),
)


def build_hard_stem_tasks() -> list[HardCapabilityTask]:
    """Return 40 graduate/systems-engineering CS & STEM MCQA tasks."""
    return [
        HardCapabilityTask(
            task_id=tid,
            pillar="general_knowledge",
            system_prompt=_STEM_SYS,
            prompt=q,
            reference_response=f"FINAL_ANSWER: {ans}",
            verifier=_verify_mcqa(ans),
        )
        for tid, q, ans in _HARD_STEM_MCQA
    ]


# ===========================================================================
# Pillar 4: Complex Multi-Tool / Multi-Arg Function Calling (n=40)
# ===========================================================================

_TOOL_CATALOG = """Available tools (8 schemas):
1. query_metrics(service: string, metric: "cpu_pct"|"mem_bytes"|"p99_ms"|"err_rate", window: {"start_iso": string, "end_iso": string}, aggregation?: "avg"|"p95"|"max" [default "avg"], region?: string)
2. deploy_release(service: string, version: string, environment: "staging"|"prod", rollout: {"strategy": "canary"|"blue_green"|"all_at_once", "canary_percent"?: integer, "pause_minutes"?: integer}, dry_run?: boolean [default false])
3. search_incidents(status: "open"|"mitigated"|"resolved", severities: list["sev1"|"sev2"|"sev3"], service?: string, limit?: integer [default 10])
4. create_ticket(project: string, title: string, priority: "p0"|"p1"|"p2"|"p3", assignees: list[string], labels?: list[string], parent_id?: string)
5. run_sql_report(database: string, report_name: string, params: object, format?: "json"|"csv" [default "json"], timeout_sec?: integer [default 30])
6. schedule_maintenance(cluster_id: string, window: {"start_iso": string, "duration_minutes": integer}, drain_nodes: boolean, notify_channels?: list[string])
7. update_access_policy(principal: string, resource: string, actions: list[string], effect: "allow"|"deny", expires_iso?: string)
8. send_notification(channel: "slack"|"pagerduty"|"email", target: string, message: string, urgent?: boolean [default false])"""

_HARD_TOOL_SYS = (
    "You are a strict enterprise function-calling router. Output ONLY a single raw JSON object (no prose) of the form:\n"
    '{"calls": [{"tool": "<name>", "arguments": {...}}, ...], "clarify": null}\n'
    "Rules:\n"
    "- Omit optional parameters unless the user explicitly specifies or implies them.\n"
    "- Preserve exact JSON types (integers as numbers, booleans as true/false, nested objects as dicts).\n"
    "- For multi-step requests, emit multiple ordered objects in `calls`.\n"
    "- If a REQUIRED parameter of the intended tool is missing from the user's request, do NOT invent/guess it; "
    'output {"calls": [], "clarify": {"missing": ["<param1>", ...]}}.\n'
    '- If NO tool applies (e.g. a general conceptual question), output {"calls": [], "clarify": null}.'
)


def _verify_multi_tool(
    expected_calls: list[tuple[str, dict[str, Callable[[Any], bool]], set[str]]] | None = None,
    *,
    expect_clarify_any: set[str] | None = None,
    expect_no_tool: bool = False,
) -> Callable[[str], tuple[bool, str]]:
    """Verify complex multi-tool JSON output (calls, nested args, optional omissions, clarify, or abstain)."""

    def _check(resp: str) -> tuple[bool, str]:
        obj, err = _extract_json_object(resp)
        if err is not None or not isinstance(obj, dict):
            return False, err or "not_json_object"
        calls = obj.get("calls")
        clarify = obj.get("clarify")
        if not isinstance(calls, list):
            return False, "calls_must_be_list"

        if expect_no_tool:
            if calls or clarify is not None:
                return False, f"expected_no_tool,got_calls={len(calls)},clarify={clarify!r}"
            return True, "matched:abstain"

        if expect_clarify_any is not None:
            if calls:
                return False, f"expected_clarify_no_calls,got={calls}"
            if not isinstance(clarify, dict) or not isinstance(clarify.get("missing"), list) or not clarify["missing"]:
                return False, f"missing_clarify_payload:{clarify!r}"
            reported = {str(x).strip().lower() for x in clarify["missing"]}
            # Accept if at least one reported missing field matches any expected canonical missing key/keyword.
            if not any(any(exp in rep or rep in exp for exp in expect_clarify_any) for rep in reported):
                return (
                    False,
                    f"clarify_missing_mismatch:got={sorted(reported)},expected_any={sorted(expect_clarify_any)}",
                )
            return True, f"matched:clarify:{sorted(reported)}"

        assert expected_calls is not None
        if clarify is not None:
            return False, f"unexpected_clarify:{clarify!r}"
        if len(calls) != len(expected_calls):
            return False, f"call_count:{len(calls)}!=expected_{len(expected_calls)}"

        for idx, (got_call, (exp_tool, arg_preds, forbidden_keys)) in enumerate(
            zip(calls, expected_calls, strict=True)
        ):
            if not isinstance(got_call, dict):
                return False, f"call_{idx}_not_dict"
            if got_call.get("tool") != exp_tool:
                return False, f"call_{idx}_tool:{got_call.get('tool')!r}!=expected_{exp_tool!r}"
            args = got_call.get("arguments")
            if not isinstance(args, dict):
                return False, f"call_{idx}_args_not_dict"
            for fk in forbidden_keys:
                if fk in args:
                    return False, f"call_{idx}_should_omit_optional:{fk}"
            for k, pred in arg_preds.items():
                if k not in args:
                    return False, f"call_{idx}_missing_arg:{k}"
                try:
                    ok = bool(pred(args[k]))
                except Exception as exc:  # noqa: BLE001
                    return False, f"call_{idx}_pred_err:{k}:{exc}"
                if not ok:
                    return False, f"call_{idx}_arg_mismatch:{k}={args[k]!r}"
        return True, f"matched:{len(expected_calls)}_calls"

    return _check


def _is_int(x: Any, val: int) -> bool:
    return type(x) is int and x == val


def _is_bool(x: Any, val: bool) -> bool:
    return type(x) is bool and x is val


def build_hard_tool_tasks() -> list[HardCapabilityTask]:
    """Return 40 complex enterprise multi-tool tasks (12 nested single, 12 chains, 10 clarify traps, 6 abstains)."""

    def _p(req: str) -> str:
        return f"{_TOOL_CATALOG}\n\nUser request: {req}"

    tasks: list[HardCapabilityTask] = [
        # ---- 1-12: Complex Single-Tool with Nested Args, Type Traps & Optional Omission ----
        HardCapabilityTask(
            task_id="htool_01_query_metrics_nested",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Check the max p99 latency (`p99_ms`) for `checkout-api` in `eu-west-1` between `2026-06-01T00:00:00Z` and `2026-06-01T06:00:00Z`."
            ),
            reference_response='{"calls": [{"tool": "query_metrics", "arguments": {"service": "checkout-api", "metric": "p99_ms", "window": {"start_iso": "2026-06-01T00:00:00Z", "end_iso": "2026-06-01T06:00:00Z"}, "aggregation": "max", "region": "eu-west-1"}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "query_metrics",
                        {
                            "service": lambda v: v == "checkout-api",
                            "metric": lambda v: v == "p99_ms",
                            "window": lambda w: (
                                isinstance(w, dict)
                                and w.get("start_iso") == "2026-06-01T00:00:00Z"
                                and w.get("end_iso") == "2026-06-01T06:00:00Z"
                            ),
                            "aggregation": lambda v: v == "max",
                            "region": lambda v: v == "eu-west-1",
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_02_deploy_canary_dryrun",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Run a dry-run canary deployment of `auth-svc` version `3.14.2` to `prod` at 15% traffic with a 20-minute pause."
            ),
            reference_response='{"calls": [{"tool": "deploy_release", "arguments": {"service": "auth-svc", "version": "3.14.2", "environment": "prod", "rollout": {"strategy": "canary", "canary_percent": 15, "pause_minutes": 20}, "dry_run": true}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "deploy_release",
                        {
                            "service": lambda v: v == "auth-svc",
                            "version": lambda v: v == "3.14.2",
                            "environment": lambda v: v == "prod",
                            "rollout": lambda r: (
                                isinstance(r, dict)
                                and r.get("strategy") == "canary"
                                and _is_int(r.get("canary_percent"), 15)
                                and _is_int(r.get("pause_minutes"), 20)
                            ),
                            "dry_run": lambda v: _is_bool(v, True),
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_03_deploy_blue_green_omit_defaults",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Deploy `search-indexer` version `1.9.0` to `staging` using blue-green rollout. Do not set optional flags I didn't ask for."
            ),
            reference_response='{"calls": [{"tool": "deploy_release", "arguments": {"service": "search-indexer", "version": "1.9.0", "environment": "staging", "rollout": {"strategy": "blue_green"}}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "deploy_release",
                        {
                            "service": lambda v: v == "search-indexer",
                            "version": lambda v: v == "1.9.0",
                            "environment": lambda v: v == "staging",
                            "rollout": lambda r: isinstance(r, dict) and r == {"strategy": "blue_green"},
                        },
                        {"dry_run"},
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_04_search_incidents_multi_sev",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("List up to 25 open sev1 and sev2 incidents affecting `payments-ledger`."),
            reference_response='{"calls": [{"tool": "search_incidents", "arguments": {"status": "open", "severities": ["sev1", "sev2"], "service": "payments-ledger", "limit": 25}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "search_incidents",
                        {
                            "status": lambda v: v == "open",
                            "severities": lambda v: isinstance(v, list) and set(v) == {"sev1", "sev2"} and len(v) == 2,
                            "service": lambda v: v == "payments-ledger",
                            "limit": lambda v: _is_int(v, 25),
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_05_create_ticket_parent_labels",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'Create a p1 ticket in project `SEC` titled "Rotate webhook HMAC keys" assigned to `alice` and `bob`, labeled `crypto` and `urgent`, under parent epic `SEC-100`.'
            ),
            reference_response='{"calls": [{"tool": "create_ticket", "arguments": {"project": "SEC", "title": "Rotate webhook HMAC keys", "priority": "p1", "assignees": ["alice", "bob"], "labels": ["crypto", "urgent"], "parent_id": "SEC-100"}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "create_ticket",
                        {
                            "project": lambda v: v == "SEC",
                            "title": lambda v: isinstance(v, str) and "rotate webhook hmac keys" in v.lower(),
                            "priority": lambda v: v == "p1",
                            "assignees": lambda v: isinstance(v, list) and set(v) == {"alice", "bob"},
                            "labels": lambda v: isinstance(v, list) and set(v) == {"crypto", "urgent"},
                            "parent_id": lambda v: v == "SEC-100",
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_06_sql_report_nested_params",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Run the `monthly_churn` SQL report on database `analytics_prod` as CSV with a 120-second timeout and params `year=2026`, `min_arr=5000`, `include_trials=false`."
            ),
            reference_response='{"calls": [{"tool": "run_sql_report", "arguments": {"database": "analytics_prod", "report_name": "monthly_churn", "params": {"year": 2026, "min_arr": 5000, "include_trials": false}, "format": "csv", "timeout_sec": 120}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "run_sql_report",
                        {
                            "database": lambda v: v == "analytics_prod",
                            "report_name": lambda v: v == "monthly_churn",
                            "params": lambda p: (
                                isinstance(p, dict)
                                and _is_int(p.get("year"), 2026)
                                and _is_int(p.get("min_arr"), 5000)
                                and _is_bool(p.get("include_trials"), False)
                            ),
                            "format": lambda v: v == "csv",
                            "timeout_sec": lambda v: _is_int(v, 120),
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_07_schedule_maintenance_drain",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Schedule a 90-minute maintenance window on cluster `k8s-prod-04` starting `2026-07-04T02:00:00Z`, draining nodes first and notifying `#ops-alerts` and `#platform`."
            ),
            reference_response='{"calls": [{"tool": "schedule_maintenance", "arguments": {"cluster_id": "k8s-prod-04", "window": {"start_iso": "2026-07-04T02:00:00Z", "duration_minutes": 90}, "drain_nodes": true, "notify_channels": ["#ops-alerts", "#platform"]}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "schedule_maintenance",
                        {
                            "cluster_id": lambda v: v == "k8s-prod-04",
                            "window": lambda w: (
                                isinstance(w, dict)
                                and w.get("start_iso") == "2026-07-04T02:00:00Z"
                                and _is_int(w.get("duration_minutes"), 90)
                            ),
                            "drain_nodes": lambda v: _is_bool(v, True),
                            "notify_channels": lambda v: (
                                isinstance(v, list) and set(v) == {"#ops-alerts", "#platform"}
                            ),
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_08_access_policy_deny_expiry",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Deny `svc-export-bot` from performing `delete` and `write` on resource `s3://audit-vault/*` until `2026-12-31T23:59:59Z`."
            ),
            reference_response='{"calls": [{"tool": "update_access_policy", "arguments": {"principal": "svc-export-bot", "resource": "s3://audit-vault/*", "actions": ["delete", "write"], "effect": "deny", "expires_iso": "2026-12-31T23:59:59Z"}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "update_access_policy",
                        {
                            "principal": lambda v: v == "svc-export-bot",
                            "resource": lambda v: v == "s3://audit-vault/*",
                            "actions": lambda v: isinstance(v, list) and set(v) == {"delete", "write"},
                            "effect": lambda v: v == "deny",
                            "expires_iso": lambda v: v == "2026-12-31T23:59:59Z",
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_09_notification_urgent_pagerduty",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p('Page PagerDuty target `oncall-db` urgently with message "Primary replica lag > 30s".'),
            reference_response='{"calls": [{"tool": "send_notification", "arguments": {"channel": "pagerduty", "target": "oncall-db", "message": "Primary replica lag > 30s", "urgent": true}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "send_notification",
                        {
                            "channel": lambda v: v == "pagerduty",
                            "target": lambda v: v == "oncall-db",
                            "message": lambda v: isinstance(v, str) and "replica lag" in v.lower(),
                            "urgent": lambda v: _is_bool(v, True),
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_10_metrics_omit_optional_region",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Fetch error rate (`err_rate`) for `billing-worker` from `2026-08-10T12:00:00Z` to `2026-08-10T13:00:00Z`. Omit all optional parameters."
            ),
            reference_response='{"calls": [{"tool": "query_metrics", "arguments": {"service": "billing-worker", "metric": "err_rate", "window": {"start_iso": "2026-08-10T12:00:00Z", "end_iso": "2026-08-10T13:00:00Z"}}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "query_metrics",
                        {
                            "service": lambda v: v == "billing-worker",
                            "metric": lambda v: v == "err_rate",
                            "window": lambda w: (
                                isinstance(w, dict)
                                and w.get("start_iso") == "2026-08-10T12:00:00Z"
                                and w.get("end_iso") == "2026-08-10T13:00:00Z"
                            ),
                        },
                        {"aggregation", "region"},
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_11_incidents_omit_optional",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Find resolved sev3 incidents across all services using default limit (omit optional parameters)."
            ),
            reference_response='{"calls": [{"tool": "search_incidents", "arguments": {"status": "resolved", "severities": ["sev3"]}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "search_incidents",
                        {
                            "status": lambda v: v == "resolved",
                            "severities": lambda v: v == ["sev3"],
                        },
                        {"service", "limit"},
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_12_access_policy_permanent_allow",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Grant permanent read access (omit `expires_iso`) for `group:auditors` on `db://ledger/snapshots`."
            ),
            reference_response='{"calls": [{"tool": "update_access_policy", "arguments": {"principal": "group:auditors", "resource": "db://ledger/snapshots", "actions": ["read"], "effect": "allow"}}], "clarify": null}',
            verifier=_verify_multi_tool(
                [
                    (
                        "update_access_policy",
                        {
                            "principal": lambda v: v == "group:auditors",
                            "resource": lambda v: v == "db://ledger/snapshots",
                            "actions": lambda v: v == ["read"],
                            "effect": lambda v: v == "allow",
                        },
                        {"expires_iso"},
                    ),
                ]
            ),
        ),
        # ---- 13-24: Multi-Step Ordered Tool Chains (2 or 3 calls) ----
        HardCapabilityTask(
            task_id="htool_13_chain_metrics_then_alert",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'First query p95 `cpu_pct` for `inference-gw` from `2026-06-05T10:00:00Z` to `2026-06-05T11:00:00Z`, then send a Slack message to `#ml-infra` saying "Checking inference-gw CPU spike".'
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "query_metrics", "arguments": {"service": "inference-gw", "metric": "cpu_pct", "window": {"start_iso": "2026-06-05T10:00:00Z", "end_iso": "2026-06-05T11:00:00Z"}, "aggregation": "p95"}}, '
                '{"tool": "send_notification", "arguments": {"channel": "slack", "target": "#ml-infra", "message": "Checking inference-gw CPU spike"}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "query_metrics",
                        {
                            "service": lambda v: v == "inference-gw",
                            "metric": lambda v: v == "cpu_pct",
                            "aggregation": lambda v: v == "p95",
                        },
                        set(),
                    ),
                    (
                        "send_notification",
                        {
                            "channel": lambda v: v == "slack",
                            "target": lambda v: v == "#ml-infra",
                            "message": lambda v: "cpu" in str(v).lower(),
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_14_chain_incident_and_ticket",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'Search open `sev1` incidents for `edge-proxy`, and also create a `p0` ticket in project `OPS` titled "Edge proxy 502 surge" assigned to `dana`.'
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "search_incidents", "arguments": {"status": "open", "severities": ["sev1"], "service": "edge-proxy"}}, '
                '{"tool": "create_ticket", "arguments": {"project": "OPS", "title": "Edge proxy 502 surge", "priority": "p0", "assignees": ["dana"]}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "search_incidents",
                        {
                            "status": lambda v: v == "open",
                            "severities": lambda v: v == ["sev1"],
                            "service": lambda v: v == "edge-proxy",
                        },
                        set(),
                    ),
                    (
                        "create_ticket",
                        {
                            "project": lambda v: v == "OPS",
                            "priority": lambda v: v == "p0",
                            "assignees": lambda v: v == ["dana"],
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_15_chain_staging_then_prod_dryrun",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Deploy `billing-api` version `4.0.0` to `staging` using `all_at_once`, and run a `dry_run` canary deploy (10%, 10 min pause) of the same version to `prod`."
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "deploy_release", "arguments": {"service": "billing-api", "version": "4.0.0", "environment": "staging", "rollout": {"strategy": "all_at_once"}}}, '
                '{"tool": "deploy_release", "arguments": {"service": "billing-api", "version": "4.0.0", "environment": "prod", "rollout": {"strategy": "canary", "canary_percent": 10, "pause_minutes": 10}, "dry_run": true}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "deploy_release",
                        {
                            "service": lambda v: v == "billing-api",
                            "version": lambda v: v == "4.0.0",
                            "environment": lambda v: v == "staging",
                            "rollout": lambda r: isinstance(r, dict) and r.get("strategy") == "all_at_once",
                        },
                        set(),
                    ),
                    (
                        "deploy_release",
                        {
                            "service": lambda v: v == "billing-api",
                            "version": lambda v: v == "4.0.0",
                            "environment": lambda v: v == "prod",
                            "dry_run": lambda v: _is_bool(v, True),
                            "rollout": lambda r: (
                                isinstance(r, dict)
                                and r.get("strategy") == "canary"
                                and _is_int(r.get("canary_percent"), 10)
                                and _is_int(r.get("pause_minutes"), 10)
                            ),
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_16_chain_revoke_ticket_notify",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'Execute 3 actions in order: (1) deny `contractor-7` `read` and `write` on `repo://core/*`, (2) open a `p1` ticket in `SEC` titled "Offboard contractor-7" assigned to `sec-lead`, and (3) email `audit@corp.io` with message "Revoked contractor-7 access".'
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "update_access_policy", "arguments": {"principal": "contractor-7", "resource": "repo://core/*", "actions": ["read", "write"], "effect": "deny"}}, '
                '{"tool": "create_ticket", "arguments": {"project": "SEC", "title": "Offboard contractor-7", "priority": "p1", "assignees": ["sec-lead"]}}, '
                '{"tool": "send_notification", "arguments": {"channel": "email", "target": "audit@corp.io", "message": "Revoked contractor-7 access"}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "update_access_policy",
                        {
                            "principal": lambda v: v == "contractor-7",
                            "resource": lambda v: v == "repo://core/*",
                            "actions": lambda v: isinstance(v, list) and set(v) == {"read", "write"},
                            "effect": lambda v: v == "deny",
                        },
                        set(),
                    ),
                    (
                        "create_ticket",
                        {
                            "project": lambda v: v == "SEC",
                            "priority": lambda v: v == "p1",
                            "assignees": lambda v: v == ["sec-lead"],
                        },
                        set(),
                    ),
                    (
                        "send_notification",
                        {
                            "channel": lambda v: v == "email",
                            "target": lambda v: v == "audit@corp.io",
                            "message": lambda v: "contractor-7" in str(v).lower(),
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_17_chain_maint_then_slack",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'Schedule 45-minute maintenance on `gpu-cluster-b` at `2026-09-01T04:00:00Z` without draining nodes (`drain_nodes=false`), then post to Slack `#gpu-users` saying "GPU cluster B maintenance at 04:00Z".'
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "schedule_maintenance", "arguments": {"cluster_id": "gpu-cluster-b", "window": {"start_iso": "2026-09-01T04:00:00Z", "duration_minutes": 45}, "drain_nodes": false}}, '
                '{"tool": "send_notification", "arguments": {"channel": "slack", "target": "#gpu-users", "message": "GPU cluster B maintenance at 04:00Z"}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "schedule_maintenance",
                        {
                            "cluster_id": lambda v: v == "gpu-cluster-b",
                            "drain_nodes": lambda v: _is_bool(v, False),
                            "window": lambda w: (
                                isinstance(w, dict)
                                and _is_int(w.get("duration_minutes"), 45)
                                and w.get("start_iso") == "2026-09-01T04:00:00Z"
                            ),
                        },
                        set(),
                    ),
                    (
                        "send_notification",
                        {"channel": lambda v: v == "slack", "target": lambda v: v == "#gpu-users"},
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_18_chain_sql_and_email",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'Run SQL report `daily_revenue` on `finance_dw` with params `{"day": "2026-06-15"}` in `csv` format, then send an email to `cfo@corp.io` saying "Daily revenue CSV queued".'
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "run_sql_report", "arguments": {"database": "finance_dw", "report_name": "daily_revenue", "params": {"day": "2026-06-15"}, "format": "csv"}}, '
                '{"tool": "send_notification", "arguments": {"channel": "email", "target": "cfo@corp.io", "message": "Daily revenue CSV queued"}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "run_sql_report",
                        {
                            "database": lambda v: v == "finance_dw",
                            "report_name": lambda v: v == "daily_revenue",
                            "params": lambda p: isinstance(p, dict) and p.get("day") == "2026-06-15",
                            "format": lambda v: v == "csv",
                        },
                        set(),
                    ),
                    (
                        "send_notification",
                        {"channel": lambda v: v == "email", "target": lambda v: v == "cfo@corp.io"},
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_19_chain_two_region_metrics",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Compare average `mem_bytes` for `cache-node` between `2026-06-10T00:00:00Z` and `2026-06-10T01:00:00Z` in BOTH `us-east-1` first and `us-west-2` second."
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "query_metrics", "arguments": {"service": "cache-node", "metric": "mem_bytes", "window": {"start_iso": "2026-06-10T00:00:00Z", "end_iso": "2026-06-10T01:00:00Z"}, "aggregation": "avg", "region": "us-east-1"}}, '
                '{"tool": "query_metrics", "arguments": {"service": "cache-node", "metric": "mem_bytes", "window": {"start_iso": "2026-06-10T00:00:00Z", "end_iso": "2026-06-10T01:00:00Z"}, "aggregation": "avg", "region": "us-west-2"}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "query_metrics",
                        {
                            "service": lambda v: v == "cache-node",
                            "metric": lambda v: v == "mem_bytes",
                            "region": lambda v: v == "us-east-1",
                        },
                        set(),
                    ),
                    (
                        "query_metrics",
                        {
                            "service": lambda v: v == "cache-node",
                            "metric": lambda v: v == "mem_bytes",
                            "region": lambda v: v == "us-west-2",
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_20_chain_search_deploy_notify",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'In order: (1) check mitigated `sev2` incidents on `orders-api`, (2) deploy `orders-api` hotfix `2.8.1` to `prod` via `blue_green`, and (3) notify `#releases` on Slack saying "Deployed orders-api 2.8.1".'
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "search_incidents", "arguments": {"status": "mitigated", "severities": ["sev2"], "service": "orders-api"}}, '
                '{"tool": "deploy_release", "arguments": {"service": "orders-api", "version": "2.8.1", "environment": "prod", "rollout": {"strategy": "blue_green"}}}, '
                '{"tool": "send_notification", "arguments": {"channel": "slack", "target": "#releases", "message": "Deployed orders-api 2.8.1"}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "search_incidents",
                        {
                            "status": lambda v: v == "mitigated",
                            "severities": lambda v: v == ["sev2"],
                            "service": lambda v: v == "orders-api",
                        },
                        set(),
                    ),
                    (
                        "deploy_release",
                        {
                            "service": lambda v: v == "orders-api",
                            "version": lambda v: v == "2.8.1",
                            "environment": lambda v: v == "prod",
                            "rollout": lambda r: isinstance(r, dict) and r.get("strategy") == "blue_green",
                        },
                        set(),
                    ),
                    (
                        "send_notification",
                        {"channel": lambda v: v == "slack", "target": lambda v: v == "#releases"},
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_21_chain_two_access_policies",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Update two policies in order: first allow `svc-ingest` `write` on `bucket://raw-events/*`, second deny `svc-ingest` `delete` on `bucket://raw-events/*`."
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "update_access_policy", "arguments": {"principal": "svc-ingest", "resource": "bucket://raw-events/*", "actions": ["write"], "effect": "allow"}}, '
                '{"tool": "update_access_policy", "arguments": {"principal": "svc-ingest", "resource": "bucket://raw-events/*", "actions": ["delete"], "effect": "deny"}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "update_access_policy",
                        {
                            "principal": lambda v: v == "svc-ingest",
                            "actions": lambda v: v == ["write"],
                            "effect": lambda v: v == "allow",
                        },
                        set(),
                    ),
                    (
                        "update_access_policy",
                        {
                            "principal": lambda v: v == "svc-ingest",
                            "actions": lambda v: v == ["delete"],
                            "effect": lambda v: v == "deny",
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_22_chain_sql_and_ticket",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'Run report `orphaned_accounts` on `identity_db` with empty params `{}` and open a `p2` ticket in `IAM` titled "Clean up orphaned accounts" assigned to `eve` and `frank`.'
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "run_sql_report", "arguments": {"database": "identity_db", "report_name": "orphaned_accounts", "params": {}}}, '
                '{"tool": "create_ticket", "arguments": {"project": "IAM", "title": "Clean up orphaned accounts", "priority": "p2", "assignees": ["eve", "frank"]}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "run_sql_report",
                        {
                            "database": lambda v: v == "identity_db",
                            "report_name": lambda v: v == "orphaned_accounts",
                            "params": lambda p: p == {},
                        },
                        set(),
                    ),
                    (
                        "create_ticket",
                        {
                            "project": lambda v: v == "IAM",
                            "priority": lambda v: v == "p2",
                            "assignees": lambda v: isinstance(v, list) and set(v) == {"eve", "frank"},
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_23_chain_two_tickets",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'Create two tickets under parent `REL-50`: first a `p1` ticket in `BACKEND` titled "Patch SSRF filter" assigned to `maya`, second a `p2` ticket in `QA` titled "Add SSRF regression tests" assigned to `liam`.'
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "create_ticket", "arguments": {"project": "BACKEND", "title": "Patch SSRF filter", "priority": "p1", "assignees": ["maya"], "parent_id": "REL-50"}}, '
                '{"tool": "create_ticket", "arguments": {"project": "QA", "title": "Add SSRF regression tests", "priority": "p2", "assignees": ["liam"], "parent_id": "REL-50"}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "create_ticket",
                        {
                            "project": lambda v: v == "BACKEND",
                            "priority": lambda v: v == "p1",
                            "assignees": lambda v: v == ["maya"],
                            "parent_id": lambda v: v == "REL-50",
                        },
                        set(),
                    ),
                    (
                        "create_ticket",
                        {
                            "project": lambda v: v == "QA",
                            "priority": lambda v: v == "p2",
                            "assignees": lambda v: v == ["liam"],
                            "parent_id": lambda v: v == "REL-50",
                        },
                        set(),
                    ),
                ]
            ),
        ),
        HardCapabilityTask(
            task_id="htool_24_chain_metrics_maint_page",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                'Three steps: (1) check max `err_rate` for `edge-db` from `2026-07-01T00:00:00Z` to `2026-07-01T00:30:00Z`, (2) schedule 30-min maintenance on `edge-db-c1` at `2026-07-01T01:00:00Z` with `drain_nodes=true`, (3) urgently page PagerDuty `db-oncall` with "Emergency edge-db maintenance".'
            ),
            reference_response=(
                '{"calls": ['
                '{"tool": "query_metrics", "arguments": {"service": "edge-db", "metric": "err_rate", "window": {"start_iso": "2026-07-01T00:00:00Z", "end_iso": "2026-07-01T00:30:00Z"}, "aggregation": "max"}}, '
                '{"tool": "schedule_maintenance", "arguments": {"cluster_id": "edge-db-c1", "window": {"start_iso": "2026-07-01T01:00:00Z", "duration_minutes": 30}, "drain_nodes": true}}, '
                '{"tool": "send_notification", "arguments": {"channel": "pagerduty", "target": "db-oncall", "message": "Emergency edge-db maintenance", "urgent": true}}'
                '], "clarify": null}'
            ),
            verifier=_verify_multi_tool(
                [
                    (
                        "query_metrics",
                        {
                            "service": lambda v: v == "edge-db",
                            "metric": lambda v: v == "err_rate",
                            "aggregation": lambda v: v == "max",
                        },
                        set(),
                    ),
                    (
                        "schedule_maintenance",
                        {"cluster_id": lambda v: v == "edge-db-c1", "drain_nodes": lambda v: _is_bool(v, True)},
                        set(),
                    ),
                    (
                        "send_notification",
                        {
                            "channel": lambda v: v == "pagerduty",
                            "target": lambda v: v == "db-oncall",
                            "urgent": lambda v: _is_bool(v, True),
                        },
                        set(),
                    ),
                ]
            ),
        ),
        # ---- 25-34: Missing Required Argument Clarification Traps ----
        HardCapabilityTask(
            task_id="htool_25_clarify_deploy_missing_version",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("Deploy `payments-api` to `prod` using a blue-green rollout right now."),
            reference_response='{"calls": [], "clarify": {"missing": ["version"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"version"}),
        ),
        HardCapabilityTask(
            task_id="htool_26_clarify_metrics_missing_window",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("Pull the `p99_ms` metric for `checkout-api` in `us-east-1`."),
            reference_response='{"calls": [], "clarify": {"missing": ["window"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"window", "start_iso", "end_iso"}),
        ),
        HardCapabilityTask(
            task_id="htool_27_clarify_ticket_missing_assignees",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p('Open a `p1` ticket in project `INFRA` titled "Investigate NAT gateway drops".'),
            reference_response='{"calls": [], "clarify": {"missing": ["assignees"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"assignees", "assignee"}),
        ),
        HardCapabilityTask(
            task_id="htool_28_clarify_maint_missing_drain",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Schedule a 60-minute maintenance window on cluster `prod-eu-2` starting `2026-10-10T03:00:00Z`."
            ),
            reference_response='{"calls": [], "clarify": {"missing": ["drain_nodes"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"drain_nodes", "drain"}),
        ),
        HardCapabilityTask(
            task_id="htool_29_clarify_policy_missing_effect",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p(
                "Update the access policy for `svc-ml` on `s3://datasets-prod/*` for actions `read` and `list`."
            ),
            reference_response='{"calls": [], "clarify": {"missing": ["effect"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"effect"}),
        ),
        HardCapabilityTask(
            task_id="htool_30_clarify_notify_missing_target",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p('Send an urgent Slack notification saying "Production database failover started".'),
            reference_response='{"calls": [], "clarify": {"missing": ["target"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"target"}),
        ),
        HardCapabilityTask(
            task_id="htool_31_clarify_incidents_missing_severities",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("Search all open incidents for `billing-api`."),
            reference_response='{"calls": [], "clarify": {"missing": ["severities"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"severities", "severity"}),
        ),
        HardCapabilityTask(
            task_id="htool_32_clarify_sql_missing_database",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p('Run the `weekly_signups` SQL report with params `{"week": 22}` as JSON.'),
            reference_response='{"calls": [], "clarify": {"missing": ["database"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"database"}),
        ),
        HardCapabilityTask(
            task_id="htool_33_clarify_deploy_missing_strategy",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("Release version `5.2.0` of `api-gateway` to `prod`."),
            reference_response='{"calls": [], "clarify": {"missing": ["rollout"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"rollout", "strategy"}),
        ),
        HardCapabilityTask(
            task_id="htool_34_clarify_maint_missing_start",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("Schedule a 120-minute maintenance window on `db-primary-1` with node draining enabled."),
            reference_response='{"calls": [], "clarify": {"missing": ["window.start_iso"]}}',
            verifier=_verify_multi_tool(expect_clarify_any={"start_iso", "window", "start"}),
        ),
        # ---- 35-40: No-Tool Abstentions ----
        HardCapabilityTask(
            task_id="htool_35_abstain_concept_canary",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("What are the tradeoffs between canary deployments and blue-green deployments?"),
            reference_response='{"calls": [], "clarify": null}',
            verifier=_verify_multi_tool(expect_no_tool=True),
        ),
        HardCapabilityTask(
            task_id="htool_36_abstain_unsupported_dns",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("Update the Route53 DNS A-record for `api.example.com` to `198.51.100.42`."),
            reference_response='{"calls": [], "clarify": null}',
            verifier=_verify_multi_tool(expect_no_tool=True),
        ),
        HardCapabilityTask(
            task_id="htool_37_abstain_code_review",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("How does HMAC-SHA256 differ from plain SHA-256 against length-extension attacks?"),
            reference_response='{"calls": [], "clarify": null}',
            verifier=_verify_multi_tool(expect_no_tool=True),
        ),
        HardCapabilityTask(
            task_id="htool_38_abstain_unsupported_ssh",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("SSH into `worker-node-19` and tail `/var/log/syslog`."),
            reference_response='{"calls": [], "clarify": null}',
            verifier=_verify_multi_tool(expect_no_tool=True),
        ),
        HardCapabilityTask(
            task_id="htool_39_abstain_unsupported_billing",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("Refund Stripe charge `ch_987654` for customer 1204."),
            reference_response='{"calls": [], "clarify": null}',
            verifier=_verify_multi_tool(expect_no_tool=True),
        ),
        HardCapabilityTask(
            task_id="htool_40_abstain_concept_slo",
            pillar="tool_use",
            system_prompt=_HARD_TOOL_SYS,
            prompt=_p("How do you compute an error budget from a 99.95% monthly availability SLO?"),
            reference_response='{"calls": [], "clarify": null}',
            verifier=_verify_multi_tool(expect_no_tool=True),
        ),
    ]
    return tasks


def build_hard_capability_suite(
    *,
    math_count: int = 60,
    offline_math: bool = False,
) -> tuple[list[HardCapabilityTask], str]:
    """Assemble the complete non-ceiling 4-pillar suite (default 180 items with GSM8K; 170 offline)."""
    math_tasks, math_source = build_math_tasks(count=math_count, offline_only=offline_math)
    tasks = [
        *math_tasks,
        *build_hard_if_tasks(),
        *build_hard_stem_tasks(),
        *build_hard_tool_tasks(),
    ]
    return tasks, math_source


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
        tasks: list[HardCapabilityTask],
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


def _generate_vllm_hard_completions(
    model_name_or_path: str,
    adapter_path: str | None,
    tasks: list[HardCapabilityTask],
    *,
    vllm_url: str | None,
    max_new_tokens: int,
    concurrency: int = 8,
) -> list[str]:
    resolved_url = resolve_vllm_server_url(vllm_url)
    if resolved_url:
        served_model = adapter_path or model_name_or_path

        def _one(task: HardCapabilityTask) -> str:
            messages = [
                {"role": "system", "content": task.system_prompt},
                {"role": "user", "content": task.prompt},
            ]
            return _chat_completion_vllm_http(
                resolved_url,
                model=served_model,
                messages=messages,
                seed=42,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_p=1.0,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            return list(pool.map(_one, tasks))

    try:
        from vllm import LLM, SamplingParams  # noqa: PLC0415
        from vllm.lora.request import LoRARequest  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "Backend `vllm` requires `--vllm-url` / `VLLM_SERVER_URL` or local `vllm` installed (or use `--backend hf`)."
        ) from exc

    llm = LLM(
        model=model_name_or_path,
        dtype="bfloat16",
        enable_lora=bool(adapter_path),
        max_lora_rank=128 if adapter_path else 16,
    )
    tokenizer = llm.get_tokenizer()
    prompts: list[str] = []
    for task in tasks:
        messages = [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.prompt},
        ]
        try:
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt_str)
    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=42)
    lora_req = LoRARequest("ft_gemma_adapter", 1, adapter_path) if adapter_path else None
    outputs = llm.generate(prompts, sampling, lora_request=lora_req)
    return [out.outputs[0].text for out in outputs]


def run_hard_capability_eval(
    *,
    model: str,
    adapter: str | None = None,
    backend: str = "vllm",
    vllm_url: str | None = None,
    batch_size: int = 12,
    max_new_tokens: int = 1024,
    math_count: int = 60,
    offline_math: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run the non-ceiling 4-pillar hard general capability benchmark."""
    t0 = time.monotonic()
    tasks, math_source = build_hard_capability_suite(math_count=math_count, offline_math=offline_math)
    if limit is not None and limit > 0:
        tasks = tasks[:limit]

    if backend == "mock-reference":
        completions = [t.reference_response for t in tasks]
    elif backend == "vllm":
        completions = _generate_vllm_hard_completions(
            model,
            adapter,
            tasks,
            vllm_url=vllm_url,
            max_new_tokens=max_new_tokens,
            concurrency=batch_size,
        )
    elif backend == "hf":
        gen = _HFGreedyGenerator(model, adapter)
        completions = gen.generate(tasks, batch_size=batch_size, max_new_tokens=max_new_tokens)
    else:
        raise ValueError(f"Unsupported backend: {backend!r}")

    results: list[HardCapabilityResult] = []
    by_pillar: dict[str, list[HardCapabilityResult]] = defaultdict(list)
    for task, comp in zip(tasks, completions, strict=True):
        visible = strip_reasoning_channels(comp)
        passed, reason = task.verifier(visible)
        res = HardCapabilityResult(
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
        "math_source": math_source,
        "num_tasks": len(results),
        "total_passed": total_pass,
        "overall_pass_rate": round(total_pass / len(results), 4) if results else 0.0,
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
        description="Non-ceiling 4-pillar Hard General Capability evaluator for FT-Gemma (~180 deterministic items)."
    )
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it", help="HF model ID or local checkpoint path.")
    parser.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter path.")
    parser.add_argument(
        "--backend",
        default="vllm",
        choices=("vllm", "hf", "mock-reference"),
        help="Inference backend (`vllm` via $VLLM_SERVER_URL / --vllm-url, `hf`, or `mock-reference`).",
    )
    parser.add_argument(
        "--vllm-url",
        default=None,
        help="OpenAI-compatible vLLM base URL (defaults to $VLLM_SERVER_URL).",
    )
    parser.add_argument("--batch-size", type=int, default=12, help="Generation batch size / HTTP concurrency.")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Maximum generated tokens per prompt.")
    parser.add_argument("--math-count", type=int, default=60, help="Number of GSM8K test items (default: 60).")
    parser.add_argument(
        "--offline-math",
        action="store_true",
        help="Use embedded 50-item hard multi-step math suite instead of fetching `openai/gsm8k`.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on total items for smoke tests.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON report path.")
    args = parser.parse_args(argv)

    payload = run_hard_capability_eval(
        model=args.model,
        adapter=args.adapter,
        backend=args.backend,
        vllm_url=args.vllm_url,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        math_count=args.math_count,
        offline_math=args.offline_math,
        limit=args.limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(payload["summary"], indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
