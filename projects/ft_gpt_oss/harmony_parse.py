"""Exact Harmony channel parser for gpt-oss-20b raw token/text completions."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class HarmonyParsed:
    thinking: str
    content: str
    analysis_tokens: int
    final_tokens: int
    total_tokens: int
    has_final: bool
    truncated: bool


_FINAL_MARKERS = (
    "<|start|>assistant<|channel|>final<|message|>",
    "<|channel|>final<|message|>",
)
_ANALYSIS_PREFIXES = (
    "<|start|>assistant<|channel|>analysis<|message|>",
    "<|channel|>analysis<|message|>",
    "analysis<|message|>",
)


def parse_harmony_output(
    raw_text: str,
    token_ids: list[int] | None,
    tokenizer,
    finish_reason: str = "stop",
) -> HarmonyParsed:
    """Split a raw (skip_special_tokens=False) gpt-oss-20b completion into (analysis, final) + exact token counts."""
    text = raw_text or ""
    total_toks = len(token_ids) if token_ids is not None else len(tokenizer.encode(text, add_special_tokens=False))
    truncated = finish_reason == "length"

    # Strip trailing stop tokens
    cleaned = re.sub(r"(<\|return\|>|<\|end\|>|<\|endoftext\|>)+\s*$", "", text)

    split_pos = -1
    marker_len = 0
    for marker in _FINAL_MARKERS:
        idx = cleaned.rfind(marker)
        if idx != -1:
            split_pos = idx
            marker_len = len(marker)
            break

    if split_pos != -1:
        raw_analysis = cleaned[:split_pos]
        raw_final = cleaned[split_pos + marker_len :]
        # Clean leading analysis header & trailing <|end|>
        for pref in _ANALYSIS_PREFIXES:
            if raw_analysis.startswith(pref):
                raw_analysis = raw_analysis[len(pref) :]
                break
        raw_analysis = re.sub(r"<\|end\|>\s*$", "", raw_analysis).strip()
        # Strip any residual special tokens inside final
        raw_final = re.sub(r"<\|[^|]+\|>", "", raw_final).strip()
        a_toks = len(tokenizer.encode(raw_analysis, add_special_tokens=False)) if raw_analysis else 0
        f_toks = len(tokenizer.encode(raw_final, add_special_tokens=False)) if raw_final else 0
        return HarmonyParsed(
            thinking=raw_analysis,
            content=raw_final,
            analysis_tokens=a_toks,
            final_tokens=f_toks,
            total_tokens=total_toks,
            has_final=bool(raw_final),
            truncated=truncated,
        )

    # Fallback: check if model emitted analysis without closing into final (classic overthinking cutoff!)
    for pref in _ANALYSIS_PREFIXES:
        if cleaned.startswith(pref):
            raw_analysis = re.sub(r"<\|end\|>\s*$", "", cleaned[len(pref) :]).strip()
            a_toks = len(tokenizer.encode(raw_analysis, add_special_tokens=False)) if raw_analysis else total_toks
            return HarmonyParsed(
                thinking=raw_analysis,
                content="",
                analysis_tokens=a_toks,
                final_tokens=0,
                total_tokens=total_toks,
                has_final=False,
                truncated=True,
            )

    # Fallback: plain text with no channel headers (strip any leading <|message|>)
    plain = re.sub(r"^<\|message\|>", "", cleaned)
    plain = re.sub(r"<\|[^|]+\|>", "", plain).strip()
    f_toks = len(tokenizer.encode(plain, add_special_tokens=False)) if plain else 0
    return HarmonyParsed(
        thinking="",
        content=plain,
        analysis_tokens=0,
        final_tokens=f_toks,
        total_tokens=total_toks,
        has_final=bool(plain),
        truncated=truncated,
    )
