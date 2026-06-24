from __future__ import annotations

from statistics import mean, median

from transformers import AutoTokenizer

from dataatlas.models import TextStats


def analyze_text_lengths(
    rows: list[dict],
    text_column: str,
    tokenizer_id: str,
) -> TextStats:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

    char_lengths: list[int] = []
    token_lengths: list[int] = []

    for row in rows:
        value = row.get(text_column)

        if not isinstance(value, str):
            continue

        text = value.strip()

        if not text:
            continue

        char_lengths.append(len(text))
        token_lengths.append(len(tokenizer.encode(text, add_special_tokens=False)))

    if not char_lengths:
        return TextStats(rows_analyzed=0, text_column=text_column)

    return TextStats(
        rows_analyzed=len(char_lengths),
        text_column=text_column,
        min_chars=min(char_lengths),
        max_chars=max(char_lengths),
        mean_chars=mean(char_lengths),
        median_chars=median(char_lengths),
        min_tokens=min(token_lengths),
        max_tokens=max(token_lengths),
        mean_tokens=mean(token_lengths),
        median_tokens=median(token_lengths),
    )