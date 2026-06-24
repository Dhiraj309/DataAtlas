from __future__ import annotations

from typing import Any

from datasets import load_dataset


def load_sample_rows(
    repo_id: str,
    config: str | None,
    split: str,
    max_rows: int,
) -> list[dict[str, Any]]:
    dataset = load_dataset(
        repo_id,
        name=config,
        split=split,
        streaming=True,
    )

    rows: list[dict[str, Any]] = []

    for idx, row in enumerate(dataset):
        if idx >= max_rows:
            break

        rows.append(dict(row))

    return rows


def guess_text_column(rows: list[dict[str, Any]]) -> str | None:
    if not rows:
        return None

    preferred_names = [
        "text",
        "content",
        "prompt",
        "response",
        "instruction",
        "output",
        "question",
        "answer",
        "messages",
    ]

    columns = list(rows[0].keys())

    for name in preferred_names:
        if name in columns:
            return name

    string_scores: dict[str, int] = {}

    for row in rows[:100]:
        for key, value in row.items():
            if isinstance(value, str):
                string_scores[key] = string_scores.get(key, 0) + len(value)

    if not string_scores:
        return None

    return max(string_scores, key=string_scores.get)