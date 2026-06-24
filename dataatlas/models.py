from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HubMetadata(BaseModel):
    repo_id: str
    sha: str | None = None
    author: str | None = None
    downloads: int | None = None
    likes: int | None = None
    tags: list[str] = Field(default_factory=list)


class ViewerMetadata(BaseModel):
    is_valid: bool | None = None
    configs: list[str] = Field(default_factory=list)
    splits: list[str] = Field(default_factory=list)
    features: dict[str, Any] = Field(default_factory=dict)
    size: dict[str, Any] = Field(default_factory=dict)
    statistics: dict[str, Any] = Field(default_factory=dict)
    parquet: dict[str, Any] = Field(default_factory=dict)


class TextStats(BaseModel):
    rows_analyzed: int
    text_column: str
    min_chars: int | None = None
    max_chars: int | None = None
    mean_chars: float | None = None
    median_chars: float | None = None
    min_tokens: int | None = None
    max_tokens: int | None = None
    mean_tokens: float | None = None
    median_tokens: float | None = None


class DatasetReport(BaseModel):
    schema_version: str = "0.1"
    repo_id: str
    config: str | None = None
    split: str | None = None
    hub: HubMetadata
    viewer: ViewerMetadata
    text_stats: TextStats | None = None
    warnings: list[str] = Field(default_factory=list)