from __future__ import annotations

import re
from typing import Any

import httpx
from huggingface_hub import HfApi

from dataatlas.models import HubMetadata, ViewerMetadata

DATASET_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
DATASETS_SERVER = "https://datasets-server.huggingface.co"


class DataAtlasError(RuntimeError):
    pass


def validate_dataset_id(repo_id: str) -> str:
    repo_id = repo_id.strip()

    if not DATASET_ID_RE.match(repo_id):
        raise DataAtlasError(
            "Dataset id must look like 'namespace/name', for example "
            "'cornell-movie-review-data/rotten_tomatoes'."
        )

    return repo_id


def _get_json(path: str, params: dict[str, Any]) -> dict[str, Any]:
    url = f"{DATASETS_SERVER}{path}"

    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.get(url, params=params)
            response.raise_for_status()
            return response.json()

    except httpx.HTTPStatusError as exc:
        raise DataAtlasError(
            f"Dataset Viewer API failed: {exc.response.status_code} {url}"
        ) from exc

    except httpx.HTTPError as exc:
        raise DataAtlasError(f"Dataset Viewer API request failed: {url}") from exc


def fetch_hub_metadata(repo_id: str) -> HubMetadata:
    repo_id = validate_dataset_id(repo_id)
    api = HfApi()

    try:
        info = api.dataset_info(repo_id=repo_id)
    except Exception as exc:
        raise DataAtlasError(f"Could not fetch Hub metadata for {repo_id}") from exc

    return HubMetadata(
        repo_id=repo_id,
        sha=getattr(info, "sha", None),
        author=getattr(info, "author", None),
        downloads=getattr(info, "downloads", None),
        likes=getattr(info, "likes", None),
        tags=list(getattr(info, "tags", []) or []),
    )


def fetch_viewer_metadata(
    repo_id: str,
    config: str | None = None,
    split: str | None = None,
) -> tuple[ViewerMetadata, list[str], str | None, str | None]:
    repo_id = validate_dataset_id(repo_id)
    warnings: list[str] = []

    is_valid = None
    configs: list[str] = []
    splits: list[str] = []
    features: dict[str, Any] = {}
    size: dict[str, Any] = {}
    statistics: dict[str, Any] = {}
    parquet: dict[str, Any] = {}

    try:
        valid_json = _get_json("/is-valid", {"dataset": repo_id})
        is_valid = valid_json.get("valid")
    except DataAtlasError:
        warnings.append("Could not determine Dataset Viewer validity.")

    try:
        splits_json = _get_json("/splits", {"dataset": repo_id})

        for item in splits_json.get("splits", []):
            cfg = item.get("config")
            spl = item.get("split")

            if cfg and cfg not in configs:
                configs.append(cfg)

            if spl and spl not in splits:
                splits.append(spl)

    except DataAtlasError:
        warnings.append("Could not fetch splits.")

    selected_config = config or (configs[0] if configs else None)
    selected_split = split or (splits[0] if splits else None)

    info_params: dict[str, Any] = {"dataset": repo_id}
    if selected_config:
        info_params["config"] = selected_config

    try:
        info_json = _get_json("/info", info_params)
        features = info_json.get("dataset_info", {}).get("features", {}) or {}
    except DataAtlasError:
        warnings.append("Could not fetch schema/features.")

    try:
        size = _get_json("/size", {"dataset": repo_id}) or {}
    except DataAtlasError:
        warnings.append("Could not fetch size.")

    stats_params: dict[str, Any] = {"dataset": repo_id}
    if selected_config:
        stats_params["config"] = selected_config
    if selected_split:
        stats_params["split"] = selected_split

    try:
        statistics = _get_json("/statistics", stats_params) or {}
    except DataAtlasError:
        warnings.append("Could not fetch statistics.")

    try:
        parquet = _get_json("/parquet", {"dataset": repo_id}) or {}
    except DataAtlasError:
        warnings.append("Could not fetch Parquet file list.")

    return (
        ViewerMetadata(
            is_valid=is_valid,
            configs=configs,
            splits=splits,
            features=features,
            size=size,
            statistics=statistics,
            parquet=parquet,
        ),
        warnings,
        selected_config,
        selected_split,
    )