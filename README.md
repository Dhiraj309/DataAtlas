# DataAtlas

CLI-based Hugging Face dataset intelligence.

DataAtlas analyzes Hugging Face datasets without becoming a web application.

## Current scope

- Hub metadata
- Dataset Viewer metadata
- Dataset configs and splits
- Schema/features
- Bounded streaming sample
- Text-column detection
- Character length statistics
- Token length statistics

## Install

```bash
uv sync --dev
```

## Run metadata analysis

```bash
uv run dataatlas metadata cornell-movie-review-data/rotten_tomatoes
```

## Run text/token analysis

```bash
uv run dataatlas analyze cornell-movie-review-data/rotten_tomatoes \
  --split train \
  --max-rows 1000 \
  --tokenizer gpt2
```

## JSON metadata output

```bash
uv run dataatlas metadata cornell-movie-review-data/rotten_tomatoes --json
```

## Save full analysis report

```bash
mkdir -p reports

uv run dataatlas analyze cornell-movie-review-data/rotten_tomatoes \
  --split train \
  --max-rows 1000 \
  --output reports/rotten_tomatoes.json
```