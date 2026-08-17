# Vietnamese Job Intelligence

An AI-powered platform for analyzing Vietnamese job postings. It classifies job descriptions into career categories, retrieves similar positions, and produces evidence-based insights from verifiable recruitment data.

> This is a portfolio project. Demo mode uses a small sanitized dataset and does not require API keys, model checkpoints, or the original VietJobs dataset.

## Key Features

- **Job classification:** predicts one of 16 career categories from a job title or description.
- **Similar-job search:** retrieves and ranks relevant positions for a natural-language query.
- **Grounded insights:** combines classification and retrieved evidence to explain the result.
- **Demo and API interfaces:** provides a Streamlit application for exploration and a FastAPI service for integration.

## Demo

### 1. Job Classification

Enter a Vietnamese job title or description to identify the most suitable career category.

![Job classification demo](assets/demo-classification.png)

### 2. Similar Jobs

Search the sanitized demo corpus and inspect ranked jobs with their metadata and retrieval scores.

![Similar jobs demo](assets/demo-similar-jobs.png)

### 3. Grounded Insights

Generate an explanation supported by retrieved job evidence without allowing the generation layer to override the classifier.

![Grounded insights demo](assets/demo-insights.png)

## Quick Start

Requirements:

- Python 3.11
- Git

### Windows PowerShell

```powershell
git clone <REPOSITORY_URL>
cd vietnamese-job-category-classifier

python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt

$env:APP_MODE="demo"
.\.venv\Scripts\streamlit run streamlit_app.py
```

### macOS/Linux

```bash
git clone <REPOSITORY_URL>
cd vietnamese-job-category-classifier

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

APP_MODE=demo streamlit run streamlit_app.py
```

If the browser does not open automatically, visit `http://localhost:8501`.

## Run the Demo API

### Windows PowerShell

```powershell
$env:APP_MODE="demo"
.\.venv\Scripts\uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### macOS/Linux

```bash
APP_MODE=demo uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Available resources:

- Health check: `http://localhost:8000/health`
- Swagger UI: `http://localhost:8000/docs`
- Main endpoints: `POST /classify`, `POST /search`, and `POST /explain`

## Run with Docker

```bash
docker build -t vietnamese-job-intelligence .
docker run --rm -p 8000:8000 vietnamese-job-intelligence
```

Open `http://localhost:8000/docs` after the container becomes healthy.

## Development Status

This project is under active development. Current work focuses on improving classification accuracy, retrieval quality, and the full-mode setup while keeping the demo simple and reproducible.

## Data and Artifact Policy

Do not commit API keys, applicant data, restricted job data, model checkpoints, or generated artifacts. See the [technical guide](docs/PROJECT_GUIDE.md) for dataset terms, artifact requirements, and full reproduction instructions.
