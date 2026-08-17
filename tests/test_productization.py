from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_docker_is_non_root_healthy_and_excludes_private_artifacts():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "USER app" in dockerfile and "HEALTHCHECK" in dockerfile and "APP_MODE=demo" in dockerfile
    for value in ("data/raw", "data/processed", "outputs", ".env", "*.joblib", "*.safetensors"):
        assert value in ignore


def test_ci_is_lightweight_and_needs_no_secret_or_large_model():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    rendered = str(workflow)
    assert "requirements-ci.txt" in rendered and "pytest -q" in rendered and "ruff check" in rendered
    assert "RAG_API_KEY" not in rendered and "requirements.txt" not in rendered


def test_sanitized_demo_dataset_is_utf8_and_contains_no_contact_data():
    raw = (ROOT / "data/sample/demo_jobs.csv").read_text(encoding="utf-8")
    assert "Kỹ sư" in raw and "Ã" not in raw and "@" not in raw
    frame = pd.read_csv(ROOT / "data/sample/demo_jobs.csv")
    assert len(frame) == 8 and frame.job_id.str.startswith("demo-").all()


def test_readme_commands_and_entrypoints_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for value in ("src.api.main:app", "streamlit_app.py", "scripts.audit_public_repo", "Dockerfile", "POST /explain"):
        assert value in readme
    for path in ("streamlit_app.py", "src/api/main.py", "configs/app.yaml", "requirements-demo.txt", ".env.example"):
        assert (ROOT / path).exists()
