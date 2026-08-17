FROM python:3.11.9-slim@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_MODE=demo

WORKDIR /app
COPY requirements-demo.txt ./
RUN python -m pip install --upgrade pip==25.1.1 && python -m pip install -r requirements-demo.txt

RUN groupadd --system app && useradd --system --gid app --home /app app
COPY --chown=app:app src ./src
COPY --chown=app:app configs ./configs
COPY --chown=app:app data/sample ./data/sample
COPY --chown=app:app streamlit_app.py pyproject.toml ./

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 CMD python -c "import json,urllib.request; data=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)); raise SystemExit(0 if data.get('service_healthy') else 1)"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
