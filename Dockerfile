FROM python:3.12-slim

LABEL description="Transaction Risk Scoring API"

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/models/current

COPY service/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY local_inference.py ./

COPY service/app.py ./service/app.py

RUN useradd --create-home --uid 10001 appuser

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"]

CMD ["python", "-m", "uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8080"]