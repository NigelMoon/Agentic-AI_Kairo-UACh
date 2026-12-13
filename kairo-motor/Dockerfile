FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src

RUN useradd --create-home appuser \
    && mkdir -p /data /app/.cache/huggingface \
    && chown -R appuser:appuser /app /data
USER appuser

CMD ["python", "-m", "kairo.main"]