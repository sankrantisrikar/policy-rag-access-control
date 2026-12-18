# NOT BUILT in the authoring environment (no Docker daemon there). Treat as unverified.
FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag ./rag
COPY corpus ./corpus
COPY config ./config
COPY sql ./sql

# The audit log lives in this database. Mount a volume at /data to keep it.
ENV RAG_DB_PATH=/data/rag.db
RUN mkdir -p /data && useradd --create-home appuser && chown -R appuser /data /app
USER appuser

EXPOSE 8000
# The service ingests the corpus on first start if the database is empty.
CMD ["uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
