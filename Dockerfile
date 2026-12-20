FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# libgomp1 is needed by xgboost on slim images
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements-base.txt requirements-genai.txt ./
# CPU-only torch keeps the image ~2 GB smaller
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-base.txt -r requirements-genai.txt

# Bake the embedding model into the image (no download at runtime)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY src ./src
COPY artifacts ./artifacts
COPY reports ./reports
COPY data/policies ./data/policies
RUN python -m src.advisor.ingest
RUN mkdir -p logs

EXPOSE 8000 8501
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
