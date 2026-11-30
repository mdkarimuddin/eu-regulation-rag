FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data

# Default = Render Free (512MB): no sentence-transformers, hashing index.
# Quality local/paid image (needs ~2GB RAM):
#   docker build --build-arg PIP_EXTRAS=embeddings,anthropic --build-arg EMBEDDER=st -t eu-regulation-rag .
ARG PIP_EXTRAS=anthropic
ARG EMBEDDER=hashing

# git is required because llm-eval-harness is installed from GitHub, not PyPI.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && pip install --no-cache-dir ".[${PIP_EXTRAS}]" \
    && apt-get purge -y git \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# Build the index at image build time so the container starts fast.
RUN eurag build-index --processed data/processed --embedder ${EMBEDDER} --out /app/index
ENV EURAG_INDEX=/app/index
ENV EURAG_EMBEDDER=${EMBEDDER}
# Render/Fly set PORT; default 8000 for local Docker.
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "eurag serve --host 0.0.0.0 --port ${PORT:-8000}"]
