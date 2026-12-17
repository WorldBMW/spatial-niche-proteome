# spatial-niche-proteome — reproducible CPU image for the five-axis protocol.
# Build:  docker build -t spatial-niche-proteome .
# Run:    docker run --rm -v /path/to/CPTAC_omics:/app/data/raw/CPTAC/omics spatial-niche-proteome demo
#         (mount your CPTAC omics CSV directory; the 203-case feature matrix is bundled)
FROM python:3.11-slim
LABEL org.opencontainers.image.title="spatial-niche-proteome" \
      org.opencontainers.image.description="Five-axis stress-test protocol linking pathology foundation-model morphology to bulk omics" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# build toolchain for any source-only scientific wheels
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

# install metadata first to leverage layer caching
COPY pyproject.toml README.md ./
COPY src ./src

# the 203-case NSCLC feature matrix ships with the repo (CPU reproduction, no GPU embedding needed)
COPY results_vitl14_jbi/all_features_omics_aligned_frozen.csv \
     results_vitl14_jbi/all_features_omics_aligned.csv \
     ./results_vitl14_jbi/

RUN pip install --upgrade pip \
 && pip install -e ".[enrich]"

# CPTAC omics matrices are large; mount them externally instead of baking into the image
VOLUME ["/app/data/raw/CPTAC/omics", "/app/results"]

ENTRYPOINT ["snptest"]
CMD ["--help"]
