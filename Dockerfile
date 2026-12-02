# Build stage: turn the prediction files into the on-disk serving data
# (serving_data.py), so the app reads records and probabilities from disk
# instead of holding them in memory.
FROM python:3.12-slim AS serving

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY serving_data.py .
COPY predictions/proba_matrix.npz predictions/papers_slim.json \
     predictions/journals.json predictions/percentile_grid.npz \
     predictions/neighbours.npz predictions/neighbour_dois.json predictions/
COPY labeled_dataset_slim.json labeled_dataset.json
RUN python serving_data.py --predictions-dir predictions \
        --training-dataset labeled_dataset.json \
    && rm predictions/proba_matrix.npz predictions/papers_slim.json \
          predictions/percentile_grid.npz predictions/neighbours.npz \
          predictions/neighbour_dois.json

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY webapp.py serving_data.py ./
COPY templates/ templates/
COPY static/ static/

COPY --from=serving /build/predictions/ predictions/
# Abstracts and their full-text search index stay in SQLite on disk.
COPY predictions/abstracts.db predictions/
COPY predictions/meta.json predictions/
COPY predictions/community_reviews.json predictions/

EXPOSE 8080

# No --preload: with a single worker, preloading makes the master hold the
# data and CPython refcount churn copies it into the worker (copy-on-write
# defeat), roughly doubling RSS. Letting the lone worker load it once keeps
# memory ~1x.
CMD ["gunicorn", "webapp:app", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "8", "--timeout", "120"]
