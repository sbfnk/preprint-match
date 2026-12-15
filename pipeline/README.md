# Pipeline Documentation

This document describes the full pipeline for predicting which journal a medRxiv preprint will be published in. It covers every step from raw data acquisition through to serving predictions via a web application.

## Overview

The system works as follows:

1. **Data acquisition** — Fetch medRxiv preprints, match them to published journals via Crossref, and extract full text from MECA XML archives.
2. **Embedding** — Encode papers using SPECTER2 (title+abstract and full-text modes), then fine-tune the adapter via contrastive learning.
3. **Modelling** — Train a kNN baseline and logistic/CatBoost classifiers on embeddings, then combine them in an ensemble using interpolation fusion.
4. **Calibration** — Apply temperature scaling and assess calibration quality.
5. **Serving** — Precompute a probability matrix and serve it through a Flask web app, with CLI tools for filtering and recommendation.

### Architecture diagram

```
medRxiv API ──► Crossref API ──► labelled dataset (DOI → journal)
                                        │
MECA XML (S3) ──► full text extraction ─┘
                                        │
                                        ▼
                              SPECTER2 embeddings
                           (original + fine-tuned)
                                        │
                        ┌───────────────┼───────────────┐
                        ▼               ▼               ▼
                   cosine kNN    logistic reg.      CatBoost
                        │               │               │
                        └───────┬───────┘───────────────┘
                                ▼
                      interpolation ensemble (alpha)
                                │
                                ▼
                      temperature scaling / calibration
                                │
                                ▼
                      precomputed probability matrix
                                │
                        ┌───────┼───────┐
                        ▼       ▼       ▼
                     webapp   CLI     refresh
```

## Key Files

All scripts live in the project root.

### Data acquisition

| File | Purpose |
|---|---|
| `extract_labeled_data.py` | Fetch preprints from the medRxiv API, filter to those that have been published, look up journals via Crossref. Saves incrementally to a progress JSONL file. Args: `--start-date`, `--end-date`, `--output`, `--progress-file`. |
| `add_fulltext.py` | Match dataset records to XML files in `xml/`, extract body text, and add a `full_text` field to each record. |
| `parse_xml.py` | JATS XML parser. Key functions: `build_doi_index()`, `parse_jats_xml()`, `get_full_text_for_embedding()`. |

### Embeddings and fine-tuning

| File | Purpose |
|---|---|
| `generate_embeddings.py` | Generate SPECTER2 embeddings in title-abstract or full-text mode. Supports stride for long documents. |
| `finetune_embeddings.py` | Contrastive fine-tuning of the SPECTER2 adapter. Papers published in the same journal form positive pairs. Uses a 3-way stratified split. |
| `regen_finetuned.py` | Regenerate all embeddings using a fine-tuned adapter (run on the cluster after fine-tuning). |

### Evaluation and modelling

| File | Purpose |
|---|---|
| `evaluate_knn.py` | Stratified split (2-way or 3-way), cosine kNN evaluation. Includes `cosine_similarity_chunked` for large matrices. |
| `train_classifier.py` | Train logistic regression and CatBoost classifiers on embeddings + category features. |
| `ensemble_predict.py` | Combine kNN + classifier via interpolation (weighted alpha) or reciprocal rank fusion (RRF). Grid-searches alpha on the validation set. |
| `calibrate.py` | Reliability diagrams, expected calibration error (ECE), temperature scaling. Exports `ensemble_proba_matrix()` and `temperature_scale()` for downstream use. |

### Model persistence and serving

| File | Purpose |
|---|---|
| `predict_journal.py` | `JournalPredictor` class with `save()` / `load()` for model persistence. Used by the webapp and CLI tools. |
| `save_model.py` | One-time script to train the full pipeline and persist the model to `model/`. |
| `precompute.py` | Fetch all current preprints, embed them, and compute the full probability matrix for the webapp. |
| `refresh.py` | Weekly refresh pipeline: fetch new preprints, embed, and score against the saved model. |
| `webapp.py` | Flask web application serving journal predictions. |
| `serving_data.py` | Builds the on-disk data the web app serves from: the probability matrix stored journal by journal, and a SQLite database of paper records, labels and the search index. |

### CLI tools

| File | Purpose |
|---|---|
| `journal_filter.py` | Given a journal name, rank preprints by predicted probability. Supports fuzzy matching, `--list-journals`, and `--interactive` mode. Uses calibrated ensemble probabilities. |
| `recommend.py` | Paper recommendation with two modes: (1) journal-based — specify journals, find matching preprints; (2) embedding-based — provide example DOIs, find similar papers. |

## Reproducing from Scratch

### Prerequisites

- Python 3.10+ with dependencies installed (see `venv/`)
- Access to the LSHTM HPC cluster for GPU steps (fine-tuning, embedding generation)
- MECA XML files in `xml/` — see Step 0
- An AWS account for Step 0 only (the source buckets are requester-pays)

---

### Step 0: Download full-text XML from S3

**Where:** an EC2 instance in the bucket's region (see the cost note below)
**Time:** hours, dominated by transfer
**Output:** flattened `.xml` files in `xml/`

Full text comes from Cold Spring Harbor's MECA archives. **There are two
buckets and both are needed** — a quarter of the corpus is medRxiv, and every
preprint issued under the newer `10.64898` DOI prefix is medRxiv. Coverage has
historically been uneven between them (measured 2026-09-01 against the
deployed set: bioRxiv 88.3%, medRxiv 60.7%), so check both before assuming a
gap is only about recent months:

| Server | Bucket |
|---|---|
| bioRxiv | `s3://biorxiv-src-monthly` |
| medRxiv | `s3://medrxiv-src-monthly` |

Both are **requester-pays**: all access, including a bare `ls`, must be
authenticated and is billed to the requesting account. Anonymous requests are
refused outright.

Layout is the same in each: `Back_Content/Batch_[nn]/` holds the initial bulk
load, and `Current_Content/<Month>_<Year>/` holds everything since, one folder
per month (`March_2026/`). Files named `.meca` are zip archives whose
`content/` folder carries the JATS XML alongside the PDF, figures and
supplementary material.

**Cost note — this is why the download runs on EC2.** You transfer whole MECA
packages but keep only the XML from each, so the download is far larger than
the result (~70k papers yielded 5.5GB of XML). S3 to EC2 within the same
region is free; S3 to anywhere else is billed per GB. Run the pull and the
extraction on the instance, then copy out only the extracted XML.

```bash
# On the EC2 instance (Amazon Linux 2023, us-east-1 — the buckets live there,
# and same-region transfer is free; from anywhere else you pay per GB)
wget https://github.com/peak/s5cmd/releases/download/v2.3.0/s5cmd_2.3.0_Linux-64bit.tar.gz
tar xzf s5cmd_2.3.0_Linux-64bit.tar.gz
sudo dnf install -y tmux            # the pull outlives an ssh session

# Instance-store NVMe is present but unformatted and unmounted at boot
sudo mkfs -t xfs /dev/nvme1n1 && sudo mkdir /data
sudo mount /dev/nvme1n1 /data && sudo chown ec2-user:ec2-user /data
cd /data

# Size the job before transferring anything — listing is cheap, transfer is not
~/s5cmd --request-payer requester ls 's3://medrxiv-src-monthly/Current_Content/June_2025/*' | wc -l
```

Pull **month by month, extracting and deleting as you go**. A whole-bucket
`Current_Content/*` pull re-downloads years you already have, and even the
missing months together can exceed the instance store: you transfer complete
MECA packages (PDF, figures, supplementary) and keep only the XML from each,
so peak disk must be kept to roughly one month.

```bash
process_meca() {
    meca="$1"; id=$(basename "$meca" .meca)
    mkdir -p "xml/$id" 2>/dev/null
    unzip -qq -j "$meca" "content/*.xml" -d "xml/$id" < /dev/null 2>/dev/null
}
export -f process_meca

pull_month() {           # pull_month <bucket> <Month_Year>
    ~/s5cmd --request-payer requester cp --sp "s3://$1/Current_Content/$2/*" .
    find . -maxdepth 1 -name '*.meca' | xargs -P 8 -I{} bash -c 'process_meca "$@"' _ {}
    find . -maxdepth 1 -name '*.meca' -delete    # extracted; reclaim the space
    echo "$1 $2 done: $(ls xml | wc -l) dirs so far"
}
```

Which months you need depends on where each pull last ran — the two servers
drift independently, and have done. Check current coverage per server per
month against `doi_to_xml.json` before choosing; as of 2026-09-01 the medRxiv
pull had last run in **May 2025** and bioRxiv in **February 2026**.

Extract the XML out of the archives and flatten the directory structure:

```bash
process_meca() {
    meca="$1"; id=$(basename "$meca" .meca)
    mkdir -p "xml/$id" 2>/dev/null
    unzip -qq -j "$meca" "content/*.xml" -d "xml/$id" < /dev/null 2>/dev/null
}
export -f process_meca
find . -name '*.meca' | xargs -P 8 -I{} bash -c 'process_meca "$@"' _ {}

for d in xml/*/; do
    prefix=$(basename "$d")
    for f in "$d"*.xml; do
        [ -f "$f" ] && mv "$f" "xml/$prefix-$(basename "$f")"
    done
    rmdir "$d"
done
```

Copy `xml/` back (a few GB), then rebuild the DOI index, which `add_fulltext.py`
and `extract_citations.py` both read:

```bash
python3 -c "
from pathlib import Path; from parse_xml import build_doi_index
import json; json.dump(build_doi_index(Path('xml')), open('doi_to_xml.json','w'))"
```

**Then re-embed only the papers that gained text.** Embeddings are written
once and never revisited, so a paper first embedded from title+abstract keeps
that embedding after a backfill unless it is explicitly redone. Re-embedding
just the affected rows takes hours; a full pass takes about thirty.

```bash
# BEFORE the backfill: snapshot the XML index. It is the record of which
# papers had full text at embedding time, and rebuilding it after extending
# xml/ destroys that information.
cp doi_to_xml.json doi_to_xml.before_backfill.json

# One-off, only if embeddings.npz predates provenance tracking. papers.json
# does not retain full_text, so derive the flags from the snapshot index.
python3 precompute.py --skip-fetch --init-fulltext-flags \
  --fulltext-index doi_to_xml.before_backfill.json

# After extending xml/ and re-running add_fulltext.py over papers.json:
python3 precompute.py --skip-fetch --reembed-fulltext-gained \
  --model-dir model-v5 --adapter-path finetuned-specter2-v5/best_adapter
```

The model is unchanged by this — it is the same `model-v5` scoring better
inputs — so there is no retraining and no new model version.

**Check coverage afterwards.** `precompute.py` prints full-text coverage on
every run and stores a `used_fulltext` flag per row in `embeddings.npz`; the
daily refresh cannot add full text on its own, so coverage decays as new
preprints arrive and only Step 0 restores it.

Europe PMC is not a substitute: it indexes essentially all of these preprints
but serves full text for only about 6% of them.

---

### Step 1: Build the labelled dataset

**Where:** local machine
**Time:** approximately 30 minutes if seeded from existing data; several hours from scratch (rate-limited by Crossref)
**Output:** `labeled_dataset_v2.json`, `labeled_progress_v2.jsonl`

If you have an existing dataset, seed the progress file first to avoid re-fetching:

```bash
python3 -c "
import json
d = json.load(open('labeled_dataset.json'))
f = open('labeled_progress_v2.jsonl', 'w')
[f.write(json.dumps(r) + '\n') for r in d]
f.close()
"
```

Then run the extraction:

```bash
python3 extract_labeled_data.py \
  --start-date 2019-06-01 --end-date 2026-03-09 \
  --output labeled_dataset_v2.json \
  --progress-file labeled_progress_v2.jsonl
```

The script fetches preprint metadata from the medRxiv API in batches, checks each DOI against Crossref for publication status, and writes results incrementally to the progress file. If interrupted, re-running will resume from where it left off.

---

### Step 2: Add full text

**Where:** local machine
**Time:** approximately 30 minutes
**Output:** `labeled_dataset.json` (approximately 1.3 GB with full text)

```bash
python3 add_fulltext.py \
  --input labeled_dataset_v2.json \
  --output labeled_dataset.json
```

This matches each record to its MECA XML file in `xml/`, parses the JATS body text, and adds a `full_text` field. Records without a matching XML file retain a null full-text field and fall back to title+abstract embeddings.

---

### Step 3: Generate baseline embeddings

**Where:** HPC cluster (GPU required)
**Time:** approximately 2–3 hours
**Output:** `embeddings/full-text-specter2/` (`.npy` files + metadata)

Sync scripts to the cluster:

```bash
rsync -av --exclude='.git' /Volumes/code/medrxiv/*.py hpclogin:~/medrxiv/
rsync -av /Volumes/code/medrxiv/labeled_dataset.json hpclogin:~/medrxiv/
```

On the cluster:

```bash
python3 generate_embeddings.py \
  --input labeled_dataset.json \
  --mode full-text --model specter2 \
  --output-dir embeddings/full-text-specter2 \
  --stride 256
```

This encodes each paper using SPECTER2. For full-text mode, long documents are split into overlapping windows (stride 256 tokens) and the embeddings are averaged. The output directory contains NumPy arrays and a metadata JSON mapping indices to DOIs.

---

### Step 4: Fine-tune SPECTER2

**Where:** HPC cluster (GPU required)
**Time:** approximately 3–4 hours
**Output:** `finetuned-specter2-v2/` (adapter weights + regenerated embeddings)

```bash
python3 finetune_embeddings.py \
  --input labeled_dataset.json \
  --output-dir finetuned-specter2-v2/ \
  --epochs 3 --batch-size 16 --lr 2e-5 \
  --val-size 0.1 --test-size 0.2
```

Contrastive learning: papers published in the same journal form positive pairs, others form negatives. Only the adapter layers are trained (the base SPECTER2 model is frozen). After fine-tuning, the script regenerates embeddings using the best adapter checkpoint. These typically give a 1–3 percentage point lift across all metrics.

If fine-tuning and embedding regeneration need to be run separately (e.g. to fit within SLURM time limits), use `finetune.sbatch` followed by `regen_embeddings.sbatch`.

---

### Step 5: Evaluation

**Where:** HPC cluster (CPU is sufficient for most steps)
**Time:** approximately 1 hour total

#### kNN baselines

```bash
# Original embeddings
python3 evaluate_knn.py \
  --embeddings-dir embeddings/full-text-specter2 \
  --val-size 0.1

# Fine-tuned embeddings
python3 evaluate_knn.py \
  --embeddings-dir finetuned-specter2-v2/embeddings \
  --val-size 0.1
```

#### Classifier training

```bash
python3 train_classifier.py \
  --embeddings-dir finetuned-specter2-v2/embeddings \
  --val-size 0.1
```

#### Ensemble

```bash
# Full ensemble with both interpolation and RRF
python3 ensemble_predict.py \
  --embeddings-dir finetuned-specter2-v2/embeddings \
  --val-size 0.1 --method both

# With min-papers=10 (restricts to journals with at least 10 training examples)
python3 ensemble_predict.py \
  --embeddings-dir finetuned-specter2-v2/embeddings \
  --val-size 0.1 --method interpolation --min-papers 10
```

The ensemble grid-searches over alpha (the interpolation weight between kNN and classifier scores) on the validation set and reports test-set metrics. Note the best alpha value for Step 6.

#### Calibration

```bash
python3 calibrate.py \
  --embeddings-dir finetuned-specter2-v2/embeddings
```

Produces reliability diagrams, ECE, and an optimal temperature scaling parameter.

#### Expected results

Results will vary depending on the dataset size. See [RESULTS.md](../RESULTS.md) for detailed methodology.

---

### Step 6: Save model and precompute predictions

**Where:** HPC cluster (GPU required for precompute)
**Time:** approximately 2 hours
**Output:** `model-v2/` (saved model), `predictions/` (probability matrix + metadata)

```bash
python3 save_model.py \
  --model-dir model-v2 \
  --embeddings-dir finetuned-specter2-v2/embeddings \
  --alpha <best_from_step5> --min-papers 10
```

Replace `<best_from_step5>` with the optimal alpha value from the ensemble grid search (currently 0.3 for the fine-tuned embeddings, 0.1 for min-papers=10).

Then precompute the full probability matrix for the webapp:

```bash
python3 precompute.py --skip-fetch --all \
  --model-dir model-v2 \
  --adapter-path finetuned-specter2-v2/best_adapter
```

Sync results back to local:

```bash
rsync -av hpclogin:~/medrxiv/model-v2/ /Volumes/code/medrxiv/model-v2/
rsync -av hpclogin:~/medrxiv/predictions/ /Volumes/code/medrxiv/predictions/
```

#### Full-text coverage

Full text reaches the pipeline only through a bulk XML backfill
(`add_fulltext.py` against the local `xml/` corpus). Preprints fetched from
the medRxiv API carry title and abstract only, and `papers.json` does not
retain the text, so every paper added by the daily refresh is embedded from
title+abstract. That is worth about -7.7pp acc@1 and -9.3pp acc@10 relative
to full text (see RESULTS.md, Experiment 5d, measured on the deployed model;
Experiment 1's much smaller -0.7pp/-2pp was measured before fine-tuning and
does not apply here).

`embeddings.npz` therefore carries a `used_fulltext` boolean array alongside
the vectors, recording how each row was built, and precompute prints coverage
on every run. Files written before this existed have no such array and are
reported as unknown.

Two consequences worth knowing:

* Deleting `embeddings.npz` and re-embedding (the `full_reembed` workflow
  input) rebuilds everything from whatever `papers.json` holds — which is
  abstract-only. `_guard_full_reembed` refuses this and explains why; pass
  `--allow-abstract-only` if it is genuinely what you want.
* Restoring coverage means a bulk S3 MECA pull (requester-pays, run from EC2)
  and re-embedding the affected papers. Europe PMC is not an alternative: it
  indexes essentially all these preprints but holds full text for only ~6%.

#### "Similar papers" evidence

`precompute.py` also writes `neighbours.npz` + `neighbour_dois.json`, which
back the "Similar papers in this journal" disclosure on paper pages. For each
paper's top 5 journals it records the 3 training papers from that journal
closest to it in the embedding space.

This piggybacks on the paper × training-paper similarity matrix the kNN step
already computes, so it costs about a minute for 200k papers rather than
another pass. Rows are stored as indices into a DOI side table rather than
DOI strings, which keeps the artifact at ~15 MB instead of ~200 MB.

It needs `train_dois` in the model's `config.json`, which is written by
`JournalPredictor.save()`. Models saved before that field existed still score
normally — precompute logs a warning and skips the artifact. Pass
`--no-neighbours` to skip it deliberately.

Note that the evidence is kNN-derived while the ranking is mostly the
classifier (alpha = 0.1 weights kNN at 10%), so these are illustrative
examples of what the match is built on, not an attribution of the score. The
UI says so.

---

### Step 7: Launch the web application

**Where:** local machine
**Time:** starts in seconds

```bash
python3 webapp.py --predictions-dir predictions
```

The Flask app serves journal predictions through a web interface (templates in `templates/`, static assets in `static/`). It reads paper records, training labels and the search index from `serving.db` and memory-maps the probability matrix, stored both journal by journal (`proba_by_journal.npy`, for journal pages and feeds) and paper by paper (`proba_by_paper.npy`, for paper pages), both built from the prediction files by `serving_data.py`, so the process holds only small per-paper arrays in memory (under 300MB under load, against 1.6GB when everything was loaded onto the heap). The app builds these files on first start when they are missing or older than their inputs; the Docker image builds them in a separate stage, so the deployed app starts in about two seconds. Keyword feeds search the full-text index in `abstracts.db`, written by `precompute.py`, whose row i + 1 is paper i; it also stores a fingerprint of the paper DOI list, and when that matches the one in `serving.db` the app maps matches to matrix rows by row number instead of reading each match's DOI from the stored abstracts. Older files without a matching fingerprint fall back to joining on the DOI. The paper search filters on narrow tables holding only the lower-cased title and author text and the lower-cased DOIs, and for words of three or more characters first narrows the candidates with a trigram index over that text (built when SQLite has the trigram tokenizer), so a search that finds little reads a few megabytes instead of every record. `serving.db` records the version of its layout, and the app rebuilds a copy built to an older layout. `serving_arrays.npz` also holds the first 200 papers of every journal's full ranking, sorted at build time, which an unfiltered journal page or single-journal feed shows without sorting the whole column.

---

## Weekly Refresh

To keep predictions up to date with new preprints:

```bash
python3 refresh.py --days 30 --model-dir model
```

This fetches preprints posted in the last 30 days, generates embeddings using the saved adapter, scores them against the persisted model, and updates the predictions directory. State is tracked in `refresh_state.json` to avoid reprocessing.

---

## SEO and Crawler Discoverability

The web app exposes standard endpoints so search engines and AI assistants can index the full catalogue. All are generated on the fly from the loaded prediction data — no build step.

| Endpoint | Purpose |
|---|---|
| `/robots.txt` | Allows crawling; disallows `/stats`, `/api/`, `/hit`; points to the sitemap. |
| `/sitemap.xml` | Sitemap **index** — references the pages sitemap and the chunked paper sitemaps. |
| `/sitemap-pages.xml` | Static pages + every journal page (`/journal/<name>`). |
| `/sitemap-papers-<n>.xml` | Paper pages (`/paper/<doi>`), chunked at `SITEMAP_CHUNK` (40,000) URLs per file to stay under the 50k sitemap limit. The chunks are written into `serving.db` when it is built, with the site URL filled in when one is served. |

Every page also carries, via `templates/base.html`:

- a `<link rel="canonical">` — built from `SITE_URL` + the re-encoded request path (spaces/`&` become `%20`/`%26`, matching the sitemap);
- Open Graph + Twitter Card tags (title/description reuse the page's `title`/`meta_description` blocks);
- JSON-LD structured data — `WebSite` + `SearchAction` site-wide, `CollectionPage`/`Periodical` on journal pages, `ScholarlyArticle` on paper pages.

`SITE_URL` defaults to `https://preprints.epiforecasts.io` and is overridable via the `SITE_URL` env var.

### Registering with search consoles (one-time, manual)

Crawling is much faster once the sitemap is submitted:

1. **Google Search Console** (https://search.google.com/search-console) — if you control the `epiforecasts.io` DNS zone, add a **Domain** property `epiforecasts.io` and verify with the supplied `google-site-verification=…` **TXT record** (covers all subdomains, most robust). Otherwise add a **URL-prefix** property `https://preprints.epiforecasts.io` and verify via the **HTML tag** method (paste the meta tag into `base.html` and deploy). Then **Sitemaps → submit `https://preprints.epiforecasts.io/sitemap.xml`**.
2. **Bing Webmaster Tools** (https://www.bing.com/webmasters) — **Import from Google Search Console** (one click), or add the site and verify via DNS/HTML tag; then submit `sitemap.xml`.

---

## Visitor Analytics

A lightweight first-party counter records one row per page view in a SQLite `hits` table (path, referrer, Fly region, device, browser, timestamp). Bots are filtered by user-agent; no personal data is stored.

A `traffic` table counts every request that reaches the app through Fly's proxy, crawlers included (Fly's health checks reach the app directly and are left out), aggregated per day, page type (paper, journal, feed, rss, search/api, sitemap, static, home, about, other), client family (the main crawlers by name, then "other bot", then "script" for HTTP libraries, command-line tools and requests with no client name, then "browser") and status class (2xx, 304, 3xx, 4xx, 5xx), with the request count and the bytes of response body. The bytes are measured before Fly's proxy compresses the response, so they overstate billed egress, but they rank page types and clients correctly.

A `networks` table keeps the same request and byte counts per day, client network and client family, where the network is the client's address cut to its /24 (IPv4) or /48 (IPv6). That names the provider without identifying a person, and shows whether a few networks send most of the requests, which a per-network rate limit would need. Rows older than 90 days are deleted when the app starts.

- **Where it lives:** on the Fly volume at `/data/analytics.db` (env `ANALYTICS_DB`). This is the source of truth — the `analytics.db` in the repo root is a stale local throwaway and is gitignored.
- **Write path:** the `/hit` beacon in `webapp.py` (fired by a `navigator.sendBeacon` in `base.html`).
- **Dashboard:** `/stats` (auth-gated), with a `days` query parameter.

### Pulling the live DB

The container has no `sqlite3`, so copy the file out with SFTP:

```bash
FLY_ACCESS_TOKEN=$(grep access_token ~/.fly/config.yml | awk '{print $2}') \
  flyctl ssh sftp get /data/analytics.db /tmp/analytics_live.db --app preprint-match
```

### Snapshot report

`analytics_snapshot.py` turns the DB into a Markdown report (this-week-vs-last-week, daily/monthly trend, traffic-channel breakdown, top referrers and pages, regions and devices, and requests and bytes by page type and client, and how concentrated requests are by network, over the last 7 days):

```bash
python3 analytics_snapshot.py --db /tmp/analytics_live.db   # analyse a local copy
python3 analytics_snapshot.py --pull                        # fetch off Fly first, then report
```

CI runs this automatically every **Monday 08:00 UTC** via `.github/workflows/analytics-snapshot.yml`, publishing the report to the GitHub Actions job summary plus a 90-day artifact.

---

## HPC Cluster Details

| Setting | Value |
|---|---|
| Host | `hpclogin` (SSH alias) |
| GPU | 1 node (c21), 2x NVIDIA A40 (48 GB each) |
| CUDA | 12.8 |
| Conda env | `medrxiv` |
| Working directory | `~/medrxiv/` |
| SLURM time limit | 4 hours per job |

Sync local scripts to the cluster:

```bash
rsync -av --exclude='.git' /Volumes/code/medrxiv/*.py hpclogin:~/medrxiv/
```

For jobs exceeding the 4-hour limit, split fine-tuning and embedding regeneration into separate sbatch submissions (`finetune.sbatch` and `regen_embeddings.sbatch`).

---

## Data Files

All large data files are gitignored. Here is where everything lives:

| Path | Contents | Size |
|---|---|---|
| `labeled_dataset.json` | Full labelled dataset with full text | ~1.3 GB |
| `embeddings/` | Original SPECTER2 embeddings (title-abstract, full-text) | ~500 MB |
| `finetuned-specter2/` | Fine-tuned adapter weights + regenerated embeddings | ~600 MB |
| `model/` | Saved model (classifier, metadata, training embeddings) | ~200 MB |
| `predictions/` | Precomputed probability matrix + paper metadata | ~100 MB |
| `predictions/neighbours.npz` | "Similar papers" evidence (index arrays) | ~12 MB |
| `predictions/neighbour_dois.json` | DOI side table the above indexes into | ~4 MB |
| `xml/` | MECA XML files | ~70k files |
| `*.jsonl` | Progress files for incremental data fetching | varies |

---

## Dataset Statistics (v2, March 2026)

- **Total labelled preprints:** 35,366
- **Journals:** 4,403 (316 with at least 15 papers served in webapp)
- **With full text:** 27,105 (77%)
- **Split:** 70/10/20 stratified (train/val/test)
- **Validation set** is used for hyperparameter tuning (alpha, temperature); **test set** for final reported metrics.
