#!/usr/bin/env python3
"""Web app for medRxiv journal predictions.

Serves precomputed predictions: browse journals, see top preprint
candidates, explore individual paper predictions.

Usage:
  python3 webapp.py                          # Development server
  python3 webapp.py --port 8080              # Custom port
  python3 webapp.py --predictions-dir predictions
"""

import json
import argparse
import hashlib
import ipaddress
import os
import re
import sqlite3
import sys
import threading
from datetime import datetime, timedelta
from functools import lru_cache, wraps
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape

import numpy as np

import serving_data
from serving_data import format_authors
from flask import (Flask, render_template, jsonify, request, abort, Response,
                   g, redirect, send_from_directory)

app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 3600  # cache static files 1 hour

# Canonical origin, used for canonical/OG URLs, robots.txt and sitemaps.
SITE_URL = os.environ.get("SITE_URL", "https://preprints.epiforecasts.io")


@app.context_processor
def inject_site_url():
    # Re-encode the decoded request path (spaces, &, …) so canonical/OG URLs
    # match the encoded links emitted in the sitemap.
    from flask import has_request_context
    canonical = SITE_URL
    if has_request_context():
        canonical = SITE_URL + quote(request.path, safe="/")
    return {"site_url": SITE_URL, "canonical_url": canonical}

# Global data — loaded once at startup
DATA = {}


def load_data(predictions_dir):
    """Open the serving data, building it first if it is missing or stale.

    The paper records, labels and search index live in serving.db and the
    probability matrix is memory-mapped, so the heap holds only small
    per-paper arrays (see serving_data.py).
    """
    d = Path(predictions_dir)
    training_path = os.environ.get("TRAINING_DATASET", "labeled_dataset.json")
    if not serving_data.is_current(d, training_path):
        serving_data.build(d, training_path)

    DATA["journals"] = serving_data.load_journals(d)
    DATA["serving_db_path"] = str(d / serving_data.DB_FILE)
    _serving_local.__dict__.clear()

    # Abstracts live in a SQLite FTS5 index on disk, not the Python heap.
    abstracts_db = d / "abstracts.db"
    DATA["abstracts_db_path"] = str(abstracts_db) if abstracts_db.exists() else None

    with open(d / "meta.json") as f:
        DATA["meta"] = json.load(f)

    # Load community evaluation data (Sciety, PCI, PubPeer)
    reviews_path = d / "community_reviews.json"
    if not reviews_path.exists():
        reviews_path = d / "sciety_reviews.json"  # fallback
    if reviews_path.exists():
        with open(reviews_path) as f:
            DATA["reviews"] = json.load(f)
        print(f"Loaded {len(DATA['reviews'])} community-evaluated papers")
    else:
        DATA["reviews"] = {}

    arrays = np.load(d / serving_data.ARRAYS_FILE)
    DATA["paper_dates"] = arrays["dates"]
    DATA["paper_categories"] = arrays["categories"]
    DATA["category_code"] = {
        c: i for i, c in enumerate(arrays["category_names"].tolist())}
    DATA["n_papers"] = len(DATA["paper_dates"])

    # The matrix is stored journal by journal: row j is journal j's column.
    # Duplicate columns were already merged when it was built.
    if bool(arrays["has_proba"]):
        DATA["proba"] = np.load(d / serving_data.PROBA_FILE, mmap_mode="r")
        DATA["proba_by_paper"] = np.load(
            d / serving_data.PROBA_BY_PAPER_FILE, mmap_mode="r")
        DATA["proba_mean"] = arrays["proba_mean"]
        DATA["pct_levels"] = arrays["pct_levels"]
        DATA["pct_thresholds"] = arrays["pct_thresholds"]
        DATA["top_ranked"] = arrays["top_ranked"]
    else:
        DATA["proba"] = DATA["proba_by_paper"] = DATA["proba_mean"] = None
        DATA["pct_levels"] = DATA["pct_thresholds"] = None
        DATA["top_ranked"] = None

    # Neighbour evidence: for each paper's top journals, the training papers
    # from those journals that sit closest to it in the embedding space.
    # Rows are indices into the nb_dois table rather than DOI strings.
    DATA["neighbours"] = None
    if bool(arrays["has_neighbours"]):
        DATA["neighbours"] = tuple(
            np.load(d / name, mmap_mode="r") for name in serving_data.NB_FILES)
        print(f"Loaded neighbour evidence for "
              f"{DATA['neighbours'][0].shape[0]} papers")

    merged = serving_data.merged_columns(DATA["journals"])
    for drop, keep in merged.items():
        DATA["journals"][keep]["training_papers"] += (
            DATA["journals"][drop]["training_papers"])
    if merged:
        print(f"Merged {len(merged)} duplicate journal columns "
              f"(HTML-escaped name variants)")
    DATA["merged_journals"] = merged
    DATA["active_journals"] = [j for i, j in enumerate(DATA["journals"])
                               if i not in merged]
    # meta.json counts raw columns, so keep the advertised total in step
    # with the journals actually reachable.
    DATA["meta"]["n_journals"] = len(DATA["active_journals"])

    DATA["journal_by_name"] = {
        j["name"]: i for i, j in enumerate(DATA["journals"])
        if i not in merged
    }
    # Case-insensitive fallback, so a renamed journal redirects rather than 404s.
    DATA["journal_by_lower"] = {
        j["name"].lower(): j["name"] for j in DATA["active_journals"]
    }

    # Group journals by first letter for browsing
    letters = {}
    for j in DATA["active_journals"]:
        first = j["name"][0].upper()
        letters.setdefault(first, []).append(j)
    DATA["journal_letters"] = dict(sorted(letters.items()))

    info = dict(serving_db().execute("SELECT key, value FROM info"))
    DATA["index_categories"] = json.loads(info["index_categories"])
    DATA["search_trigram"] = info.get("search_trigram") == "1"

    # Keyword matches map to matrix rows by FTS rowid only when abstracts.db
    # was written from the same paper list; otherwise they go through the DOI.
    DATA["fts_rowid_is_row"] = False
    if DATA["abstracts_db_path"] and info.get("dois_sha256"):
        conn = sqlite3.connect(f"file:{DATA['abstracts_db_path']}?mode=ro",
                               uri=True)
        try:
            row = conn.execute("SELECT value FROM info "
                               "WHERE key = 'dois_sha256'").fetchone()
        except sqlite3.OperationalError:
            row = None
        conn.close()
        DATA["fts_rowid_is_row"] = (row is not None
                                    and row[0] == info["dois_sha256"])
        DATA["dup_rows"] = arrays["dup_rows"]
        DATA["dup_groups"] = arrays["dup_groups"]
    print(f"Loaded {info['n_true_journal']} ground-truth labels, "
          f"{info['n_training_papers']} training-only papers")
    print(f"Search index: {info['n_search']} papers")
    DATA["version"] = data_version(d)


APP_DIR = Path(__file__).resolve().parent


def data_version(d):
    """Fingerprint of the served data and of the code that renders it.

    Every refresh rebuilds the files in the predictions directory, which
    changes their sizes and modification times, and a deploy with new
    templates changes their contents, so the fingerprint changes whenever a
    page could. Statting the data files is enough: hashing them would read
    gigabytes at startup.
    """
    h = hashlib.sha256(SITE_URL.encode())
    for f in sorted(d.iterdir()):
        if f.is_file():
            st = f.stat()
            h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    code = [APP_DIR / "webapp.py", APP_DIR / "serving_data.py",
            *sorted((APP_DIR / "templates").iterdir())]
    for f in code:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


# ---------- Serving data (on-disk SQLite) ----------

_serving_local = threading.local()


def serving_db():
    """Per-thread read-only connection to serving.db."""
    conn = getattr(_serving_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(f"file:{DATA['serving_db_path']}?mode=ro",
                               uri=True, check_same_thread=False)
        _serving_local.conn = conn
    return conn


def paper_index(doi):
    """Row of a prediction paper in the matrix, or None."""
    row = serving_db().execute(
        "SELECT max(idx) FROM papers WHERE doi = ?", (doi,)).fetchone()
    return row[0]


def paper_records(indices):
    """Paper records for matrix rows, in the order given."""
    indices = [int(i) for i in indices]
    out = {}
    for i in range(0, len(indices), 900):
        chunk = indices[i:i + 900]
        rows = serving_db().execute(
            f"SELECT idx, rec FROM papers WHERE idx IN "
            f"({','.join('?' * len(chunk))})", chunk).fetchall()
        out.update((idx, json.loads(rec)) for idx, rec in rows)
    return [out[i] for i in indices]


def training_paper(doi):
    """A training paper that is not in the prediction set, or None."""
    row = serving_db().execute(
        "SELECT rec FROM training WHERE doi = ? ORDER BY pos DESC LIMIT 1",
        (doi,)).fetchone()
    return json.loads(row[0]) if row else None


def true_journal_of(doi):
    """The journal a preprint was published in, or None."""
    row = serving_db().execute(
        "SELECT journal FROM true_journal WHERE doi = ?", (doi,)).fetchone()
    return row[0] if row else None


def search_entries(dois):
    """Search-index entries for DOIs, as {doi: entry}.

    Where a DOI appears twice, the later entry wins.
    """
    out = {}
    for i in range(0, len(dois), 900):
        chunk = dois[i:i + 900]
        rows = serving_db().execute(
            f"SELECT doi, rec FROM search WHERE doi IN "
            f"({','.join('?' * len(chunk))}) ORDER BY pos", chunk).fetchall()
        out.update((doi, json.loads(rec)) for doi, rec in rows)
    return out


def date_mask(days):
    """Papers dated within the last `days` days."""
    cutoff = (datetime.now() - timedelta(days=days)).date().toordinal()
    dates = DATA["paper_dates"]
    return (dates != serving_data.NO_DATE) & (dates >= cutoff)


def similar_papers(paper_idx, self_doi):
    """Nearest training papers per journal for one paper, keyed by journal.

    Returns {journal_index: [{doi, title, source, similarity}, ...]}. Only
    the top few journals carry evidence, so most journals map to nothing.
    """
    if DATA.get("neighbours") is None:
        return {}
    journal_idx, train_idx, sim = DATA["neighbours"]
    if paper_idx >= journal_idx.shape[0]:
        return {}

    rows = [int(r) for r in np.unique(train_idx[paper_idx]) if r >= 0]
    nb_dois = {}
    for i in range(0, len(rows), 900):
        chunk = rows[i:i + 900]
        nb_dois.update(serving_db().execute(
            f"SELECT i, doi FROM nb_dois WHERE i IN "
            f"({','.join('?' * len(chunk))})", chunk).fetchall())
    entries = search_entries(list(set(nb_dois.values())))

    out = {}
    for slot, j in enumerate(journal_idx[paper_idx]):
        if j < 0:
            continue
        items = []
        for row, s in zip(train_idx[paper_idx, slot], sim[paper_idx, slot]):
            if row < 0:
                continue
            doi = nb_dois[int(row)]
            entry = entries.get(doi)
            # A paper in the training set would otherwise cite itself.
            if entry is None or doi == self_doi:
                continue
            items.append({"doi": doi, "title": entry["title"],
                          "source": entry.get("source") or "medrxiv",
                          "similarity": float(s)})
        if items:
            out[int(j)] = items
    return out


def percentile(prob_value, j_idx):
    """Percentile rank of a probability value within its journal column.

    Binary-searches the journal's quantile thresholds, which gives the
    "fraction of preprints scoring no higher" at the resolution the grid
    was built with.
    """
    thr = DATA["pct_thresholds"][j_idx]
    i = int(np.searchsorted(thr, prob_value, side="right"))
    return float(DATA["pct_levels"][min(i, len(thr) - 1)])


# ---------- Abstracts (on-disk SQLite/FTS5) ----------

_abstracts_local = threading.local()


def get_abstracts_db():
    """Per-thread read-only connection to abstracts.db, or None if absent."""
    path = DATA.get("abstracts_db_path")
    if not path:
        return None
    conn = getattr(_abstracts_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True,
                               check_same_thread=False)
        # Keyword matches join to the matrix rows in SQL, so the matching
        # DOIs never become Python objects.
        conn.execute("ATTACH DATABASE ? AS srv",
                     (f"file:{DATA['serving_db_path']}?mode=ro",))
        _abstracts_local.conn = conn
    return conn


def get_abstracts(dois):
    """Fetch abstracts for a list of DOIs as a {doi: abstract} dict."""
    conn = get_abstracts_db()
    if conn is None or not dois:
        return {}
    out = {}
    # Chunk to stay under SQLite's variable limit.
    for i in range(0, len(dois), 900):
        chunk = dois[i:i + 900]
        placeholders = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"SELECT doi, abstract FROM abstracts WHERE doi IN ({placeholders})",
            chunk).fetchall()
        for doi, abstract in rows:
            out[doi] = abstract
    return out


def _fill_abstracts(results):
    """Populate empty 'abstract' fields in result dicts from abstracts.db."""
    missing = [r["doi"] for r in results if not r.get("abstract")]
    if not missing:
        return
    fetched = get_abstracts(missing)
    for r in results:
        if not r.get("abstract"):
            r["abstract"] = fetched.get(r["doi"], "")


def _fts_query(kw_groups):
    """Build an FTS5 MATCH string: every word ANDed as a quoted prefix term."""
    terms = []
    for group in kw_groups:
        for word in group:
            word = word.replace('"', '')
            if word:
                terms.append(f'"{word}"*')
    return " AND ".join(terms)


def abstract_match_rows(kw_groups):
    """Matrix rows of the prediction papers matching all keywords via FTS5.

    Returns None when abstracts.db is unavailable, signalling callers to fall
    back to the substring filter.
    """
    conn = get_abstracts_db()
    if conn is None:
        return None
    query = _fts_query(kw_groups)
    if not query:
        return np.array([], dtype=np.int64)
    if DATA["fts_rowid_is_row"]:
        rows = conn.execute(
            "SELECT rowid FROM papers_fts WHERE papers_fts MATCH ?", (query,))
        matched = np.fromiter((r[0] for r in rows), dtype=np.int64) - 1
        # A DOI join would also return every other row with a matched DOI.
        dup_rows, dup_groups = DATA["dup_rows"], DATA["dup_groups"]
        if len(dup_rows):
            groups = dup_groups[np.isin(dup_rows, matched)]
            matched = np.concatenate(
                [matched, dup_rows[np.isin(dup_groups, groups)]])
        return matched
    rows = conn.execute(
        "SELECT p.idx FROM papers_fts f JOIN srv.papers p ON p.doi = f.doi "
        "WHERE papers_fts MATCH ?", (query,))
    return np.fromiter((r[0] for r in rows), dtype=np.int64)


def get_journal_rankings(journal_name, days=None, top_k=20):
    """Compute rankings for a journal from the probability matrix.

    Returns list of paper dicts with probability, percentile, rank.
    Optionally filters to papers from the last N days.
    """
    j_idx = DATA["journal_by_name"].get(journal_name)
    if j_idx is None or DATA["proba"] is None:
        return []

    col = DATA["proba"][j_idx]

    # Date filter
    if days:
        mask = date_mask(days)
    else:
        mask = np.ones(DATA["n_papers"], dtype=bool)

    # Restrict to papers with predictions (proba matrix rows)
    n_scored = col.shape[0]
    if len(mask) > n_scored:
        mask[n_scored:] = False

    # Get indices of papers passing the filter, sorted by probability
    filtered_indices = np.where(mask)[0]
    if len(filtered_indices) == 0:
        return []

    if not days and top_k <= DATA["top_ranked"].shape[1]:
        ranked = DATA["top_ranked"][j_idx][:top_k].astype(np.int64)
    else:
        filtered_probs = col[filtered_indices]
        ranked = np.argsort(filtered_probs)[::-1][:top_k]

    baseline = float(DATA["proba_mean"][j_idx]) if DATA["proba_mean"] is not None else 0

    top = filtered_indices[ranked]
    results = []
    for rank, (idx, p) in enumerate(zip(top, paper_records(top))):
        prob = float(col[idx])
        results.append({
            "rank": rank + 1,
            "doi": p["doi"],
            "title": p.get("title", ""),
            "abstract": p.get("abstract", ""),
            "category": p.get("category", ""),
            "date": p.get("date", ""),
            "authors": p.get("authors", ""),
            "probability": prob,
            "percentile": float(percentile(col[idx], j_idx)),
            "lift": prob / baseline if baseline > 0 else None,
        })

    _fill_abstracts(results)
    return results


# ---------- Analytics ----------

ANALYTICS_DB = os.environ.get("ANALYTICS_DB", "analytics.db")
MAX_DAYS = 36600  # a century; beyond this a date filter is meaningless anyway
STATS_PASSWORD = os.environ.get("STATS_PASSWORD", "")
# Identifies crawlers; holds IPs, so it stays off unless switched on.
AGENT_LOG = os.environ.get("AGENT_LOG", "") == "1"


def arg_days(default=None):
    """Read a `days` query parameter, clamped to a range timedelta can hold.

    Values beyond roughly 2.7 million days overflow `datetime.timedelta` and
    raise OverflowError, which reaches the user as a 500.
    """
    days = request.args.get("days", type=int, default=default)
    if days is None:
        return None
    return max(0, min(days, MAX_DAYS))


def arg_top_k(default):
    """Read a `top_k` query parameter, clamped to 0..200.

    Without the lower bound, a negative value slices the ranking from the far
    end and returns every paper but a few: a response of hundreds of
    megabytes.
    """
    top_k = request.args.get("top_k", type=int, default=default)
    return max(0, min(top_k, 200))


def get_analytics_db():
    """Get thread-local SQLite connection."""
    t = threading.current_thread()
    if not hasattr(t, "_analytics_db"):
        conn = sqlite3.connect(ANALYTICS_DB, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        # The traffic tally commits on every request. In WAL mode NORMAL
        # skips the fsync per commit and still cannot corrupt the database;
        # a power cut loses at most the last few counts.
        conn.execute("PRAGMA synchronous=NORMAL")
        t._analytics_db = conn
    return t._analytics_db


def init_analytics_db():
    """Create the hits table if it doesn't exist."""
    conn = sqlite3.connect(ANALYTICS_DB)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS hits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            path TEXT NOT NULL,
            referrer TEXT,
            region TEXT,
            device TEXT,
            browser TEXT
        )
    """)
    # internal: the view followed a link from another page of the site.
    # automated: the browser reported itself as driven by automation.
    # Both are NULL on rows recorded before they were added.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(hits)")}
    for column in ("internal", "automated"):
        if column not in columns:
            conn.execute(f"ALTER TABLE hits ADD COLUMN {column} INTEGER")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_hits_ts ON hits(timestamp)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_hits_path ON hits(path)")
    # One row per (client, user-agent) rather than per request: enough to tell
    # who is crawling without keeping a per-request trail of what anyone read.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS agents (
            ip TEXT NOT NULL,
            ua TEXT NOT NULL,
            region TEXT,
            hits INTEGER NOT NULL DEFAULT 0,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            PRIMARY KEY (ip, ua)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agents_hits ON agents(hits DESC)")
    # Requests and response bytes per day, page type, client family and
    # status class, to see which pages and which crawlers drive egress.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS traffic (
            day TEXT NOT NULL,
            page TEXT NOT NULL,
            client TEXT NOT NULL,
            status TEXT NOT NULL,
            requests INTEGER NOT NULL DEFAULT 0,
            bytes INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (day, page, client, status)
        )
    """)
    # The same tally per client network, to see whether the traffic comes
    # from a few networks or is spread thin, before choosing a rate limit.
    # Addresses are cut to their network (/24 for IPv4, /48 for IPv6), which
    # still names the provider but not the person, and rows are kept for
    # 90 days.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS networks (
            day TEXT NOT NULL,
            network TEXT NOT NULL,
            client TEXT NOT NULL,
            requests INTEGER NOT NULL DEFAULT 0,
            bytes INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (day, network, client)
        )
    """)
    conn.execute("DELETE FROM networks WHERE day < ?",
                 ((datetime.utcnow() - timedelta(days=90)).strftime("%Y-%m-%d"),))
    # Clicks on outbound links, kept apart from hits so they never count as
    # page views.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS clicks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            target TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def parse_ua(ua_string):
    """Extract device type and browser family from User-Agent."""
    ua = (ua_string or "").lower()
    if "bot" in ua or "crawl" in ua or "spider" in ua:
        device = "bot"
    elif "mobile" in ua or "android" in ua:
        device = "mobile"
    elif "tablet" in ua or "ipad" in ua:
        device = "tablet"
    else:
        device = "desktop"
    if "firefox" in ua:
        browser = "Firefox"
    elif "edg" in ua:
        browser = "Edge"
    elif "chrome" in ua or "chromium" in ua:
        browser = "Chrome"
    elif "safari" in ua:
        browser = "Safari"
    else:
        browser = "Other"
    return device, browser


# Crawlers named in the traffic tally, matched case-insensitively as
# substrings of the User-Agent; first match wins, so ChatGPT-User and
# OAI-SearchBot come before anything more general.
NAMED_CLIENTS = [
    ("Googlebot", "googlebot"), ("Bingbot", "bingbot"),
    ("GPTBot", "gptbot"), ("OAI-SearchBot", "oai-searchbot"),
    ("ChatGPT-User", "chatgpt-user"), ("ClaudeBot", "claudebot"),
    ("PerplexityBot", "perplexitybot"), ("CCBot", "ccbot"),
    ("Bytespider", "bytespider"), ("meta-externalagent", "meta-externalagent"),
    ("Amazonbot", "amazonbot"), ("Applebot", "applebot"),
    ("Baiduspider", "baiduspider"), ("Sogou", "sogou"),
    ("YandexBot", "yandexbot"), ("AhrefsBot", "ahrefsbot"),
    ("SemrushBot", "semrushbot"), ("DotBot", "dotbot"),
    ("MJ12bot", "mj12bot"), ("PetalBot", "petalbot"),
    ("DataForSeoBot", "dataforseobot"), ("TurnitinBot", "turnitinbot"),
]


# HTTP libraries and command-line tools: scrapers that name no crawler still
# tend to keep their library's User-Agent, and none of these is a browser.
SCRIPT_CLIENTS = (
    "curl/", "wget/", "python-requests", "python-urllib", "python-httpx",
    "aiohttp", "go-http-client", "java/", "okhttp", "apache-httpclient",
    "node-fetch", "axios/", "undici", "libwww-perl", "scrapy", "headlesschrome",
)


@lru_cache(maxsize=1024)
def client_family(ua_string):
    """Name the crawler behind a User-Agent, or call it a script or a browser.

    Cached because a crawl sends the same few User-Agents thousands of times.
    """
    ua = ua_string.lower()
    for name, needle in NAMED_CLIENTS:
        if needle in ua:
            return name
    if "bot" in ua or "crawl" in ua or "spider" in ua:
        return "other bot"
    # Browsers always send a User-Agent, so an empty one is a script too.
    if not ua or any(lib in ua for lib in SCRIPT_CLIENTS):
        return "script"
    return "browser"


PAGE_TYPES = {
    "paper_view": "paper",
    "journal_view": "journal",
    "feed_view": "feed",
    "feed_rss": "rss",
    "api_feed": "search/api",
    "api_search": "search/api",
    "api_journal": "search/api",
    "sitemap_index": "sitemap",
    "sitemap_pages": "sitemap",
    "sitemap_papers": "sitemap",
    "static": "static",
    "favicon": "static",
    "index": "home",
    "about": "about",
}


ON_FLY = bool(os.environ.get("FLY_APP_NAME"))


def client_network(addr):
    """The /24 (IPv4) or /48 (IPv6) network an address belongs to."""
    try:
        ip = ipaddress.ip_address((addr or "").strip())
    except ValueError:
        return "unknown"
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    prefix = 24 if ip.version == 4 else 48
    return str(ipaddress.ip_network(f"{ip}/{prefix}", strict=False))


def record_traffic(response):
    """Add one request and its body size to the day's traffic tally.

    The size is the body as the app returns it. Fly's proxy compresses
    after that, so this overstates the bytes billed as egress, but it ranks
    page types and clients the same way.
    """
    # On Fly, every request through the proxy carries Fly-Client-IP; Fly's
    # own health checks reach the port directly and are never billed, so
    # they would only inflate the home page in the tally.
    if ON_FLY and "Fly-Client-IP" not in request.headers:
        return
    try:
        code = response.status_code
        if request.method == "HEAD" or code in (204, 304):
            size = 0
        elif response.content_length is not None:
            size = response.content_length
        elif not (response.direct_passthrough or response.is_streamed):
            size = len(response.get_data())
        else:
            size = 0
        page = PAGE_TYPES.get(request.endpoint, "other")
        client = client_family(request.headers.get("User-Agent", ""))
        # 304s get their own class: they show what conditional requests save.
        status = "304" if code == 304 else f"{code // 100}xx"
        day = datetime.utcnow().strftime("%Y-%m-%d")
        network = client_network(
            request.headers.get("Fly-Client-IP") if ON_FLY
            else request.remote_addr)
        conn = get_analytics_db()
        conn.execute(
            "INSERT INTO traffic (day, page, client, status, requests, bytes) "
            "VALUES (?, ?, ?, ?, 1, ?) "
            "ON CONFLICT(day, page, client, status) DO UPDATE SET "
            "requests = requests + 1, bytes = bytes + excluded.bytes",
            (day, page, client, status, size),
        )
        conn.execute(
            "INSERT INTO networks (day, network, client, requests, bytes) "
            "VALUES (?, ?, ?, 1, ?) "
            "ON CONFLICT(day, network, client) DO UPDATE SET "
            "requests = requests + 1, bytes = bytes + excluded.bytes",
            (day, network, client, size),
        )
        conn.commit()
    except Exception:
        pass


@app.after_request
def tally_traffic(response):
    record_traffic(response)
    return response


# Pages that are the same for every visitor and change only when the data is
# rebuilt, a deploy brings new code, or (with `days`) the date moves on.
# /hit, /stats and the static files are left out: the first two vary per
# request or per user, and static files carry their own ETags.
CONDITIONAL_ENDPOINTS = {
    "index", "about", "robots_txt", "sitemap_index", "sitemap_pages",
    "sitemap_papers", "journal_view", "paper_view", "feed_view", "feed_rss",
    "api_feed", "api_search", "api_journal",
}


def page_etag():
    """ETag for the current request, or None when it gets no ETag."""
    if (request.method not in ("GET", "HEAD")
            or request.endpoint not in CONDITIONAL_ENDPOINTS):
        return None
    parts = [DATA["version"], request.url]
    if "days" in request.args:
        # Same clock as date_mask, so the tag turns over with the results.
        parts.append(datetime.now().strftime("%Y-%m-%d"))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]


@app.before_request
def answer_not_modified():
    """Answer a matching If-None-Match with 304 before rendering anything.

    The tag depends only on the data, the code and the URL, so a client
    holding it would get the same page again; skipping the render also
    spares the CPU.
    """
    g.etag = page_etag()
    if g.etag and request.if_none_match.contains_weak(g.etag):
        return Response(status=304)
    return None


# Flask runs after_request hooks in reverse order of registration, so this
# one runs before tally_traffic, which then records the 304s it makes.
@app.after_request
def add_conditional_headers(response):
    """Tag cacheable pages so clients can ask for them conditionally.

    Matching tags were already answered in answer_not_modified, so this
    does not call make_conditional, which would also add a Date header
    that gunicorn then sends a second time. The tag is weak because Fly's
    proxy may compress the body, and a compressed body is a different
    representation for a strong tag.
    """
    etag = g.get("etag")
    if etag and response.status_code in (200, 304):
        response.set_etag(etag, weak=True)
        # Safe to let browsers reuse for an hour: these pages are the same
        # for everyone. An hour bounds how stale a page can look after a
        # refresh, and the analytics beacon still runs on a cached page.
        response.cache_control.public = True
        response.cache_control.max_age = 3600
    return response


def require_stats_auth(f):
    """Password check via query param or basic auth."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not STATS_PASSWORD:
            abort(403)
        if request.args.get("key") == STATS_PASSWORD:
            return f(*args, **kwargs)
        auth = request.authorization
        if auth and auth.password == STATS_PASSWORD:
            return f(*args, **kwargs)
        return ("Unauthorised", 401,
                {"WWW-Authenticate": 'Basic realm="Stats"'})
    return decorated


init_analytics_db()


# ---------- Routes ----------

@app.route("/")
def index():
    """Home page — journal search and stats."""
    # Unique categories sorted by name
    cats = DATA["index_categories"]
    return render_template(
        "index.html",
        meta=DATA["meta"],
        n_journals=len(DATA["active_journals"]),
        journals=DATA["active_journals"],
        letters=DATA["journal_letters"],
        categories=cats,
    )




@app.route("/about")
def about():
    """About page."""
    meta = dict(DATA["meta"])
    meta["n_papers_training"] = sum(
        j["training_papers"] for j in DATA["active_journals"]
    )
    return render_template("about.html", meta=meta)


# ---------- SEO / crawler endpoints ----------

SITEMAP_CHUNK = serving_data.SITEMAP_CHUNK


@app.route("/favicon.ico")
def favicon():
    """Serve the icon from the root path browsers and crawlers probe."""
    return send_from_directory(app.static_folder, "favicon.ico",
                               mimetype="image/x-icon")


@app.route("/robots.txt")
def robots_txt():
    """Allow crawling of content, including AI crawlers; hide app internals."""
    lines = [
        "# preprints.epiforecasts.io",
        "User-agent: *",
        "Allow: /",
        "Disallow: /stats",
        "Disallow: /api/",
        "Disallow: /hit",
        "",
        # Turnitin's index feeds plagiarism checks, and the abstracts copied
        # here would match manuscripts against their authors' own preprints.
        "User-agent: TurnitinBot",
        "Disallow: /",
        "",
        # These crawl the most pages and send almost no readers, while the
        # site runs on a fixed bandwidth allowance. Semrush and Majestic
        # gather backlink data for SEO tools; Baidu sends a few readers a day
        # for about a quarter of all requests.
        "User-agent: Baiduspider",
        "Disallow: /",
        "",
        "User-agent: SemrushBot",
        "Disallow: /",
        "",
        "User-agent: MJ12bot",
        "Disallow: /",
        "",
        f"Sitemap: {SITE_URL}/sitemap.xml",
        "",
    ]
    return Response("\n".join(lines), mimetype="text/plain")


def _urlset(entries):
    """A urlset sitemap around already escaped <url> lines."""
    parts = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    parts += entries
    parts.append("</urlset>")
    return Response("\n".join(parts), mimetype="application/xml")


@app.route("/sitemap.xml")
def sitemap_index():
    """Sitemap index: static+journal pages, plus chunked paper pages."""
    n_papers = DATA["n_papers"]
    n_chunks = max(1, (n_papers + SITEMAP_CHUNK - 1) // SITEMAP_CHUNK)
    parts = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
             f"<sitemap><loc>{SITE_URL}/sitemap-pages.xml</loc></sitemap>"]
    parts += [f"<sitemap><loc>{SITE_URL}/sitemap-papers-{i}.xml</loc></sitemap>"
              for i in range(n_chunks)]
    parts.append("</sitemapindex>")
    return Response("\n".join(parts), mimetype="application/xml")


@app.route("/sitemap-pages.xml")
def sitemap_pages():
    """Static pages and every journal page."""
    urls = [f"{SITE_URL}/", f"{SITE_URL}/about", f"{SITE_URL}/feed"]
    urls += [f"{SITE_URL}/journal/" + quote(j["name"], safe="")
             for j in DATA["active_journals"]]
    return _urlset([f"<url><loc>{escape(u)}</loc></url>" for u in urls])


@app.route("/sitemap-papers-<int:chunk>.xml")
def sitemap_papers(chunk):
    """One chunk of paper pages."""
    start = chunk * SITEMAP_CHUNK
    if chunk != 0 and start >= DATA["n_papers"]:
        abort(404)
    row = serving_db().execute(
        "SELECT body FROM sitemap WHERE chunk = ?", (chunk,)).fetchone()
    if not row or not row[0]:
        return _urlset([])
    return _urlset([row[0].replace(serving_data.SITE_PLACEHOLDER,
                                   escape(SITE_URL))])


@app.route("/journal/<path:name>")
def journal_view(name):
    """Journal detail — top predicted preprints."""
    if name not in DATA["journal_by_name"]:
        # Journal names get recanonicalised when the training labels are
        # refreshed ("Plant And Cell Physiology" became "Plant and Cell
        # Physiology"), which would otherwise 404 every URL Google had
        # already indexed under the old spelling. Send those to the current
        # name instead of dropping them.
        canonical = DATA["journal_by_lower"].get(name.lower())
        if canonical is None:
            abort(404)
        target = "/journal/" + quote(canonical, safe="")
        if request.query_string:
            target += "?" + request.query_string.decode()
        return redirect(target, code=301)

    days = arg_days()
    top_k = arg_top_k(20)

    papers = get_journal_rankings(name, days=days, top_k=top_k)

    j_idx = DATA["journal_by_name"][name]
    journal_info = DATA["journals"][j_idx]

    # Average probability across all preprints for this journal (baseline rate)
    baseline_pct = None
    if DATA["proba_mean"] is not None:
        baseline_pct = float(DATA["proba_mean"][j_idx]) * 100

    return render_template(
        "journal.html",
        journal_name=name,
        journal_info=journal_info,
        papers=papers,
        days=days,
        baseline_pct=baseline_pct,
        meta=DATA["meta"],
        reviews=DATA["reviews"],
    )


@app.route("/paper/<path:doi>")
def paper_view(doi):
    """Paper detail — predicted journal distribution."""
    idx = paper_index(doi)
    training_rec = training_paper(doi) if idx is None else None

    if idx is None and training_rec is None:
        abort(404)

    # Use prediction paper if available, otherwise training paper
    if idx is not None:
        # Slim papers lack the abstract, so it comes from abstracts.db.
        paper = paper_records([idx])[0]
        if not paper.get("abstract"):
            paper["abstract"] = get_abstracts([doi]).get(doi, "")
    else:
        paper = training_rec

    # Ground truth: did this paper end up in a known journal?
    true_journal = true_journal_of(doi)
    is_training = true_journal is not None

    # Get journal probabilities and percentiles for this paper
    predictions = []
    prediction_set_size = 0
    true_journal_rank = None
    if (idx is not None and DATA["proba"] is not None
            and idx < DATA["proba_by_paper"].shape[0]):
        row = DATA["proba_by_paper"][idx]
        ranked = np.argsort(row)[::-1]
        evidence = similar_papers(idx, doi)

        # Compute 50% prediction set
        cumsum = 0.0
        coverage_target = 0.50
        for j_idx in ranked:
            cumsum += float(row[j_idx])
            prediction_set_size += 1
            if cumsum >= coverage_target:
                break

        for rank, j_idx in enumerate(ranked[:30]):
            # Retired duplicate columns hold no probability now that it has
            # been folded into their surviving twin.
            if int(j_idx) in DATA["merged_journals"]:
                continue
            j = DATA["journals"][j_idx]
            prob = float(row[j_idx])
            baseline = float(DATA["proba_mean"][j_idx]) if DATA["proba_mean"] is not None else 0
            is_true = (true_journal and j["name"] == true_journal)
            if is_true:
                true_journal_rank = rank + 1
            predictions.append({
                "journal": j["name"],
                "probability": prob,
                "percentile": float(percentile(row[j_idx], j_idx)),
                "training_papers": j["training_papers"],
                "publisher": j.get("publisher", ""),
                "publisher_type": j.get("publisher_type", ""),
                "rank": rank + 1,
                "lift": prob / baseline if baseline > 0 else None,
                "in_prediction_set": rank < prediction_set_size,
                "is_true": is_true,
                "similar": evidence.get(int(j_idx)),
            })

    return render_template(
        "paper.html",
        paper=paper,
        predictions=predictions,
        prediction_set_size=prediction_set_size,
        true_journal=true_journal,
        true_journal_rank=true_journal_rank,
        true_journal_in_set=true_journal in DATA["journal_by_name"] if true_journal else False,
        is_training=is_training,
        meta=DATA["meta"],
        reviews=DATA["reviews"].get(doi),
    )


# ---------- Feed routes ----------

def get_feed_rankings(journal_names, days=None, top_k=50, keywords=None,
                      categories=None, keyword_mode="or"):
    """Compute multi-journal feed from the probability matrix.

    For each paper, takes the max probability across selected journals.
    Optionally filters by keywords (OR: any keyword must match in title or
    abstract; each keyword's words are AND within that keyword) and/or
    categories.
    Returns ranked papers and the list of resolved journal names.
    """
    journal_indices = []
    resolved = []
    for name in journal_names:
        idx = DATA["journal_by_name"].get(name)
        if idx is not None:
            journal_indices.append(idx)
            resolved.append(name)

    has_journals = len(journal_indices) > 0 and DATA["proba"] is not None

    if has_journals:
        # One journal at a time, so memory stays at one row however many
        # journals the query names (repeats included). A later journal takes
        # a paper only when strictly higher, so ties go to the first, as
        # argmax would. The comparisons run in float32, which numpy does far
        # faster than float16 and which holds every float16 value exactly;
        # the result goes back to float16 so the ranking sorts the same values.
        first = DATA["proba"][journal_indices[0]]
        max32 = first.astype(np.float32)
        best_journal_local = np.zeros(max32.shape[0], dtype=np.int64)
        row32 = np.empty_like(max32)
        for k, j in enumerate(journal_indices[1:], start=1):
            np.copyto(row32, DATA["proba"][j])
            higher = row32 > max32
            np.copyto(max32, row32, where=higher)
            best_journal_local[higher] = k
        max_probs = max32.astype(first.dtype)
    elif not categories and not keywords:
        # Need at least journals, categories, or keywords
        return [], resolved

    # Date filter
    if days:
        mask = date_mask(days)
    else:
        mask = np.ones(DATA["n_papers"], dtype=bool)

    # Restrict to papers with predictions (proba matrix rows)
    n_scored = DATA["proba"].shape[1] if DATA["proba"] is not None else DATA["n_papers"]
    if len(mask) > n_scored:
        mask[n_scored:] = False

    filtered = np.where(mask)[0]
    if len(filtered) == 0:
        return [], resolved

    if (has_journals and len(journal_indices) == 1 and not days
            and not keywords and not categories
            and top_k <= DATA["top_ranked"].shape[1]):
        # Nothing filters the ranking and only the first top_k are shown.
        ranked = DATA["top_ranked"][journal_indices[0]][:top_k].astype(
            np.int64)
    elif has_journals:
        filtered_probs = max_probs[filtered]
        ranked = np.argsort(filtered_probs)[::-1]
    else:
        # No journals — newest first; undated papers sort as the earliest
        # date, and a stable sort keeps list order among equal dates.
        dates = DATA["paper_dates"][filtered].astype(np.int64)
        dates[dates == serving_data.NO_DATE] = datetime.min.date().toordinal()
        ranked = np.argsort(-dates, kind="stable")

    # Keyword filter: every chip is an AND constraint, every word within a chip
    # must appear, matched against title/abstract/authors.
    kw_groups = [[w.lower() for w in kw.split()] for kw in keywords] if keywords else []
    # When abstracts.db is available, resolve matching papers once via FTS5
    # (indexed, prefix-token). Falls back to per-paper substring scan otherwise.
    kw_rows = abstract_match_rows(kw_groups) if kw_groups else None
    # Category filter: paper must match one of the selected categories
    cat_lower = {c.lower() for c in categories} if categories else set()

    # Apply the category and FTS filters to the whole ranking at once, so
    # only the papers shown are read from disk.
    candidates = filtered[np.asarray(ranked, dtype=np.int64)]
    keep = np.ones(len(candidates), dtype=bool)
    if cat_lower:
        codes = [DATA["category_code"][c] for c in cat_lower
                 if c in DATA["category_code"]]
        keep &= np.isin(DATA["paper_categories"][candidates], codes)
    if kw_rows is not None:
        is_match = np.zeros(DATA["n_papers"], dtype=bool)
        is_match[kw_rows] = True
        keep &= is_match[candidates]
    candidates = candidates[keep]

    results = []
    scan_text = bool(kw_groups) and kw_rows is None
    for start in range(0, len(candidates), max(top_k, 1)):
        if len(results) >= top_k:
            break
        batch = candidates[start:start + top_k]
        for idx, p in zip(batch, paper_records(batch)):
            if len(results) >= top_k:
                break
            if scan_text:
                text = (p.get("title", "") + " " + p.get("abstract", "")
                        + " " + format_authors(p.get("authors"))).lower()
                if not all(all(w in text for w in group)
                           for group in kw_groups):
                    continue
            if has_journals:
                prob = float(max_probs[idx])
                best_j = resolved[int(best_journal_local[idx])]
            else:
                prob = 0.0
                best_j = ""
            results.append({
                "rank": len(results) + 1,
                "doi": p["doi"],
                "title": p.get("title", ""),
                "abstract": p.get("abstract", ""),
                "category": p.get("category", ""),
                "date": p.get("date", ""),
                "authors": p.get("authors", ""),
                "probability": prob,
                "matched_journal": best_j,
                "source": p.get("source", "medrxiv"),
            })

    # Feed (HTML + RSS) does not display abstracts, so they are not fetched.
    return results, resolved


@app.route("/feed")
def feed_view():
    """Custom feed — ranked preprints across user-selected journals."""
    journal_names = request.args.getlist("j")
    if not journal_names:
        from flask import redirect
        return redirect("/")

    days = arg_days()
    top_k = arg_top_k(50)
    keywords = request.args.getlist("kw") or None
    categories = request.args.getlist("cat") or None
    papers, resolved = get_feed_rankings(
        journal_names, days=days, top_k=top_k, keywords=keywords,
        categories=categories)

    # Pre-build query params for URL construction in template
    from urllib.parse import quote
    journal_params = "&".join(f"j={quote(n)}" for n in resolved)

    return render_template(
        "feed.html",
        papers=papers,
        journal_names=resolved,
        journal_params=journal_params,
        keywords=keywords or [],
        days=days,
        meta=DATA["meta"],
        reviews=DATA["reviews"],
    )


@app.route("/feed.rss")
def feed_rss():
    """RSS feed for a custom journal selection."""
    journal_names = request.args.getlist("j")
    if not journal_names:
        abort(400)

    days = arg_days()
    top_k = arg_top_k(50)
    keywords = request.args.getlist("kw") or None
    categories = request.args.getlist("cat") or None
    papers, resolved = get_feed_rankings(
        journal_names, days=days, top_k=top_k, keywords=keywords,
        categories=categories)

    from urllib.parse import quote
    journal_params = "&amp;".join(f"j={quote(n)}" for n in resolved)
    if categories:
        journal_params += "&amp;" + "&amp;".join(
            f"cat={quote(c)}" for c in categories)
    if keywords:
        journal_params += "&amp;" + "&amp;".join(
            f"kw={quote(k)}" for k in keywords)

    from flask import make_response
    resp = make_response(render_template(
        "feed.xml",
        papers=papers,
        journal_names=resolved,
        journal_params=journal_params,
        days=days,
        keywords=keywords or [],
        feed_url=request.url,
        site_url=request.host_url.rstrip("/"),
    ))
    resp.headers["Content-Type"] = "application/rss+xml; charset=utf-8"
    return resp


@app.route("/api/feed")
def api_feed():
    """JSON API for feed results."""
    journal_names = request.args.getlist("j")
    categories = request.args.getlist("cat") or None
    keywords = request.args.getlist("kw") or None
    if not journal_names and not categories and not keywords:
        return jsonify({"papers": [], "journals": []})

    days = arg_days()
    top_k = arg_top_k(50)
    papers, resolved = get_feed_rankings(
        journal_names, days=days, top_k=top_k, keywords=keywords,
        categories=categories)

    # Add review info
    for p in papers:
        r = DATA["reviews"].get(p["doi"])
        if r:
            p["review_url"] = list(r["urls"].values())[0]
            p["review_sources"] = r["sources"]

    return jsonify({"papers": papers, "journals": resolved})


# ---------- Analytics routes ----------

def record_agent(ip, ua, region):
    """Count requests per (client, user-agent) so a crawler can be identified.

    Aggregated rather than logged per request, and called before the bot filter
    so that agents the filter drops are still counted.
    """
    if not AGENT_LOG:
        return
    try:
        conn = get_analytics_db()
        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "INSERT INTO agents (ip, ua, region, hits, first_seen, last_seen) "
            "VALUES (?, ?, ?, 1, ?, ?) "
            "ON CONFLICT(ip, ua) DO UPDATE SET hits = hits + 1, last_seen = excluded.last_seen",
            (ip or "unknown", (ua or "")[:500], region, now, now),
        )
        conn.commit()
    except Exception:
        pass


@app.route("/hit", methods=["POST"])
def hit():
    """Record a page view, or an outbound click (path /out/<target>), via navigator.sendBeacon."""
    data = request.get_json(silent=True, force=True) or {}
    path = (data.get("p") or "")[:500]
    referrer = (data.get("r") or "")[:500] or None
    internal = int(bool(referrer and "preprints.epiforecasts.io" in referrer))
    if internal:
        referrer = None
    automated = int(bool(data.get("w")))

    region = request.headers.get("Fly-Region", "unknown")
    ua_string = request.headers.get("User-Agent", "")
    device, browser = parse_ua(ua_string)
    record_agent(request.headers.get("Fly-Client-IP", ""), ua_string, region)
    if device == "bot":
        return "", 204

    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn = get_analytics_db()
        if path.startswith("/out/"):
            conn.execute("INSERT INTO clicks (timestamp, target) VALUES (?, ?)",
                         (now, path[len("/out/"):]))
        else:
            conn.execute(
                "INSERT INTO hits (timestamp, path, referrer, region, device, "
                "browser, internal, automated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (now, path, referrer, region, device, browser, internal, automated),
            )
        conn.commit()
    except Exception:
        pass
    return "", 204


# A view counts as a likely person when it arrived from another site or from
# another page of this one. Scrapers request each page cold, with no
# referrer, so they land in the rest, together with people who typed or
# pasted the address.
LIKELY_PERSON = (
    "(COALESCE(automated, 0) = 0 "
    "AND (referrer IS NOT NULL OR COALESCE(internal, 0) = 1))"
)


# The deploy that added the sponsor-click beacon; the clicks table records no
# start of its own, and the rate needs one.
SPONSOR_CLICKS_FROM = "2026-12-02 22:45:00"


@app.route("/stats")
@require_stats_auth
def stats():
    """Analytics dashboard."""
    days = arg_days(30)
    cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")

    conn = get_analytics_db()
    conn.row_factory = sqlite3.Row

    total = conn.execute(
        "SELECT COUNT(*) FROM hits WHERE timestamp >= ?", (cutoff,)
    ).fetchone()[0]

    daily = conn.execute(
        f"SELECT DATE(timestamp) as day, COUNT(*) as count, "
        f"SUM({LIKELY_PERSON}) as people "
        "FROM hits WHERE timestamp >= ? GROUP BY day ORDER BY day",
        (cutoff,),
    ).fetchall()
    people = sum(row["people"] for row in daily)
    classified_since = conn.execute(
        "SELECT MIN(timestamp) FROM hits WHERE internal IS NOT NULL"
    ).fetchone()[0]

    # Views from before the sponsor link was tracked would dilute the rate, so
    # both clicks and views count from SPONSOR_CLICKS_FROM on.
    rate_from = max(cutoff, SPONSOR_CLICKS_FROM)
    sponsor_period, sponsor_total = conn.execute(
        "SELECT COALESCE(SUM(timestamp >= ?), 0), COUNT(*) "
        "FROM clicks WHERE target = 'sponsor' AND timestamp >= ?",
        (rate_from, SPONSOR_CLICKS_FROM),
    ).fetchone()
    sponsor_since = SPONSOR_CLICKS_FROM[:10]
    sponsor_rate_from = sponsor_since if SPONSOR_CLICKS_FROM > cutoff else None
    sponsor_people = conn.execute(
        f"SELECT COALESCE(SUM({LIKELY_PERSON}), 0) FROM hits "
        "WHERE timestamp >= ?",
        (rate_from,),
    ).fetchone()[0]

    pages = conn.execute(
        "SELECT path, COUNT(*) as count "
        "FROM hits WHERE timestamp >= ? "
        "GROUP BY path ORDER BY count DESC LIMIT 30",
        (cutoff,),
    ).fetchall()

    referrers = conn.execute(
        "SELECT referrer, COUNT(*) as count "
        "FROM hits WHERE timestamp >= ? AND referrer IS NOT NULL "
        "GROUP BY referrer ORDER BY count DESC LIMIT 15",
        (cutoff,),
    ).fetchall()

    devices = conn.execute(
        "SELECT device, COUNT(*) as count "
        "FROM hits WHERE timestamp >= ? GROUP BY device ORDER BY count DESC",
        (cutoff,),
    ).fetchall()

    browsers = conn.execute(
        "SELECT browser, COUNT(*) as count "
        "FROM hits WHERE timestamp >= ? GROUP BY browser ORDER BY count DESC",
        (cutoff,),
    ).fetchall()

    regions = conn.execute(
        "SELECT region, COUNT(*) as count "
        "FROM hits WHERE timestamp >= ? "
        "GROUP BY region ORDER BY count DESC LIMIT 20",
        (cutoff,),
    ).fetchall()

    conn.row_factory = None

    return render_template(
        "stats.html",
        total=total,
        people=people,
        classified_since=(classified_since or "")[:10],
        sponsor_period=sponsor_period,
        sponsor_total=sponsor_total,
        sponsor_since=sponsor_since,
        sponsor_people=sponsor_people,
        sponsor_rate_from=sponsor_rate_from,
        daily=daily,
        pages=pages,
        referrers=referrers,
        devices=devices,
        browsers=browsers,
        regions=regions,
        days=days,
        meta=DATA["meta"],
    )


# ---------- API endpoints ----------

@app.route("/api/search")
def api_search():
    """Unified search: journals + papers (by title or DOI).

    Returns {journals: [...], papers: [...]}.
    Journal priority: name starts with query > word boundary > substring.
    """
    q = request.args.get("q", "").strip()
    # Strip DOI URL prefixes so users can paste full URLs
    for prefix in ("https://doi.org/", "http://doi.org/",
                    "https://www.medrxiv.org/content/",
                    "http://www.medrxiv.org/content/",
                    "https://www.biorxiv.org/content/",
                    "http://www.biorxiv.org/content/"):
        if q.lower().startswith(prefix):
            q = q[len(prefix):]
            break
    # Strip trailing version (e.g., "v1", "v2")
    q = re.sub(r'v\d+$', '', q).rstrip('/')
    q_lower = q.lower()
    if not q:
        return jsonify({"journals": [], "papers": []})

    # --- Journal search ---
    exact = []      # exact match (ignoring "The ")
    prefix = []     # name starts with query
    word_start = []  # query matches start of a word
    substring = []   # query appears anywhere

    q_words = q_lower.split()

    for j in DATA["active_journals"]:
        name_lower = j["name"].lower()
        name_stripped = (name_lower[4:] if name_lower.startswith("the ")
                         else name_lower)
        if name_stripped == q_lower or name_lower == q_lower:
            exact.append(j)
        elif name_stripped.startswith(q_lower) or name_lower.startswith(q_lower):
            prefix.append(j)
        elif any(w.startswith(q_lower) for w in name_lower.split()):
            word_start.append(j)
        elif q_lower in name_lower:
            substring.append(j)
        elif len(q_words) > 1 and all(w in name_lower for w in q_words):
            substring.append(j)

    for group in (exact, prefix, word_start, substring):
        group.sort(key=lambda x: -x["training_papers"])

    journals = (exact + prefix + word_start + substring)[:15]

    # --- Paper search (by DOI or title) ---
    # The search table is ordered newest first.
    papers = []
    is_doi = q.startswith("10.") or q_lower.startswith("doi:")
    limit = 10

    hits = None
    if is_doi:
        hits = ("SELECT pos FROM search_doi_lower "
                "WHERE instr(doi_lower, ?) > 0 ORDER BY pos LIMIT ?")
        params = [q_lower]
    elif len(q) >= 3:
        words = q_lower.split()
        where = " AND ".join(["instr(t.search_text, ?) > 0"] * len(words))
        trigrams = _trigram_query(words) if DATA["search_trigram"] else ""
        if trigrams:
            # Every trigram of every word must occur: a superset of the
            # papers containing the words, which instr() then settles.
            # Trigram row pos + 1 is search row pos.
            hits = (f"SELECT t.pos FROM search_tri(?) AS tri "
                    f"JOIN search_text t ON t.pos = tri.rowid - 1 "
                    f"WHERE {where} ORDER BY tri.rowid LIMIT ?")
            params = [trigrams] + words
        else:
            hits = (f"SELECT t.pos FROM search_text t WHERE {where} "
                    f"ORDER BY t.pos LIMIT ?")
            params = words
    if hits:
        rows = serving_db().execute(
            f"SELECT rec FROM search WHERE pos IN ({hits}) ORDER BY pos",
            params + [limit]).fetchall()
        for (rec,) in rows:
            p = json.loads(rec)
            papers.append({
                "doi": p["doi"],
                "title": fix_title_filter(p["title"]),
                "authors": p["authors"],
                "category": p["category"],
                "date": p["date"],
                "journal": p["journal"],
                "source": p["source"],
            })

    return jsonify({"journals": journals, "papers": papers})


def _trigram_query(words):
    """FTS5 query ANDing every trigram of the words of three or more
    characters, or "" when no word is that long."""
    trigrams = dict.fromkeys(
        '"' + w[i:i + 3].replace('"', '""') + '"'
        for w in words if len(w) >= 3 for i in range(len(w) - 2))
    return " AND ".join(trigrams)


@app.route("/api/journal/<path:name>")
def api_journal(name):
    """Get rankings for a journal."""
    if name not in DATA["journal_by_name"]:
        return jsonify({"error": "Journal not found"}), 404
    days = arg_days()
    top_k = arg_top_k(20)
    return jsonify(get_journal_rankings(name, days=days, top_k=top_k))


# ---------- Template filters ----------

@app.template_filter("pct")
def pct_filter(value):
    """Format probability as percentage."""
    return f"{value * 100:.1f}%"




_KNOWN_ACRONYMS = {
    "COVID-19", "COVID", "SARS-COV-2", "SARS", "HIV", "AIDS",
    "DNA", "RNA", "PCR", "BMI", "WHO", "UK", "US", "USA", "EU", "ICU",
    "MRI", "CT", "TB", "HPV", "HCV", "HBV", "RSV", "COPD", "PTSD", "RCT",
}
_ACRONYM_PATTERNS = [
    (re.compile(r'\b' + re.escape(a.title()) + r'\b'), a)
    for a in sorted(_KNOWN_ACRONYMS, key=len, reverse=True)
]


@app.template_filter("fix_title")
def fix_title_filter(title):
    """Fix ALL CAPS titles to title case, preserving known acronyms."""
    if not title:
        return title
    if title != title.upper():
        return title
    result = title.title()
    for pattern, acronym in _ACRONYM_PATTERNS:
        result = pattern.sub(acronym, result)
    return result


@app.template_filter("top_pct")
def top_pct_filter(percentile):
    """Format percentile as 'Top X%' label."""
    complement = 100 - percentile
    if complement < 0.1:
        return "Top 0.1%"
    elif complement < 1:
        return f"Top {complement:.1f}%"
    else:
        return f"Top {complement:.0f}%"


@app.template_filter("lift_label")
def lift_label_filter(lift):
    """Format lift as '× avg' label."""
    if lift is None or lift < 1.5:
        return ""
    if lift >= 100:
        return f"{lift:.0f}× avg"
    if lift >= 10:
        return f"{lift:.0f}× avg"
    return f"{lift:.1f}× avg"


@app.template_filter("doi_url")
def doi_url_filter(doi, source="medrxiv"):
    """Convert DOI to preprint server URL."""
    if source == "biorxiv":
        return f"https://www.biorxiv.org/content/{doi}"
    return f"https://www.medrxiv.org/content/{doi}"


# ---------- Main ----------

# Load data at import time so gunicorn workers have it ready
_predictions_dir = os.environ.get("PREDICTIONS_DIR", "predictions")
try:
    load_data(_predictions_dir)
except FileNotFoundError as e:
    print(f"FATAL: Could not load predictions data from '{_predictions_dir}': {e}",
          file=sys.stderr)
    sys.exit(1)
print(f"Loaded {DATA['meta']['n_papers']} papers, "
      f"{DATA['meta']['n_journals']} journals")


def main():
    parser = argparse.ArgumentParser(description="medRxiv predictions web app")
    parser.add_argument("--predictions-dir", default=_predictions_dir)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.predictions_dir != _predictions_dir:
        load_data(args.predictions_dir)

    app.run(host="0.0.0.0", port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
