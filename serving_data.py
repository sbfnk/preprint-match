#!/usr/bin/env python3
"""Build the on-disk data the web app serves from.

Held on the Python heap, the paper records, training labels, search index and
probability matrix come to about 1.6GB. This turns them into files the app
reads on demand, so its heap holds only small per-paper arrays:

  * ``proba_by_journal.npy`` and ``proba_by_paper.npy`` — the probability
    matrix stored journal by journal and paper by paper, both memory-mapped
    by the app. Journal pages and feeds read whole journal rows from the
    first; a paper page reads its one row from the second. With only one
    layout, the other kind of page would touch a page of the file per value,
    and a crawler would need the whole matrix in page cache. The kernel keeps
    the pages it reads as cache and drops them under memory pressure.
  * ``serving.db`` — SQLite with the paper records, training-only papers,
    ground-truth labels, the search index (with a trigram index over its
    text), the neighbour DOIs and the paper sitemaps, stored with the site
    URL left out so serving one does not quote and escape 40,000 DOIs.
  * ``serving_arrays.npz`` — small arrays the app keeps in memory: journal
    means, percentile thresholds, each journal's top-ranked papers, paper
    dates and categories, and the rows that share a DOI.
  * ``nb_*.npy`` — neighbour evidence arrays, memory-mapped.

Duplicate journal columns are merged here, before the matrix is transposed and
before the journal means and percentile thresholds are computed from it, so
the app reads the merged values without changing any of them.

Usage:
  python3 serving_data.py --predictions-dir predictions \\
      --training-dataset labeled_dataset.json
"""

import argparse
import hashlib
import html
import json
import os
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape

import numpy as np

PROBA_FILE = "proba_by_journal.npy"
PROBA_BY_PAPER_FILE = "proba_by_paper.npy"
DB_FILE = "serving.db"
ARRAYS_FILE = "serving_arrays.npz"
NB_FILES = ("nb_journal_idx.npy", "nb_train_idx.npy", "nb_sim.npy")
# Raised whenever the built files change shape, so a copy built by older code
# is rebuilt even when it is newer than its inputs.
SCHEMA_VERSION = "4"
# Journal pages list at most this many papers (webapp.arg_top_k).
TOP_RANKED = 200
# Max URLs per sitemap file (the spec caps at 50,000).
SITEMAP_CHUNK = 40000
# Stands for the site URL in stored sitemaps; quote() escapes braces, so no
# DOI can produce it.
SITE_PLACEHOLDER = "{site}"
# Paper dates are kept as proleptic ordinals; a paper without a parseable
# date gets this, which no date filter can pass.
NO_DATE = -1


def format_authors(authors):
    """Normalise an authors field to a display string.

    labeled_dataset.json stores authors either as a semicolon-separated
    string or as a list of {surname, given_names} records, while the
    templates and the search index both expect a string.
    """
    if isinstance(authors, list):
        return "; ".join(
            f"{a.get('given_names', '')} {a.get('surname', '')}".strip()
            for a in authors if isinstance(a, dict)
        )
    return authors or ""


def doi_fingerprint(dois):
    """Hash of a DOI list, order included.

    precompute.py stores it in abstracts.db and this build in serving.db; when
    the two agree, full-text search row i + 1 is matrix row i.
    """
    return hashlib.sha256(json.dumps(list(dois)).encode()).hexdigest()


def duplicate_doi_rows(dois):
    """Matrix rows whose DOI appears more than once, with a group per DOI.

    Returns (rows, groups), rows ascending; rows sharing a DOI share a group.
    """
    first = {}
    groups = {}
    for i, doi in enumerate(dois):
        groups.setdefault(first.setdefault(doi, i), []).append(i)
    pairs = sorted((i, g) for g, members in groups.items()
                   if len(members) > 1 for i in members)
    return (np.array([i for i, _ in pairs], dtype=np.int32),
            np.array([g for _, g in pairs], dtype=np.int32))


def load_journals(d):
    """journals.json with HTML entities in names unescaped (&amp; -> &)."""
    with open(Path(d) / "journals.json") as f:
        journals = json.load(f)
    for j in journals:
        j["name"] = html.unescape(j["name"])
    return journals


def journal_key(name):
    """Unescaped letters and digits of a journal name.

    The model's class names are unescaped and spelt one way per journal
    (prepare_v6_dataset.py), while the labelled data can spell the same
    journal with HTML entities, other punctuation or other capitals.
    """
    while html.unescape(name) != name:
        name = html.unescape(name)
    return re.sub(r"[^0-9a-z]", "", name.lower())


def merged_columns(journals):
    """Map each duplicate journal column to the first column of its name.

    A handful of journals reach the model twice: the medRxiv /pubs feed
    gives HTML-escaped names ("X &amp; Y") while Crossref gives raw ones
    ("X & Y"), so the two spellings train as separate classes. Once the
    names are unescaped they collide; each duplicate is folded into the
    first column and retired.
    """
    merged, first_by_name = {}, {}
    for i, j in enumerate(journals):
        keep = first_by_name.setdefault(j["name"], i)
        if keep != i:
            merged[i] = keep
    return merged


def _papers_file(d):
    """The slim papers file (abstracts stripped), or papers.json for local dev."""
    slim = d / "papers_slim.json"
    return slim if slim.exists() else d / "papers.json"


def _inputs(d, training_path):
    files = [_papers_file(d), d / "journals.json", d / "proba_matrix.npz",
             d / "percentile_grid.npz", d / "neighbours.npz",
             d / "neighbour_dois.json", Path(training_path)]
    return [f for f in files if f.exists()]


def is_current(predictions_dir, training_path):
    """True when every built file exists and is newer than every input."""
    d = Path(predictions_dir)
    built = [d / DB_FILE, d / ARRAYS_FILE]
    if (d / "proba_matrix.npz").exists():
        built += [d / PROBA_FILE, d / PROBA_BY_PAPER_FILE]
    if not all(f.exists() for f in built):
        return False
    oldest = min(f.stat().st_mtime for f in built)
    if not all(f.stat().st_mtime <= oldest for f in _inputs(d, training_path)):
        return False
    try:
        conn = sqlite3.connect(f"file:{d / DB_FILE}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT value FROM info "
                               "WHERE key = 'schema_version'").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return False
    return row is not None and row[0] == SCHEMA_VERSION


def _search_entry(p, true_journal):
    title = p.get("title", "")
    authors = format_authors(p.get("authors"))
    return {
        "doi": p.get("doi", ""),
        "title": title,
        "authors": authors,
        "search_text": (title + " " + authors).lower(),
        "category": p.get("category", ""),
        "date": p.get("date", ""),
        "journal": p.get("journal") or true_journal.get(p.get("doi", "")),
        "source": p.get("source", "medrxiv"),
    }


def _build_trigram_index(conn):
    """Index every three-character run of the search text, if SQLite can.

    The paper search asks for papers containing every trigram of its words
    and then checks the words themselves, so a rare word finds its few papers
    without a scan. Nothing but row numbers is stored (no content, no
    positions). Returns False when this SQLite lacks the trigram tokenizer;
    the search then scans search_text instead.
    """
    try:
        conn.execute(
            "CREATE VIRTUAL TABLE search_tri USING fts5(search_text, "
            "content='', detail='none', columnsize=0, tokenize='trigram')")
    except sqlite3.OperationalError:
        return False
    conn.execute("INSERT INTO search_tri (rowid, search_text) "
                 "SELECT pos + 1, search_text FROM search_text")
    conn.execute("INSERT INTO search_tri (search_tri) VALUES ('optimize')")
    return True


def sitemap_bodies(dois):
    """The <url> lines of each paper sitemap, the site URL left as a
    placeholder.

    escape() replaces character by character, so escaping the site URL
    separately when the app serves a chunk gives the same bytes as escaping
    the whole URL.
    """
    for start in range(0, max(len(dois), 1), SITEMAP_CHUNK):
        yield start // SITEMAP_CHUNK, "\n".join(
            f"<url><loc>{SITE_PLACEHOLDER}"
            f"{escape('/paper/' + quote(doi, safe='/'))}</loc></url>"
            for doi in dois[start:start + SITEMAP_CHUNK] if doi)


def build(predictions_dir, training_path):
    d = Path(predictions_dir)
    journals = load_journals(d)
    merged = merged_columns(journals)

    with open(_papers_file(d)) as f:
        papers = json.load(f)

    # --- Probability matrix, merged then stored journal by journal ---
    proba_mean = pct_levels = pct_thresholds = top_ranked = None
    proba_path = d / "proba_matrix.npz"
    if proba_path.exists():
        proba = np.load(proba_path)["proba"]
        for drop, keep in merged.items():
            proba[:, keep] += proba[:, drop]
            proba[:, drop] = 0

        grid_path = d / "percentile_grid.npz"
        if not grid_path.exists():
            sys.exit(f"{grid_path} is missing: run precompute.py "
                     "--web-artifacts-only to build it")
        g = np.load(grid_path)
        if g["thresholds"].shape[0] != proba.shape[1]:
            sys.exit(f"{grid_path} is out of step with the matrix "
                     f"({g['thresholds'].shape[0]} vs {proba.shape[1]} "
                     "journals): rebuild it with precompute.py "
                     "--web-artifacts-only")
        pct_levels = g["levels"]
        pct_thresholds = g["thresholds"]
        # Merging changed these columns after the grid was built, so
        # requantile just those rather than trusting stale thresholds.
        if merged:
            qs = pct_levels.astype(np.float64) / 100.0
            for keep in set(merged.values()):
                pct_thresholds[keep] = np.quantile(
                    proba[:, keep].astype(np.float32), qs)
        # float32 accumulator avoids precision loss on small column means
        proba_mean = proba.mean(axis=0, dtype=np.float32)

        tmp = d / (PROBA_FILE + ".tmp")
        out = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=proba.dtype,
            shape=(proba.shape[1], proba.shape[0]))
        # An unfiltered journal page shows the head of the journal's full
        # ranking, which is the same on every request: sorting it here saves
        # a sort of every paper per page view. The sort is the one the app
        # would run, so ties fall in the same order.
        top_ranked = np.empty((proba.shape[1], min(TOP_RANKED, proba.shape[0])),
                              dtype=np.int32)
        step = 128
        for j in range(0, proba.shape[1], step):
            block = np.ascontiguousarray(proba[:, j:j + step].T)
            out[j:j + step] = block
            for k, row in enumerate(block):
                top_ranked[j + k] = np.argsort(row)[::-1][:TOP_RANKED]
        out.flush()
        del out
        os.replace(tmp, d / PROBA_FILE)
        tmp = d / (PROBA_BY_PAPER_FILE + ".tmp.npy")
        np.save(tmp, proba)
        del proba
        os.replace(tmp, d / PROBA_BY_PAPER_FILE)

    # --- Per-paper arrays kept in memory ---
    dates = np.full(len(papers), NO_DATE, dtype=np.int32)
    for i, p in enumerate(papers):
        try:
            dates[i] = datetime.strptime(p["date"], "%Y-%m-%d").toordinal()
        except (ValueError, KeyError):
            pass
    cat_names = sorted({p.get("category", "").lower() for p in papers})
    cat_code = {c: i for i, c in enumerate(cat_names)}
    categories = np.array([cat_code[p.get("category", "").lower()]
                           for p in papers], dtype=np.int32)
    index_categories = sorted({p.get("category", "") for p in papers} - {""})
    paper_dois = [p.get("doi", "") for p in papers]
    dup_rows, dup_groups = duplicate_doi_rows(paper_dois)

    # --- Neighbour evidence ---
    nb_path = d / "neighbours.npz"
    dois_path = d / "neighbour_dois.json"
    nb_dois = []
    has_nb = False
    if nb_path.exists() and dois_path.exists():
        nb = np.load(nb_path)
        if nb["journal_idx"].shape[0] == len(papers):
            for name, key in zip(NB_FILES, ("journal_idx", "train_idx", "sim")):
                np.save(d / name, nb[key])
            with open(dois_path) as f:
                nb_dois = json.load(f)
            has_nb = True
        else:
            print(f"Neighbour evidence out of step with the papers "
                  f"({nb['journal_idx'].shape[0]} vs {len(papers)}) "
                  f"— ignoring")
    if not has_nb:
        for name in NB_FILES:
            (d / name).unlink(missing_ok=True)

    # --- Training labels ---
    true_journal, training_papers = {}, []
    if Path(training_path).exists():
        with open(training_path) as f:
            training = json.load(f)
        # Labels spelt differently from a model journal take its spelling,
        # so the paper page links them and finds their predicted rank.
        spelling = {}
        for j in journals:
            spelling.setdefault(journal_key(j["name"]), j["name"])

        def as_modelled(name):
            return spelling.get(journal_key(name), name)

        true_journal = {
            p["preprint_doi"]: as_modelled(p["journal"]) for p in training
            if p.get("preprint_doi") and p.get("journal")
        }
        existing = {p["doi"] for p in papers}
        for p in training:
            doi = p.get("preprint_doi", "")
            if doi and doi not in existing:
                training_papers.append({
                    "doi": doi,
                    "title": p.get("title", ""),
                    "abstract": p.get("abstract", ""),
                    "category": p.get("category", ""),
                    "date": p.get("date", ""),
                    "authors": format_authors(p.get("authors")),
                    "journal": as_modelled(p.get("journal", "")),
                    "source": p.get("source", "medrxiv"),
                })
        del training

    # Search order: newest first, ties in list order (the sort is stable).
    search = [_search_entry(p, true_journal)
              for p in list(papers) + training_papers]
    search.sort(key=lambda x: x["date"], reverse=True)

    # --- SQLite ---
    tmp_db = d / (DB_FILE + ".tmp")
    tmp_db.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp_db)
    conn.executescript("""
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        CREATE TABLE papers (idx INTEGER PRIMARY KEY, doi TEXT, rec TEXT);
        CREATE TABLE training (pos INTEGER PRIMARY KEY, doi TEXT, rec TEXT);
        CREATE TABLE true_journal (doi TEXT PRIMARY KEY, journal TEXT)
            WITHOUT ROWID;
        CREATE TABLE search (pos INTEGER PRIMARY KEY, doi TEXT, rec TEXT);
        CREATE TABLE search_text (pos INTEGER PRIMARY KEY,
            search_text TEXT);
        CREATE TABLE search_doi_lower (pos INTEGER PRIMARY KEY,
            doi_lower TEXT);
        CREATE TABLE nb_dois (i INTEGER PRIMARY KEY, doi TEXT);
        CREATE TABLE info (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE sitemap (chunk INTEGER PRIMARY KEY, body TEXT);
    """)
    conn.executemany("INSERT INTO papers VALUES (?, ?, ?)",
                     ((i, p["doi"], json.dumps(p))
                      for i, p in enumerate(papers)))
    conn.executemany("INSERT INTO training VALUES (?, ?, ?)",
                     ((i, p["doi"], json.dumps(p))
                      for i, p in enumerate(training_papers)))
    conn.executemany("INSERT INTO true_journal VALUES (?, ?)",
                     true_journal.items())
    # The text the paper search filters on sits in tables of its own, so a
    # search that finds little scans tens of megabytes rather than every
    # record.
    conn.executemany(
        "INSERT INTO search VALUES (?, ?, ?)",
        ((i, s["doi"],
          json.dumps({k: s[k] for k in ("doi", "title", "authors", "category",
                                        "date", "journal", "source")}))
         for i, s in enumerate(search)))
    conn.executemany("INSERT INTO search_text VALUES (?, ?)",
                     ((i, s["search_text"])
                      for i, s in enumerate(search)))
    conn.executemany("INSERT INTO search_doi_lower VALUES (?, ?)",
                     ((i, s["doi"].lower()) for i, s in enumerate(search)))
    has_trigram = _build_trigram_index(conn)
    conn.executemany("INSERT INTO sitemap VALUES (?, ?)",
                     sitemap_bodies([p["doi"] for p in papers]))
    conn.executemany("INSERT INTO nb_dois VALUES (?, ?)", enumerate(nb_dois))
    conn.executemany("INSERT INTO info VALUES (?, ?)", [
        ("index_categories", json.dumps(index_categories)),
        ("n_true_journal", str(len(true_journal))),
        ("n_training_papers", str(len(training_papers))),
        ("n_search", str(len(search))),
        ("dois_sha256", doi_fingerprint(paper_dois)),
        ("search_trigram", "1" if has_trigram else "0"),
        ("schema_version", SCHEMA_VERSION),
    ])
    conn.executescript("""
        CREATE INDEX papers_doi ON papers (doi);
        CREATE INDEX training_doi ON training (doi);
        CREATE INDEX search_doi ON search (doi);
    """)
    conn.commit()
    conn.close()

    np.savez(d / (ARRAYS_FILE[:-4] + ".tmp.npz"),
             dates=dates, categories=categories,
             dup_rows=dup_rows, dup_groups=dup_groups,
             category_names=np.array(cat_names, dtype=str),
             has_proba=np.array(proba_mean is not None),
             has_neighbours=np.array(has_nb),
             **({"proba_mean": proba_mean, "pct_levels": pct_levels,
                 "pct_thresholds": pct_thresholds, "top_ranked": top_ranked}
                if proba_mean is not None else {}))
    os.replace(tmp_db, d / DB_FILE)
    os.replace(d / (ARRAYS_FILE[:-4] + ".tmp.npz"), d / ARRAYS_FILE)
    print(f"Built serving data in {d}: {len(papers)} papers, "
          f"{len(training_papers)} training-only, {len(search)} searchable")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictions-dir", default="predictions")
    parser.add_argument("--training-dataset", default="labeled_dataset.json")
    args = parser.parse_args()
    build(args.predictions_dir, args.training_dataset)


if __name__ == "__main__":
    main()
