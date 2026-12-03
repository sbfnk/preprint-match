#!/usr/bin/env python3
"""Weekly visitor-stats snapshot for preprints.epiforecasts.io.

Reads the analytics `hits` table and emits a Markdown report: this-week-vs-last-week,
recent trend, traffic-channel breakdown, top referrers and pages, regions and devices,
and, from the `traffic` table, which page types and clients account for the
requests and response bytes, and from the `networks` table, how concentrated
the requests are by client network.

Usage:
    # Analyse a local copy of the DB
    python3 analytics_snapshot.py --db /tmp/analytics_live.db

    # Pull the live DB off the Fly volume first, then analyse
    python3 analytics_snapshot.py --pull

The --pull path shells out to flyctl and needs either FLY_API_TOKEN /
FLY_ACCESS_TOKEN in the environment, or a token in ~/.fly/config.yml.
"""
import argparse
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone

APP = "preprint-match"
REMOTE_DB = "/data/analytics.db"

# Referrer host -> channel. Checked as substrings, first match wins.
CHANNELS = [
    ("search", ("google", "bing", "duckduckgo", "yahoo", "ecosia", "qwant",
                "startpage", "baidu", "yandex", "search.brave", "sogou")),
    ("ai assistant", ("chatgpt", "perplexity", "copilot", "gemini", "claude",
                       "doubao", "yuanbao", "phind", "you.com", "poe.com",
                       "tencent", "feishu", "kimi")),
    ("social", ("linkedin", "bsky", "bluesky", "twitter", "t.co", "x.com",
                "mastodon", "facebook", "reddit", "slack", "teams", "office",
                "whatsapp", "telegram")),
    ("plagiarism check", ("turnitin", "ithenticate", "crossref", "scribbr",
                          "quillbot")),
    ("code/docs", ("github",)),
]


def classify(referrer):
    if not referrer:
        return "direct"
    r = referrer.lower()
    for name, hosts in CHANNELS:
        if any(h in r for h in hosts):
            return name
    return "other referral"


def pull_live_db(dest):
    """SFTP the live analytics DB off the Fly volume to `dest`.

    The write-ahead log has to come with it. The app opens the DB in WAL
    mode, so recent hits sit in ``analytics.db-wal`` until SQLite
    checkpoints them (by default only once the log passes 1000 pages, which
    at this traffic takes a couple of days). Copying the main database on
    its own silently drops everything since the last checkpoint — which is
    exactly the recent window a snapshot is usually read for. Fetching the
    sidecars alongside it lets SQLite replay the log on open.
    """
    env = dict(os.environ)
    if not env.get("FLY_API_TOKEN") and not env.get("FLY_ACCESS_TOKEN"):
        cfg = os.path.expanduser("~/.fly/config.yml")
        if os.path.exists(cfg):
            with open(cfg) as fh:
                m = re.search(r"access_token:\s*(\S+)", fh.read())
                if m:
                    env["FLY_ACCESS_TOKEN"] = m.group(1)

    def fetch(remote, local, required):
        # flyctl refuses to overwrite, so clear the target first.
        if os.path.exists(local):
            os.remove(local)
        cmd = ["flyctl", "ssh", "sftp", "get", remote, local, "--app", APP]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(local):
            if required:
                raise RuntimeError(
                    f"could not fetch {remote}: {res.stderr.strip()}")
            return False
        return True

    fetch(REMOTE_DB, dest, required=True)
    # Absent sidecars are normal — a cleanly shut down DB has none.
    for suffix in ("-wal", "-shm"):
        fetch(REMOTE_DB + suffix, dest + suffix, required=False)

    # Fold the log into the main file so later readers see a complete DB.
    conn = sqlite3.connect(dest)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    return dest


def likely_person_sql(conn):
    """SQL condition for a view that is likely a person, as on the /stats page.

    A view counts when it arrived from another site or from another page of
    this one. Scrapers request each page cold, with no referrer. A copy of the
    DB from before the `internal` and `automated` columns existed can only use
    the referrer.
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(hits)")}
    if {"internal", "automated"} <= columns:
        return ("(COALESCE(automated, 0) = 0 AND (COALESCE(referrer, '') != '' "
                "OR COALESCE(internal, 0) = 1))")
    return "(COALESCE(referrer, '') != '')"


def q(conn, sql, params=()):
    return conn.execute(sql, params).fetchall()


def report(db_path):
    conn = sqlite3.connect(db_path)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    out = []
    p = out.append

    total_all, tmin, tmax = q(conn,
        "SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM hits")[0]

    p(f"# Visitor snapshot — {now:%Y-%m-%d}")
    p("")
    p(f"Site: **preprints.epiforecasts.io** · "
      f"{total_all:,} hits on record ({tmin[:10]} → {tmax[:10]})")
    p("")

    # --- This week vs last week (rolling 7-day windows) ---
    person = likely_person_sql(conn)
    # Rows from before the `internal` flag existed count in-site browsing as
    # no referrer, so "likely people" is only comparable from this date on.
    if "internal" in person:
        classified_since = (q(conn,
            "SELECT MIN(timestamp) FROM hits WHERE internal IS NOT NULL")[0][0]
            or "")[:10]
    else:
        classified_since = ""

    def unclassified_note(since):
        if not classified_since:
            p("- This database does not record whether a view came from "
              "another page of the site, so browsing within the site counts "
              "as no referrer and likely people are undercounted.")
        elif classified_since > since:
            p(f"- Views recorded before {classified_since} do not say whether "
              "they came from another page of the site, so on those days "
              "browsing within the site counts as no referrer and likely "
              "people are undercounted.")

    def window(days_ago_start, days_ago_end, where="1"):
        start = (now - timedelta(days=days_ago_start)).strftime("%Y-%m-%d %H:%M:%S")
        end = (now - timedelta(days=days_ago_end)).strftime("%Y-%m-%d %H:%M:%S")
        return q(conn,
            f"SELECT COUNT(*) FROM hits WHERE timestamp >= ? AND timestamp < ? "
            f"AND {where}", (start, end))[0][0]

    this_week = window(7, 0)
    last_week = window(14, 7)
    prev_week = window(21, 14)
    if last_week:
        pct = 100.0 * (this_week - last_week) / last_week
        arrow = "▲" if pct >= 0 else "▼"
        change = f"{arrow} {pct:+.0f}% vs previous 7 days"
    else:
        change = "(no prior week to compare)"

    p("## This week")
    p("")
    p(f"- **{this_week:,}** hits in the last 7 days — {change}")
    p(f"- Previous three 7-day windows: {prev_week:,} → {last_week:,} → **{this_week:,}**")
    p(f"- Daily average (last 7d): **{this_week / 7:.0f}**/day")
    people_week, people_last = window(7, 0, person), window(14, 7, person)
    p(f"- Likely people (arrived from a link or another page here): "
      f"**{people_week:,}** in the last 7 days, {people_last:,} in the 7 before")
    unclassified_note((now - timedelta(days=14)).strftime("%Y-%m-%d"))
    # Databases from before click tracking have no clicks table.
    if q(conn, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='clicks'"):
        since7 = (now - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
        since14 = (now - timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
        clicks7, clicks14, clicks_all, first_click = q(conn,
            "SELECT COALESCE(SUM(timestamp >= ?), 0), "
            "COALESCE(SUM(timestamp >= ? AND timestamp < ?), 0), "
            "COUNT(*), MIN(timestamp) FROM clicks WHERE target = 'sponsor'",
            (since7, since14, since7))[0]
        if first_click:
            p(f"- Sponsor-link clicks: **{clicks7:,}** in the last 7 days, "
              f"{clicks14:,} in the 7 before, {clicks_all:,} since the first "
              f"on {first_click[:10]}")
        else:
            p("- Sponsor-link clicks: none recorded yet")
    else:
        p("- Sponsor-link clicks: this database predates click tracking")
    p("")

    # --- Daily trend, last 14 days ---
    p("## Daily hits (last 14 days)")
    p("")
    p("Likely people (█) and views with no referrer (·), mostly crawlers.")
    p("")
    p("```")
    since = (now - timedelta(days=14)).strftime("%Y-%m-%d")
    daily = q(conn,
        f"SELECT DATE(timestamp) d, COUNT(*) c, SUM({person}) h FROM hits "
        "WHERE timestamp >= ? GROUP BY d ORDER BY d", (since,))
    dmax = max((c for _, c, _ in daily), default=1)
    for d, c, h in daily:
        p(f"{d}  {c:>5}  {h:>5}  " + "█" * round(24 * h / dmax)
          + "·" * (round(24 * c / dmax) - round(24 * h / dmax)))
    p("```")
    p("")

    # --- Monthly trend ---
    p("## Monthly trend")
    p("")
    p("| Month | Hits | Hits/active day |")
    p("|---|---:|---:|")
    for month, hits, days in q(conn,
        "SELECT strftime('%Y-%m', timestamp) m, COUNT(*), "
        "COUNT(DISTINCT DATE(timestamp)) FROM hits GROUP BY m ORDER BY m"):
        p(f"| {month} | {hits:,} | {hits / days:.0f} |")
    p("")

    # --- Channel breakdown, last 30 days ---
    since30 = (now - timedelta(days=30)).strftime("%Y-%m-%d")
    rows = q(conn,
        "SELECT referrer FROM hits WHERE timestamp >= ?", (since30,))
    counts = {}
    for (ref,) in rows:
        counts[classify(ref)] = counts.get(classify(ref), 0) + 1
    tot30 = sum(counts.values()) or 1
    p("## Traffic channels (last 30 days)")
    p("")
    p("| Channel | Hits | Share |")
    p("|---|---:|---:|")
    for name, c in sorted(counts.items(), key=lambda x: -x[1]):
        p(f"| {name} | {c:,} | {100 * c / tot30:.0f}% |")
    p("")

    # --- Top non-search referrers, last 30 days ---
    refs = q(conn,
        "SELECT referrer, COUNT(*) c FROM hits WHERE timestamp >= ? "
        "AND referrer IS NOT NULL AND referrer != '' "
        "GROUP BY referrer ORDER BY c DESC LIMIT 40", (since30,))
    social = [(r, c) for r, c in refs
              if classify(r) in ("social", "ai assistant", "other referral", "code/docs")]
    if social:
        p("## Notable referrers — social / AI / other (last 30 days)")
        p("")
        p("| Referrer | Hits |")
        p("|---|---:|")
        for r, c in social[:15]:
            p(f"| {r} | {c} |")
        p("")

    # --- Top pages, last 30 days ---
    p("## Top pages (last 30 days)")
    p("")
    p("| Page | Hits |")
    p("|---|---:|")
    for path, c in q(conn,
        "SELECT path, COUNT(*) c FROM hits WHERE timestamp >= ? "
        "GROUP BY path ORDER BY c DESC LIMIT 15", (since30,)):
        p(f"| {path} | {c} |")
    p("")

    # --- Regions & devices, last 30 days ---
    p("## Edge regions & devices (last 30 days)")
    p("")
    regions = q(conn,
        "SELECT region, COUNT(*) c FROM hits WHERE timestamp >= ? "
        "GROUP BY region ORDER BY c DESC LIMIT 8", (since30,))
    p("Top Fly edge regions (proxy for geography): "
      + ", ".join(f"{r} ({c})" for r, c in regions))
    p("")
    devices = q(conn,
        "SELECT device, COUNT(*) c FROM hits WHERE timestamp >= ? "
        "GROUP BY device ORDER BY c DESC", (since30,))
    dtot = sum(c for _, c in devices) or 1
    p("Devices: " + ", ".join(f"{d} {100 * c / dtot:.0f}%" for d, c in devices))
    p("")

    traffic_section(conn, now, p)
    networks_section(conn, now, p)

    conn.close()
    return "\n".join(out)


def traffic_section(conn, now, p):
    """Requests and response bytes by page type and by client, last 7 days.

    Bytes are uncompressed body sizes, as the app returns them, so they run
    higher than the egress Fly bills after compressing; the ranking holds.
    """
    p("## Traffic by page type and client (last 7 days)")
    p("")
    # Databases from before the server-side tally have no traffic table.
    if not q(conn, "SELECT 1 FROM sqlite_master "
                   "WHERE type='table' AND name='traffic'"):
        p("This database has no `traffic` table: it predates the "
          "server-side tally.")
        p("")
        return
    # The tally is kept per day, so "7 days" is today and the six before.
    since = (now - timedelta(days=6)).strftime("%Y-%m-%d")
    total_req, total_bytes = q(conn,
        "SELECT COALESCE(SUM(requests), 0), COALESCE(SUM(bytes), 0) "
        "FROM traffic WHERE day >= ?", (since,))[0]
    if not total_req:
        p("No requests tallied in the last 7 days.")
        p("")
        return
    not_modified = q(conn,
        "SELECT COALESCE(SUM(requests), 0) FROM traffic "
        "WHERE day >= ? AND status = '304'", (since,))[0][0]
    p(f"- **{total_req:,}** requests, **{total_bytes / 1e6:,.1f} MB** of "
      f"uncompressed response bodies (billed egress is lower, after "
      f"compression)")
    p(f"- Answered 304 Not Modified: {not_modified:,} "
      f"({100 * not_modified / total_req:.0f}% of requests)")
    p("")
    for column, title in (("page", "Page type"), ("client", "Client")):
        rows = q(conn,
            f"SELECT {column}, SUM(requests) r, SUM(bytes) b FROM traffic "
            f"WHERE day >= ? GROUP BY {column}", (since,))
        for order, label in ((2, "bytes"), (1, "requests")):
            p(f"**{title} by {label}**")
            p("")
            p(f"| {title} | MB | Share of bytes | Requests | Share of requests |")
            p("|---|---:|---:|---:|---:|")
            for row in sorted(rows, key=lambda x: -x[order])[:12]:
                name, r, b = row
                p(f"| {name} | {b / 1e6:,.1f} | {100 * b / (total_bytes or 1):.0f}% "
                  f"| {r:,} | {100 * r / total_req:.0f}% |")
            p("")


def networks_section(conn, now, p):
    """How concentrated requests are by client network, last 7 days.

    A per-network rate limit only helps if a few networks send most of the
    requests; this shows whether they do, for all clients and for those that
    call themselves browsers.
    """
    p("## Requests by network (last 7 days)")
    p("")
    if not q(conn, "SELECT 1 FROM sqlite_master "
                   "WHERE type='table' AND name='networks'"):
        p("This database has no `networks` table: it predates the "
          "per-network tally.")
        p("")
        return
    since = (now - timedelta(days=6)).strftime("%Y-%m-%d")
    for label, where in (("All clients", ""),
                         ("Browsers", "AND client = 'browser'")):
        counts = [r for (r,) in q(conn,
            f"SELECT SUM(requests) r FROM networks WHERE day >= ? {where} "
            f"GROUP BY network ORDER BY r DESC", (since,))]
        total = sum(counts)
        if not total:
            p(f"- {label}: no requests")
            continue
        shares = ", ".join(
            f"busiest {n}: {100 * sum(counts[:n]) / total:.0f}%"
            for n in (10, 100) if len(counts) > n)
        p(f"- {label}: {total:,} requests from {len(counts):,} networks"
          + (f" ({shares})" if shares else ""))
    p("")
    rows = q(conn,
        "SELECT network, SUM(requests) r, SUM(bytes) b FROM networks "
        "WHERE day >= ? GROUP BY network ORDER BY r DESC LIMIT 15", (since,))
    if not rows:
        return
    total = q(conn, "SELECT SUM(requests) FROM networks WHERE day >= ?",
              (since,))[0][0]
    p("| Network | Requests | Share | MB | Clients |")
    p("|---|---:|---:|---:|---|")
    for network, r, b in rows:
        clients = q(conn,
            "SELECT client, SUM(requests) c FROM networks "
            "WHERE day >= ? AND network = ? GROUP BY client "
            "ORDER BY c DESC LIMIT 3", (since, network))
        names = ", ".join(f"{c} {n:,}" for c, n in clients)
        p(f"| {network} | {r:,} | {100 * r / total:.0f}% "
          f"| {b / 1e6:,.1f} | {names} |")
    p("")


def agents_report(db):
    """Who is requesting pages, busiest first, from the aggregated agents table."""
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            "SELECT ip, ua, region, hits, first_seen, last_seen "
            "FROM agents ORDER BY hits DESC LIMIT 40").fetchall()
    except sqlite3.OperationalError:
        return ("No `agents` table in this database. Set AGENT_LOG=1 on the app "
                "and re-pull once it has served some traffic.")
    if not rows:
        return "The `agents` table is empty."

    out = ["# Who is requesting pages", "",
           "| Hits | Region | IP | First seen | Last seen | User agent |",
           "|---:|---|---|---|---|---|"]
    for ip, ua, region, hits, first, last in rows:
        ua = (ua or "").replace("|", "\\|")[:110]
        out.append(f"| {hits:,} | {region or ''} | {ip} | {first[:16]} | {last[:16]} | `{ua}` |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", help="path to a local analytics.db")
    ap.add_argument("--pull", action="store_true",
                    help="fetch the live DB off the Fly volume first")
    ap.add_argument("-o", "--output", help="write report to this file (else stdout)")
    ap.add_argument("--agents", action="store_true",
                    help="report who is crawling (needs AGENT_LOG=1 in production)")
    args = ap.parse_args()

    if args.pull:
        db = args.db or os.path.join(tempfile.gettempdir(), "analytics_live.db")
        print(f"Pulling live DB -> {db}", file=sys.stderr)
        pull_live_db(db)
    elif args.db:
        db = args.db
    else:
        ap.error("give --db PATH or --pull")

    md = agents_report(db) if args.agents else report(db)
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(md + "\n")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(md)


if __name__ == "__main__":
    main()
