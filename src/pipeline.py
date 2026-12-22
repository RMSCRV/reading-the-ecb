"""Command line entry point.

Examples (run from the project folder)
--------------------------------------
python src/pipeline.py history                       # once: score all documents since 2015
python src/pipeline.py history --since 2026-01-01    # a shorter history, for a quick start
python src/pipeline.py update                        # score what is new and rebuild the dashboard
python src/pipeline.py web                           # the same update, from and to the files in data/history
python src/pipeline.py export                        # write the database to data/history
python src/pipeline.py text "Inflation is too high." # try the models on a sentence
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import requests

import config
import dashboard
import history
import ingest
import store
from models import Scorer

log = logging.getLogger("ecb")
SOURCE_ERRORS = (requests.RequestException, ET.ParseError, ValueError, KeyError)


def process(db, get_scorer, session, items: list) -> tuple[int, int]:
    """Score unseen documents and changed recent pages. Returns (scored, failed).

    `get_scorer` loads the models on first use, so a check with nothing new stays cheap.
    """
    known = {url: (rev, digest) for url, rev, digest in db.execute(
        "SELECT url, revision, text_hash FROM documents ORDER BY revision")}
    recent = datetime.now(timezone.utc) - timedelta(days=config.RECHECK_DAYS)
    members = db.execute("SELECT name, role, start, end FROM members").fetchall()
    done = failed = 0
    for item in items:
        if item.url in known and item.published_at < recent:
            continue
        try:
            html = ingest.get(item.url, session)
            for part, paragraphs in ingest.voices(item, html, members):
                sentences = ingest.split_sentences(paragraphs)
                if not sentences:
                    if part is item:
                        raise ingest.NoTextError("No sentences of usable length")
                    continue
                revision, old_digest = known.get(part.url, (0, None))
                digest = hashlib.sha256("\n".join(sentences).encode()).hexdigest()
                if digest != old_digest:
                    scorer = get_scorer()
                    store.save(db, part, revision + 1, digest, scorer.score(sentences), scorer.version)
                    done += 1
                    log.info("Scored %s: %s (%s, revision %d)", part.speaker, part.title, part.kind, revision + 1)
        except ingest.NoTextError as exc:
            log.warning("Skipped %s: %s", item.url, exc)
        except (requests.RequestException, ValueError) as exc:
            failed += 1                     # not stored, so the next run tries again
            log.error("Failed on %s: %s", item.url, exc)
        time.sleep(1)                       # be polite to the server
    log.info("%d scored, %d failed", done, failed)
    return done, failed


def find_new(db, session) -> tuple[list, int]:
    """Items from the feed plus the archive. Returns (items, number of failed sources).

    The feed holds only 15 mixed items, so speeches can drop off it between two runs.
    The archive covers that gap. If one source fails, the other is still used.
    """
    newest = db.execute("SELECT MAX(published_at) FROM documents").fetchone()[0]
    start = datetime.fromisoformat(newest) if newest else datetime.now(timezone.utc)
    since = start - timedelta(days=config.OVERLAP_DAYS)
    found, failed = {}, 0
    for name, read in (("archive", lambda: ingest.from_archive(session, since)),
                       ("feed", lambda: ingest.from_feed(session))):
        try:
            found.update({item.url: item for item in read()})
        except SOURCE_ERRORS as exc:
            failed += 1
            log.error("Could not read the ECB %s: %s", name, exc)
    return sorted(found.values(), key=lambda item: item.published_at), failed


def update_tables(db, session) -> int:
    """Refresh the interest rate and the board members. Returns the number of failures.

    If one cannot be read, the values stored earlier are still used.
    """
    failed = 0
    for name, read, save in (("interest rates", ingest.deposit_rates, store.save_rates),
                             ("board members", ingest.board_terms, store.save_members)):
        try:
            save(db, read(session))
        except SOURCE_ERRORS as exc:
            failed += 1
            log.error("Could not read the ECB %s: %s", name, exc)
    return failed


def run(since: datetime | None = None, web: bool = False) -> int:
    """One pass: tables, new documents, dashboard. With `since`, everything from that date is read.

    With `web`, the scores come from data/history instead of the database, and new ones are added
    there. After a failure nothing is saved, so the next run repeats the work.
    """
    config.DB_PATH.parent.mkdir(exist_ok=True)
    with closing(store.connect(":memory:" if web else config.DB_PATH)) as db, requests.Session() as session:
        session.headers["User-Agent"] = "ecb-stance/1.0"
        if web:
            history.read(db, config.HISTORY_PATH)
        failed = update_tables(db, session)     # first, because answers are matched to board members
        items, missed = (ingest.from_archive(session, since), 0) if since else find_new(db, session)
        store.save_board_news(db, [i for i in items if i.kind == "board"])
        failed += missed + process(db, lru_cache(maxsize=1)(Scorer), session, [i for i in items if i.kind != "board"])[1]
        # Rebuilt even without new text, so the page shows when it last checked.
        dashboard.build(db, config.DASHBOARD_PATH, ok=not failed)
        if web and not failed:
            history.write(db, config.HISTORY_PATH)
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("history").add_argument(
        "--since", default="2015-01-01", type=lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc))
    for name in ("update", "web", "export"):
        sub.add_parser(name)
    sub.add_parser("text").add_argument("sentences", nargs="+")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")    # Windows may default to one without letters like "č"
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)                  # our own messages only; libraries just warn
    if args.command == "text":
        print(Scorer().score(args.sentences).to_string(index=False))
        return 0
    if args.command == "export":
        with closing(store.connect(config.DB_PATH)) as db:
            history.write(db, config.HISTORY_PATH)
        return 0
    return run(getattr(args, "since", None), web=args.command == "web")


if __name__ == "__main__":
    sys.exit(main())
