"""Scores, comparisons over time, and the SQLite database.

Document rows are only added, never changed. If the ECB edits a page, the new text is stored as
a new revision, so the database keeps what was known at each moment.
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone

import pandas as pd

import config

log = logging.getLogger("ecb")

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, url TEXT NOT NULL, revision INTEGER NOT NULL, kind TEXT NOT NULL,
    speaker TEXT NOT NULL, title TEXT, published_at TEXT NOT NULL, processed_at TEXT NOT NULL,
    text_hash TEXT NOT NULL, model_version TEXT NOT NULL,
    n_hawkish INTEGER, n_dovish INTEGER, n_neutral INTEGER,
    policy_share REAL, score REAL, UNIQUE (url, revision));
CREATE TABLE IF NOT EXISTS sentences (
    document_id INTEGER NOT NULL REFERENCES documents(id), position INTEGER NOT NULL,
    sentence TEXT, stance TEXT, stance_prob REAL, agent TEXT,
    PRIMARY KEY (document_id, position));
CREATE TABLE IF NOT EXISTS rates (effective TEXT PRIMARY KEY, rate REAL NOT NULL);
CREATE TABLE IF NOT EXISTS members (
    name TEXT, role TEXT NOT NULL, start TEXT, end TEXT NOT NULL, PRIMARY KEY (name, start));
CREATE TABLE IF NOT EXISTS board_news (url TEXT PRIMARY KEY, title TEXT NOT NULL, date TEXT NOT NULL);
"""


def connect(path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def net_stance(scored: pd.DataFrame) -> tuple[dict, float | None]:
    """Counts per class, and (hawkish - dovish) / all sentences."""
    found = scored["stance"].value_counts()
    n = {k: int(found.get(k, 0)) for k in ("hawkish", "dovish", "neutral")}
    if len(scored) < config.MIN_SENTENCES:
        return n, None
    return n, (n["hawkish"] - n["dovish"]) / len(scored)


def policy_share(sentences: pd.Series) -> float:
    """Share of sentences that use a monetary policy term."""
    return float(sentences.str.contains(config.POLICY_TERMS, case=False, regex=True).mean())


def save(db, item, revision: int, digest: str, scored: pd.DataFrame, version: str) -> None:
    n, score = net_stance(scored)
    with db:                                            # rolls back if any insert fails
        doc = db.execute(
            "INSERT INTO documents (url, revision, kind, speaker, title, published_at, processed_at, text_hash, "
            "model_version, n_hawkish, n_dovish, n_neutral, policy_share, score) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (item.url, revision, item.kind, item.speaker, item.title,
             item.published_at.isoformat(), datetime.now(timezone.utc).isoformat(), digest,
             version, n["hawkish"], n["dovish"], n["neutral"],
             policy_share(scored["sentence"]), score)).lastrowid
        db.executemany("INSERT INTO sentences VALUES (?,?,?,?,?,?)", [
            (doc, i, *row) for i, row in enumerate(
                scored[["sentence", "stance", "stance_prob", "agent"]]
                .itertuples(index=False, name=None))])


def save_rates(db, rates: list[tuple[str, float]]) -> None:
    """Store the official rate table. A correction by the ECB replaces the old value."""
    with db:
        db.executemany("INSERT OR REPLACE INTO rates VALUES (?, ?)", rates)


def load_rates(db) -> pd.DataFrame:
    """Rate levels with the date they took effect, oldest first."""
    df = pd.read_sql_query("SELECT effective, rate FROM rates ORDER BY effective", db)
    df["effective"] = pd.to_datetime(df["effective"], utc=True)
    return df


def save_members(db, members: list[tuple[str, str, str, str]]) -> None:
    """Store the official terms of office. A changed end date replaces the old one.

    Changes are written to the log. Nobody is removed if the ECB drops an old entry.
    """
    old = {(name, start): end for name, start, end in db.execute("SELECT name, start, end FROM members")}
    for name, role, start, end in members if old else []:       # the first download is not a change
        if (name, start) not in old:
            log.info("Board change: %s, %s, from %s to %s", name, role, start, end)
        elif old[name, start] != end:
            log.info("Board change: the term of %s now ends on %s, not %s", name, end, old[name, start])
    with db:
        db.executemany("INSERT OR REPLACE INTO members VALUES (?, ?, ?, ?)", members)


def save_board_news(db, items: list) -> None:
    """Store ECB press releases on board changes, and write each new one to the log once."""
    with db:
        for item in items:
            row = (item.url, item.title, item.published_at.date().isoformat())
            if db.execute("INSERT OR IGNORE INTO board_news VALUES (?, ?, ?)", row).rowcount:
                log.info("Board news: %s (%s)", item.title, item.url)


def load_members(db) -> pd.DataFrame:
    """Terms of office, oldest first."""
    df = pd.read_sql_query("SELECT * FROM members ORDER BY start, name", db)
    for column in ("start", "end"):
        df[column] = pd.to_datetime(df[column], utc=True)
    return df


def load(db) -> pd.DataFrame:
    """Latest revision of every document, oldest first, with the speaker comparison."""
    df = pd.read_sql_query(
        "SELECT * FROM documents d WHERE revision = "
        "(SELECT MAX(revision) FROM documents WHERE url = d.url) ORDER BY published_at, id", db)
    df["published_at"] = pd.to_datetime(df["published_at"], format="ISO8601", utc=True)
    df["score"] = pd.to_numeric(df["score"])
    df = df[df["kind"] != "guest"].reset_index(drop=True)      # stored, but not part of the comparison
    df["is_policy"] = df["kind"].isin(["statement", "answers"]) | (df["policy_share"] >= config.MIN_POLICY_SHARE)
    return add_history(df)


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Compare each document with the same speaker's earlier ones of the same kind.

    shift(1) removes the current document, so no value uses itself or the future.
    """
    df = df.copy()
    df[["past_mean", "past_n", "z"]] = float("nan")
    used = df[df["is_policy"] & df["score"].notna()]
    for _, g in used.groupby(["speaker", "kind"]):
        past = g["score"].shift(1).expanding(min_periods=config.MIN_HISTORY)
        mean, sd = past.mean(), past.std()
        df.loc[g.index, "past_n"] = range(len(g))
        df.loc[g.index, "past_mean"] = mean
        df.loc[g.index, "z"] = (g["score"] - mean) / sd.where(sd > 0)
    return df


def disagreement(df: pd.DataFrame) -> pd.DataFrame:
    """Interquartile range of speakers' mean scores between two policy meetings.

    Averaging within a speaker first stops frequent speakers from dominating.
    Statement dates mark the meetings; the last row is the period still open.
    """
    meetings = df.loc[df["kind"] == "statement", "published_at"].sort_values().tolist()
    speeches = df[(df["kind"] == "speech") & df["is_policy"] & df["score"].notna()]
    rows = []
    for start, end in zip(meetings, meetings[1:] + [None]):
        inside = speeches["published_at"] > start
        if end is not None:
            inside &= speeches["published_at"] < end
        means = speeches[inside].groupby("speaker")["score"].mean()
        enough = len(means) >= config.MIN_SPEAKERS
        rows.append({"start": start, "end": end, "speakers": len(means),
                     "mean": means.mean() if len(means) else float("nan"),
                     "iqr": means.quantile(.75) - means.quantile(.25) if enough else float("nan")})
    out = pd.DataFrame(rows, columns=["start", "end", "speakers", "mean", "iqr"])
    out["end"] = pd.to_datetime(out["end"], utc=True)   # still a date column if only the open period exists
    return out
