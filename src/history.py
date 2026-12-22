"""The scores as small text files, so that the website can be updated without the database.

`data/history` holds one file per year, with one line per document. Speeches are not republished:
a sentence keeps its text only if the page quotes it. Any other sentence is replaced by the topic
terms found in it, in square brackets, which is all that the topic table needs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

import analysis
import config
import dashboard

COLUMNS = ("url", "revision", "kind", "speaker", "title", "published_at", "processed_at", "text_hash",
           "model_version", "n_hawkish", "n_dovish", "n_neutral", "policy_share", "score")
TABLES = ("rates", "members", "board_news")


def topic_terms(sentence: str) -> str:
    """For example "[inflation; energy]"."""
    found = [m[0] for pattern in config.TOPICS.values() for m in re.finditer(pattern, sentence, re.IGNORECASE)]
    return f"[{'; '.join(dict.fromkeys(found))}]"


def quoted(s: pd.DataFrame, published_at: str) -> set:
    """Rows of one document that the page can quote: in its list, and among the recent key sentences."""
    rows = set(dashboard.clearest(s).index)
    if pd.Timestamp.now("UTC") - pd.Timestamp(published_at) <= pd.Timedelta(days=config.RECENT_DAYS):
        for stance in ("hawkish", "dovish"):
            rows |= set(analysis.key_sentences(s, stance).index)
    return rows


def write(db, folder: Path) -> None:
    """Add the documents that are not in the files yet. Existing lines are never changed."""
    folder.mkdir(parents=True, exist_ok=True)
    known = {(d["url"], d["revision"]) for path in folder.glob("*.jsonl") for d in read_lines(path)}
    for doc_id, *values in db.execute(f"SELECT id, {', '.join(COLUMNS)} FROM documents ORDER BY id").fetchall():
        doc = dict(zip(COLUMNS, values))
        if (doc["url"], doc["revision"]) in known:
            continue
        s = pd.read_sql_query("SELECT document_id, sentence, stance, stance_prob, agent FROM sentences "
                              "WHERE document_id = ? ORDER BY position", db, params=(doc_id,))
        keep = quoted(s, doc["published_at"]) if doc["kind"] != "guest" else set()
        s["agent"] = s["agent"].astype(object).where(s["agent"].notna(), None)      # NaN is not valid JSON
        doc["sentences"] = [[r.sentence, r.stance, r.stance_prob, r.agent] if r.Index in keep
                            else [topic_terms(r.sentence), r.stance, None, r.agent] for r in s.itertuples()]
        with open(folder / f"{doc['published_at'][:4]}.jsonl", "a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(doc, ensure_ascii=False, allow_nan=False) + "\n")
    tables = {name: sorted(db.execute(f"SELECT * FROM {name}").fetchall(), key=str) for name in TABLES}
    (folder / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8", newline="\n")


def read_lines(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def read(db, folder: Path) -> None:
    """Fill an empty database from the files."""
    paths = sorted(folder.glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No history in {folder}. Create it with: python src/pipeline.py export")
    with db:
        for doc in (d for path in paths for d in read_lines(path)):
            doc_id = db.execute(f"INSERT INTO documents ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                                [doc[c] for c in COLUMNS]).lastrowid
            db.executemany("INSERT INTO sentences VALUES (?,?,?,?,?,?)",
                           [(doc_id, i, *row) for i, row in enumerate(doc["sentences"])])
        tables = json.loads((folder / "tables.json").read_text(encoding="utf-8"))
        for name in TABLES:
            for row in tables[name]:
                db.execute(f"INSERT INTO {name} VALUES ({', '.join('?' * len(row))})", row)
