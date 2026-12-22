"""Find ECB speeches and policy statements, and turn each page into sentences."""
from __future__ import annotations

import json
import logging
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

import config

log = logging.getLogger("ecb")


@dataclass(frozen=True)
class Item:
    url: str
    kind: str               # "speech", "statement", "board", or for other people's parts "answers" or "guest"
    speaker: str
    title: str
    published_at: datetime  # always UTC


class NoTextError(ValueError):
    """The page exists but holds no speech text, for example only a video."""


def get(url: str, session: requests.Session, tries: int = 3) -> bytes:
    """Download a page, retrying temporary failures with growing waits."""
    for attempt in range(1, tries + 1):
        try:
            r = session.get(url, timeout=30)
            # 4xx means the request itself is wrong, so only 429 is worth retrying.
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r.content
            error: Exception = requests.HTTPError(f"HTTP {r.status_code} for {url}")
        except (requests.ConnectionError, requests.Timeout) as exc:
            error = exc
        if attempt < tries:
            time.sleep(2 ** attempt)
    raise error


def make_item(link: str, speakers: str, title: str, published: datetime) -> Item | None:
    """Build an Item, or return None if the link is not a speech, statement, or board announcement."""
    parts = urlparse(link)
    path = re.sub(r"/{2,}", "/", parts.path)            # feed links contain a double slash
    kind = next((k for prefix, k in config.KINDS.items() if path.startswith(prefix)), None)
    if path.startswith("/press/pr/") and re.search(config.BOARD_NEWS, title, re.IGNORECASE):
        kind = "board"
    if kind == "statement" and path.rsplit("/", 1)[-1].startswith("ecb.sp"):
        kind = "speech"                                 # the 2021 strategy review was not a policy meeting
    if kind is None or parts.netloc not in ("", config.HOST) or not path.endswith(".en.html"):
        return None                                     # PDFs are slides, not speech text
    # Statements list the president first. Answers by others are separated in `voices`.
    # One spelling per accent, so that a name always matches the list of board members.
    local = published.astimezone(ZoneInfo("Europe/Berlin"))
    if local.hour == local.minute == 0:                 # older entries give only the day; noon keeps it in UTC
        published = local.replace(hour=12)
    speaker = unicodedata.normalize("NFC", re.split(r"[,|]", speakers)[0].strip()) or "unknown"
    return Item(f"https://{config.HOST}{path}", kind, speaker, " ".join(title.split()),
                published.astimezone(timezone.utc))


def from_feed(session: requests.Session) -> list[Item]:
    """Latest speeches and statements from the official RSS feed, which holds about 15 mixed entries."""
    items = []
    for node in ET.fromstring(get(config.FEED_URL, session)).iter("item"):
        link, title = (node.findtext("link") or "").strip(), (node.findtext("title") or "").strip()
        try:
            published = parsedate_to_datetime((node.findtext("pubDate") or "").strip())
        except (TypeError, ValueError):
            log.warning("Skipped a feed item with no valid date: %s", link or title)
            continue
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        speakers, _, rest = title.partition(":")        # "Name: Title"
        item = make_item(link, speakers if rest else "", rest or title, published)
        if item:
            items.append(item)
    return items


def from_archive(session: requests.Session, since: datetime) -> list[Item]:
    """Speeches and statements since a date, oldest first.

    This is the database behind the ECB's publications page. It is not a documented
    interface, so updates use it only next to the RSS feed.
    """
    version = json.loads(get(f"{config.ARCHIVE_URL}/versions.json", session))[0]
    base = f"{config.ARCHIVE_URL}/{version['version']}/{version['hash']}"
    meta = json.loads(get(f"{base}/metadata.json", session))
    header, size, group = meta["header"], meta["chunk_size"], meta["chunk_group_size"]
    items = {}
    for n in range(-(-meta["total_records"] // size)):  # ceiling division
        flat = json.loads(get(f"{base}/data/{n // group}/chunk_{n}.json", session))
        # Each chunk is one flat list, with len(header) values per record, newest record first.
        rows = [dict(zip(header, flat[i:i + len(header)])) for i in range(0, len(flat), len(header))]
        for row in rows:
            published = datetime.fromtimestamp(row["pub_timestamp"], timezone.utc)
            title = (row["publicationProperties"] or {}).get("Title") or ""
            for link in row["documentTypes"] or []:
                item = make_item(link, row["boardmember"] or "", title, published)
                if item and published >= since:
                    items[item.url] = item
        if not rows or datetime.fromtimestamp(rows[-1]["pub_timestamp"], timezone.utc) < since:
            break
    return sorted(items.values(), key=lambda i: i.published_at)


def extract_paragraphs(html: bytes, identify=lambda label: None) -> list[tuple[str | None, str]]:
    """The spoken text as (speaker, paragraph), without headings, footnotes, and journalists' questions.

    Answers are kept. The ECB writes a name such as "De Guindos:" only where the speaker changes.
    `identify` turns that label into a name. The name holds until the next label or question,
    and None stands for the main speaker of the page.
    """
    sections = BeautifulSoup(html, "html.parser").select("main .section")
    # Some pages start with a section of names only, so take the first one with text.
    body = next((s for s in sections if s.find(["p", "li"])), None)
    if sections and body is None:
        raise NoTextError("The page contains only a heading")
    if body is None:
        raise ValueError("No 'main .section' element; the ECB page layout may have changed")
    for link in body.select("a[href^='#']"):
        if re.fullmatch(r"[\[\]\s\d]*", link.get_text()):
            link.decompose()                            # footnote marker
    paragraphs, speaker, question = [], None, False
    # Speaking points are published as bullets. They are read only where they are the main text.
    size = {tag: sum(len(e.get_text()) for e in body.find_all(tag)) for tag in ("p", "li")}
    for p in body.find_all(["p", "li"] if size["li"] > size["p"] else "p"):
        if p.get("class") or p.find_parent(class_=re.compile("footnote")):
            continue                                    # date line or footnote
        # Only the element's own text, so that a list inside a list is not read twice.
        text = " ".join(" ".join(s for s in p.find_all(string=True) if s.find_parent(["p", "li"]) is p).split())
        # The ECB prints journalists' questions fully in bold.
        bold = " ".join(" ".join(b.get_text(" ").split()) for b in p.find_all(["strong", "b"]))
        if not text:
            continue
        if len(bold) >= 0.9 * len(text):
            speaker, question = None, False             # after a question, the main speaker answers
            continue
        label = re.match(r"([A-Zd][\w.-]*(?: [\w.-]+){0,4}) ?: (?=\S)", text)
        name = identify(label[1]) if label else None
        if name:
            question = False
            speaker, text = name, text[label.end():]
        elif re.match(r"questions?:", text, re.IGNORECASE):
            question = True                             # not in bold, so it lasts until an answer is labeled
        if question:
            continue
        paragraphs.append((speaker, re.sub(r"\[\s*\]", "", text)))
    if not paragraphs:
        raise NoTextError("The page contains no speech paragraphs")
    return paragraphs


def voices(item: Item, html: bytes, members) -> list[tuple[Item, list[str]]]:
    """Divide a page among the people who speak on it, as (item, paragraphs), main speaker first.

    `members` are the terms of office, as (name, role, first day, last day). At a press conference,
    another board member's answers get the kind "answers". Anyone not on the Executive Board
    that day, such as a national governor, gets the kind "guest".
    """
    day = item.published_at.date().isoformat()
    roles = {name: role for name, role, start, end in members if start <= day <= end}

    def identify(label: str) -> str | None:
        title, name = re.fullmatch(r"(Vice-President|President|Governor)?\s*(.*)", label).groups()
        if title != "Governor":
            for member, role in roles.items():
                if f" {member}".casefold().endswith(f" {name}".casefold()) if name else role == title:
                    return member
            if title == "President":
                return item.speaker
        # Two or more capitalized words can also start an ordinary sentence of a speech.
        full_name = item.kind == "statement" and re.fullmatch(r"(?!(?:On|In|The|My|About|As) )[A-Z][\w.-]*(?: [A-Z][\w.-]*)+", name)
        return label if title or full_name or label in config.GUESTS else None

    parts = {item.speaker: []}
    for speaker, text in extract_paragraphs(html, identify):
        parts.setdefault(speaker or item.speaker, []).append(text)
    out = [(item, parts.pop(item.speaker))]
    for name, texts in parts.items():
        kind = "guest" if name not in roles else "answers" if item.kind == "statement" else item.kind
        # The part after "#" keeps the address unique; it still opens the same page.
        out.append((replace(item, url=f"{item.url}#{'-'.join(name.lower().split())}", kind=kind, speaker=name), texts))
    return out


def deposit_rates(session) -> list[tuple[str, float]]:
    """The deposit facility rate, as (date it took effect, percent), from the ECB's table."""
    soup = BeautifulSoup(get(config.RATES_URL, session), "html.parser")
    table = soup.find("table")
    heads = [th.get_text(" ", strip=True) for th in table.find_all("th")[:2]] if table else []
    if len(heads) < 2 or "effect" not in heads[0] or heads[1] != "Deposit facility":
        raise ValueError("The ECB interest rate table has a new layout")
    for mark in table.find_all("sup"):
        mark.decompose()                    # footnote numbers
    found, year = [], ""
    for tr in table.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(cells) < 3:
            continue
        year = cells[0] or year             # the table gives a year only once in older rows
        if cells[2] in ("", "-"):
            continue
        day_number, month = cells[1].split()[:2]
        when = datetime.strptime(f"{year} {month[:3]} {day_number}", "%Y %b %d")
        found.append((when.date().isoformat(), float(cells[2].replace("\u2212", "-"))))
    if not found:
        raise ValueError("The ECB interest rate table is empty")
    return sorted(found)


def board_terms(session) -> list[tuple[str, str, str, str]]:
    """Executive Board members, past and present, as (name, role, first day, last day)."""
    table = BeautifulSoup(get(config.BOARD_URL, session), "html.parser").find("table")
    rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            for tr in table.find_all("tr")] if table else []
    if not rows or rows[0] != ["Name", "Position", "Start date", "End date"]:
        raise ValueError("The ECB table of board members has a new layout")

    def iso(text: str) -> str:
        return datetime.strptime(text, "%d/%m/%Y").date().isoformat()
    return [(unicodedata.normalize("NFC", name), role, iso(first), iso(last))
            for name, role, first, last in rows[1:]]


def split_sentences(paragraphs: list[str]) -> list[str]:
    """Split with NLTK Punkt, the tokenizer Pfeifer and Marohl (2023) used."""
    import nltk
    # Keep the data inside the Python environment. The default folder on Windows (AppData)
    # can differ between programs, so the daily task might not find it there.
    folder = str(Path(sys.prefix) / "nltk_data")
    if folder in nltk.data.path:
        nltk.data.path.remove(folder)
    nltk.data.path.insert(0, folder)
    try:
        nltk.data.find("tokenizers/punkt_tab/english/", paths=[folder])
    except LookupError:
        if not nltk.download("punkt_tab", download_dir=folder, quiet=True):
            raise RuntimeError("Could not download the NLTK 'punkt_tab' data")
    sentences = [s.strip() for p in paragraphs for s in nltk.sent_tokenize(p)]
    return [s for s in sentences if len(s) >= config.MIN_CHARS]
