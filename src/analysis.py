"""Summaries for the dashboard: topics, sources of tilt, speakers, and key sentences.

Everything is recalculated from the database at each update. Nothing is stored.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats

import config

NO_TOPIC = "No listed topic"


def sentences_of(db, df: pd.DataFrame) -> pd.DataFrame:
    """Sentences of the monetary policy documents in `df`, with document details."""
    s = pd.read_sql_query("SELECT document_id, sentence, stance, stance_prob, agent "
                          "FROM sentences", db)
    # Answers by other board members are often too short for a score, but their sentences count here.
    docs = df.loc[df["is_policy"] & (df["score"].notna() | (df["kind"] == "answers")),
                  ["id", "url", "speaker", "title", "published_at"]]
    return s.merge(docs, left_on="document_id", right_on="id").drop(columns="id")


def topic_matches(sentences: pd.Series) -> pd.DataFrame:
    """One True/False column per topic."""
    return pd.DataFrame({name: sentences.str.contains(pattern, case=False, regex=True)
                         for name, pattern in config.TOPICS.items()}, index=sentences.index)


def split_weights(matches: pd.DataFrame) -> pd.DataFrame:
    """Divide each sentence equally among its topics, so every row sums to 1.

    A sentence on energy and wages counts half for each. Without this, sentences with
    several topics would count more than once and contributions would not add up.
    """
    weights = matches.astype(float)
    weights[NO_TOPIC] = (~matches.any(axis=1)).astype(float)
    return weights.div(weights.sum(axis=1), axis=0)


def contributions(stance: pd.Series, weights: pd.DataFrame) -> pd.DataFrame:
    """How much each group adds to the overall score.

    hawkish + dovish = net, and the net values sum to (H - D) / all sentences.
    """
    n = max(len(stance), 1)
    hawkish = weights[stance == "hawkish"].sum() / n
    dovish = -weights[stance == "dovish"].sum() / n
    return pd.DataFrame({"hawkish": hawkish, "dovish": dovish, "net": hawkish + dovish})


def windows(frame: pd.DataFrame, now: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows from the recent window, and from the reference window just before it."""
    start = now - pd.Timedelta(days=config.RECENT_DAYS)
    before = start - pd.Timedelta(days=config.REFERENCE_DAYS)
    t = frame["published_at"]
    return frame[(t > start) & (t <= now)], frame[(t > before) & (t <= start)]


def topic_summary(s: pd.DataFrame) -> pd.DataFrame:
    """Per topic: share of sentences that mention it, and its contribution to the score."""
    matches = topic_matches(s["sentence"])
    out = contributions(s["stance"], split_weights(matches))
    out["share"] = matches.mean()
    return out


def agent_summary(s: pd.DataFrame) -> pd.DataFrame:
    """The same contributions, by the group a hawkish or dovish sentence concerns."""
    weights = pd.DataFrame({a: (s["agent"] == a).astype(float)
                            for a in config.AGENT_MODEL["labels"]}, index=s.index)
    return contributions(s["stance"], weights)


def topic_history(s: pd.DataFrame, now: pd.Timestamp, months: int, columns: int | None) -> tuple[pd.DataFrame, pd.Series]:
    """Share of sentences on each topic per period (rows are topics), and documents per period.

    Columns end with the period that contains `now`, so a new month adds a column by itself.
    """
    names = {1: "{0:%b %Y}", 3: "Q{1} {0.year}", 6: "H{1} {0.year}", 12: "{0.year}"}
    # Months since year 0, divided into blocks: with 3 months per block, January to March share one.
    block = (s["published_at"].dt.year * 12 + s["published_at"].dt.month - 1) // months
    last = (now.year * 12 + now.month - 1) // months
    first = block.min() if columns is None else max(last - columns + 1, block.min())
    shown = range(first, last + 1)
    shares = topic_matches(s["sentence"]).groupby(block).mean().reindex(shown)
    page = s["url"].str.split("#").str[0]               # answers by another person are on the same page
    documents = page.groupby(block).nunique().reindex(shown, fill_value=0)
    labels = []
    for n in shown:
        start = pd.Timestamp(n * months // 12, n * months % 12 + 1, 1)
        labels.append(names[months].format(start, (start.month - 1) // months + 1))
    shares.index = documents.index = labels
    return shares.T, documents


def rate_decisions(rates: pd.DataFrame, meetings: pd.DataFrame) -> pd.DataFrame:
    """Every policy meeting, with the deposit facility rate decided there.

    The ECB lists the day a rate takes effect, usually some days after the meeting. Each new
    rate is therefore assigned to the last meeting in the DECISION_DAYS before that day.
    """
    rows = {m.published_at: {"id": m.id, "url": m.url, "change": 0.0, "effective": pd.NaT}
            for m in meetings.itertuples()}
    new = rates.assign(change=rates["rate"].diff())
    new = new[(new["effective"] >= meetings["published_at"].min()) & (new["change"].abs() > 1e-9)]
    for r in new.itertuples():
        earliest = r.effective - pd.Timedelta(days=config.DECISION_DAYS)
        near = [t for t in meetings["published_at"] if earliest <= t <= r.effective]
        # Without a meeting nearby, the day it took effect is the best date available.
        row = rows.setdefault(max(near) if near else r.effective, {"id": None, "url": None})
        row.update(change=r.change, effective=r.effective)
    out = pd.DataFrame.from_dict(rows, orient="index").sort_index().rename_axis("date").reset_index()
    before = rates.loc[rates["effective"] < meetings["published_at"].min(), "rate"]
    out["rate"] = (before.iloc[-1] if len(before) else 0.0) + out["change"].cumsum()
    return out


def rate_link(decisions: pd.DataFrame, periods: pd.DataFrame, statements: pd.DataFrame) -> pd.DataFrame:
    """One row per meeting: the rate change, the average speech score before it, and that day's press conference."""
    out = decisions[["date", "change"]].merge(periods[["end", "mean"]], left_on="date", right_on="end")
    out = out.merge(statements[["published_at", "score"]], left_on="date", right_on="published_at")
    return out[["date", "change", "mean", "score"]].rename(columns={"mean": "speeches_before", "score": "statement"})


def rank_correlation(a: pd.Series, b: pd.Series) -> tuple[float, float, int]:
    """Spearman correlation, its p value, and the number of pairs."""
    known = a.notna() & b.notna()
    r, p = stats.spearmanr(a[known], b[known])
    return float(r), float(p), int(known.sum())


def board(members: pd.DataFrame, speeches: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Speakers in office now, then each former speaker, latest to leave first, with term and mean score.

    The dates come from the ECB's list, so a handover shows on the day it happens. A speaker
    who is not on the list yet counts as in office. Nobody inherits a predecessor's scores.
    """
    terms = members[members["start"] <= now].drop_duplicates("name", keep="last").set_index("name")
    names = [n for n in terms.index if terms.loc[n, "end"] + pd.Timedelta(days=1) > now]
    names += [n for n in speeches["speaker"].unique() if n not in names]
    out = terms.reindex(names)
    scores = speeches.groupby("speaker")["score"]
    out["speeches"] = scores.size().reindex(names).fillna(0).astype(int)
    out["mean"] = scores.mean().reindex(names)          # stays empty without speeches, never zero
    out["in_office"] = out["end"].isna() | (out["end"] + pd.Timedelta(days=1) > now)
    out["left"] = out["end"].where(~out["in_office"])
    return out.sort_values(["in_office", "left", "mean"], ascending=False, na_position="last")


def local_weights(t: np.ndarray, at: np.ndarray, w: np.ndarray) -> np.ndarray:
    """How much each speech counts in the curve at each date (one row per date).

    At every date a straight line is fitted to the speeches around it. Close speeches count most,
    by a bell curve with SMOOTH_DAYS as its standard deviation. Fitting a line rather than an
    average keeps a rise or fall at the first and last speech from being flattened.
    """
    d = (t[None, :] - at[:, None]) / config.SMOOTH_DAYS
    k = np.exp(-0.5 * d ** 2) * w
    s0, s1, s2 = k.sum(1), (k * d).sum(1), (k * d ** 2).sum(1)
    # A tiny ridge term turns the line into an average where all speeches fall on one day.
    s2 = s2 + 1e-6 * s0
    return k * (s2[:, None] - d * s1[:, None]) / (s0 * s2 - s1 ** 2)[:, None]


def smooth_curve(g: pd.DataFrame) -> tuple[list[dict], list[tuple]]:
    """Smooth curve through one speaker's scores: well supported pieces with a 95% band, and links.

    All speakers get the same window, so their curves can be compared. A piece ends at a gap of
    more than GAP_DAYS, or where fewer than MIN_NEARBY speeches support the curve. The links join
    the pieces, and the mean of any smaller group of speeches between them, as pairs of points
    (date, score). They show the direction only.
    """
    if len(g) < config.MIN_TREND:
        return [], []
    g = g.sort_values("published_at")
    first = g["published_at"].iloc[0]
    t = (g["published_at"] - first).dt.total_seconds().to_numpy() / 86400
    y, n = g["score"].to_numpy(float), g[["n_hawkish", "n_dovish", "n_neutral"]].sum(axis=1).to_numpy(float)
    # The score of a short speech is less precise, but length matters little beyond about 50 sentences.
    w = n / (n + config.LENGTH_HALF)
    fit = local_weights(t, t, w)
    free = len(y) - 2 * np.trace(fit) + (fit ** 2).sum()    # observations minus parameters used
    if free < 3:
        return [], []
    variance = (w * (y - fit @ y) ** 2).sum() / free
    pieces, groups = [], []
    for part in np.split(t, np.flatnonzero(np.diff(t) > config.GAP_DAYS) + 1):
        if len(part) < 2:                                   # one speech is no evidence of a direction
            continue
        found = len(pieces)
        at = np.linspace(part[0], part[-1], max(int((part[-1] - part[0]) / 10), 2))
        use = local_weights(t, at, w)
        near = np.exp(-0.5 * ((t[None, :] - at[:, None]) / config.SMOOTH_DAYS) ** 2)
        supported = near.sum(1) ** 2 / (near ** 2).sum(1) >= config.MIN_NEARBY
        half = stats.t.ppf(0.975, free) * np.sqrt(variance * (use ** 2 / w).sum(1))
        # Consecutive supported dates form one piece.
        for run in np.split(np.arange(len(at)), np.flatnonzero(np.diff(supported)) + 1):
            if supported[run[0]] and len(run) > 1:
                pieces.append({"when": first + pd.to_timedelta(at[run], unit="D"),
                               "line": (use @ y)[run], "half": half[run]})
        if len(pieces) == found:
            inside = (t >= part[0]) & (t <= part[-1])
            middle = (first + pd.Timedelta(days=part.mean()), np.average(y[inside], weights=w[inside]))
            groups.append((middle, middle))
    # Each stretch as (first point, last point); a link runs from the end of one to the start of the next.
    ends = sorted(groups + [((p["when"][0], p["line"][0]), (p["when"][-1], p["line"][-1])) for p in pieces])
    return pieces, [(a[1], b[0]) for a, b in zip(ends, ends[1:])] if pieces else []


def reading(docs: pd.DataFrame, now: pd.Timestamp) -> dict | None:
    """Average score of the last RECENT_DAYS, and its change from a month and a year earlier.

    One month holds too few speeches, so each change compares two averages of the same length.
    `noise` is twice the standard error of the change. The two windows of the monthly change
    share most documents, and only those that enter or leave add to its error.
    """
    def share(end: pd.Timestamp) -> np.ndarray:
        inside = ((docs["published_at"] > end - pd.Timedelta(days=config.RECENT_DAYS))
                  & (docs["published_at"] <= end)).to_numpy()
        return inside / inside.sum() if inside.sum() >= config.MIN_READING else np.full(len(docs), np.nan)
    score, current = docs["score"].to_numpy(float), share(now)
    if np.isnan(current).any():
        return None
    out = {"value": current @ score, "documents": int((current > 0).sum())}
    for key, back in (("month", pd.DateOffset(months=1)), ("year", pd.DateOffset(years=1))):
        before = share(now - back)
        used = (current > 0) | (before > 0)
        out[key] = {"date": now - back, "before": before @ score, "documents": int((before > 0).sum()),
                    "change": (current - before) @ score,
                    "noise": 2 * score[used].std(ddof=1) * np.sqrt(((current - before) ** 2).sum())}
    # The same average every week, for the chart below the numbers.
    weeks = max((now - docs["published_at"].min()).days - config.RECENT_DAYS, 0) // 7
    dates = [now - pd.Timedelta(days=7 * i) for i in range(weeks, -1, -1)]
    out["history"] = pd.Series([share(d) @ score for d in dates], index=pd.DatetimeIndex(dates))
    return out


def against_peers(speeches: pd.DataFrame, meetings: pd.Series) -> pd.Series:
    """How far each speaker is, on average, from the other speakers of the same periods.

    Speakers served in different years, so a comparison with the mean of all years would mostly
    show when somebody was in office. A period needs at least MIN_SPEAKERS speakers.
    """
    period = np.searchsorted(np.sort(meetings.to_numpy()), speeches["published_at"].to_numpy())
    means = speeches.groupby([period, "speaker"])["score"].agg(["mean", "size"]).reset_index()
    by_period = means.groupby(means.columns[0])["mean"]
    n = by_period.transform("size")
    others = (by_period.transform("sum") - means["mean"]) / (n - 1).where(n >= config.MIN_SPEAKERS)
    # Periods in which the speaker gave more speeches weigh more.
    gap = ((means["mean"] - others) * means["size"]).groupby(means["speaker"]).sum(min_count=1)
    return gap / means["size"].where(others.notna()).groupby(means["speaker"]).sum()


def key_sentences(s: pd.DataFrame, stance: str, n: int = 5) -> pd.DataFrame:
    """Policy sentences the model was most certain about. Several can come from one document.

    A sentence is skipped if it shares most of its words with one already chosen, because
    press conferences repeat standard phrases almost word for word. Sentences stored without
    their text (see history.py) are left out.
    """
    length = s["sentence"].str.len()
    found = s[(s["stance"] == stance) & length.between(60, 320) & ~s["sentence"].str.startswith("[")
              & s["sentence"].str.contains(config.POLICY_TERMS, case=False, regex=True)]
    found = found.sort_values("stance_prob", ascending=False, kind="stable")
    chosen, seen = [], []
    for row, sentence in found["sentence"].items():
        words = set(re.findall(r"\w+", sentence.lower()))
        if all(len(words & other) / len(words | other) < config.SAME_SENTENCE for other in seen):
            chosen.append(row)
            seen.append(words)
        if len(chosen) == n:
            break
    return found.loc[chosen]
