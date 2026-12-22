"""Write the dashboard: one HTML file that needs no server and no internet."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import pandas as pd

import analysis
import config
import store

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
SHOWN_SENTENCES = 5     # per stance, for each document in the list
SHOWN_PERIODS = 8       # columns in the speaker table
WIDTH = 960             # all charts are this wide, in pixels


# ---------------------------------------------------------------- Formatting
def signed(x: float, digits: int = 2) -> str:
    """Format a number with its sign, and avoid '-0.00'."""
    return "" if pd.isna(x) else f"{round(x, digits) + 0:+.{digits}f}".replace("-", "\u2212")


def day(t) -> str:
    return f"{t.day} {t:%b %Y}"


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def tint(v: float) -> str:
    """Red above zero and blue below, fading to white at zero."""
    r, g, b = (196, 78, 70) if v > 0 else (58, 118, 175)
    return f"rgba({r},{g},{b},{min(abs(v) / 0.3, 1) * 0.6:.2f})"


# ---------------------------------------------------------------- Chart parts
def limits(values: pd.Series, step: float) -> tuple[float, float]:
    """Round the data range outward to whole steps, always including zero."""
    lo = math.floor(min(values.min(), 0) / step + 1e-9)
    hi = math.ceil(max(values.max(), 0) / step - 1e-9)
    return lo * step, max(hi, 1) * step


def scale(lo, hi, start: float, end: float):
    """Map lo..hi to pixels start..end. Works for numbers and for dates."""
    return lambda v: start + (v - lo) / (hi - lo) * (end - start)


def ticks(lo: float, hi: float, step: float) -> list[float]:
    return [lo + i * step for i in range(round((hi - lo) / step) + 1)]


def label(v: float) -> str:
    return f"{round(v, 2) + 0:.1f}".replace("-", "\u2212")


def text(x, y, content, anchor="start", cls="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}">{escape(str(content))}</text>'


def line(x1, y1, x2, y2, cls) -> str:
    return f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'


def svg(height: float, name: str, content: str) -> str:
    return (f'<div class="scroll"><svg viewBox="0 0 {WIDTH} {height:.0f}" role="group" '
            f'aria-label="{escape(name)}">{content}</svg></div>')


def dot(doc, x: float, y: float, cls: str) -> str:
    """A document mark. The page script shows its details; a click opens the ECB page."""
    shape = (f'<rect class="{cls}" x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8"/>'
             if doc.kind == "statement" else f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="4"/>')
    return (f'<a href="{escape(doc.url)}" target="_blank" rel="noopener" data-doc="{doc.id}" '
            f'aria-label="{escape(f"{doc.speaker}, {day(doc.published_at)}, {signed(doc.score)}")}">'
            f"{shape}</a>")


def side(score: float, average: float) -> str:
    return "hawk" if score > average else "dove"


def years(x, t0, t1, y: float, top: float) -> str:
    out = ""
    for year in range(t0.year, t1.year + 1):
        start = pd.Timestamp(year, 1, 1, tz="UTC")
        if start >= t0:
            out += line(x(start), top, x(start), y - 14, "grid") + text(x(start) + 4, y, year)
    return out


# ---------------------------------------------------------------- Charts
def evolution_chart(docs: pd.DataFrame, periods: pd.DataFrame, average: float) -> str:
    """Every document as a mark, with the average between two meetings as a line."""
    height, left, right, top, bottom = 330, 44, WIDTH - 110, 12, 300
    lo, hi = limits(docs["score"], 0.2)
    t0 = pd.Timestamp(docs["published_at"].min().year, 1, 1, tz="UTC")
    t1 = docs["published_at"].max()
    x, y = scale(t0, t1, left, right), scale(lo, hi, bottom, top)
    out = "".join(line(left, y(v), right, y(v), "grid") + text(left - 8, y(v) + 4, label(v), "end")
                  for v in ticks(lo, hi, 0.2))
    out += years(x, t0, t1, height - 8, top)
    out += line(left, y(average), right, y(average), "average")
    known = periods.dropna(subset=["mean"])
    points = []
    for p in known.itertuples():
        end = t1 if pd.isna(p.end) else p.end
        points.append((x(p.start + (end - p.start) / 2), y(p.mean)))
    out += '<polyline class="line" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in points) + '"/>'
    out += "".join(dot(d, x(d.published_at), y(d.score), side(d.score, average))
                   for d in docs.itertuples())
    out += text(right + 8, y(average) + 4, "Overall average", cls="name")
    return svg(height, "Score of every document over time", out)


def rate_text(d, now) -> str:
    if d.change:
        verb = "raised" if d.change > 0 else "cut"
        return (f"{day(d.date)}: {verb} by {abs(d.change):.2f} points to {d.rate:.2f}%, "
                f"in effect from {day(d.effective)}")
    # The ECB table may lag the meeting, so a very recent meeting is worded with care.
    recent = now - d.date < pd.Timedelta(days=config.DECISION_DAYS)
    return f"{day(d.date)}: {'no change listed so far' if recent else 'no change'}, {d.rate:.2f}%".replace("-", "\u2212")


def rate_chart(decisions: pd.DataFrame, periods: pd.DataFrame, now) -> str:
    """The rate as steps, above the average score of the speeches before each meeting.

    Two panels share the time axis. One panel with two scales could make the lines look
    more closely related than they are.
    """
    left, right = 110, WIDTH - 110
    t0 = pd.Timestamp(decisions["date"].min().year, 1, 1, tz="UTC")
    x = scale(t0, now, left, right)
    start = decisions["rate"].iloc[0] - decisions["change"].iloc[0]     # level before the first meeting
    lo, hi = limits(pd.concat([decisions["rate"], pd.Series([start])]), 1)
    y = scale(lo, hi, 210, 30)
    out = text(0, 14, "Deposit facility rate, percent", cls="name")
    out += "".join(line(left, y(v), right, y(v), "grid") + text(left - 8, y(v) + 4, label(v), "end")
                   for v in ticks(lo, hi, 1))
    known = periods.dropna(subset=["mean"])
    a, b = limits(known["mean"], 0.1) if len(known) else (0, 0.1)
    z = scale(a, b, 380, 260)
    out += text(0, 244, "Sentiment: average score of speeches since the previous meeting", cls="name")
    out += "".join(line(left, z(v), right, z(v), "zero" if abs(v) < 1e-9 else "grid")
                   + text(left - 8, z(v) + 4, label(v), "end") for v in ticks(a, b, 0.1))
    out += text(0, z(0) - 6, "\u2191 hawkish", cls="name") + text(0, z(0) + 16, "\u2193 dovish", cls="name")
    out += "".join(text(x(pd.Timestamp(year, 1, 1, tz="UTC")), 402, year) for year in range(t0.year, now.year + 1))
    # The rate: flat between decisions, with a jump at each one.
    path = [(left, y(start))]
    for d in decisions[decisions["change"] != 0].itertuples():
        path += [(x(d.date), path[-1][1]), (x(d.date), y(d.rate))]
    path.append((right, path[-1][1]))
    out += '<polyline class="line" points="' + " ".join(f"{p:.1f},{q:.1f}" for p, q in path) + '"/>'
    out += text(right + 8, path[-1][1] + 4, f"{decisions['rate'].iloc[-1]:.2f}%", cls="name")
    # The average: placed at the meeting that ends the period, so it uses earlier speeches only.
    points = [(x(now if pd.isna(p.end) else p.end), z(p.mean), p) for p in known.itertuples()]
    if points:
        out += '<polyline class="line sentiment" points="' + " ".join(f"{p:.1f},{q:.1f}" for p, q, _ in points) + '"/>'
        out += text(right + 8, points[-1][1] + 4, signed(points[-1][2].mean), cls="name")
    # Invisible areas along both lines show the details.
    ends = decisions["date"].tolist()[1:] + [now]
    for d, end in zip(decisions.itertuples(), ends):
        tip = escape(rate_text(d, now))
        area = (f'<rect class="hit" x="{x(d.date):.1f}" y="{y(d.rate) - 12:.1f}" '
                f'width="{max(x(end) - x(d.date), 1):.1f}" height="24"/>')
        out += (f'<a href="{escape(d.url)}" target="_blank" rel="noopener" data-doc="{d.id}" data-tip="{tip}" '
                f'aria-label="{tip}">{area}</a>' if d.url else f'<g data-tip="{tip}">{area}</g>')
    for i, (px, py, p) in enumerate(points):
        tip = (f"{day(p.start)} to {'today' if pd.isna(p.end) else day(p.end)}: average {signed(p.mean)}, "
               f"{plural(p.speakers, 'speaker')}")
        # Each area reaches halfway to the neighboring points.
        from_x = (points[i - 1][0] + px) / 2 if i else px - 8
        to_x = (points[i + 1][0] + px) / 2 if i + 1 < len(points) else px + 8
        out += (f'<g data-tip="{escape(tip)}"><rect class="hit" x="{from_x:.1f}" y="{py - 14:.1f}" '
                f'width="{to_x - from_x:.1f}" height="28"/></g>')
    return svg(410, "Deposit facility rate and average speech score", out)


def spread_chart(speeches: pd.DataFrame, board: pd.DataFrame, peers: pd.Series, average: float, now) -> str:
    """One row per speaker: every speech, the mean of all of them, and the mean of the latest ones.

    Members in office and former members get one chart each, on the same scale.
    """
    top, left, right = 40, 190, WIDTH - 210
    lo, hi = limits(speeches["score"], 0.2)
    x = scale(lo, hi, left, right)
    recent = now - pd.Timedelta(days=365)

    def chart(group: pd.DataFrame, name_of_chart: str) -> str:
        rows, y = "", top
        for name, r in group.iterrows():
            middle = y + 17
            rows += text(0, middle + 4, name, cls="name") + text(left - 14, middle + 4, r["speeches"], "end")
            rows += "".join(dot(d, x(d.score), middle, "now" if d.published_at > recent else "old")
                            for d in speeches[speeches["speaker"] == name].itertuples())
            if r["speeches"] >= config.LAST_SPEECHES:
                latest = speeches.loc[speeches["speaker"] == name, "score"].tail(config.LAST_SPEECHES).mean()
                rows += line(x(r["mean"]), middle - 12, x(r["mean"]), middle + 12, "mean")
                rows += line(x(latest), middle - 12, x(latest), middle + 12, "latest")
                for at, value in ((60, r["mean"]), (140, peers.get(name, float("nan"))), (WIDTH - right, latest)):
                    rows += text(right + at, middle + 4, signed(value) or "\u2013", "end", "name")
            else:
                rows += text(WIDTH, middle + 4, "too few speeches" if r["speeches"] else "no speeches yet", "end")
            y += 34
        out = "".join(line(x(v), top, x(v), y, "grid") + text(x(v), y + 18, label(v), "middle")
                      for v in ticks(lo, hi, 0.2))
        out += line(x(average), top, x(average), y, "average")
        out += text(x(average), top - 8, f"All speakers {signed(average)}", "middle", "name")
        for at, heading in ((60, "Mean"), (140, "Vs peers"), (WIDTH - right, f"Last {config.LAST_SPEECHES}")):
            out += text(right + at, top - 8, heading, "end", "name")
        out += text(left - 14, top - 8, "Speeches", "end")
        return svg(y + 26, name_of_chart, out + rows)
    former = board[~board["in_office"] & (board["speeches"] > 0)]
    out = chart(board[board["in_office"]], "Spread of speech scores, members in office")
    if len(former):
        out += (f'<div class="controls"><label><input type="checkbox" id="showformer"> Show former members ({len(former)})</label></div>'
                f'<div id="former" hidden>{chart(former, "Spread of speech scores, former members")}</div>')
    return out


def speaker_options(board: pd.DataFrame, chosen: str = "") -> str:
    """Speakers for a selection list: members in office, then former members by name and term."""
    groups = ""
    for heading, group in (("In office", board[board["in_office"]]), ("Former members", board[~board["in_office"]])):
        options = ""
        for name, r in group.iterrows():
            term = "" if r["in_office"] else f" ({r['start'].year}\u2013{r['end'].year})"
            options += (f'<option value="{escape(name)}"{" selected" if name == chosen else ""}>'
                        f"{escape(name)}{term}</option>")
        if options:
            groups += f'<optgroup label="{heading}">{options}</optgroup>'
    return groups


def board_news(db, now) -> str:
    """One line on the latest ECB press release about a board change, or nothing once it is old."""
    row = db.execute("SELECT url, title, date FROM board_news ORDER BY date DESC LIMIT 1").fetchone()
    if row is None or now - pd.Timestamp(row[2], tz="UTC") > pd.Timedelta(days=config.NEWS_DAYS):
        return ""
    url, title, date = escape(row[0]), escape(row[1]), pd.Timestamp(row[2])
    return (f'<p class="note" style="max-width:none"><b>Board changes:</b> <a href="{url}" target="_blank" rel="noopener">{title}</a> '
            f"({date.day} {date:%B %Y})</p>")


def speaker_history(speeches: pd.DataFrame, board: pd.DataFrame, average: float, news: str) -> str:
    """One chart and one table for all speakers. The page script shows the chosen ones."""
    height, left, right, top, bottom = 310, 44, WIDTH - 110, 12, 280
    lo, hi = limits(speeches["score"], 0.2)
    t0 = pd.Timestamp(speeches["published_at"].min().year, 1, 1, tz="UTC")
    t1 = speeches["published_at"].max()
    x, y = scale(t0, t1, left, right), scale(lo, hi, bottom, top)
    out = "".join(line(left, y(v), right, y(v), "grid") + text(left - 8, y(v) + 4, label(v), "end")
                  for v in ticks(lo, hi, 0.2))
    out += years(x, t0, t1, height - 8, top) + line(left, y(average), right, y(average), "average")
    out += text(right + 8, y(average) + 4, "Overall average", cls="name")

    def path(points) -> str:                # the band may be wider than the chart, so it is cut at the edges
        return " ".join(f"{x(w):.1f},{min(max(y(v), top), bottom):.1f}" for w, v in points)
    body = ""
    for name in board.index[board["in_office"] | (board["speeches"] > 0)]:
        g = speeches[speeches["speaker"] == name]
        marks = "".join(dot(d, x(d.published_at), y(d.score), "speech") for d in g.itertuples())
        pieces, links = analysis.smooth_curve(g)
        curve = "".join(f'<polyline class="link" points="{path(link)}"/>' for link in links)
        band = ""
        for p in pieces:
            upper, lower = zip(p["when"], p["line"] + p["half"]), zip(p["when"][::-1], (p["line"] - p["half"])[::-1])
            band += f'<polygon class="band" points="{path([*upper, *lower])}"/>'
            points = path(zip(p["when"], p["line"]))
            curve += f'<polyline class="under" points="{points}"/><polyline class="trend" points="{points}"/>'
        marks = band + marks + curve
        out += f'<g data-speaker="{escape(name)}">{marks}</g>'
        body += (f'<tr data-speaker="{escape(name)}"><td class="nowrap">{escape(name)}</td><td class="num">{len(g)}</td>'
                 f'<td class="num">{signed(g["score"].mean()) or "&ndash;"}</td></tr>')
    head = '<th class="num">Speeches</th><th class="num">Mean</th>'

    # Start with the president next to the member in office with the most speeches.
    current = board[board["in_office"]].sort_values("speeches", ascending=False).index.tolist() or board.index.tolist()
    president = board.index[board["in_office"] & (board["role"] == "President")].tolist()
    first = (president or current)[0]
    second = next((n for n in current if n != first), "")
    controls = (f'<div class="controls"><label><span class="key first"></span> Speaker <select id="first">'
                f'<option value="">All</option>{speaker_options(board, first)}</select></label>'
                f'<label><span class="key second"></span> Compare with <select id="second">'
                f'<option value="">Nobody</option>{speaker_options(board, second)}</select></label></div>')
    table = (f'<div class="scroll"><table class="short"><thead><tr><th>Speaker</th>{head}</tr></thead>'
             f"<tbody>{body}</tbody></table></div>")
    return f'<div id="history">{controls}{svg(height, "Speech scores over time by speaker", out)}{news}{table}</div>'


def tilt_chart(now: pd.DataFrame, before: pd.DataFrame, name: str, shares: bool) -> str:
    """Hawkish and dovish contributions as bars, with the net value and the earlier net."""
    order = now["net"].abs().sort_values(ascending=False).index
    row, top, left = 28, 26, 210
    bottom = top + row * len(order)
    split = 480 if shares else left             # the share bars sit left of the split
    right = WIDTH - 130
    step = 0.02 if max(now["hawkish"].max(), -now["dovish"].min()) <= 0.1 else 0.05
    lo, hi = limits(pd.concat([now["hawkish"], now["dovish"], before["net"]]), step)
    x = scale(lo, hi, split + (40 if shares else 0), right)
    out = "".join(line(x(v), top, x(v), bottom, "zero" if abs(v) < 1e-9 else "grid")
                  for v in ticks(lo, hi, step))
    out += text(x(0) + 6, 14, "Hawkish", cls="name") + text(x(0) - 6, 14, "Dovish", "end", "name")
    out += text(right + 60, 14, "Net", "end", "name") + text(WIDTH, 14, "Before", "end")
    if shares:
        widest = max(now["share"].max(), 0.01)
        w = scale(0, widest, 0, split - left - 60)
        out += text(left, 14, "Share of sentences", cls="name")
    for i, key in enumerate(order):
        r, y = now.loc[key], top + row * i + 5
        out += text(0, y + 13, key[0].upper() + key[1:], cls="name")
        if shares and not pd.isna(r["share"]):
            out += f'<rect class="plain" x="{left}" y="{y}" width="{w(r["share"]):.1f}" height="18"/>'
            out += text(left + w(r["share"]) + 6, y + 13, f"{r['share']:.0%}")
        out += (f'<rect class="hawk" x="{x(0):.1f}" y="{y}" width="{x(r["hawkish"]) - x(0):.1f}" height="18"/>'
                f'<rect class="dove" x="{x(r["dovish"]):.1f}" y="{y}" width="{x(0) - x(r["dovish"]):.1f}" height="18"/>')
        out += line(x(r["net"]), y - 3, x(r["net"]), y + 21, "mean")
        out += text(right + 60, y + 13, signed(r["net"], 3), "end", "name")
        out += text(WIDTH, y + 13, signed(before["net"].get(key, float("nan")), 3), "end")
    return svg(bottom + 6, name, out)


def disagreement_chart(periods: pd.DataFrame, now) -> str:
    known = periods.dropna(subset=["iqr"])
    if known.empty:
        return "<p>Not enough speakers between meetings yet.</p>"
    height, left, right, top, bottom = 230, 44, WIDTH - 110, 12, 200
    lo, hi = limits(known["iqr"], 0.1)
    t0 = pd.Timestamp(known["start"].min().year, 1, 1, tz="UTC")
    x, y = scale(t0, now, left, right), scale(lo, hi, bottom, top)
    out = "".join(line(left, y(v), right, y(v), "grid") + text(left - 8, y(v) + 4, label(v), "end")
                  for v in ticks(lo, hi, 0.1))
    out += years(x, t0, now, height - 8, top)
    for r in known.itertuples():
        end = now if pd.isna(r.end) else r.end
        tip = (f"{day(r.start)} to {'today' if pd.isna(r.end) else day(r.end)}: "
               f"{r.iqr:.2f}, {r.speakers} speakers")
        out += (f'<rect class="plain" data-tip="{escape(tip)}" x="{x(r.start) + 1:.1f}" y="{y(r.iqr):.1f}" '
                f'width="{max(x(end) - x(r.start) - 2, 1):.1f}" height="{max(y(0) - y(r.iqr), 1):.1f}"/>')
    return svg(height, "Disagreement between speakers in each period between meetings", out)


# ---------------------------------------------------------------- Current reading
def reading_box(docs: pd.DataFrame, now) -> str:
    """Three large indicators, with the same average over the whole period below them."""
    r = analysis.reading(docs, now)
    if r is None:
        return "<p>Too few recent documents for a current reading.</p>"
    usual = docs["score"].mean()

    def tone(v: float) -> str:
        return "hawkish" if v > 0 else "dovish"

    def cell(heading: str, value: str, cls: str, words: str, small: str) -> str:
        return (f'<div><h3>{heading}</h3><p class="big {cls}">{value}</p><p class="words">{words}</p>'
                f'<p class="note">{small}</p></div>')
    level = "above" if r["value"] > usual else "below"
    cells = cell("Current reading", signed(r["value"]), tone(r["value"]), tone(r["value"]).capitalize(),
                 f"Average of {plural(r['documents'], 'document')} in the last {config.RECENT_DAYS} days, {level} the "
                 f"long-run average of {signed(usual)}.")
    for key, heading, ago in (("month", "Month on month", "a month ago"), ("year", "Year on year", "a year ago")):
        c = r[key]
        if pd.isna(c["change"]):
            cells += cell(heading, "&ndash;", "", "Not available", f"Too few documents {ago}.")
            continue
        up = c["change"] > 0
        sure = "Larger than" if abs(c["change"]) > c["noise"] else "Within"
        cells += cell(heading, f'<span class="arrow">{"&#9650;" if up else "&#9660;"}</span>{signed(c["change"])}', tone(c["change"]),
                      f"More {tone(c['change'])}", f"From {signed(c['before'])} on {day(c['date'])} ({plural(c['documents'], 'document')}). "
                      f"{sure} the usual variation between documents.")
    # The chart: red above zero, blue below.
    h = r["history"].dropna()
    if len(h) < 2:
        return f'<div id="reading"><div class="three">{cells}</div></div>'
    left, right, top, bottom = 0, WIDTH - 40, 8, 118
    lo, hi = min(h.min(), 0) - 0.01, max(h.max(), 0) + 0.02
    x, y = scale(h.index[0], now, left, right - 60), scale(lo, hi, bottom, top)
    points = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in h.items())
    area = f"{x(h.index[0]):.1f},{y(0):.1f} {points} {x(now):.1f},{y(0):.1f}"
    out = ""
    for cls, y0, height in (("hawkish", top - 8, y(0) - top + 8), ("dovish", y(0), bottom - y(0) + 4)):
        out += (f'<clipPath id="clip-{cls}"><rect x="0" y="{y0:.1f}" width="{right}" height="{height:.1f}"/></clipPath>'
                f'<g clip-path="url(#clip-{cls})" class="{cls}"><polygon points="{area}"/><polyline points="{points}"/></g>')
    out += line(left, y(0), right - 60, y(0), "zero")
    for year in range(h.index[0].year + 1, now.year + 1):
        start = pd.Timestamp(year, 1, 1, tz="UTC")
        out += line(x(start), y(0), x(start), y(0) + 4, "zero") + text(x(start), bottom + 20, year, "middle")
    out += f'<circle class="point {tone(r["value"])}" cx="{x(now):.1f}" cy="{y(r["value"]):.1f}" r="6"/>'
    out += f'<text x="{x(now) + 12:.1f}" y="{y(r["value"]) + 5:.1f}" class="now-label">{signed(r["value"])}</text>'
    for i in range(0, len(h), 4):           # one hover area for every four weeks
        wide = x(h.index[min(i + 4, len(h) - 1)]) - x(h.index[i])
        out += (f'<g data-tip="{day(h.index[i])}: {signed(h.iloc[i])}"><rect class="hit" x="{x(h.index[i]) - wide / 2:.1f}" '
                f'y="{top}" width="{max(wide, 1):.1f}" height="{bottom - top}"/></g>')
    chart = (f'<svg viewBox="0 0 {right} {bottom + 26}" role="group" aria-label="Average score of the preceding '
             f'{config.RECENT_DAYS} days, over time">{out}</svg>')
    return f'<div id="reading"><div class="three">{cells}</div>{chart}</div>'


# ---------------------------------------------------------------- Tables and text
def speaker_table(speeches: pd.DataFrame, board: pd.DataFrame, periods: pd.DataFrame) -> str:
    """Average score per speaker in each of the latest periods, colored around their overall level."""
    columns = {}
    for r in periods.tail(SHOWN_PERIODS).itertuples():
        inside = speeches["published_at"] > r.start
        if not pd.isna(r.end):
            inside &= speeches["published_at"] < r.end
        columns[r.start] = speeches[inside].groupby("speaker")["score"].agg(["mean", "size"])
    spoke = {n for c in columns.values() for n in c.index}
    names = [n for n, r in board.iterrows() if r["in_office"] or n in spoke]
    if not names or not columns:
        return "<p>No scored speeches in the latest periods.</p>"
    average = pd.concat(columns.values())["mean"].mean()
    starts = list(columns)
    head = "".join(f'<th class="num">{s.day} {s:%b} to<br>{day(e) if e is not None else "today"}</th>'
                   for s, e in zip(starts, starts[1:] + [None]))
    body = ""
    for name in names:
        former = "" if board.loc[name, "in_office"] else ' <span class="note">(former)</span>'
        body += f'<tr><td class="nowrap">{escape(name)}{former}</td>'
        for c in columns.values():
            if name in c.index:
                v, n = c.loc[name, "mean"], int(c.loc[name, "size"])
                body += (f'<td class="num" style="background:{tint(v - average)}" '
                         f'title="{plural(n, "speech", "speeches")}">{signed(v)} ({n})</td>')
            else:
                body += '<td class="num none">&ndash;</td>'
        body += "</tr>"
    # The same values as in the interest rate chart, so that the two can be compared.
    body += '<tr class="total"><td>Average of speakers</td>' + "".join(
        f'<td class="num">{signed(c["mean"].mean()) or "&ndash;"}</td>' for c in columns.values()) + "</tr>"
    return (f'<div class="scroll"><table><thead><tr><th>Between meetings</th>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def topic_tables(sentences: pd.DataFrame, now) -> str:
    """Share of sentences per topic and period, from white to red. The page script shows one time frame."""
    frames = [(name, *analysis.topic_history(sentences, now, months, columns))
              for name, months, columns in config.TOPIC_FRAMES]
    widest = max(shares.max().max() for _, shares, _ in frames)     # one color scale for all time frames
    widest = widest if widest > 0 else 0.01
    options = tables = ""
    for i, (name, shares, documents) in enumerate(frames):
        chosen = i == config.FIRST_FRAME
        options += f'<option value="{i}"{" selected" if chosen else ""}>{escape(name)}</option>'
        head = "".join(f'<th class="num"><button>{c}</button></th>' for c in shares.columns)
        body = ""
        for topic, row in shares.iterrows():
            body += f'<tr><td class="nowrap">{escape(topic)}</td>'
            for period, v in row.items():
                tip = f"{topic}, {period}: {v:.1%} of sentences" if v == v else f"{period}: no documents"
                body += (f'<td class="num" style="background:rgba(208,52,44,{v / widest * 0.85:.2f})" data-v="{v:.4f}" '
                         f'title="{escape(tip)}">{v:.0%}</td>' if v == v else
                         f'<td class="num none" data-v="-1" title="{tip}">&ndash;</td>')
            body += "</tr>"
        foot = "".join(f'<td class="num">{n}</td>' for n in documents)
        tables += (f'<div class="scroll frame"{"" if chosen else " hidden"}><table class="sortable heat"><thead><tr>'
                   f"<th><button>Topic</button></th>{head}</tr></thead><tbody>{body}</tbody>"
                   f'<tfoot><tr class="none"><td>Documents</td>{foot}</tr></tfoot></table></div>')
    return (f'<div class="controls"><label>Time frame <select id="frame">{options}</select></label> '
            f'<span class="note">0% <span class="ramp"></span> {widest:.0%} of sentences</span></div>{tables}')


def signals(recent: pd.DataFrame) -> str:
    """The clearest hawkish and dovish sentences, side by side."""
    out = ""
    for stance in ("hawkish", "dovish"):
        items = "".join(
            f'<p class="quote {stance}">{escape(r.sentence)}<br><span class="note">'
            f'{escape(r.speaker)}, {day(r.published_at)}, <a href="{escape(r.url)}" target="_blank" '
            f'rel="noopener">{escape(r.title)}</a></span></p>'
            for r in analysis.key_sentences(recent, stance).itertuples())
        out += f"<div><h3>{stance.capitalize()}</h3>{items or '<p>None in this period.</p>'}</div>"
    return f'<div class="columns">{out}</div>'


def latest_text(df: pd.DataFrame) -> str:
    r = df.iloc[-1]
    kinds = "speeches" if r.kind == "speech" else "press conferences"
    if pd.isna(r.z):
        compare = f"There are too few earlier {kinds} by this speaker for a comparison."
    else:
        where = "close to" if abs(r.z) < 0.5 else "above" if r.z > 0 else "below"
        compare = (f"That is {where} the average of {signed(r.past_mean)} in "
                   f"{escape(r.speaker)}&rsquo;s {int(r.past_n)} earlier {kinds}.")
    return (f'{escape(r.speaker)}, {day(r.published_at)}, <a href="{escape(r.url)}" target="_blank" '
            f'rel="noopener">{escape(r.title)}</a>, scores {signed(r.score)}. {compare}')


def headlines(docs, speeches, board, periods, topics, now) -> str:
    """The main results in words. Every number and every name comes from the data."""
    out = [("Latest", latest_text(docs))]
    recent, before = analysis.windows(docs, now)
    if len(recent) and len(before):
        a, b = recent["score"].mean(), before["score"].mean()
        # Half a standard deviation separates a change from ordinary variation.
        small = abs(a - b) < 0.5 * docs["score"].std()
        change = ("Little changed from" if small else
                  "More hawkish than" if a > b else "More dovish than")
        out.append(("Evolution", f"{change} the year before. The recent average is {signed(a)} across {plural(len(recent), 'document')}, "
                    f"against {signed(b)} across {len(before)}."))
    year = speeches[speeches["published_at"] > now - pd.Timedelta(days=365)]
    means = year.groupby("speaker")["score"].agg(["mean", "size"])
    means = means[(means["size"] >= config.MIN_SPEAKERS)
                  & means.index.isin(board.index[board["in_office"]])].sort_values("mean")
    if len(means) > 1:
        top, low = means.iloc[-1], means.iloc[0]
        # Say so when the ranking rests on a difference too small to mean much.
        close = (" The gap is small, so the order says little."
                 if top["mean"] - low["mean"] < 0.5 * speeches["score"].std() else "")
        out.append(("Speakers", f"In the past 12 months, {escape(means.index[-1])} has the highest average "
                    f"({signed(top['mean'])}, {int(top['size'])} speeches) and {escape(means.index[0])} the lowest "
                    f"({signed(low['mean'])}, {int(low['size'])} speeches), among members in office with at least "
                    f"{config.MIN_SPEAKERS}.{close}"))
    if topics is not None:
        t, past = topics
        t = t.drop(analysis.NO_TOPIC)
        change = (t["share"] - past["share"]).dropna()
        out.append(("Most discussed topic", f"{t['share'].idxmax()}, in {t['share'].max():.0%} of sentences. The "
                    f"largest rise from the year before is {change.idxmax()} "
                    f"({signed(change.max() * 100, 0)} percentage points)."))
        hawk, dove = t["net"].idxmax(), t["net"].idxmin()
        first = (f"{hawk} pushes most towards hawkish ({signed(t.loc[hawk, 'net'], 3)})."
                 if t.loc[hawk, "net"] > 0 else "No topic is hawkish on balance.")
        second = (f"{dove} pushes most towards dovish ({signed(t.loc[dove, 'net'], 3)})."
                  if t.loc[dove, "net"] < 0 else "No topic is dovish on balance.")
        out.append(("Source of tilt", f"{first} {second}"))
    known = periods.dropna(subset=["iqr"])
    if len(known) > 1:
        last, middle = known.iloc[-1], known["iqr"].iloc[:-1].median()
        out.append(("Disagreement", f"{last['iqr']:.2f} between speakers in the period from {day(last['start'])}, "
                    f"against a usual {middle:.2f} (median)."))
    return "<dl>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in out) + "</dl>"


def clearest(sentences: pd.DataFrame) -> pd.DataFrame:
    """The hawkish and dovish sentences shown for each document, most certain first."""
    s = sentences[sentences["stance"].isin(["hawkish", "dovish"])]
    s = s.sort_values("stance_prob", ascending=False, kind="stable")
    return s.groupby(["document_id", "stance"]).head(SHOWN_SENTENCES)


def list_data(db, df: pd.DataFrame) -> str:
    """All documents as JSON for the list and the hover box, with clear sentences for each."""
    top = clearest(pd.read_sql_query("SELECT document_id, sentence, stance, stance_prob, agent FROM sentences "
                                     "ORDER BY document_id, position", db))
    by_doc = {k: g[["stance", "agent", "sentence"]].values.tolist()
              for k, g in top.groupby("document_id")}
    rows = [{"id": r.id, "date": r.published_at.strftime("%Y-%m-%d"), "day": day(r.published_at),
             "speaker": r.speaker, "title": r.title, "kind": r.kind, "url": r.url,
             "policy": bool(r.is_policy), "score": None if pd.isna(r.score) else round(r.score, 3),
             "z": None if pd.isna(r.z) else round(r.z, 2), "sentences": by_doc.get(r.id, [])}
            for r in df.iloc[::-1].itertuples()]
    return json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")     # safe inside <script>


# ---------------------------------------------------------------- Page
def build(db, path: Path, ok: bool = True) -> None:
    """Fill the template and replace the old page in one step."""
    now = pd.Timestamp.now("UTC")
    df = store.load(db)
    docs = df[df["is_policy"] & df["score"].notna() & (df["kind"] != "answers")]
    speeches = docs[docs["kind"] == "speech"]
    names = ("READING", "HEADLINES", "EVOLUTION", "RATE", "SPREAD", "HISTORY", "SPEAKERS", "TOPICS", "AGENTS",
             "TOPIC_HISTORY", "SIGNALS", "DISAGREEMENT")
    parts = dict.fromkeys(names, "<p>Not enough data yet.</p>")
    if len(speeches):
        average = speeches["score"].mean()
        periods, meetings = store.disagreement(df), df[df["kind"] == "statement"]
        members = store.load_members(db)
        board = analysis.board(members, speeches, now)
        # The list also holds speakers without any speech on monetary policy.
        everyone = analysis.board(members, df[df["kind"] == "speech"], now)
        sentences = analysis.sentences_of(db, df)
        recent, before = analysis.windows(sentences, now)
        topics = None
        if len(recent) and len(before):
            topics = analysis.topic_summary(recent), analysis.topic_summary(before)
            parts["TOPICS"] = tilt_chart(*topics, "Topics: share and contribution", True)
            parts["AGENTS"] = tilt_chart(analysis.agent_summary(recent), analysis.agent_summary(before),
                                         "Contribution by group concerned", False)
        parts.update(
            READING=reading_box(docs, now), HEADLINES=headlines(docs, speeches, board, periods, topics, now),
            EVOLUTION=evolution_chart(docs, periods, average),
            SPREAD=spread_chart(speeches, board, analysis.against_peers(speeches, meetings["published_at"]), average, now),
            HISTORY=speaker_history(speeches, board, average, board_news(db, now)),
            SPEAKERS=speaker_table(speeches, board, periods),
            TOPIC_HISTORY=topic_tables(sentences, now),
            SIGNALS=signals(recent), DISAGREEMENT=disagreement_chart(periods, now))
        parts.update(AVERAGE=signed(average), SPEAKER_OPTIONS=speaker_options(everyone))
        rates = store.load_rates(db)
        if len(rates) and len(meetings):
            decisions = analysis.rate_decisions(rates, meetings)
            parts["RATE"] = rate_chart(decisions, periods, now)
            linked = analysis.rate_link(decisions, periods, meetings)
            if len(linked) >= config.MIN_TREND:
                later = linked[linked["date"] >= pd.Timestamp(config.CHECK_FROM, tz="UTC")]
                for key, g in (("", linked), ("_LATER", later)):
                    r, _, n = analysis.rank_correlation(g["speeches_before"], g["change"])
                    parts.update({"RATE_R" + key: signed(r), "RATE_N" + key: str(n)})
    parts.setdefault("SPEAKER_OPTIONS", "")
    for key in ("AVERAGE", "RATE_R", "RATE_N", "RATE_R_LATER", "RATE_N_LATER"):
        parts.setdefault(key, "not available")
    parts.update(
        TITLE=escape(config.TITLE), SUBTITLE=escape(config.SUBTITLE), AUTHOR=escape(config.AUTHOR), YEAR=str(now.year),
        CHECKED_ISO=datetime.now(timezone.utc).isoformat(), PROBLEM="" if ok else "1",
        MODEL=escape(config.STANCE_MODEL["repo"]),
        MIN_SPEAKERS=str(config.MIN_SPEAKERS), RECENT=str(config.RECENT_DAYS), LAST=str(config.LAST_SPEECHES),
        MIN_TREND=str(config.MIN_TREND), SMOOTH=str(config.SMOOTH_DAYS), CHECK_YEAR=config.CHECK_FROM[:4],
        TEST_N=str(config.LABEL_TEST[0]), TEST_F1=f"{config.LABEL_TEST[1]:.2f}",
        FIRST_YEAR=str(df["published_at"].min().year) if len(df) else "",
        POLICY_SHARE=f"{config.MIN_POLICY_SHARE:.0%}", MIN_HISTORY=str(config.MIN_HISTORY),
        ROWS=list_data(db, df))             # last, so text from speeches is never searched for keys
    page = TEMPLATE.read_text(encoding="utf-8")
    for key, value in parts.items():
        page = page.replace("{{" + key + "}}", value)
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(page, encoding="utf-8")
    temporary.replace(path)
