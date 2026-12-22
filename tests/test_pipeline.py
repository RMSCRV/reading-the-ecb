"""Offline tests of the errors that would change scores without a warning.

The network and the models are replaced by small stand-ins. Run with: python -m pytest tests
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import analysis, config, dashboard, history, ingest, models, pipeline, store  # noqa: E402

UTC = timezone.utc
BOARD = [("Christine Lagarde", "President", "2019-11-01", "2027-02-07"),
         ("Luis de Guindos", "Vice-President", "2018-06-01", "2026-05-31"),
         ("Boris Vujčić", "Vice-President", "2026-06-01", "2034-05-31")]


def item(name, speaker, when, kind="speech"):
    return ingest.Item(f"https://{config.HOST}/{name}.en.html", kind, speaker, f"Title {name}", when)


def test_sentences_questions_and_answers():
    """Questions, headings, and footnote marks are dropped. Each answer belongs to the person who gives it."""
    html = ("<main><div class='section'><h2>Statement</h2><p>We decided to keep rates at 2.5 per cent. Inflation is falling"
            " [<a href='#footnote.1'>1</a>].</p><p><strong>Is inflation back again?</strong></p>"
            "<p>On your first question: yes, it is.</p><p>De Guindos: The banks are resilient.</p>"
            "<p><strong>And what about wages?</strong></p><p>Wage growth is slowing down.</p></div></main>").encode()
    event = item("s", "Christine Lagarde", datetime(2025, 10, 30, tzinfo=UTC), "statement")
    (main, own), (vice, answers) = ingest.voices(event, html, BOARD)
    assert ingest.split_sentences(own) == [
        "We decided to keep rates at 2.5 per cent.", "Inflation is falling .",
        "On your first question: yes, it is.", "Wage growth is slowing down."]
    assert (vice.speaker, vice.kind, answers) == ("Luis de Guindos", "answers", ["The banks are resilient."])
    with pytest.raises(ValueError):                         # a new page layout must not pass as an empty speech
        ingest.voices(event, b"<html><p>New layout</p></html>", BOARD)


def test_label_order():
    """Swapped hawkish and dovish labels would flip every score."""
    assert models.check_labels({0: "LABEL_0", 1: "LABEL_1"}, ["dovish", "hawkish"], "m") == ["dovish", "hawkish"]
    with pytest.raises(ValueError):
        models.check_labels({0: "hawkish", 1: "dovish"}, ["dovish", "hawkish"], "m")


def test_score_and_comparison_with_the_past():
    scored = pd.DataFrame({"stance": ["hawkish"] * 6 + ["dovish"] * 2 + ["neutral"] * 8})
    assert store.net_stance(scored)[1] == pytest.approx(0.25)       # (6 - 2) / 16
    assert store.net_stance(scored.head(5))[1] is None              # too short for a score
    days = pd.date_range("2026-01-01", periods=6, tz="UTC")
    df = store.add_history(pd.DataFrame({"speaker": "A", "kind": "speech", "published_at": days, "is_policy": True,
                                         "score": [0.0, 0.2, 0.0, 0.2, 0.1, 0.9]}))
    assert df["past_mean"].iloc[5] == pytest.approx(0.1)            # the first five only, never the present
    assert df["past_mean"].iloc[:5].isna().all()


def test_board_announcements_and_membership(caplog):
    db, link, when = store.connect(":memory:"), "/press/pr/date/2026/html/x.en.html", datetime(2026, 12, 14, tzinfo=UTC)
    news = ingest.make_item(link, "", "ECB Executive Board member Isabel Schnabel to resign", when)
    assert ingest.make_item(link, "", "ECB appoints three new Supervisory Board members", when) is None
    caplog.set_level("INFO", logger="ecb")
    store.save_board_news(db, [news])
    store.save_board_news(db, [news])
    assert len(caplog.messages) == 1                                # each announcement is logged once
    assert "resign</a> (14 December 2026)" in dashboard.board_news(db, pd.Timestamp("2027-03-14", tz="UTC"))
    assert dashboard.board_news(db, pd.Timestamp("2027-03-15", tz="UTC")) == ""     # hidden after 90 days
    store.save_members(db, BOARD)
    speeches = pd.DataFrame({"speaker": ["Luis de Guindos"], "score": [0.2]})
    for day, in_office in (("2026-05-31 18:00", "Luis de Guindos"), ("2026-06-01 08:00", "Boris Vujčić")):
        board = analysis.board(store.load_members(db), speeches, pd.Timestamp(day, tz="UTC"))
        assert sorted(board.index[board["in_office"]]) == sorted(["Christine Lagarde", in_office])
    assert board.loc["Luis de Guindos", "speeches"] == 1            # former members keep their scores
    assert board.loc["Boris Vujčić", "speeches"] == 0


class FakeScorer:
    version = "fake"

    def score(self, s):
        return pd.DataFrame({"sentence": s, "stance_prob": 0.9, "agent": "firms",
                             "stance": ["hawkish" if "high" in x else "dovish" for x in s]})


def page(sentence):
    return f"<main><div class='section'><p>{' '.join([sentence] * 12)}</p></div></main>".encode()


def test_daily_run_and_page(monkeypatch, tmp_path):
    """A failed page is tried again, nothing is stored twice, an edit becomes a revision, and the page builds."""
    now, pages = datetime.now(UTC), {}

    def get(url, session):
        if url not in pages:
            raise requests.HTTPError("404")
        return pages[url]
    monkeypatch.setattr(ingest, "get", get)
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    a, b = item("a", "A", now - timedelta(hours=2)), item("b", "B</script>", now - timedelta(hours=1), "statement")
    db = store.connect(":memory:")
    pages[a.url] = page("Inflation is still too high.")
    assert pipeline.process(db, FakeScorer, None, [a, b]) == (1, 1)     # b is missing, a is still stored
    pages[b.url] = page("Inflation could fall below target.")
    assert pipeline.process(db, FakeScorer, None, [a, b]) == (1, 0)     # only b is new
    pages[a.url] = page("Inflation could fall below target.")
    assert pipeline.process(db, FakeScorer, None, [a, b]) == (1, 0)     # a was edited
    assert db.execute("SELECT revision, score FROM documents WHERE speaker = 'A'").fetchall() == [(1, 1.0), (2, -1.0)]
    assert store.load(db)["score"].tolist() == [-1.0, -1.0]             # the latest revision counts once
    history.write(db, tmp_path / "history")                             # the website starts from these files
    files = {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "history").iterdir()}
    web = store.connect(":memory:")
    history.read(web, tmp_path / "history")
    assert store.load(web).equals(store.load(db))
    assert pipeline.process(web, FakeScorer, None, [a, b]) == (0, 0)    # nothing is scored a second time
    history.write(web, tmp_path / "history")
    assert files == {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "history").iterdir()}
    sentence = "Wage growth slows and energy prices rise."
    assert analysis.topic_matches(pd.Series([sentence, history.topic_terms(sentence)])).nunique().eq(1).all()
    store.save_rates(db, [("2020-01-01", 1.0), ("2020-02-01", 1.25)])   # with one meeting, as after a short history
    dashboard.build(db, tmp_path / "index.html")
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "{{" not in html and html.count("</script>") == 1            # titles cannot break the page
    dashboard.build(store.connect(":memory:"), tmp_path / "empty.html")
