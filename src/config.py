"""Every choice that affects the results, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "ecb.sqlite"
HISTORY_PATH = ROOT / "data" / "history"     # the same scores as text files, for the website
DASHBOARD_PATH = ROOT / "dashboard" / "index.html"

# ---- Page title and author, shown on the page, in the footer, and under About
TITLE = "Reading the ECB"
SUBTITLE = "A Daily Policy Stance Monitor by Speaker, Topic, and Meeting"
AUTHOR = "Pedro Ramos Cervero"

# ---- Source (European Central Bank)
HOST = "www.ecb.europa.eu"
FEED_URL = f"https://{HOST}/rss/press.html"
ARCHIVE_URL = f"https://{HOST}/foedb/dbs/foedb/publications.en"
RATES_URL = f"https://{HOST}/stats/policy_and_exchange_rates/key_ecb_interest_rates/html/index.en.html"
# The ECB's list of Executive Board terms decides who is in office on a given day.
BOARD_URL = f"https://{HOST}/ecb/decisions/eb/html/executive-board-terms-of-office.en.html"
# Only pages under these paths are read; the feed also carries press releases.
KINDS = {
    "/press/key/": "speech",
    "/press/press_conference/monetary-policy-statement/": "statement",
}

# Press releases with a title like this announce a change on the Executive Board. Each is written
# to the log, and the page links to the latest one for NEWS_DAYS after publication.
NEWS_DAYS = 90
BOARD_NEWS = (r"(?=.*\b(?:Executive Board|(?:Vice-)?President)\b)(?!.*Supervisory Board)"
              r".*\b(?:appointment|nominat|successor|resign|step(?:s|ping)? down)")

# People outside the Executive Board who answered questions at press conferences, as the transcripts
# name them. A title ("Governor Panetta") or a full name is recognized without an entry here.
GUESTS = {"Georghadji", "Bonnici", "Nowotny", "Vasiliauskas"}

# ---- Models
# "revision" pins the exact version of a model, so results stay reproducible.
# "labels" gives the class behind each model output, in order. It is written out because the
# stance model only names its classes LABEL_0, LABEL_1, and LABEL_2.
STANCE_MODEL = {"repo": "brjoey/CBSI-CentralBank-BERT",
                "revision": "122e4648e43dac7c9f318cc9466921d1eca10757",
                "labels": ["neutral", "dovish", "hawkish"]}
LABEL_TEST = (145, 0.68)    # test sentences and macro F1 of this model, from validation/RESULTS.md
AGENT_MODEL = {"repo": "Moritz-Pfeifer/CentralBankRoBERTa-agent-classifier",
               "revision": "d4d472a92a1988142778a2ac40cc240f2870150f",
               "labels": ["households", "firms", "financial sector", "government", "central bank"]}

# ---- Scoring
MIN_CHARS = 20          # shortest sentence kept (Pfeifer & Marohl, 2023)
MIN_SENTENCES = 10      # a document with fewer scored sentences gets no score
# A speech counts as monetary policy if this share of its sentences uses one of the terms.
POLICY_TERMS = (r"\binflation|\bprice stability|\bmonetary polic|\binterest rate|\bpolicy rate"
                r"|\bkey ecb|\bdeposit facility|\bdisinflation|\brate (?:hike|cut|increase)s?\b")
MIN_POLICY_SHARE = 0.10
MIN_HISTORY = 5         # earlier speeches needed before comparing a speaker with the past
MIN_SPEAKERS = 3        # speakers needed for a disagreement value

# ---- Dashboard summaries
LAST_SPEECHES = 3       # speeches behind the "latest" mark of a speaker
MIN_TREND = 10          # speeches needed for a curve
SMOOTH_DAYS = 90        # window of the curves: standard deviation of the bell curve around each date
GAP_DAYS = 180          # no curve across a longer time without speeches
MIN_NEARBY = 3          # speeches (effective number) needed near a date to draw the curve there
LENGTH_HALF = 16        # a speech with this many sentences gets half the weight of a very long one
MIN_READING = 3         # documents needed for the current reading
CHECK_FROM = "2022-01-01"   # the link with rate decisions is also given from here, when rates started to move often
SAME_SENTENCE = 0.6     # key sentences that share this part of their words count as repeats
RECENT_DAYS = 90        # "recent" on the dashboard
DECISION_DAYS = 10      # a new rate takes effect at most this many days after the meeting
REFERENCE_DAYS = 365    # recent documents are compared with this many days before them
# Time frames of the topic table: name, months per column, and number of columns (None = all data).
TOPIC_FRAMES = [("Last 12 months, by month", 1, 12), ("Last 3 years, by quarter", 3, 12),
                ("Last 5 years, by half-year", 6, 10), ("All years", 12, None)]
FIRST_FRAME = 1         # the one shown first, counted from 0
# A sentence is about a topic if it matches the pattern. It can match several, or none.
TOPICS = {
    "Inflation and prices":
        r"\binflation|\bdisinflation|\bdeflation|\bconsumer prices|\bhicp\b"
        r"|\bprice (?:pressure|stability|level|growth)",
    "Interest rates and policy":
        r"\binterest rate|\bpolicy rate|\bkey ecb|\bdeposit facility|\bneutral rate"
        r"|\brate (?:hike|cut|increase|decision|path)|\brestrictive|\btightening|\beasing"
        r"|\bbalance sheet|\basset purchase|\bmonetary policy (?:stance|decision)",
    "Energy": r"\benergy|\boil\b|\bgas\b|\bfossil|\belectricity",
    "Wages and jobs":
        r"\bwage|\blabou?r\b|\bemployment|\bunemploy|\bjobs?\b|\bworkers?\b"
        r"|\bcompensation per employee",
    "Growth and demand":
        r"(?<!wage )(?<!price )(?<!loan )(?<!credit )\bgrowth|\bto grow\b|\bgdp\b|\brecession"
        r"|\bdemand\b|\bconsumption|\beconomic activity|\binvestment|\bproductivity|\brecovery\b",
    "Trade and geopolitics":
        r"\btariff|\btrade\b(?!-off)|\bexport|\bimports?\b|\bgeopolitic|\bwars?\b"
        r"|\bglobali[sz]ation|\bfragmentation|\bsupply chain",
    "Banks and financial markets":
        r"(?<!central )\bbanks?\b|\bcredit\b|\blending|\bloans?\b|\bmortgage|\bliquidity"
        r"|\bfinancial (?:stability|conditions|markets?)|\bfinancing conditions|\bspreads?\b|\bbond",
    "Government finances":
        r"\bfiscal|\bgovernment (?:debt|spending|bond)|\bbudget|\bdeficit"
        r"|\bpublic (?:debt|finance|spending|investment)",
    "Climate": r"\bclimate|\bgreen\b|\bcarbon|\bemissions?\b|\bnature(?:-related| loss| risk)",
    "Technology": r"\bartificial intelligence|\bai\b|\bdigital|\btechnolog|\btokeni[sz]",
}

# ---- Updating
OVERLAP_DAYS = 30       # an update also looks this far back before the newest stored document
RECHECK_DAYS = 7        # the ECB adds the Q&A transcript to statement pages after publication
