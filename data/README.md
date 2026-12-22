# Data

## `history/`: the scores behind the website

One file per year, with one line of JSON per document: its details, its score, and the label of each sentence. The daily update adds lines and never changes old ones. Speeches are not republished. A sentence keeps its text only if the page quotes it (about 8% of sentences); for the others, only the topic terms found in it are kept, such as `[inflation; energy]`. `tables.json` holds the interest rates, board members, and press releases on board changes.

`python src/pipeline.py export` adds the documents of your own database to these files.

## `ecb.sqlite`: the database

The file is not in the repository. `python src/pipeline.py history` creates it from the ECB's website, with the full text.

| Table | One row per | Main columns |
|---|---|---|
| `documents` | Version of a document | `kind`, `speaker`, `title`, `published_at`, `n_hawkish`, `n_dovish`, `n_neutral`, `score`, `model_version` |
| `sentences` | Sentence | `stance`, `stance_prob`, `agent` (the group concerned, for hawkish and dovish sentences) |
| `rates` | Change in the deposit facility rate | `effective`, `rate` |
| `members` | Term of office on the Executive Board | `name`, `role`, `start`, `end` |
| `board_news` | ECB press release on a board change | `url`, `title`, `date` |

`kind` is `speech`, `statement` (the president's words at a press conference), `answers` (another board member's), or `guest` (someone outside the board, not shown on the page). Documents are never overwritten: an edited page is added with a higher `revision`. All times are in UTC.

```python
import sqlite3
import pandas as pd

db = sqlite3.connect("data/ecb.sqlite")
print(pd.read_sql("SELECT speaker, title, score FROM documents ORDER BY published_at DESC LIMIT 5", db))
```

Source: European Central Bank.
