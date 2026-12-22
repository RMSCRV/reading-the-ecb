# Source code

| File | Purpose |
|---|---|
| `pipeline.py` | The commands `history`, `update`, `web`, `export`, and `text` |
| `config.py` | Every choice that affects the results: models, thresholds, sources, and topics |
| `ingest.py` | Finds ECB pages and turns them into sentences, by speaker |
| `models.py` | Loads the published classifiers and labels sentences |
| `store.py` | The database, the score, and the comparisons over time |
| `history.py` | The scores as text files in `data/history`, for the website |
| `analysis.py` | Current reading, curves, topics, rate decisions, and board members |
| `dashboard.py`, `dashboard_template.html` | Write the page |

The data flow in this order: `ingest`, `models`, `store`, `analysis`, `dashboard`.

After a change of model or of the way pages are read, move `data/ecb.sqlite` and `data/history` elsewhere, then run `history` and `export`. Scores from two versions should not be mixed.
