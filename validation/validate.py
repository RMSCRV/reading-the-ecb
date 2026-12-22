"""Two checks of the scores. Results go to validation/RESULTS.md.

Example (run from the project folder, after the database exists)
----------------------------------------------------------------
python validation/validate.py
"""
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import classification_report, confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import analysis, config, store  # noqa: E402
from models import Classifier  # noqa: E402

DATASET = "gtfintechlab/european_central_bank"      # Shah et al. (2025)
DATASET_REVISION = "867cee85784ce569826e0104797b6e017205867b"
SPLIT = "5768"                                      # one of the authors' three random splits
CLASSES = ["dovish", "hawkish", "neutral"]
# The model in use, and the open alternative it was chosen over.
MODELS = {"CBSI-CentralBank-BERT": config.STANCE_MODEL,
          "CBSI-ModernBERT-base": {"repo": "brjoey/CBSI-ModernBERT-base",
                                   "revision": "e680c543e9334fa06322c7fb1375c69bdbbed3e5",
                                   "labels": ["neutral", "dovish", "hawkish"]}}


def load_labels() -> pd.DataFrame:
    """The published ECB sentences, without those labeled irrelevant to monetary policy."""
    parts = []
    for split in ("train", "val", "test"):
        path = hf_hub_download(DATASET, f"{SPLIT}/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision=DATASET_REVISION)
        # Neither model saw any of these labels, so train and val can serve to choose between them.
        parts.append(pd.read_parquet(path).assign(part="test" if split == "test" else "choose"))
    data = pd.concat(parts, ignore_index=True)
    return data[data["stance_label"] != "irrelevant"].reset_index(drop=True)


def check_labels() -> str:
    """Compare both models with the labels. The test part is kept for the final figure."""
    data = load_labels()
    predicted = {name: Classifier(**model).predict(data["sentences"].tolist()).idxmax(axis=1)
                 for name, model in MODELS.items()}
    rows = [{"Model": name, "Part": part, "Sentences": len(g), "Macro F1": round(
                f1_score(g["stance_label"], found[g.index], average="macro", labels=CLASSES), 3)}
            for name, found in predicted.items() for part, g in data.groupby("part")]
    used = next(iter(MODELS))
    test = data[data["part"] == "test"]
    truth, found = test["stance_label"], predicted[used][test.index]
    matrix = pd.DataFrame(confusion_matrix(truth, found, labels=CLASSES),
                          index=[f"Labeled {c}" for c in CLASSES], columns=[f"Predicted {c}" for c in CLASSES])
    return ("## Check 1: Published ECB labels\n\n" + pd.DataFrame(rows).to_markdown(index=False)
            + f"\n\nTest sentences, model in use ({used}):\n\n{matrix.to_markdown()}\n\n```\n"
            + classification_report(truth, found, labels=CLASSES, zero_division=0) + "```")


def check_rates() -> str:
    """Ask whether scores before a meeting move with the decision taken there."""
    with closing(store.connect(config.DB_PATH)) as db:
        df, rates = store.load(db), store.load_rates(db)
    statements = df[df["kind"] == "statement"]
    table = analysis.rate_link(analysis.rate_decisions(rates, statements), store.disagreement(df), statements)
    dates, start = table["date"].dt.date, pd.Timestamp(config.CHECK_FROM, tz="UTC")
    out = ["## Check 2: Rate decisions\n",
           f"{len(table)} meetings, {dates.min()} to {dates.max()}. "
           "Change is the deposit facility rate decision in percentage points.\n",
           "| Period | Score | Meetings | Rate changes | Spearman correlation with the change | p |",
           "|---|---|---|---|---|---|"]
    for period, part in (("All", table), (f"Before {start.year}", table[table["date"] < start]),
                         (f"From {start.year}", table[table["date"] >= start])):
        for column, text in (("speeches_before", "Average of speeches before the meeting"),
                             ("statement", "Press conference on the day")):
            r, p, n = analysis.rank_correlation(part[column], part["change"])
            shown = "< .001" if p < 0.001 else f"{p:.3f}"
            out.append(f"| {period} | {text} | {n} | {(part['change'] != 0).sum()} | {r:.2f} | {shown} |")
    decision = table["change"].map(lambda c: "Increase" if c > 0 else "Cut" if c < 0 else "No change")
    means = table.groupby(decision)[["speeches_before", "statement"]].mean().round(3)
    means.insert(0, "Meetings", decision.value_counts())
    means.columns = ["Meetings", "Speeches before (mean)", "Press conference (mean)"]
    out += ["", means.rename_axis("Decision").to_markdown(), "",
            "The p values treat meetings as independent. They are not, because decisions come in "
            "runs, so read the p values as too optimistic. With very few rate changes, as before "
            f"{start.year}, the correlation says little, because most policy worked through asset purchases then."]
    return "\n".join(out)


if __name__ == "__main__":
    report = ("# Validation results\n\nWritten by `validate.py`. Do not edit by hand.\n\n"
              + check_labels() + "\n\n" + check_rates() + "\n")
    print(report)
    (HERE / "RESULTS.md").write_text(report, encoding="utf-8")
