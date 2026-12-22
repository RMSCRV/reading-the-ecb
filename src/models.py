"""Load the pretrained classifiers. Nothing is trained or fine-tuned here."""
from __future__ import annotations

import logging
import re

import pandas as pd

import config

log = logging.getLogger("ecb")


def normalize(sentence: str) -> str:
    """Lowercase and strip punctuation, the form of Pfeifer and Marohl's training text."""
    return re.sub(r"[^\w\s]", "", sentence).lower()


def check_labels(id2label: dict, expected: list[str], repo: str) -> list[str]:
    """Return class names in output order, and fail loudly if they are uncertain.

    Swapped hawkish and dovish labels would flip every score without any error message.
    """
    names = [str(id2label[i]).lower().strip() for i in range(len(id2label))]
    generic = all(re.fullmatch(r"label_\d+", n) for n in names)
    if generic and len(names) == len(expected):
        return expected
    if names == expected:
        return names
    raise ValueError(f"{repo} has labels {names}, but config.py expects {expected}")


class Classifier:
    """One Hugging Face sequence classifier, loaded once and reused."""

    def __init__(self, repo: str, revision: str, labels: list[str], batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.batch_size = torch, batch_size
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                repo, revision=revision).eval()
        except OSError as exc:              # missing, or no connection
            raise RuntimeError(f"Could not load {repo} from Hugging Face. "
                               "Check the internet connection.") from exc
        self.labels = check_labels(self.model.config.id2label, labels, repo)
        self.version = f"{repo}@{revision[:8]}"

    def predict(self, texts: list[str]) -> pd.DataFrame:
        """One row of class probabilities per text, in the original order."""
        # Similar lengths are batched together, which wastes less time on padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        rows = []
        for start in range(0, len(order), self.batch_size):
            batch = self.tokenizer([texts[i] for i in order[start:start + self.batch_size]],
                                   return_tensors="pt", padding=True, truncation=True,
                                   max_length=512)
            with self.torch.inference_mode():
                rows.append(self.torch.softmax(self.model(**batch).logits, dim=1))
        table = pd.DataFrame(self.torch.cat(rows).float().numpy(), index=order, columns=self.labels)
        return table.sort_index()


class Scorer:
    """Stance for every sentence, then agent for the hawkish and dovish ones."""

    def __init__(self):
        self.stance = Classifier(**config.STANCE_MODEL)
        self.agent = Classifier(**config.AGENT_MODEL)
        # Stored with every document, so a later model change is visible in the data.
        self.version = f"{self.stance.version} {self.agent.version}"

    def score(self, sentences: list[str]) -> pd.DataFrame:
        p = self.stance.predict(sentences)
        out = pd.DataFrame({"sentence": sentences, "stance": p.idxmax(axis=1),
                            "stance_prob": p.max(axis=1).astype(float), "agent": None})
        directional = out["stance"].isin(["hawkish", "dovish"])
        if directional.any():
            texts = [normalize(s) for s in out.loc[directional, "sentence"]]
            out.loc[directional, "agent"] = self.agent.predict(texts).idxmax(axis=1).to_numpy()
        return out
