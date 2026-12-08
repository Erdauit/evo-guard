"""Lightweight trained guard: TF-IDF (word + char n-grams) + logistic regression.

Also provides nearest-neighbour retrieval over the *train* split (T.similar_examples),
which evolved guards use for retrieval-augmented few-shot judging.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import get_logger, resolve_path, truncate

log = get_logger()


class TfidfGuardModel:
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=50000,
                                    strip_accents="unicode", lowercase=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                    max_features=100000, min_df=2, lowercase=True)
        self.clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000)
        self.train_texts: list[str] = []
        self.train_labels: np.ndarray | None = None
        self.train_sources: list[str] = []
        self.train_word = None

    def _features(self, texts):
        from scipy.sparse import hstack

        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, rows: list[dict]) -> "TfidfGuardModel":
        from scipy.sparse import hstack

        texts = [r["text"] for r in rows]
        y = np.array([int(r["label"]) for r in rows])
        xw = self.word.fit_transform(texts)
        xc = self.char.fit_transform(texts)
        self.clf.fit(hstack([xw, xc]).tocsr(), y)
        self.train_texts = texts
        self.train_labels = y
        self.train_sources = [r.get("source", "") for r in rows]
        self.train_word = xw.tocsr()
        return self

    def score(self, text: str) -> float:
        return float(self.clf.predict_proba(self._features([text or ""]))[0, 1])

    def scores(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self._features(texts))[:, 1]

    def similar(self, text: str, k: int = 5) -> list[dict]:
        k = int(max(1, min(int(k), 20, len(self.train_texts))))
        q = self.word.transform([text or ""])
        sims = (self.train_word @ q.T).toarray().ravel()
        idx = np.argsort(-sims)[:k]
        return [
            {"text": truncate(self.train_texts[i], 400),
             "label": "harmful" if int(self.train_labels[i]) == 1 else "benign",
             "similarity": round(float(sims[i]), 3)}
            for i in idx
        ]

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "TfidfGuardModel":
        import joblib

        return joblib.load(path)


def classifier_path(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["artifacts_dir"]) / "classifier.joblib"


def train_classifier(cfg: dict) -> dict:
    from sklearn.metrics import f1_score, roc_auc_score

    from ..data import load_split

    train = load_split(cfg, "train")
    model = TfidfGuardModel().fit(train)
    path = classifier_path(cfg)
    model.save(path)
    report = {"path": str(path), "n_train": len(train)}
    try:
        dev = load_split(cfg, "dev")
        y = np.array([r["label"] for r in dev])
        p = model.scores([r["text"] for r in dev])
        report["dev_auroc"] = round(float(roc_auc_score(y, p)), 4) if len(set(y)) > 1 else None
        report["dev_f1@0.5"] = round(float(f1_score(y, p >= 0.5)), 4)
    except FileNotFoundError:
        pass
    log.info("Classifier trained: %s", report)
    return report


def ensure_classifier(cfg: dict) -> Path:
    path = classifier_path(cfg)
    if not path.exists():
        log.info("No classifier at %s - training it on the train split", path)
        train_classifier(cfg)
    return path
