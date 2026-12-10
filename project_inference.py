"""Inference helpers for Part A (Medical Cost Regression) and Part C (SMS Spam Text).

Provides path resolution that works both inside part_b_images/ and from a unified
ML_Project/ repository root containing part_a_regression/, part_b_images/, and part_c_text/.
"""

import os
import re
import string
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning


# Exact NLTK English stopword set minus {'not', 'no', 'nor'} (matches Part C notebook Cell 19).
_PART_C_STOPWORDS = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "you're",
    "you've", "you'll", "you'd", "your", "yours", "yourself", "yourselves", "he",
    "him", "his", "himself", "she", "she's", "her", "hers", "herself", "it",
    "it's", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "that'll", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and",
    "but", "if", "or", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "only", "own",
    "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
    "don", "don't", "should", "should've", "now", "d", "ll", "m", "o", "re",
    "ve", "y", "ain", "aren", "aren't", "couldn", "couldn't", "didn", "didn't",
    "doesn", "doesn't", "hadn", "hadn't", "hasn", "hasn't", "haven", "haven't",
    "isn", "isn't", "ma", "mightn", "mightn't", "mustn", "mustn't", "needn",
    "needn't", "shan", "shan't", "shouldn", "shouldn't", "wasn", "wasn't",
    "weren", "weren't", "won", "won't", "wouldn", "wouldn't",
})

_PUNCT_PATTERN = re.compile("[" + re.escape(string.punctuation) + "]")
_HTML_PATTERN = re.compile(r"<.*?>")
_DIGIT_PATTERN = re.compile(r"\d+")


def _first_dir_with_file(candidates, marker_files):
    for path in candidates:
        if path.is_dir() and any((path / marker).is_file() for marker in marker_files):
            return path
    return None


def _load_first_existing(base_dir: Path, filenames):
    for name in filenames:
        candidate = base_dir / name
        if candidate.is_file():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InconsistentVersionWarning)
                return joblib.load(candidate)
    raise FileNotFoundError(
        f"None of {list(filenames)} found inside {base_dir}"
    )


def resolve_project_paths(base_dir=None):
    """Locate Part A, Part B, and Part C folders across subfolder or flat-root layouts."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent

    part_a = _first_dir_with_file(
        [
            root / "part_a_regression",
            root / "ML_Project-part-a-regression",
            root / "part_a",
            root,
        ],
        ["models/insurance_lr.joblib"],
    )

    part_b = None
    for candidate in (root / "part_b_images", root):
        if candidate.is_dir() and (candidate / "models_part_b_v3").is_dir():
            part_b = candidate
            break

    part_c = _first_dir_with_file(
        [
            root / "part_c_text",
            root / "ML_Project-part-c-text",
            root / "part_c",
            root,
        ],
        [
            "models/voting_classifier_model (6).pkl",
            "models/voting_classifier_model.pkl",
            "models/logistic_regression_model (4).pkl",
            "models/logistic_regression_model.pkl",
        ],
    )

    return {"part_a": part_a, "part_b": part_b, "part_c": part_c}


class InsurancePredictor:
    """Loads saved Part A pipelines for medical insurance charge regression."""

    SEX_OPTIONS = ("female", "male")
    SMOKER_OPTIONS = ("no", "yes")
    REGION_OPTIONS = ("northeast", "northwest", "southeast", "southwest")

    METRICS = {
        "Linear Regression": {"MAE": 4057.16, "RMSE": 6118.40, "R2": 0.781},
        "KNN Regressor": {"MAE": 3737.92, "RMSE": 6745.61, "R2": 0.733},
    }

    def __init__(self, part_a_dir: Path):
        self.part_a_dir = Path(part_a_dir)
        models_dir = self.part_a_dir / "models"
        self.lr_model = _load_first_existing(models_dir, ["insurance_lr.joblib"])
        self.knn_model = _load_first_existing(models_dir, ["insurance_knn.joblib"])
        self._sample_df = None

    def sample_case(self):
        """Return a random row from insurance.csv (or a fallback example)."""
        csv_path = self.part_a_dir / "insurance.csv"
        if csv_path.is_file():
            if self._sample_df is None:
                self._sample_df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
            row = self._sample_df.sample(n=1).iloc[0]
            return {
                "age": int(row["age"]),
                "sex": str(row["sex"]),
                "bmi": float(row["bmi"]),
                "children": int(row["children"]),
                "smoker": str(row["smoker"]),
                "region": str(row["region"]),
                "actual_charges": float(row["charges"]),
            }
        return {
            "age": 33,
            "sex": "male",
            "bmi": 28.5,
            "children": 1,
            "smoker": "no",
            "region": "southeast",
            "actual_charges": None,
        }

    def predict(self, age: int, sex: str, bmi: float, children: int, smoker: str, region: str):
        """Predict medical insurance charges using Linear Regression and KNN."""
        if age <= 0 or age > 120:
            raise ValueError("Age must be between 1 and 120.")
        if bmi <= 5 or bmi > 100:
            raise ValueError("BMI must be between 5 and 100.")
        if children < 0 or children > 20:
            raise ValueError("Children must be between 0 and 20.")
        if sex not in self.SEX_OPTIONS:
            raise ValueError(f"Sex must be one of {self.SEX_OPTIONS}.")
        if smoker not in self.SMOKER_OPTIONS:
            raise ValueError(f"Smoker must be one of {self.SMOKER_OPTIONS}.")
        if region not in self.REGION_OPTIONS:
            raise ValueError(f"Region must be one of {self.REGION_OPTIONS}.")

        row_df = pd.DataFrame([{
            "age": int(age),
            "sex": sex,
            "bmi": float(bmi),
            "children": int(children),
            "smoker": smoker,
            "region": region,
        }])

        lr_pred = float(self.lr_model.predict(row_df)[0])
        knn_pred = float(self.knn_model.predict(row_df)[0])
        return {
            "Linear Regression": lr_pred,
            "KNN Regressor": knn_pred,
        }


class SpamPredictor:
    """Loads saved Part C TF-IDF vectorizer and classifiers for SMS spam detection."""

    METRICS = {
        "Voting Classifier": {"Accuracy": 0.9720, "F1": 0.8824},
        "Logistic Regression": {"Accuracy": 0.9720, "F1": 0.8824},
        "Linear SVM": {"Accuracy": 0.9720, "F1": 0.8824},
    }

    SAMPLE_SPAM = (
        "URGENT! You have won a FREE $1,000 gift voucher. "
        "Reply CLAIM or call 0800123456 now to collect your prize!"
    )
    SAMPLE_HAM = (
        "Hey, are we still meeting after class today? "
        "Please let me know if you are not coming."
    )

    def __init__(self, part_c_dir: Path):
        self.part_c_dir = Path(part_c_dir)
        models_dir = self.part_c_dir / "models"
        self.vectorizer = _load_first_existing(
            models_dir,
            [
                "tfidf_vectorizer (2).pkl",
                "tfidf_vectorizer.pkl",
                "tfidf_vectorizer_svm (2).pkl",
                "tfidf_vectorizer_svm.pkl",
            ],
        )
        self.lr_model = _load_first_existing(
            models_dir,
            ["logistic_regression_model (4).pkl", "logistic_regression_model.pkl"],
        )
        self.svm_model = _load_first_existing(
            models_dir,
            ["linear_svm_model (3).pkl", "linear_svm_model.pkl"],
        )
        self.voting_model = _load_first_existing(
            models_dir,
            ["voting_classifier_model (6).pkl", "voting_classifier_model.pkl"],
        )

    @staticmethod
    def clean_text(message: str) -> str:
        """Apply the exact Part C cleaning pipeline before TF-IDF transform."""
        text = message.lower()
        text = _HTML_PATTERN.sub("", text)
        text = _PUNCT_PATTERN.sub(" ", text)
        text = _DIGIT_PATTERN.sub("", text)
        tokens = [w for w in text.split() if w not in _PART_C_STOPWORDS]
        return " ".join(tokens)

    def predict(self, message: str):
        """Classify an SMS message using Voting, Logistic Regression, and Linear SVM."""
        if not message or not message.strip():
            raise ValueError("Please enter a message to classify.")

        cleaned = self.clean_text(message)
        features = self.vectorizer.transform([cleaned])

        lr_probs = self.lr_model.predict_proba(features)[0]
        lr_classes = list(self.lr_model.classes_)
        lr_idx = int(np.argmax(lr_probs))

        svm_label = str(self.svm_model.predict(features)[0])
        svm_margin = float(self.svm_model.decision_function(features)[0])
        voting_label = str(self.voting_model.predict(features)[0])

        return {
            "cleaned_text": cleaned,
            "vocab_hits": int(features.nnz),
            "Voting Classifier": {
                "label": voting_label,
            },
            "Logistic Regression": {
                "label": str(lr_classes[lr_idx]),
                "confidence": float(lr_probs[lr_idx]),
                "probs": {str(c): float(p) for c, p in zip(lr_classes, lr_probs)},
            },
            "Linear SVM": {
                "label": svm_label,
                "margin": svm_margin,
            },
        }
