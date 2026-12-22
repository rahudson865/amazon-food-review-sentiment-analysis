"""Train and compare text classifiers on rating-derived review labels."""

import argparse
import html
import json
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
SEED = 42
TEST_SIZE = 0.2
DATA_PATH = ROOT / "data" / "reviews.csv"

MODEL_NAMES = {
    "majority": "Majority baseline",
    "bow_nb": "Count Naive Bayes",
    "tfidf_nb": "TF-IDF Naive Bayes",
    "tfidf_logistic": "TF-IDF logistic regression",
    "balanced_logistic": "Balanced logistic regression",
    "complement_nb": "Complement Naive Bayes",
}


def normalize(value):
    """Decode HTML entities, remove markup, and normalize casing and whitespace."""
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(str(value))).lower().split())


def prepare(df, binary=True):
    """Remove invalid rows, same-text label conflicts, and duplicate review text."""
    d = df.dropna(subset=["Text", "Score"]).copy()
    d["text"] = d.Text.map(normalize)
    d = d[d.text.ne("") & d.Score.isin(range(1, 6))]
    if binary:
        d = d[d.Score.ne(3)].copy()
        d["label"] = (d.Score >= 4).astype(int)
    else:
        d["label"] = d.Score.astype(int)
    return d[d.groupby("text").label.transform("nunique").eq(1)].drop_duplicates("text")


def tfidf():
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=40000, sublinear_tf=True
    )


def build_models(task):
    """Keep feature extraction inside each training pipeline to avoid leakage."""
    if task not in {"binary", "ratings"}:
        raise ValueError(f"Unknown task: {task}")
    # liblinear is binary-only in current scikit-learn. Use a solver that
    # supports multinomial classification when predicting all five ratings.
    solver = "lbfgs" if task == "ratings" else "liblinear"
    models = {
        "majority": make_pipeline(
            CountVectorizer(max_features=1), DummyClassifier(strategy="most_frequent")
        ),
        "bow_nb": make_pipeline(
            CountVectorizer(min_df=3, max_features=40000), MultinomialNB()
        ),
        "tfidf_nb": make_pipeline(tfidf(), MultinomialNB()),
        "tfidf_logistic": make_pipeline(
            tfidf(), LogisticRegression(max_iter=300, solver=solver)
        ),
        "balanced_logistic": make_pipeline(
            tfidf(), LogisticRegression(max_iter=300, solver=solver, class_weight="balanced")
        ),
        "complement_nb": make_pipeline(tfidf(), ComplementNB()),
    }
    if task == "ratings":
        return {key: models[key] for key in ("majority", "tfidf_nb", "balanced_logistic")}
    return models


def save_results(results):
    (ROOT / "docs" / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def save_comparison(task, metrics):
    """Compare held-out accuracy, balanced accuracy, and macro F1."""
    scores = pd.DataFrame(metrics).T[["accuracy", "balanced_accuracy", "macro_f1"]].astype(float)
    scores.index = [MODEL_NAMES[key] for key in scores.index]
    scores.columns = ["Accuracy", "Balanced accuracy", "Macro F1"]
    fig, ax = plt.subplots(figsize=(10, 6 if task == "binary" else 4.2))
    scores.plot.barh(
        ax=ax, xlim=(0, 1), color=["#8DA9C5", "#365879", "#762B46"], width=0.77
    )
    ax.invert_yaxis()
    ax.set_title(
        "Binary sentiment: model comparison" if task == "binary" else "Five-class rating prediction: model comparison",
        fontsize=14, loc="left", pad=15,
    )
    ax.set_xlabel("Held-out score (0–1)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "visualizations" / f"{task}_comparison.png", dpi=150)
    plt.close(fig)


def main(path=DATA_PATH):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"Dataset not found: {path}\n"
            "Place the supplied CSV in data/reviews.csv, or set --data to the CSV's path."
        )
    for folder in ("docs", "visualizations", "models"):
        (ROOT / folder).mkdir(exist_ok=True)
    raw = pd.read_csv(path)
    required = {"Text", "Score"}
    if not required.issubset(raw.columns):
        raise SystemExit(f"The CSV must include these columns: {', '.join(sorted(required))}.")
    results = {}
    print(raw.shape, raw.Score.value_counts().to_dict(), flush=True)

    for task in ("binary", "ratings"):
        d = prepare(raw, task == "binary")
        x_train, x_test, y_train, y_test = train_test_split(
            d.text, d.label, test_size=TEST_SIZE, random_state=SEED, stratify=d.label
        )
        results[task] = {
            "rows": len(d),
            "train": len(x_train),
            "test": len(x_test),
            "models": {},
        }
        for name, model in build_models(task).items():
            model.fit(x_train, y_train)
            predictions = model.predict(x_test)
            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
                "macro_f1": f1_score(y_test, predictions, average="macro"),
                "report": classification_report(
                    y_test, predictions, output_dict=True, zero_division=0
                ),
            }
            if task == "binary":
                scores = model.predict_proba(x_test)[:, 1]
                metrics.update(
                    roc_auc=roc_auc_score(y_test, scores),
                    average_precision=average_precision_score(y_test, scores),
                )
            results[task]["models"][name] = metrics
            print(task, name, metrics["macro_f1"], flush=True)
            save_results(results)

            labels = [0, 1] if task == "binary" else list(range(1, 6))
            display = ["Negative", "Positive"] if task == "binary" else labels
            plot = ConfusionMatrixDisplay.from_predictions(
                y_test, predictions, labels=labels, display_labels=display, cmap="Blues"
            )
            plot.ax_.set_title(f"{task.title()}: {MODEL_NAMES[name]}", fontsize=11)
            plot.figure_.tight_layout()
            plot.figure_.savefig(ROOT / "visualizations" / f"{task}_{name}.png", dpi=150)
            plt.close(plot.figure_)
            if task == "binary" and name == "balanced_logistic":
                joblib.dump(model, ROOT / "models" / "sentiment.joblib", compress=3)

        save_comparison(task, results[task]["models"])

    save_results(results)
    print("\nTraining complete. See docs/results.json and visualizations/.", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to review CSV")
    main(parser.parse_args().data)
