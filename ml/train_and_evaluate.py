import csv
import json
import math
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.recommender import build_role_model, recommend_jobs  # noqa: E402

DATASET = BACKEND / "app" / "data" / "role_training.csv"
RANKING_QUERIES = ROOT / "ml" / "datasets" / "ranking_eval.json"
OUTPUT = ROOT / "ml" / "reports" / "latest.json"


def ndcg_at_k(relevance: list[int], k: int) -> float:
    actual = sum(value / math.log2(index + 2) for index, value in enumerate(relevance[:k]))
    ideal_values = sorted(relevance, reverse=True)[:k]
    ideal = sum(value / math.log2(index + 2) for index, value in enumerate(ideal_values))
    return actual / ideal if ideal else 0.0


def main() -> None:
    with DATASET.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    texts = [row["text"] for row in rows]
    labels = [row["role_family"] for row in rows]
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    model = build_role_model(x_train, y_train)
    predicted = model.predict(x_test)

    baseline_vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", stop_words="english", ngram_range=(1, 2)
    )
    train_matrix = baseline_vectorizer.fit_transform(x_train)
    test_matrix = baseline_vectorizer.transform(x_test)
    similarities = test_matrix @ train_matrix.T
    nearest_indices = similarities.argmax(axis=1).A.ravel()
    baseline_predictions = [y_train[index] for index in nearest_indices]

    labels_sorted = sorted(set(labels))
    model_report = classification_report(
        y_test, predicted, labels=labels_sorted, output_dict=True, zero_division=0
    )
    baseline_report = classification_report(
        y_test, baseline_predictions, labels=labels_sorted, output_dict=True, zero_division=0
    )

    queries = json.loads(RANKING_QUERIES.read_text(encoding="utf-8"))
    ndcgs = []
    for query in queries:
        result = recommend_jobs(query["resume"])
        relevant_families = set(query["relevant_role_families"])
        relevance = [
            int(job["role_family"] in relevant_families)
            for job in result["recommendations"]
        ]
        ndcgs.append(ndcg_at_k(relevance, 5))

    report = {
        "dataset": {
            "path": str(DATASET.relative_to(ROOT)),
            "examples": len(rows),
            "role_families": labels_sorted,
            "evaluation": "stratified 80/20 holdout; random_state=42",
            "provenance": "Small, hand-authored illustrative examples; not a production or representative labor-market dataset.",
        },
        "role_classifier": {
            "model": "TF-IDF word and bigram features + LogisticRegression",
            "test_examples": len(y_test),
            "accuracy": accuracy_score(y_test, predicted),
            "macro_precision": model_report["macro avg"]["precision"],
            "macro_recall": model_report["macro avg"]["recall"],
            "macro_f1": model_report["macro avg"]["f1-score"],
            "per_role": {
                role: {
                    "precision": model_report[role]["precision"],
                    "recall": model_report[role]["recall"],
                    "f1": model_report[role]["f1-score"],
                    "support": model_report[role]["support"],
                }
                for role in labels_sorted
            },
        },
        "tfidf_nearest_example_baseline": {
            "model": "TF-IDF cosine nearest labeled training example",
            "accuracy": accuracy_score(y_test, baseline_predictions),
            "macro_f1": baseline_report["macro avg"]["f1-score"],
        },
        "job_ranking": {
            "queries": len(queries),
            "metric": "NDCG@5",
            "mean": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
            "per_query": {
                query["name"]: value for query, value in zip(queries, ndcgs, strict=True)
            },
            "provenance": "Hand-labeled role-family relevance on a ten-item illustrative job catalog.",
        },
        "limitations": [
            "These small, hand-authored datasets are smoke-test benchmarks, not evidence of real-world accuracy.",
            "Job listings are curated demo examples, not current or externally sourced vacancies.",
            "The classifier predicts broad role-family text patterns and must not be used as a hiring decision.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
