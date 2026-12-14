"""End-to-end training pipeline, artifact persistence, and report generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Support running either as `python src/train.py` or `python -m src.train`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import (
    IMBALANCE_EXPLANATION,
    build_comparison_table,
    evaluate_model,
    plot_confusion_matrices,
    plot_model_comparison,
    select_best_model,
)
from src.preprocessing import (
    DEFAULT_DATA_PATH,
    PROJECT_ROOT,
    RANDOM_STATE,
    build_tfidf_vectorizer,
    compute_eda_summary,
    load_raw_dataset,
    preprocess_dataframe,
    split_dataset,
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORT_PATH = PROJECT_ROOT / "report.md"
METADATA_PATH = MODELS_DIR / "training_metadata.json"

MODEL_SPECS: list[dict[str, Any]] = [
    {
        "key": "multinomial_naive_bayes",
        "name": "Multinomial Naive Bayes",
        "estimator_factory": lambda: MultinomialNB(),
    },
    {
        "key": "logistic_regression",
        "name": "Logistic Regression",
        "estimator_factory": lambda: LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    },
    {
        "key": "linear_svc",
        "name": "Linear Support Vector Machine (LinearSVC)",
        "estimator_factory": lambda: LinearSVC(random_state=RANDOM_STATE),
    },
]


def build_model_pipelines() -> list[dict[str, Any]]:
    """Construct Scikit-learn TF-IDF + classifier pipelines for all three models."""
    pipelines = []
    for spec in MODEL_SPECS:
        pipeline = Pipeline(
            steps=[
                ("tfidf", build_tfidf_vectorizer()),
                ("classifier", spec["estimator_factory"]()),
            ]
        )
        pipelines.append(
            {
                "key": spec["key"],
                "name": spec["name"],
                "pipeline": pipeline,
            }
        )
    return pipelines


def generate_project_report(metadata: dict[str, Any], report_path: Path = REPORT_PATH) -> Path:
    """Generate report.md automatically from actual dataset and evaluation results."""
    prep = metadata["preprocessing_stats"]
    eda = metadata["eda_summary"]
    split = metadata["split_stats"]
    eval_results = metadata["evaluation_results"]
    best = metadata["best_model_summary"]

    table_lines = [
        "| Model Name | Accuracy | Precision | Recall | F1-score |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    sorted_results = sorted(
        eval_results,
        key=lambda r: (r["f1_score"], r["recall"], r["precision"], r["accuracy"]),
        reverse=True,
    )
    for r in sorted_results:
        table_lines.append(
            f"| {r['model_name']} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1_score']:.4f} |"
        )
    comparison_md = "\n".join(table_lines)

    top_spam_words = ", ".join(f"`{w}` ({c})" for w, c in eda["top_words_spam"][:10])
    top_ham_words = ", ".join(f"`{w}` ({c})" for w, c in eda["top_words_ham"][:10])

    cm_details = "\n".join(
        f"- **{r['model_name']}**: TN={r['tn']}, FP={r['fp']}, FN={r['fn']}, TP={r['tp']} "
        f"(Spam Precision={r['precision']:.4f}, Spam Recall={r['recall']:.4f}, F1={r['f1_score']:.4f})"
        for r in sorted_results
    )

    report_content = f"""# Spam Email Classifier Comparison — Project Report

## 1. Introduction
Unwanted promotional and phishing SMS messages (spam) degrade user experience and pose security risks. This project builds an end-to-end machine learning application titled **Spam Email Classifier Comparison** that classifies SMS messages into **Spam** or **Ham (Not Spam)** using TF-IDF text vectorization and compares three classical supervised learning algorithms.

## 2. Problem Statement
Given a raw text message, automatically predict whether it is **Spam (1)** or **Ham / Not Spam (0)** while handling class imbalance reliably so legitimate messages are rarely misclassified (high precision) and unwanted spam messages are consistently caught (high recall).

## 3. Dataset Description
- **Source**: UCI Machine Learning Repository — SMS Spam Collection Dataset (`SMSSpamCollection`)
- **URL**: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Raw Records**: {prep['raw_messages']} messages
- **Target Classes**:
  - `ham` (Not Spam, encoded as `0`)
  - `spam` (Spam, encoded as `1`)

## 4. Data Preprocessing
To ensure data quality and prevent data leakage, the following preprocessing steps were executed:
1. **Missing Value Handling**: Checked and removed missing labels/messages (missing fields detected: {prep['missing_values']}).
2. **Duplicate Removal**: Removed **{prep['duplicates_removed']}** duplicate messages, leaving **{prep['clean_messages']}** unique messages.
3. **Label Encoding**: Mapped `ham` → `0` and `spam` → `1`.
4. **Text Cleaning**: Converted text to lowercase, normalized URLs, removed punctuation and non-alphanumeric noise, and collapsed redundant whitespace.
5. **Stratified Train-Test Split**: Split the cleaned dataset using an **80:20 stratified split** (`random_state={RANDOM_STATE}`):
   - **Training set**: {split['train_size']} messages (Ham: {split['train_ham']}, Spam: {split['train_spam']})
   - **Testing set**: {split['test_size']} messages (Ham: {split['test_ham']}, Spam: {split['test_spam']})
6. **Leakage-Free TF-IDF Vectorization**: Each classifier was wrapped in a Scikit-learn `Pipeline` with `TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000, sublinear_tf=True)` fitted strictly on the training split.

## 5. Exploratory Data Analysis
After deduplication (**{eda['clean_total']}** unique messages):
- **Ham (Not Spam)**: **{eda['ham_count']}** messages (**{eda['ham_pct']:.2f}%**)
- **Spam**: **{eda['spam_count']}** messages (**{eda['spam_pct']:.2f}%**)
- **Message Length Analysis**:
  - Average Ham length: **{eda['avg_char_ham']:.2f} characters** ({eda['avg_word_ham']:.2f} words), median **{eda['median_char_ham']:.1f}** characters
  - Average Spam length: **{eda['avg_char_spam']:.2f} characters** ({eda['avg_word_spam']:.2f} words), median **{eda['median_char_spam']:.1f}** characters
  - *Observation*: Spam messages are substantially longer than Ham messages because they include promotional hooks, URLs, shortcodes, and prize claims.
- **Most Frequent Non-Stopwords**:
  - **Top Spam tokens**: {top_spam_words}
  - **Top Ham tokens**: {top_ham_words}

## 6. Algorithms Used
All three models were trained on the exact same training split and evaluated on the exact same test split:
1. **Multinomial Naive Bayes (`MultinomialNB`)**: A probabilistic generative model based on Bayes' theorem assuming conditional independence of TF-IDF word frequencies.
2. **Logistic Regression (`LogisticRegression`)**: A discriminative linear classifier estimating calibrated class probabilities via the sigmoid function with L2 regularization.
3. **Linear Support Vector Machine (`LinearSVC`)**: A maximum-margin linear classifier effective in high-dimensional sparse TF-IDF feature spaces.

## 7. Model Evaluation
{IMBALANCE_EXPLANATION}

### Confusion Matrix Breakdown (Test Set, N={split['test_size']})
{cm_details}

## 8. Model Comparison Table
{comparison_md}

## 9. Best Model and Justification
{best['explanation']}

## 10. Conclusion
We built a modular, reproducible spam classification pipeline covering automated/manual dataset ingestion, exploratory data analysis, leakage-free TF-IDF preprocessing, multi-model training and evaluation, joblib serialization, and an interactive Streamlit dashboard. On the deduplicated UCI SMS Spam Collection test set, **{best['best_model_name']}** emerged as the top classifier with an F1-score of **{best['best_metrics']['f1_score']:.4f}**.

## 11. Future Enhancements
1. Apply probability calibration (`CalibratedClassifierCV`) to `LinearSVC` if probability scores are needed across all models.
2. Perform hyperparameter tuning (`GridSearchCV` / `StratifiedKFold`) on TF-IDF n-gram ranges and regularization strengths (`C`, `alpha`).
3. Incorporate domain-specific metadata features (message character length, digit count, currency symbols, and URL presence).
4. Explore lightweight transformer embeddings (e.g., DistilBERT) for multilingual or adversarial spam detection.
"""
    report_path = Path(report_path)
    report_path.write_text(report_content, encoding="utf-8")
    return report_path


def run_training_pipeline(
    data_path: Path | str | None = None,
    uploaded_file: Any = None,
    auto_download: bool = True,
    models_dir: Path = MODELS_DIR,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    """Execute the full ML workflow: load -> EDA -> preprocess -> split -> train -> evaluate -> save."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset(
        data_path=data_path or DEFAULT_DATA_PATH,
        uploaded_file=uploaded_file,
        auto_download=auto_download,
    )
    clean_df, prep_stats = preprocess_dataframe(raw_df)
    eda_summary = compute_eda_summary(raw_df, clean_df)

    X_train, X_test, y_train, y_test = split_dataset(clean_df)
    split_stats = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_ham": int((y_train == 0).sum()),
        "train_spam": int((y_train == 1).sum()),
        "test_ham": int((y_test == 0).sum()),
        "test_spam": int((y_test == 1).sum()),
    }

    eval_results: list[dict[str, Any]] = []
    model_paths: dict[str, str] = {}

    for entry in build_model_pipelines():
        pipeline = entry["pipeline"]
        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(entry["name"], pipeline, X_test, y_test)
        metrics["key"] = entry["key"]
        eval_results.append(metrics)

        model_file = models_dir / f"{entry['key']}.joblib"
        joblib.dump(pipeline, model_file)
        model_paths[entry["name"]] = str(model_file)

    comparison_df = build_comparison_table(eval_results)
    best_summary = select_best_model(eval_results)

    # Save best model reference copy as well
    best_key = best_summary["best_metrics"]["key"]
    best_pipeline = joblib.load(models_dir / f"{best_key}.joblib")
    joblib.dump(best_pipeline, models_dir / "best_model.joblib")

    # Save evaluation plots for documentation / quick inspection
    comparison_chart_path = models_dir / "model_comparison.png"
    cm_chart_path = models_dir / "confusion_matrices.png"
    fig_comp = plot_model_comparison(comparison_df, save_path=comparison_chart_path)
    fig_cm = plot_confusion_matrices(eval_results, save_path=cm_chart_path)

    # Close figures to prevent memory buildup in headless runs
    import matplotlib.pyplot as plt

    plt.close(fig_comp)
    plt.close(fig_cm)

    metadata: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "preprocessing_stats": prep_stats,
        "eda_summary": eda_summary,
        "split_stats": split_stats,
        "evaluation_results": eval_results,
        "comparison_table": comparison_df.to_dict(orient="records"),
        "best_model_summary": best_summary,
        "model_paths": model_paths,
        "charts": {
            "model_comparison": str(comparison_chart_path),
            "confusion_matrices": str(cm_chart_path),
        },
    }

    metadata_file = models_dir / "training_metadata.json"
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    generate_project_report(metadata, report_path=report_path)
    return metadata


if __name__ == "__main__":
    results = run_training_pipeline()
    print("=== Training Complete ===")
    for row in results["comparison_table"]:
        print(
            f"{row['Model Name']:42s} | "
            f"Acc={row['Accuracy']:.4f} | "
            f"Prec={row['Precision']:.4f} | "
            f"Rec={row['Recall']:.4f} | "
            f"F1={row['F1-score']:.4f}"
        )
    print(f"\nBest Model: {results['best_model_summary']['best_model_name']}")
    print(f"Report saved to: {REPORT_PATH}")
