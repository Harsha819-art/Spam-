"""Interactive Streamlit dashboard for Spam Email Classifier Comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.evaluate import (
    IMBALANCE_EXPLANATION,
    build_comparison_table,
    plot_confusion_matrices,
    plot_model_comparison,
)
from src.predict import load_saved_model, load_training_metadata, predict_message
from src.preprocessing import (
    DEFAULT_DATA_PATH,
    compute_eda_summary,
    download_dataset,
    get_top_words,
    load_raw_dataset,
    parse_messages_for_prediction,
    preprocess_dataframe,
)
from src.train import METADATA_PATH, MODELS_DIR, run_training_pipeline

st.set_page_config(
    page_title="Spam Email Classifier Comparison",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        color: #ffffff;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 1rem;
    }
    .verdict-spam {
        background-color: #fef2f2;
        border-left: 6px solid #dc2626;
        padding: 1.2rem 1.4rem;
        border-radius: 8px;
        color: #7f1d1d;
    }
    .verdict-ham {
        background-color: #f0fdf4;
        border-left: 6px solid #16a34a;
        padding: 1.2rem 1.4rem;
        border-radius: 8px;
        color: #14532d;
    }
    .best-model-box {
        background-color: #eff6ff;
        border-left: 6px solid #2563eb;
        padding: 1.1rem 1.4rem;
        border-radius: 8px;
        color: #1e3a8a;
        margin-bottom: 1rem;
    }
    .workflow-step {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.65rem 1rem;
        text-align: center;
        font-weight: 600;
        color: #0f172a;
        margin: 0.25rem auto;
        max-width: 420px;
    }
    .workflow-arrow {
        text-align: center;
        font-size: 1.2rem;
        color: #475569;
        line-height: 1.1;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_cached_datasets(data_path_str: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Load and preprocess the on-disk dataset with caching."""
    raw_df = load_raw_dataset(data_path=Path(data_path_str), auto_download=False)
    clean_df, prep_stats = preprocess_dataframe(raw_df)
    return raw_df, clean_df, prep_stats


def ensure_artifacts_ready(uploaded_file: Any = None) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict[str, Any] | None, str | None]:
    """Ensure dataset and trained models exist; handle manual upload or download errors cleanly."""
    if uploaded_file is not None:
        try:
            raw_df = load_raw_dataset(uploaded_file=uploaded_file, auto_download=False)
            clean_df, _ = preprocess_dataframe(raw_df)
            if METADATA_PATH.exists():
                metadata = load_training_metadata(MODELS_DIR)
            else:
                metadata = None
            return raw_df, clean_df, metadata, None
        except Exception as exc:  # noqa: BLE001
            return None, None, None, f"Failed to parse uploaded dataset: {exc}"

    if not DEFAULT_DATA_PATH.exists():
        try:
            download_dataset(DEFAULT_DATA_PATH)
        except Exception as exc:  # noqa: BLE001
            return None, None, None, str(exc)

    try:
        raw_df, clean_df, _ = load_cached_datasets(str(DEFAULT_DATA_PATH))
    except Exception as exc:  # noqa: BLE001
        return None, None, None, f"Error loading dataset: {exc}"

    if not METADATA_PATH.exists():
        try:
            metadata = run_training_pipeline(data_path=DEFAULT_DATA_PATH, auto_download=False)
        except Exception as exc:  # noqa: BLE001
            return raw_df, clean_df, None, f"Error running training pipeline: {exc}"
    else:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    return raw_df, clean_df, metadata, None


def render_home_page(raw_df: pd.DataFrame, clean_df: pd.DataFrame, metadata: dict[str, Any]) -> None:
    """Render Section A: Home Dashboard."""
    st.markdown(
        """
        <div class="main-header">
            <h1>🛡️ Spam Email Classifier Comparison</h1>
            <p>End-to-End SMS Spam Detection &amp; Multi-Model Evaluation Dashboard using TF-IDF and Scikit-learn</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    eda = metadata["eda_summary"]
    prep = metadata["preprocessing_stats"]
    best = metadata["best_model_summary"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Unique Messages Analyzed", f"{eda['clean_total']:,}", f"Raw: {prep['raw_messages']:,}")
    col2.metric("Ham (Not Spam)", f"{eda['ham_count']:,}", f"{eda['ham_pct']:.2f}%")
    col3.metric("Spam Messages", f"{eda['spam_count']:,}", f"{eda['spam_pct']:.2f}%")
    col4.metric(
        "Best Classifier",
        best["best_model_name"].replace("Linear Support Vector Machine (LinearSVC)", "LinearSVC"),
        f"F1: {best['best_metrics']['f1_score']:.4f}",
    )

    st.divider()

    left, right = st.columns([1.15, 1.0])
    with left:
        st.subheader("Spam vs. Ham Distribution")
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        counts = clean_df["label"].value_counts().reindex(["ham", "spam"]).fillna(0)
        colors = ["#16a34a", "#dc2626"]
        bars = ax.bar(["Ham (Not Spam)", "Spam"], counts.values, color=colors, width=0.55)
        ax.set_ylabel("Number of Messages")
        ax.set_title("Class Distribution (Deduplicated Dataset)", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar in bars:
            height = bar.get_height()
            pct = (height / len(clean_df)) * 100 if len(clean_df) else 0
            ax.annotate(
                f"{int(height):,} ({pct:.1f}%)",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontweight="bold",
            )
        ax.set_ylim(0, max(counts.values) * 1.15 if len(counts) else 10)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Class Proportion Overview")
        fig2, ax2 = plt.subplots(figsize=(5.5, 4.0))
        ax2.pie(
            [eda["ham_count"], eda["spam_count"]],
            labels=[f"Ham ({eda['ham_pct']:.1f}%)", f"Spam ({eda['spam_pct']:.1f}%)"],
            colors=["#22c55e", "#ef4444"],
            startangle=140,
            wedgeprops={"width": 0.45, "edgecolor": "white"},
            textprops={"fontsize": 11, "weight": "bold"},
        )
        ax2.set_title("Dataset Class Imbalance", fontweight="bold")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("Dataset Preview (First 5 Records)")
    st.dataframe(raw_df.head(5), width="stretch")

    split = metadata["split_stats"]
    st.info(
        f"**Preprocessing & Split Summary:** Loaded **{prep['raw_messages']:,}** raw messages, "
        f"removed **{prep['duplicates_removed']:,}** duplicate messages and **{prep['missing_values']}** missing entries, "
        f"retaining **{prep['clean_messages']:,}** unique messages. "
        f"Split 80:20 stratified into **{split['train_size']:,}** training samples and **{split['test_size']:,}** test samples."
    )


def render_data_analysis_page(raw_df: pd.DataFrame, clean_df: pd.DataFrame, metadata: dict[str, Any]) -> None:
    """Render Section B: Data Analysis."""
    st.title("📊 Exploratory Data Analysis")
    st.write("Inspect message distributions, character/word lengths, and most frequent keywords across Spam and Ham SMS messages.")

    eda = compute_eda_summary(raw_df, clean_df, top_n=25)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Ham Length (chars)", f"{eda['avg_char_ham']:.1f}", f"{eda['avg_word_ham']:.1f} words")
    c2.metric("Avg Spam Length (chars)", f"{eda['avg_char_spam']:.1f}", f"{eda['avg_word_spam']:.1f} words")
    c3.metric("Median Ham Length", f"{eda['median_char_ham']:.0f} chars")
    c4.metric("Median Spam Length", f"{eda['median_char_spam']:.0f} chars")

    st.subheader("1. Message Length Distribution (Characters & Words)")
    col_a, col_b = st.columns(2)

    with col_a:
        fig_hist, ax_hist = plt.subplots(figsize=(6.5, 4.2))
        ham_chars = clean_df[clean_df["label_num"] == 0]["char_length"]
        spam_chars = clean_df[clean_df["label_num"] == 1]["char_length"]
        sns.histplot(ham_chars, bins=40, color="#16a34a", alpha=0.55, label="Ham", kde=True, ax=ax_hist)
        sns.histplot(spam_chars, bins=40, color="#dc2626", alpha=0.65, label="Spam", kde=True, ax=ax_hist)
        ax_hist.set_xlim(0, min(400, int(clean_df["char_length"].quantile(0.99)) + 20))
        ax_hist.set_title("Character Length Distribution: Spam vs. Ham", fontweight="bold")
        ax_hist.set_xlabel("Message Length (characters)")
        ax_hist.set_ylabel("Frequency")
        ax_hist.legend()
        fig_hist.tight_layout()
        st.pyplot(fig_hist)
        plt.close(fig_hist)

    with col_b:
        fig_box, ax_box = plt.subplots(figsize=(6.0, 4.2))
        plot_df = clean_df.copy()
        plot_df["Class"] = plot_df["label"].map({"ham": "Ham (Not Spam)", "spam": "Spam"})
        sns.boxplot(
            data=plot_df,
            x="Class",
            y="word_length",
            hue="Class",
            palette={"Ham (Not Spam)": "#22c55e", "Spam": "#ef4444"},
            legend=False,
            ax=ax_box,
        )
        ax_box.set_ylim(0, min(80, int(clean_df["word_length"].quantile(0.99)) + 5))
        ax_box.set_title("Word Count Comparison by Class", fontweight="bold")
        ax_box.set_xlabel("Message Class")
        ax_box.set_ylabel("Word Count")
        fig_box.tight_layout()
        st.pyplot(fig_box)
        plt.close(fig_box)

    st.subheader("2. Most Frequent Words in Spam vs. Ham")
    top_n = st.slider("Number of top words to display", min_value=5, max_value=25, value=12, step=1)

    top_spam = get_top_words(clean_df[clean_df["label_num"] == 1]["cleaned_message"], top_n=top_n)
    top_ham = get_top_words(clean_df[clean_df["label_num"] == 0]["cleaned_message"], top_n=top_n)

    w_col1, w_col2 = st.columns(2)
    with w_col1:
        spam_words_df = pd.DataFrame(top_spam, columns=["Word", "Count"])
        fig_sw, ax_sw = plt.subplots(figsize=(6.2, 4.6))
        if not spam_words_df.empty:
            sns.barplot(data=spam_words_df, x="Count", y="Word", color="#dc2626", ax=ax_sw)
        ax_sw.set_title(f"Top {top_n} Words in Spam Messages", fontweight="bold")
        fig_sw.tight_layout()
        st.pyplot(fig_sw)
        plt.close(fig_sw)

    with w_col2:
        ham_words_df = pd.DataFrame(top_ham, columns=["Word", "Count"])
        fig_hw, ax_hw = plt.subplots(figsize=(6.2, 4.6))
        if not ham_words_df.empty:
            sns.barplot(data=ham_words_df, x="Count", y="Word", color="#16a34a", ax=ax_hw)
        ax_hw.set_title(f"Top {top_n} Words in Ham Messages", fontweight="bold")
        fig_hw.tight_layout()
        st.pyplot(fig_hw)
        plt.close(fig_hw)

    st.subheader("3. Key Observations")
    st.markdown(
        f"""
        - **Class Imbalance:** Only **{eda['spam_pct']:.2f}%** of deduplicated messages are Spam compared to **{eda['ham_pct']:.2f}%** Ham.
        - **Message Length Signal:** Spam messages average **{eda['avg_char_spam']:.1f} characters** ({eda['avg_word_spam']:.1f} words), noticeably longer than Ham messages at **{eda['avg_char_ham']:.1f} characters** ({eda['avg_word_ham']:.1f} words), because promotional spam contains calls-to-action, contact numbers, and reward descriptions.
        - **Vocabulary Separation:** Spam messages heavily feature commercial and urgency keywords (e.g., `free`, `txt`, `claim`, `win`, `prize`, `call`), whereas Ham messages use conversational words (`ok`, `ll`, `gt`, `lt`, `come`, `know`).
        """
    )


def render_model_comparison_page(metadata: dict[str, Any]) -> None:
    """Render Section C: Model Comparison."""
    st.title("📈 Model Evaluation & Comparison")

    eval_results = metadata["evaluation_results"]
    comparison_df = build_comparison_table(eval_results)
    best = metadata["best_model_summary"]

    st.markdown(
        f"""
        <div class="best-model-box">
            <strong>🏆 Best-Performing Model: {best['best_model_name']}</strong><br/>
            {best['explanation']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Performance Comparison Table (Test Set)")
    styled_df = comparison_df.style.format(
        {
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-score": "{:.4f}",
        }
    ).highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-score"], color="#dcfce7")
    st.dataframe(styled_df, width="stretch", hide_index=True)

    st.warning(f"**Why Accuracy Alone Is Not Sufficient:** {IMBALANCE_EXPLANATION}")

    st.subheader("Metrics Visualization")
    fig_comp = plot_model_comparison(comparison_df)
    st.pyplot(fig_comp)
    plt.close(fig_comp)

    st.subheader("Confusion Matrices")
    fig_cm = plot_confusion_matrices(eval_results)
    st.pyplot(fig_cm)
    plt.close(fig_cm)

    st.subheader("Detailed Classification Reports")
    tabs = st.tabs([res["model_name"] for res in eval_results])
    for tab, res in zip(tabs, eval_results):
        with tab:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("True Negatives (Ham)", res["tn"])
            m2.metric("False Positives (False Alarm)", res["fp"])
            m3.metric("False Negatives (Missed Spam)", res["fn"])
            m4.metric("True Positives (Caught Spam)", res["tp"])
            st.code(res["classification_report_text"], language="text")


def _render_single_prediction_result(result: dict[str, Any], model_names: list[str]) -> None:
    """Display the visual prediction verdict, confidence (if supported), and model breakdown."""
    if result["is_spam"]:
        st.markdown(
            f"""
            <div class="verdict-spam">
                <h2 style="margin:0;">🚨 Prediction: SPAM</h2>
                <p style="margin:0.35rem 0 0 0;">Classified by <strong>{result['model_name']}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="verdict-ham">
                <h2 style="margin:0;">✅ Prediction: NOT SPAM (Ham)</h2>
                <p style="margin:0.35rem 0 0 0;">Classified by <strong>{result['model_name']}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    if result["supports_probability"] and result["confidence"] is not None:
        conf_pct = result["confidence"] * 100
        st.subheader("Prediction Confidence")
        st.progress(min(max(result["confidence"], 0.0), 1.0))
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted Class Confidence", f"{conf_pct:.2f}%")
        p2.metric("Spam Probability", f"{result['spam_probability'] * 100:.2f}%")
        p3.metric("Not Spam (Ham) Probability", f"{result['ham_probability'] * 100:.2f}%")
    else:
        st.info(result["probability_note"])

    with st.expander("View Preprocessed Text & All Three Model Predictions"):
        st.write(f"**Cleaned text passed to TF-IDF:** `{result['cleaned_message']}`")
        cross_rows = []
        for m_name in model_names:
            _, m_pipe = load_saved_model(model_name=m_name, models_dir=MODELS_DIR)
            m_res = predict_message(result["raw_message"], model_name=m_name, pipeline=m_pipe)
            conf_text = (
                f"{m_res['confidence'] * 100:.2f}%"
                if m_res["supports_probability"] and m_res["confidence"] is not None
                else "N/A (no probability output)"
            )
            cross_rows.append(
                {
                    "Model Name": m_name,
                    "Prediction": m_res["prediction"],
                    "Confidence": conf_text,
                }
            )
        st.dataframe(pd.DataFrame(cross_rows), width="stretch", hide_index=True)


def render_prediction_page(metadata: dict[str, Any]) -> None:
    """Render Section D: Spam Detection."""
    st.title("🔍 Live SMS Spam Detection")
    st.write("Test a single SMS message or upload a text/email/CSV file to get instant predictions.")

    best_name = metadata["best_model_summary"]["best_model_name"]
    model_names = [res["model_name"] for res in metadata["evaluation_results"]]
    default_idx = model_names.index(best_name) if best_name in model_names else 0

    selected_model = st.selectbox(
        "Select Classifier",
        options=model_names,
        index=default_idx,
        help="Defaults to the top-performing model on the test set.",
    )

    tab_text, tab_file = st.tabs(["✍️ Enter Text Message", "📄 Upload File for Prediction"])

    with tab_text:
        if "sms_input" not in st.session_state:
            st.session_state["sms_input"] = ""

        b1, b2, b3 = st.columns([1, 1, 2])
        if b1.button("Try Sample Spam"):
            st.session_state["sms_input"] = (
                "URGENT! You have won a £1,000 cash prize or FREE iPhone! "
                "Call 09061701461 now to claim your reward before midnight."
            )
        if b2.button("Try Sample Ham"):
            st.session_state["sms_input"] = (
                "Hey, I am running 10 minutes late for our study session at the library. See you soon!"
            )
        if b3.button("Clear Text"):
            st.session_state["sms_input"] = ""

        user_message = st.text_area(
            "Enter SMS Message",
            key="sms_input",
            height=130,
            placeholder="Type or paste an SMS message here...",
        )

        if st.button("Predict", type="primary"):
            if not user_message.strip():
                st.error("Please enter an SMS message before clicking Predict.")
            else:
                _, pipeline = load_saved_model(model_name=selected_model, models_dir=MODELS_DIR)
                result = predict_message(user_message, model_name=selected_model, pipeline=pipeline)
                _render_single_prediction_result(result, model_names)

    with tab_file:
        pred_file = st.file_uploader(
            "Upload a message file (.txt, .eml, .csv, .tsv)",
            key="prediction_file_uploader",
            help="Upload a .txt/.eml file to classify its content, or a .csv/.tsv file with messages to batch-classify.",
        )
        text_mode_choice = st.radio(
            "For plain text (.txt / .eml) files:",
            options=["Classify entire file as one message", "Classify each line as a separate message"],
            horizontal=True,
        )
        text_mode = "lines" if "each line" in text_mode_choice else "whole"

        if pred_file is not None:
            try:
                messages = parse_messages_for_prediction(
                    pred_file.getvalue(),
                    filename=pred_file.name,
                    text_mode=text_mode,
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read uploaded file '{pred_file.name}': {exc}")
                return

            _, pipeline = load_saved_model(model_name=selected_model, models_dir=MODELS_DIR)

            if len(messages) == 1:
                st.caption(f"Loaded 1 message from `{pred_file.name}`:")
                st.code(messages[0][:1000] + ("..." if len(messages[0]) > 1000 else ""), language="text")
                result = predict_message(messages[0], model_name=selected_model, pipeline=pipeline)
                _render_single_prediction_result(result, model_names)
            else:
                rows = []
                spam_total = 0
                for idx, msg in enumerate(messages, start=1):
                    res = predict_message(msg, model_name=selected_model, pipeline=pipeline)
                    if res["is_spam"]:
                        spam_total += 1
                    conf_val = (
                        f"{res['confidence'] * 100:.2f}%"
                        if res["supports_probability"] and res["confidence"] is not None
                        else "N/A (non-probabilistic)"
                    )
                    rows.append(
                        {
                            "#": idx,
                            "Message": msg[:120] + ("..." if len(msg) > 120 else ""),
                            "Prediction": res["prediction"],
                            "Confidence": conf_val,
                        }
                    )
                results_df = pd.DataFrame(rows)
                ham_total = len(messages) - spam_total

                m1, m2, m3 = st.columns(3)
                m1.metric("Total Messages", len(messages))
                m2.metric("Predicted SPAM", spam_total)
                m3.metric("Predicted NOT SPAM", ham_total)

                st.dataframe(results_df, width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    data=results_df.to_csv(index=False).encode("utf-8"),
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                )


def render_about_page() -> None:
    """Render Section E: About Project."""
    st.title("ℹ️ About Project")

    st.subheader("Problem Statement")
    st.write(
        "Mobile users frequently receive unsolicited promotional, fraudulent, and phishing SMS messages. "
        "This application automatically classifies SMS messages as **Spam** or **Not Spam (Ham)** by converting "
        "raw text into TF-IDF representations and systematically benchmarking three supervised machine learning classifiers."
    )

    st.subheader("Dataset Information")
    st.markdown(
        """
        - **Name:** SMS Spam Collection Dataset
        - **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
        - **Composition:** Tab-separated SMS messages labeled as `ham` (legitimate) or `spam` (unsolicited).
        - **Handling:** Automatically downloaded from UCI if missing locally, with a manual upload fallback in the sidebar.
        """
    )

    st.subheader("Technologies Used")
    t1, t2 = st.columns(2)
    t1.markdown(
        """
        - **Python** — Core programming language
        - **Pandas & NumPy** — Data manipulation and numerical processing
        - **Scikit-learn** — TF-IDF vectorization, stratified splitting, pipelines, ML models, and metrics
        """
    )
    t2.markdown(
        """
        - **Matplotlib & Seaborn** — Exploratory and evaluation visualizations
        - **Joblib** — Model serialization for instant reuse without retraining
        - **Streamlit** — Interactive multi-page web dashboard
        """
    )

    st.subheader("Machine Learning Algorithms Explained")
    st.markdown(
        """
        1. **Multinomial Naive Bayes (`MultinomialNB`)**: Computes class posterior probabilities from TF-IDF word frequencies using Bayes' theorem under a conditional independence assumption. Fast, lightweight, and produces probability estimates.
        2. **Logistic Regression (`LogisticRegression`)**: Learns weighted linear combinations of TF-IDF features mapped through a sigmoid function with L2 regularization, delivering calibrated probability estimates.
        3. **Linear Support Vector Machine (`LinearSVC`)**: Finds the maximum-margin separating hyperplane in high-dimensional TF-IDF space. Effective for sparse text data; outputs signed decision margins rather than native probabilities.
        """
    )

    st.subheader("Project Workflow")
    steps = [
        "Dataset Collection",
        "Data Exploration",
        "Data Preprocessing",
        "TF-IDF Vectorization",
        "Train-Test Split (80:20 Stratified)",
        "Train Three ML Models",
        "Model Evaluation",
        "Performance Comparison",
        "Best Model Selection",
        "Spam / Ham Prediction",
    ]
    for idx, step in enumerate(steps):
        st.markdown(f'<div class="workflow-step">{step}</div>', unsafe_allow_html=True)
        if idx < len(steps) - 1:
            st.markdown('<div class="workflow-arrow">↓</div>', unsafe_allow_html=True)


def main() -> None:
    """Main Streamlit entrypoint."""
    st.sidebar.title("🧭 Navigation")
    page = st.sidebar.radio(
        "Go to",
        options=[
            "Home Dashboard",
            "Data Analysis",
            "Model Comparison",
            "Spam Detection",
            "About Project",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("📂 Dataset Controls")
    uploaded_file = st.sidebar.file_uploader(
        "Upload training dataset (optional)",
        key="dataset_file_uploader",
        help="Upload UCI SMSSpamCollection (including extensionless file), .tsv, .txt, or a CSV (label, message / v1, v2).",
    )

    retrain_clicked = st.sidebar.button("🔄 Train / Retrain Models", width="stretch")

    uploaded_sig = (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
    is_new_upload = (
        uploaded_sig is not None
        and st.session_state.get("last_uploaded_dataset_sig") != uploaded_sig
    )

    if retrain_clicked or is_new_upload:
        with st.spinner("Training all three classifiers and updating evaluation artifacts..."):
            try:
                if uploaded_file is not None:
                    run_training_pipeline(uploaded_file=uploaded_file, auto_download=False)
                    st.session_state["last_uploaded_dataset_sig"] = uploaded_sig
                    st.sidebar.success(f"Trained on '{uploaded_file.name}'!")
                else:
                    run_training_pipeline(data_path=DEFAULT_DATA_PATH, auto_download=True)
                    st.session_state.pop("last_uploaded_dataset_sig", None)
                    st.sidebar.success("Models trained and saved successfully!")
                st.cache_data.clear()
            except Exception as exc:  # noqa: BLE001
                st.sidebar.error(f"Training failed: {exc}")

    if uploaded_file is None and st.session_state.get("last_uploaded_dataset_sig") is not None:
        # User cleared the custom dataset uploader: restore default UCI dataset models
        with st.spinner("Restoring default UCI dataset models..."):
            try:
                run_training_pipeline(data_path=DEFAULT_DATA_PATH, auto_download=True)
                st.session_state.pop("last_uploaded_dataset_sig", None)
                st.cache_data.clear()
            except Exception as exc:  # noqa: BLE001
                st.sidebar.error(f"Failed to restore default dataset: {exc}")

    raw_df, clean_df, metadata, error_msg = ensure_artifacts_ready(uploaded_file=uploaded_file)

    if error_msg is not None or raw_df is None or clean_df is None or metadata is None:
        st.error("Dataset or trained models could not be loaded automatically.")
        if error_msg:
            st.warning(error_msg)
        st.info(
            "👉 Use **Upload training dataset (optional)** in the left sidebar to upload "
            "`SMSSpamCollection` or a CSV file with `label` and `message` columns."
        )
        if page == "About Project":
            render_about_page()
        return

    if page == "Home Dashboard":
        render_home_page(raw_df, clean_df, metadata)
    elif page == "Data Analysis":
        render_data_analysis_page(raw_df, clean_df, metadata)
    elif page == "Model Comparison":
        render_model_comparison_page(metadata)
    elif page == "Spam Detection":
        render_prediction_page(metadata)
    elif page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()
