"""Data loading, exploration utilities, cleaning, and stratified splitting."""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "SMSSpamCollection"

UCI_DATASET_URLS = [
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
]

LABEL_MAP = {"ham": 0, "spam": 1}
INV_LABEL_MAP = {0: "Not Spam (Ham)", 1: "Spam"}


def download_dataset(target_path: Path = DEFAULT_DATA_PATH, timeout: int = 20) -> Path:
    """Download and extract the UCI SMS Spam Collection dataset.

    Raises RuntimeError with instructions if automatic download fails.
    """
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    last_error: Exception | None = None
    for url in UCI_DATASET_URLS:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "SpamEmailClassifierComparison/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as response:
                archive_bytes = response.read()

            with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
                member_name = next(
                    (
                        name
                        for name in zf.namelist()
                        if Path(name).name.lower() == "smsspamcollection"
                    ),
                    None,
                )
                if member_name is None:
                    raise RuntimeError(
                        "Downloaded archive does not contain SMSSpamCollection."
                    )
                target_path.write_bytes(zf.read(member_name))
            return target_path
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    raise RuntimeError(
        "Automatic dataset download from the UCI Machine Learning Repository failed. "
        "Please download 'SMSSpamCollection' from "
        "https://archive.ics.uci.edu/dataset/228/sms+spam+collection "
        f"and place it at '{target_path}' or upload it via the dashboard. "
        f"Details: {last_error}"
    )


def _decode_bytes(raw_bytes: bytes) -> str:
    """Decode uploaded or local text bytes gracefully across common encodings."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _extract_label_message_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Identify label and message columns from common dataset schemas."""
    # Drop completely empty unnamed trailing columns (e.g., Kaggle spam.csv has v1,v2,,,)
    non_empty_cols = [c for c in df.columns if not (str(c).startswith("Unnamed:") and df[c].isna().all())]
    if len(non_empty_cols) >= 2:
        df = df[non_empty_cols].copy()

    lower_cols = {str(c).strip().lower(): c for c in df.columns}
    label_candidates = ("label", "v1", "category", "class", "target", "spam", "is_spam")
    msg_candidates = ("message", "v2", "text", "sms", "email", "body", "content")

    label_col = next((lower_cols[c] for c in label_candidates if c in lower_cols), None)
    msg_col = next((lower_cols[c] for c in msg_candidates if c in lower_cols), None)

    if label_col is not None and msg_col is not None and label_col != msg_col:
        out = df[[label_col, msg_col]].copy()
        out.columns = ["label", "message"]
        return out

    if df.shape[1] >= 2:
        out = df.iloc[:, :2].copy()
        out.columns = ["label", "message"]
        return out

    raise ValueError("Dataset must contain at least two columns (label, message).")


def _normalize_label_value(val: Any) -> str:
    """Normalize diverse label representations into 'ham' or 'spam'."""
    s = str(val).strip().lower()
    if s in {"ham", "not spam", "not_spam", "non-spam", "legit", "legitimate", "0", "false"}:
        return "ham"
    if s in {"spam", "junk", "1", "true"}:
        return "spam"
    return s


def _parse_uploaded_or_local_table(raw_bytes: bytes, filename: str = "") -> pd.DataFrame:
    """Parse tab-separated SMSSpamCollection or CSV/TSV file bytes into label/message."""
    text = _decode_bytes(raw_bytes)
    lower_name = filename.lower()
    first_line = next((ln for ln in text.splitlines() if ln.strip()), "")

    is_csv = lower_name.endswith(".csv") or ("\t" not in first_line and "," in first_line)

    if is_csv:
        df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
        return _extract_label_message_columns(df)

    # Default: UCI SMSSpamCollection format (tab-separated, no header)
    df = pd.read_csv(
        io.StringIO(text),
        sep="\t",
        header=None,
        names=["label", "message"],
        quoting=3,
        on_bad_lines="skip",
    )
    if not df.empty and str(df.iloc[0]["label"]).strip().lower() in {"label", "v1", "category", "class"}:
        df = df.iloc[1:].reset_index(drop=True)
    return df


def load_raw_dataset(
    data_path: Path | str | None = None,
    uploaded_file: Any = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load the SMS Spam Collection dataset from upload, local disk, or UCI download."""
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        filename = getattr(uploaded_file, "name", "SMSSpamCollection")
        df = _parse_uploaded_or_local_table(raw_bytes, filename=filename)
    else:
        resolved_path = Path(data_path) if data_path else DEFAULT_DATA_PATH
        if not resolved_path.exists():
            if auto_download:
                resolved_path = download_dataset(resolved_path)
            else:
                raise FileNotFoundError(
                    f"Dataset not found at '{resolved_path}'. "
                    "Upload the dataset manually or enable auto-download."
                )
        df = _parse_uploaded_or_local_table(
            resolved_path.read_bytes(),
            filename=resolved_path.name,
        )

    if df.empty or df.shape[1] < 2:
        raise ValueError("Loaded dataset is empty or missing required columns.")

    df = df[["label", "message"]].copy()
    df["label"] = df["label"].apply(_normalize_label_value)
    valid_labels = df["label"].isin(LABEL_MAP.keys())
    df = df[valid_labels].reset_index(drop=True)
    if df.empty:
        raise ValueError(
            "No valid 'ham' or 'spam' records found. Ensure the file has two columns "
            "(label, message) with values 'ham'/'spam' or 0/1."
        )
    return df


def clean_text(text: Any) -> str:
    """Normalize an SMS message by lowercasing and removing non-alphanumeric noise."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    normalized = str(text).lower()
    normalized = re.sub(r"http\S+|www\.\S+", " url ", normalized)
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def preprocess_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Handle missing values, remove duplicates, map labels, and clean SMS text."""
    df = raw_df.copy()
    raw_count = len(df)

    missing_before = int(df["label"].isna().sum() + df["message"].isna().sum())
    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"].str.len() > 0]
    df = df[df["label"].isin(LABEL_MAP.keys())].copy()

    duplicate_count = int(df.duplicated(subset=["message"]).sum())
    df = df.drop_duplicates(subset=["message"], keep="first").reset_index(drop=True)

    df["label_num"] = df["label"].map(LABEL_MAP).astype(int)
    df["cleaned_message"] = df["message"].apply(clean_text)
    df = df[df["cleaned_message"].str.len() > 0].reset_index(drop=True)

    df["char_length"] = df["message"].str.len()
    df["word_length"] = df["message"].str.split().str.len()

    stats = {
        "raw_messages": raw_count,
        "missing_values": missing_before,
        "duplicates_removed": duplicate_count,
        "clean_messages": len(df),
        "ham_count": int((df["label_num"] == 0).sum()),
        "spam_count": int((df["label_num"] == 1).sum()),
    }
    return df, stats


def get_top_words(
    messages: pd.Series,
    top_n: int = 15,
    extra_stopwords: set[str] | None = None,
) -> list[tuple[str, int]]:
    """Return top_n most frequent non-stopword tokens in cleaned messages."""
    stop_words = set(ENGLISH_STOP_WORDS)
    if extra_stopwords:
        stop_words.update(extra_stopwords)

    counter: Counter[str] = Counter()
    for msg in messages:
        for token in str(msg).split():
            if len(token) > 1 and token not in stop_words:
                counter[token] += 1
    return counter.most_common(top_n)


def compute_eda_summary(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    top_n: int = 15,
) -> dict[str, Any]:
    """Compute EDA statistics on raw and preprocessed datasets."""
    total_clean = len(clean_df)
    ham_df = clean_df[clean_df["label_num"] == 0]
    spam_df = clean_df[clean_df["label_num"] == 1]

    ham_count = len(ham_df)
    spam_count = len(spam_df)

    return {
        "first_five": raw_df.head(5).to_dict(orient="records"),
        "raw_total": len(raw_df),
        "clean_total": total_clean,
        "ham_count": ham_count,
        "spam_count": spam_count,
        "ham_pct": round((ham_count / total_clean) * 100, 2) if total_clean else 0.0,
        "spam_pct": round((spam_count / total_clean) * 100, 2) if total_clean else 0.0,
        "avg_char_ham": round(float(ham_df["char_length"].mean()), 2) if ham_count else 0.0,
        "avg_char_spam": round(float(spam_df["char_length"].mean()), 2) if spam_count else 0.0,
        "median_char_ham": round(float(ham_df["char_length"].median()), 2) if ham_count else 0.0,
        "median_char_spam": round(float(spam_df["char_length"].median()), 2) if spam_count else 0.0,
        "avg_word_ham": round(float(ham_df["word_length"].mean()), 2) if ham_count else 0.0,
        "avg_word_spam": round(float(spam_df["word_length"].mean()), 2) if spam_count else 0.0,
        "top_words_ham": get_top_words(ham_df["cleaned_message"], top_n=top_n),
        "top_words_spam": get_top_words(spam_df["cleaned_message"], top_n=top_n),
    }


def split_dataset(
    clean_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create an 80:20 stratified train-test split before any vectorization fit."""
    return train_test_split(
        clean_df["cleaned_message"],
        clean_df["label_num"],
        test_size=test_size,
        stratify=clean_df["label_num"],
        random_state=random_state,
    )


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """Create a configured TF-IDF vectorizer to be fitted only on training data."""
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )


def parse_messages_for_prediction(
    raw_bytes: bytes,
    filename: str = "",
    text_mode: str = "whole",
) -> list[str]:
    """Extract one or more messages from an uploaded TXT, EML, TSV, or CSV file."""
    text = _decode_bytes(raw_bytes).strip()
    if not text:
        raise ValueError("Uploaded file is empty.")

    lower_name = filename.lower()
    if lower_name.endswith(".csv") or lower_name.endswith(".tsv"):
        sep = "\t" if lower_name.endswith(".tsv") else ","
        df = pd.read_csv(io.StringIO(text), sep=sep, on_bad_lines="skip")
        if df.empty:
            raise ValueError("Uploaded table contains no rows.")

        lower_cols = {str(c).strip().lower(): c for c in df.columns}
        msg_candidates = ("message", "v2", "text", "sms", "email", "body", "content")
        msg_col = next((lower_cols[c] for c in msg_candidates if c in lower_cols), None)

        if msg_col is None:
            if df.shape[1] >= 2 and str(df.iloc[0, 0]).strip().lower() in {
                "ham",
                "spam",
                "0",
                "1",
                "not spam",
            }:
                msg_col = df.columns[1]
            else:
                msg_col = df.columns[0]

        messages = [
            str(val).strip()
            for val in df[msg_col].dropna().tolist()
            if str(val).strip()
        ]
        if not messages:
            raise ValueError("No non-empty messages found in the uploaded file.")
        return messages

    if text_mode == "lines":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            raise ValueError("No non-empty lines found in the uploaded file.")
        return lines

    return [text]
