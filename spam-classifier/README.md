# Spam Email Classifier Comparison

An end-to-end machine learning project that analyzes SMS messages from the [UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), converts text using **TF-IDF vectorization**, trains and compares **three Scikit-learn classifiers** (**Multinomial Naive Bayes**, **Logistic Regression**, and **LinearSVC**), automatically selects the best model, generates an analytical report, and serves an interactive **Streamlit** dashboard.

## Project Structure

```text
spam-classifier/
├── data/                   # Raw SMSSpamCollection dataset (auto-downloaded or manually placed)
├── models/                 # Serialized .joblib pipelines, evaluation metadata, and plots
├── notebooks/
│   └── eda_and_modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # Download/upload loader, EDA stats, cleaning, 80:20 stratified split
│   ├── train.py            # Leakage-free Pipelines, training, joblib saving, report generation
│   ├── evaluate.py         # Metrics, confusion matrices, comparison table, best-model selection
│   └── predict.py          # Reusable inference helper (respecting probability availability)
├── app.py                  # Multi-page interactive Streamlit dashboard
├── requirements.txt
├── README.md
└── report.md               # Auto-generated evaluation report
```

## Setup & Installation

```bash
cd spam-classifier
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the Training Pipeline

```bash
python -m src.train
```

This will:
1. Download the UCI SMS Spam Collection dataset into `data/SMSSpamCollection` (if not already present).
2. Clean, deduplicate, and split the dataset using an 80:20 stratified split (`random_state=42`).
3. Fit leakage-free `TfidfVectorizer` + classifier pipelines for **Multinomial Naive Bayes**, **Logistic Regression**, and **LinearSVC**.
4. Save trained pipelines (`models/*.joblib`), metrics (`models/training_metadata.json`), evaluation charts, and `report.md`.

## Running the Streamlit Web Application

```bash
python -m streamlit run app.py
```

If automatic dataset download is unavailable in an offline environment, use the **Upload dataset manually** option in the Streamlit sidebar to upload `SMSSpamCollection` or a 2-column CSV (`label`, `message`) and click **Train / Retrain Models**.

## Testing CLI Inference

```bash
python -m src.predict
```
