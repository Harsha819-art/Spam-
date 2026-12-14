# Spam Email Classifier Comparison — Project Report

## 1. Introduction
Unwanted promotional and phishing SMS messages (spam) degrade user experience and pose security risks. This project builds an end-to-end machine learning application titled **Spam Email Classifier Comparison** that classifies SMS messages into **Spam** or **Ham (Not Spam)** using TF-IDF text vectorization and compares three classical supervised learning algorithms.

## 2. Problem Statement
Given a raw text message, automatically predict whether it is **Spam (1)** or **Ham / Not Spam (0)** while handling class imbalance reliably so legitimate messages are rarely misclassified (high precision) and unwanted spam messages are consistently caught (high recall).

## 3. Dataset Description
- **Source**: UCI Machine Learning Repository — SMS Spam Collection Dataset (`SMSSpamCollection`)
- **URL**: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Raw Records**: 5574 messages
- **Target Classes**:
  - `ham` (Not Spam, encoded as `0`)
  - `spam` (Spam, encoded as `1`)

## 4. Data Preprocessing
To ensure data quality and prevent data leakage, the following preprocessing steps were executed:
1. **Missing Value Handling**: Checked and removed missing labels/messages (missing fields detected: 0).
2. **Duplicate Removal**: Removed **414** duplicate messages, leaving **5158** unique messages.
3. **Label Encoding**: Mapped `ham` → `0` and `spam` → `1`.
4. **Text Cleaning**: Converted text to lowercase, normalized URLs, removed punctuation and non-alphanumeric noise, and collapsed redundant whitespace.
5. **Stratified Train-Test Split**: Split the cleaned dataset using an **80:20 stratified split** (`random_state=42`):
   - **Training set**: 4126 messages (Ham: 3612, Spam: 514)
   - **Testing set**: 1032 messages (Ham: 904, Spam: 128)
6. **Leakage-Free TF-IDF Vectorization**: Each classifier was wrapped in a Scikit-learn `Pipeline` with `TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000, sublinear_tf=True)` fitted strictly on the training split.

## 5. Exploratory Data Analysis
After deduplication (**5158** unique messages):
- **Ham (Not Spam)**: **4516** messages (**87.55%**)
- **Spam**: **642** messages (**12.45%**)
- **Message Length Analysis**:
  - Average Ham length: **70.89 characters** (14.24 words), median **53.0** characters
  - Average Spam length: **137.41 characters** (23.70 words), median **148.0** characters
  - *Observation*: Spam messages are substantially longer than Ham messages because they include promotional hooks, URLs, shortcodes, and prize claims.
- **Most Frequent Non-Stopwords**:
  - **Top Spam tokens**: `free` (190), `txt` (131), `ur` (119), `stop` (111), `text` (107), `mobile` (105), `reply` (96), `claim` (95), `url` (89), `prize` (79)
  - **Top Ham tokens**: `gt` (288), `lt` (287), `just` (282), `ok` (256), `ll` (233), `got` (227), `know` (226), `like` (224), `good` (217), `come` (214)

## 6. Algorithms Used
All three models were trained on the exact same training split and evaluated on the exact same test split:
1. **Multinomial Naive Bayes (`MultinomialNB`)**: A probabilistic generative model based on Bayes' theorem assuming conditional independence of TF-IDF word frequencies.
2. **Logistic Regression (`LogisticRegression`)**: A discriminative linear classifier estimating calibrated class probabilities via the sigmoid function with L2 regularization.
3. **Linear Support Vector Machine (`LinearSVC`)**: A maximum-margin linear classifier effective in high-dimensional sparse TF-IDF feature spaces.

## 7. Model Evaluation
In the SMS Spam Collection dataset, legitimate messages (Ham) form the vast majority (roughly 87%), while Spam messages make up only about 13%. Because of this class imbalance, a naive classifier that predicts every message as Ham would still achieve ~87% accuracy while failing to catch a single spam message (0% Spam Recall). Therefore, we evaluate Precision (avoiding false alarms on real messages), Recall (catching actual spam), and F1-score (the harmonic mean balancing Precision and Recall) with Spam treated as the positive class.

### Confusion Matrix Breakdown (Test Set, N=1032)
- **Linear Support Vector Machine (LinearSVC)**: TN=901, FP=3, FN=16, TP=112 (Spam Precision=0.9739, Spam Recall=0.8750, F1=0.9218)
- **Multinomial Naive Bayes**: TN=904, FP=0, FN=31, TP=97 (Spam Precision=1.0000, Spam Recall=0.7578, F1=0.8622)
- **Logistic Regression**: TN=902, FP=2, FN=38, TP=90 (Spam Precision=0.9783, Spam Recall=0.7031, F1=0.8182)

## 8. Model Comparison Table
| Model Name | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Linear Support Vector Machine (LinearSVC) | 0.9816 | 0.9739 | 0.8750 | 0.9218 |
| Multinomial Naive Bayes | 0.9700 | 1.0000 | 0.7578 | 0.8622 |
| Logistic Regression | 0.9612 | 0.9783 | 0.7031 | 0.8182 |

## 9. Best Model and Justification
**Linear Support Vector Machine (LinearSVC)** achieved the strongest overall balance on the held-out test set with an **F1-score of 0.9218** (Precision: **0.9739**, Recall: **0.8750**, Accuracy: **0.9816**). On the test split, it correctly flagged **112** spam messages with only **3** false positives (legitimate messages marked as spam) and **16** false negatives (missed spam). Compared to the runner-up (**Multinomial Naive Bayes**, F1-score: 0.8622, Precision: 1.0000, Recall: 0.7578), Linear Support Vector Machine (LinearSVC) leads by **+0.0596** in F1-score. LinearSVC excels on high-dimensional sparse TF-IDF text features because maximum-margin linear hyperplanes separate discriminative spam keywords cleanly without being distorted by correlated n-grams or overly conservative probability shrinkage.

## 10. Conclusion
We built a modular, reproducible spam classification pipeline covering automated/manual dataset ingestion, exploratory data analysis, leakage-free TF-IDF preprocessing, multi-model training and evaluation, joblib serialization, and an interactive Streamlit dashboard. On the deduplicated UCI SMS Spam Collection test set, **Linear Support Vector Machine (LinearSVC)** emerged as the top classifier with an F1-score of **0.9218**.

## 11. Future Enhancements
1. Apply probability calibration (`CalibratedClassifierCV`) to `LinearSVC` if probability scores are needed across all models.
2. Perform hyperparameter tuning (`GridSearchCV` / `StratifiedKFold`) on TF-IDF n-gram ranges and regularization strengths (`C`, `alpha`).
3. Incorporate domain-specific metadata features (message character length, digit count, currency symbols, and URL presence).
4. Explore lightweight transformer embeddings (e.g., DistilBERT) for multilingual or adversarial spam detection.
