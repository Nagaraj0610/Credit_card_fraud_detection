Credit Card Fraud Detection Dataset

Source: Kaggle — /kaggle/input/creditcardfraud/creditcard.csv

1. Overview

This dataset contains transactions made by European credit cardholders in September 2013. It is designed for fraud detection — identifying fraudulent transactions among many legitimate ones.

Total Records: 284,807

Fraudulent Transactions: 492 (≈ 0.172%)

Problem Type: Binary Classification

Objective: Predict the Class label (1 = Fraud, 0 = Non-Fraud)

2. Features Description
Column	Description
Time	Seconds elapsed between this transaction and the first transaction in the dataset. Useful for identifying patterns over time.
V1 – V28	Result of a PCA (Principal Component Analysis) transformation to protect confidentiality. Actual original features (like merchant, location, etc.) are not provided. These components capture most of the variance in the original dataset.
Amount	Transaction amount. Can help model sensitivity to transaction size. Scaling may be needed.
Class	Target variable: 1 indicates fraud, 0 indicates normal transaction.
3. Data Characteristics

Highly Imbalanced: Fraud cases represent only ~0.17% of all transactions.

No Missing Values: Dataset is clean.

Anonymized: Only the Time, Amount, and PCA features are interpretable.

Range:

Time: 0–172,792 seconds

Amount: 0–25,691.16

Class: Binary (0 or 1)

4. Use Cases

Train supervised learning models for fraud detection (e.g., Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost).

Test sampling techniques to handle class imbalance (e.g., SMOTE, undersampling, oversampling).

Evaluate performance with precision, recall, and AUC rather than accuracy.

5. Example Workflow

Load Dataset:

import pandas as pd
data = pd.read_csv("/kaggle/input/creditcardfraud/creditcard.csv")

Preprocess: Scale Amount, split data into train/test, balance classes.

Model: Train classifier and tune thresholds for optimal recall and precision.

Evaluate: Use confusion_matrix, roc_auc_score, classification_report.
