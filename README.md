# ML-research-paper-code-implementation

# Multi-Class E-Commerce Order Status Prediction (Olist Dataset)

A leak-free, real-world machine learning replication and optimization of the 2025 IEEE research paper: **"Multi-Class Machine Learning Models for Predicting Order Cancellations and Returns in E-Commerce"** (ISAS 2025, DOI: `10.1109/ISAS66241.2025.11101817`).

While the reference paper trained on a balanced 10,000-row dataset using random cross-validation, this project implements a **strictly chronological, leak-free multi-class pipeline** on the public **Olist Brazilian E-Commerce** dataset (~99k orders, severe real-world class imbalance).

---

## Project Overview

In e-commerce operations, **cancellations** happen before shipping (affecting inventory and cash flow), whereas **unavailable/failed fulfillments** and returns disrupt logistics and customer trust. This project predicts the final outcome of an order using only information available **at checkout time**:

* **Class 0:** `delivered` (96,478 orders — 97.02%)
* **Class 1:** `canceled` (625 orders — 0.63%)
* **Class 2:** `unavailable` (609 orders — 0.61%)

*(In-progress statuses such as `shipped`, `invoiced`, `processing`, `created`, and `approved` are excluded because they have not reached a final outcome.)*

---

## Key Improvements Over the Research Paper

| Area | Reference Paper (2025 IEEE) | This Implementation (Olist) |
| :--- | :--- | :--- |
| **Dataset** | Single curated 10,000-row table (Inveon, 2020–2024) | 9 relational CSV tables (~99,441 orders, 2016–2018) |
| **Class Distribution** | Artificially balanced (40% Completed / 30% Returned / 30% Canceled) | Real-world imbalance (~98.7% Delivered / ~0.6% Canceled / ~0.6% Unavailable) |
| **Data Split** | Random 10-fold CV across the full timeline | Strict **80/20 chronological split** (unseen future test set) |
| **History Leakage** | Unspecified whether customer history counts exclude current/future orders | Strictly prior buyer & seller histories (`cumsum - current`) |
| **Post-Checkout Data** | Preprocessing & leakage boundaries undocumented | Drops approval/delivery timestamps and `order_reviews` |
| **Preprocessing** | Not specified | Explicit `ColumnTransformer` pipelines fitted **only on `X_train`** |
| **Feature Engineering** | Raw transaction, product, and location fields | Adds Haversine distance, freight-to-price ratio, volume, installments, voucher flag, timing |
| **Models** | LR, RF, XGBoost, SVM (RBF), DNN | All 5 paper models **+ LightGBM** |
| **Evaluation Metrics** | Precision, Recall, F1, Accuracy | Adds **Macro F1**, **Weighted F1**, **Macro PR-AUC**, per-class F1, **Confusion Matrices**, **PR Curves**, and **Feature Importance** |

---

## Dataset Structure (Olist Brazilian E-Commerce)

Source: [Kaggle — Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

| Table | Rows | Role in Pipeline |
| :--- | :---: | :--- |
| `olist_orders_dataset.csv` | 99,441 | Core table, `order_status` target, purchase timestamp |
| `olist_customers_dataset.csv` | 99,441 | `customer_unique_id` (repeat-buyer tracking) & buyer state/zip |
| `olist_order_items_dataset.csv` | 112,650 | Unit prices, freight values, seller IDs, item counts |
| `olist_order_payments_dataset.csv` | 103,886 | Payment type, installments, total value, voucher usage |
| `olist_order_reviews_dataset.csv` | 99,224 | Loaded for inspection, **excluded from features** to prevent leakage |
| `olist_products_dataset.csv` | 32,951 | Dimensions, weight, photo count, description length |
| `olist_sellers_dataset.csv` | 3,095 | Seller state and zip prefix |
| `olist_geolocation_dataset.csv` | 1,000,163 | Zip prefix → latitude/longitude for Haversine distance |
| `product_category_name_translation.csv` | 71 | Portuguese → English category mapping |

---

## Pipeline Architecture (Cells 1–8)

1. **Cell 1 — Direct Dataset Import:** Downloads Olist directly into Google Colab using `kagglehub` alongside `xgboost` and `lightgbm`.
2. **Cell 2 — Loading & Target Filtering:** Loads all 9 CSV files, prints shapes, checks raw `order_status` counts, and filters down to `delivered`, `canceled`, and `unavailable`.
3. **Cell 3 — Merging & Leak-Free Feature Engineering:**
   * Sorts strictly by `order_purchase_timestamp`.
   * Uses **left joins** so minority `canceled`/`unavailable` orders without item/payment rows are never dropped.
   * Engineers `freight_to_price_ratio`, `order_total_value`, `same_state`, Haversine `distance_km`, product volume, payment aggregates, and checkout timing features.
   * Computes strictly prior `cust_past_*` and `seller_past_*` counts (zero future/current leakage).
4. **Cell 4 — Chronological Split & Preprocessing:** Strict 80/20 time-based split, median/constant imputation, one-hot encoding, `StandardScaler` for LR/SVM/DNN, and balanced training `sample_weight`s.
5. **Cell 5 — Model Training & Evaluation:** Trains and compares **Logistic Regression**, **Random Forest**, **XGBoost**, **LightGBM**, **SVM (RBF)**, and **DNN (MLP)** on the exact same unseen future test set.
6. **Cell 6 — Feature Selection Comparison:** Evaluates **All Features** vs. **F-Classification (`f_classif`)**, **Mutual Information**, and **Tree-Based Importance (`SelectFromModel`)** (top 40 encoded features, fitted strictly on `X_train`) across RF, XGBoost, and LightGBM.
7. **Cell 7 — Diagnostics & Explainability:** Generates Confusion Matrices (top 3 models), Precision–Recall Curves (best model), Top 15 Feature Importances (RF), and the full per-class Classification Report.
8. **Cell 8 — Final Comparison:** Joins our Olist metrics with the reference paper's published Table 3 numbers into a unified comparison table and bar chart.

---

## Reference Paper Baseline (Table 3)

| Model | Best Variant in Paper | F1-Score | Accuracy |
| :--- | :--- | :---: | :---: |
| **Random Forest (RF)** | RF / RF + Hybrid | 0.96 | 0.96 |
| **XGBoost** | XGBoost + Relief-F | 0.95 | 0.95 |
| **SVM (RBF)** | SVM (no FS) | 0.92 | 0.91 |
| **DNN** | DNN (no FS) | 0.89 | 0.88 |
| **Logistic Regression (LR)** | LR (no FS) | 0.60 | 0.62 |

---

## Our Olist Results (Unseen Future Test Set)

> *Replace the placeholders below with your exact output values from **Cell 5** and **Cell 8** after running the notebook.*

| Model | Accuracy | Macro F1 | Weighted F1 | Macro PR-AUC | F1 (Delivered) | F1 (Canceled) | F1 (Unavailable) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `—` | `—` | `—` | `—` | `—` | `—` | `—` |
| **XGBoost** | `—` | `—` | `—` | `—` | `—` | `—` | `—` |
| **LightGBM** | `—` | `—` | `—` | `—` | `—` | `—` | `—` |
| **SVM (RBF)** | `—` | `—` | `—` | `—` | `—` | `—` | `—` |
| **DNN (MLP)** | `—` | `—` | `—` | `—` | `—` | `—` | `—` |
| **Logistic Regression** | `—` | `—` | `—` | `—` | `—` | `—` | `—` |

---

## How to Run in Google Colab

1. Open the notebook in **Google Colab** (or create a new notebook and copy Cells 1–8 in order).
2. Run **Cell 1** to install `kagglehub`, `xgboost`, and `lightgbm` and download `olistbr/brazilian-ecommerce` directly to Colab storage.
3. Run **Cells 2–8** sequentially.
4. *(Optional)* If `kagglehub` prompts for authentication, upload your `kaggle.json` API token and run:
   ```bash
   !kaggle datasets download -d olistbr/brazilian-ecommerce --unzip
   ```

---

## Tech Stack

* **Language:** Python 3
* **Data & Math:** `pandas`, `numpy`, `kagglehub`
* **Machine Learning:** `scikit-learn`, `xgboost`, `lightgbm`
* **Visualization:** `matplotlib`, `seaborn`

---

## Reference

Sarı, Z. S., Yurdagül, H. H., Taşkapı, B., Dağdaş, G., & Akay, M. F. (2025). *Multi-Class Machine Learning Models for Predicting Order Cancellations and Returns in E-Commerce.* 2025 9th International Symposium on Innovative Approaches in Smart Technologies (ISAS), IEEE. DOI: `10.1109/ISAS66241.2025.11101817`.
