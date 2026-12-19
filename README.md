# Multi-Class E-Commerce Order Status Prediction (Olist Dataset)

A leak-free, real-world machine learning replication and optimization of the 2025 IEEE research paper: **"Multi-Class Machine Learning Models for Predicting Order Cancellations and Returns in E-Commerce"** (ISAS 2025, DOI: `10.1109/ISAS66241.2025.11101817`).

While the reference paper trained on a balanced 10,000-row dataset using random 10-fold cross-validation, this project implements a **strictly chronological, leak-free multi-class pipeline** on the public **Olist Brazilian E-Commerce** dataset (97,712 final modeling orders across 9 relational tables) under severe real-world class imbalance.

---

## Project Overview

In e-commerce operations, **cancellations** occur before shipping (affecting inventory and cash flow), whereas **unavailable/failed fulfillments** and returns disrupt logistics and customer trust. This project predicts the final outcome of an order using only information available **at checkout time**:

* **Class 0 (`delivered`):** 96,478 orders (**98.74%**)
* **Class 1 (`canceled`):** 625 orders (**0.64%**)
* **Class 2 (`unavailable`):** 609 orders (**0.62%**)
* **Total modeling orders:** **97,712**

*(In-progress statuses—`shipped` (1,107), `invoiced` (314), `processing` (301), `created` (5), and `approved` (2)—are excluded because they have not reached a final outcome.)*

---

## Key Improvements Over the Research Paper

| Area | Reference Paper (2025 IEEE) | This Implementation (Olist) |
| :--- | :--- | :--- |
| **Dataset** | Single curated 10,000-row table (Inveon, 2020–2024) | 9 relational CSV tables (99,441 raw orders; 97,712 filtered) |
| **Class Distribution** | Artificially balanced (40% Completed / 30% Returned / 30% Canceled) | Real-world imbalance (98.74% Delivered / 0.64% Canceled / 0.62% Unavailable) |
| **Data Split** | Random 10-fold CV across the full timeline | Strict **80/20 chronological split** (78,169 train / 19,543 unseen future test) |
| **History Leakage** | Unspecified whether customer history counts exclude current/future orders | Strictly prior buyer & seller histories (`cumsum - current`) |
| **Post-Checkout Data** | Preprocessing & leakage boundaries undocumented | Drops approval/delivery timestamps and `order_reviews` |
| **Preprocessing** | Not specified | Explicit `ColumnTransformer` pipelines fitted **only on `X_train`** |
| **Feature Engineering** | Raw transaction, product, and location fields | 34 engineered features (Haversine distance, freight-to-price ratio, volume, installments, voucher flag, timing, leak-free histories) |
| **Models** | LR, RF, XGBoost, SVM (RBF), DNN | All 5 paper models **+ LightGBM** |
| **Evaluation Metrics** | Precision, Recall, F1, Accuracy | Adds **Macro F1**, **Weighted F1**, **Macro PR-AUC**, per-class F1, **Confusion Matrices**, **PR Curves**, and **Feature Importance** |

---

## Dataset Structure (Olist Brazilian E-Commerce)

Source: [Kaggle — Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

| Table | Shape `(rows, cols)` | Role in Pipeline |
| :--- | :---: | :--- |
| `olist_orders_dataset.csv` | `(99441, 8)` | Core table, `order_status` target, purchase timestamp |
| `olist_customers_dataset.csv` | `(99441, 5)` | `customer_unique_id` (repeat-buyer tracking) & buyer state/zip |
| `olist_order_items_dataset.csv` | `(112650, 7)` | Unit prices, freight values, seller IDs, item counts |
| `olist_order_payments_dataset.csv` | `(103886, 5)` | Payment type, installments, total value, voucher usage |
| `olist_order_reviews_dataset.csv` | `(99224, 7)` | Loaded for inspection, **excluded from features** to prevent leakage |
| `olist_products_dataset.csv` | `(32951, 9)` | Dimensions, weight, photo count, description length (610 missing categories) |
| `olist_sellers_dataset.csv` | `(3095, 4)` | Seller state and zip prefix |
| `olist_geolocation_dataset.csv` | `(1000163, 5)` | Zip prefix → latitude/longitude for Haversine distance |
| `product_category_name_translation.csv` | `(71, 2)` | Portuguese → English category mapping |

**Engineered Dataset:** `(97712, 35)` — 34 input features (30 numeric, 4 categorical) + 1 target.  
**Top Missing Values (before train-only imputation):** `avg_photos_qty` / `avg_desc_len` / `avg_name_len` (2,113 each), `distance_km` (1,247), `avg_volume_cm3` / `avg_weight_g` (783 each), `item_count` / `total_freight` / `avg_item_price` / `unique_sellers` (767 each).

---

## Train / Test Split & Class Imbalance

* **Train Set (first 80% chronologically):** `(78169, 34)`
  * `delivered (0)`: 77,127 | `canceled (1)`: 462 | `unavailable (2)`: 580
* **Unseen Future Test Set (last 20% chronologically):** `(19543, 34)`
  * `delivered (0)`: 19,351 | `canceled (1)`: 163 | `unavailable (2)`: 29
* **Balanced Training Sample Weights:** Class 0 = `0.34`, Class 1 = `56.40`, Class 2 = `44.92`
* **Encoded Feature Space:** **158** total features after one-hot encoding (`customer_state`, `primary_seller_state`, `primary_category`, `primary_payment_type`).

---

## Pipeline Architecture (Notebook Cells)

1. **Direct Dataset Import:** Downloads Olist directly into Google Colab via `kagglehub` alongside `xgboost` and `lightgbm`.
2. **Loading & Target Filtering:** Loads all 9 CSV files, prints shapes, checks raw `order_status` counts, and filters down to `delivered`, `canceled`, and `unavailable`.
3. **Merging & Leak-Free Feature Engineering:**
   * Sorts strictly by `order_purchase_timestamp`.
   * Uses **left joins** so minority `canceled`/`unavailable` orders without item/payment rows are never dropped.
   * Engineers `freight_to_price_ratio`, `order_total_value`, `same_state`, Haversine `distance_km`, product volume, payment aggregates, and checkout timing features.
   * Computes strictly prior `cust_past_*` and `seller_past_*` counts (zero current/future leakage).
4. **Chronological Split & Preprocessing:** Strict 80/20 time-based split, median/constant imputation, one-hot encoding, `StandardScaler` for LR/SVM/DNN, and balanced training `sample_weight`s.
5. **Baseline Model Training & Evaluation:** Trains and compares **RF**, **LightGBM**, **DNN (MLP)**, **SVM (RBF)**, **XGBoost**, and **LR** on the exact same unseen future test set.
6. **Feature Selection Comparison:** Evaluates **All Features (158)** vs. **F-Classification (`f_classif`)**, **Mutual Information**, and **Tree-Based Importance (`SelectFromModel`)** (top 40 encoded features, fitted strictly on `X_train`) across RF, XGBoost, and LightGBM.
7. **Diagnostics & Explainability:** Plots Confusion Matrices (top 3 models), Precision–Recall Curves (RF), Top 15 Feature Importances (RF), and the full per-class Classification Report.
8. **Final Comparison:** Joins our Olist metrics with the reference paper's published Table 3 numbers into a unified comparison table and bar chart.

---

## Results

### 1. Baseline Model Performance (Unseen Future Test Set — 19,543 Orders)

| Model | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Macro PR-AUC | F1 Delivered | F1 Canceled | F1 Unavailable | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF** | **0.9904** | **0.4562** | 0.6723 | **0.4870** | **0.9882** | 0.4283 | **0.9971** | 0.0309 | 0.4328 | 26.2 |
| **LightGBM** | 0.9417 | 0.4338 | **0.6985** | 0.4839 | 0.9632 | **0.4974** | 0.9718 | 0.0404 | 0.4394 | **7.9** |
| **DNN (MLP)** | 0.9880 | 0.4470 | 0.6108 | 0.4819 | 0.9870 | 0.4369 | 0.9957 | **0.0569** | 0.3932 | 40.2 |
| **SVM (RBF)** | 0.8802 | 0.4378 | 0.6839 | 0.4760 | 0.9294 | 0.4054 | 0.9378 | 0.0225 | **0.4677** | 163.8 |
| **XGBoost** | 0.9232 | 0.4294 | 0.6950 | 0.4742 | 0.9534 | 0.4700 | 0.9619 | 0.0397 | 0.4211 | 17.2 |
| **LR** | 0.7806 | 0.4097 | 0.6970 | 0.4205 | 0.8703 | 0.4027 | 0.8782 | 0.0229 | 0.3602 | 107.7 |

### 2. Best Model Classification Report (`RF`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Delivered** | 0.9957 | 0.9986 | 0.9971 | 19,351 |
| **Canceled** | 0.0968 | 0.0184 | 0.0309 | 163 |
| **Unavailable** | 0.2762 | 1.0000 | 0.4328 | 29 |
| **Accuracy** | — | — | **0.9904** | **19,543** |
| **Macro Avg** | 0.4562 | 0.6723 | 0.4870 | 19,543 |
| **Weighted Avg** | 0.9871 | 0.9904 | 0.9882 | 19,543 |

### 3. Feature Selection Comparison (Train-Only, Top 40 vs. All 158 Features)

| Model | Feature Selection | N Features | Macro F1 | Macro PR-AUC | F1 Delivered | F1 Canceled | F1 Unavailable |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF** | **All Features** | 158 | **0.4870** | 0.4283 | 0.9971 | 0.0309 | 0.4328 |
| **RF** | F-Class (Top 40) | 40 | 0.4840 | 0.4592 | 0.9967 | 0.0193 | 0.4361 |
| **RF** | Tree Importance (Top 40) | 40 | 0.4835 | 0.4610 | 0.9971 | 0.0206 | 0.4328 |
| **RF** | Mutual Info (Top 40) | 40 | 0.4801 | 0.4241 | 0.9971 | 0.0105 | 0.4328 |
| **LightGBM** | **Mutual Info (Top 40)** | 40 | **0.4844** | 0.4887 | 0.9769 | 0.0403 | 0.4361 |
| **LightGBM** | Tree Importance (Top 40) | 40 | 0.4842 | 0.4933 | 0.9758 | 0.0406 | 0.4361 |
| **LightGBM** | All Features | 158 | 0.4839 | **0.4974** | 0.9718 | 0.0404 | 0.4394 |
| **LightGBM** | F-Class (Top 40) | 40 | 0.4830 | 0.4721 | 0.9771 | 0.0445 | 0.4275 |
| **XGBoost** | **Mutual Info (Top 40)** | 40 | **0.4772** | 0.4447 | 0.9611 | 0.0378 | 0.4328 |
| **XGBoost** | Tree Importance (Top 40) | 40 | 0.4763 | 0.4786 | 0.9638 | 0.0440 | 0.4211 |
| **XGBoost** | F-Class (Top 40) | 40 | 0.4757 | 0.4741 | 0.9594 | 0.0433 | 0.4242 |
| **XGBoost** | All Features | 158 | 0.4742 | 0.4700 | 0.9619 | 0.0397 | 0.4211 |

### 4. Side-by-Side Comparison: Our Olist Results vs. Paper Table 3

| Model | Our Accuracy | Our Macro F1 | Best FS Macro F1 | Macro PR-AUC | Paper F1 | Paper Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF** | **0.9904** | **0.4870** | **0.4870** | 0.4283 | 0.96 | 0.96 |
| **LightGBM** | 0.9417 | 0.4839 | 0.4844 | **0.4974** | — | — |
| **DNN (MLP)** | 0.9880 | 0.4819 | — | 0.4369 | 0.89 | 0.88 |
| **SVM (RBF)** | 0.8802 | 0.4760 | — | 0.4054 | 0.92 | 0.91 |
| **XGBoost** | 0.9232 | 0.4742 | 0.4772 | 0.4700 | 0.95 | 0.95 |
| **LR** | 0.7806 | 0.4205 | — | 0.4027 | 0.60 | 0.62 |

---

## Key Takeaways

* **Why Accuracy is misleading here:** With **98.74%** `delivered` orders, RF hits **0.9904** accuracy while catching only 1.84% of `canceled` orders (`F1 = 0.0309`). **Macro F1** and **Macro PR-AUC** give a much more honest view of rare-class performance.
* **Best overall model:** **RF** led on Macro F1 (`0.4870`) and Accuracy (`0.9904`), while **LightGBM** was the fastest (`7.9s`) and achieved the highest **Macro PR-AUC (`0.4974`)** and **Macro Recall (`0.6985`)**.
* **Why `unavailable` beats `canceled`:** RF reached **1.0000 recall** on `unavailable` (all 29 test orders caught), largely because missing checkout item/seller records strongly separate `unavailable` orders from normal fulfillments.
* **Feature selection impact:** Reducing 158 features down to 40 barely moved Macro F1 (`±0.003`), confirming the paper's pattern that tree models already handle noisy features well—though **Tree Importance** noticeably boosted RF's PR-AUC (`0.4283 → 0.4610`).

---

## How to Run in Google Colab

1. Open the notebook in **Google Colab**.
2. Run Cell 1 to install `kagglehub`, `xgboost`, and `lightgbm` and download `olistbr/brazilian-ecommerce` directly to Colab cache.
3. Run the remaining cells sequentially to reproduce all tables, plots, and metrics.

## Tech Stack

* **Language:** Python 3
* **Data & Math:** `pandas`, `numpy`, `kagglehub`
* **Machine Learning:** `scikit-learn`, `xgboost`, `lightgbm`
* **Visualization:** `matplotlib`, `seaborn`

## Reference

Sarı, Z. S., Yurdagül, H. H., Taşkapı, B., Dağdaş, G., & Akay, M. F. (2025). *Multi-Class Machine Learning Models for Predicting Order Cancellations and Returns in E-Commerce.* 2025 9th International Symposium on Innovative Approaches in Smart Technologies (ISAS), IEEE. DOI: `10.1109/ISAS66241.2025.11101817`.
