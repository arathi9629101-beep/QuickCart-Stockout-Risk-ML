# QuickCart-Stockout-Risk-ML
Multi-table supervised ML classification pipeline predicting daily warehouse stockout risk (Safe / At-Risk / Imminent) across 21,600 QuickCart dark-store SKU records.

# 📦 QuickCart Warehouse Inventory Stockout Risk — Supervised ML Classification

## 📌 Project Overview
This project builds an end-to-end **multi-table supervised machine learning classification pipeline** for **QuickCart**, a quick-commerce dark-store operator running 12 stores across 6 Indian metros with 60 SKUs across 8 categories supplied by 15 distributors. 

The objective is to predict daily SKU-level stockout risk (**`Safe`**, **`At-Risk`**, or **`Imminent`**) across **21,600 store-SKU-day records** (`2026-10-01` to `2026-10-30`) so inventory planning teams can prevent lost sales during festival demand spikes without over-ordering slow-moving stock.

---

## 🛠️ Tools & Technologies
* **Language:** Python 3
* **Libraries:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
* **Environment:** Jupyter Notebook

---

## 🗂️ Multi-Table Schema & Data Preparation
Joined 4 dimension tables onto the daily fact table (`fact_inventory_daily.csv`) and resolved two deliberate data-quality issues prior to modeling:
* **`fact_inventory_daily.csv` (21,600 rows):** Daily opening/closing stock, units demanded/sold, reorder points, 7-day rolling sales velocity, and days of cover.
* **`dim_stores.csv` (12 rows):** Standardized inconsistent `city_display` casing (`BENGALURU`, `hyderabad`) using `.str.title()`.
* **`dim_suppliers.csv` (15 rows):** Explicitly parsed literal `'N/A'` strings in `reliability_score` via `na_values` and imputed missing values using category-level medians.
* **`dim_skus.csv` (60 rows):** Product categories, unit price, shelf life, perishability (`Y/N`), and festival relevance (`Y/N`).
* **`dim_events.csv` (30 rows):** Calendar flags covering regular days, the **Weekend Flash Sale (Oct 11)**, and **Diwali Week (Oct 22–26)**.

---

## 🔍 Key Business Insights (Exploratory Verification)
* **Target Class Imbalance:** `Safe` = **65.42%** (14,131), `At-Risk` = **24.01%** (5,186), `Imminent` = **10.57%** (2,283).
* **Diwali Week Demand Surge:** The `Imminent` stockout rate jumps **2.45×** during Diwali Week (**23.31%** vs. **9.51%** on non-festival days).
* **Supplier Reliability Impact:** Low-reliability suppliers (`< 0.75`) experience a **15.83%** `Imminent` stockout rate compared to **3.82%** for high-reliability suppliers (`>= 0.85`).
* **Perishability Tightness:** Perishable SKUs show a **12.77%** `Imminent` rate versus **9.30%** for non-perishable SKUs.

---

## ⚙️ Feature Engineering & Leakage-Free Split
* **Engineered Features:** `reorder_gap`, `days_of_cover_ratio`, `demand_fill_ratio`, `is_recent_reorder` (3-day rolling lag per store-SKU pair), `day_of_month`, `days_since_festival_start`, and encoded category/city/event features.
* **Leakage Prevention:** Dropped `lead_time_days_actual` (92.1% missing by construction on non-reorder days) and applied a **chronological time-based split**—training on **Oct 1–23 (16,560 rows)** and testing on **Oct 24–30 (5,040 rows)**—to prevent store-SKU pair leakage across days.

---

## 📊 Model Comparison (Test Set: Oct 24–30)

| Model | Accuracy (%) | Macro F1 (%) | Imminent Recall (%) |
| :--- | :---: | :---: | :---: |
| **1. Majority Baseline** | 62.28% | 25.58% | 0.00% |
| **2. Multinomial Logistic Regression (Balanced)** | 90.67% | 84.08% | **98.45%** |
| **3. Random Forest (Balanced)** | 93.27% | 86.94% | 63.48% |
| **4. Gradient Boosting Classifier** | **95.81%** | **92.34%** | 80.90% |

### Operational Takeaway
* **Gradient Boosting** achieves the highest overall accuracy (**95.81%**) and Macro F1 (**92.34%**), cleanly separating `Safe`, `At-Risk`, and `Imminent` items.
* **Balanced Multinomial Logistic Regression** captures **98.45% of all `Imminent` stockouts**, making it ideal when the business prioritizes zero missed stockouts over false-alarm restock alerts.

![Model Evaluation](quickcart_model_evaluation.png)

---

## 👩‍💻 Author
**Arthi A** — Unlox Data Analytics Program (Minor Project 07)
