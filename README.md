# 🛍️ ShopEase Retail Analytics & Interactive Streamlit Dashboard

An end-to-end data analytics, statistical inference, regression modeling, and interactive visualization workflow built on the **ShopEase Retail Orders** dataset (`N = 10,020` raw transactions, cleaned and sampled to `2,500` records).

### Team Members
* **Utkarsh Umesh Ghodge** (075050) — *Insights & Managerial Recommendations, Streamlit Dashboard Architecture & Deployment*
* **Shrey Gulati** (075055) — *Report Compilation & Statistical Documentation*
* **Prabhat Kumar Parashar** (075059) — *Data Cleaning Pipeline, Descriptive/Inferential Statistics & Regression Modeling*

---

## 📊 Key Analytical Highlights

1. **Data Cleaning & Validation (`10,020 → 7,313 → 2,500` sample, seed `505559`)**
   * Standardized inconsistent categorical strings, rescaled mixed percentage/decimal discounts, validated age (`18–70`), quantity, unit prices, and ratings (`1–5`), recalculated `TotalAmount = Quantity × UnitPrice × (1 − Discount)`, and removed incomplete/duplicate records.
2. **Descriptive & Correlation Findings**
   * **UnitPrice** is the primary driver of order value (`Pearson r = 0.848`, `Spearman ρ = 0.754`), followed by **Quantity** (`Spearman ρ = 0.605`).
   * **Cairo** is the dominant revenue hub (`37.6%` of orders), while customer spend is evenly balanced across genders (`50.2%` Male / `49.8%` Female).
3. **Inferential Hypothesis Testing ($\alpha = 0.05$)**
   * **95% CI for Mean Order Value:** `E£ 3,369.45` (`[3,069.52, 3,669.37]`)
   * **Welch's t-test (Gender vs. TotalAmount):** `t = 1.1474, p = 0.2513` (no significant gender spend difference)
   * **One-Way ANOVA (Category vs. TotalAmount):** `F = 90.059, p < 0.001` (significant category differences)
   * **Shapiro-Wilk Normality Test:** `W = 0.3297, p < 0.001` (confirming strong right skew in retail order values)
4. **Predictive & Causal Regression Models**
   * **Multiple Linear Regression (OLS):** Explains **77.9%** of variance in `TotalAmount` ($R^2 = 0.779$, $F = 1,099, p < 0.001$) with `Quantity` ($+1,749.71$), `UnitPrice` ($+1.879$), and `Discount` ($-5,062.35$) as highly significant predictors.
   * **Logistic Regression (`HighValueOrder` > Median):** `Electronics` orders carry **4.80×** higher odds of being high-value (`OR = 4.80`), and each additional unit increases odds by **3.94×** (`OR = 3.94`).

---

## 🚀 Interactive Streamlit Dashboard (`dashboard.py`)
The companion web app provides live sidebar filtering (**City**, **Category**, **Gender**) across three tabs:
* **Exploratory Visualizations:** Dynamic KPI cards, payment distribution pie chart, customer age histogram, category box plot, and city revenue bar chart.
* **Correlation & Regression:** Live Pearson correlation heatmap, scatter plot, and on-the-fly OLS regression refitting.
* **Statistical Analysis:** Live independent t-test and one-way ANOVA recomputed on the filtered data slice.

### Run Locally
```bash
pip install -r requirements.txt
streamlit run dashboard.py
