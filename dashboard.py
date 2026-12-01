import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf

# ============================================
# PAGE CONFIGURATION & DATA LOADING
# ============================================
st.set_page_config(page_title="ShopEase Analytics", page_icon="🛍️", layout="wide")
st.title("🛍️ ShopEase Comprehensive Analytical Dashboard")

@st.cache_data
def load_data():
    data = pd.read_csv('shopease_cleaned_data.csv')
    data['OrderDate'] = pd.to_datetime(data['OrderDate'])
    return data

df = load_data()

# ============================================
# INTERACTIVE SIDEBAR FILTERS
# ============================================
st.sidebar.header("Data Filters")

selected_city = st.sidebar.multiselect("Select City", options=df['City'].unique(), default=df['City'].unique())
selected_category = st.sidebar.multiselect("Select Category", options=df['Category'].unique(), default=df['Category'].unique())
selected_gender = st.sidebar.multiselect("Select Gender", options=df['Gender'].unique(), default=df['Gender'].unique())

filtered_df = df[
    (df['City'].isin(selected_city)) &
    (df['Category'].isin(selected_category)) &
    (df['Gender'].isin(selected_gender))
]

# ============================================
# KPIs
# ============================================
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total Revenue", f"E£ {filtered_df['TotalAmount'].sum():,.2f}")
kpi2.metric("Total Orders", f"{filtered_df['OrderID'].nunique():,}")
kpi3.metric("Average Order Value", f"E£ {filtered_df['TotalAmount'].mean():,.2f}")
kpi4.metric("Average Age", f"{filtered_df['CustomerAge'].mean():.1f} yrs")

st.markdown("---")

# ============================================
# MAIN DASHBOARD TABS
# ============================================
tab1, tab2, tab3 = st.tabs(["📊 Exploratory Visualizations", "📈 Correlation & Regression", "🧪 Statistical Analysis"])

with tab1:
    st.header("Exploratory Data Visualizations")
    col1, col2 = st.columns(2)

    with col1:
        # 1. PIE CHART: Payment Methods
        st.subheader("Payment Method Distribution")
        fig_pie, ax_pie = plt.subplots(figsize=(6, 4))
        payment_counts = filtered_df['PaymentMethod'].value_counts()
        # Generate colors from the Set2 colormap
        colors = plt.cm.Set2(np.linspace(0, 1, len(payment_counts)))
        ax_pie.pie(payment_counts, labels=payment_counts.index, autopct='%1.1f%%', startangle=90, colors=colors)
        ax_pie.axis('equal')
        st.pyplot(fig_pie)

        # 2. HISTOGRAM: Customer Age
        st.subheader("Customer Age Distribution")
        fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
        sns.histplot(filtered_df['CustomerAge'], bins=20, kde=True, ax=ax_hist, color='purple')
        ax_hist.set_xlabel("Age")
        st.pyplot(fig_hist)

    with col2:
        # 3. BOX PLOT: Total Amount by Category
        st.subheader("Total Amount Distribution by Category")
        fig_box, ax_box = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=filtered_df, x='Category', y='TotalAmount', ax=ax_box, palette="pastel")
        plt.xticks(rotation=45)
        st.pyplot(fig_box)

        # 4. BAR PLOT: Sales by City
        st.subheader("Total Revenue by City")
        fig_bar, ax_bar = plt.subplots(figsize=(6, 4))
        city_sales = filtered_df.groupby('City')['TotalAmount'].sum().sort_values(ascending=False)
        sns.barplot(x=city_sales.index, y=city_sales.values, ax=ax_bar, palette="Blues_r")
        plt.xticks(rotation=45)
        ax_bar.set_ylabel("Revenue (E£)")
        st.pyplot(fig_bar)

with tab2:
    st.header("Causal Analysis: Correlation & Regression")
    col3, col4 = st.columns(2)

    with col3:
        # 5. HEAT MAP: Correlation Matrix
        st.subheader("Pearson Correlation Heatmap")
        numeric_vars = ['CustomerAge', 'Quantity', 'UnitPrice', 'Discount', 'Rating', 'TotalAmount']
        corr_matrix = filtered_df[numeric_vars].corr()
        fig_heat, ax_heat = plt.subplots(figsize=(6, 5))
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", ax=ax_heat)
        st.pyplot(fig_heat)

    with col4:
        # 6. SCATTER PLOT: Unit Price vs Total Amount
        st.subheader("Unit Price vs Total Amount")
        fig_scatter, ax_scatter = plt.subplots(figsize=(6, 5))
        sns.scatterplot(data=filtered_df, x='UnitPrice', y='TotalAmount', hue='Gender', alpha=0.6, ax=ax_scatter)
        st.pyplot(fig_scatter)

    # 7. REGRESSION MODEL SUMMARY
    st.subheader("Multiple Linear Regression Output")
    st.markdown("Predicting `TotalAmount` using Quantity, UnitPrice, Discount, and Category.")
    try:
        formula = 'TotalAmount ~ Quantity + UnitPrice + Discount + C(Category)'
        model = smf.ols(formula, data=filtered_df).fit()
        st.code(model.summary().as_text(), language='text')
    except Exception as e:
        st.warning("Not enough data variance in the current filter selection to run regression.")

with tab3:
    st.header("Inferential Statistical Tests")

    # Independent T-Test
    st.subheader("1. Independent T-Test (Gender vs Total Amount)")
    male_spend = filtered_df[filtered_df['Gender'] == 'Male']['TotalAmount'].dropna()
    female_spend = filtered_df[filtered_df['Gender'] == 'Female']['TotalAmount'].dropna()
    t_stat, p_val = stats.ttest_ind(male_spend, female_spend, equal_var=False)
    st.write(f"**T-Statistic:** {t_stat:.4f}")
    st.write(f"**P-Value:** {p_val:.4e}")
    if p_val < 0.05:
        st.success("Result: There is a statistically significant difference in spending between Male and Female customers.")
    else:
        st.info("Result: No statistically significant difference in spending between Male and Female customers.")

    st.markdown("---")

    # ANOVA Test
    st.subheader("2. ANOVA Test (Category vs Total Amount)")
    categories = [group['TotalAmount'].dropna() for name, group in filtered_df.groupby('Category')]
    if len(categories) > 1:
        f_stat, anova_p = stats.f_oneway(*categories)
        st.write(f"**F-Statistic:** {f_stat:.4f}")
        st.write(f"**P-Value:** {anova_p:.4e}")
        if anova_p < 0.05:
            st.success("Result: There is a statistically significant difference in order values across different Product Categories.")
        else:
            st.info("Result: No statistically significant difference in order values across categories.")
    else:
        st.warning("Please select more than one category in the sidebar to run ANOVA.")
