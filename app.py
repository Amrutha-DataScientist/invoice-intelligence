
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Invoice Intelligence",
    page_icon="📊",
    layout="wide"
)

# Load dataset
df = pd.read_csv("invoices.csv")

# Dashboard title
st.title("📊 Invoice Intelligence")
st.caption("Invoice Analytics and Payment Risk Monitoring")

# KPI calculations
total_invoices = len(df)
paid = (df['status'] == 'Paid').sum()
late = (df['status'] == 'Paid late').sum()
overdue = (df['status'] == 'Overdue').sum()

total_value = df['total'].sum()
collected = df.loc[
    df['status'].isin(['Paid', 'Paid late']), 'total'
].sum()
outstanding = df.loc[
    df['status'] == 'Overdue', 'total'
].sum()

risk_rate = (late + overdue) / total_invoices * 100

# KPI cards
st.subheader("Business Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Invoices", total_invoices)
c2.metric("Paid Invoices", paid)
c3.metric("Overdue Invoices", overdue)
c4.metric("Payment Risk", f"{risk_rate:.1f}%")

c5, c6, c7 = st.columns(3)

c5.metric("Total Invoice Value", f"₹{total_value:,.2f}")
c6.metric("Total Collected", f"₹{collected:,.2f}")
c7.metric("Outstanding Amount", f"₹{outstanding:,.2f}")

st.divider()

# Payment status chart
st.subheader("Payment Status Distribution")

fig, ax = plt.subplots(figsize=(8, 4))

df['status'].value_counts().plot(
    kind='bar',
    ax=ax
)

ax.set_xlabel("Payment Status")
ax.set_ylabel("Number of Invoices")
ax.set_title("Invoice Payment Status")

st.pyplot(fig)
plt.close(fig)

# Invoice amount distribution
st.subheader("Invoice Amount Distribution")

fig, ax = plt.subplots(figsize=(8, 4))

sns.histplot(df['total'], bins=15, kde=True, ax=ax)

ax.set_xlabel("Invoice Amount")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of Invoice Values")

st.pyplot(fig)
plt.close(fig)

# Invoice data
st.subheader("Invoice Records")
st.dataframe(df, use_container_width=True)

