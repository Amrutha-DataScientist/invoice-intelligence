
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import date

st.set_page_config(
    page_title="Invoice Intelligence",
    page_icon="📊",
    layout="wide"
)

# Load files
df = pd.read_csv("invoices.csv")
model = joblib.load("invoice_risk_model.pkl")

# Title
st.title("📊 Invoice Intelligence")
st.caption("Invoice Analytics & Payment Risk Prediction")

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

# Dashboard
st.header("Business Overview")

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
st.header("Payment Status Distribution")

fig, ax = plt.subplots(figsize=(8, 4))

df['status'].value_counts().plot(
    kind='bar', ax=ax
)

ax.set_xlabel("Payment Status")
ax.set_ylabel("Number of Invoices")
ax.set_title("Invoice Payment Status")

st.pyplot(fig)
plt.close(fig)

# Invoice amount chart
st.header("Invoice Amount Distribution")

fig, ax = plt.subplots(figsize=(8, 4))

sns.histplot(df['total'], bins=15, kde=True, ax=ax)

ax.set_xlabel("Invoice Amount")
ax.set_ylabel("Frequency")

st.pyplot(fig)
plt.close(fig)

# Invoice records
st.header("Invoice Records")
st.dataframe(df, use_container_width=True)

# ML prediction
st.divider()
st.header("🤖 Payment Risk Prediction")

st.write(
    "Enter new invoice details to estimate payment risk."
)

with st.form("prediction_form"):

    client = st.selectbox(
        "Select Client",
        sorted(df['client'].dropna().unique())
    )

    subtotal = st.number_input(
        "Invoice Subtotal",
        min_value=1.0,
        value=4500.0
    )

    tax_rate = st.number_input(
        "Tax Rate",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.01
    )

    issue_date = st.date_input(
        "Invoice Issue Date",
        value=date.today()
    )

    due_date = st.date_input(
        "Invoice Due Date",
        value=date.today()
    )

    submitted = st.form_submit_button(
        "Predict Payment Risk"
    )

if submitted:

    payment_period = (due_date - issue_date).days

    if payment_period <= 0:
        st.error("Due date must be after the issue date.")

    else:
        total = round(subtotal + (subtotal * tax_rate), 2)

        input_data = pd.DataFrame([{
            'client': client,
            'subtotal': subtotal,
            'tax_rate': tax_rate,
            'total': total,
            'issue_month': issue_date.month,
            'issue_day': issue_date.day,
            'issue_weekday': issue_date.weekday(),
            'payment_period': payment_period
        }])

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        st.metric(
            "Invoice Total",
            f"₹{total:,.2f}"
        )

        st.metric(
            "Risk Probability",
            f"{probability * 100:.2f}%"
        )

        if prediction == 1:
            st.error("High Payment Risk")
        else:
            st.success("Low Payment Risk")

        st.caption(
            "Experimental model estimate. "
            "Validate with more invoice data before business use."
        )

