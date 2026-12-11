
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from datetime import date
from io import BytesIO

# PDF libraries
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Invoice Intelligence",
    page_icon="📊",
    layout="wide"
)


# =====================================================
# LOAD DATA AND MODEL
# =====================================================

@st.cache_data
def load_data():
    data = pd.read_csv("invoices.csv")

    for col in ["issue_date", "due_date", "paid_date"]:
        data[col] = pd.to_datetime(data[col], errors="coerce")

    return data


@st.cache_resource
def load_model():
    return joblib.load("invoice_risk_model.pkl")


df = load_data()
model = load_model()


# =====================================================
# COMMON CALCULATIONS
# =====================================================

total_invoices = len(df)

paid_count = (df["status"] == "Paid").sum()
late_count = (df["status"] == "Paid late").sum()
overdue_count = (df["status"] == "Overdue").sum()

total_amount = df["total"].sum()

collected = df.loc[
    df["status"].isin(["Paid", "Paid late"]), "total"
].sum()

outstanding = df.loc[
    df["status"] == "Overdue", "total"
].sum()

risk_rate = (
    (late_count + overdue_count) / total_invoices * 100
    if total_invoices else 0
)


# =====================================================
# CLIENT RISK CALCULATION
# =====================================================

client_risk = df.groupby("client").agg(
    total_invoices=("invoice_id", "count"),
    late_payments=("status", lambda x: (x == "Paid late").sum()),
    overdue_payments=("status", lambda x: (x == "Overdue").sum()),
    total_invoice_amount=("total", "sum")
).reset_index()

client_risk["risk_rate"] = (
    (client_risk["late_payments"] +
     client_risk["overdue_payments"]) /
    client_risk["total_invoices"] * 100
).round(2)


def risk_category(rate):
    if rate >= 60:
        return "High Risk"
    elif rate >= 30:
        return "Medium Risk"
    return "Low Risk"


client_risk["risk_category"] = (
    client_risk["risk_rate"].apply(risk_category)
)


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("📊 Invoice Intelligence")

st.sidebar.caption("Invoice Management & Payment Risk")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Invoice Records",
        "Invoice Aging",
        "Client Risk Analysis",
        "ML Prediction",
        "Reports",
        "Payment Reminders"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Invoice Intelligence | ML Dashboard")


# =====================================================
# PAGE 1: DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("📊 Invoice Intelligence Dashboard")

    st.write(
        "Monitor invoice performance, payment collections "
        "and outstanding balances."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Invoices", total_invoices)
    col2.metric("Paid Invoices", paid_count)
    col3.metric("Late Payments", late_count)
    col4.metric("Overdue Invoices", overdue_count)

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Invoice Value", f"₹{total_amount:,.2f}")
    col2.metric("Total Collected", f"₹{collected:,.2f}")
    col3.metric("Total Outstanding", f"₹{outstanding:,.2f}")

    st.divider()

    st.subheader("Payment Status Distribution")

    status_counts = df["status"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.barplot(
        x=status_counts.index,
        y=status_counts.values,
        ax=ax
    )

    ax.set_xlabel("Payment Status")
    ax.set_ylabel("Number of Invoices")
    ax.set_title("Invoice Payment Status")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Invoice Amount Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(
        df["total"],
        kde=True,
        ax=ax
    )

    ax.set_title("Invoice Amount Distribution")
    ax.set_xlabel("Invoice Amount")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("💡 Business Insights")

    st.metric("Payment Risk Rate", f"{risk_rate:.2f}%")

    if risk_rate >= 30:
        st.warning(
            "Payment risk is high. Consider improving payment follow-ups."
        )
    else:
        st.success("Historical payment risk is relatively low.")

    if overdue_count > 0:
        st.warning(
            f"₹{outstanding:,.2f} remains outstanding "
            f"across {overdue_count} overdue invoices."
        )

    st.subheader("Recent Invoice Records")

    st.dataframe(
        df.tail(10),
        use_container_width=True
    )


# =====================================================
# PAGE 2: INVOICE RECORDS
# =====================================================

elif page == "Invoice Records":

    st.title("📄 Invoice Records")

    st.subheader("Search Invoice")

    search_term = st.text_input(
        "Search by Invoice ID or Client Name",
        placeholder="Example: INV-24001 or Redwood Print Shop"
    )

    filtered_df = df.copy()

    if search_term:
        filtered_df = filtered_df[
            filtered_df["invoice_id"].astype(str).str.contains(
                search_term, case=False, na=False
            ) |
            filtered_df["client"].astype(str).str.contains(
                search_term, case=False, na=False
            )
        ]

    st.subheader("Filter Invoice Records")

    col1, col2 = st.columns(2)

    clients = ["All Clients"] + sorted(
        df["client"].dropna().unique().tolist()
    )

    statuses = ["All Statuses"] + sorted(
        df["status"].dropna().unique().tolist()
    )

    with col1:
        selected_client = st.selectbox(
            "Select Client",
            clients
        )

    with col2:
        selected_status = st.selectbox(
            "Select Payment Status",
            statuses
        )

    valid_dates = df["issue_date"].dropna()

    if not valid_dates.empty:

        col1, col2 = st.columns(2)

        with col1:
            start_date = st.date_input(
                "Start Date",
                value=valid_dates.min().date()
            )

        with col2:
            end_date = st.date_input(
                "End Date",
                value=valid_dates.max().date()
            )

        if start_date > end_date:
            st.error("Start date cannot be after end date.")

        else:

            if selected_client != "All Clients":
                filtered_df = filtered_df[
                    filtered_df["client"] == selected_client
                ]

            if selected_status != "All Statuses":
                filtered_df = filtered_df[
                    filtered_df["status"] == selected_status
                ]

            filtered_df = filtered_df[
                (filtered_df["issue_date"].dt.date >= start_date) &
                (filtered_df["issue_date"].dt.date <= end_date)
            ]

            st.subheader("Filtered Invoice Results")

            st.metric("Matching Invoices", len(filtered_df))

            st.dataframe(
                filtered_df,
                use_container_width=True
            )

            st.download_button(
                "📥 Download Filtered Invoices",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="filtered_invoice_records.csv",
                mime="text/csv"
            )

    if search_term and filtered_df.empty:
        st.warning("No matching invoices found.")


# =====================================================
# PAGE 3: INVOICE AGING
# =====================================================

elif page == "Invoice Aging":

    st.title("⏳ Invoice Aging Analysis")

    aging_df = df[df["status"] == "Overdue"].copy()

    today = pd.Timestamp.today().normalize()

    aging_df["days_overdue"] = (
        today - aging_df["due_date"]
    ).dt.days

    aging_df = aging_df.dropna(subset=["days_overdue"])

    aging_df["aging_category"] = pd.cut(
        aging_df["days_overdue"],
        bins=[-1, 30, 60, 90, float("inf")],
        labels=[
            "0-30 Days",
            "31-60 Days",
            "61-90 Days",
            "90+ Days"
        ]
    )

    aging_summary = aging_df.groupby(
        "aging_category",
        observed=False
    ).agg(
        invoice_count=("invoice_id", "count"),
        outstanding_amount=("total", "sum")
    ).reset_index()

    col1, col2 = st.columns(2)

    col1.metric("Overdue Invoices", len(aging_df))

    col2.metric(
        "Total Overdue Amount",
        f"₹{aging_df['total'].sum():,.2f}"
    )

    st.subheader("Overdue Invoice Aging Summary")

    st.dataframe(
        aging_summary,
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=aging_summary,
        x="aging_category",
        y="outstanding_amount",
        ax=ax
    )

    ax.set_title("Outstanding Amount by Invoice Aging")
    ax.set_xlabel("Aging Category")
    ax.set_ylabel("Outstanding Amount")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Overdue Invoice Details")

    st.dataframe(
        aging_df[
            [
                "invoice_id",
                "client",
                "due_date",
                "days_overdue",
                "total",
                "aging_category"
            ]
        ],
        use_container_width=True
    )

    st.download_button(
        "📥 Download Invoice Aging Report",
        data=aging_df.to_csv(index=False).encode("utf-8"),
        file_name="invoice_aging_report.csv",
        mime="text/csv"
    )


# =====================================================
# PAGE 4: CLIENT RISK ANALYSIS
# =====================================================

elif page == "Client Risk Analysis":

    st.title("👥 Client Payment Risk Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Clients", len(client_risk))

    col2.metric(
        "High Risk Clients",
        (client_risk["risk_category"] == "High Risk").sum()
    )

    col3.metric(
        "Medium Risk Clients",
        (client_risk["risk_category"] == "Medium Risk").sum()
    )

    st.subheader("Client Payment History")

    st.dataframe(
        client_risk.sort_values(
            "risk_rate",
            ascending=False
        ),
        use_container_width=True
    )

    st.subheader("Client Risk Distribution")

    risk_counts = (
        client_risk["risk_category"]
        .value_counts()
        .reset_index()
    )

    risk_counts.columns = [
        "Risk Category",
        "Number of Clients"
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        data=risk_counts,
        x="Risk Category",
        y="Number of Clients",
        ax=ax
    )

    ax.set_title("Number of Clients by Payment Risk")
    ax.set_xlabel("Risk Category")
    ax.set_ylabel("Number of Clients")

    st.pyplot(fig)
    plt.close(fig)

    highest_risk = client_risk.sort_values(
        "risk_rate",
        ascending=False
    ).iloc[0]

    st.subheader("Highest Historical Risk Client")

    st.write(f"Client: **{highest_risk['client']}**")
    st.write(f"Risk Rate: **{highest_risk['risk_rate']:.2f}%**")

    st.caption(
        "Historical risk is descriptive, not a model prediction. "
        "Rates based on very few invoices may be unstable."
    )

    st.download_button(
        "📥 Download Client Risk Report",
        data=client_risk.to_csv(index=False).encode("utf-8"),
        file_name="client_payment_risk_report.csv",
        mime="text/csv"
    )


# =====================================================
# PAGE 5: ML PREDICTION
# =====================================================

elif page == "ML Prediction":

    st.title("🤖 Invoice Payment Risk Prediction")

    st.write(
        "Enter invoice information to estimate payment risk."
    )

    client_options = sorted(
        df["client"].dropna().unique().tolist()
    )

    with st.form("prediction_form"):

        client = st.selectbox(
            "Select Client",
            client_options
        )

        subtotal = st.number_input(
            "Invoice Subtotal (₹)",
            min_value=0.0,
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

        if due_date < issue_date:
            st.error("Due date cannot be earlier than issue date.")

        else:

            tax = subtotal * tax_rate
            total = subtotal + tax

            input_data = pd.DataFrame([{
                "client": client,
                "subtotal": subtotal,
                "tax_rate": tax_rate,
                "total": total,
                "issue_month": issue_date.month,
                "issue_day": issue_date.day,
                "issue_weekday": issue_date.weekday(),
                "payment_period": (due_date - issue_date).days
            }])

            prediction = model.predict(input_data)[0]

            probability = model.predict_proba(
                input_data
            )[0][1] * 100

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Invoice Total",
                f"₹{total:,.2f}"
            )

            col2.metric(
                "Risk Probability",
                f"{probability:.2f}%"
            )

            if prediction == 1:
                st.error("⚠️ High Payment Risk")
            else:
                st.success("✅ Low Payment Risk")

            st.caption(
                "This is an experimental model trained on a small "
                "dataset. Predictions and probabilities are not "
                "production-validated."
            )


# =====================================================
# PAGE 6: REPORTS
# =====================================================

elif page == "Reports":

    st.title("📥 Invoice Reports")

    st.subheader("Download All Invoice Records")

    st.download_button(
        "Download All Invoices (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="invoice_records.csv",
        mime="text/csv"
    )

    st.subheader("Download Overdue Invoices")

    overdue_df = df[df["status"] == "Overdue"].copy()

    st.download_button(
        "Download Overdue Invoices (CSV)",
        data=overdue_df.to_csv(index=False).encode("utf-8"),
        file_name="overdue_invoices.csv",
        mime="text/csv"
    )

    st.subheader("Download Client Risk Report")

    st.download_button(
        "Download Client Risk (CSV)",
        data=client_risk.to_csv(index=False).encode("utf-8"),
        file_name="client_payment_risk_report.csv",
        mime="text/csv"
    )

    # PDF report generation

    st.divider()

    st.subheader("📄 PDF Invoice Analytics Report")

    def generate_pdf():

        buffer = BytesIO()

        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4
        )

        styles = getSampleStyleSheet()
        elements = []

        elements.append(
            Paragraph(
                "Invoice Intelligence Report",
                styles["Title"]
            )
        )

        elements.append(Spacer(1, 20))

        data = [
            ["Metric", "Value"],
            ["Total Invoices", total_invoices],
            ["Paid Invoices", paid_count],
            ["Late Payments", late_count],
            ["Overdue Invoices", overdue_count],
            ["Total Invoice Value", f"Rs. {total_amount:,.2f}"],
            ["Total Collected", f"Rs. {collected:,.2f}"],
            ["Total Outstanding", f"Rs. {outstanding:,.2f}"]
        ]

        table = Table(
            data,
            colWidths=[250, 180]
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8)
        ]))

        elements.append(table)
        elements.append(Spacer(1, 20))

        elements.append(
            Paragraph(
                "Client Payment Risk Summary",
                styles["Heading2"]
            )
        )

        risk_data = [
            ["Client", "Invoices", "Risk Rate", "Category"]
        ]

        for _, row in client_risk.iterrows():
            risk_data.append([
                str(row["client"]),
                int(row["total_invoices"]),
                f"{row['risk_rate']}%",
                str(row["risk_category"])
            ])

        risk_table = Table(
            risk_data,
            colWidths=[180, 70, 80, 100],
            repeatRows=1
        )

        risk_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("FONTSIZE", (0, 0), (-1, -1), 8)
        ]))

        elements.append(risk_table)

        doc.build(elements)

        buffer.seek(0)

        return buffer.getvalue()

    pdf_data = generate_pdf()

    st.download_button(
        "📥 Download Invoice Analytics PDF",
        data=pdf_data,
        file_name="invoice_analytics_report.pdf",
        mime="application/pdf"
    )


# =====================================================
# PAGE 7: PAYMENT REMINDERS
# =====================================================

elif page == "Payment Reminders":

    st.title("📧 Payment Reminder Generator")

    reminder_df = df[
        df["status"] == "Overdue"
    ].copy()

    if not reminder_df.empty:

        selected_invoice = st.selectbox(
            "Select Overdue Invoice",
            reminder_df["invoice_id"].tolist()
        )

        invoice = reminder_df[
            reminder_df["invoice_id"] == selected_invoice
        ].iloc[0]

        client_name = invoice["client"]
        invoice_id = invoice["invoice_id"]
        amount = invoice["total"]
        due_date = invoice["due_date"]

        today = pd.Timestamp.today().normalize()

        days_overdue = (today - due_date).days

        col1, col2, col3 = st.columns(3)

        col1.metric("Client", client_name)
        col2.metric("Invoice Amount", f"₹{amount:,.2f}")
        col3.metric("Days Overdue", days_overdue)

        reminder_message = f"""
Subject: Payment Reminder - Invoice {invoice_id}

Dear {client_name},

This is a friendly reminder that payment for invoice
{invoice_id}, amounting to ₹{amount:,.2f}, was due on
{due_date.strftime('%d-%m-%Y')}.

Our records indicate that this payment is still outstanding
and is currently {days_overdue} days overdue.

Kindly arrange the payment at your earliest convenience.

If you have already made the payment, please ignore this reminder.

Thank you for your cooperation.

Best Regards,
Accounts Receivable Team
"""

        st.subheader("Generated Payment Reminder")

        st.text_area(
            "Reminder Message",
            value=reminder_message,
            height=300
        )

        st.download_button(
            "📥 Download Payment Reminder",
            data=reminder_message,
            file_name=f"payment_reminder_{invoice_id}.txt",
            mime="text/plain"
        )

    else:

        st.success(
            "No overdue invoices. Great payment performance!"
        )

