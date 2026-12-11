
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from io import BytesIO
from datetime import date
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

sns.set_theme(style="whitegrid")


# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    data = pd.read_csv("invoices.csv")

    date_columns = ["issue_date", "due_date", "paid_date"]

    for col in date_columns:
        if col in data.columns:
            data[col] = pd.to_datetime(data[col], errors="coerce")

    return data


@st.cache_resource
def load_model():
    if os.path.exists("invoice_risk_model.pkl"):
        return joblib.load("invoice_risk_model.pkl")
    return None


try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load invoices.csv: {e}")
    st.stop()


model = load_model()


# =====================================================
# DATA PREPARATION
# =====================================================

required_columns = [
    "invoice_id", "client", "issue_date", "due_date",
    "paid_date", "subtotal", "tax_rate", "tax",
    "total", "status", "days_late"
]

missing_columns = [c for c in required_columns if c not in df.columns]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


df["total"] = pd.to_numeric(df["total"], errors="coerce").fillna(0)
df["subtotal"] = pd.to_numeric(df["subtotal"], errors="coerce").fillna(0)
df["tax_rate"] = pd.to_numeric(df["tax_rate"], errors="coerce").fillna(0)
df["days_late"] = pd.to_numeric(df["days_late"], errors="coerce").fillna(0)

total_invoices = len(df)

paid_count = (df["status"] == "Paid").sum()
late_count = (df["status"] == "Paid late").sum()
overdue_count = (df["status"] == "Overdue").sum()

total_amount = df["total"].sum()

collected_amount = df.loc[
    df["status"].isin(["Paid", "Paid late"]), "total"
].sum()

outstanding_amount = df.loc[
    df["status"] == "Overdue", "total"
].sum()

risk_count = late_count + overdue_count

risk_rate = (
    risk_count / total_invoices * 100
    if total_invoices else 0
)


# =====================================================
# CLIENT RISK ANALYSIS DATA
# =====================================================

client_risk = df.groupby("client").agg(
    total_invoices=("invoice_id", "count"),
    late_payments=("status", lambda x: (x == "Paid late").sum()),
    overdue_payments=("status", lambda x: (x == "Overdue").sum()),
    total_invoice_amount=("total", "sum")
).reset_index()

client_risk["risk_rate"] = (
    (client_risk["late_payments"] + client_risk["overdue_payments"])
    / client_risk["total_invoices"] * 100
).round(2)

client_risk["risk_category"] = client_risk["risk_rate"].apply(
    lambda x: "High" if x >= 60
    else "Medium" if x >= 30
    else "Low"
)


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("📊 Invoice Intelligence")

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
st.sidebar.caption("Invoice Intelligence | Analytics & Risk Prediction")


# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("📊 Invoice Intelligence Dashboard")
    st.write("Monitor invoice performance, payments and business risk.")

    # KPI CARDS
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Invoices", f"{total_invoices:,}")
    c2.metric("Total Invoice Value", f"₹{total_amount:,.2f}")
    c3.metric("Collected Amount", f"₹{collected_amount:,.2f}")
    c4.metric("Outstanding Amount", f"₹{outstanding_amount:,.2f}")

    c5, c6, c7, c8 = st.columns(4)

    c5.metric("Paid Invoices", paid_count)
    c6.metric("Paid Late", late_count)
    c7.metric("Overdue Invoices", overdue_count)
    c8.metric("Payment Risk Rate", f"{risk_rate:.2f}%")

    st.divider()

    # PAYMENT STATUS DISTRIBUTION
    st.subheader("💳 Payment Status Distribution")

    status_counts = df["status"].value_counts()

    fig, ax = plt.subplots(figsize=(7, 4))
    status_counts.plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax,
        startangle=90
    )
    ax.set_ylabel("")
    st.pyplot(fig)
    plt.close(fig)

    # INVOICE AMOUNT DISTRIBUTION
    st.subheader("💰 Invoice Amount Distribution")

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(
        data=df,
        x="total",
        bins=20,
        kde=True,
        ax=ax
    )
    ax.set_xlabel("Invoice Amount (₹)")
    ax.set_ylabel("Number of Invoices")
    st.pyplot(fig)
    plt.close(fig)

    # MONTHLY INVOICE TRENDS
    st.divider()
    st.subheader("📈 Monthly Invoice Trends")

    monthly_df = df.dropna(subset=["issue_date"]).copy()

    monthly_summary = monthly_df.set_index("issue_date").resample("MS").agg(
        invoice_count=("invoice_id", "count"),
        invoice_value=("total", "sum")
    ).reset_index()

    if not monthly_summary.empty:

        fig, ax = plt.subplots(figsize=(10, 4))
        sns.lineplot(
            data=monthly_summary,
            x="issue_date",
            y="invoice_value",
            marker="o",
            ax=ax
        )
        ax.set_title("Monthly Invoice Value")
        ax.set_xlabel("Month")
        ax.set_ylabel("Invoice Value (₹)")
        plt.xticks(rotation=45)
        st.pyplot(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4))
        sns.barplot(
            data=monthly_summary,
            x="issue_date",
            y="invoice_count",
            ax=ax
        )
        ax.set_title("Monthly Invoice Count")
        ax.set_xlabel("Month")
        ax.set_ylabel("Number of Invoices")
        plt.xticks(rotation=45)
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Monthly Invoice Summary")
        st.dataframe(monthly_summary, use_container_width=True)

        monthly_download = monthly_summary.copy()
        monthly_download["issue_date"] = (
            monthly_download["issue_date"].dt.strftime("%B %Y")
        )

        monthly_download = monthly_download.rename(columns={
            "issue_date": "Month",
            "invoice_count": "Total Invoices",
            "invoice_value": "Total Invoice Value"
        })

        st.download_button(
            "⬇️ Download Monthly Report",
            data=monthly_download.to_csv(index=False).encode("utf-8"),
            file_name="monthly_invoice_report.csv",
            mime="text/csv"
        )

    else:
        st.info("No valid invoice dates available for monthly analysis.")

    # BUSINESS INSIGHTS
    st.divider()
    st.subheader("💡 Business Insights")

    if risk_rate >= 30:
        st.warning(
            f"Payment risk is {risk_rate:.2f}%. "
            "Review late and overdue invoices."
        )
    else:
        st.success("Payment risk is currently below 30%.")

    st.info(f"Outstanding amount: ₹{outstanding_amount:,.2f}")

    if overdue_count > 0:
        st.warning(f"{overdue_count} invoices currently have overdue status.")
    else:
        st.success("No overdue invoices found.")


# =====================================================
# INVOICE RECORDS
# =====================================================

elif page == "Invoice Records":

    st.title("📄 Invoice Records")
    st.write("Search, filter and download invoice records.")

    search_term = st.text_input("🔍 Search Invoice ID or Client")

    col1, col2 = st.columns(2)

    with col1:
        client_options = ["All"] + sorted(
            df["client"].dropna().unique().tolist()
        )
        selected_client = st.selectbox("Select Client", client_options)

    with col2:
        status_options = ["All"] + sorted(
            df["status"].dropna().unique().tolist()
        )
        selected_status = st.selectbox("Payment Status", status_options)

    filtered_df = df.copy()

    if search_term:
        search_text = search_term.lower()
        filtered_df = filtered_df[
            filtered_df["invoice_id"].astype(str).str.lower().str.contains(
                search_text, na=False
            )
            | filtered_df["client"].astype(str).str.lower().str.contains(
                search_text, na=False
            )
        ]

    if selected_client != "All":
        filtered_df = filtered_df[
            filtered_df["client"] == selected_client
        ]

    if selected_status != "All":
        filtered_df = filtered_df[
            filtered_df["status"] == selected_status
        ]

    # DATE FILTER
    valid_dates = df["issue_date"].dropna()

    if not valid_dates.empty:
        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()

        col1, col2 = st.columns(2)

        with col1:
            start_date = st.date_input(
                "Issue Date From",
                value=min_date,
                min_value=min_date,
                max_value=max_date
            )

        with col2:
            end_date = st.date_input(
                "Issue Date To",
                value=max_date,
                min_value=min_date,
                max_value=max_date
            )

        if start_date > end_date:
            st.error("Start date cannot be after end date.")
        else:
            filtered_df = filtered_df[
                filtered_df["issue_date"].dt.date.between(
                    start_date, end_date
                )
            ]

    st.subheader(f"Showing {len(filtered_df)} invoices")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Invoice Records",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="invoice_records.csv",
        mime="text/csv"
    )


# =====================================================
# INVOICE AGING
# =====================================================

elif page == "Invoice Aging":

    st.title("⏳ Invoice Aging Analysis")
    st.write("Understand how long overdue invoices have remained unpaid.")

    aging_df = df[df["status"] == "Overdue"].copy()

    today = pd.Timestamp.today().normalize()

    aging_df["days_overdue"] = (
        today - aging_df["due_date"]
    ).dt.days

    aging_df = aging_df.dropna(subset=["days_overdue"])
    aging_df = aging_df[aging_df["days_overdue"] >= 0]

    if not aging_df.empty:

        aging_df["aging_category"] = pd.cut(
            aging_df["days_overdue"],
            bins=[-1, 30, 60, 90, float("inf")],
            labels=["0-30 Days", "31-60 Days", "61-90 Days", "90+ Days"]
        )

        aging_summary = aging_df.groupby(
            "aging_category",
            observed=False
        ).agg(
            invoice_count=("invoice_id", "count"),
            outstanding_amount=("total", "sum")
        ).reset_index()

        c1, c2 = st.columns(2)

        c1.metric("Overdue Invoices", len(aging_df))
        c2.metric(
            "Overdue Amount",
            f"₹{aging_df['total'].sum():,.2f}"
        )

        st.subheader("Invoice Aging Categories")
        st.dataframe(aging_summary, use_container_width=True)

        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(
            data=aging_summary,
            x="aging_category",
            y="outstanding_amount",
            ax=ax
        )
        ax.set_xlabel("Aging Category")
        ax.set_ylabel("Outstanding Amount (₹)")
        ax.set_title("Outstanding Amount by Aging Category")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Overdue Invoice Details")
        st.dataframe(aging_df, use_container_width=True)

        st.download_button(
            "⬇️ Download Aging Report",
            data=aging_summary.to_csv(index=False).encode("utf-8"),
            file_name="invoice_aging_report.csv",
            mime="text/csv"
        )

        st.download_button(
            "⬇️ Download Overdue Invoices",
            data=aging_df.to_csv(index=False).encode("utf-8"),
            file_name="overdue_invoices.csv",
            mime="text/csv"
        )

    else:
        st.success("No overdue invoices found.")


# =====================================================
# CLIENT RISK ANALYSIS
# =====================================================

elif page == "Client Risk Analysis":

    st.title("👥 Client Payment Risk Analysis")

    st.write(
        "Identify clients with frequent late payments "
        "and overdue invoices."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Clients", len(client_risk))
    c2.metric(
        "High Risk Clients",
        (client_risk["risk_category"] == "High").sum()
    )
    c3.metric(
        "Medium Risk Clients",
        (client_risk["risk_category"] == "Medium").sum()
    )

    st.divider()

    st.subheader("Client Risk Summary")

    st.dataframe(
        client_risk.sort_values(
            "risk_rate",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=client_risk.sort_values("risk_rate", ascending=False),
        x="client",
        y="risk_rate",
        ax=ax
    )

    ax.set_title("Client Payment Risk Rate")
    ax.set_xlabel("Client")
    ax.set_ylabel("Risk Rate (%)")
    ax.tick_params(axis="x", rotation=45)

    st.pyplot(fig)
    plt.close(fig)

    st.download_button(
        "⬇️ Download Client Risk Report",
        data=client_risk.to_csv(index=False).encode("utf-8"),
        file_name="client_payment_risk_report.csv",
        mime="text/csv"
    )

    st.caption(
        "Risk rates are based on historical invoice statuses. "
        "Clients with few invoices may have unstable risk rates."
    )


# =====================================================
# ML PREDICTION
# =====================================================

elif page == "ML Prediction":

    st.title("🤖 ML Payment Risk Prediction")

    st.write(
        "Estimate payment risk for a new invoice using the trained model."
    )

    if model is None:
        st.error(
            "Model file not found. Add invoice_risk_model.pkl "
            "to your project repository."
        )

    else:

        st.info(
            "This model is experimental and was trained on a small dataset. "
            "Use predictions as decision support, not as a guarantee."
        )

        with st.form("prediction_form"):

            col1, col2 = st.columns(2)

            with col1:
                client = st.selectbox(
                    "Client",
                    sorted(df["client"].dropna().unique().tolist())
                )

                subtotal = st.number_input(
                    "Invoice Subtotal (₹)",
                    min_value=0.0,
                    value=4000.0,
                    step=100.0
                )

                tax_rate = st.number_input(
                    "Tax Rate",
                    min_value=0.0,
                    value=0.18,
                    step=0.01,
                    format="%.2f"
                )

                issue_date = st.date_input(
                    "Invoice Issue Date",
                    value=date.today()
                )

            with col2:
                due_date = st.date_input(
                    "Invoice Due Date",
                    value=date.today()
                )

                payment_period = st.text_input(
                    "Payment Period",
                    value="Monthly"
                )

            submitted = st.form_submit_button(
                "🔮 Predict Payment Risk"
            )

        if submitted:

            if due_date < issue_date:
                st.error("Due date cannot be earlier than issue date.")

            else:

                total = subtotal + (subtotal * tax_rate)

                input_data = pd.DataFrame([{
                    "client": client,
                    "subtotal": subtotal,
                    "tax_rate": tax_rate,
                    "total": total,
                    "issue_month": issue_date.month,
                    "issue_day": issue_date.day,
                    "issue_weekday": issue_date.weekday(),
                    "payment_period": payment_period
                }])

                try:
                    prediction = model.predict(input_data)[0]

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(input_data)[0]
                        risk_probability = float(probabilities[-1]) * 100
                    else:
                        risk_probability = None

                    st.divider()
                    st.subheader("Prediction Result")

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Invoice Total",
                        f"₹{total:,.2f}"
                    )

                    if risk_probability is not None:
                        c2.metric(
                            "Risk Probability",
                            f"{risk_probability:.2f}%"
                        )

                    if int(prediction) == 1:
                        st.error("⚠️ High Payment Risk")
                        st.write(
                            "Consider reviewing the client's payment history "
                            "and following up before the due date."
                        )
                    else:
                        st.success("✅ Lower Payment Risk")
                        st.write(
                            "The model predicts a lower payment risk "
                            "for this invoice."
                        )

                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    st.warning(
                        "Check that the input columns and category values "
                        "match the features used during model training."
                    )


# =====================================================
# REPORTS
# =====================================================

elif page == "Reports":

    st.title("📑 Invoice Reports")

    st.write("Download invoice analytics and business reports.")

    st.subheader("CSV Reports")

    st.download_button(
        "⬇️ All Invoice Records",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="all_invoice_records.csv",
        mime="text/csv"
    )

    st.download_button(
        "⬇️ Overdue Invoice Report",
        data=df[df["status"] == "Overdue"].to_csv(index=False).encode("utf-8"),
        file_name="overdue_invoices.csv",
        mime="text/csv"
    )

    st.download_button(
        "⬇️ Client Risk Report",
        data=client_risk.to_csv(index=False).encode("utf-8"),
        file_name="client_risk_report.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("📄 PDF Invoice Analytics Report")

    def create_pdf_report():

        buffer = BytesIO()

        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=35,
            leftMargin=35,
            topMargin=35,
            bottomMargin=35
        )

        styles = getSampleStyleSheet()
        elements = []

        elements.append(
            Paragraph("Invoice Intelligence Report", styles["Title"])
        )
        elements.append(Spacer(1, 15))

        elements.append(
            Paragraph(
                f"Total Invoices: {total_invoices}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"Total Invoice Value: ₹{total_amount:,.2f}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"Collected Amount: ₹{collected_amount:,.2f}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"Outstanding Amount: ₹{outstanding_amount:,.2f}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"Payment Risk Rate: {risk_rate:.2f}%",
                styles["Normal"]
            )
        )

        elements.append(Spacer(1, 20))
        elements.append(
            Paragraph("Client Payment Risk Summary", styles["Heading2"])
        )

        table_data = [[
            "Client", "Invoices", "Late", "Overdue", "Risk %"
        ]]

        for _, row in client_risk.iterrows():
            table_data.append([
                str(row["client"])[:22],
                str(row["total_invoices"]),
                str(row["late_payments"]),
                str(row["overdue_payments"]),
                f"{row['risk_rate']:.2f}%"
            ])

        table = Table(
            table_data,
            colWidths=[175, 65, 55, 65, 65],
            repeatRows=1
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5E")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("FONTSIZE", (0, 0), (-1, -1), 8)
        ]))

        elements.append(table)
        doc.build(elements)

        buffer.seek(0)
        return buffer.getvalue()

    try:
        pdf_data = create_pdf_report()

        st.download_button(
            "⬇️ Download PDF Analytics Report",
            data=pdf_data,
            file_name="invoice_analytics_report.pdf",
            mime="application/pdf"
        )

    except Exception as e:
        st.error(f"PDF generation failed: {e}")


# =====================================================
# PAYMENT REMINDERS
# =====================================================

elif page == "Payment Reminders":

    st.title("📧 Payment Reminder Generator")

    st.write(
        "Generate payment reminder messages for overdue invoices."
    )

    overdue_df = df[df["status"] == "Overdue"].copy()

    if overdue_df.empty:

        st.success("No overdue invoices available for reminders.")

    else:

        overdue_df["invoice_id"] = overdue_df["invoice_id"].astype(str)

        selected_invoice = st.selectbox(
            "Select Overdue Invoice",
            overdue_df["invoice_id"].tolist()
        )

        selected_row = overdue_df[
            overdue_df["invoice_id"] == selected_invoice
        ].iloc[0]

        client_name = selected_row["client"]
        invoice_amount = selected_row["total"]
        due_date_value = selected_row["due_date"]

        if pd.notna(due_date_value):

            days_overdue = (
                pd.Timestamp.today().normalize() - due_date_value.normalize()
            ).days

            days_overdue = max(days_overdue, 0)

        else:
            days_overdue = 0

        c1, c2, c3 = st.columns(3)

        c1.metric("Invoice ID", selected_invoice)
        c2.metric("Invoice Amount", f"₹{invoice_amount:,.2f}")
        c3.metric("Days Overdue", days_overdue)

        st.divider()

        reminder_message = f"""
Subject: Payment Reminder – Invoice {selected_invoice}

Dear {client_name},

We hope you are doing well.

This is a friendly reminder that payment for invoice
{selected_invoice}, amounting to ₹{invoice_amount:,.2f},
is currently overdue.

Due Date: {due_date_value.strftime('%d-%m-%Y') if pd.notna(due_date_value) else 'Not available'}
Days Overdue: {days_overdue}

We kindly request you to arrange the payment at your earliest convenience.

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
            "⬇️ Download Reminder",
            data=reminder_message,
            file_name=f"payment_reminder_{selected_invoice}.txt",
            mime="text/plain"
        )

        st.caption(
            "This feature generates reminder messages for download. "
            "It does not send emails automatically."
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Invoice Intelligence | Invoice Analytics | "
    "Payment Risk Analysis | ML Prediction"
)
