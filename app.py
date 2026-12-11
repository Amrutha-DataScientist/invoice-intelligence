# =====================================================
# DOWNLOADABLE INVOICE REPORTS
# =====================================================

st.divider()
st.header("📥 Download Invoice Reports")

# 1. Download all invoice records
st.subheader("All Invoice Records")

csv_data = df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download All Invoices (CSV)",
    data=csv_data,
    file_name="invoice_records.csv",
    mime="text/csv"
)

# 2. Download overdue invoices
st.subheader("Overdue Invoice Records")

overdue_df = df[df['status'] == 'Overdue'].copy()

overdue_csv = overdue_df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download Overdue Invoices (CSV)",
    data=overdue_csv,
    file_name="overdue_invoices.csv",
    mime="text/csv"
)

# 3. Download invoice aging report
st.subheader("Invoice Aging Report")

aging_csv = aging_df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download Invoice Aging Report (CSV)",
    data=aging_csv,
    file_name="invoice_aging_report.csv",
    mime="text/csv"
)
# =====================================================
# INTERACTIVE INVOICE FILTERS
# =====================================================

st.divider()
st.header("🔎 Filter Invoice Records")

# Convert issue date
df['issue_date'] = pd.to_datetime(
    df['issue_date'], errors='coerce'
)

# Client filter
clients = ['All Clients'] + sorted(df['client'].dropna().unique().tolist())

selected_client = st.selectbox(
    "Select Client",
    clients
)

# Payment status filter
statuses = ['All Statuses'] + sorted(df['status'].dropna().unique().tolist())

selected_status = st.selectbox(
    "Select Payment Status",
    statuses
)

# Date range filter
valid_dates = df['issue_date'].dropna()

if not valid_dates.empty:
    start_date = st.date_input(
        "Start Date",
        value=valid_dates.min().date()
    )

    end_date = st.date_input(
        "End Date",
        value=valid_dates.max().date()
    )

    filtered_df = df.copy()

    if selected_client != 'All Clients':
        filtered_df = filtered_df[
            filtered_df['client'] == selected_client
        ]

    if selected_status != 'All Statuses':
        filtered_df = filtered_df[
            filtered_df['status'] == selected_status
        ]

    filtered_df = filtered_df[
        (filtered_df['issue_date'].dt.date >= start_date) &
        (filtered_df['issue_date'].dt.date <= end_date)
    ]

    st.subheader("Filtered Invoice Results")

    st.metric("Matching Invoices", len(filtered_df))

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    st.download_button(
        "📥 Download Filtered Invoices",
        data=filtered_df.to_csv(index=False).encode('utf-8'),
        file_name="filtered_invoice_records.csv",
        mime="text/csv"
    )
# =====================================================
# CLIENT PAYMENT RISK DASHBOARD
# =====================================================

st.divider()
st.header("👥 Client Payment Risk Analysis")

# Calculate client payment history
client_risk = df.groupby('client').agg(
    total_invoices=('invoice_id', 'count'),
    late_payments=('status', lambda x: (x == 'Paid late').sum()),
    overdue_payments=('status', lambda x: (x == 'Overdue').sum()),
    total_invoice_amount=('total', 'sum')
).reset_index()

# Calculate risk rate
client_risk['risk_rate'] = (
    (client_risk['late_payments'] +
     client_risk['overdue_payments']) /
    client_risk['total_invoices'] * 100
).round(2)

# Assign risk category
def risk_category(rate):
    if rate >= 60:
        return 'High Risk'
    elif rate >= 30:
        return 'Medium Risk'
    else:
        return 'Low Risk'

client_risk['risk_category'] = (
    client_risk['risk_rate'].apply(risk_category)
)

# Display client risk table
st.subheader("Client Payment History")

st.dataframe(
    client_risk.sort_values(
        'risk_rate', ascending=False
    ),
    use_container_width=True
)

# Risk category chart
st.subheader("Client Risk Distribution")

risk_counts = client_risk['risk_category'].value_counts().reset_index()
risk_counts.columns = ['Risk Category', 'Number of Clients']

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=risk_counts,
    x='Risk Category',
    y='Number of Clients',
    ax=ax
)

ax.set_title("Number of Clients by Payment Risk")
ax.set_xlabel("Risk Category")
ax.set_ylabel("Number of Clients")

st.pyplot(fig)
plt.close(fig)

# Download client risk report
st.download_button(
    label="📥 Download Client Risk Report",
    data=client_risk.to_csv(index=False).encode('utf-8'),
    file_name="client_payment_risk_report.csv",
    mime="text/csv"
)

# =====================================================
# PDF INVOICE ANALYTICS REPORT
# =====================================================

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO

st.divider()
st.header("📄 PDF Invoice Analytics Report")

def generate_pdf():

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()
    elements = []

    # Title
    elements.append(
        Paragraph("Invoice Intelligence Report", styles['Title'])
    )

    elements.append(Spacer(1, 20))

    # KPI calculations
    total_invoices = len(df)
    paid = (df['status'] == 'Paid').sum()
    late = (df['status'] == 'Paid late').sum()
    overdue = (df['status'] == 'Overdue').sum()

    total_amount = df['total'].sum()
    collected = df.loc[
        df['status'].isin(['Paid', 'Paid late']), 'total'
    ].sum()
    outstanding = df.loc[
        df['status'] == 'Overdue', 'total'
    ].sum()

    # KPI table
    data = [
        ["Metric", "Value"],
        ["Total Invoices", total_invoices],
        ["Paid Invoices", paid],
        ["Late Payments", late],
        ["Overdue Invoices", overdue],
        ["Total Invoice Value", f"Rs. {total_amount:,.2f}"],
        ["Total Collected", f"Rs. {collected:,.2f}"],
        ["Total Outstanding", f"Rs. {outstanding:,.2f}"]
    ]

    table = Table(data, colWidths=[250, 180])

    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('PADDING', (0, 0), (-1, -1), 8)
    ]))

    elements.append(table)
    elements.append(Spacer(1, 20))

    # Client risk table
    elements.append(
        Paragraph("Client Payment Risk Summary", styles['Heading2'])
    )

    risk_data = [
        ["Client", "Invoices", "Risk Rate", "Risk Category"]
    ]

    for _, row in client_risk.iterrows():
        risk_data.append([
            str(row['client']),
            int(row['total_invoices']),
            f"{row['risk_rate']}%",
            str(row['risk_category'])
        ])

    risk_table = Table(
        risk_data,
        colWidths=[180, 70, 80, 100],
        repeatRows=1
    )

    risk_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('PADDING', (0, 0), (-1, -1), 6),
        ('FONTSIZE', (0, 0), (-1, -1), 8)
    ]))

    elements.append(risk_table)

    doc.build(elements)

    buffer.seek(0)
    return buffer.getvalue()


pdf_data = generate_pdf()

st.download_button(
    label="📥 Download Invoice Analytics PDF",
    data=pdf_data,
    file_name="invoice_analytics_report.pdf",
    mime="application/pdf"
)
