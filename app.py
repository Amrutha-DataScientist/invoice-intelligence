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
