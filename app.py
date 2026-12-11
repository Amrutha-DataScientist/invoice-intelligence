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
