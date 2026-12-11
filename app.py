
# Invoice Aging Analysis
st.divider()
st.header("⏳ Invoice Aging Analysis")

# Convert dates
df['due_date'] = pd.to_datetime(df['due_date'], errors='coerce')

# Select unpaid overdue invoices
aging_df = df[df['status'] == 'Overdue'].copy()

# Calculate overdue days as of today
today = pd.Timestamp.today().normalize()

aging_df['days_overdue'] = (
    today - aging_df['due_date']
).dt.days

# Create aging categories
aging_df['aging_category'] = pd.cut(
    aging_df['days_overdue'],
    bins=[-1, 30, 60, 90, float('inf')],
    labels=['0-30 Days', '31-60 Days', '61-90 Days', '90+ Days']
)

# Summary
aging_summary = aging_df.groupby(
    'aging_category',
    observed=False
).agg(
    invoice_count=('invoice_id', 'count'),
    outstanding_amount=('total', 'sum')
).reset_index()

st.subheader("Overdue Invoice Aging Summary")

st.dataframe(
    aging_summary,
    use_container_width=True
)

# Chart
fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=aging_summary,
    x='aging_category',
    y='outstanding_amount',
    ax=ax
)

ax.set_title("Outstanding Amount by Invoice Aging")
ax.set_xlabel("Aging Category")
ax.set_ylabel("Outstanding Amount")

st.pyplot(fig)
plt.close(fig)

# Detailed overdue records
st.subheader("Overdue Invoice Details")

st.dataframe(
    aging_df[
        ['invoice_id', 'client', 'due_date',
         'days_overdue', 'total', 'aging_category']
    ],
    use_container_width=True
)

