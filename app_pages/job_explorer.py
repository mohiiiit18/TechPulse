"""Searchable job directory and individual record inspector."""

import pandas as pd
import streamlit as st

from utils.data_loader import get_dataset_date_range, load_data
from utils.theme import empty_state, page_header

try:
    with st.spinner("Loading job records..."):
        df = load_data()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}", icon=":material/error:")
    st.stop()

if df.empty:
    st.info("No job records available.", icon=":material/info:")
    st.stop()

latest_ts = get_dataset_date_range().get("latest")
latest_label = f"{latest_ts:%B %Y}" if latest_ts is not None else "latest snapshot"

page_header(
    "",
    "Job explorer",
    f"Search and filter {len(df):,} historical tech job records through {latest_label}.",
)

with st.container(border=True):
    col_search, col_role = st.columns([3, 2])
    with col_search:
        search_query = st.text_input(
            "Search jobs",
            placeholder="Filter by title, company, or skill (e.g. Python, C++, AWS)...",
            icon=":material/search:",
            label_visibility="collapsed",
        )
    with col_role:
        roles = ["All roles"] + sorted(df["job_role"].dropna().unique().tolist())
        selected_role = st.selectbox("Role", roles, label_visibility="collapsed")

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        remote_filter = st.segmented_control(
            "Work style",
            ["All", "Remote", "On-site / Hybrid"],
            default="All",
        )
    with col_f2:
        countries = ["All countries"] + sorted(c for c in df["country"].dropna().unique() if c != "Unknown")
        selected_country = st.selectbox("Country", countries)
    with col_f3:
        only_salary = st.toggle("Disclosed USD salary only", value=False)

view_df = df
if search_query:
    q = search_query.lower().strip()
    view_df = view_df[
        view_df["title"].str.lower().str.contains(q, na=False, regex=False)
        | view_df["company_name"].str.lower().str.contains(q, na=False, regex=False)
        | view_df["skills"].str.lower().str.contains(q, na=False, regex=False)
    ]

if selected_role != "All roles":
    view_df = view_df[view_df["job_role"] == selected_role]

if remote_filter and remote_filter != "All":
    view_df = view_df[view_df["remote_type"] == remote_filter]

if selected_country != "All countries":
    view_df = view_df[view_df["country"] == selected_country]

if only_salary:
    view_df = view_df[view_df["annual_salary_avg"].notna() & (view_df["annual_salary_avg"] > 0)]

st.caption(f"Showing {len(view_df):,} of {len(df):,} job records.")


def format_salary_display(row: pd.Series) -> str | None:
    """Format disclosed salary using USD annualized midpoint or original currency."""
    if pd.notna(row.get("annual_salary_avg")) and row["annual_salary_avg"] > 0:
        return f"${int(row['annual_salary_avg']):,}/yr (USD)"
    if (
        pd.notna(row.get("salary_display_min"))
        and pd.notna(row.get("salary_display_currency"))
        and pd.notna(row.get("salary_display_period"))
    ):
        curr = row["salary_display_currency"]
        lo = int(row["salary_display_min"])
        hi = int(row["salary_display_max"]) if pd.notna(row.get("salary_display_max")) else lo
        return f"{curr} {lo:,}–{hi:,} / {row['salary_display_period']}"
    if pd.notna(row.get("salary_min")) and pd.notna(row.get("salary_currency")):
        curr = row["salary_currency"]
        lo = int(row["salary_min"])
        hi = int(row["salary_max"]) if pd.notna(row.get("salary_max")) else lo
        period = row.get("salary_period", "")
        return f"{curr} {lo:,}–{hi:,} / {period}" if period else f"{curr} {lo:,}–{hi:,}"
    return None


if view_df.empty:
    empty_state("", "No matching records", "Broaden your search terms or reset one of the filters above.")
    st.stop()

display_cols = [
    "title",
    "company_name",
    "job_role",
    "remote_type",
    "country",
    "annual_salary_avg",
    "skills",
    "url",
]
table_df = view_df[display_cols].copy()
table_df["title"] = table_df["title"].str.title()
table_df["company_name"] = table_df["company_name"].str.title()
table_df["skills"] = table_df["skills"].str.replace("|", ", ", regex=False)

st.dataframe(
    table_df,
    column_config={
        "title": st.column_config.TextColumn("Role title", width="medium"),
        "company_name": st.column_config.TextColumn("Company", width="small"),
        "job_role": st.column_config.TextColumn("Category", width="small"),
        "remote_type": st.column_config.TextColumn("Work style", width="small"),
        "country": st.column_config.TextColumn("Country", width="small"),
        "annual_salary_avg": st.column_config.NumberColumn(
            "Salary (USD annualized)",
            format="$%d",
            width="small",
        ),
        "skills": st.column_config.TextColumn("Listed skills", width="large"),
        "url": st.column_config.LinkColumn("Posting", display_text="Open", width="small"),
    },
    hide_index=True,
    width="stretch",
    alt="Filtered table of historical tech job postings",
)

st.space("small")
with st.container(border=True):
    st.subheader("Record details")
    job_labels = [
        f"{row['title']} — {row['company_name']} ({row['country']})"
        for _, row in table_df.head(50).iterrows()
    ]
    if job_labels:
        picked_idx = st.selectbox(
            "Select a record from the top 50 filtered results",
            range(len(job_labels)),
            format_func=lambda i: job_labels[i],
        )
        chosen_row = view_df.iloc[picked_idx]
        c_left, c_right = st.columns([2, 1], gap="medium")
        with c_left:
            st.markdown(f"**{chosen_row['title'].title()}**")
            st.caption(f"{chosen_row['company_name'].title()} · {chosen_row['location_raw']}")
            skills_list = chosen_row.get("parsed_skills") or []
            if skills_list:
                st.markdown(" ".join(f":red-badge[{s}]" for s in skills_list))
            else:
                st.caption("No structured skills listed for this record.")
        with c_right:
            st.metric("Work style", chosen_row["remote_type"], border=True)
            salary_text = format_salary_display(chosen_row)
            st.metric("Disclosed pay", salary_text or "Not disclosed", border=True)
            if pd.notna(chosen_row.get("url")) and str(chosen_row["url"]).startswith("http"):
                st.link_button("Open original posting", str(chosen_row["url"]), icon=":material/open_in_new:", width="stretch")
