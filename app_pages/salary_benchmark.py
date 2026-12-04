"""Descriptive USD salary percentiles and role comparisons from disclosed postings."""

import pandas as pd
import streamlit as st

from utils.charts import grouped_remote_salary_chart, render_chart, salary_range_chart
from utils.data_loader import get_dataset_date_range, load_data
from utils.theme import kpi_row, page_header

try:
    with st.spinner("Loading salary records..."):
        df = load_data()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}", icon=":material/error:")
    st.stop()

latest_ts = get_dataset_date_range().get("latest")
latest_label = f"{latest_ts:%B %Y}" if latest_ts is not None else "latest snapshot"

page_header(
    "",
    "Salary benchmark",
    f"Disclosed USD annualized salary percentiles across postings through {latest_label}. Non-USD records are excluded.",
)

salary_df = df[df["annual_salary_avg"].notna() & (df["annual_salary_avg"] >= 20000)].copy()
if salary_df.empty:
    st.info("No disclosed USD salary records meet the minimum threshold.", icon=":material/info:")
    st.stop()

# Primary task: look up percentiles for a specific role and work arrangement
with st.container(border=True):
    st.subheader("Look up role compensation")
    col_role, col_style = st.columns([2, 1])
    with col_role:
        target_role = st.selectbox("Role category", sorted(salary_df["job_role"].unique()))
    with col_style:
        target_work_style = st.segmented_control(
            "Work arrangement",
            ["All", "Remote", "On-site / Hybrid"],
            default="All",
        )

    subset = salary_df[salary_df["job_role"] == target_role]
    if target_work_style and target_work_style != "All":
        subset = subset[subset["remote_type"] == target_work_style]

    if not subset.empty:
        p25 = subset["annual_salary_avg"].quantile(0.25)
        p50 = subset["annual_salary_avg"].median()
        p75 = subset["annual_salary_avg"].quantile(0.75)
        p90 = subset["annual_salary_avg"].quantile(0.90)
        kpi_row([
            {"label": "P25 (lower quartile)", "value": f"${int(p25):,}"},
            {"label": "Median (P50)", "value": f"${int(p50):,}"},
            {"label": "P75 (upper quartile)", "value": f"${int(p75):,}"},
            {"label": "P90 (top decile)", "value": f"${int(p90):,}"},
        ])
        st.caption(
            f"Computed from {len(subset):,} disclosed USD records for {target_role}. "
            "These are descriptive sample percentiles, not model predictions."
        )
    else:
        st.info("No disclosed USD records match that role and work arrangement.", icon=":material/info:")

st.space("small")

# Market baseline summary
median_salary = salary_df["annual_salary_avg"].median()
remote_median = salary_df[salary_df["remote_type"] == "Remote"]["annual_salary_avg"].median()
onsite_median = salary_df[salary_df["remote_type"] == "On-site / Hybrid"]["annual_salary_avg"].median()
p90_salary = salary_df["annual_salary_avg"].quantile(0.90)

if pd.notna(remote_median) and pd.notna(onsite_median):
    diff = int(remote_median - onsite_median)
    remote_delta = f"+${diff:,} vs On-site" if diff >= 0 else f"-${abs(diff):,} vs On-site"
    remote_value = f"${int(remote_median):,}"
elif pd.notna(remote_median):
    remote_delta = None
    remote_value = f"${int(remote_median):,}"
else:
    remote_delta = None
    remote_value = "N/A"

kpi_row([
    {"label": "Dataset median (USD)", "value": f"${int(median_salary):,}"},
    {"label": "Remote median", "value": remote_value, "delta": remote_delta},
    {"label": "Dataset P90", "value": f"${int(p90_salary):,}"},
    {"label": "USD salary records", "value": f"{len(salary_df):,}"},
])

st.space("small")

col_left, col_right = st.columns(2, gap="medium")

with col_left:
    with st.container(border=True):
        stats_list = [
            {
                "Role": role,
                "Lower (25%)": grp["annual_salary_avg"].quantile(0.25),
                "Median": grp["annual_salary_avg"].median(),
                "Upper (75%)": grp["annual_salary_avg"].quantile(0.75),
            }
            for role, grp in salary_df.groupby("job_role")
        ]
        stats_df = pd.DataFrame(stats_list)
        low_med = stats_df["Median"].min()
        high_med = stats_df["Median"].max()
        fig_range = salary_range_chart(
            stats_df,
            title=f"Median USD salary spans ${int(low_med):,} to ${int(high_med):,} across roles",
            height=330,
        )
        render_chart(fig_range, key="salary_range_chart", alt="Interquartile salary range by role")

with col_right:
    with st.container(border=True):
        comp_work = (
            salary_df.groupby(["job_role", "remote_type"])["annual_salary_avg"]
            .median()
            .reset_index()
            .rename(columns={
                "job_role": "Role",
                "remote_type": "Work Style",
                "annual_salary_avg": "Median Salary",
            })
        )
        fig_remote = grouped_remote_salary_chart(
            comp_work,
            title="Median USD pay by role and remote status",
            height=330,
        )
        render_chart(fig_remote, key="salary_remote_chart", alt="Grouped bars comparing remote vs on-site median salary")
