"""Filterable market distributions across skills, roles, locations, and employers."""

import pandas as pd
import streamlit as st

from utils.charts import horizontal_bar_chart, render_chart, work_arrangement_donut
from utils.data_loader import get_dataset_date_range, load_data
from utils.theme import kpi_row, page_header

try:
    with st.spinner("Loading job posting dataset..."):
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
    "Market intelligence",
    f"Skill frequency, role distribution, geography, and employer volume across records through {latest_label}.",
)


@st.cache_data(ttl="1h")
def _full_skill_counts(_row_count: int) -> pd.Series:
    return df["parsed_skills"].explode().dropna().value_counts()


full_skill_counts = _full_skill_counts(len(df))

with st.container(border=True):
    col_role, col_remote, col_country = st.columns(3)
    with col_role:
        all_roles = ["All roles"] + sorted(df["job_role"].dropna().unique().tolist())
        selected_role = st.selectbox("Job role", all_roles)
    with col_remote:
        remote_options = ["All", "Remote", "On-site / Hybrid"]
        selected_remote = st.segmented_control("Work style", remote_options, default="All")
    with col_country:
        all_countries = ["All countries"] + sorted(c for c in df["country"].dropna().unique() if c != "Unknown")
        selected_country = st.selectbox("Country", all_countries)

filtered_df = df
if selected_role != "All roles":
    filtered_df = filtered_df[filtered_df["job_role"] == selected_role]
if selected_remote and selected_remote != "All":
    filtered_df = filtered_df[filtered_df["remote_type"] == selected_remote]
if selected_country != "All countries":
    filtered_df = filtered_df[filtered_df["country"] == selected_country]

if filtered_df.empty:
    st.warning("No job postings match the selected filters. Adjust one or more filters above.", icon=":material/filter_alt_off:")
    st.stop()

all_skills = filtered_df["parsed_skills"].explode().dropna()
top_skill = all_skills.mode()[0] if not all_skills.empty else "N/A"
remote_pct = (filtered_df["remote_type"] == "Remote").mean() * 100

kpi_row([
    {"label": "Matching records", "value": f"{len(filtered_df):,}"},
    {"label": "Companies", "value": f"{filtered_df['company_name'].nunique():,}"},
    {"label": "Remote share", "value": f"{remote_pct:.1f}%"},
    {"label": "Top skill", "value": top_skill.title()},
])

st.space("small")

row1_left, row1_right = st.columns(2, gap="medium")

with row1_left:
    with st.container(border=True):
        if len(filtered_df) == len(df):
            top_n_skills = full_skill_counts.head(15).reset_index()
        else:
            top_n_skills = all_skills.value_counts().head(15).reset_index()
        if top_n_skills.empty:
            st.info("No skill tags available for this filter selection.")
        else:
            top_n_skills.columns = ["Skill", "Postings"]
            lead_skill = top_n_skills.iloc[0]["Skill"]
            lead_pct = top_n_skills.iloc[0]["Postings"] / len(filtered_df) * 100
            fig_skills = horizontal_bar_chart(
                top_n_skills,
                x_col="Postings",
                y_col="Skill",
                title=f"{lead_skill.title()} appears in {lead_pct:.0f}% of matching postings",
                xaxis_title="Number of postings",
                height=400,
            )
            render_chart(fig_skills, key="mi_skills_chart", alt="Top 15 requested skills in filtered postings")

with row1_right:
    with st.container(border=True):
        role_counts = filtered_df["job_role"].value_counts().reset_index()
        role_counts.columns = ["Role", "Postings"]
        top_r = role_counts.iloc[0]["Role"]
        top_r_count = int(role_counts.iloc[0]["Postings"])
        fig_roles = horizontal_bar_chart(
            role_counts,
            x_col="Postings",
            y_col="Role",
            title=f"{top_r} holds the largest share ({top_r_count:,} records)",
            xaxis_title="Job postings",
            height=220,
        )
        render_chart(fig_roles, key="mi_roles_chart", alt="Job postings split by role category")

        remote_counts = filtered_df["remote_type"].value_counts().reset_index()
        remote_counts.columns = ["Work Style", "Count"]
        dominant_style = remote_counts.iloc[0]["Work Style"]
        dominant_pct = remote_counts.iloc[0]["Count"] / len(filtered_df) * 100
        fig_remote = work_arrangement_donut(
            remote_counts,
            title=f"{dominant_pct:.0f}% of matching postings are {dominant_style.lower()}",
            height=220,
        )
        render_chart(fig_remote, key="mi_remote_chart", alt="Remote vs on-site distribution")

st.space("small")
row2_left, row2_right = st.columns(2, gap="medium")

with row2_left:
    with st.container(border=True):
        country_counts = (
            filtered_df[filtered_df["country"] != "Unknown"]["country"]
            .value_counts()
            .head(12)
            .reset_index()
        )
        if country_counts.empty:
            st.info("No country metadata disclosed for these filtered postings.")
        else:
            country_counts.columns = ["Country", "Postings"]
            lead_country = country_counts.iloc[0]["Country"]
            lead_c_count = int(country_counts.iloc[0]["Postings"])
            fig_geo = horizontal_bar_chart(
                country_counts,
                x_col="Postings",
                y_col="Country",
                title=f"{lead_country} leads geographic volume with {lead_c_count:,} postings",
                xaxis_title="Job postings",
                height=340,
            )
            render_chart(fig_geo, key="mi_geo_chart", alt="Top countries by posting count")

with row2_right:
    with st.container(border=True):
        comp_counts = filtered_df["company_name"].value_counts().head(12).reset_index()
        if comp_counts.empty:
            st.info("No employer records found.")
        else:
            comp_counts.columns = ["Company", "Openings"]
            lead_comp = str(comp_counts.iloc[0]["Company"]).title()
            lead_comp_n = int(comp_counts.iloc[0]["Openings"])
            fig_comp = horizontal_bar_chart(
                comp_counts,
                x_col="Openings",
                y_col="Company",
                title=f"{lead_comp} has the highest volume ({lead_comp_n} postings)",
                xaxis_title="Job postings",
                height=340,
            )
            render_chart(fig_comp, key="mi_companies_chart", alt="Top hiring companies by record count")
