"""Dataset overview and task directory."""

import streamlit as st

from utils.charts import horizontal_bar_chart, render_chart
from utils.data_loader import get_dataset_date_range, load_data
from utils.theme import kpi_row, page_header

try:
    with st.spinner("Loading job posting dataset..."):
        df = load_data()
except Exception as exc:
    st.error(f"Could not load job posting dataset: {exc}", icon=":material/error:")
    st.stop()

if df.empty:
    st.info("No job records are available in the dataset.", icon=":material/info:")
    st.stop()

latest_ts = get_dataset_date_range().get("latest")
latest_label = f"{latest_ts:%b %Y}" if latest_ts is not None else "latest snapshot"

page_header(
    "",
    "TechPulse job market overview",
    f"Historical dataset of {len(df):,} tech job postings collected through {latest_label}. "
    "Use the tools below to check role fit, missing skills, and disclosed USD salaries.",
)

skills_exploded = df["parsed_skills"].explode().dropna()
remote_share = (df["remote_type"] == "Remote").mean() * 100

kpi_row([
    {"label": "Job records", "value": f"{len(df):,}"},
    {"label": "Companies", "value": f"{df['company_name'].nunique():,}"},
    {"label": "Remote share", "value": f"{remote_share:.0f}%"},
    {"label": "Unique skills", "value": f"{skills_exploded.nunique():,}"},
])

st.space("small")

col_role, col_skill = st.columns(2, gap="medium")

with col_role:
    with st.container(border=True):
        role_counts = df["job_role"].value_counts().reset_index()
        role_counts.columns = ["Role", "Postings"]
        top_role = role_counts.iloc[0]["Role"]
        top_role_pct = role_counts.iloc[0]["Postings"] / len(df) * 100
        fig_roles = horizontal_bar_chart(
            role_counts,
            x_col="Postings",
            y_col="Role",
            title=f"{top_role} accounts for {top_role_pct:.0f}% of all postings",
            xaxis_title="Job postings",
            height=260,
        )
        render_chart(fig_roles, key="overview_roles_chart", alt="Horizontal bar chart of job postings by role")

with col_skill:
    with st.container(border=True):
        top_skills = skills_exploded.value_counts().head(8).reset_index()
        top_skills.columns = ["Skill", "Postings"]
        lead_skill = top_skills.iloc[0]["Skill"]
        lead_count = int(top_skills.iloc[0]["Postings"])
        fig_skills = horizontal_bar_chart(
            top_skills,
            x_col="Postings",
            y_col="Skill",
            title=f"{lead_skill.title()} leads demand across {lead_count:,} postings",
            xaxis_title="Postings requiring skill",
            height=260,
        )
        render_chart(fig_skills, key="overview_skills_chart", alt="Horizontal bar chart of top 8 requested skills")

st.space("small")
st.subheader("Workflows by task")

workflows = [
    ("Match your profile", [
        ("app_pages/career_matcher.py", "Career matcher", "Predict the closest job role for your skill list."),
        ("app_pages/job_recommendations.py", "Job recommendations", "Rank historical postings by skill overlap and location."),
        ("app_pages/skill_gap_analyzer.py", "Skill gap analyzer", "See missing skills and a prioritized study plan."),
    ]),
    ("Inspect resume and pay", [
        ("app_pages/resume_analyzer.py", "Resume analyzer", "Parse a PDF resume in memory and compare it to a role."),
        ("app_pages/salary_benchmark.py", "Salary benchmark", "Check disclosed USD P25, median, and P90 pay by role."),
        ("app_pages/salary_prediction.py", "Salary prediction", "Run an XGBoost salary estimate with 10-90% bounds."),
    ]),
    ("Explore market records", [
        ("app_pages/market_intelligence.py", "Market intelligence", "Filter skill, role, country, and company trends."),
        ("app_pages/job_explorer.py", "Job explorer", "Search all 1,722 records and inspect full listings."),
        ("app_pages/career_assistant.py", "Career assistant", "Ask grounded questions backed by the dataset and models."),
    ]),
]

task_cols = st.columns(3, gap="medium")
for col, (group_name, items) in zip(task_cols, workflows):
    with col:
        with st.container(border=True):
            st.markdown(f"**{group_name}**")
            for idx, (path, label, summary) in enumerate(items):
                st.caption(summary)
                if st.button(label, key=f"nav_{group_name}_{idx}", width="stretch"):
                    st.switch_page(path)
