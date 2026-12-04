"""TechPulse Streamlit entry point and navigation configuration."""

import streamlit as st

st.set_page_config(
    page_title="TechPulse — Job Market & Role Analysis",
    page_icon=":material/analytics:",
    layout="wide",
)

pages = {
    "Overview": [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    ],
    "Match and prepare": [
        st.Page("app_pages/career_matcher.py", title="Career matcher", icon=":material/psychology:"),
        st.Page("app_pages/job_recommendations.py", title="Job recommendations", icon=":material/recommend:"),
        st.Page("app_pages/skill_gap_analyzer.py", title="Skill gap analyzer", icon=":material/swap_vert:"),
        st.Page("app_pages/resume_analyzer.py", title="Resume analyzer", icon=":material/document_scanner:"),
    ],
    "Market data": [
        st.Page("app_pages/market_intelligence.py", title="Market intelligence", icon=":material/analytics:"),
        st.Page("app_pages/job_explorer.py", title="Job explorer", icon=":material/manage_search:"),
        st.Page("app_pages/salary_benchmark.py", title="Salary benchmark", icon=":material/payments:"),
        st.Page("app_pages/salary_prediction.py", title="Salary prediction", icon=":material/insights:"),
    ],
    "Assistant": [
        st.Page("app_pages/career_assistant.py", title="Career assistant", icon=":material/forum:"),
    ],
    "Account": [
        st.Page("app_pages/authentication.py", title="Account and profile", icon=":material/account_circle:"),
        st.Page("app_pages/my_history.py", title="Saved history", icon=":material/history:"),
    ],
}

with st.sidebar:
    st.markdown("### TechPulse")
    st.caption("Role matching, skill gap checks, and compensation benchmarks from 1,722 historical tech postings.")
    if "user" in st.session_state:
        st.caption(f"Signed in as **{st.session_state['user'].get('name', 'User')}**")
    st.divider()

nav = st.navigation(pages, position="sidebar")
nav.run()
