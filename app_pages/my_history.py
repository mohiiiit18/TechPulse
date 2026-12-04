"""Saved job bookmarks and analysis history viewer for authenticated users."""

import streamlit as st

from utils.auth import (
    delete_history_item,
    get_history,
    get_saved_jobs_detailed,
    is_authenticated,
    remove_saved_job,
)
from utils.data_loader import load_data
from utils.theme import empty_state, page_header

page_header(
    "",
    "Saved history and jobs",
    "Review bookmarked job postings and previously saved role, resume, and skill gap analyses.",
)

if not is_authenticated():
    st.warning("Sign in on the Account and profile page to view saved jobs and analysis history.", icon=":material/lock:")
    st.stop()

user_id = st.session_state["user"]["id"]

try:
    df = load_data()
except Exception:
    df = None

view_mode = st.segmented_control(
    "View",
    ["Saved jobs", "Analysis history"],
    default="Saved jobs",
    label_visibility="collapsed",
)

if view_mode == "Analysis history":
    with st.spinner("Loading saved analyses..."):
        history = get_history(user_id)

    if not history:
        empty_state(
            "",
            "No saved analyses",
            "Save a result in Career matcher, Resume analyzer, or Skill gap analyzer to store it here.",
        )
    else:
        st.caption(f"{len(history)} saved record(s)")
        for h_idx, item in enumerate(history):
            created = item.get("created_at")
            date_str = created.strftime("%d %b %Y, %I:%M %p") if hasattr(created, "strftime") else str(created or "")
            analysis_type = item.get("analysis_type", "analysis").replace("_", " ").title()
            hist_id = item.get("id")

            with st.container(border=True):
                col_title, col_del = st.columns([5, 1])
                with col_title:
                    st.markdown(f"**{analysis_type}** — {date_str}")
                with col_del:
                    if hist_id and st.button("Delete", icon=":material/delete:", key=f"del_hist_{hist_id}_{h_idx}"):
                        delete_history_item(user_id, hist_id)
                        st.rerun()

                res_val = item.get("result", {})
                if isinstance(res_val, dict):
                    if "predicted_role" in res_val:
                        st.caption(f"Predicted role: {res_val.get('predicted_role')} (score: {res_val.get('top_score', 0):.1f}%)")
                    elif "target_role" in res_val:
                        st.caption(f"Target role: {res_val.get('target_role')} (coverage: {res_val.get('coverage_pct', 0):.1f}%)")
                    elif "skills_found" in res_val:
                        st.caption(f"Resume audit: {res_val.get('skills_found', 0)} skills across {res_val.get('pages', 1)} page(s)")

                with st.expander("Raw JSON payload"):
                    st.json(res_val)

else:
    with st.spinner("Loading saved jobs..."):
        saved_jobs = get_saved_jobs_detailed(user_id, df)

    if not saved_jobs:
        empty_state(
            "",
            "No bookmarked jobs",
            "Use Job recommendations to bookmark postings and review them here.",
        )
    else:
        st.caption(f"{len(saved_jobs)} bookmarked job(s)")
        for s_idx, job in enumerate(saved_jobs):
            job_ident = job.get("job_id", "")
            saved_time = job.get("saved_at")
            time_str = saved_time.strftime("%d %b %Y, %I:%M %p") if hasattr(saved_time, "strftime") else str(saved_time or "")

            with st.container(border=True):
                col_info, col_actions = st.columns([3, 1], gap="medium")
                with col_info:
                    st.markdown(f"**{job.get('title', 'Job listing')}**")
                    st.caption(f"{job.get('company_name', 'Unknown company')} · {job.get('location', 'Unknown')}")
                    sal = job.get("salary", "Not disclosed")
                    if "$" in sal or "USD" in sal:
                        st.markdown(f":green-badge[{sal}]")
                    elif sal != "Not disclosed":
                        st.markdown(f":red-badge[{sal}]")
                    else:
                        st.markdown(":gray-badge[Salary not disclosed]")
                    st.caption(f"Saved {time_str}")

                with col_actions:
                    job_url = job.get("url", "")
                    if job_url and job_url.startswith("http"):
                        st.link_button("Open posting", job_url, icon=":material/open_in_new:")
                    else:
                        st.button("No URL", disabled=True, icon=":material/link_off:", key=f"no_ext_url_{s_idx}")

                    if st.button("Remove", icon=":material/delete:", key=f"del_saved_job_{s_idx}"):
                        remove_saved_job(user_id, job_ident)
                        st.rerun()
