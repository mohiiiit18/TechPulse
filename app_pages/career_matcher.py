"""Role prediction, skill gap check, and matching postings based on user skills."""

import difflib
import pandas as pd
import streamlit as st

from utils import auth
from utils.charts import horizontal_bar_chart, render_chart
from utils.data_loader import (
    ROLE_PRESETS,
    SKILL_CATEGORIES,
    get_dataset_date_range,
    get_matched_jobs,
    get_skill_gap_analysis,
    load_data,
    load_model,
    predict_roles,
)
from utils.theme import page_header

try:
    with st.spinner("Loading dataset and role model..."):
        df = load_data()
        model, encoder = load_model()
except Exception as exc:
    st.error(f"Failed to load dataset or model artifacts: {exc}", icon=":material/error:")
    st.stop()

latest_ts = get_dataset_date_range().get("latest")
latest_label = f"{latest_ts:%b %Y}" if latest_ts is not None else "latest snapshot"
available_skills = sorted(str(s) for s in encoder.classes_)

page_header(
    "",
    "Career matcher",
    f"Predict your closest job role category from historical postings (through {latest_label}) and inspect missing skills.",
)

# Sync saved user profile skills once per login session
current_user = st.session_state.get("user", {})
current_user_id = current_user.get("id") if auth.is_authenticated() else None

if st.session_state.get("_profile_loaded_for_user") != current_user_id:
    default_skills = ["python", "machine-learning", "sql"]
    if current_user_id:
        profile = auth.get_profile(current_user_id)
        if profile and profile.get("skills"):
            skill_lookup = {skill.lower(): skill for skill in available_skills}
            saved_skills = [skill_lookup[s.lower()] for s in profile["skills"] if s.lower() in skill_lookup]
            st.session_state["skill_multiselect"] = saved_skills or default_skills
        else:
            st.session_state["skill_multiselect"] = default_skills
    else:
        st.session_state["skill_multiselect"] = default_skills
    st.session_state["_profile_loaded_for_user"] = current_user_id

if "skill_multiselect" not in st.session_state:
    st.session_state["skill_multiselect"] = ["python", "machine-learning", "sql"]

with st.container(border=True):
    st.markdown("**Load a role preset or pick individual skills**")
    preset_cols = st.columns(len(ROLE_PRESETS))
    for col, (preset_name, preset_skills) in zip(preset_cols, ROLE_PRESETS.items()):
        with col:
            if st.button(preset_name, key=f"preset_{preset_name}", width="stretch"):
                st.session_state["skill_multiselect"] = [s for s in preset_skills if s in available_skills]
                st.rerun()

    cat_choice = st.pills("Filter skill list by category", ["All"] + list(SKILL_CATEGORIES.keys()), default="All")
    if cat_choice == "All" or cat_choice is None:
        filtered_options = available_skills
    else:
        filtered_options = sorted(s for s in SKILL_CATEGORIES[cat_choice] if s in available_skills)

    selected = st.multiselect(
        "Technical skills",
        options=filtered_options,
        key="skill_multiselect",
        placeholder="Search skills e.g. python, kubernetes, react, aws...",
        label_visibility="collapsed",
    )

    with st.container(horizontal=True):
        st.caption(f"{len(selected)} skills selected")
        if st.button("Clear selection", icon=":material/clear_all:"):
            st.session_state["skill_multiselect"] = []
            st.rerun()

if len(selected) < 2:
    st.info("Select at least 2 skills to predict a job role and compute skill gaps.", icon=":material/info:")
    st.stop()

with st.spinner("Running role classifier..."):
    predicted_role, results_df, unknown_skills = predict_roles(selected, model, encoder)

if predicted_role is None or results_df.empty:
    st.warning("Could not compute a role prediction for these skills.", icon=":material/warning:")
    st.stop()

top_score = results_df.iloc[0]["Confidence (%)"]

if unknown_skills:
    known_set = {str(c).lower() for c in encoder.classes_}
    with st.container(border=True):
        st.markdown("**Unknown skills ignored**")
        for tok in sorted(unknown_skills):
            matches = difflib.get_close_matches(tok, sorted(known_set), n=1, cutoff=0.7)
            if matches:
                st.caption(f"`{tok}` is not in the model vocabulary. Closest match: **{matches[0]}**.")
            else:
                st.caption(f"`{tok}` is not in the model vocabulary and was excluded.")

st.space("small")

with st.container(border=True):
    col_info, col_chart = st.columns([1, 1], gap="medium")
    with col_info:
        st.markdown("**Closest matching role**")
        st.header(predicted_role)
        st.metric(
            label="Model probability score",
            value=f"{top_score}%",
            delta="Strong fit" if top_score > 60 else "Split across roles",
            border=True,
        )
        st.progress(float(top_score) / 100)
        st.caption(
            "Model outputs are raw RandomForest class probabilities (NOT calibrated hiring probabilities). "
            "Use the rank order to compare relative fit across the four dataset role groups."
        )
        if auth.is_authenticated():
            if st.button("Save analysis", icon=":material/save:", type="primary", key="save_career_analysis"):
                ok, msg = auth.add_history(
                    st.session_state["user"]["id"],
                    "career_match",
                    {"skills": selected, "predicted_role": predicted_role, "top_score": float(top_score)},
                )
                if ok:
                    st.success("Analysis saved to history.")
                else:
                    st.error(f"Could not save analysis: {msg}")

    with col_chart:
        fig_roles = horizontal_bar_chart(
            results_df,
            x_col="Confidence (%)",
            y_col="Role",
            title=f"{predicted_role} leads at {top_score:.1f}% raw probability",
            xaxis_title="Model probability (%)",
            highlight_value=predicted_role,
            hover_suffix="% probability",
            height=260,
            x_range=[0, 100],
        )
        render_chart(fig_roles, key="role_fit_chart", alt="Role classification probability bar chart")

matched_skills, missing_skills = get_skill_gap_analysis(predicted_role, selected, df)

st.space("small")
with st.container(border=True):
    st.subheader(f"Skill coverage for {predicted_role}")
    col_has, col_gaps = st.columns(2, gap="medium")
    with col_has:
        st.markdown("**Matched skills**")
        if matched_skills:
            st.markdown(" ".join(f":green-badge[{item['skill']}]" for item in matched_skills))
            st.caption(f"{len(matched_skills)} selected skills match common requirements for this role.")
        else:
            st.caption("None of your selected skills appear among top role requirements.")
    with col_gaps:
        st.markdown("**Top missing skills**")
        if missing_skills:
            st.markdown(
                " ".join(f":red-badge[{item['skill']} ({item['demand_pct']}%)]" for item in missing_skills)
            )
            st.caption("Share of postings for this role listing each skill.")
        else:
            st.success("Your selected skills cover all top requirements listed for this role.")

st.space("small")
with st.container(border=True):
    st.subheader(f"Dataset postings for {predicted_role}")
    matched_jobs = get_matched_jobs(predicted_role, selected, df, limit=6)
    if matched_jobs.empty:
        st.info("No dataset records match both this role and your selected skills.", icon=":material/search_off:")
    else:
        job_cols = st.columns(2, gap="medium")
        for idx, (_, job) in enumerate(matched_jobs.iterrows()):
            with job_cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{job['title'].title()}**")
                    st.caption(f"{job['company_name'].title()} · {job['country']} ({job['remote_type']})")
                    if pd.notna(job["annual_salary_avg"]) and job["annual_salary_avg"] > 0:
                        st.markdown(f":green-badge[${int(job['annual_salary_avg']):,}/yr USD]")
                    elif (
                        pd.notna(job.get("salary_display_min"))
                        and pd.notna(job.get("salary_display_currency"))
                        and pd.notna(job.get("salary_display_period"))
                    ):
                        lo = int(job["salary_display_min"])
                        hi = int(job["salary_display_max"]) if pd.notna(job.get("salary_display_max")) else lo
                        st.markdown(f":red-badge[{job['salary_display_currency']} {lo:,}–{hi:,} / {job['salary_display_period']}]")
                    else:
                        st.markdown(":gray-badge[Salary not disclosed]")

                    job_skills = job["parsed_skills"]
                    skill_match_count = int(job.get("skill_match_count", 0))
                    if job_skills:
                        st.caption(f"Matched {skill_match_count} of {len(job_skills)} listed skills")
                        user_skills_lower = {s.lower() for s in selected}
                        matched_in_job = [s for s in job_skills if s in user_skills_lower]
                        other_in_job = [s for s in job_skills if s not in user_skills_lower][:3]
                        badges = [f":green-badge[{s}]" for s in matched_in_job] + [f":gray-badge[{s}]" for s in other_in_job]
                        st.markdown(" ".join(badges))

                    if pd.notna(job["url"]) and str(job["url"]).startswith("http"):
                        st.link_button("Open posting", str(job["url"]), icon=":material/open_in_new:")
