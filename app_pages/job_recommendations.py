"""Content-based job ranking with profile pre-fill and PostgreSQL job bookmarking."""

import pandas as pd
import streamlit as st

from src.ranking import RankWeights
from src.recommendation_engine import UserProfile, explain_recommendation, recommend
from src.recommendation_evaluation import no_ground_truth_available
from utils.auth import get_profile, is_authenticated, is_job_saved, remove_saved_job, save_job
from utils.data_loader import get_dataset_date_range, load_data
from utils.theme import empty_state, page_header

try:
    with st.spinner("Loading job posting dataset..."):
        df = load_data()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}", icon=":material/error:")
    st.stop()

latest_ts = get_dataset_date_range().get("latest")
latest_label = f"{latest_ts:%B %Y}" if latest_ts is not None else "latest snapshot"

page_header(
    "",
    "Job recommendations",
    f"Rank historical postings (through {latest_label}) by skill overlap, text similarity, location, and salary.",
)

available_skills = sorted({s for skills in df["parsed_skills"] for s in skills})

default_rec_skills = []
if is_authenticated():
    u_profile = get_profile(st.session_state["user"]["id"])
    if u_profile and u_profile.get("skills"):
        skill_map = {s.lower(): s for s in available_skills}
        default_rec_skills = [skill_map[s.lower()] for s in u_profile["skills"] if s.lower() in skill_map]

with st.container(border=True):
    st.subheader("Profile and filters")
    profile_col, filter_col = st.columns(2, gap="large")

    with profile_col:
        selected_skills = st.multiselect(
            "Technical skills",
            options=available_skills,
            default=default_rec_skills,
            placeholder="Search e.g. python, kubernetes, react, aws...",
        )
        roles = ["No preference"] + sorted(df["job_role"].dropna().unique().tolist())
        pref_role = st.selectbox("Preferred job role", roles)
        exp_levels = ["No preference", "Entry level (unspecified)", "Senior", "Staff", "Lead", "Principal"]
        pref_exp = st.selectbox("Experience level (context only)", exp_levels)

    with filter_col:
        c1, c2 = st.columns(2)
        with c1:
            countries = ["No preference"] + sorted(c for c in df["country"].unique() if c != "Unknown")
            pref_country = st.selectbox("Preferred country", countries)
        with c2:
            cities = ["No preference"] + sorted(c for c in df["city"].unique() if c != "Unknown")
            pref_city = st.selectbox("Preferred city", cities)

        pref_work = st.segmented_control("Preferred work style", ["No preference", "Remote", "On-site / Hybrid"])

        s1, s2 = st.columns(2)
        with s1:
            salary_min = st.number_input("Minimum salary (USD/yr)", 0, 1_000_000, 0, 5_000)
        with s2:
            salary_max = st.number_input("Maximum salary (USD/yr)", 0, 1_000_000, 0, 5_000)

    if salary_max > 0 and salary_min > salary_max:
        st.warning("Minimum salary exceeds maximum salary; swap or adjust the bounds before searching.", icon=":material/warning:")

    st.divider()
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        filter_role = st.selectbox("Filter category", ["All"] + sorted(df["job_role"].dropna().unique().tolist()))
    with f2:
        filter_country = st.selectbox("Filter country", ["All"] + sorted(df["country"].unique()))
    with f3:
        filter_remote = st.selectbox("Filter work style", ["All", "Remote", "On-site / Hybrid"])
    with f4:
        min_coverage = st.slider("Min skill coverage (%)", 0, 100, 0)

    f5, f6 = st.columns(2)
    with f5:
        filter_company = st.text_input("Company name contains", placeholder="e.g. stripe")
    with f6:
        sort_by = st.selectbox("Sort results by", ["Best match", "Highest salary (USD)", "Most recent posting"])

    with st.expander("Component weights", icon=":material/tune:"):
        st.caption("Default weights: skill 40%, text 30%, location 15%, salary 10%, work style 5%.")
        w1, w2, w3, w4, w5 = st.columns(5)
        w_skill = w1.number_input("Skill", 0.0, 1.0, 0.40, 0.05)
        w_text = w2.number_input("Text", 0.0, 1.0, 0.30, 0.05)
        w_loc = w3.number_input("Location", 0.0, 1.0, 0.15, 0.05)
        w_sal = w4.number_input("Salary", 0.0, 1.0, 0.10, 0.05)
        w_work = w5.number_input("Work", 0.0, 1.0, 0.05, 0.05)
        weights = RankWeights.from_dict({
            "skill": w_skill,
            "text": w_text,
            "location": w_loc,
            "salary": w_sal,
            "work": w_work,
        })

profile = UserProfile(
    skills=selected_skills,
    preferred_role=None if pref_role == "No preference" else pref_role,
    experience_level=None if pref_exp == "No preference" else pref_exp,
    preferred_country=None if pref_country == "No preference" else pref_country,
    preferred_city=None if pref_city == "No preference" else pref_city,
    preferred_work_arrangement=None if pref_work in (None, "No preference") else pref_work,
    salary_min=float(salary_min) if salary_min > 0 else None,
    salary_max=float(salary_max) if salary_max > 0 else None,
)

filters = {
    "job_role": None if filter_role == "All" else filter_role,
    "country": None if filter_country == "All" else filter_country,
    "remote_type": None if filter_remote == "All" else filter_remote,
    "company": filter_company or None,
    "min_skill_coverage": float(min_coverage),
}

if st.button("Find matching jobs", icon=":material/search:", type="primary"):
    st.session_state["recs_requested"] = True

if not st.session_state.get("recs_requested"):
    st.info("Add your skills or role preferences and click **Find matching jobs**.", icon=":material/info:")
    st.stop()

if salary_max > 0 and salary_min > salary_max:
    st.error("Fix the salary range so minimum salary does not exceed maximum salary.", icon=":material/error:")
    st.stop()

if profile.is_empty():
    st.warning("Enter at least one skill or role preference so postings can be ranked.", icon=":material/warning:")
    st.stop()

with st.spinner("Scoring postings..."):
    recs = recommend(df, profile, weights=weights, filters=filters, top_n=20)

if not recs.empty:
    if sort_by == "Highest salary (USD)" and "annual_salary_avg" in recs.columns:
        recs = recs.sort_values("annual_salary_avg", ascending=False, na_position="last")
    elif sort_by == "Most recent posting" and "posted_date" in recs.columns:
        recs = recs.sort_values("posted_date", ascending=False, na_position="last")

if recs.empty:
    empty_state("", "No matching postings", "Relax your filters or add more common skills and try again.")
    st.stop()

st.success(f"Top {len(recs)} recommendations", icon=":material/check_circle:")

job_cols = st.columns(2, gap="medium")
for idx, (_, job) in enumerate(recs.iterrows()):
    with job_cols[idx % 2]:
        with st.container(border=True):
            st.markdown(f"**{str(job['title_clean'] or job['title']).title()}**")
            posted_part = f" · {job['posted_date']:%b %Y}" if pd.notna(job.get("posted_date")) else ""
            city_part = f" / {job['city']}" if job["city"] != "Unknown" else ""
            st.caption(f"{job['company_name'].title()} · {job['country']}{city_part} · {job['remote_type']}{posted_part}")

            if pd.notna(job.get("annual_salary_avg")) and job.get("annual_salary_avg", 0) > 0:
                st.markdown(f":green-badge[${int(job['annual_salary_min']):,}–{int(job['annual_salary_max']):,}/yr USD]")
            elif pd.notna(job.get("salary_display_currency")) and pd.notna(job.get("salary_display_min")):
                hi = int(job["salary_display_max"]) if pd.notna(job.get("salary_display_max")) else int(job["salary_display_min"])
                st.markdown(f":red-badge[{job['salary_display_currency']} {int(job['salary_display_min']):,}–{hi:,} / {job['salary_display_period']}]")
            else:
                st.markdown(":gray-badge[Salary not disclosed]")

            c_a, c_b, c_c = st.columns(3)
            c_a.metric("Match score", f"{job['recommendation_score']:.0f}", border=True)
            c_b.metric("Skill coverage", f"{job['skill_coverage']:.0f}%", border=True)
            c_c.metric("Text similarity", f"{job['similarity']*100:.0f}%", border=True)

            if job["matched_skills"]:
                st.markdown(" ".join(f":green-badge[{s}]" for s in job["matched_skills"][:10]))
            if job["missing_skills"]:
                st.caption("Missing: " + ", ".join(job["missing_skills"][:6]))

            st.caption(explain_recommendation(job, df))

            has_url = pd.notna(job["url"]) and str(job["url"]).startswith("http")
            job_url = str(job["url"]) if has_url else ""
            target_job_id = job_url if has_url else f"{job.get('title', 'job')}_{idx}"

            with st.container(horizontal=True):
                if has_url:
                    st.link_button("Open posting", job_url, icon=":material/open_in_new:")
                else:
                    st.button("No link", disabled=True, icon=":material/link_off:", key=f"no_link_{idx}")

                if is_authenticated():
                    user_id = st.session_state["user"]["id"]
                    if is_job_saved(user_id, target_job_id):
                        if st.button("Saved", icon=":material/bookmark_added:", key=f"saved_job_{idx}"):
                            remove_saved_job(user_id, target_job_id)
                            st.rerun()
                    else:
                        if st.button("Save job", icon=":material/bookmark_add:", key=f"save_job_{idx}"):
                            ok, msg = save_job(user_id, target_job_id)
                            if ok:
                                st.success("Saved to bookmarks.")
                                st.rerun()
                            else:
                                st.error(f"Could not save job: {msg}")
                else:
                    st.caption("Sign in to bookmark jobs.")

st.divider()
st.caption(no_ground_truth_available())
st.caption("Scores reflect relevance against historical records; live listing availability is not verified.")
