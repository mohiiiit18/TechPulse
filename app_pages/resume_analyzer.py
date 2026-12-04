"""In-memory PDF resume parser, heuristic structure score, and job matching."""

import streamlit as st

from src.ats_analyzer import analyze_resume
from src.resume_matcher import match_resume_to_dataset_job, match_resume_to_description
from src.resume_parser import ResumeParseError, parse_resume, validate_upload
from src.resume_suggestions import generate_suggestions
from utils import auth
from utils.data_loader import load_data
from utils.theme import kpi_row, page_header

MAX_MB = 5

page_header(
    "",
    "Resume analyzer",
    f"Parse a text-based PDF resume (max {MAX_MB} MB) in memory, review extracted skills, and compare against a job posting.",
)

try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load job dataset: {exc}", icon=":material/error:")
    st.stop()

uploaded = st.file_uploader(
    "Upload resume PDF",
    type=["pdf"],
    accept_multiple_files=False,
    help=f"Text-based PDF only, up to {MAX_MB} MB. Files stay in memory and are never written to disk.",
)

resume = None
if uploaded is not None:
    err = validate_upload(uploaded.name, uploaded.size)
    if err:
        st.error(err, icon=":material/error:")
    else:
        with st.spinner("Extracting text and sections from PDF..."):
            try:
                resume = parse_resume(uploaded.getvalue())
            except ResumeParseError as exc:
                st.error(str(exc), icon=":material/picture_as_pdf:")
            except Exception as exc:
                st.error(
                    f"Could not parse PDF ({type(exc).__name__}). Verify the file is a valid text-based PDF.",
                    icon=":material/error:",
                )

if resume is None:
    st.info("Upload a text-based PDF resume to extract skills and score compatibility.", icon=":material/info:")
    st.stop()

st.session_state["resume_skills"] = list(resume.all_skills)

with st.container(horizontal=True):
    if st.button("Send skills to Skill gap analyzer", icon=":material/swap_vert:"):
        st.session_state["sga_skills"] = list(resume.all_skills)
        st.switch_page("app_pages/skill_gap_analyzer.py")

    if auth.is_authenticated():
        if st.button("Save audit to history", icon=":material/save:", type="primary"):
            ok, msg = auth.add_history(
                st.session_state["user"]["id"],
                "resume_analysis",
                {
                    "full_name": resume.full_name or "Candidate",
                    "skills_found": len(resume.all_skills),
                    "skills": list(resume.all_skills)[:25],
                    "pages": resume.n_pages,
                    "experience_entries": len(resume.experience),
                    "projects_entries": len(resume.projects),
                },
            )
            if ok:
                st.success("Resume audit saved to history.")
            else:
                st.error(f"Could not save audit: {msg}")
    else:
        st.caption("Sign in to save resume audits to your history.")

kpi_row([
    {"label": "Pages", "value": str(resume.n_pages)},
    {"label": "Skills detected", "value": str(len(resume.all_skills))},
    {"label": "Experience items", "value": str(len(resume.experience))},
    {"label": "Projects", "value": str(len(resume.projects))},
])

contact_cols = st.columns(3)
contact_cols[0].markdown(f"**Name:** {resume.full_name or '_not detected_'}")
contact_cols[1].markdown(f"**Email:** {resume.email or '_not detected_'}")
contact_cols[2].markdown(f"**Phone:** {resume.phone or '_not detected_'}")

with st.expander("Parsed sections", icon=":material/segment:"):
    for name in ["education", "experience", "projects", "certifications"]:
        items = getattr(resume, name)
        st.markdown(f"**{name.title()}** ({len(items)} item(s))")
        if items:
            for item in items[:8]:
                st.caption(f"• {item[:180]}")
        else:
            st.caption("No entries detected in this section.")
        st.divider()

ats = analyze_resume(resume)
st.space("small")
with st.container(border=True):
    st.subheader("Structure and completeness check")
    score_cols = st.columns([1, 2], gap="medium")
    with score_cols[0]:
        st.metric(
            "Heuristic resume score",
            f"{ats.total:.0f}/100",
            delta="Strong" if ats.total >= 70 else ("Moderate" if ats.total >= 45 else "Needs detail"),
            border=True,
        )
        st.caption(ats.disclaimer)
    with score_cols[1]:
        for check in ats.checks:
            st.progress(
                min(check.earned / check.maximum, 1.0) if check.maximum else 0.0,
                text=f"{check.name}: {check.earned:.0f}/{check.maximum} — {check.detail}",
            )

    with st.expander("Scoring rubric"):
        st.markdown(
            "Points are computed deterministically from your PDF:\n\n"
            "| Section | Max | Criteria |\n|---|---|---|\n"
            "| Contact | 20 | Email (10) + phone (7) + name line (3) |\n"
            "| Skills | 25 | Labeled section (10) + breadth, 3/category (max 15) |\n"
            "| Experience | 25 | Labeled section (10) + 5 per dated/bulleted entry (max 15) |\n"
            "| Education | 15 | Labeled section (7) + 4 per degree line (max 8) |\n"
            "| Projects | 10 | Section (5) + 2.5 per entry |\n"
            "| Certifications | 5 | 2.5 per matched certification keyword |"
        )

st.space("small")
with st.container(border=True):
    st.subheader("Extracted skills")
    st.caption("Matched literally against the standardized skill vocabulary with alias normalization.")
    if resume.skills_by_category:
        cat_cols = st.columns(min(3, len(resume.skills_by_category)))
        for idx, (cat, skills) in enumerate(resume.skills_by_category.items()):
            with cat_cols[idx % len(cat_cols)]:
                st.markdown(f"**{cat}**")
                st.markdown(" ".join(f":green-badge[{s}]" for s in skills))
    else:
        st.warning("No known technical skills matched in the extracted text.", icon=":material/warning:")

st.space("small")
with st.container(border=True):
    st.subheader("Compare against a job posting")
    match_mode = st.segmented_control(
        "Comparison source",
        ["Dataset job record", "Pasted job description"],
        default="Dataset job record",
        label_visibility="collapsed",
    )

    match_result = None
    if match_mode == "Dataset job record" or match_mode is None:
        titles = sorted((df["title_clean"].fillna(df["title"]).astype(str) + " @ " + df["company_name"].astype(str)).unique())
        choice = st.selectbox("Select job record", titles)
        job_row = df.iloc[titles.index(choice)]
        if st.button("Compare compatibility", icon=":material/rule:"):
            st.session_state["run_match"] = True
        if st.session_state.get("run_match"):
            with st.spinner("Computing overlap and TF-IDF similarity..."):
                match_result = match_resume_to_dataset_job(resume.raw_text, resume.all_skills, job_row)
                match_result.job_title = choice
    else:
        desc = st.text_area("Job description text", height=200, placeholder="Paste the full job posting text...")
        custom_title = st.text_input("Job title (optional)", placeholder="e.g. Senior Data Engineer")
        if st.button("Compare compatibility", icon=":material/rule:"):
            if desc.strip():
                st.session_state["run_match"] = True
            else:
                st.warning("Paste a job description before running comparison.", icon=":material/warning:")
        if st.session_state.get("run_match") and desc.strip():
            with st.spinner("Computing overlap and TF-IDF similarity..."):
                match_result = match_resume_to_description(resume.raw_text, resume.all_skills, desc, custom_title)

    if match_result is not None:
        if not resume.all_skills:
            st.warning("No skills were detected in the resume; skill coverage is 0%.", icon=":material/warning:")
        kpi_row([
            {"label": "Compatibility", "value": f"{match_result.compatibility:.0f}/100"},
            {"label": "Skill coverage", "value": f"{match_result.coverage_pct:.0f}%"},
            {"label": "Text similarity", "value": f"{match_result.similarity * 100:.0f}%"},
            {"label": "Matched / required", "value": f"{len(match_result.matched)}/{len(match_result.required_skills) or '—'}"},
        ])

        if match_result.matched:
            st.markdown("**Matched skills**")
            st.markdown(" ".join(f":green-badge[{s}]" for s in match_result.matched[:15]))
        if match_result.missing:
            st.markdown("**Missing skills**")
            st.markdown(" ".join(f":red-badge[{s}]" for s in match_result.missing[:15]))
        st.caption("Compatibility = 60% skill coverage + 40% TF-IDF text similarity.")

        st.markdown("**Targeted edits**")
        for sug in generate_suggestions(resume, match_result, df):
            color = {"high": "red", "medium": "yellow", "low": "gray"}[sug.priority]
            st.markdown(f":{color}-badge[{sug.priority.upper()}] **{sug.category}** — {sug.text}")
