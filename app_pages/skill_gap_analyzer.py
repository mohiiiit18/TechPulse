"""Skill coverage comparison, role demand chart, and staged learning roadmap."""

import pandas as pd
import streamlit as st

from src.learning_roadmap import ROADMAP_NOTE, STATUSES, build_roadmap
from src.skill_demand import role_skill_demand
from src.skill_gap_analyzer import COVERAGE_NOTE, analyze_skill_gap
from src.skill_prioritization import PRIORITY_METHOD, priority_counts, rank_missing_skills
from utils import auth
from utils.charts import horizontal_bar_chart, render_chart
from utils.data_loader import get_dataset_date_range, load_data
from utils.theme import kpi_row, page_header

try:
    with st.spinner("Loading dataset..."):
        df = load_data()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}", icon=":material/error:")
    st.stop()

latest_ts = get_dataset_date_range().get("latest")
latest_label = f"{latest_ts:%b %Y}" if latest_ts is not None else "latest snapshot"

page_header(
    "",
    "Skill gap analyzer",
    f"Compare your skills against postings for a target role (dataset through {latest_label}) and plan what to learn next.",
)

available_skills = sorted(
    {s for lst in df["parsed_skills"] for s in (lst or [])}
    | set(df["parsed_skills"].explode().dropna().astype(str))
)
roles = sorted(df["job_role"].dropna().unique()) if "job_role" in df.columns else []

with st.container(border=True):
    st.subheader("Target role and current skills")
    pcol1, pcol2 = st.columns(2, gap="large")
    with pcol1:
        target_role = st.selectbox("Target job role", roles, key="sga_role")
        st.selectbox(
            "Experience level (informational)",
            ["Not specified", "Entry", "Mid", "Senior"],
            key="sga_exp",
        )
        weekly_hours = st.slider("Weekly study hours", 0, 40, 5, 1, key="sga_hours")
        st.caption("Used as context in the roadmap; does not predict completion dates.")
    with pcol2:
        default_skills = st.session_state.get("skill_multiselect", ["python", "sql"])
        chosen = st.multiselect(
            "Your technical skills",
            options=available_skills,
            default=[s for s in default_skills if s in available_skills],
            key="sga_skills",
        )
        with st.container(horizontal=True):
            if st.button(
                "Load from Career matcher",
                icon=":material/download:",
                disabled=not st.session_state.get("skill_multiselect"),
            ):
                st.session_state["sga_skills"] = [
                    s for s in st.session_state["skill_multiselect"] if s in available_skills
                ]
                st.rerun()
            if st.button(
                "Load from Resume analyzer",
                icon=":material/history_edu:",
                disabled=not st.session_state.get("resume_skills"),
            ):
                st.session_state["sga_skills"] = [
                    s for s in st.session_state.get("resume_skills", []) if s in available_skills
                ]
                st.rerun()

if not chosen:
    st.info("Select at least one skill and a target role to analyze skill gaps.", icon=":material/info:")
    st.stop()

result = analyze_skill_gap(chosen, target_role, df)
if not result.is_known_role:
    st.warning(f"No postings found for '{target_role}' in the dataset. Pick another role.", icon=":material/warning:")
    st.stop()

st.space("small")
kpi_row([
    {"label": "Skill coverage", "value": f"{result.coverage_pct:.0f}%"},
    {"label": "Matched skills", "value": f"{result.matched_count}/{result.required_count}"},
    {"label": "Missing skills", "value": str(len(result.missing))},
    {"label": "Postings analyzed", "value": str(result.analyzed_postings)},
])
st.progress(result.coverage_pct / 100.0 if result.coverage_pct else 0.0)
st.caption(COVERAGE_NOTE)

if auth.is_authenticated():
    if st.button("Save analysis", icon=":material/save:", type="primary", key="save_skill_gap"):
        ok, msg = auth.add_history(
            st.session_state["user"]["id"],
            "skill_gap",
            {
                "target_role": target_role,
                "coverage_pct": float(result.coverage_pct),
                "n_skills": len(chosen),
                "matched_skills": list(result.matched)[:20],
                "missing_skills": list(result.missing)[:20],
            },
        )
        if ok:
            st.success("Analysis saved to history.")
        else:
            st.error(f"Could not save analysis: {msg}")

col_matched, col_missing = st.columns(2, gap="medium")
with col_matched:
    if result.matched:
        st.markdown("**Matched skills**")
        st.markdown(" ".join(f":green-badge[{s}]" for s in result.matched[:30]))
with col_missing:
    if result.missing:
        st.markdown("**Missing skills**")
        st.markdown(" ".join(f":red-badge[{s}]" for s in result.missing[:30]))

st.space("small")
demand = role_skill_demand(df, target_role, top_n=15)
if not demand.empty:
    with st.container(border=True):
        top_req = demand.iloc[0]["skill"]
        top_req_pct = float(demand.iloc[0]["pct_of_role_postings"])
        fig = horizontal_bar_chart(
            demand,
            x_col="pct_of_role_postings",
            y_col="skill",
            title=f"{top_req.title()} is required in {top_req_pct:.0f}% of {target_role} postings (red = skills you have)",
            xaxis_title="% of role postings requiring skill",
            highlight_set=set(result.matched),
            hover_suffix="% of postings",
            height=420,
        )
        render_chart(fig, key="skill_demand_chart", alt=f"Skill demand bar chart for {target_role}")
        st.caption(f"Computed across {result.analyzed_postings} postings for {target_role}. Red bars mark skills already in your selection.")

st.space("small")
ranked = rank_missing_skills(result.missing, role_skill_demand(df, target_role, top_n=None))
counts = priority_counts(ranked)

with st.container(border=True):
    st.subheader("Missing skills by priority")
    if ranked:
        kpi_row([
            {"label": "High priority", "value": str(counts["high"])},
            {"label": "Medium priority", "value": str(counts["medium"])},
            {"label": "Low priority", "value": str(counts["low"])},
        ])
        prio_df = pd.DataFrame([
            {
                "Skill": sp.skill,
                "Priority": sp.priority.title(),
                "Role demand (%)": round(float(sp.demand_score), 1),
            }
            for sp in ranked
        ])
        st.dataframe(
            prio_df,
            width="stretch",
            hide_index=True,
            alt="Prioritized table of missing skills ranked by posting frequency",
        )
        st.caption(PRIORITY_METHOD)
    else:
        st.success("Your selected skills cover every requirement listed for this role in the dataset.")

st.space("small")
roadmap = build_roadmap(ranked, target_role, weekly_hours)
with st.container(border=True):
    st.subheader("Study roadmap")
    if roadmap.items:
        prog = roadmap.progress_summary()
        kpi_row([
            {"label": "Roadmap completion", "value": f"{prog['completion_pct']:.0f}%"},
            {"label": "Items completed", "value": f"{prog['completed']}/{prog['total']}"},
        ])
        st.progress(prog["completion_pct"] / 100.0)

        stage_labels = {
            1: "Stage 1: High priority",
            2: "Stage 2: Medium priority",
            3: "Stage 3: Low priority",
        }
        available_stages = [s for s in range(1, roadmap.n_stages + 1) if roadmap.stage_items(s)]
        if available_stages:
            chosen_stage = st.segmented_control(
                "Roadmap stage",
                options=available_stages,
                format_func=lambda s: f"{stage_labels.get(s, f'Stage {s}')} ({len(roadmap.stage_items(s))})",
                default=available_stages[0],
            )
            active_stage = chosen_stage if chosen_stage is not None else available_stages[0]
            for it in roadmap.stage_items(active_stage):
                col_item, col_status = st.columns([3, 1])
                col_item.markdown(f"**{it.skill}** — listed in {it.demand_score:.0f}% of postings")
                col_status.selectbox(
                    f"Status for {it.skill}",
                    STATUSES,
                    key=f"roadmap_status_{it.skill}",
                    label_visibility="collapsed",
                )
        st.caption(ROADMAP_NOTE)
    else:
        st.caption("No missing skills remain for this target role.")

st.caption("Skill coverage measures curriculum overlap with historical postings, not hiring odds.")
