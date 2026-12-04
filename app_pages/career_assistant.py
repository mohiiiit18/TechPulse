"""Conversational career Q&A grounded in the dataset, ML models, and optional LLM."""

import uuid
import streamlit as st

from src import llm_provider
from src.career_assistant import SUGGESTED_QUESTIONS, CareerAssistantApp, ChatSession
from utils.auth import (
    clear_chat_session,
    get_chat_history,
    get_profile,
    is_authenticated,
    save_chat_message,
)
from utils.data_loader import get_dataset_date_range, load_data
from utils.theme import page_header

try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}", icon=":material/error:")
    st.stop()

latest_ts = get_dataset_date_range().get("latest")
latest_label = f"{latest_ts:%B %Y}" if latest_ts is not None else "latest snapshot"

page_header(
    "",
    "Career assistant",
    f"Ask about role fit, skill demand, salary estimates, or interview prep using historical data through {latest_label}.",
)

if "ca_session" not in st.session_state:
    st.session_state["ca_session"] = ChatSession()
if "ca_resume_consent" not in st.session_state:
    st.session_state["ca_resume_consent"] = False
if "ca_use_llm" not in st.session_state:
    st.session_state["ca_use_llm"] = False
if "ca_session_id" not in st.session_state:
    st.session_state["ca_session_id"] = str(uuid.uuid4())[:8]

session: ChatSession = st.session_state["ca_session"]
assistant_app = CareerAssistantApp(df)

authenticated = is_authenticated()
user_id = st.session_state["user"]["id"] if authenticated else None
chat_session_id = st.session_state["ca_session_id"]

if authenticated and user_id and len(session.history) == 0:
    past_messages = get_chat_history(user_id, session_id=chat_session_id, limit=50)
    for msg in past_messages:
        session.add(role=msg["role"], text=msg["message"])

if authenticated and user_id and not session.profile.get("skills"):
    u_prof = get_profile(user_id)
    if u_prof:
        if u_prof.get("skills"):
            session.profile["skills"] = [str(s).lower() for s in u_prof["skills"]]
        if u_prof.get("target_role"):
            session.profile["target_role"] = u_prof["target_role"]
        if u_prof.get("preferred_location"):
            session.profile["preferred_location"] = u_prof["preferred_location"]

with st.sidebar:
    st.markdown("#### Context")
    st.caption("Only fields entered here or synced from your profile are used.")

    skills_in = st.text_input(
        "Your skills (comma-separated)",
        value=", ".join(session.profile.get("skills", [])),
        placeholder="python, sql, machine learning",
    )
    role_in = st.text_input(
        "Target role",
        value=session.profile.get("target_role", "") or "",
        placeholder="e.g. Data Scientist",
    )
    loc_in = st.text_input(
        "Preferred location",
        value=session.profile.get("preferred_location", "") or "",
        placeholder="e.g. United States",
    )
    exp_in = st.selectbox(
        "Experience level (optional)",
        ["", "junior", "mid", "senior"],
        index=0,
        help="Passed to the salary predictor when supported.",
    )
    resume_btn = st.button(
        "Import skills from Resume analyzer",
        icon=":material/history_edu:",
        disabled=not st.session_state.get("resume_skills"),
    )

    st.divider()
    st.markdown("#### LLM rephrasing (optional)")
    if llm_provider.llm_available():
        use_llm = st.checkbox("Enhance answers with LLM", value=session.profile.get("use_llm", False))
    else:
        st.caption("Offline template mode active. Set `TECHPULSE_LLM_API_KEY` or `LLM_API_KEY` in `st.secrets` to enable LLM phrasing.")
        use_llm = False

    resume_consent = False
    if use_llm:
        resume_consent = st.checkbox(
            "Include uploaded resume text in LLM prompt",
            value=False,
            help="Off by default.",
        )

    st.divider()
    if st.button("Clear conversation", icon=":material/delete_history:"):
        session.clear()
        if authenticated and user_id:
            clear_chat_session(user_id, chat_session_id)
            st.session_state["ca_session_id"] = str(uuid.uuid4())[:8]
        st.rerun()

session.profile["skills"] = [s.strip().lower() for s in (skills_in or "").split(",") if s.strip()]
session.profile["target_role"] = (role_in or "").strip() or None
session.profile["preferred_location"] = (loc_in or "").strip() or None
session.profile["seniority"] = exp_in or None
session.profile["use_llm"] = use_llm
if resume_btn:
    session.profile["resume_skills"] = st.session_state.get("resume_skills", [])

with st.container():
    st.markdown("**Common questions**")
    cols = st.columns(2)
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        if cols[idx % 2].button(q, key=f"sq_{idx}", width="stretch"):
            st.session_state["ca_pending"] = q

chat_container = st.container()
with chat_container:
    for turn in session.history:
        with st.chat_message(turn.role):
            st.markdown(turn.text)

user_msg = st.chat_input("Ask a career question...")
pending = st.session_state.pop("ca_pending", None) or user_msg

if pending:
    session.add("user", pending)
    if authenticated and user_id:
        save_chat_message(user_id, chat_session_id, "user", pending)

    with chat_container:
        with st.chat_message("user"):
            st.markdown(pending)
    with chat_container:
        with st.chat_message("assistant"):
            with st.spinner("Checking dataset and models..."):
                turn = assistant_app.handle(
                    session,
                    pending,
                    use_llm=use_llm,
                    resume_consent=resume_consent,
                    resume_text=str(st.session_state.get("resume_raw_text", "")) if resume_consent else "",
                )
            st.markdown(turn.text)
            if authenticated and user_id:
                save_chat_message(user_id, chat_session_id, "assistant", turn.text)
