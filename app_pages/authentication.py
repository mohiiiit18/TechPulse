"""Account authentication, career profile preferences, and platform feedback."""

import streamlit as st

from utils.auth import (
    get_profile,
    is_authenticated,
    login_user,
    logout_user,
    register_user,
    save_profile,
    submit_feedback,
    validate_email,
)
from utils.db import is_database_available
from utils.theme import page_header

page_header(
    "",
    "Account and profile",
    "Manage your credentials, default skills for role matching, and product feedback.",
)

if not is_database_available():
    st.warning(
        "Database connection is offline. Configure `DATABASE_URL` in `st.secrets` or `.env` "
        "to enable account sign-in, saved profiles, and history.",
        icon=":material/warning:",
    )

if is_authenticated():
    user = st.session_state.get("user", {})
    user_name = user.get("name", "User")
    user_email = user.get("email", "")
    user_id = user.get("id")

    with st.container(border=True):
        st.subheader(f"Signed in as {user_name}")
        col1, col2 = st.columns(2)
        col1.markdown(f"**Email:** `{user_email}`")
        col2.markdown(f"**Account ID:** `{user_id}`")

        if st.button("Log out", icon=":material/logout:"):
            logout_user()
            st.rerun()

    st.space("small")
    profile = get_profile(user_id) if user_id else None
    if profile:
        default_skills = ", ".join(profile.get("skills") or [])
        default_role = profile.get("target_role") or ""
        default_location = profile.get("preferred_location") or ""
        default_experience = profile.get("experience_level") or ""
    else:
        default_skills = ""
        default_role = ""
        default_location = ""
        default_experience = ""

    with st.container(border=True):
        st.subheader("Career profile")
        st.caption("Saved skills automatically pre-fill Career matcher and Job recommendations.")
        with st.form("career_profile_form"):
            skills = st.text_input(
                "Skills (comma-separated)",
                value=default_skills,
                placeholder="Python, SQL, Pandas, Machine Learning",
            )
            target_role = st.text_input(
                "Target job role",
                value=default_role,
                placeholder="Data Scientist",
            )
            location = st.text_input(
                "Preferred location",
                value=default_location,
                placeholder="Remote, United States, Delhi",
            )
            exp_options = ["Fresher", "0-1 Years", "1-3 Years", "3-5 Years", "5+ Years"]
            exp_index = exp_options.index(default_experience) if default_experience in exp_options else 0
            experience = st.selectbox("Experience level", options=exp_options, index=exp_index)

            submitted = st.form_submit_button("Save profile", icon=":material/save:", type="primary")
            if submitted:
                skills_list = [s.strip() for s in skills.split(",") if s.strip()]
                with st.spinner("Saving profile..."):
                    ok, msg = save_profile(
                        user_id=user_id,
                        skills=skills_list,
                        target_role=target_role.strip(),
                        location=location.strip(),
                        experience=experience,
                    )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    st.space("small")
    with st.container(border=True):
        st.subheader("Send feedback")
        with st.form("feedback_form"):
            rating = st.slider("Rating (1 = low, 5 = high)", min_value=1, max_value=5, value=5, step=1)
            comments = st.text_area("Comments (optional)", placeholder="Share bugs, missing features, or data issues...")
            if st.form_submit_button("Submit feedback", icon=":material/send:", type="primary"):
                with st.spinner("Submitting feedback..."):
                    ok, fb_msg = submit_feedback(user_id=user_id, rating=rating, comments=comments)
                if ok:
                    st.success(fb_msg)
                else:
                    st.error(fb_msg)

else:
    mode = st.segmented_control("Action", ["Sign in", "Create account", "Feedback"], default="Sign in", label_visibility="collapsed")
    active_mode = mode or "Sign in"

    if active_mode == "Sign in":
        with st.container(border=True):
            st.subheader("Sign in")
            with st.form("login_form"):
                login_email = st.text_input("Email", key="login_email")
                login_password = st.text_input("Password", type="password", key="login_password")
                if st.form_submit_button("Sign in", icon=":material/login:", type="primary"):
                    if not login_email or not login_password:
                        st.warning("Enter both email and password.")
                    elif not validate_email(login_email):
                        st.warning("Enter a valid email address.")
                    else:
                        with st.spinner("Verifying credentials..."):
                            authenticated_ok = login_user(login_email, login_password)
                        if authenticated_ok:
                            st.success("Signed in.")
                            st.rerun()
                        else:
                            st.error("Invalid email or password.")

    elif active_mode == "Create account":
        with st.container(border=True):
            st.subheader("Create account")
            with st.form("register_form"):
                reg_name = st.text_input("Full name", key="register_name")
                reg_email = st.text_input("Email address", key="register_email")
                reg_password = st.text_input("Password (minimum 8 characters)", type="password", key="register_password")
                if st.form_submit_button("Create account", icon=":material/person_add:", type="primary"):
                    with st.spinner("Creating account..."):
                        success, message = register_user(reg_name, reg_email, reg_password)
                    if success:
                        st.success(message)
                        if login_user(reg_email, reg_password):
                            st.rerun()
                    else:
                        st.error(message)

    else:
        with st.container(border=True):
            st.subheader("Send feedback")
            st.caption("Feedback can be submitted without signing in.")
            with st.form("anon_feedback_form"):
                anon_rating = st.slider("Rating (1 = low, 5 = high)", min_value=1, max_value=5, value=5, step=1)
                anon_comments = st.text_area("Comments (optional)", placeholder="Share bugs, missing features, or data issues...")
                if st.form_submit_button("Submit feedback", icon=":material/send:", type="primary"):
                    with st.spinner("Submitting feedback..."):
                        ok, fb_msg = submit_feedback(user_id=None, rating=anon_rating, comments=anon_comments)
                    if ok:
                        st.success(fb_msg)
                    else:
                        st.error(fb_msg)
