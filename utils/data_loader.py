"""Dataset loading, model caching, role prediction, and job-matching helpers."""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed dataset.csv"
CLEANED_DATA_PATH = BASE_DIR / "data" / "processed" / "techpulse_cleaned.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "job_role_model.pkl"
ENCODER_PATH = MODELS_DIR / "skill_encoder.pkl"

ANNUALIZATION_FACTORS = {"year": 1.0, "hour": 2000.0, "month": 12.0}

SKILL_CATEGORIES = {
    "AI & Data Science": [
        "python", "machine-learning", "deep-learning", "llm", "pytorch",
        "tensorflow", "scikit-learn", "nlp", "computer-vision", "data-science",
        "statistics", "numpy", "pandas", "data-engineering",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "terraform",
        "ci-cd", "devops", "linux", "ansible", "serverless", "security",
    ],
    "Data & Databases": [
        "sql", "nosql", "redis", "elasticsearch", "bigquery", "snowflake",
        "databricks", "dbt", "spark", "hadoop", "airflow", "kafka",
        "redshift", "etl", "power-bi", "tableau", "looker",
    ],
    "Web & Backend": [
        "javascript", "typescript", "react", "next.js", "vue", "angular",
        "node.js", "html-css", "django", "flask", "fastapi", "spring",
        "java", "c#", "c++", "go", "rust", "ruby", "php", "scala",
        "rest-api", "graphql", "grpc", "microservices",
    ],
    "Mobile & Others": [
        "android", "ios", "flutter", "react-native", "kotlin", "swift",
        "unity", "robotics", "embedded", "hardware", "gis", "blockchain",
        "ui-ux", "figma", "product-management", "project-management",
        "communication", "salesforce", "crm", "qa-testing",
    ],
}

ROLE_PRESETS = {
    "AI & Machine Learning": [
        "python", "machine-learning", "pytorch", "llm", "deep-learning", "sql",
    ],
    "Full-Stack Web Dev": [
        "javascript", "typescript", "react", "node.js", "html-css", "sql",
    ],
    "Cloud & DevOps / SRE": [
        "kubernetes", "docker", "aws", "terraform", "ci-cd", "linux",
    ],
    "Data Platform Engineer": [
        "python", "sql", "airflow", "spark", "snowflake", "data-engineering",
    ],
    "Product & Tech Leader": [
        "product-management", "project-management", "communication", "ui-ux",
    ],
}


@st.cache_data(ttl="1h")
def get_dataset_date_range() -> dict:
    """Return the latest posting or scrape timestamp present in the dataset."""
    source_path = CLEANED_DATA_PATH if CLEANED_DATA_PATH.exists() else DATA_PATH
    if not source_path.exists():
        return {"latest": None}

    try:
        df = pd.read_csv(source_path, usecols=lambda c: c in {"posted_at", "scraped_at"}, low_memory=False)
    except Exception:
        return {"latest": None}

    if df.empty:
        return {"latest": None}

    dates = pd.concat([
        pd.to_datetime(df.get("posted_at"), errors="coerce", utc=True),
        pd.to_datetime(df.get("scraped_at"), errors="coerce", utc=True),
    ]).dropna()
    return {"latest": dates.max() if not dates.empty else None}


@st.cache_data(ttl="1h")
def load_data() -> pd.DataFrame:
    """Load the cleaned job posting dataset, falling back to the raw snapshot if needed."""
    if CLEANED_DATA_PATH.exists():
        try:
            df = pd.read_csv(CLEANED_DATA_PATH, low_memory=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to read cleaned dataset at {CLEANED_DATA_PATH}: {exc}") from exc

        df = df.drop_duplicates(subset=["job_id"]).copy()

        if "parsed_skills" not in df.columns:
            df["parsed_skills"] = df["parsed_skills_std"]

        try:
            from src.preprocessing import parse_skill_list as _parse_list
        except ImportError:
            from preprocessing import parse_skill_list as _parse_list

        if df["parsed_skills"].map(lambda v: isinstance(v, str)).any():
            df["parsed_skills"] = df["parsed_skills"].apply(_parse_list)

        if "posted_date" in df.columns:
            df["posted_date"] = pd.to_datetime(df["posted_date"], errors="coerce", utc=True)
        elif "posted_at" in df.columns:
            df["posted_date"] = pd.to_datetime(df["posted_at"], errors="coerce", utc=True)

        for col in ["company_name", "title", "department", "location_raw", "country", "city"]:
            if col in df.columns:
                df[col] = df[col].fillna("Unknown").astype(str).str.strip()

        if "is_remote" in df.columns:
            df["remote_type"] = df["is_remote"].map(
                {True: "Remote", False: "On-site / Hybrid"}
            ).fillna("Unknown")
        else:
            df["remote_type"] = "Unknown"

        if "annual_salary_min" not in df.columns:
            df["annual_salary_min"] = df.get("salary_norm_min", pd.Series(np.nan, index=df.index))
        if "annual_salary_max" not in df.columns:
            df["annual_salary_max"] = df.get("salary_norm_max", pd.Series(np.nan, index=df.index))

        if "salary_display_min" not in df.columns:
            df["salary_display_min"] = df.get("salary_min", pd.Series(np.nan, index=df.index))
            df["salary_display_max"] = df.get("salary_max", pd.Series(np.nan, index=df.index))
            df["salary_display_currency"] = df.get("salary_currency", pd.Series(np.nan, index=df.index))
            df["salary_display_period"] = df.get("salary_period", pd.Series(np.nan, index=df.index))

        if "annual_salary_avg" not in df.columns:
            df["annual_salary_avg"] = df.get("salary_norm_avg", np.nan)

        return df

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file not found at {CLEANED_DATA_PATH} or {DATA_PATH}."
        )

    df = pd.read_csv(DATA_PATH, low_memory=False)
    df = df.drop_duplicates(subset=["job_id"]).copy()

    for col in ["company_name", "title", "department", "location_raw", "country", "city"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    def _parse_raw_skills(raw):
        if pd.isna(raw) or raw == "nan":
            return []
        return [x.strip().lower() for x in str(raw).split("|") if x.strip()]

    df["parsed_skills"] = df["skills"].apply(_parse_raw_skills)

    if "is_remote" in df.columns:
        df["remote_type"] = df["is_remote"].map({
            True: "Remote",
            False: "On-site / Hybrid",
        }).fillna("Unknown")
    else:
        df["remote_type"] = "Unknown"

    if "posted_at" in df.columns:
        df["posted_date"] = pd.to_datetime(df["posted_at"], errors="coerce")
    else:
        df["posted_date"] = pd.NaT

    for col in ("salary_min", "salary_max"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["salary_display_min"] = df["salary_min"].copy() if "salary_min" in df.columns else np.nan
    df["salary_display_max"] = df["salary_max"].copy() if "salary_max" in df.columns else np.nan
    df["salary_display_currency"] = df["salary_currency"].copy() if "salary_currency" in df.columns else np.nan
    df["salary_display_period"] = df["salary_period"].copy() if "salary_period" in df.columns else np.nan

    df["annual_salary_min"] = np.nan
    df["annual_salary_max"] = np.nan
    usd_mask = (df["salary_currency"] == "USD") if "salary_currency" in df.columns else pd.Series(False, index=df.index)

    for period, factor in ANNUALIZATION_FACTORS.items():
        pmask = (df["salary_period"] == period) if "salary_period" in df.columns else pd.Series(False, index=df.index)
        sel = usd_mask & pmask
        if factor != 1.0:
            df.loc[sel, "annual_salary_min"] = df.loc[sel, "salary_min"] * factor
            df.loc[sel, "annual_salary_max"] = df.loc[sel, "salary_max"] * factor
        else:
            df.loc[sel, "annual_salary_min"] = df.loc[sel, "salary_min"]
            df.loc[sel, "annual_salary_max"] = df.loc[sel, "salary_max"]

    df["annual_salary_avg"] = (df["annual_salary_min"] + df["annual_salary_max"]) / 2
    return df


@st.cache_resource
def load_model():
    """Load the validated job-role RandomForest classifier and skill encoder."""
    candidates = [
        (MODELS_DIR / "job_role_model_v3.pkl", MODELS_DIR / "skill_encoder_v3.pkl"),
        (MODELS_DIR / "job_role_model_v2.pkl", MODELS_DIR / "skill_encoder_v2.pkl"),
        (MODEL_PATH, ENCODER_PATH),
    ]
    for mp, ep in candidates:
        if mp.exists() and ep.exists():
            return joblib.load(mp), joblib.load(ep)
    raise FileNotFoundError(f"No trained role model artifacts found in {MODELS_DIR}.")


def predict_roles(selected_skills: list, model, encoder):
    """Predict job roles from user skills and return (top_role, probabilities_df, unknown_skills)."""
    if not selected_skills:
        return None, pd.DataFrame(columns=["Role", "Confidence (%)"]), set()

    user_set = {s.strip().lower() for s in selected_skills}
    known = {str(c).lower() for c in getattr(encoder, "classes_", [])}
    unknown_skills = user_set - known

    try:
        result = encoder.transform([list(user_set)])
        features = result[0] if isinstance(result, tuple) else result
    except Exception:
        filtered = [s for s in user_set if s in known]
        result = encoder.transform([filtered]) if filtered else encoder.transform([[]])
        features = result[0] if isinstance(result, tuple) else result

    predicted_role = model.predict(features)[0]
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        top_indices = np.argsort(probabilities)[::-1]
        results = pd.DataFrame({
            "Role": model.classes_[top_indices],
            "Confidence (%)": (probabilities[top_indices] * 100).round(1),
        })
    else:
        results = pd.DataFrame({"Role": [predicted_role], "Confidence (%)": [100.0]})

    return predicted_role, results, unknown_skills


def get_skill_gap_analysis(predicted_role: str, user_skills: list, df: pd.DataFrame, top_n: int = 8):
    """Return matched skills and top missing skills for a given role."""
    role_df = df[df["job_role"] == predicted_role]
    if role_df.empty:
        return [], []

    all_role_skills = role_df["parsed_skills"].explode().dropna().value_counts()
    user_skills_set = {s.lower() for s in user_skills}

    matched_skills = [
        {"skill": skill, "count": int(count)}
        for skill, count in all_role_skills.items()
        if skill in user_skills_set
    ]
    missing_skills = [
        {
            "skill": skill,
            "count": int(count),
            "demand_pct": round((count / len(role_df)) * 100, 1),
        }
        for skill, count in all_role_skills.items()
        if skill not in user_skills_set
    ][:top_n]

    return matched_skills, missing_skills


def get_matched_jobs(predicted_role: str, user_skills: list, df: pd.DataFrame, limit: int = 6):
    """Rank role postings by skill coverage (60%), recency (30%), and salary disclosure (10%)."""
    role_df = df[df["job_role"] == predicted_role].copy()
    if role_df.empty or not user_skills:
        return pd.DataFrame()

    user_skills_set = {s.lower() for s in user_skills}

    def skill_coverage(skills_list):
        if not skills_list:
            return 0.0
        return len(user_skills_set.intersection(set(skills_list))) / len(skills_list)

    def matched_count(skills_list):
        return len(user_skills_set.intersection(set(skills_list))) if skills_list else 0

    role_df["skill_match_count"] = role_df["parsed_skills"].apply(matched_count)
    role_df["skill_coverage"] = role_df["parsed_skills"].apply(skill_coverage)

    role_df = role_df[role_df["skill_match_count"] > 0]
    if role_df.empty:
        return pd.DataFrame()

    if "posted_date" in role_df.columns and role_df["posted_date"].notna().any():
        max_date = role_df["posted_date"].max()
        min_date = role_df["posted_date"].min()
        date_range = (max_date - min_date).total_seconds()
        if date_range > 0:
            role_df["recency_score"] = role_df["posted_date"].apply(
                lambda d: (d - min_date).total_seconds() / date_range if pd.notna(d) else 0.0
            )
        else:
            role_df["recency_score"] = 1.0
    else:
        role_df["recency_score"] = 0.0

    role_df["salary_score"] = role_df["annual_salary_avg"].apply(
        lambda x: 1.0 if pd.notna(x) and x > 0 else 0.0
    )
    role_df["match_score"] = (
        0.60 * role_df["skill_coverage"]
        + 0.30 * role_df["recency_score"]
        + 0.10 * role_df["salary_score"]
    )
    return role_df.sort_values("match_score", ascending=False).head(limit)
