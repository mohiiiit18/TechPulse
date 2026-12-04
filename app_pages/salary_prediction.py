"""Machine-learning salary estimation using an XGBoost regressor."""

import streamlit as st

from src.salary_predictor import LIMITATIONS, SalaryPredictor
from utils.charts import render_chart, salary_histogram_chart
from utils.data_loader import get_dataset_date_range, load_data
from utils.theme import kpi_row, page_header

latest_ts = get_dataset_date_range().get("latest")
latest_label = f"{latest_ts:%B %Y}" if latest_ts is not None else "latest snapshot"

page_header(
    "",
    "Salary prediction",
    f"Estimate annual USD salary from role, country, seniority, work style, and skills (records through {latest_label}).",
)


@st.cache_resource
def _get_predictor() -> SalaryPredictor:
    return SalaryPredictor()


try:
    predictor = _get_predictor()
    df = load_data()
except FileNotFoundError:
    st.error("Salary model artifacts are missing. Run `python src/train_salary_model.py` first.", icon=":material/error:")
    st.stop()
except Exception as exc:
    st.error(f"Could not load salary predictor or dataset: {exc}", icon=":material/error:")
    st.stop()

meta = predictor.meta

with st.container(border=True):
    c1, c2 = st.columns(2)
    with c1:
        role = st.selectbox("Job role", predictor.known_roles)
        country = st.selectbox("Country", predictor.known_countries)
        employment = st.selectbox("Employment type", ["(unspecified)"] + predictor.known_employment_types)
    with c2:
        seniority_opts = [c.removeprefix("seniority_") for c in predictor.feature_names if c.startswith("seniority_")]
        seniority = st.selectbox(
            "Parsed seniority",
            seniority_opts,
            help="Extracted from historical job titles; 'unspecified' is observed directly in the data.",
        )
        is_remote = st.toggle("Remote position", value=False)
    skills = st.multiselect(
        "Technical skills",
        options=sorted(predictor.known_skills),
        placeholder="Search e.g. python, aws, kubernetes...",
    )

    if st.button("Predict salary", icon=":material/payments:", type="primary"):
        st.session_state["sal_pred_requested"] = True

if not st.session_state.get("sal_pred_requested"):
    st.info("Select the job parameters above and click **Predict salary**.", icon=":material/info:")
    st.stop()

if not skills:
    st.caption("No skills selected — the prediction relies on role, country, seniority, and work arrangement only.")

with st.spinner("Running salary regression model..."):
    pred, lo, hi, info = predictor.predict_salary(
        role,
        country,
        skills,
        is_remote=is_remote,
        employment_type=None if employment == "(unspecified)" else employment,
        seniority=seniority,
    )

st.space("small")
kpi_row([
    {"label": "Predicted salary", "value": f"${pred:,.0f}"},
    {"label": "10–90% estimate interval", "value": f"${lo:,.0f} – ${hi:,.0f}"},
    {"label": "Model", "value": info["model"]},
])
st.caption(f"Currency: USD · Period: {info['period']} · {info['range_note']}")

st.space("small")
with st.container(border=True):
    st.subheader("Comparison against disclosed role salaries")
    seg = df[(df["salary_norm_currency"] == "USD") & (df["job_role"] == role)]
    if seg.empty:
        st.info("No disclosed USD salaries for this role in the dataset.", icon=":material/info:")
    else:
        q = seg["salary_norm_avg"].quantile([0.25, 0.5, 0.75])
        delta = pred - q[0.5]
        kpi_row([
            {"label": "Disclosed postings", "value": str(len(seg))},
            {"label": "P25", "value": f"${q[0.25]:,.0f}"},
            {"label": "Role median", "value": f"${q[0.5]:,.0f}"},
            {"label": "Estimate vs median", "value": f"{'+' if delta >= 0 else ''}${delta:,.0f}", "delta": f"{delta / q[0.5] * 100:+.0f}%"},
        ])
        fig = salary_histogram_chart(
            seg["salary_norm_avg"],
            predicted_salary=pred,
            role=role,
            median_salary=float(q[0.5]),
            height=300,
        )
        render_chart(fig, key="salary_pred_dist_chart", alt="Histogram of disclosed USD salaries with predicted estimate marked")

with st.expander("Model error bounds and limitations"):
    for lim in LIMITATIONS:
        st.caption(f"• {lim}")
    st.caption(
        f"Trained {meta['training_date'][:10]} on {meta['n_train']} postings; "
        f"test MAE ${meta['metrics'][meta['selected']]['test_mae']:,.0f}, "
        f"R² {meta['metrics'][meta['selected']]['test_r2']:.2f}."
    )
