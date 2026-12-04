# TechPulse

TechPulse is a Streamlit web application for analyzing a cleaned dataset of 1,722 historical tech job postings. Job seekers and analysts can use it to match technical skills against role categories, rank relevant postings, inspect missing skills, check PDF resume coverage in memory, and review disclosed USD salary percentiles or model estimates.

## Features

- **Overview & Market Intelligence**: Browse posting counts by role category, requested skills, countries, remote share, and hiring companies.
- **Job Explorer**: Search and filter all 1,722 postings by keyword, role, country, remote status, and disclosed pay.
- **Career Matcher**: Predict the closest job role for a set of technical skills using a trained RandomForest classifier (`models/job_role_model_v3.pkl`) and inspect matching postings.
- **Job Recommendations**: Rank historical postings by skill overlap, TF-IDF text similarity, location, salary, and work arrangement.
- **Skill Gap Analyzer**: Compare current skills against postings for a target role and generate a prioritized study list.
- **Resume Analyzer**: Parse a text-based PDF resume in memory with PyMuPDF, compute a deterministic structure check, and compare against a job description.
- **Salary Benchmark & Prediction**: View disclosed USD percentiles (P25, median, P75, P90) or run an XGBoost salary estimate (`models/salary_prediction_model.pkl`).
- **Account & Persistence (Optional)**: Sign in via PostgreSQL (SQLAlchemy 2.x + Psycopg 3) to save career profiles, analysis history, job bookmarks, assistant chat sessions, and feedback.

## Project Structure

- `app.py` — Streamlit entry point and sidebar navigation
- `app_pages/` — Individual page views
- `utils/data_loader.py` — Cached dataset and model loaders (`@st.cache_data`, `@st.cache_resource`)
- `utils/charts.py` — Standardized Plotly chart builders
- `utils/theme.py` — Native layout helpers and color tokens (paired with `.streamlit/config.toml`)
- `utils/db.py` & `utils/auth.py` — PostgreSQL connection pooling, authentication, and persistence
- `src/` — ML training, preprocessing, recommendation, resume parsing, and assistant modules
- `database/` — SQL schema (`schema.sql`) and idempotent migration runner (`migrate.py`)
- `tests/` & `scripts/` — Unit, integration, and Streamlit `AppTest` suites

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure secrets (optional for PostgreSQL and LLM)

For local runs without a database, the market analytics, ML models, resume analyzer, and offline assistant work out of the box.

To enable accounts, saved jobs, history, and chat persistence:

1. Copy `.env.example` to `.env` (or add values to `.streamlit/secrets.toml`):
   ```toml
   DATABASE_URL = "postgresql+psycopg://USER:PASSWORD@localhost:5432/techpulse_db"
   # Optional:
   TECHPULSE_LLM_API_KEY = "your-api-key"
   ```
2. Apply the database schema:
   ```bash
   python database/migrate.py
   ```

### 3. Run the app

```bash
streamlit run app.py
```

### 4. Run tests

```bash
python scripts/run_database_tests.py
python scripts/run_tests.py
python scripts/test_phase10_ui.py
```
