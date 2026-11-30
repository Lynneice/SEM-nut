# Academic SEM workbench
Python 3.11 recommended. Run locally:

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Start with synthetic data, then upload a CSV with one row per student. Edit model syntax to match columns. Default columns: income, parent_education, learning_resources, teacher_support, school_resources, classroom_climate, attendance, study_time, homework_completion, sleep_quality, belonging, low_stress, prior_score, score. All must be numeric; low_stress is positively oriented. Use externally normed scores when available; optional sample z-scoring is not grade/test equating. No real student data included.

The reflective socioeconomic factor is illustrative and may be inappropriate: income and parental education may be better treated as observed covariates or a prespecified composite. Validate measurement model before interpreting paths. Continuous ML assumes appropriate distributions; ordinal items may require ordinal estimators. FIML assumes MAR conditional on modeled information and correct specification; complete cases can be biased. Check identification, residuals, reliability, invariance, clustering by school, and sensitivity to alternative models. This MVP does not implement multilevel SEM, robust standard errors, bootstrap mediation intervals, holdout validation, or causal identification. Use temporally ordered measures and avoid high-stakes individual decisions. Do not upload identifiable student records to a public deployment.

Syntax checked only; runtime dependencies unavailable in the build environment.
