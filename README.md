# Credit card fraud risk dashboard

A Streamlit dashboard for exploring labeled transaction data, comparing Logistic Regression and Random Forest with Random Under-Sampling and SMOTE, and scoring transaction batches.

## Data

The app automatically looks beside `app.py` for `creditcard.csv`, `creditcard (1).csv`, or `archive.zip` containing a CSV. The labeled training data must have a numeric `Class` column (`0` = normal, `1` = fraud) and numeric feature columns. If no local file is present, upload a CSV or ZIP in the sidebar. The source dataset is never changed, and no dataset is bundled for deployment.

Batch scoring accepts a CSV with all feature columns from the trained dataset; `Class` is not required. Missing feature values are handled by training-fitted median imputation. Extra columns, including an optional `Class`, are preserved in the downloaded results but are not used for scoring.

Feature column order is validated against the training set. If the upload order differs, columns are reordered to match training before scoring; predictions are unaffected.

## Run locally

Use Python 3.10 or newer. From this directory:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

The app will open at `http://localhost:8501`. If the dataset is elsewhere, upload it from the sidebar.

## Modeling and evaluation

- A stratified 80/20 split is made on the original data before any resampling. The holdout test set is never resampled and is never used for model selection or tuning.
- Preprocessing, Random Under-Sampling or SMOTE, and the classifier are held in an imbalanced-learn pipeline. The sampler runs only while fitting training folds.
- Logistic Regression and Random Forest are evaluated with both resampling approaches using reproducible seeds.
- Sigmoid calibration is performed on a reserved stratified calibration subset of the training partition; the sampler and classifier fit only on the remaining training subset. Precision, recall, F1-score, ROC-AUC, PR-AUC, confusion matrices, and classification reports are computed on the untouched holdout set. Classification labels use a 0.50 threshold; batch scoring has an adjustable threshold.
- The comparison emphasizes PR-AUC and fraud recall. Accuracy is intentionally omitted because it is misleading for this class imbalance.
- Stratified cross-validation (on the training partition only) can be run per configuration to report metric variability (mean and standard deviation across folds). The holdout test set remains separate from all cross-validation.
- Trained estimators and their metadata are persisted to the local `models/` folder after training. On startup, compatible saved models are loaded automatically so you can avoid unnecessary retraining. Saved models are never committed to the repository.

### Feature interpretation

`V1`–`V28` are anonymized PCA-derived features in the commonly used source dataset. Their importance or coefficients show predictive association, not an interpretable real-world cause. `Time` and `Amount` are not anonymized the same way. These models are analytical aids, not a substitute for human review or production risk controls.

## Model persistence

After training all four configurations, models and metadata are saved to the `models/` folder (a `manifest.json` plus one `.joblib` file per configuration). The manifest records the dataset fingerprint, columns, features, target, random state, saved timestamp, and per-configuration metrics.

On startup, when a compatible dataset is present (same fingerprint and feature list), saved models are loaded into the session automatically. Retraining is only needed when the dataset or configuration changes. Model load failures are handled safely and shown as non-fatal warnings.

The `models/` folder and `*.joblib` / `*.pkl` artifacts are excluded from version control via `.gitignore`.

## Threshold optimization

The holdout comparison page shows a precision / recall / F1-score curve across decision thresholds (0.01–0.99) computed on the untouched holdout set. The default threshold is 0.50 and is marked on the chart; the selected threshold (used for batch scoring) is also marked. Lowering the threshold usually raises recall at the cost of precision; raising it does the opposite.

## Business impact

The holdout comparison page reports true positives (fraud caught), false negatives (missed fraud), true negatives (normal cleared), and false positives (false alarms). A false negative is a fraudulent transaction the model did not flag (missed fraud, operational risk). A false positive is a legitimate transaction flagged as fraud (false alarm, customer friction and review cost). These are counts from the holdout set, not estimated financial savings or guaranteed outcomes.

## Threshold selection (banking risk management)

Thresholds are selected using **out-of-fold (OOF) calibrated probabilities** from the training data — never from the final holdout test set.

- The training partition is split into fit (model training) and calibration (sigmoid calibration).
- OOF predictions are generated via 5-fold stratified cross-validation on the training data.
- For each FPR constraint (illustrative: 0.01%, 0.025%, 0.05%, 0.10%), the threshold that maximizes Recall subject to FPR ≤ constraint is selected.
- Each of the four configurations receives its own selected threshold.
- Selected thresholds are evaluated on the untouched holdout test set only after selection.
- Baseline (0.50) results are preserved and shown side by side with selected-threshold results.

The FPR constraints are illustrative, not approved bank risk limits. Actual risk appetite requires formal bank approval.

## Risk Management & Decision Strategy (Model Insights page)

An illustrative banking risk management section includes:
- **A. Fraud Risk Monitoring:** Recall, FPR, Precision, FN, FP as KPI cards.
- **B. Operational Impact:** Counts of detected, missed, and falsely flagged transactions with explanations.
- **C. Risk Decision Framework:** Low/Medium/High risk tiers with actions (clearly labeled as illustrative).
- **D. Model Comparison:** All four configurations at selected vs baseline thresholds.
- **E. Governance and Limitations:** Risk appetite, threshold monitoring, anonymized data, prototype status.

Batch scoring validates:
- Required feature names are present in the upload.
- Feature column order is checked against the training order (mismatches are reordered automatically).
- Missing values are handled by training-fitted median imputation.
- Extra columns are preserved in results but not used for scoring.
- Invalid (non-numeric) feature values and empty uploads are rejected with a clear error.

Predictions are model outputs, not confirmed fraud cases. Flagged transactions should be reviewed by human analysts or production risk controls before any action is taken.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository containing `app.py`, `requirements.txt`, `README.md`, and `.streamlit/config.toml`.
2. Do not add the large transaction dataset or the `models/` folder unless you explicitly intend to publish them. The app will prompt for a labeled CSV/ZIP when no local dataset is found.
3. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub and select **Create app**.
4. Choose the repository, branch, and `app.py` as the main file path, then select **Deploy**.
5. Once the app starts, upload the labeled training dataset in the sidebar, train the models, and use the Fraud detection section to score batches.

The app requires no credentials or external services. Uploaded transaction data and fitted models are used in the running app session and are not saved by this project. No local absolute paths are required.

## Limitations

- Model performance depends on the quality and distribution of the uploaded labeled dataset; results are not guaranteed.
- `V1`–`V28` are anonymized and cannot be mapped to original transaction attributes.
- Models are held in the Streamlit session (and optionally persisted locally); they are not a production model registry.
- No estimated financial savings are presented as actual results.
