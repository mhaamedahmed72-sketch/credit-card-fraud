from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Fraud risk | Credit operations",
    page_icon=":material/account_balance:",
    layout="wide",
)

RANDOM_STATE = 42
TARGET = "Class"
FRAUD_COLOR = "#ff6b6b"
NORMAL_COLOR = "#39c6b4"
ACCENT_COLOR = "#53a8ff"
CHART_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"color": "#dce8f2", "family": "IBM Plex Sans, sans-serif"},
    "margin": {"l": 12, "r": 12, "t": 32, "b": 12},
    "legend": {"bgcolor": "rgba(0,0,0,0)"},
}
SAMPLERS = ("Random under-sampling", "SMOTE over-sampling")
MODEL_NAMES = ("Logistic regression", "Random forest")

MODEL_DIR = Path(__file__).resolve().parent / "models"
MANIFEST_FILE = MODEL_DIR / "manifest.json"
DEFAULT_THRESHOLD = 0.50
FPR_CONSTRAINTS = (0.0001, 0.00025, 0.0005, 0.001)
FPR_CONSTRAINT_LABELS = ("0.01%", "0.025%", "0.05%", "0.10%")

GDRIVE_FILE_ID = "11wMWgDOCE2PL0-W0YfGFyx6UnMzdJMJX"
APP_DATA_DIR = Path.home() / ".cache" / "credit_card_fraud"
DRIVE_CSV_PATH = APP_DATA_DIR / "creditcard.csv"


def _read_csv_bytes(content: bytes, filename: str) -> pd.DataFrame:
    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError("The ZIP archive does not contain a CSV file.")
            with archive.open(csv_names[0]) as csv_file:
                return pd.read_csv(csv_file, low_memory=False)
    return pd.read_csv(io.BytesIO(content), low_memory=False)


@st.cache_data(show_spinner="Loading transaction data…")
def _load_local_csv(path: str, modified_ns: int, file_size: int) -> pd.DataFrame:
    del modified_ns, file_size
    source = Path(path)
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError("The ZIP archive does not contain a CSV file.")
            with archive.open(csv_names[0]) as csv_file:
                return pd.read_csv(csv_file, low_memory=False)
    return pd.read_csv(source, low_memory=False)


@st.cache_data(show_spinner="Reading uploaded transaction data…")
def _load_uploaded_csv(content: bytes, filename: str) -> pd.DataFrame:
    return _read_csv_bytes(content, filename)


def find_local_dataset() -> Path | None:
    root = Path(__file__).resolve().parent
    candidates = [root / "creditcard.csv", root / "creditcard (1).csv", root / "archive.zip"]
    candidates.extend(sorted(root.glob("creditcard*.csv")))
    return next((path for path in candidates if path.is_file()), None)


def _validate_dataset_path(path: Path) -> bool:
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception:
        return False
    if "Class" not in df.columns:
        return False
    if not {"Time", "Amount"}.issubset(df.columns):
        return False
    if not (280000 <= len(df) <= 290000):
        return False
    return True


@st.cache_data(show_spinner="Downloading dataset from Google Drive…", ttl=86400)
def download_drive_dataset() -> str | None:
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DRIVE_CSV_PATH.exists() and DRIVE_CSV_PATH.stat().st_size > 0:
        if _validate_dataset_path(DRIVE_CSV_PATH):
            return str(DRIVE_CSV_PATH)
        try:
            DRIVE_CSV_PATH.unlink()
        except OSError:
            pass
    try:
        import gdown
        url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
        gdown.download(url, str(DRIVE_CSV_PATH), quiet=True)
    except Exception as error:
        st.warning(f"Could not download dataset from Google Drive: {error}")
        return None
    if not DRIVE_CSV_PATH.exists() or DRIVE_CSV_PATH.stat().st_size == 0:
        st.warning("Google Drive download did not produce a file.")
        return None
    if not _validate_dataset_path(DRIVE_CSV_PATH):
        st.warning("Downloaded file failed validation (expected ~284,807 rows and required columns).")
        try:
            DRIVE_CSV_PATH.unlink()
        except OSError:
            pass
        return None
    return str(DRIVE_CSV_PATH)


def validate_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    if data.empty:
        raise ValueError("The dataset has no transaction rows.")
    if data.columns.duplicated().any():
        raise ValueError("The dataset contains duplicate column names.")
    if TARGET not in data.columns:
        raise ValueError(f"A labeled training dataset must include a '{TARGET}' column.")

    target = pd.to_numeric(data[TARGET], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("The 'Class' column must contain only 0 (normal) and 1 (fraud).")
    if target.nunique() != 2 or target.value_counts().min() < 10:
        raise ValueError("Training requires at least ten examples of each class for stratified calibration and SMOTE.")

    features = [column for column in data.columns if column != TARGET]
    if not features:
        raise ValueError("The dataset must include at least one feature column besides Class.")
    x_data = data.loc[:, features].apply(pd.to_numeric, errors="coerce")
    invalid = [column for column in features if data[column].notna().any() and x_data[column].notna().sum() == 0]
    if invalid:
        raise ValueError(f"These feature columns are not numeric: {', '.join(invalid[:8])}.")
    x_data = x_data.replace([np.inf, -np.inf], np.nan)
    if x_data.isna().all(axis=0).any():
        empty_columns = x_data.columns[x_data.isna().all(axis=0)].tolist()
        raise ValueError(f"These feature columns contain no numeric values: {', '.join(empty_columns[:8])}.")
    return x_data, target.astype("int8"), features


def dataset_fingerprint(data: pd.DataFrame) -> str:
    columns = ",".join(str(column) for column in data.columns.tolist())
    shape = f"{data.shape[0]}x{data.shape[1]}"
    return hashlib.sha256(f"{columns}|{shape}".encode("utf-8")).hexdigest()[:16]


def sanitize_model_key(model_name: str, sampler_name: str) -> str:
    safe = f"{model_name}_{sampler_name}".lower()
    safe = safe.replace(" ", "_").replace("&", "and").replace("/", "_")
    return "".join(char for char in safe if char.isalnum() or char == "_")


def save_trained_models(models, results, features, data) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fingerprint = dataset_fingerprint(data)
    manifest = {
        "fingerprint": fingerprint,
        "dataset_columns": data.columns.tolist(),
        "features": features,
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "configurations": {},
    }
    for key, model in models.items():
        model_name, sampler_name = key.split(" | ", 1)
        file_name = f"{sanitize_model_key(model_name, sampler_name)}.joblib"
        file_path = MODEL_DIR / file_name
        joblib.dump(model, file_path)
        configuration_metrics = {
            name: value
            for name, value in results[key].items()
            if name not in ("y_test", "probabilities")
        }
        if "confusion_matrix" in results[key]:
            configuration_metrics["confusion_matrix"] = results[key]["confusion_matrix"].tolist()
        if "selected_metrics" in results[key] and isinstance(results[key]["selected_metrics"], dict):
            sel = dict(results[key]["selected_metrics"])
            if "confusion_matrix" in sel and hasattr(sel["confusion_matrix"], "tolist"):
                sel["confusion_matrix"] = sel["confusion_matrix"].tolist()
            configuration_metrics["selected_metrics"] = sel
        if "threshold_selections" in results[key]:
            selections = []
            for s in results[key]["threshold_selections"]:
                s_copy = dict(s)
                selections.append(s_copy)
            configuration_metrics["threshold_selections"] = selections
        manifest["configurations"][key] = {
            "model": model_name,
            "sampler": sampler_name,
            "file": file_name,
            "metrics": configuration_metrics,
        }
    with open(MANIFEST_FILE, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def load_saved_models(data) -> tuple[dict, dict]:
    if not MANIFEST_FILE.exists():
        return {}, {}
    try:
        with open(MANIFEST_FILE, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        st.warning(f"Saved model manifest could not be read: {error}")
        return {}, {}

    if manifest.get("fingerprint") != dataset_fingerprint(data):
        return {}, {}
    saved_features = manifest.get("features", [])
    current_features = [column for column in data.columns if column != TARGET]
    if saved_features != current_features:
        return {}, {}

    models: dict[str, CalibratedClassifierCV] = {}
    results: dict[str, dict[str, Any]] = {}
    for key, info in manifest.get("configurations", {}).items():
        file_path = MODEL_DIR / info.get("file", "")
        try:
            model = joblib.load(file_path)
            models[key] = model
            metrics = dict(info.get("metrics", {}))
            if "confusion_matrix" in metrics:
                metrics["confusion_matrix"] = np.asarray(metrics["confusion_matrix"], dtype=int)
            metrics["classification_report"] = metrics.get("classification_report", {})
            results[key] = metrics
        except (OSError, ValueError, Exception) as error:
            st.warning(f"Saved model '{key}' could not be loaded: {error}")
    return models, results


def load_demo_models() -> tuple[dict, dict, list[str]]:
    """Load saved models from the manifest without requiring a dataset (demo mode)."""
    if not MANIFEST_FILE.exists():
        return {}, {}, []
    try:
        with open(MANIFEST_FILE, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}, {}, []

    models: dict[str, CalibratedClassifierCV] = {}
    results: dict[str, dict[str, Any]] = {}
    for key, info in manifest.get("configurations", {}).items():
        file_path = MODEL_DIR / info.get("file", "")
        if not file_path.exists():
            continue
        try:
            model = joblib.load(file_path)
            models[key] = model
            metrics = dict(info.get("metrics", {}))
            if "confusion_matrix" in metrics:
                metrics["confusion_matrix"] = np.asarray(metrics["confusion_matrix"], dtype=int)
            metrics["classification_report"] = metrics.get("classification_report", {})
            results[key] = metrics
        except (OSError, ValueError, Exception):
            continue

    features = manifest.get("features", [])
    if not models:
        return {}, {}, []
    return models, results, features


def load_holdout_predictions() -> dict[str, Any]:
    """Load pre-computed holdout test labels and model probabilities from NPZ file."""
    npz_path = Path(__file__).resolve().parent / "holdout_predictions.npz"
    if not npz_path.exists():
        return {}
    try:
        data = np.load(npz_path)
        y_test = data["y_test"]
        # Map NPZ keys back to model configuration keys
        key_map = {
            "logistic_regression_random_under-sampling": "Logistic regression | Random under-sampling",
            "logistic_regression_smote_over-sampling": "Logistic regression | SMOTE over-sampling",
            "random_forest_random_under-sampling": "Random forest | Random under-sampling",
            "random_forest_smote_over-sampling": "Random forest | SMOTE over-sampling",
        }
        probabilities = {}
        for npz_key, model_key in key_map.items():
            if npz_key in data:
                probabilities[model_key] = data[npz_key]
        return {"y_test": y_test, "probabilities": probabilities}
    except (OSError, KeyError, ValueError):
        return {}


def build_pipeline(model_name: str, sampler_name: str) -> ImbalancedPipeline:
    if model_name == "Logistic regression":
        classifier = LogisticRegression(max_iter=2000, class_weight=None, random_state=RANDOM_STATE)
        preprocessing: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    elif model_name == "Random forest":
        classifier = RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        preprocessing = [("imputer", SimpleImputer(strategy="median"))]
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    if sampler_name == "Random under-sampling":
        sampler = RandomUnderSampler(random_state=RANDOM_STATE)
    elif sampler_name == "SMOTE over-sampling":
        sampler = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    else:
        raise ValueError(f"Unsupported resampling technique: {sampler_name}")

    return ImbalancedPipeline(
        preprocessing + [("sampler", sampler), ("classifier", classifier)]
    )


def train_and_evaluate(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_name: str,
    sampler_name: str,
) -> tuple[CalibratedClassifierCV, dict[str, Any]]:
    base_pipeline = build_pipeline(model_name, sampler_name)
    x_fit, x_calibration, y_fit, y_calibration = train_test_split(
        x_train,
        y_train,
        test_size=0.25,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )
    base_pipeline.fit(x_fit, y_fit)
    model = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_pipeline),
        method="sigmoid",
    )
    model.fit(x_calibration, y_calibration)
    probabilities = model.predict_proba(x_test)[:, 1]

    # Baseline evaluation at 0.50 threshold
    baseline_predictions = (probabilities >= 0.5).astype("int8")
    baseline_metrics = {
        "Model": model_name,
        "Resampling": sampler_name,
        "Precision": precision_score(y_test, baseline_predictions, zero_division=0),
        "Recall": recall_score(y_test, baseline_predictions, zero_division=0),
        "F1-score": f1_score(y_test, baseline_predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(y_test, probabilities),
        "confusion_matrix": confusion_matrix(y_test, baseline_predictions, labels=[0, 1]),
        "classification_report": classification_report(
            y_test,
            baseline_predictions,
            labels=[0, 1],
            target_names=["Normal", "Fraud"],
            output_dict=True,
            zero_division=0,
        ),
        "y_test": y_test.to_numpy(),
        "probabilities": probabilities,
        "threshold": 0.50,
    }

    # Threshold selection via out-of-fold predictions on training data
    # This does NOT use the final test set labels
    oof_probabilities, oof_labels = generate_oof_probabilities(x_train, y_train, model_name, sampler_name)
    threshold_selections = []
    for max_fpr in FPR_CONSTRAINTS:
        sel = select_threshold_at_fpr_constraint(oof_labels, oof_probabilities, max_fpr)
        threshold_selections.append(sel)

    # Default selected threshold: use the tightest constraint that still achieves recall >= 0.5
    # If none achieves recall >= 0.5, use the most permissive constraint
    selected_threshold = None
    selected_selection = None
    for sel in threshold_selections:
        if sel["recall"] >= 0.5:
            selected_threshold = sel["threshold"]
            selected_selection = sel
            break
    if selected_threshold is None:
        selected_threshold = threshold_selections[-1]["threshold"]
        selected_selection = threshold_selections[-1]

    # Evaluate selected threshold on the untouched test set
    selected_predictions = (probabilities >= selected_threshold).astype("int8")
    selected_metrics = {
        "threshold": selected_threshold,
        "precision": precision_score(y_test, selected_predictions, zero_division=0),
        "recall": recall_score(y_test, selected_predictions, zero_division=0),
        "f1": f1_score(y_test, selected_predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, selected_predictions, labels=[0, 1]),
        "threshold_selections": threshold_selections,
        "selected_selection": selected_selection,
    }

    baseline_metrics["threshold_selections"] = threshold_selections
    baseline_metrics["selected_threshold"] = selected_threshold
    baseline_metrics["selected_metrics"] = selected_metrics

    return model, baseline_metrics


def compute_threshold_curve(y_test, probabilities, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
    precision_values, recall_values, f1_values = [], [], []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype("int8")
        precision_values.append(precision_score(y_test, predictions, zero_division=0))
        recall_values.append(recall_score(y_test, predictions, zero_division=0))
        f1_values.append(f1_score(y_test, predictions, zero_division=0))
    return thresholds, precision_values, recall_values, f1_values


def select_threshold_at_fpr_constraint(y_true, probabilities, max_fpr):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    normal_mask = y_true == 0
    n_normal = int(normal_mask.sum())
    n_fraud = int((y_true == 1).sum())
    max_fp = int(np.floor(max_fpr * n_normal))
    if max_fp < 0:
        max_fp = 0
    # Sort by probability descending; threshold = probability at the (max_fp)-th highest normal prob
    normal_probs = np.sort(probabilities[normal_mask])[::-1]
    if max_fp >= len(normal_probs):
        threshold = float(np.min(probabilities)) - 1e-12
    elif max_fp == 0:
        threshold = float(np.nextafter(normal_probs[0], np.inf))
    else:
        threshold = float(normal_probs[max_fp - 1])
        # Move threshold slightly above the max_fp-th normal probability
        # so that exactly max_fp normals are at or above threshold
        threshold = float(np.nextafter(normal_probs[max_fp - 1], np.inf))
    predictions = (probabilities >= threshold).astype("int8")
    tp = int(np.sum((predictions == 1) & (y_true == 1)))
    fp = int(np.sum((predictions == 1) & (y_true == 0)))
    fn = int(np.sum((predictions == 0) & (y_true == 1)))
    tn = int(np.sum((predictions == 0) & (y_true == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    actual_fpr = fp / n_normal if n_normal > 0 else 0.0
    return {
        "threshold": threshold,
        "max_fpr": max_fpr,
        "max_fpr_label": f"{max_fpr * 100:.3f}%".rstrip("0").rstrip(".") + "%" if max_fpr < 0.01 else f"{max_fpr * 100:.2f}%".rstrip("0").rstrip(".") + "%",
        "max_fp": max_fp,
        "actual_fpr": actual_fpr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def generate_oof_probabilities(x_train, y_train, model_name, sampler_name, n_splits=5):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof_probabilities = np.zeros(len(x_train))
    oof_labels = np.asarray(y_train)
    for train_idx, val_idx in cv.split(x_train, y_train):
        x_fold_train = x_train.iloc[train_idx]
        x_fold_val = x_train.iloc[val_idx]
        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]
        # Split fold training into fit (75%) and calibration (25%)
        x_fit, x_cal, y_fit, y_cal = train_test_split(
            x_fold_train, y_fold_train, test_size=0.25, stratify=y_fold_train, random_state=RANDOM_STATE,
        )
        fold_pipeline = build_pipeline(model_name, sampler_name)
        fold_pipeline.fit(x_fit, y_fit)
        fold_model = CalibratedClassifierCV(
            estimator=FrozenEstimator(fold_pipeline), method="sigmoid",
        )
        fold_model.fit(x_cal, y_cal)
        oof_probabilities[val_idx] = fold_model.predict_proba(x_fold_val)[:, 1]
    return oof_probabilities, oof_labels


def run_threshold_selection(x_train, y_train, model_name, sampler_name, fpr_constraints=FPR_CONSTRAINTS):
    oof_probabilities, oof_labels = generate_oof_probabilities(x_train, y_train, model_name, sampler_name)
    results = []
    for max_fpr in fpr_constraints:
        selection = select_threshold_at_fpr_constraint(oof_labels, oof_probabilities, max_fpr)
        results.append(selection)
    return results, oof_probabilities, oof_labels


def make_threshold_constraint_table(selections):
    rows = []
    for s in selections:
        rows.append({
            "FPR constraint": f"{s['max_fpr'] * 100:.2f}%".rstrip("0").rstrip(".") + "%",
            "Selected threshold": s["threshold"],
            "Recall": s["recall"],
            "Precision": s["precision"],
            "F1": s["f1"],
            "FPR (actual)": s["actual_fpr"],
            "TP": s["tp"],
            "FP": s["fp"],
            "FN": s["fn"],
            "TN": s["tn"],
        })
    return pd.DataFrame(rows)


def make_threshold_figure(thresholds, precision_values, recall_values, f1_values, selected_threshold):
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=thresholds, y=precision_values, mode="lines", name="Precision", line={"color": "#53a8ff", "width": 2}))
    figure.add_trace(go.Scatter(x=thresholds, y=recall_values, mode="lines", name="Recall", line={"color": "#ff6b6b", "width": 2}))
    figure.add_trace(go.Scatter(x=thresholds, y=f1_values, mode="lines", name="F1-score", line={"color": "#39c6b4", "width": 2}))
    figure.add_vline(x=DEFAULT_THRESHOLD, line={"dash": "dash", "color": "#f2c46d", "width": 2}, annotation_text="Default (0.50)", annotation_position="top left")
    figure.add_vline(x=selected_threshold, line={"dash": "dot", "color": "#ffffff", "width": 2}, annotation_text=f"Selected ({selected_threshold:.2f})", annotation_position="top right")
    legend_settings = {**CHART_LAYOUT.get("legend", {}), "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    figure.update_layout(
        **{k: v for k, v in CHART_LAYOUT.items() if k != "legend"},
        height=360,
        xaxis_title="Fraud decision threshold",
        yaxis_title="Score",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1],
        legend=legend_settings,
    )
    return figure


def business_impact_from_matrix(matrix):
    true_negative, false_positive, false_negative, true_positive = [int(value) for value in matrix.ravel()]
    return {
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
    }


def cross_validate_configuration(x_train, y_train, model_name, sampler_name, n_splits=3):
    base_pipeline = build_pipeline(model_name, sampler_name)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }
    scores = cross_validate(base_pipeline, x_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    return {name: values for name, values in scores.items() if name.startswith("test_")}


def format_cv_summary(cv_scores):
    rows = []
    for metric_name, values in cv_scores.items():
        clean_name = metric_name.replace("test_", "").replace("_", " ").title()
        rows.append(
            {
                "Metric": clean_name,
                "Mean": float(np.mean(values)),
                "Std": float(np.std(values)),
                "Min": float(np.min(values)),
                "Max": float(np.max(values)),
            }
        )
    return pd.DataFrame(rows)


def render_business_impact(result):
    matrix = result["confusion_matrix"]
    impact = business_impact_from_matrix(matrix)
    total = impact["true_negative"] + impact["false_positive"] + impact["false_negative"] + impact["true_positive"]
    st.subheader("Business impact (holdout set)")
    left, right = st.columns(2)
    with left:
        st.metric("True positives (fraud caught)", f"{impact['true_positive']:,}")
        st.metric("False negatives (missed fraud)", f"{impact['false_negative']:,}")
    with right:
        st.metric("True negatives (normal cleared)", f"{impact['true_negative']:,}")
        st.metric("False positives (false alarms)", f"{impact['false_positive']:,}")
    st.caption(
        "A false negative is a fraudulent transaction the model did not flag (missed fraud, operational risk). "
        "A false positive is a legitimate transaction flagged as fraud (false alarm, customer friction and review cost). "
        "These are counts from the holdout set, not estimated financial savings or guaranteed outcomes."
    )


def format_metrics_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for key, result in results.items():
        row = {name: value for name, value in result.items() if name in ("Model", "Resampling")}
        row.update(
            {metric: result[metric] for metric in ("Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC")}
        )
        row["Configuration"] = key
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["PR-AUC", "Recall"], ascending=False)


def make_confusion_figure(matrix: np.ndarray) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Predicted normal", "Predicted fraud"],
            y=["Actual normal", "Actual fraud"],
            colorscale=[[0, "#14263a"], [0.5, "#147c83"], [1, "#39c6b4"]],
            showscale=False,
            text=matrix,
            texttemplate="%{text:,}",
            textfont={"size": 18},
        )
    )
    figure.update_layout(**CHART_LAYOUT, height=330, yaxis={"autorange": "reversed"})
    return figure


def _extract_fitted_estimators(model: CalibratedClassifierCV) -> list[Any]:
    fitted = []
    for calibrated in model.calibrated_classifiers_:
        estimator = getattr(calibrated, "estimator", None)
        if estimator is None:
            estimator = getattr(calibrated, "base_estimator", None)
        if estimator is not None:
            fitted.append(estimator)
    return fitted


def predict_transactions(
    model: CalibratedClassifierCV,
    batch: pd.DataFrame,
    features: list[str],
    threshold: float,
) -> pd.DataFrame:
    if not 0 <= threshold <= 1:
        raise ValueError("The fraud decision threshold must be between 0 and 1.")
    missing_features = [column for column in features if column not in batch.columns]
    if missing_features:
        raise ValueError(f"Missing required feature columns: {', '.join(missing_features[:10])}.")
    if batch.empty:
        raise ValueError("The uploaded scoring file has no transaction rows.")

    x_batch = batch.loc[:, features].apply(pd.to_numeric, errors="coerce")
    invalid = [column for column in features if batch[column].notna().any() and x_batch[column].notna().sum() == 0]
    if invalid:
        raise ValueError(f"These feature columns are not numeric: {', '.join(invalid[:8])}.")
    x_batch = x_batch.replace([np.inf, -np.inf], np.nan)
    if x_batch.isna().all(axis=0).any():
        raise ValueError("At least one required feature has no numeric values in this upload.")

    probabilities = model.predict_proba(x_batch)[:, 1]
    predictions = (probabilities >= threshold).astype("int8")
    output = batch.copy()
    output["Predicted status"] = np.where(predictions == 1, "Fraud", "Normal")
    output["Fraud probability"] = probabilities
    return output


def render_overview(data: pd.DataFrame | None) -> None:
    st.title("Transaction overview", icon=":material/monitoring:")
    if data is None:
        st.info("Demo mode: no dataset loaded. Upload a labeled CSV/ZIP from the sidebar to view transaction-level statistics.")
        return
    st.caption("Portfolio-level view of the labeled transaction file currently in use.")
    fraud_count = int(data[TARGET].sum())
    total = len(data)
    normal_count = total - fraud_count
    with st.container(horizontal=True):
        st.metric("Transactions", f"{total:,}", border=True)
        st.metric("Fraud transactions", f"{fraud_count:,}", border=True)
        st.metric("Normal transactions", f"{normal_count:,}", border=True)
        st.metric("Fraud share", f"{fraud_count / total:.3%}", border=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Transaction amount")
        amount_data = data[["Amount", TARGET]].copy() if "Amount" in data else None
        if amount_data is None:
            st.info("The dataset has no Amount column.")
        else:
            amount_data["Amount (log1p) "] = np.log1p(amount_data["Amount"].clip(lower=0))
            figure = px.histogram(
                amount_data,
                x="Amount (log1p) ",
                color=TARGET,
                nbins=60,
                barmode="overlay",
                color_discrete_map={0: NORMAL_COLOR, 1: FRAUD_COLOR},
                labels={TARGET: "Class", "Amount (log1p) ": "Log(1 + amount)"},
                opacity=0.78,
            )
            figure.update_layout(**CHART_LAYOUT, height=360)
            st.plotly_chart(figure, width="stretch", theme="streamlit", key="overview_amount")

    with right:
        st.subheader("Class imbalance")
        class_counts = pd.DataFrame(
            {"Class": ["Normal", "Fraud"], "Transactions": [normal_count, fraud_count]}
        )
        figure = px.bar(
            class_counts,
            x="Class",
            y="Transactions",
            color="Class",
            color_discrete_map={"Normal": NORMAL_COLOR, "Fraud": FRAUD_COLOR},
            text_auto=",",
        )
        figure.update_layout(**CHART_LAYOUT, height=360, showlegend=False)
        st.plotly_chart(figure, width="stretch", theme="streamlit", key="overview_classes")


def render_analysis(data: pd.DataFrame | None) -> None:
    st.title("Data analysis", icon=":material/query_stats:")
    if data is None:
        st.info("Demo mode: no dataset loaded. Upload a labeled CSV/ZIP from the sidebar to explore data quality and transaction patterns.")
        return
    st.caption("Inspect data quality and compare transaction patterns by observed class.")
    preview, missing, summary, comparison = st.tabs(
        ["Preview", "Missing values", "Statistics", "Class comparison"]
    )
    with preview:
        st.dataframe(data.head(100), hide_index=True, alt="First 100 labeled transactions")
    with missing:
        missing_data = data.isna().sum().rename("Missing values").to_frame()
        st.dataframe(missing_data, alt="Missing value count for each dataset column")
        st.metric("Missing cells", f"{int(missing_data['Missing values'].sum()):,}")
    with summary:
        st.dataframe(data.describe().T, alt="Descriptive statistics for transaction features")
    with comparison:
        if "Amount" in data:
            comparison_data = data.groupby(TARGET)["Amount"].agg(
                Transactions="count", Mean="mean", Median="median", P95=lambda values: values.quantile(0.95)
            )
            st.dataframe(comparison_data, alt="Transaction amount summary split by normal and fraud class")
            amount_figure = px.box(
                data.sample(min(len(data), 30000), random_state=RANDOM_STATE),
                x=TARGET,
                y="Amount",
                color=TARGET,
                color_discrete_map={0: NORMAL_COLOR, 1: FRAUD_COLOR},
                points=False,
                labels={TARGET: "Class", "Amount": "Transaction amount"},
            )
            amount_figure.update_layout(**CHART_LAYOUT, height=350, yaxis_type="log")
            st.plotly_chart(amount_figure, width="stretch", theme="streamlit", key="analysis_amount")
        if "Time" in data:
            timed = data[["Time", TARGET]].copy()
            timed["Elapsed hours"] = (timed["Time"] // 3600).astype("int64")
            by_hour = timed.groupby("Elapsed hours")[TARGET].agg(
                Transactions="count", Fraud="sum"
            ).reset_index()
            by_hour["Fraud rate"] = by_hour["Fraud"] / by_hour["Transactions"]
            time_figure = px.line(
                by_hour,
                x="Elapsed hours",
                y="Fraud rate",
                labels={"Fraud rate": "Fraud rate"},
                markers=True,
            )
            time_figure.update_traces(line_color=ACCENT_COLOR)
            time_figure.update_layout(**CHART_LAYOUT, height=300, yaxis_tickformat=".2%")
            st.plotly_chart(time_figure, width="stretch", theme="streamlit", key="analysis_time")
            st.caption("Time is elapsed seconds from the source dataset's reference point, not a calendar timestamp.")


def render_training(data: pd.DataFrame | None) -> None:
    st.title("Model training & comparison", icon=":material/model_training:")
    st.caption("Models use an untouched, stratified test split. Sampling happens only inside training folds.")
    if data is None:
        st.info("Demo mode: showing saved evaluation results. Upload a dataset to train new models.")
    if data is not None and st.button("Train all four configurations", type="primary", icon=":material/play_arrow:"):
        try:
            x_data, target, features = validate_training_data(data)
            x_train, x_test, y_train, y_test = train_test_split(
                x_data,
                target,
                test_size=0.2,
                stratify=target,
                random_state=RANDOM_STATE,
            )
            jobs = [(model_name, sampler_name) for sampler_name in SAMPLERS for model_name in MODEL_NAMES]
            progress = st.progress(0, text="Preparing stratified train and test sets…")
            next_models: dict[str, CalibratedClassifierCV] = {}
            next_results: dict[str, dict[str, Any]] = {}
            for index, (model_name, sampler_name) in enumerate(jobs, start=1):
                progress.progress(
                    (index - 1) / len(jobs),
                    text=f"Training {model_name} with {sampler_name.lower()} ({index}/{len(jobs)})…",
                )
                model, metrics = train_and_evaluate(
                    x_train, x_test, y_train, y_test, model_name, sampler_name
                )
                key = f"{model_name} | {sampler_name}"
                next_models[key] = model
                next_results[key] = metrics
            progress.progress(1.0, text="All configurations trained and evaluated.")
            st.session_state["trained_models"] = next_models
            st.session_state["training_results"] = next_results
            st.session_state["model_features"] = features
            save_trained_models(next_models, next_results, features, data)
            st.success("Training completed. Evaluation used the original, resampled-never test set. Models saved to the models/ folder.")
        except Exception as error:
            st.error(f"Training did not complete: {error}", icon=":material/error:")

    results = st.session_state.get("training_results")
    if not results:
        st.info("Train the four model and resampling combinations to see holdout results.")
        return

    table = format_metrics_table(results)
    st.subheader("Holdout comparison")
    st.dataframe(
        table,
        hide_index=True,
        alt="Holdout precision, recall, F1, ROC-AUC, and PR-AUC for each model configuration",
        column_config={
            metric: st.column_config.NumberColumn(format="%.4f")
            for metric in ("Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC")
        },
    )
    st.caption("Configurations are ranked by PR-AUC, then fraud recall. Classification metrics use a 0.50 threshold.")
    selected = st.selectbox("Configuration to inspect", table["Configuration"].tolist())
    result = results[selected]
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        st.plotly_chart(
            make_confusion_figure(result["confusion_matrix"]),
            width="stretch",
            theme="streamlit",
            key="training_confusion",
        )
    with right:
        st.subheader("Precision-recall curve")
        y_test_for_pr = result.get("y_test")
        probs_for_pr = result.get("probabilities")
        # In demo mode, use pre-computed holdout predictions
        if y_test_for_pr is None or probs_for_pr is None:
            hp = st.session_state.get("holdout_predictions", {})
            if hp:
                y_test_for_pr = hp.get("y_test")
                probs_for_pr = hp.get("probabilities", {}).get(selected)
        if y_test_for_pr is not None and probs_for_pr is not None:
            precision, recall, _ = precision_recall_curve(y_test_for_pr, probs_for_pr)
            curve_figure = go.Figure(
                go.Scatter(x=recall, y=precision, mode="lines", line={"color": ACCENT_COLOR, "width": 2})
            )
            curve_figure.update_layout(
                **CHART_LAYOUT,
                height=330,
                xaxis_title="Fraud recall",
                yaxis_title="Precision",
                xaxis_range=[0, 1],
                yaxis_range=[0, 1],
            )
            st.plotly_chart(curve_figure, width="stretch", theme="streamlit", key="training_pr")
        else:
            st.info("PR curve requires holdout predictions. Available after training with a dataset.")
    st.subheader("Classification report")
    report = pd.DataFrame(result["classification_report"]).T
    st.dataframe(report, alt="Per-class precision, recall, F1-score, and support for the selected model")

    st.subheader("Threshold optimization")
    st.caption("Precision, recall, and F1-score as the fraud decision threshold varies on the untouched holdout set.")
    y_test_for_tc = result.get("y_test")
    probs_for_tc = result.get("probabilities")
    if y_test_for_tc is None or probs_for_tc is None:
        hp = st.session_state.get("holdout_predictions", {})
        if hp:
            y_test_for_tc = hp.get("y_test")
            probs_for_tc = hp.get("probabilities", {}).get(selected)
    if y_test_for_tc is not None and probs_for_tc is not None:
        thresholds, precision_values, recall_values, f1_values = compute_threshold_curve(
            y_test_for_tc, probs_for_tc
        )
        current_threshold = st.session_state.get("batch_threshold", DEFAULT_THRESHOLD)
        st.plotly_chart(
            make_threshold_figure(thresholds, precision_values, recall_values, f1_values, current_threshold),
            width="stretch",
            theme="streamlit",
            key=f"threshold_curve_{selected}",
        )
        st.caption(
            f"The default threshold is {DEFAULT_THRESHOLD:.2f}. The selected threshold above applies to batch scoring. "
            "Lowering the threshold usually raises recall at the cost of precision; raising it does the opposite."
        )
    else:
        st.info("Threshold curve requires holdout predictions. Available after training with a dataset.")

    # Baseline vs selected threshold comparison
    st.subheader("Baseline vs selected-threshold results")
    st.caption("Baseline uses 0.50 threshold. Selected threshold is chosen via out-of-fold threshold selection on training data (not test set).")
    if "selected_metrics" in result:
        sel = result["selected_metrics"]
        sel_cm = sel["confusion_matrix"]
        baseline_cm = result["confusion_matrix"]
        baseline_tp, baseline_fp, baseline_fn, baseline_tn = np.asarray(baseline_cm)[1, 1], np.asarray(baseline_cm)[0, 1], np.asarray(baseline_cm)[1, 0], np.asarray(baseline_cm)[0, 0]
        sel_tp, sel_fp, sel_fn, sel_tn = np.asarray(sel_cm)[1, 1], np.asarray(sel_cm)[0, 1], np.asarray(sel_cm)[1, 0], np.asarray(sel_cm)[0, 0]
        comparison_data = pd.DataFrame({
            "Metric": ["Threshold", "Precision", "Recall", "F1-score", "TP (fraud caught)", "FP (false alarms)", "FN (missed fraud)", "TN (cleared)"],
            "Baseline (0.50)": [0.50, result["Precision"], result["Recall"], result["F1-score"], baseline_tp, baseline_fp, baseline_fn, baseline_tn],
            f"Selected ({result['selected_threshold']:.4f})": [result["selected_threshold"], sel["precision"], sel["recall"], sel["f1"], sel_tp, sel_fp, sel_fn, sel_tn],
        })
        st.dataframe(comparison_data, hide_index=True, alt="Baseline vs selected threshold comparison")

    # FPR constraint analysis
    if "threshold_selections" in result:
        st.subheader("Business-constrained threshold selection (illustrative FPR limits)")
        st.caption("Thresholds selected via out-of-fold predictions on training data. FPR limits are illustrative, not approved bank risk limits.")
        sel_table = make_threshold_constraint_table(result["threshold_selections"])
        st.dataframe(sel_table, hide_index=True, alt="Threshold selection at various FPR constraints")

    render_business_impact(result)

    st.subheader("Cross-validation (training data only)")
    st.caption("Stratified cross-validation is run on the training partition only. The holdout test set is never used for model selection or tuning.")
    if data is not None:
        run_cv = st.button("Run cross-validation for selected configuration", key=f"cv_{selected}")
        if run_cv:
            model_name, sampler_name = selected.split(" | ", 1)
            try:
                x_data, target, _ = validate_training_data(data)
                x_train_cv, _, y_train_cv, _ = train_test_split(
                    x_data, target, test_size=0.2, stratify=target, random_state=RANDOM_STATE
                )
                with st.spinner("Running stratified cross-validation…"):
                    cv_scores = cross_validate_configuration(x_train_cv, y_train_cv, model_name, sampler_name, n_splits=3)
                cv_table = format_cv_summary(cv_scores)
                st.dataframe(cv_table, hide_index=True, alt="Cross-validation mean and variability for each metric")
                st.caption("Variability (std) shows how stable the metric is across folds. The holdout set remains untouched.")
            except Exception as error:
                st.error(f"Cross-validation did not complete: {error}", icon=":material/error:")
    else:
        st.info("Cross-validation requires a dataset. Available after uploading training data.")


def render_detection(features: list[str]) -> None:
    st.title("Fraud detection", icon=":material/credit_card:")
    st.caption("Score a labeled-schema transaction file with a successfully trained, calibrated model.")
    models = st.session_state.get("trained_models", {})
    if not models:
        st.info("Train and evaluate the models before running batch predictions.")
        return

    chosen = st.selectbox("Scoring model", list(models), key="batch_model")
    threshold = st.slider(
        "Fraud decision threshold",
        min_value=0.01,
        max_value=0.99,
        value=0.50,
        step=0.01,
        help="Lower thresholds flag more transactions and usually increase recall at the cost of precision.",
    )
    st.session_state["batch_threshold"] = threshold
    upload = st.file_uploader("Upload transactions for scoring", type=["csv"], key="batch_upload")
    if upload is None:
        st.caption("The uploaded file must contain the same numeric feature columns used during training.")
        return

    try:
        batch = pd.read_csv(upload, low_memory=False)
        model = models[chosen]
        ordered_features = [column for column in features if column in batch.columns]
        order_matches = ordered_features == features
        if not order_matches:
            st.info(
                "The upload's feature column order differs from the training order. "
                "Columns will be reordered to match training before scoring; predictions are unaffected."
            )
        output = predict_transactions(model, batch, features, threshold)
        flagged = int(output["Predicted status"].eq("Fraud").sum())
        st.metric("Flagged transactions", f"{flagged:,}", f"{flagged / len(output):.2%} of batch")
        st.dataframe(output.head(500), hide_index=True, alt="Batch transactions with predicted status and calibrated fraud probability")
        st.download_button(
            "Download predictions as CSV",
            data=output.to_csv(index=False).encode("utf-8"),
            file_name="fraud_predictions.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.caption(f"Predicted labels use threshold {threshold:.2f}. Fraud probabilities are sigmoid-calibrated on training data.")
        st.info(
            "Predictions are model outputs, not confirmed fraud cases. "
            "Flagged transactions should be reviewed by human analysts or production risk controls before any action is taken."
        )
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        st.error(f"Could not score the uploaded file: {error}")


def render_insights() -> None:
    st.title("Model insights", icon=":material/insights:")
    st.caption("Inspect learned signals with appropriate caution around anonymized features.")
    models = st.session_state.get("trained_models", {})
    if not models:
        st.info("Train the models to inspect feature importance and coefficients.")
        return
    selected = st.selectbox("Model for interpretation", list(models), key="insight_model")
    model = models[selected]
    features = st.session_state["model_features"]
    fitted_estimators = _extract_fitted_estimators(model)
    classifiers = [estimator.named_steps["classifier"] for estimator in fitted_estimators]

    if "Random forest" in selected and classifiers and hasattr(classifiers[0], "feature_importances_"):
        importances = np.mean([item.feature_importances_ for item in classifiers], axis=0)
        importance_data = pd.DataFrame({"Feature": features, "Importance": importances}).nlargest(20, "Importance")
        figure = px.bar(
            importance_data.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            color_discrete_sequence=[NORMAL_COLOR],
        )
        figure.update_layout(**CHART_LAYOUT, height=520)
        st.plotly_chart(figure, width="stretch", theme="streamlit", key="insight_importance")
        st.dataframe(importance_data, hide_index=True, alt="Top random forest features ranked by mean feature importance")
    elif "Logistic regression" in selected and classifiers and hasattr(classifiers[0], "coef_"):
        coefficients = np.mean([item.coef_[0] for item in classifiers], axis=0)
        coefficient_data = pd.DataFrame({"Feature": features, "Coefficient": coefficients})
        coefficient_data["Absolute coefficient"] = coefficient_data["Coefficient"].abs()
        coefficient_data = coefficient_data.nlargest(20, "Absolute coefficient").sort_values("Coefficient")
        figure = px.bar(
            coefficient_data,
            x="Coefficient",
            y="Feature",
            orientation="h",
            color="Coefficient",
            color_continuous_scale=[FRAUD_COLOR, "#68788a", NORMAL_COLOR],
        )
        figure.update_layout(**CHART_LAYOUT, height=520, coloraxis_showscale=False)
        st.plotly_chart(figure, width="stretch", theme="streamlit", key="insight_coefficients")
        st.dataframe(coefficient_data.drop(columns="Absolute coefficient"), hide_index=True, alt="Largest logistic regression coefficients by absolute magnitude")

    st.warning(
        "V1–V28 are anonymized PCA-derived features in the commonly used source dataset. Their importance or coefficients show predictive association, not an interpretable real-world cause. "
        "Time and Amount are not anonymized the same way. These models are analytical aids, not a substitute for human review or production risk controls."
    )

    st.divider()
    st.subheader("Risk Management & Decision Strategy")
    st.caption("Illustrative banking risk management framework. Not an approved bank policy.")

    models = st.session_state.get("trained_models", {})
    results = st.session_state.get("training_results", {})
    if not models or not results:
        st.info("Train the models to view the risk management dashboard.")
        return

    # A. Fraud Risk Monitoring KPIs
    st.subheader("A. Fraud Risk Monitoring")
    selected = st.selectbox("Configuration for risk review", list(models), key="risk_model")
    result = results.get(selected, {})
    if not result:
        return

    selected_threshold = result.get("selected_threshold", DEFAULT_THRESHOLD)
    selected_metrics = result.get("selected_metrics", {})
    sel_cm = selected_metrics.get("confusion_matrix", result.get("confusion_matrix"))
    if sel_cm is None:
        return
    tn, fp, fn, tp = [int(v) for v in np.asarray(sel_cm).ravel()]
    total = tn + fp + fn + tp
    fraud_total = tp + fn
    normal_total = tn + fp
    recall = tp / fraud_total if fraud_total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / normal_total if normal_total > 0 else 0.0
    fnr = fn / fraud_total if fraud_total > 0 else 0.0

    kpi_cols = st.columns(5)
    with kpi_cols[0]:
        st.metric("Recall (Fraud Detection Rate)", f"{recall:.2%}", help="Share of actual fraud transactions the model flags.")
    with kpi_cols[1]:
        st.metric("False Positive Rate (FPR)", f"{fpr:.4%}", help="Share of legitimate transactions incorrectly flagged.")
    with kpi_cols[2]:
        st.metric("Precision (Alert Reliability)", f"{precision:.2%}", help="Share of flagged transactions that are actually fraud.")
    with kpi_cols[3]:
        st.metric("False Negatives (Missed Fraud)", f"{fn:,}", help="Fraudulent transactions the model did not flag.")
    with kpi_cols[4]:
        st.metric("False Positives (False Alerts)", f"{fp:,}", help="Legitimate transactions incorrectly flagged as fraud.")

    # B. Operational Impact
    st.subheader("B. Operational Impact")
    op_cols = st.columns(3)
    with op_cols[0]:
        st.metric("Fraudulent transactions detected", f"{tp:,}")
    with op_cols[1]:
        st.metric("Fraudulent transactions missed", f"{fn:,}")
    with op_cols[2]:
        st.metric("Legitimate transactions flagged", f"{fp:,}")
    st.caption(
        "False positives create customer friction (card blocks, declined transactions) and increase manual review workload. "
        "False negatives represent undetected fraud with potential financial loss. "
        "These are counts from the holdout set. No monetary savings or losses are estimated."
    )

    # C. Risk Decision Framework (illustrative)
    st.subheader("C. Risk Decision Framework (Illustrative — Not Approved Bank Policy)")
    framework_df = pd.DataFrame({
        "Risk Tier": ["Low Risk", "Medium Risk", "High Risk"],
        "Fraud Probability": ["< 0.30", "0.30 – 0.70", "> 0.70"],
        "Action": ["Approve transaction", "Additional verification / Manual review", "Decline / Block transaction"],
        "Rationale": [
            "Below alert threshold; low fraud likelihood.",
            "Borderline; requires human analyst review or step-up authentication.",
            "Above alert threshold; high fraud likelihood; immediate block.",
        ],
    })
    st.dataframe(framework_df, hide_index=True, alt="Illustrative risk decision framework")
    st.caption(
        "This is an illustrative decision framework, not an approved bank policy. "
        "Actual risk tiers, probability cutoffs, and actions require bank risk appetite approval and production validation."
    )

    # D. Model Comparison at selected thresholds
    st.subheader("D. Model Comparison (Selected Thresholds vs Baseline 0.50)")
    comp_rows = []
    for key, res in results.items():
        sel = res.get("selected_metrics", {})
        sel_cm = sel.get("confusion_matrix", res.get("confusion_matrix"))
        if sel_cm is None:
            continue
        sel_tn, sel_fp, sel_fn, sel_tp = [int(v) for v in np.asarray(sel_cm).ravel()]
        baseline_cm = res.get("confusion_matrix")
        if baseline_cm is None:
            base_tp, base_fp, base_fn = "—", "—", "—"
        else:
            _bc = np.asarray(baseline_cm)
            base_tp, base_fp, base_fn = _bc[1, 1], _bc[0, 1], _bc[1, 0]
        comp_rows.append({
            "Configuration": key,
            "Baseline TP (0.50)": base_tp,
            "Baseline FP (0.50)": base_fp,
            "Baseline FN (0.50)": base_fn,
            "Selected Threshold": res.get("selected_threshold", DEFAULT_THRESHOLD),
            "Selected TP": sel_tp,
            "Selected FP": sel_fp,
            "Selected FN": sel_fn,
            "Selected Recall": sel.get("recall", "—"),
            "Selected Precision": sel.get("precision", "—"),
            "Selected F1": sel.get("f1", "—"),
            "ROC-AUC": res.get("ROC-AUC", "—"),
            "PR-AUC": res.get("PR-AUC", "—"),
        })
    if comp_rows:
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, hide_index=True, alt="Model comparison at selected thresholds")

    # E. Governance and Limitations
    st.subheader("E. Governance and Limitations")
    st.markdown("""
- **Risk appetite:** Acceptable FPR limits and thresholds require formal bank risk appetite approval. The FPR constraints shown (0.01%, 0.025%, 0.05%, 0.10%) are illustrative, not approved limits.
- **Threshold monitoring:** Thresholds must be monitored for drift and re-reviewed periodically (e.g., quarterly or after significant data shifts).
- **Anonymized data:** V1–V28 are PCA-derived anonymized features. The dataset contains no real customer, merchant, device, or location details. Models cannot be interpreted in terms of real-world transaction attributes.
- **Prototype status:** This is a prototype analytical tool, not a production-certified banking fraud system. It lacks production-grade monitoring, audit logging, model governance, and regulatory compliance features.
- **No financial claims:** No monetary savings or losses are estimated. All metrics are counts and rates from the holdout set.
""")


st.sidebar.title("Credit operations")
st.sidebar.caption("Fraud risk workspace")
local_dataset = find_local_dataset()
if local_dataset is None:
    drive_path = download_drive_dataset()
    if drive_path is not None:
        local_dataset = Path(drive_path)
        st.sidebar.caption("Source: Google Drive (creditcard.csv)")
    else:
        st.sidebar.caption("Google Drive dataset unavailable; demo mode will be used.")
if local_dataset is not None:
    try:
        dataset = _load_local_csv(
            str(local_dataset), local_dataset.stat().st_mtime_ns, local_dataset.stat().st_size
        )
        st.sidebar.caption(f"Source: {local_dataset.name}")
    except (OSError, ValueError, zipfile.BadZipFile, pd.errors.ParserError) as error:
        st.sidebar.error(f"Could not load the local dataset: {error}")
        dataset = None
else:
    dataset = None

if dataset is None:
    training_upload = st.sidebar.file_uploader(
        "Upload labeled training data", type=["csv", "zip"], key="training_upload"
    )
    if training_upload is not None:
        try:
            dataset = _load_uploaded_csv(training_upload.getvalue(), training_upload.name)
            st.sidebar.caption(f"Source: {training_upload.name}")
        except (OSError, ValueError, zipfile.BadZipFile, pd.errors.ParserError) as error:
            st.sidebar.error(f"Could not read uploaded data: {error}")

if dataset is None:
    demo_models, demo_results, demo_features = load_demo_models()
    if demo_models:
        st.session_state["trained_models"] = demo_models
        st.session_state["training_results"] = demo_results
        st.session_state["model_features"] = demo_features
        hp = load_holdout_predictions()
        if hp:
            st.session_state["holdout_predictions"] = hp
        st.sidebar.caption("Demo mode: using saved models. Upload a dataset to train your own.")
    else:
        st.title("Credit card fraud risk", icon="<rfl:parameter name="material/account_balance:")
        st.info("Add creditcard.csv beside app.py or upload a labeled CSV/ZIP from the sidebar to begin.")
        st.stop()
else:
    try:
        _, validated_target, _ = validate_training_data(dataset)
        dataset = dataset.copy()
        dataset[TARGET] = validated_target
    except ValueError as error:
        st.error(f"The training dataset is not valid: {error}", icon=":material/error:")
        st.stop()

    saved_models, saved_results = load_saved_models(dataset)
    if saved_models and not st.session_state.get("trained_models"):
        st.session_state["trained_models"] = saved_models
        st.session_state["training_results"] = saved_results
        _, _, saved_features = validate_training_data(dataset)
        st.session_state["model_features"] = saved_features
        st.sidebar.caption(f"Loaded {len(saved_models)} saved model configuration(s).")

# Always make pre-computed holdout predictions available when present
if "holdout_predictions" not in st.session_state:
    hp = load_holdout_predictions()
    if hp:
        st.session_state["holdout_predictions"] = hp

page = st.sidebar.radio(
    "Workspace section",
    ["Overview", "Data analysis", "Model training & comparison", "Fraud detection", "Model insights"],
    label_visibility="visible",
)

if page == "Overview":
    render_overview(dataset)
elif page == "Data analysis":
    render_analysis(dataset)
elif page == "Model training & comparison":
    render_training(dataset)
elif page == "Fraud detection":
    feature_columns = st.session_state.get("model_features", [])
    if not feature_columns and dataset is not None:
        _, _, feature_columns = validate_training_data(dataset)
    render_detection(feature_columns)
else:
    render_insights()