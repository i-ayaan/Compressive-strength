"""
Train the stacking ensemble silently and export thesis-quality figures.

Run: python generate_report_graphs.py
Optional: set CONCRETE_DATA_PATH to your CSV/XLS path.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.impute import KNNImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
]
TARGET_COLUMN = "strength"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
MODEL_BUNDLE_NAME = "stacking_concrete.joblib"
MODEL_REPORT_NAME = "stacking_concrete.report.json"

# Official UCI attribute order (8 inputs + target). Internal column ids match loaders/UI.
UCI_ATTRIBUTE_SPECS: list[tuple[str, str, str]] = [
    ("Cement (component 1)", "kg in a m³ mixture (input)", "cement"),
    ("Blast Furnace Slag (component 2)", "kg in a m³ mixture (input)", "slag"),
    ("Fly Ash (component 3)", "kg in a m³ mixture (input)", "fly_ash"),
    ("Water (component 4)", "kg in a m³ mixture (input)", "water"),
    ("Superplasticizer (component 5)", "kg in a m³ mixture (input)", "superplasticizer"),
    ("Coarse Aggregate (component 6)", "kg in a m³ mixture (input)", "coarse_aggregate"),
    ("Fine Aggregate (component 7)", "kg in a m³ mixture (input)", "fine_aggregate"),
    ("Age", "days, typ. 1–365 (input)", "age"),
    ("Concrete compressive strength", "MPa (output)", "strength"),
]

UCI_DATASET_ABSTRACT = (
    "Concrete compressive strength is a highly nonlinear function of age and mix ingredients "
    "(cement, blast furnace slag, fly ash, water, superplasticizer, coarse and fine aggregate). "
    "Laboratory-measured strength (MPa) for each mixture at a given age; data are raw (unscaled)."
)

UCI_DATA_DONOR = (
    "Prof. I-Cheng Yeh, Department of Information Management, Chung-Hua University, "
    "Hsin Chu, Taiwan 30067, R.O.C. (donated August 3, 2007)."
)

UCI_REQUIRED_CITATION = (
    'I-Cheng Yeh, "Modeling of strength of high performance concrete using artificial neural '
    'networks," Cement and Concrete Research, Vol. 28, No. 12, pp. 1797-1808 (1998).'
)

UCI_REUSE_NOTICE = (
    "Reuse of this database is unlimited with retention of the copyright notice for Prof. I-Cheng Yeh "
    "and the primary publication cited above (per UCI / donor terms)."
)


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def model_bundle_search_paths() -> list[Path]:
    """Flat repo root first (easy copy/upload), then legacy models/ folder."""
    r = _project_root()
    return [
        r / MODEL_BUNDLE_NAME,
        r / "models" / MODEL_BUNDLE_NAME,
    ]


def model_bundle_save_path() -> Path:
    """Write next to app scripts by default so a single folder copy includes the bundle."""
    return _project_root() / MODEL_BUNDLE_NAME


def model_report_path_next_to(bundle_path: Path) -> Path:
    return bundle_path.with_name(MODEL_REPORT_NAME)


def _try_load_openml_concrete() -> pd.DataFrame | None:
    """Last resort: same 1030×9 UCI concrete set mirrored on OpenML (column order preserved)."""
    try:
        from sklearn.datasets import fetch_openml
    except ImportError:
        return None
    for kwargs in (
        {"name": "Concrete_Compressive_Strength", "version": 1},
        {"data_id": 405},
    ):
        try:
            bunch = fetch_openml(as_frame=True, parser="auto", **kwargs)
        except Exception:
            continue
        df = bunch.frame.copy()
        if df.shape[1] != 9:
            continue
        df.columns = list(FEATURE_COLUMNS) + [TARGET_COLUMN]
        for c in FEATURE_COLUMNS + [TARGET_COLUMN]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        out = df.dropna(subset=[TARGET_COLUMN])
        if len(out) >= 500:
            return out
    return None


def candidate_data_paths() -> list[Path]:
    root = _project_root()
    env = os.environ.get("CONCRETE_DATA_PATH")
    paths: list[Path] = []
    if env:
        paths.append(Path(env))
    paths.extend(
        [
            # Flat layout (copy everything into one folder)
            root / "concrete.csv",
            root / "Concrete_Data.xls",
            root / "Concrete_Compressive_Strength.csv",
            # Nested layout (optional)
            root / "data" / "concrete.csv",
            root / "data" / "Concrete_Data.xls",
            root / "data" / "Concrete_Compressive_Strength.csv",
        ]
    )
    return paths


def _normalize_column_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns and types (for CSV uploads in the Streamlit app)."""
    df = _rename_to_canonical(df)
    for c in FEATURE_COLUMNS + [TARGET_COLUMN]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=[TARGET_COLUMN])


def _rename_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    if df.shape[1] != 9:
        raise ValueError(f"Expected 9 columns (8 features + target), got {df.shape[1]}.")

    mapping: dict[str, str] = {}
    for col in df.columns:
        n = _normalize_column_name(col)
        if "strength" in n or "compressive" in n:
            mapping[col] = TARGET_COLUMN
        elif "age" == n or n.startswith("age "):
            mapping[col] = "age"
        elif "cement" in n and "slag" not in n:
            mapping[col] = "cement"
        elif "slag" in n:
            mapping[col] = "slag"
        elif "fly" in n and "ash" in n:
            mapping[col] = "fly_ash"
        elif "water" in n:
            mapping[col] = "water"
        elif "superplasticizer" in n or "plasticizer" in n:
            mapping[col] = "superplasticizer"
        elif "coarse" in n:
            mapping[col] = "coarse_aggregate"
        elif "fine" in n:
            mapping[col] = "fine_aggregate"
        else:
            mapping[col] = n

    out = df.rename(columns=mapping)
    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    if set(out.columns) != expected:
        by_position = dict(zip(df.columns, FEATURE_COLUMNS + [TARGET_COLUMN]))
        out = df.rename(columns=by_position)
    return out


def load_concrete_dataset(explicit_path: str | Path | None = None) -> pd.DataFrame:
    paths = [Path(explicit_path)] if explicit_path else candidate_data_paths()
    last_err: Exception | None = None
    for p in paths:
        if not p.exists():
            continue
        try:
            if p.suffix.lower() == ".xls":
                df = pd.read_excel(p, engine="xlrd")
            elif p.suffix.lower() == ".xlsx":
                df = pd.read_excel(p, engine="openpyxl")
            else:
                df = pd.read_csv(p)
            df = prepare_dataframe(df)
            return df
        except Exception as e:
            last_err = e
            continue
    openml_df = _try_load_openml_concrete()
    if openml_df is not None:
        return openml_df

    hint = "\n".join(f"  - {p}" for p in candidate_data_paths())
    msg = (
        "Could not load the concrete dataset. Put **`concrete.csv`** or **`Concrete_Data.xls`** "
        "in the project folder (or under **`data/`**), or set **CONCRETE_DATA_PATH**.\nTried:\n" + hint
    )
    if last_err:
        raise FileNotFoundError(msg) from last_err
    raise FileNotFoundError(msg)


def _stacking_base_estimators() -> list[tuple[str, object]]:
    """
    Strong tabular regression ensemble for ~1k rows / 8 numeric features.

    - HistGradientBoosting: sklearn's histogram boosting (usually beats classic GBR).
    - XGBoost: industry-standard boosted trees on tabular data (optional fallback below).
    - RandomForest + ExtraTrees: decorrelated bagging / random splits vs axis-aligned GB residuals.
    """
    hgb = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.06,
        max_depth=8,
        min_samples_leaf=8,
        l2_regularization=0.5,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=42,
    )
    rf = RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    et = ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    boosters: list[tuple[str, object]] = [("hgb", hgb)]
    try:
        from xgboost import XGBRegressor

        boosters.append(
            (
                "xgb",
                XGBRegressor(
                    n_estimators=600,
                    max_depth=4,
                    learning_rate=0.04,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_alpha=0.05,
                    reg_lambda=1.0,
                    random_state=42,
                    n_jobs=-1,
                    tree_method="hist",
                ),
            )
        )
    except ImportError:
        boosters.append(
            (
                "gbr",
                GradientBoostingRegressor(
                    n_estimators=400,
                    learning_rate=0.05,
                    max_depth=4,
                    min_samples_leaf=5,
                    subsample=0.85,
                    random_state=42,
                ),
            )
        )
    boosters.extend([("rf", rf), ("et", et)])
    return boosters


def build_model_pipeline() -> Pipeline:
    meta = RidgeCV(alphas=np.logspace(-5, 5, 45), fit_intercept=True)
    stacking = StackingRegressor(
        estimators=_stacking_base_estimators(),
        final_estimator=meta,
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )
    return Pipeline(
        steps=[
            ("imputer", KNNImputer(n_neighbors=5)),
            ("scaler", StandardScaler()),
            ("model", stacking),
        ]
    )


def evaluate_pipeline(pipe: Pipeline, X, y) -> dict[str, float]:
    y_pred = pipe.predict(X)
    return {
        "r2": float(r2_score(y, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
        "mae": float(mean_absolute_error(y, y_pred)),
    }


def permutation_feature_importance(pipe: Pipeline, X, y, random_state: int = 42) -> pd.Series:
    result = permutation_importance(
        pipe,
        X,
        y,
        n_repeats=10,
        random_state=random_state,
        scoring="r2",
        n_jobs=-1,
    )
    return pd.Series(result.importances_mean, index=FEATURE_COLUMNS).sort_values(ascending=False)


def dataset_content_signature(df: pd.DataFrame) -> str:
    """Stable hash of label + feature matrix (for matching a saved bundle to the current file)."""
    ordered = df[FEATURE_COLUMNS + [TARGET_COLUMN]].sort_index()
    payload = pd.util.hash_pandas_object(ordered, index=True).values
    return hashlib.sha256(payload.tobytes()).hexdigest()


def _feature_bounds_dict(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {c: {"min": float(df[c].min()), "max": float(df[c].max())} for c in FEATURE_COLUMNS}


# Typical UCI concrete ranges (fallback if an old bundle has no stored bounds).
FEATURE_BOUNDS_UCI_TYPICAL: dict[str, dict[str, float]] = {
    "cement": {"min": 100.0, "max": 550.0},
    "slag": {"min": 0.0, "max": 360.0},
    "fly_ash": {"min": 0.0, "max": 200.0},
    "water": {"min": 120.0, "max": 250.0},
    "superplasticizer": {"min": 0.0, "max": 35.0},
    "coarse_aggregate": {"min": 800.0, "max": 1150.0},
    "fine_aggregate": {"min": 590.0, "max": 1000.0},
    "age": {"min": 1.0, "max": 365.0},
}


def mix_design_warnings(
    row: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
    feature_bounds: dict[str, dict[str, float]] | None = None,
) -> list[str]:
    """Soft checks using full training frame or precomputed min/max bounds (for bundle-only deploy)."""
    out: list[str] = []
    r = row.iloc[0]
    bounds_src = feature_bounds
    if bounds_src is None and train_df is not None:
        bounds_src = _feature_bounds_dict(train_df)
    if bounds_src is None:
        bounds_src = FEATURE_BOUNDS_UCI_TYPICAL

    for col in FEATURE_COLUMNS:
        v = r[col]
        if pd.isna(v):
            continue
        if v < 0:
            out.append(f"{col}: negative value ({v:g}) is not physical for this dataset.")
        lo = bounds_src[col]["min"]
        hi = bounds_src[col]["max"]
        if v < lo or v > hi:
            out.append(
                f"{col}={v:g} is outside the training range [{lo:g}, {hi:g}] (extrapolation — less reliable)."
            )
    if not pd.isna(r.get("age")) and float(r["age"]) > 366:
        out.append("Age > 366 days: UCI notes ages up to ~365; prediction may be unreliable.")
    return out


def save_model_bundle(
    pipeline: Pipeline,
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
    importance: pd.Series,
    df: pd.DataFrame,
) -> Path:
    """Persist a full-data fit for fast app startup; JSON sidecar for thesis / inspection."""
    out_path = model_bundle_save_path()
    json_path = model_report_path_next_to(out_path)
    sig = dataset_content_signature(df)
    bundle = {
        "pipeline": pipeline,
        "data_signature": sig,
        "metrics": {"train": train_metrics, "test": test_metrics},
        "importance": importance.reindex(FEATURE_COLUMNS).fillna(0.0).to_dict(),
        "n_samples": int(len(df)),
        "feature_bounds": _feature_bounds_dict(df[FEATURE_COLUMNS]),
    }
    joblib.dump(bundle, out_path)
    report = {
        "data_signature": sig,
        "n_samples": int(len(df)),
        "metrics": bundle["metrics"],
        "importance": bundle["importance"],
        "feature_bounds": bundle["feature_bounds"],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return out_path


def load_model_bundle() -> dict | None:
    for p in model_bundle_search_paths():
        if not p.exists():
            continue
        try:
            return joblib.load(p)
        except Exception:
            continue
    return None


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_concrete_dataset()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe = build_model_pipeline()
    pipe.fit(X_train, y_train)

    train_metrics = evaluate_pipeline(pipe, X_train, y_train)
    test_metrics = evaluate_pipeline(pipe, X_test, y_test)
    print("Train R2:", round(train_metrics["r2"], 4))
    print("Test R2: ", round(test_metrics["r2"], 4))

    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", square=True)
    plt.title("Feature correlation (including strength)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()

    y_pred = pipe.predict(X_test)
    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, y_pred, alpha=0.65, edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
    plt.xlabel("Actual strength (MPa)")
    plt.ylabel("Predicted strength (MPa)")
    plt.title("Test set: actual vs predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "accuracy_scatter.png", dpi=300)
    plt.close()

    imp = permutation_feature_importance(pipe, X_test, y_test)
    plt.figure(figsize=(9, 5))
    imp.sort_values().plot(kind="barh", color="steelblue")
    plt.xlabel("Permutation importance (mean drop in R2)")
    plt.title("Feature importance (test set)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=300)
    plt.close()

    pipe_full = build_model_pipeline()
    pipe_full.fit(X, y)
    saved = save_model_bundle(pipe_full, train_metrics, test_metrics, imp, df)
    print(f"Saved model bundle: {saved}")
    print(f"Figures saved under: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
