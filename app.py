"""
Streamlit dashboard: HPC strength prediction (stacking ensemble + KNN imputation).
Run: streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.model_selection import train_test_split

from generate_report_graphs import (
    FEATURE_BOUNDS_UCI_TYPICAL,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    UCI_ATTRIBUTE_SPECS,
    UCI_DATASET_ABSTRACT,
    UCI_DATA_DONOR,
    UCI_REQUIRED_CITATION,
    UCI_REUSE_NOTICE,
    build_model_pipeline,
    candidate_data_paths,
    dataset_content_signature,
    evaluate_pipeline,
    load_concrete_dataset,
    load_model_bundle,
    mix_design_warnings,
)

# Injected via components.html — Streamlit's markdown sanitizer strips <style> and can show CSS as plain text.
_THEME_STYLE_SHEET = r"""
@import url("https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,400&family=IBM+Plex+Mono:wght@400;500&display=swap");
  :root {
    --bg: #111318;
    --glass: rgba(255, 255, 255, 0.045);
    --border: rgba(255, 255, 255, 0.1);
    --border-strong: rgba(255, 255, 255, 0.18);
    --text: #e4e6eb;
    --muted: #8b909a;
    --emphasis: #c8ccd4;
  }
  .stApp {
    background: var(--bg) !important;
    color: var(--text);
  }
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    font-family: "DM Sans", system-ui, sans-serif !important;
  }
  #MainMenu { visibility: hidden; }
  footer[data-testid="stFooter"] { visibility: hidden; }
  [data-testid="stDecoration"] { display: none; }

  /* Fixed Streamlit toolbar sits above content; push main column down */
  header[data-testid="stHeader"] {
    background: var(--bg) !important;
    border-bottom: 1px solid var(--border) !important;
  }
  .main .block-container,
  [data-testid="stMain"] .block-container {
    padding-top: 4.75rem !important;
  }

  h1 {
    font-weight: 500 !important;
    letter-spacing: 0.02em !important;
    font-size: 1.65rem !important;
    color: var(--text) !important;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.75rem;
    margin-bottom: 0.5rem !important;
  }
  h2, h3 {
    font-weight: 500 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    font-size: 0.72rem !important;
    color: var(--muted) !important;
    margin-top: 1.75rem !important;
    margin-bottom: 0.65rem !important;
  }
  [data-testid="stCaptionContainer"] p, .stMarkdown p {
    color: var(--muted) !important;
    font-size: 0.85rem !important;
  }

  [data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    padding-bottom: 0.25rem;
  }
  [data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 6px 6px 0 0 !important;
    color: var(--muted) !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.5rem 1rem !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
    box-shadow: none !important;
  }
  [data-testid="stTabs"] [aria-selected="true"] {
    color: var(--emphasis) !important;
    background: var(--glass) !important;
    border: 1px solid var(--border) !important;
    border-bottom: 2px solid var(--border-strong) !important;
    box-shadow: none !important;
  }
  [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: rgba(255, 255, 255, 0.35) !important;
  }

  [data-testid="stMetric"] {
    background: var(--glass) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 0.85rem 1rem !important;
    backdrop-filter: blur(10px);
  }
  [data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
  }
  [data-testid="stMetricValue"] {
    color: var(--emphasis) !important;
    font-family: "IBM Plex Mono", ui-monospace, monospace !important;
    font-size: 1.35rem !important;
    font-weight: 500 !important;
  }
  [data-testid="stMetricDelta"] { display: none; }

  [data-testid="stTextInput"] label, [data-testid="stTextInput"] label p {
    color: var(--muted) !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.04em;
  }
  [data-testid="stTextInput"] input {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: "IBM Plex Mono", monospace !important;
    font-size: 0.9rem !important;
  }
  [data-testid="stTextInput"] input:focus {
    border-color: var(--border-strong) !important;
    box-shadow: none !important;
    outline: none !important;
  }

  .stButton > button {
    border-radius: 8px !important;
    font-weight: 500 !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    font-size: 0.72rem !important;
    border: 1px solid var(--border) !important;
    background: rgba(255, 255, 255, 0.06) !important;
    color: var(--text) !important;
    box-shadow: none !important;
    transition: background 0.15s, border-color 0.15s;
  }
  .stButton > button:hover {
    border-color: var(--border-strong) !important;
    background: rgba(255, 255, 255, 0.09) !important;
    box-shadow: none !important;
  }
  .stButton > button[kind="primary"] {
    background: rgba(255, 255, 255, 0.1) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text) !important;
    box-shadow: none !important;
  }
  .stButton > button[kind="primary"]:hover {
    background: rgba(255, 255, 255, 0.14) !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
  }

  [data-testid="stSidebar"] {
    background: #0e1014 !important;
    border-right: 1px solid var(--border) !important;
  }
  [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span {
    color: var(--muted) !important;
  }
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {
    color: var(--text) !important;
    font-size: 0.68rem;
    letter-spacing: 0.14em;
  }
  [data-testid="stSidebar"] div[data-testid="stSuccess"] {
    background: rgba(255, 255, 255, 0.07) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
  }

  [data-testid="stAlert"] {
    border-radius: 12px !important;
    border: 1px solid var(--border) !important;
    background: rgba(255, 255, 255, 0.03) !important;
  }
  div[data-testid="stSuccess"] {
    border-color: var(--border-strong) !important;
    background: rgba(255, 255, 255, 0.06) !important;
  }
  div[data-testid="stWarning"] {
    border-color: rgba(250, 204, 21, 0.35) !important;
  }
  div[data-testid="stError"] {
    border-color: rgba(248, 113, 113, 0.4) !important;
  }

  [data-testid="stExpander"] details {
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    background: var(--glass) !important;
  }

  div[data-testid="stMarkdownContainer"] table {
    font-size: 0.8rem !important;
    border-collapse: collapse;
  }
  div[data-testid="stMarkdownContainer"] th {
    color: var(--emphasis) !important;
    border-bottom: 1px solid var(--border) !important;
  }
  div[data-testid="stMarkdownContainer"] td {
    border-bottom: 1px solid rgba(255,255,255,0.06) !important;
    color: var(--muted) !important;
  }

  .block-container {
    max-width: 1100px !important;
  }
  [data-testid="stSidebar"] .block-container {
    padding-top: 1rem !important;
  }
"""


def _inject_theme() -> None:
    # st.markdown(..., unsafe_allow_html=True) strips <style> in recent Streamlit → CSS showed as raw text.
    # st.html() applies a real <style> node (Streamlit >= 1.36).
    if hasattr(st, "html"):
        st.html(f"<style>{_THEME_STYLE_SHEET}</style>")
        return
    css_js_literal = json.dumps(_THEME_STYLE_SHEET)
    components.html(
        f"""
        <script>
        (function() {{
            const css = {css_js_literal};
            const doc = window.parent.document;
            let el = doc.getElementById("fyp-theme");
            if (!el) {{
                el = doc.createElement("style");
                el.id = "fyp-theme";
                doc.head.appendChild(el);
            }}
            el.textContent = css;
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


FEATURE_LABELS = {
    "cement": "Cement (kg/m³)",
    "slag": "Blast furnace slag (kg/m³)",
    "fly_ash": "Fly ash (kg/m³)",
    "water": "Water (kg/m³)",
    "superplasticizer": "Superplasticizer (kg/m³)",
    "coarse_aggregate": "Coarse aggregate (kg/m³)",
    "fine_aggregate": "Fine aggregate (kg/m³)",
    "age": "Age (days)",
}


def _resolved_data_file() -> Path | None:
    for p in candidate_data_paths():
        if p.exists():
            return p
    return None


def _water_binder_ratio(row: pd.Series) -> float | None:
    c = row.get("cement")
    w = row.get("water")
    if pd.isna(c) or pd.isna(w) or float(c) <= 0:
        return None
    binder = float(c)
    for k in ("slag", "fly_ash"):
        v = row.get(k)
        if not pd.isna(v):
            binder += max(0.0, float(v))
    if binder <= 0:
        return None
    return float(w) / binder


@st.cache_resource
def train_on_dataframe(data_signature: str, _df: pd.DataFrame) -> tuple[object, dict]:
    X = _df[FEATURE_COLUMNS]
    y = _df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = build_model_pipeline()
    pipe.fit(X_train, y_train)
    metrics = {
        "train": evaluate_pipeline(pipe, X_train, y_train),
        "test": evaluate_pipeline(pipe, X_test, y_test),
    }
    return pipe, metrics


def main() -> None:
    st.set_page_config(
        page_title="HPC · Strength",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_theme()
    st.title("Compressive strength")
    st.caption("Stacking ensemble · KNN impute · standardized inputs")

    path = _resolved_data_file()
    bundle = load_model_bundle()
    df: pd.DataFrame | None = None
    bounds: dict[str, dict[str, float]] | None = None

    if bundle is not None and bundle.get("pipeline") is not None and bundle.get("metrics"):
        pipe = bundle["pipeline"]
        metrics = bundle["metrics"]
        bounds = bundle.get("feature_bounds") or FEATURE_BOUNDS_UCI_TYPICAL
        st.sidebar.success("Using saved model — no dataset file needed")
        source_caption = "`stacking_concrete.joblib` (project root or models/)"
    else:
        try:
            df = load_concrete_dataset(path) if path is not None else load_concrete_dataset()
        except FileNotFoundError:
            st.error(
                "No **`stacking_concrete.joblib`** (root or **`models/`**) and no dataset. "
                "Add the joblib next to **`app.py`**, or **`concrete.csv`** / **`Concrete_Data.xls`**, or allow OpenML download."
            )
            st.stop()
        except Exception as e:
            st.error(f"Failed to load data: {e}")
            st.stop()

        sig = dataset_content_signature(df)
        bundle2 = load_model_bundle()
        if bundle2 is not None and bundle2.get("data_signature") == sig:
            pipe = bundle2["pipeline"]
            metrics = bundle2["metrics"]
            bounds = bundle2.get("feature_bounds")
            st.sidebar.success("Model cache matches dataset")
        else:
            pipe, metrics = train_on_dataframe(sig, df)
        source_caption = path.name if path is not None else "OpenML (UCI mirror)"

    for _f in FEATURE_COLUMNS:
        if _f not in st.session_state:
            st.session_state[_f] = ""
    if "last_pred_mpa" not in st.session_state:
        st.session_state.last_pred_mpa = None

    st.sidebar.markdown("**SOURCE**")
    st.sidebar.caption(source_caption)

    b = bounds or (FEATURE_BOUNDS_UCI_TYPICAL if df is None else None)

    st.sidebar.markdown("**SAMPLE**")
    if df is not None and st.sidebar.button("Random row", help="Real mix from dataset"):
        samp = df[FEATURE_COLUMNS].sample(1, random_state=np.random.default_rng().integers(0, 2**31)).iloc[0]
        for name in FEATURE_COLUMNS:
            st.session_state[name] = format(float(samp[name]), ".6g")
        st.rerun()
    if st.sidebar.button("Random range", help="Uniform within min/max"):
        rng = np.random.default_rng()
        ref = b if b is not None else {c: {"min": float(df[c].min()), "max": float(df[c].max())} for c in FEATURE_COLUMNS}
        for name in FEATURE_COLUMNS:
            lo, hi = ref[name]["min"], ref[name]["max"]
            x = float(rng.uniform(lo, hi))
            st.session_state[name] = format(x, ".6g")
        st.rerun()
    if st.sidebar.button("Clear"):
        for name in FEATURE_COLUMNS:
            st.session_state[name] = ""
        st.rerun()

    tab_main, tab_data = st.tabs(["Run", "Data"])

    with tab_main:
        st.subheader("Performance · 80/20 · seed 42")
        st.caption(
            "**Accuracy %** = R² × 100 (share of variance in compressive strength explained by the model). "
            "RMSE / MAE are still in MPa."
        )
        t_tr, t_te = metrics["train"], metrics["test"]
        r1, r2, r3 = st.columns(3)
        with r1:
            st.metric("Train accuracy", f"{t_tr['r2'] * 100:.2f}%")
            st.metric("Test accuracy", f"{t_te['r2'] * 100:.2f}%")
        with r2:
            st.metric("Train RMSE", f"{t_tr['rmse']:.3f} MPa")
            st.metric("Test RMSE", f"{t_te['rmse']:.3f} MPa")
        with r3:
            st.metric("Train MAE", f"{t_tr['mae']:.3f} MPa")
            st.metric("Test MAE", f"{t_te['mae']:.3f} MPa")

        st.subheader("Mix parameters")
        st.caption("Empty field → KNN impute (k=5), not zero")

        cols = st.columns(4)
        values: dict[str, float | None] = {}
        for i, name in enumerate(FEATURE_COLUMNS):
            with cols[i % 4]:
                raw = st.text_input(FEATURE_LABELS[name], key=name, placeholder="optional")
                if raw is None or str(raw).strip() == "":
                    values[name] = None
                else:
                    try:
                        values[name] = float(str(raw).replace(",", "."))
                    except ValueError:
                        st.warning(f"Invalid number for {FEATURE_LABELS[name]} — treated as missing.")
                        values[name] = None

        row = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in values.items()}])
        filled = row.iloc[0]

        if st.button("Predict", type="primary"):
            if row[FEATURE_COLUMNS].isna().all(axis=None):
                st.error(
                    "Enter at least one mix value. With all fields empty, imputation is undefined for a single row."
                )
            else:
                if df is not None:
                    warns = mix_design_warnings(row, train_df=df)
                else:
                    warns = mix_design_warnings(row, feature_bounds=bounds or FEATURE_BOUNDS_UCI_TYPICAL)
                for w in warns:
                    st.warning(w)
                pred = float(pipe.predict(row)[0])
                if not np.isfinite(pred):
                    st.error("Model returned a non-finite prediction; check inputs.")
                else:
                    st.session_state.last_pred_mpa = pred
                    st.success(f"**σ_c** = **{pred:.2f} MPa**")
                    st.caption(f"Holdout MAE ≈ {t_te['mae']:.2f} · RMSE ≈ {t_te['rmse']:.2f} MPa")
                    wb = _water_binder_ratio(filled)
                    if wb is not None:
                        st.info(f"w/b* = **{wb:.3f}**  _(water / cementitious)_")
                    miss = [FEATURE_LABELS[c] for c in FEATURE_COLUMNS if pd.isna(filled[c])]
                    if miss:
                        st.caption("Imputed: " + ", ".join(miss))

        if st.session_state.last_pred_mpa is not None:
            st.caption(f"Last σ_c: **{st.session_state.last_pred_mpa:.2f} MPa**")

    with tab_data:
        st.markdown(UCI_DATASET_ABSTRACT)
        st.markdown(
            "**Records:** 1030 mixtures · **Attributes:** 8 quantitative inputs + 1 quantitative output · "
            "**Missing values in source file:** none (the app still uses KNN imputation if you omit fields)."
        )
        st.markdown("**Variables (UCI row order):**")
        rows_md = "| UCI variable | Role / unit |\n|:---|:---|\n"
        for name, unit, _key in UCI_ATTRIBUTE_SPECS:
            rows_md += f"| {name} | {unit} |\n"
        st.markdown(rows_md)
        st.markdown(f"**Source / donor:** {UCI_DATA_DONOR}")
        st.markdown("**Citation:** " + UCI_REQUIRED_CITATION)
        st.markdown("**Reuse:** " + UCI_REUSE_NOTICE)


if __name__ == "__main__":
    main()
