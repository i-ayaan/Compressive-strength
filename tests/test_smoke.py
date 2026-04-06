"""Fast checks: data prep and pipeline fit/predict (no Streamlit)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from generate_report_graphs import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_model_pipeline,
    dataset_content_signature,
    mix_design_warnings,
    prepare_dataframe,
)


def test_prepare_dataframe_renames_uci_style_columns():
    df = pd.DataFrame(
        [
            [
                540.0,
                0.0,
                0.0,
                162.0,
                2.5,
                1040.0,
                676.0,
                28.0,
                79.99,
            ]
        ],
        columns=[
            "Cement (component 1)",
            "Blast Furnace Slag (component 2)",
            "Fly Ash (component 3)",
            "Water  (component 4)",
            "Superplasticizer (component 5)",
            "Coarse Aggregate  (component 6)",
            "Fine Aggregate (component 7)",
            "Age (day)",
            "Concrete compressive strength",
        ],
    )
    out = prepare_dataframe(df)
    assert list(out.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert len(out) == 1
    assert out.iloc[0]["strength"] == pytest.approx(79.99)


def test_dataset_signature_stable():
    df = pd.DataFrame(
        np.random.default_rng(0).random((5, 9)),
        columns=FEATURE_COLUMNS + [TARGET_COLUMN],
    )
    a = dataset_content_signature(df)
    b = dataset_content_signature(df.copy())
    assert a == b


def test_mix_design_warnings_negative_and_range():
    train = pd.DataFrame(
        {
            "cement": [100.0, 200.0],
            "slag": [0.0, 50.0],
            "fly_ash": [0.0, 0.0],
            "water": [150.0, 180.0],
            "superplasticizer": [0.0, 5.0],
            "coarse_aggregate": [900.0, 1000.0],
            "fine_aggregate": [700.0, 800.0],
            "age": [7.0, 28.0],
            "strength": [20.0, 35.0],
        }
    )
    row = pd.DataFrame([{**{c: np.nan for c in FEATURE_COLUMNS}, "cement": -1.0, "age": 400.0}])
    row = row[FEATURE_COLUMNS]
    msgs = mix_design_warnings(row, train[FEATURE_COLUMNS + [TARGET_COLUMN]])
    assert any("negative" in m for m in msgs)
    assert any("outside" in m for m in msgs)
    assert any("366" in m for m in msgs)


def test_pipeline_fit_predict_runs():
    rng = np.random.default_rng(1)
    n = 120
    X = pd.DataFrame(rng.random((n, len(FEATURE_COLUMNS))) * 400 + 50, columns=FEATURE_COLUMNS)
    y = pd.Series(rng.random(n) * 40 + 10, name=TARGET_COLUMN)
    pipe = build_model_pipeline()
    pipe.fit(X, y)
    pred = pipe.predict(X.iloc[:5])
    assert pred.shape == (5,)
    assert np.all(np.isfinite(pred))
