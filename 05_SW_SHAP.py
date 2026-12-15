# -*- coding: utf-8 -*-

"""
05_SW_SHAP.py
===============================================================================

SHAP analysis for the selected Surface-Water ML surrogate

Frozen model
------------
Selected previously using development-only temporal validation:
    GradientBoosting

Temporal design
---------------
Development:
    2021-2024

2025:
    NOT USED
    NOT READ
    NOT USED FOR SHAP RANKING

Two SHAP products
-----------------

A. OOF TEMPORAL SHAP  <-- PRIMARY IMPORTANCE RANKING

    Use only the early 80% of development time points.

    For each expanding-time fold:

        earlier observations -> fit model
        later observations   -> calculate SHAP

    Therefore every SHAP observation is explained by a model that
    has NEVER trained on that observation or any later time.

    This ranking will later be used as the candidate ordering for
    minimum-panel search.

B. FULL-DEVELOPMENT SHAP  <-- INTERPRETATION ONLY

    Refit frozen selected model on all 2021-2024 observations.

    Used for:
        - SHAP beeswarm
        - global SHAP bar
        - feature-direction interpretation
        - dependence plots

    NOT used for minimum-panel ordering.

Important
---------
The selected model family and tuned hyperparameters are already frozen.

No hyperparameter optimization occurs in this script.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

import joblib


# =============================================================================
# SHAP
# =============================================================================

try:

    import shap

except ImportError:

    raise ImportError(
        "\nSHAP is not installed.\n"
        "Install it in the current environment using:\n\n"
        "pip install shap\n"
    )


warnings.filterwarnings(
    "ignore",
    category=UserWarning
)


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


WQI_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "SW_02_reference_WQI_primary.xlsx"
)


SELECTED_MODEL_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "ML"
    / "models"
    / "SELECTED_SW_ML_MODEL.joblib"
)


ML_RESULTS_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "ML"
    / "SW_04_ML_surrogate_results.xlsx"
)


OUTPUT_DIR = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "SHAP"
)


FIGURE_DIR = (
    OUTPUT_DIR
    / "figures"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "SW_05_SHAP_results.xlsx"
)


# =============================================================================
# User-specified conventions
# =============================================================================

TARGET_COL = "WQI_Game_CRITIC_Entropy_WQM"

FEATURE_PREFIX = "q_"

TEST_SIZE = 0.20

CV_SPLITS = 5

RANDOM_STATE = 42


# =============================================================================
# Figure options
# =============================================================================

TOP_N_BAR = 15

TOP_N_DEPENDENCE = 6


# =============================================================================
# Chinese font
# =============================================================================

plt.rcParams[
    "font.sans-serif"
] = [
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "Arial Unicode MS",
    "DejaVu Sans"
]

plt.rcParams[
    "axes.unicode_minus"
] = False


# =============================================================================
# 2. METRICS
# =============================================================================

def rmse(
    y_true,
    y_pred
):

    return float(
        np.sqrt(
            mean_squared_error(
                y_true,
                y_pred
            )
        )
    )


def calculate_metrics(
    y_true,
    y_pred
):

    return {

        "R2":
            r2_score(
                y_true,
                y_pred
            ),

        "RMSE":
            rmse(
                y_true,
                y_pred
            ),

        "MAE":
            mean_absolute_error(
                y_true,
                y_pred
            )
    }


# =============================================================================
# 3. READ DEVELOPMENT DATA ONLY
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ DEVELOPMENT DATA ONLY"
)

print(
    "=" * 80
)


if not WQI_FILE.exists():

    raise FileNotFoundError(
        WQI_FILE
    )


if not SELECTED_MODEL_FILE.exists():

    raise FileNotFoundError(
        SELECTED_MODEL_FILE
    )


# -------------------------------------------------------------------------
# IMPORTANT:
# We intentionally DO NOT read WQI_2025 or Q_2025.
# -------------------------------------------------------------------------

wqi_dev = pd.read_excel(
    WQI_FILE,
    sheet_name="WQI_dev"
)


q_dev = pd.read_excel(
    WQI_FILE,
    sheet_name="Q_dev"
)


print(
    f"Development N = {len(wqi_dev)}"
)


print(
    "2025 data are NOT loaded in this SHAP script."
)


# =============================================================================
# 4. TARGET RESOLUTION
# =============================================================================

def resolve_target_column(
    df,
    requested
):

    if requested in df.columns:

        print(
            f"Using requested target: "
            f"{requested}"
        )

        return requested


    fallback = [

        "WQI",
        "WQI_v1"
    ]


    for candidate in fallback:

        if candidate in df.columns:

            print(
                "\nWARNING:"
            )

            print(
                f"Requested target "
                f"'{requested}' was not found."
            )

            print(
                f"Using current V1 target "
                f"'{candidate}'."
            )

            return candidate


    raise KeyError(
        "No valid WQI target found."
    )


TARGET_SOURCE = (
    resolve_target_column(
        wqi_dev,
        TARGET_COL
    )
)


# =============================================================================
# 5. FEATURE COLUMNS
# =============================================================================

FEATURE_COLS = [

    c

    for c in q_dev.columns

    if str(c).startswith(
        FEATURE_PREFIX
    )
]


if len(
    FEATURE_COLS
) == 0:

    raise ValueError(
        "No q_ features found."
    )


print(
    "\n"
    + "=" * 80
)

print(
    "FEATURES"
)

print(
    "=" * 80
)


print(
    f"N features = "
    f"{len(FEATURE_COLS)}"
)


for feature in FEATURE_COLS:

    print(
        feature
    )


# =============================================================================
# 6. MERGE DEVELOPMENT DATA
# =============================================================================

META_COLS = [

    "record_id",
    "年份",
    "采样时间",
    "水源地名称",
    "水源地类型",
    "行政区",
    "区县"
]


META_COLS = [

    c

    for c in META_COLS

    if c in wqi_dev.columns
]


meta = (
    wqi_dev[
        META_COLS
        + [
            TARGET_SOURCE
        ]
    ]
    .copy()
)


meta = meta.rename(
    columns={
        TARGET_SOURCE:
            "__TARGET__"
    }
)


dev_data = (

    q_dev[
        [
            "record_id"
        ]
        + FEATURE_COLS
    ]

    .merge(
        meta,
        on="record_id",
        how="inner",
        validate="one_to_one"
    )
)


if len(
    dev_data
) != len(
    wqi_dev
):

    raise ValueError(
        "Development merge lost records."
    )


# =============================================================================
# 7. NUMERIC QC
# =============================================================================

for feature in FEATURE_COLS:

    dev_data[
        feature
    ] = pd.to_numeric(
        dev_data[
            feature
        ],
        errors="coerce"
    )


dev_data[
    "__TARGET__"
] = pd.to_numeric(
    dev_data[
        "__TARGET__"
    ],
    errors="coerce"
)


if (
    dev_data[
        FEATURE_COLS
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "SHAP feature matrix contains missing values."
    )


if (
    dev_data[
        "__TARGET__"
    ]
    .isna()
    .any()
):

    raise ValueError(
        "SHAP target contains missing values."
    )


# =============================================================================
# 8. BUILD TIME KEY
# =============================================================================

def build_time_key(
    data
):

    # ---------------------------------------------------------------------
    # Prefer actual sampling time
    # ---------------------------------------------------------------------

    if "采样时间" in data.columns:

        t = pd.to_datetime(
            data[
                "采样时间"
            ],
            errors="coerce"
        )


        valid_fraction = (
            t.notna().mean()
        )


        unique_dates = (
            t
            .dropna()
            .dt.normalize()
            .nunique()
        )


        if (
            valid_fraction >= 0.90

            and

            unique_dates >= 3
        ):

            print(
                "\nTemporal key: sampling date"
            )

            print(
                f"Unique dates: "
                f"{unique_dates}"
            )

            return (
                t.dt.normalize()
            )


    # ---------------------------------------------------------------------
    # Fallback = year
    # ---------------------------------------------------------------------

    if "年份" not in data.columns:

        raise ValueError(
            "No usable temporal variable."
        )


    year = pd.to_numeric(
        data[
            "年份"
        ],
        errors="coerce"
    )


    print(
        "\nTemporal key fallback: year"
    )


    return pd.to_datetime(

        year
        .astype(
            "Int64"
        )
        .astype(str)

        + "-01-01",

        errors="coerce"
    )


dev_data[
    "__TIME__"
] = build_time_key(
    dev_data
)


if (
    dev_data[
        "__TIME__"
    ]
    .isna()
    .any()
):

    raise ValueError(
        "Invalid development time."
    )


# =============================================================================
# 9. SORT CHRONOLOGICALLY
# =============================================================================

dev_data = (

    dev_data

    .sort_values(
        [
            "__TIME__",
            "record_id"
        ]
    )

    .reset_index(
        drop=True
    )
)


# =============================================================================
# 10. LOAD FROZEN SELECTED MODEL
# =============================================================================

selected_model = (
    joblib.load(
        SELECTED_MODEL_FILE
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "FROZEN SELECTED MODEL"
)

print(
    "=" * 80
)


print(
    selected_model
)


print(
    "\nModel class:"
)

print(
    selected_model
    .__class__
    .__name__
)


# =============================================================================
# 11. FEATURE ORDER QC
# =============================================================================

if hasattr(
    selected_model,
    "feature_names_in_"
):

    model_features = list(
        selected_model
        .feature_names_in_
    )


    if set(
        model_features
    ) != set(
        FEATURE_COLS
    ):

        raise ValueError(
            "Selected model feature set "
            "does not match current Q_dev."
        )


    # Use exact model feature order
    FEATURE_COLS = (
        model_features
    )


# =============================================================================
# 12. PRIMARY SHAP RANKING DATASET
#
# Use ONLY the first 80% of development time points.
#
# The late-development 20% temporal holdout used previously
# for model-family selection is NOT used for SHAP ranking.
# =============================================================================

unique_times = np.array(
    sorted(
        dev_data[
            "__TIME__"
        ].unique()
    )
)


n_unique_times = (
    len(
        unique_times
    )
)


n_tuning_times = int(
    np.floor(
        n_unique_times
        * (
            1
            - TEST_SIZE
        )
    )
)


n_tuning_times = max(
    2,
    n_tuning_times
)


n_tuning_times = min(
    n_unique_times - 1,
    n_tuning_times
)


shap_ranking_times = (
    unique_times[
        :n_tuning_times
    ]
)


ranking_cutoff = (
    shap_ranking_times[-1]
)


ranking_data = (

    dev_data.loc[
        dev_data[
            "__TIME__"
        ]
        <= ranking_cutoff
    ]

    .copy()

    .reset_index(
        drop=True
    )
)


late_holdout_data = (

    dev_data.loc[
        dev_data[
            "__TIME__"
        ]
        > ranking_cutoff
    ]

    .copy()

    .reset_index(
        drop=True
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "SHAP RANKING TIME WINDOW"
)

print(
    "=" * 80
)


print(
    f"Ranking-period N = "
    f"{len(ranking_data)}"
)


print(
    "Ranking period:"
)


print(
    ranking_data[
        "__TIME__"
    ].min(),
    "->",
    ranking_data[
        "__TIME__"
    ].max()
)


print(
    f"\nLate-development holdout excluded "
    f"from SHAP ranking: "
    f"N={len(late_holdout_data)}"
)


if len(
    late_holdout_data
) > 0:

    print(
        late_holdout_data[
            "__TIME__"
        ].min(),
        "->",
        late_holdout_data[
            "__TIME__"
        ].max()
    )


# =============================================================================
# 13. EXPANDING-TIME CV
# =============================================================================

def make_expanding_time_cv(
    data,
    n_splits
):

    times = np.array(
        sorted(
            data[
                "__TIME__"
            ].unique()
        )
    )


    max_splits = (
        len(times)
        - 1
    )


    actual_splits = min(
        n_splits,
        max_splits
    )


    if actual_splits < 2:

        raise ValueError(
            "Not enough unique times "
            "for OOF SHAP."
        )


    blocks = np.array_split(
        times,
        actual_splits + 1
    )


    cv = []

    summary = []


    for fold in range(
        actual_splits
    ):

        train_times = np.concatenate(
            blocks[
                :fold + 1
            ]
        )


        validation_times = (
            blocks[
                fold + 1
            ]
        )


        train_idx = np.where(
            data[
                "__TIME__"
            ]
            .isin(
                train_times
            )
        )[0]


        validation_idx = np.where(
            data[
                "__TIME__"
            ]
            .isin(
                validation_times
            )
        )[0]


        if (
            len(train_idx) == 0

            or

            len(validation_idx) == 0
        ):

            continue


        train_end = (
            data.loc[
                train_idx,
                "__TIME__"
            ].max()
        )


        validation_start = (
            data.loc[
                validation_idx,
                "__TIME__"
            ].min()
        )


        # -----------------------------------------------------------------
        # CRITICAL anti-leakage assertion
        # -----------------------------------------------------------------

        if not (
            train_end
            < validation_start
        ):

            raise ValueError(
                f"Temporal leakage in SHAP fold "
                f"{fold + 1}."
            )


        cv.append(
            (
                train_idx,
                validation_idx
            )
        )


        summary.append({

            "fold":
                fold + 1,

            "train_N":
                len(
                    train_idx
                ),

            "validation_N":
                len(
                    validation_idx
                ),

            "train_start":
                data.loc[
                    train_idx,
                    "__TIME__"
                ].min(),

            "train_end":
                train_end,

            "validation_start":
                validation_start,

            "validation_end":
                data.loc[
                    validation_idx,
                    "__TIME__"
                ].max()
        })


    return (
        cv,
        pd.DataFrame(
            summary
        )
    )


temporal_cv, cv_summary = (
    make_expanding_time_cv(
        ranking_data,
        CV_SPLITS
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "OOF SHAP TEMPORAL FOLDS"
)

print(
    "=" * 80
)


print(
    cv_summary.to_string(
        index=False
    )
)


# =============================================================================
# 14. SHAP VALUE NORMALIZER
# =============================================================================

def normalize_shap_values(
    values
):

    # Old SHAP versions sometimes return list
    if isinstance(
        values,
        list
    ):

        if len(values) != 1:

            raise ValueError(
                "Unexpected multi-output SHAP."
            )

        values = (
            values[0]
        )


    values = np.asarray(
        values
    )


    if values.ndim != 2:

        raise ValueError(
            f"Unexpected SHAP shape: "
            f"{values.shape}"
        )


    return values


# =============================================================================
# 15. PRIMARY ANALYSIS:
# OOF TEMPORAL SHAP
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "CALCULATE OOF TEMPORAL SHAP"
)

print(
    "=" * 80
)


oof_rows = []

fold_importance_rows = []

fold_performance_rows = []


for fold_number, (
    train_idx,
    val_idx
) in enumerate(
    temporal_cv,
    start=1
):

    print(
        f"\nFold {fold_number}"
    )


    train = (
        ranking_data.iloc[
            train_idx
        ]
        .copy()
    )


    validation = (
        ranking_data.iloc[
            val_idx
        ]
        .copy()
    )


    X_train = (
        train[
            FEATURE_COLS
        ]
    )


    y_train = (
        train[
            "__TARGET__"
        ]
    )


    X_val = (
        validation[
            FEATURE_COLS
        ]
    )


    y_val = (
        validation[
            "__TARGET__"
        ]
    )


    # ---------------------------------------------------------------------
    # Clone frozen selected model:
    #
    # same algorithm
    # same tuned hyperparameters
    #
    # Fit ONLY on earlier-time observations.
    # ---------------------------------------------------------------------

    fold_model = clone(
        selected_model
    )


    fold_model.fit(
        X_train,
        y_train
    )


    val_pred = (
        fold_model.predict(
            X_val
        )
    )


    metrics = (
        calculate_metrics(
            y_val,
            val_pred
        )
    )


    print(
        f"Validation R2   = "
        f"{metrics['R2']:.6f}"
    )

    print(
        f"Validation RMSE = "
        f"{metrics['RMSE']:.6f}"
    )

    print(
        f"Validation MAE  = "
        f"{metrics['MAE']:.6f}"
    )


    fold_performance_rows.append({

        "fold":
            fold_number,

        "train_N":
            len(
                train
            ),

        "validation_N":
            len(
                validation
            ),

        "R2":
            metrics[
                "R2"
            ],

        "RMSE":
            metrics[
                "RMSE"
            ],

        "MAE":
            metrics[
                "MAE"
            ]
    })


    # ---------------------------------------------------------------------
    # TreeSHAP
    # ---------------------------------------------------------------------

    explainer = shap.TreeExplainer(
        fold_model
    )


    shap_values = (
        explainer.shap_values(
            X_val
        )
    )


    shap_values = (
        normalize_shap_values(
            shap_values
        )
    )


    # ---------------------------------------------------------------------
    # Save observation-level OOF SHAP
    # ---------------------------------------------------------------------

    for local_i in range(
        len(
            validation
        )
    ):

        row = {

            "record_id":
                validation.iloc[
                    local_i
                ][
                    "record_id"
                ],

            "fold":
                fold_number,

            "time":
                validation.iloc[
                    local_i
                ][
                    "__TIME__"
                ],

            "observed_WQI":
                y_val.iloc[
                    local_i
                ],

            "predicted_WQI":
                val_pred[
                    local_i
                ]
        }


        for j, feature in enumerate(
            FEATURE_COLS
        ):

            row[
                f"SHAP_{feature}"
            ] = (
                shap_values[
                    local_i,
                    j
                ]
            )


        oof_rows.append(
            row
        )


    # ---------------------------------------------------------------------
    # Fold-level importance
    # ---------------------------------------------------------------------

    fold_mean_abs = (
        np.abs(
            shap_values
        )
        .mean(
            axis=0
        )
    )


    fold_signed_mean = (
        shap_values.mean(
            axis=0
        )
    )


    order = (
        np.argsort(
            -fold_mean_abs
        )
    )


    ranks = np.empty(
        len(
            FEATURE_COLS
        ),
        dtype=int
    )


    ranks[
        order
    ] = np.arange(
        1,
        len(
            FEATURE_COLS
        )
        + 1
    )


    total_importance = (
        fold_mean_abs.sum()
    )


    for j, feature in enumerate(
        FEATURE_COLS
    ):

        fold_importance_rows.append({

            "fold":
                fold_number,

            "feature":
                feature,

            "indicator":
                feature[
                    len(
                        FEATURE_PREFIX
                    ):
                ],

            "mean_abs_SHAP":
                fold_mean_abs[
                    j
                ],

            "mean_signed_SHAP":
                fold_signed_mean[
                    j
                ],

            "importance_pct":
                (
                    100
                    * fold_mean_abs[
                        j
                    ]
                    / total_importance

                    if total_importance > 0

                    else 0
                ),

            "rank":
                ranks[
                    j
                ]
        })


# =============================================================================
# 16. OOF SHAP TABLES
# =============================================================================

oof_shap = pd.DataFrame(
    oof_rows
)


fold_importance = pd.DataFrame(
    fold_importance_rows
)


fold_performance = pd.DataFrame(
    fold_performance_rows
)


print(
    "\nOOF SHAP observations:",
    len(
        oof_shap
    )
)


print(
    "Ranking-data observations:",
    len(
        ranking_data
    )
)


print(
    "OOF SHAP coverage:"
)


print(
    f"{100 * len(oof_shap) / len(ranking_data):.2f}%"
)


# =============================================================================
# 17. AGGREGATE OOF SHAP RANKING
# =============================================================================

shap_columns = [

    f"SHAP_{feature}"

    for feature in FEATURE_COLS
]


oof_matrix = (
    oof_shap[
        shap_columns
    ]
    .copy()
)


oof_matrix.columns = (
    FEATURE_COLS
)


overall_mean_abs = (
    oof_matrix
    .abs()
    .mean(
        axis=0
    )
)


overall_mean_signed = (
    oof_matrix
    .mean(
        axis=0
    )
)


overall_median_abs = (
    oof_matrix
    .abs()
    .median(
        axis=0
    )
)


total_mean_abs = (
    overall_mean_abs.sum()
)


ranking_rows = []


for feature in FEATURE_COLS:

    fold_feature = (

        fold_importance.loc[
            fold_importance[
                "feature"
            ]
            .eq(
                feature
            )
        ]

        .copy()
    )


    ranks = (
        fold_feature[
            "rank"
        ]
    )


    importance_values = (
        fold_feature[
            "mean_abs_SHAP"
        ]
    )


    ranking_rows.append({

        "feature":
            feature,

        "indicator":
            feature[
                len(
                    FEATURE_PREFIX
                ):
            ],

        # -----------------------------------------------------
        # PRIMARY OOF importance
        # -----------------------------------------------------

        "OOF_mean_abs_SHAP":
            overall_mean_abs[
                feature
            ],

        "OOF_median_abs_SHAP":
            overall_median_abs[
                feature
            ],

        "OOF_mean_signed_SHAP":
            overall_mean_signed[
                feature
            ],

        "OOF_importance_pct":
            (
                100
                * overall_mean_abs[
                    feature
                ]
                / total_mean_abs

                if total_mean_abs > 0

                else 0
            ),

        # -----------------------------------------------------
        # Temporal stability
        # -----------------------------------------------------

        "fold_mean_abs_SHAP_mean":
            importance_values.mean(),

        "fold_mean_abs_SHAP_sd":
            importance_values.std(),

        "fold_rank_mean":
            ranks.mean(),

        "fold_rank_sd":
            ranks.std(),

        "fold_rank_min":
            ranks.min(),

        "fold_rank_max":
            ranks.max(),

        "top3_frequency":
            (
                ranks <= 3
            ).mean(),

        "top5_frequency":
            (
                ranks <= 5
            ).mean(),

        "top10_frequency":
            (
                ranks <= 10
            ).mean()
    })


oof_ranking = pd.DataFrame(
    ranking_rows
)


oof_ranking = (

    oof_ranking

    .sort_values(
        "OOF_mean_abs_SHAP",
        ascending=False
    )

    .reset_index(
        drop=True
    )
)


oof_ranking[
    "OOF_rank"
] = (

    np.arange(
        1,
        len(
            oof_ranking
        )
        + 1
    )
)


# Put rank first
rank_col = (
    oof_ranking.pop(
        "OOF_rank"
    )
)


oof_ranking.insert(
    0,
    "OOF_rank",
    rank_col
)


# =============================================================================
# 18. PRINT PRIMARY SHAP RANKING
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "PRIMARY OOF TEMPORAL SHAP RANKING"
)

print(
    "=" * 80
)


print(

    oof_ranking[
        [
            "OOF_rank",
            "indicator",
            "OOF_mean_abs_SHAP",
            "OOF_importance_pct",
            "fold_rank_mean",
            "fold_rank_sd",
            "top5_frequency"
        ]
    ]

    .to_string(
        index=False
    )
)


# =============================================================================
# 19. FULL-DEVELOPMENT SHAP
#
# INTERPRETATION ONLY
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "FULL-DEVELOPMENT SHAP"
)

print(
    "=" * 80
)


X_full = (
    dev_data[
        FEATURE_COLS
    ]
)


y_full = (
    dev_data[
        "__TARGET__"
    ]
)


# -------------------------------------------------------------------------
# Refit cloned frozen model on ALL 2021-2024
# -------------------------------------------------------------------------

full_model = clone(
    selected_model
)


full_model.fit(
    X_full,
    y_full
)


full_pred = (
    full_model.predict(
        X_full
    )
)


full_metrics = (
    calculate_metrics(
        y_full,
        full_pred
    )
)


print(
    f"Full development R2   = "
    f"{full_metrics['R2']:.6f}"
)

print(
    f"Full development RMSE = "
    f"{full_metrics['RMSE']:.6f}"
)

print(
    f"Full development MAE  = "
    f"{full_metrics['MAE']:.6f}"
)


full_explainer = shap.TreeExplainer(
    full_model
)


full_shap_values = (
    full_explainer.shap_values(
        X_full
    )
)


full_shap_values = (
    normalize_shap_values(
        full_shap_values
    )
)


# =============================================================================
# 20. FULL DEVELOPMENT SHAP MATRIX
# =============================================================================

full_shap_df = pd.DataFrame(

    full_shap_values,

    columns=[
        f"SHAP_{c}"
        for c in FEATURE_COLS
    ]
)


full_shap_df.insert(
    0,
    "record_id",
    dev_data[
        "record_id"
    ].values
)


full_shap_df.insert(
    1,
    "time",
    dev_data[
        "__TIME__"
    ].values
)


full_shap_df.insert(
    2,
    "observed_WQI",
    y_full.values
)


full_shap_df.insert(
    3,
    "predicted_WQI",
    full_pred
)


# =============================================================================
# 21. FULL-DEVELOPMENT GLOBAL IMPORTANCE
# =============================================================================

full_mean_abs = (
    np.abs(
        full_shap_values
    )
    .mean(
        axis=0
    )
)


full_mean_signed = (
    full_shap_values
    .mean(
        axis=0
    )
)


full_total = (
    full_mean_abs.sum()
)


full_ranking = pd.DataFrame({

    "feature":
        FEATURE_COLS,

    "indicator":
        [
            c[
                len(
                    FEATURE_PREFIX
                ):
            ]

            for c in FEATURE_COLS
        ],

    "full_mean_abs_SHAP":
        full_mean_abs,

    "full_mean_signed_SHAP":
        full_mean_signed,

    "full_importance_pct":
        (
            100
            * full_mean_abs
            / full_total
        )
})


full_ranking = (

    full_ranking

    .sort_values(
        "full_mean_abs_SHAP",
        ascending=False
    )

    .reset_index(
        drop=True
    )
)


full_ranking[
    "full_rank"
] = (

    np.arange(
        1,
        len(
            full_ranking
        )
        + 1
    )
)


rank = (
    full_ranking.pop(
        "full_rank"
    )
)


full_ranking.insert(
    0,
    "full_rank",
    rank
)


# =============================================================================
# 22. SHAP DIRECTION DIAGNOSTICS
# =============================================================================

direction_rows = []


for j, feature in enumerate(
    FEATURE_COLS
):

    feature_values = (
        X_full[
            feature
        ]
        .astype(float)
    )


    shap_values_j = pd.Series(
        full_shap_values[
            :,
            j
        ]
    )


    # ---------------------------------------------------------------------
    # Spearman:
    #
    # positive:
    #     larger feature -> pushes predicted WQI upward
    #
    # negative:
    #     larger feature -> pushes predicted WQI downward
    #
    # Since features are q-scores, positive is often expected.
    # ---------------------------------------------------------------------

    temp = pd.DataFrame({

        "x":
            feature_values
            .reset_index(
                drop=True
            ),

        "shap":
            shap_values_j
    })


    spearman = (
        temp[
            [
                "x",
                "shap"
            ]
        ]
        .corr(
            method="spearman"
        )
        .iloc[
            0,
            1
        ]
    )


    direction_rows.append({

        "feature":
            feature,

        "indicator":
            feature[
                len(
                    FEATURE_PREFIX
                ):
            ],

        "feature_mean":
            feature_values.mean(),

        "feature_sd":
            feature_values.std(),

        "SHAP_mean":
            shap_values_j.mean(),

        "SHAP_mean_abs":
            shap_values_j.abs().mean(),

        "SHAP_median":
            shap_values_j.median(),

        "SHAP_positive_pct":
            100
            * (
                shap_values_j > 0
            ).mean(),

        "SHAP_negative_pct":
            100
            * (
                shap_values_j < 0
            ).mean(),

        "Spearman_feature_vs_SHAP":
            spearman
    })


direction_table = pd.DataFrame(
    direction_rows
)


direction_table = (

    direction_table

    .merge(
        full_ranking[
            [
                "feature",
                "full_rank"
            ]
        ],
        on="feature",
        how="left"
    )

    .sort_values(
        "full_rank"
    )
)


# =============================================================================
# 23. OOF vs FULL SHAP COMPARISON
# =============================================================================

ranking_comparison = (

    oof_ranking[
        [
            "feature",
            "indicator",
            "OOF_rank",
            "OOF_mean_abs_SHAP",
            "OOF_importance_pct",
            "fold_rank_mean",
            "fold_rank_sd",
            "top5_frequency"
        ]
    ]

    .merge(

        full_ranking[
            [
                "feature",
                "full_rank",
                "full_mean_abs_SHAP",
                "full_importance_pct"
            ]
        ],

        on="feature",

        how="left"
    )
)


ranking_comparison[
    "rank_difference_full_minus_OOF"
] = (

    ranking_comparison[
        "full_rank"
    ]

    - ranking_comparison[
        "OOF_rank"
    ]
)


rank_spearman = (

    ranking_comparison[
        [
            "OOF_rank",
            "full_rank"
        ]
    ]

    .corr(
        method="spearman"
    )

    .iloc[
        0,
        1
    ]
)


print(
    "\nOOF vs full-development "
    "SHAP rank Spearman:"
)

print(
    f"{rank_spearman:.6f}"
)


# =============================================================================
# 24. FIGURE 1
# PRIMARY OOF SHAP IMPORTANCE
# =============================================================================

plot_oof = (

    oof_ranking

    .head(
        TOP_N_BAR
    )

    .sort_values(
        "OOF_mean_abs_SHAP",
        ascending=True
    )
)


fig, ax = plt.subplots(
    figsize=(
        9,
        7
    )
)


ax.barh(
    plot_oof[
        "indicator"
    ],
    plot_oof[
        "OOF_mean_abs_SHAP"
    ]
)


ax.set_xlabel(
    "Mean |SHAP|"
)


ax.set_ylabel(
    "Indicator"
)


ax.set_title(
    "OOF temporal SHAP importance"
)


fig.tight_layout()


fig.savefig(

    FIGURE_DIR
    / "SW_05_F01_OOF_SHAP_importance.png",

    dpi=300,

    bbox_inches="tight"
)


plt.close(
    fig
)


# =============================================================================
# 25. FIGURE 2
# FULL-DEVELOPMENT SHAP BAR
# =============================================================================

plt.figure(
    figsize=(
        9,
        8
    )
)


shap.summary_plot(

    full_shap_values,

    X_full,

    plot_type="bar",

    max_display=
        TOP_N_BAR,

    show=False
)


plt.title(
    "Full-development SHAP importance"
)


plt.tight_layout()


plt.savefig(

    FIGURE_DIR
    / "SW_05_F02_full_SHAP_bar.png",

    dpi=300,

    bbox_inches="tight"
)


plt.close()


# =============================================================================
# 26. FIGURE 3
# FULL-DEVELOPMENT SHAP BEESWARM
# =============================================================================

plt.figure(
    figsize=(
        10,
        8
    )
)


shap.summary_plot(

    full_shap_values,

    X_full,

    max_display=
        TOP_N_BAR,

    show=False
)


plt.title(
    "Full-development SHAP summary"
)


plt.tight_layout()


plt.savefig(

    FIGURE_DIR
    / "SW_05_F03_full_SHAP_beeswarm.png",

    dpi=300,

    bbox_inches="tight"
)


plt.close()


# =============================================================================
# 27. DEPENDENCE PLOTS
#
# Use FULL development only for scientific interpretation.
# These plots are NOT used for feature ranking.
# =============================================================================

top_dependence_features = (

    oof_ranking

    .head(
        TOP_N_DEPENDENCE
    )[
        "feature"
    ]

    .tolist()
)


for rank_number, feature in enumerate(
    top_dependence_features,
    start=1
):

    plt.figure(
        figsize=(
            7,
            5
        )
    )


    shap.dependence_plot(

        feature,

        full_shap_values,

        X_full,

        interaction_index=None,

        show=False
    )


    indicator = (
        feature[
            len(
                FEATURE_PREFIX
            ):
        ]
    )


    plt.title(
        f"SHAP dependence: {indicator}"
    )


    plt.tight_layout()


    safe_indicator = (

        indicator

        .replace(
            "/",
            "_"
        )

        .replace(
            "\\",
            "_"
        )
    )


    plt.savefig(

        FIGURE_DIR
        / (
            f"SW_05_DEP_{rank_number:02d}_"
            f"{safe_indicator}.png"
        ),

        dpi=300,

        bbox_inches="tight"
    )


    plt.close()


# =============================================================================
# 28. FEATURE VALUE + FULL SHAP EXPORT
# =============================================================================

full_feature_shap = pd.DataFrame({

    "record_id":
        dev_data[
            "record_id"
        ].values,

    "time":
        dev_data[
            "__TIME__"
        ].values
})


for feature in FEATURE_COLS:

    full_feature_shap[
        feature
    ] = (
        X_full[
            feature
        ].values
    )


    shap_col = (
        f"SHAP_{feature}"
    )


    full_feature_shap[
        shap_col
    ] = (
        full_shap_df[
            shap_col
        ].values
    )


# =============================================================================
# 29. METHODS CONFIG
# =============================================================================

methods_config = pd.DataFrame(
    [

        {
            "item":
                "Surface-water grouping",

            "value":
                (
                    "All surface-water source sites "
                    "analyzed jointly"
                )
        },

        {
            "item":
                "Requested target",

            "value":
                TARGET_COL
        },

        {
            "item":
                "Actual target",

            "value":
                TARGET_SOURCE
        },

        {
            "item":
                "Feature prefix",

            "value":
                FEATURE_PREFIX
        },

        {
            "item":
                "N features",

            "value":
                len(
                    FEATURE_COLS
                )
        },

        {
            "item":
                "Selected model",

            "value":
                selected_model
                .__class__
                .__name__
        },

        {
            "item":
                "Primary SHAP ranking",

            "value":
                (
                    "OOF expanding-time SHAP "
                    "within early 80% of development"
                )
        },

        {
            "item":
                "Late development holdout",

            "value":
                (
                    "Excluded from primary SHAP ranking"
                )
        },

        {
            "item":
                "Full-development SHAP",

            "value":
                (
                    "Interpretation only; "
                    "not used for minimum-panel ordering"
                )
        },

        {
            "item":
                "2025 use",

            "value":
                (
                    "Not loaded and not used"
                )
        },

        {
            "item":
                "CV splits",

            "value":
                len(
                    temporal_cv
                )
        },

        {
            "item":
                "OOF ranking criterion",

            "value":
                "Mean absolute SHAP"
        },

        {
            "item":
                "SHAP stability",

            "value":
                (
                    "Fold-wise mean importance, "
                    "rank SD and top-k frequencies"
                )
        },

        {
            "item":
                "OOF vs full rank Spearman",

            "value":
                rank_spearman
        }
    ]
)


# =============================================================================
# 30. GLOBAL SUMMARY
# =============================================================================

global_summary = pd.DataFrame(
    [

        {
            "metric":
                "Development N",

            "value":
                len(
                    dev_data
                )
        },

        {
            "metric":
                "SHAP ranking-period N",

            "value":
                len(
                    ranking_data
                )
        },

        {
            "metric":
                "OOF SHAP N",

            "value":
                len(
                    oof_shap
                )
        },

        {
            "metric":
                "OOF SHAP coverage %",

            "value":
                (
                    100
                    * len(
                        oof_shap
                    )
                    / len(
                        ranking_data
                    )
                )
        },

        {
            "metric":
                "OOF vs Full rank Spearman",

            "value":
                rank_spearman
        },

        {
            "metric":
                "Full-development R2",

            "value":
                full_metrics[
                    "R2"
                ]
        },

        {
            "metric":
                "Full-development RMSE",

            "value":
                full_metrics[
                    "RMSE"
                ]
        },

        {
            "metric":
                "Full-development MAE",

            "value":
                full_metrics[
                    "MAE"
                ]
        }
    ]
)


# =============================================================================
# 31. SAVE EXCEL
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE SHAP RESULTS"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    # ---------------------------------------------------------------------
    # Primary ranking
    # ---------------------------------------------------------------------

    oof_ranking.to_excel(
        writer,
        sheet_name="OOF_SHAP_ranking",
        index=False
    )


    # ---------------------------------------------------------------------
    # Temporal stability
    # ---------------------------------------------------------------------

    fold_importance.to_excel(
        writer,
        sheet_name="SHAP_by_fold",
        index=False
    )


    fold_performance.to_excel(
        writer,
        sheet_name="Fold_performance",
        index=False
    )


    cv_summary.to_excel(
        writer,
        sheet_name="Temporal_CV_folds",
        index=False
    )


    # ---------------------------------------------------------------------
    # Observation-level OOF SHAP
    # ---------------------------------------------------------------------

    oof_shap.to_excel(
        writer,
        sheet_name="OOF_SHAP_values",
        index=False
    )


    # ---------------------------------------------------------------------
    # Full-model explanation
    # ---------------------------------------------------------------------

    full_ranking.to_excel(
        writer,
        sheet_name="Full_SHAP_ranking",
        index=False
    )


    direction_table.to_excel(
        writer,
        sheet_name="SHAP_direction",
        index=False
    )


    full_shap_df.to_excel(
        writer,
        sheet_name="Full_SHAP_values",
        index=False
    )


    # ---------------------------------------------------------------------
    # OOF vs Full
    # ---------------------------------------------------------------------

    ranking_comparison.to_excel(
        writer,
        sheet_name="Ranking_comparison",
        index=False
    )


    # ---------------------------------------------------------------------
    # Full feature + SHAP values
    # ---------------------------------------------------------------------

    full_feature_shap.to_excel(
        writer,
        sheet_name="Feature_SHAP_pairs",
        index=False
    )


    # ---------------------------------------------------------------------
    # QC / methods
    # ---------------------------------------------------------------------

    global_summary.to_excel(
        writer,
        sheet_name="Global_summary",
        index=False
    )


    methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 32. SAVE CSV RANKING
# =============================================================================

oof_ranking.to_csv(

    OUTPUT_DIR
    / "SW_05_OOF_SHAP_ranking.csv",

    index=False,

    encoding="utf-8-sig"
)


# =============================================================================
# 33. SAVE FROZEN SHAP MODEL
# =============================================================================

joblib.dump(

    full_model,

    OUTPUT_DIR
    / "SW_SHAP_full_dev_model.joblib"
)


# =============================================================================
# 34. FINAL REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "SHAP ANALYSIS COMPLETED"
)

print(
    "=" * 80
)


print(
    "\nPRIMARY ranking for later "
    "minimum-panel analysis:"
)


print(

    oof_ranking[
        [
            "OOF_rank",
            "indicator",
            "OOF_mean_abs_SHAP",
            "OOF_importance_pct",
            "fold_rank_mean",
            "fold_rank_sd",
            "top5_frequency"
        ]
    ]

    .head(
        15
    )

    .to_string(
        index=False
    )
)


print(
    "\nIMPORTANT:"
)


print(
    "Use OOF_SHAP_ranking for feature ordering."
)


print(
    "Do NOT use Full_SHAP_ranking "
    "for minimum-panel selection."
)


print(
    "2025 was not used."
)


print(
    "\nMain output:"
)

print(
    OUTPUT_FILE
)


print(
    "\nFigures:"
)

print(
    FIGURE_DIR
)
