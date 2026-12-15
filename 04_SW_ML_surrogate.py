# -*- coding: utf-8 -*-

"""
04_SW_ML_surrogate.py
===============================================================================

Explainable ML surrogate for Surface-Water Reference WQI

Research design
---------------
Surface water is treated as ONE integrated source-water dataset.
River-type and lake/reservoir-type sources are NOT separated.

Development:
    2021-2024

Independent temporal test:
    2025

Strict anti-leakage design
--------------------------
Development is sorted chronologically.

Within 2021-2024:

    Earlier 80% time blocks
        -> hyperparameter tuning

    Later 20% time blocks
        -> internal temporal holdout
        -> model-family selection

Inside the tuning period:

    expanding-window temporal CV

For every fold:

    max(training time) < min(validation time)

After model-family selection:

    refit each tuned model on ALL 2021-2024 data

Finally:

    evaluate once on 2025

2025 NEVER participates in:
    - hyperparameter tuning
    - CV
    - model-family selection
    - feature selection
    - preprocessing fitting

Each model is independently tuned.

Primary optimization metric:
    RMSE

Additional metrics:
    R2
    MAE

Input
-----
V1 Reference WQI workbook:

    SW_02_reference_WQI_primary.xlsx

Required sheets:
    WQI_dev
    WQI_2025
    Q_dev
    Q_2025

Features
--------
Columns beginning with:

    q_

Target
------
Preferred requested target:

    WQI_Game_CRITIC_Entropy_WQM

IMPORTANT:
The current V1 workbook created in this project uses "WQI".

Therefore the code:
    1. first searches for TARGET_COL
    2. if absent, explicitly falls back to "WQI"
    3. prints which target was actually used

It never silently treats two WQI definitions as identical.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
import json
import math
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.model_selection import (
    RandomizedSearchCV
)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    make_scorer
)

import joblib


warnings.filterwarnings(
    "ignore",
    category=UserWarning
)


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "SW_02_reference_WQI_primary.xlsx"
)

OUTPUT_DIR = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "ML"
)

MODEL_DIR = (
    OUTPUT_DIR
    / "models"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "SW_04_ML_surrogate_results.xlsx"
)


# =============================================================================
# User-requested settings
# =============================================================================

TARGET_COL = "WQI_Game_CRITIC_Entropy_WQM"

FEATURE_PREFIX = "q_"

TEST_SIZE = 0.20

RANDOM_STATE = 42

CV_SPLITS = 5

N_ITER_SEARCH = 30


# =============================================================================
# Hyperparameter optimization
# =============================================================================

DO_HYPERPARAMETER_OPTIMIZATION = True


# =============================================================================
# Metric used during RandomizedSearchCV
# =============================================================================

PRIMARY_TUNING_METRIC = "RMSE"


# =============================================================================
# Optional models
# =============================================================================

USE_XGBOOST = True

USE_LIGHTGBM = True


# =============================================================================
# Number of parallel jobs
# =============================================================================

N_JOBS = -1


# =============================================================================
# 2. OPTIONAL MODEL IMPORTS
# =============================================================================

HAS_XGBOOST = False
HAS_LIGHTGBM = False


if USE_XGBOOST:

    try:

        from xgboost import XGBRegressor

        HAS_XGBOOST = True

    except ImportError:

        print(
            "XGBoost not installed -> skipped."
        )


if USE_LIGHTGBM:

    try:

        from lightgbm import LGBMRegressor

        HAS_LIGHTGBM = True

    except ImportError:

        print(
            "LightGBM not installed -> skipped."
        )


# =============================================================================
# 3. BASIC METRICS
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
# RMSE scorer
#
# sklearn maximizes scores, therefore greater_is_better=False
# =============================================================================

RMSE_SCORER = make_scorer(
    rmse,
    greater_is_better=False
)


SCORING = {

    "RMSE":
        RMSE_SCORER,

    "R2":
        "r2",

    "MAE":
        "neg_mean_absolute_error"
}


# =============================================================================
# 4. READ V1 WQI WORKBOOK
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ V1 REFERENCE WQI DATA"
)

print(
    "=" * 80
)


if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Input file not found:\n"
        f"{INPUT_FILE}"
    )


wqi_dev = pd.read_excel(
    INPUT_FILE,
    sheet_name="WQI_dev"
)

wqi_2025 = pd.read_excel(
    INPUT_FILE,
    sheet_name="WQI_2025"
)

q_dev = pd.read_excel(
    INPUT_FILE,
    sheet_name="Q_dev"
)

q_2025 = pd.read_excel(
    INPUT_FILE,
    sheet_name="Q_2025"
)


print(
    f"Development WQI records: "
    f"{len(wqi_dev)}"
)

print(
    f"2025 records: "
    f"{len(wqi_2025)}"
)


# =============================================================================
# 5. TARGET RESOLUTION
# =============================================================================

def resolve_target_column(
    df,
    requested_target,
    dataset_name
):

    if requested_target in df.columns:

        print(
            f"{dataset_name}: "
            f"using requested target "
            f"'{requested_target}'"
        )

        return requested_target


    # ---------------------------------------------------------
    # V1 Reference WQI generated by previous script
    # ---------------------------------------------------------

    fallback_candidates = [

        "WQI",

        "WQI_v1"
    ]


    for fallback in fallback_candidates:

        if fallback in df.columns:

            print(
                f"\nWARNING [{dataset_name}]"
            )

            print(
                f"Requested target "
                f"'{requested_target}' "
                f"was NOT found."
            )

            print(
                f"Using V1 Reference-WQI column "
                f"'{fallback}' instead."
            )

            return fallback


    raise KeyError(
        f"No valid target column found "
        f"in {dataset_name}."
    )


TARGET_DEV_SOURCE = resolve_target_column(

    wqi_dev,

    TARGET_COL,

    "Development"
)


TARGET_2025_SOURCE = resolve_target_column(

    wqi_2025,

    TARGET_COL,

    "2025"
)


# =============================================================================
# 6. FEATURE COLUMNS
# =============================================================================

feature_cols_dev = [

    c

    for c in q_dev.columns

    if str(c).startswith(
        FEATURE_PREFIX
    )
]


feature_cols_2025 = [

    c

    for c in q_2025.columns

    if str(c).startswith(
        FEATURE_PREFIX
    )
]


if len(
    feature_cols_dev
) == 0:

    raise ValueError(
        "No q_ feature columns found."
    )


if set(
    feature_cols_dev
) != set(
    feature_cols_2025
):

    raise ValueError(
        "Development and 2025 "
        "feature sets differ."
    )


FEATURE_COLS = (
    feature_cols_dev
)


print(
    "\n"
    + "=" * 80
)

print(
    "FEATURE SET"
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
# 7. MERGE Q FEATURES WITH WQI / METADATA
# =============================================================================

if "record_id" not in q_dev.columns:

    raise KeyError(
        "Q_dev has no record_id."
    )


if "record_id" not in wqi_dev.columns:

    raise KeyError(
        "WQI_dev has no record_id."
    )


if "record_id" not in q_2025.columns:

    raise KeyError(
        "Q_2025 has no record_id."
    )


if "record_id" not in wqi_2025.columns:

    raise KeyError(
        "WQI_2025 has no record_id."
    )


META_COLS = [

    "record_id",
    "年份",
    "采样时间",
    "水源地名称",
    "水源地类型",
    "行政区",
    "区县"
]


META_COLS_DEV = [

    c

    for c in META_COLS

    if c in wqi_dev.columns
]


META_COLS_2025 = [

    c

    for c in META_COLS

    if c in wqi_2025.columns
]


dev_meta = wqi_dev[
    META_COLS_DEV
    + [
        TARGET_DEV_SOURCE
    ]
].copy()


test_meta = wqi_2025[
    META_COLS_2025
    + [
        TARGET_2025_SOURCE
    ]
].copy()


# Standard internal target name
dev_meta = dev_meta.rename(
    columns={
        TARGET_DEV_SOURCE:
            "__TARGET__"
    }
)


test_meta = test_meta.rename(
    columns={
        TARGET_2025_SOURCE:
            "__TARGET__"
    }
)


dev_data = q_dev[
    [
        "record_id"
    ]
    + FEATURE_COLS
].merge(

    dev_meta,

    on="record_id",

    how="inner",

    validate="one_to_one"
)


test_data = q_2025[
    [
        "record_id"
    ]
    + FEATURE_COLS
].merge(

    test_meta,

    on="record_id",

    how="inner",

    validate="one_to_one"
)


if len(
    dev_data
) != len(
    wqi_dev
):

    raise ValueError(
        "Development merge lost records."
    )


if len(
    test_data
) != len(
    wqi_2025
):

    raise ValueError(
        "2025 merge lost records."
    )


# =============================================================================
# 8. NUMERIC QC
# =============================================================================

for col in FEATURE_COLS:

    dev_data[
        col
    ] = pd.to_numeric(
        dev_data[
            col
        ],
        errors="coerce"
    )

    test_data[
        col
    ] = pd.to_numeric(
        test_data[
            col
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


test_data[
    "__TARGET__"
] = pd.to_numeric(
    test_data[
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
        "Development feature matrix "
        "contains missing values."
    )


if (
    test_data[
        FEATURE_COLS
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "2025 feature matrix "
        "contains missing values."
    )


if dev_data[
    "__TARGET__"
].isna().any():

    raise ValueError(
        "Development target contains missing."
    )


if test_data[
    "__TARGET__"
].isna().any():

    raise ValueError(
        "2025 target contains missing."
    )


# =============================================================================
# 9. BUILD STRICT TEMPORAL KEY
# =============================================================================

def build_time_key(
    data,
    dataset_name
):

    # ---------------------------------------------------------
    # Preferred:
    # actual sampling date
    # ---------------------------------------------------------

    if "采样时间" in data.columns:

        parsed_time = pd.to_datetime(
            data[
                "采样时间"
            ],
            errors="coerce"
        )


        valid_fraction = (
            parsed_time
            .notna()
            .mean()
        )


        unique_dates = (
            parsed_time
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
                f"{dataset_name}: "
                f"time key = sampling date"
            )

            print(
                f"Unique sampling dates = "
                f"{unique_dates}"
            )


            return (
                parsed_time
                .dt.normalize()
            )


    # ---------------------------------------------------------
    # Fallback:
    # year
    # ---------------------------------------------------------

    if "年份" not in data.columns:

        raise ValueError(
            "Neither usable sampling time "
            "nor year is available."
        )


    year = pd.to_numeric(
        data[
            "年份"
        ],
        errors="coerce"
    )


    print(
        f"{dataset_name}: "
        f"time key fallback = year"
    )


    return pd.to_datetime(
        year.astype(
            "Int64"
        ).astype(
            str
        )
        + "-01-01",
        errors="coerce"
    )


dev_data[
    "__TIME__"
] = build_time_key(
    dev_data,
    "Development"
)


test_data[
    "__TIME__"
] = build_time_key(
    test_data,
    "2025"
)


if dev_data[
    "__TIME__"
].isna().any():

    raise ValueError(
        "Development contains invalid "
        "time values."
    )


if test_data[
    "__TIME__"
].isna().any():

    raise ValueError(
        "2025 contains invalid "
        "time values."
    )


# =============================================================================
# 10. SORT STRICTLY BY TIME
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


test_data = (

    test_data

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
# 11. DEVELOPMENT vs 2025 TEMPORAL CHECK
# =============================================================================

dev_latest = (
    dev_data[
        "__TIME__"
    ].max()
)


test_earliest = (
    test_data[
        "__TIME__"
    ].min()
)


print(
    "\n"
    + "=" * 80
)

print(
    "TEMPORAL LEAKAGE QC"
)

print(
    "=" * 80
)


print(
    "Latest development time:",
    dev_latest
)

print(
    "Earliest 2025 time:",
    test_earliest
)


if not (
    dev_latest
    < test_earliest
):

    raise ValueError(
        "Temporal leakage risk: "
        "development overlaps 2025."
    )


print(
    "PASS: all development observations "
    "precede the independent test."
)


# =============================================================================
# 12. DEVELOPMENT INTERNAL TEMPORAL HOLDOUT
#
# First 80% unique times:
#       model tuning
#
# Last 20% unique times:
#       internal temporal holdout
# =============================================================================

unique_times = np.array(
    sorted(
        dev_data[
            "__TIME__"
        ].unique()
    )
)


n_unique_times = len(
    unique_times
)


if n_unique_times < 3:

    raise ValueError(
        "Too few unique time points "
        "for temporal validation."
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


tuning_times = (
    unique_times[
        :n_tuning_times
    ]
)


holdout_times = (
    unique_times[
        n_tuning_times:
    ]
)


tuning_cutoff = (
    tuning_times[-1]
)


holdout_start = (
    holdout_times[0]
)


tune_mask = (
    dev_data[
        "__TIME__"
    ]
    <= tuning_cutoff
)


holdout_mask = (
    dev_data[
        "__TIME__"
    ]
    >= holdout_start
)


tune_data = (
    dev_data.loc[
        tune_mask
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


holdout_data = (
    dev_data.loc[
        holdout_mask
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


# Strict leakage assertion
if not (
    tune_data[
        "__TIME__"
    ].max()

    <

    holdout_data[
        "__TIME__"
    ].min()
):

    raise ValueError(
        "Internal temporal holdout leakage."
    )


print(
    "\n"
    + "=" * 80
)

print(
    "INTERNAL TEMPORAL HOLDOUT"
)

print(
    "=" * 80
)


print(
    f"Tuning N = "
    f"{len(tune_data)}"
)


print(
    f"Internal holdout N = "
    f"{len(holdout_data)}"
)


print(
    "Tuning period:"
)

print(
    tune_data[
        "__TIME__"
    ].min(),
    "->",
    tune_data[
        "__TIME__"
    ].max()
)


print(
    "Holdout period:"
)

print(
    holdout_data[
        "__TIME__"
    ].min(),
    "->",
    holdout_data[
        "__TIME__"
    ].max()
)


# =============================================================================
# 13. EXPANDING-WINDOW TEMPORAL CV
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


    max_possible_splits = (
        len(times)
        - 1
    )


    actual_splits = min(
        n_splits,
        max_possible_splits
    )


    if actual_splits < 2:

        raise ValueError(
            "Insufficient unique time groups "
            "for temporal CV."
        )


    # ---------------------------------------------------------
    # Divide unique time points into:
    #
    # block 0 -> initial training
    # block 1 -> validation fold 1
    # ...
    # ---------------------------------------------------------

    blocks = np.array_split(
        times,
        actual_splits + 1
    )


    cv = []

    fold_rows = []


    for fold in range(
        actual_splits
    ):

        train_times = np.concatenate(
            blocks[
                :fold + 1
            ]
        )


        val_times = (
            blocks[
                fold + 1
            ]
        )


        train_idx = np.where(
            data[
                "__TIME__"
            ].isin(
                train_times
            )
        )[0]


        val_idx = np.where(
            data[
                "__TIME__"
            ].isin(
                val_times
            )
        )[0]


        if (
            len(train_idx) == 0
            or
            len(val_idx) == 0
        ):

            continue


        train_max = (
            data.loc[
                train_idx,
                "__TIME__"
            ].max()
        )


        val_min = (
            data.loc[
                val_idx,
                "__TIME__"
            ].min()
        )


        # Critical anti-leakage rule
        if not (
            train_max
            < val_min
        ):

            raise ValueError(
                f"Temporal leakage detected "
                f"in fold {fold + 1}"
            )


        cv.append(
            (
                train_idx,
                val_idx
            )
        )


        fold_rows.append({

            "fold":
                fold + 1,

            "train_N":
                len(
                    train_idx
                ),

            "validation_N":
                len(
                    val_idx
                ),

            "train_start":
                data.loc[
                    train_idx,
                    "__TIME__"
                ].min(),

            "train_end":
                train_max,

            "validation_start":
                val_min,

            "validation_end":
                data.loc[
                    val_idx,
                    "__TIME__"
                ].max()
        })


    if len(
        cv
    ) < 2:

        raise ValueError(
            "Fewer than two valid "
            "temporal CV folds."
        )


    return (
        cv,
        pd.DataFrame(
            fold_rows
        )
    )


temporal_cv, cv_summary = (
    make_expanding_time_cv(

        tune_data,

        CV_SPLITS
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "EXPANDING-WINDOW TEMPORAL CV"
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
# 14. MATRICES
# =============================================================================

X_tune = (
    tune_data[
        FEATURE_COLS
    ]
    .copy()
)


y_tune = (
    tune_data[
        "__TARGET__"
    ]
    .copy()
)


X_holdout = (
    holdout_data[
        FEATURE_COLS
    ]
    .copy()
)


y_holdout = (
    holdout_data[
        "__TARGET__"
    ]
    .copy()
)


X_dev_full = (
    dev_data[
        FEATURE_COLS
    ]
    .copy()
)


y_dev_full = (
    dev_data[
        "__TARGET__"
    ]
    .copy()
)


X_2025 = (
    test_data[
        FEATURE_COLS
    ]
    .copy()
)


y_2025 = (
    test_data[
        "__TARGET__"
    ]
    .copy()
)


# =============================================================================
# 15. MODEL DEFINITIONS
#
# Every model has its OWN hyperparameter space.
# =============================================================================

models = {}


# -----------------------------------------------------------------------------
# Random Forest
# -----------------------------------------------------------------------------

models[
    "RandomForest"
] = {

    "model":
        RandomForestRegressor(

            random_state=
                RANDOM_STATE,

            n_jobs=
                N_JOBS
        ),

    "params": {

        "n_estimators":
            [
                300,
                500,
                700,
                900,
                1200
            ],

        "max_depth":
            [
                None,
                4,
                6,
                8,
                10,
                14,
                20
            ],

        "min_samples_split":
            [
                2,
                4,
                6,
                10,
                15
            ],

        "min_samples_leaf":
            [
                1,
                2,
                3,
                5,
                8
            ],

        "max_features":
            [
                1.0,
                "sqrt",
                0.5,
                0.7
            ],

        "bootstrap":
            [
                True,
                False
            ]
    }
}


# -----------------------------------------------------------------------------
# Extra Trees
# -----------------------------------------------------------------------------

models[
    "ExtraTrees"
] = {

    "model":
        ExtraTreesRegressor(

            random_state=
                RANDOM_STATE,

            n_jobs=
                N_JOBS
        ),

    "params": {

        "n_estimators":
            [
                300,
                500,
                700,
                900,
                1200
            ],

        "max_depth":
            [
                None,
                4,
                6,
                8,
                10,
                14,
                20
            ],

        "min_samples_split":
            [
                2,
                4,
                6,
                10
            ],

        "min_samples_leaf":
            [
                1,
                2,
                3,
                5
            ],

        "max_features":
            [
                1.0,
                "sqrt",
                0.5,
                0.7
            ],

        "bootstrap":
            [
                False,
                True
            ]
    }
}


# -----------------------------------------------------------------------------
# Gradient Boosting
# -----------------------------------------------------------------------------

models[
    "GradientBoosting"
] = {

    "model":
        GradientBoostingRegressor(

            random_state=
                RANDOM_STATE
        ),

    "params": {

        "n_estimators":
            [
                100,
                200,
                300,
                500,
                800
            ],

        "learning_rate":
            [
                0.01,
                0.03,
                0.05,
                0.08,
                0.10
            ],

        "max_depth":
            [
                2,
                3,
                4,
                5
            ],

        "min_samples_split":
            [
                2,
                4,
                6,
                10
            ],

        "min_samples_leaf":
            [
                1,
                2,
                4,
                6
            ],

        "subsample":
            [
                0.6,
                0.7,
                0.8,
                0.9,
                1.0
            ],

        "max_features":
            [
                None,
                "sqrt",
                0.7
            ]
    }
}


# -----------------------------------------------------------------------------
# Histogram Gradient Boosting
# -----------------------------------------------------------------------------

models[
    "HistGradientBoosting"
] = {

    "model":
        HistGradientBoostingRegressor(

            random_state=
                RANDOM_STATE
        ),

    "params": {

        "learning_rate":
            [
                0.01,
                0.03,
                0.05,
                0.08,
                0.10
            ],

        "max_iter":
            [
                100,
                200,
                300,
                500,
                800
            ],

        "max_leaf_nodes":
            [
                7,
                15,
                31,
                63
            ],

        "max_depth":
            [
                None,
                3,
                5,
                7
            ],

        "min_samples_leaf":
            [
                10,
                20,
                30,
                50
            ],

        "l2_regularization":
            [
                0,
                0.1,
                1,
                5,
                10
            ]
    }
}


# =============================================================================
# 16. XGBOOST
# =============================================================================

if HAS_XGBOOST:

    models[
        "XGBoost"
    ] = {

        "model":
            XGBRegressor(

                objective=
                    "reg:squarederror",

                random_state=
                    RANDOM_STATE,

                n_jobs=
                    1,

                tree_method=
                    "hist"
            ),

        "params": {

            "n_estimators":
                [
                    200,
                    400,
                    600,
                    800,
                    1000
                ],

            "max_depth":
                [
                    2,
                    3,
                    4,
                    5,
                    6
                ],

            "learning_rate":
                [
                    0.01,
                    0.03,
                    0.05,
                    0.08,
                    0.10
                ],

            "min_child_weight":
                [
                    1,
                    2,
                    3,
                    5,
                    8
                ],

            "subsample":
                [
                    0.6,
                    0.7,
                    0.8,
                    0.9,
                    1.0
                ],

            "colsample_bytree":
                [
                    0.5,
                    0.6,
                    0.7,
                    0.8,
                    0.9,
                    1.0
                ],

            "reg_alpha":
                [
                    0,
                    0.001,
                    0.01,
                    0.1,
                    1
                ],

            "reg_lambda":
                [
                    0.1,
                    0.5,
                    1,
                    2,
                    5,
                    10
                ]
        }
    }


# =============================================================================
# 17. LIGHTGBM
# =============================================================================

if HAS_LIGHTGBM:

    models[
        "LightGBM"
    ] = {

        "model":
            LGBMRegressor(

                objective=
                    "regression",

                random_state=
                    RANDOM_STATE,

                n_jobs=
                    1,

                verbosity=
                    -1
            ),

        "params": {

            "n_estimators":
                [
                    200,
                    400,
                    600,
                    800,
                    1000
                ],

            "learning_rate":
                [
                    0.01,
                    0.03,
                    0.05,
                    0.08,
                    0.10
                ],

            "num_leaves":
                [
                    7,
                    15,
                    31,
                    63
                ],

            "max_depth":
                [
                    -1,
                    3,
                    5,
                    7,
                    10
                ],

            "min_child_samples":
                [
                    10,
                    20,
                    30,
                    50
                ],

            "subsample":
                [
                    0.6,
                    0.7,
                    0.8,
                    0.9,
                    1.0
                ],

            "colsample_bytree":
                [
                    0.5,
                    0.6,
                    0.7,
                    0.8,
                    0.9,
                    1.0
                ],

            "reg_alpha":
                [
                    0,
                    0.001,
                    0.01,
                    0.1,
                    1
                ],

            "reg_lambda":
                [
                    0,
                    0.1,
                    0.5,
                    1,
                    5,
                    10
                ]
        }
    }


# =============================================================================
# 18. PARAMETER-SPACE SIZE
# =============================================================================

def parameter_space_size(
    params
):

    size = 1


    for values in params.values():

        size *= len(
            values
        )


    return size


# =============================================================================
# 19. MODEL TUNING
# =============================================================================

best_estimators = {}

best_params_rows = []

holdout_performance_rows = []

search_result_frames = []


print(
    "\n"
    + "=" * 80
)

print(
    "INDEPENDENT HYPERPARAMETER OPTIMIZATION"
)

print(
    "=" * 80
)


for model_name, config in models.items():

    print(
        "\n"
        + "-" * 80
    )

    print(
        f"MODEL: {model_name}"
    )

    print(
        "-" * 80
    )


    base_model = (
        config[
            "model"
        ]
    )


    param_space = (
        config[
            "params"
        ]
    )


    if DO_HYPERPARAMETER_OPTIMIZATION:

        total_space = (
            parameter_space_size(
                param_space
            )
        )


        actual_n_iter = min(
            N_ITER_SEARCH,
            total_space
        )


        print(
            f"Parameter combinations: "
            f"{total_space}"
        )

        print(
            f"RandomizedSearch iterations: "
            f"{actual_n_iter}"
        )


        search = RandomizedSearchCV(

            estimator=
                base_model,

            param_distributions=
                param_space,

            n_iter=
                actual_n_iter,

            scoring=
                SCORING,

            refit=
                PRIMARY_TUNING_METRIC,

            cv=
                temporal_cv,

            random_state=
                RANDOM_STATE,

            n_jobs=
                N_JOBS,

            verbose=
                1,

            return_train_score=
                True
        )


        search.fit(
            X_tune,
            y_tune
        )


        best_model = (
            search.best_estimator_
        )


        best_params = (
            search.best_params_
        )


        best_cv_rmse = (
            -search.best_score_
        )


        print(
            "Best temporal-CV RMSE:",
            best_cv_rmse
        )


        print(
            "Best parameters:"
        )

        print(
            best_params
        )


        # -----------------------------------------------------
        # Save full CV search history
        # -----------------------------------------------------

        cv_result = pd.DataFrame(
            search.cv_results_
        )


        keep_cols = [

            c

            for c in cv_result.columns

            if (

                c.startswith(
                    "param_"
                )

                or

                c in [

                    "mean_test_RMSE",
                    "std_test_RMSE",

                    "mean_test_R2",
                    "std_test_R2",

                    "mean_test_MAE",
                    "std_test_MAE",

                    "mean_train_RMSE",
                    "mean_train_R2",

                    "rank_test_RMSE"
                ]
            )
        ]


        cv_result = (
            cv_result[
                keep_cols
            ]
            .copy()
        )


        # Convert negative sklearn scores
        if "mean_test_RMSE" in cv_result:

            cv_result[
                "CV_RMSE"
            ] = (
                -cv_result[
                    "mean_test_RMSE"
                ]
            )


        if "mean_test_MAE" in cv_result:

            cv_result[
                "CV_MAE"
            ] = (
                -cv_result[
                    "mean_test_MAE"
                ]
            )


        cv_result.insert(
            0,
            "model",
            model_name
        )


        search_result_frames.append(
            cv_result
        )


    else:

        print(
            "Hyperparameter optimization disabled."
        )


        best_model = clone(
            base_model
        )


        best_model.fit(
            X_tune,
            y_tune
        )


        best_params = (
            best_model.get_params()
        )


        best_cv_rmse = np.nan


    # -------------------------------------------------------------------------
    # INTERNAL TEMPORAL HOLDOUT
    #
    # This time block did NOT participate in hyperparameter tuning.
    # -------------------------------------------------------------------------

    holdout_pred = (
        best_model.predict(
            X_holdout
        )
    )


    holdout_metrics = (
        calculate_metrics(
            y_holdout,
            holdout_pred
        )
    )


    print(
        "\nInternal temporal holdout:"
    )


    print(
        f"R2   = "
        f"{holdout_metrics['R2']:.6f}"
    )

    print(
        f"RMSE = "
        f"{holdout_metrics['RMSE']:.6f}"
    )

    print(
        f"MAE  = "
        f"{holdout_metrics['MAE']:.6f}"
    )


    best_estimators[
        model_name
    ] = (
        best_model
    )


    best_params_rows.append({

        "model":
            model_name,

        "best_CV_RMSE":
            best_cv_rmse,

        "best_params":
            json.dumps(
                best_params,
                ensure_ascii=False,
                default=str
            )
    })


    holdout_performance_rows.append({

        "model":
            model_name,

        "R2":
            holdout_metrics[
                "R2"
            ],

        "RMSE":
            holdout_metrics[
                "RMSE"
            ],

        "MAE":
            holdout_metrics[
                "MAE"
            ]
    })


# =============================================================================
# 20. MODEL FAMILY SELECTION
#
# IMPORTANT:
# Selection is based ONLY on development internal temporal holdout.
#
# 2025 is still untouched.
# =============================================================================

holdout_performance = pd.DataFrame(
    holdout_performance_rows
)


holdout_performance = (

    holdout_performance

    .sort_values(
        [
            "RMSE",
            "MAE"
        ],
        ascending=[
            True,
            True
        ]
    )

    .reset_index(
        drop=True
    )
)


holdout_performance[
    "internal_rank"
] = (

    np.arange(
        1,
        len(
            holdout_performance
        )
        + 1
    )
)


SELECTED_MODEL_NAME = (

    holdout_performance
    .iloc[
        0
    ][
        "model"
    ]
)


print(
    "\n"
    + "=" * 80
)

print(
    "MODEL FAMILY SELECTION"
)

print(
    "=" * 80
)


print(
    holdout_performance.to_string(
        index=False
    )
)


print(
    "\nSelected BEFORE viewing 2025:"
)

print(
    SELECTED_MODEL_NAME
)


# =============================================================================
# 21. REFIT EACH TUNED MODEL ON ALL 2021-2024
#
# Hyperparameters remain frozen.
# =============================================================================

final_models = {}

dev_performance_rows = []

test_performance_rows = []


predictions_dev = (
    dev_data[
        [
            "record_id",
            "__TIME__",
            "__TARGET__"
        ]
    ]
    .copy()
)


predictions_2025 = (
    test_data[
        [
            "record_id",
            "__TIME__",
            "__TARGET__"
        ]
    ]
    .copy()
)


predictions_dev = predictions_dev.rename(
    columns={
        "__TARGET__":
            "observed"
    }
)


predictions_2025 = predictions_2025.rename(
    columns={
        "__TARGET__":
            "observed"
    }
)


print(
    "\n"
    + "=" * 80
)

print(
    "REFIT ON FULL 2021-2024 AND EVALUATE 2025"
)

print(
    "=" * 80
)


for model_name, tuned_model in best_estimators.items():

    print(
        f"\nFinal fitting: {model_name}"
    )


    # ---------------------------------------------------------
    # Freeze selected hyperparameters
    # ---------------------------------------------------------

    final_model = clone(
        tuned_model
    )


    # ---------------------------------------------------------
    # Refit on ALL development data
    # ---------------------------------------------------------

    final_model.fit(
        X_dev_full,
        y_dev_full
    )


    final_models[
        model_name
    ] = (
        final_model
    )


    # ---------------------------------------------------------
    # Development prediction
    # ---------------------------------------------------------

    dev_pred = (
        final_model.predict(
            X_dev_full
        )
    )


    dev_metrics = (
        calculate_metrics(
            y_dev_full,
            dev_pred
        )
    )


    # ---------------------------------------------------------
    # Independent 2025 prediction
    # ---------------------------------------------------------

    pred_2025 = (
        final_model.predict(
            X_2025
        )
    )


    metrics_2025 = (
        calculate_metrics(
            y_2025,
            pred_2025
        )
    )


    print(
        "2025 independent:"
    )


    print(
        f"R2   = "
        f"{metrics_2025['R2']:.6f}"
    )

    print(
        f"RMSE = "
        f"{metrics_2025['RMSE']:.6f}"
    )

    print(
        f"MAE  = "
        f"{metrics_2025['MAE']:.6f}"
    )


    dev_performance_rows.append({

        "model":
            model_name,

        "R2":
            dev_metrics[
                "R2"
            ],

        "RMSE":
            dev_metrics[
                "RMSE"
            ],

        "MAE":
            dev_metrics[
                "MAE"
            ]
    })


    test_performance_rows.append({

        "model":
            model_name,

        "R2":
            metrics_2025[
                "R2"
            ],

        "RMSE":
            metrics_2025[
                "RMSE"
            ],

        "MAE":
            metrics_2025[
                "MAE"
            ],

        "selected_before_2025":
            (
                model_name
                ==
                SELECTED_MODEL_NAME
            )
    })


    predictions_dev[
        f"pred_{model_name}"
    ] = (
        dev_pred
    )


    predictions_2025[
        f"pred_{model_name}"
    ] = (
        pred_2025
    )


    # ---------------------------------------------------------
    # Save model
    # ---------------------------------------------------------

    joblib.dump(

        final_model,

        MODEL_DIR
        / f"{model_name}_final.joblib"
    )


# =============================================================================
# 22. FINAL PERFORMANCE TABLES
# =============================================================================

dev_performance = pd.DataFrame(
    dev_performance_rows
)


test_performance = pd.DataFrame(
    test_performance_rows
)


test_performance = (

    test_performance

    .sort_values(
        "RMSE"
    )

    .reset_index(
        drop=True
    )
)


# =============================================================================
# Important:
#
# DO NOT select the best model here using 2025.
#
# selected model remains the one chosen from the
# internal temporal holdout.
# =============================================================================

selected_2025 = (

    test_performance.loc[
        test_performance[
            "model"
        ]
        .eq(
            SELECTED_MODEL_NAME
        )
    ]
)


print(
    "\n"
    + "=" * 80
)

print(
    "FINAL INDEPENDENT 2025 RESULTS"
)

print(
    "=" * 80
)


print(
    test_performance.to_string(
        index=False
    )
)


print(
    "\nIMPORTANT:"
)

print(
    "The selected model remains:"
)

print(
    SELECTED_MODEL_NAME
)

print(
    "It was selected BEFORE evaluating 2025."
)


# =============================================================================
# 23. SAVE SELECTED MODEL SEPARATELY
# =============================================================================

selected_model = (
    final_models[
        SELECTED_MODEL_NAME
    ]
)


joblib.dump(

    selected_model,

    MODEL_DIR
    / "SELECTED_SW_ML_MODEL.joblib"
)


# =============================================================================
# 24. FEATURE TABLE
# =============================================================================

feature_table = pd.DataFrame({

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
        ]
})


# =============================================================================
# 25. BEST PARAMETERS TABLE
# =============================================================================

best_params_table = pd.DataFrame(
    best_params_rows
)


# =============================================================================
# 26. ALL SEARCH RESULTS
# =============================================================================

if len(
    search_result_frames
) > 0:

    search_results_all = pd.concat(
        search_result_frames,
        ignore_index=True
    )

else:

    search_results_all = pd.DataFrame()


# =============================================================================
# 27. DATASET SUMMARY
# =============================================================================

dataset_summary = pd.DataFrame(
    [

        {
            "dataset":
                "Hyperparameter_tuning",

            "N":
                len(
                    tune_data
                ),

            "time_start":
                tune_data[
                    "__TIME__"
                ].min(),

            "time_end":
                tune_data[
                    "__TIME__"
                ].max(),

            "role":
                (
                    "Independent hyperparameter "
                    "optimization for each model"
                )
        },

        {
            "dataset":
                "Internal_temporal_holdout",

            "N":
                len(
                    holdout_data
                ),

            "time_start":
                holdout_data[
                    "__TIME__"
                ].min(),

            "time_end":
                holdout_data[
                    "__TIME__"
                ].max(),

            "role":
                (
                    "Model-family selection only; "
                    "not used in tuning"
                )
        },

        {
            "dataset":
                "Full_development",

            "N":
                len(
                    dev_data
                ),

            "time_start":
                dev_data[
                    "__TIME__"
                ].min(),

            "time_end":
                dev_data[
                    "__TIME__"
                ].max(),

            "role":
                (
                    "Final refit after model "
                    "and hyperparameters frozen"
                )
        },

        {
            "dataset":
                "Independent_2025",

            "N":
                len(
                    test_data
                ),

            "time_start":
                test_data[
                    "__TIME__"
                ].min(),

            "time_end":
                test_data[
                    "__TIME__"
                ].max(),

            "role":
                (
                    "Independent temporal test only"
                )
        }
    ]
)


# =============================================================================
# 28. METHODS CONFIG
# =============================================================================

methods_config = pd.DataFrame(
    [

        {
            "item":
                "Surface-water grouping",

            "value":
                (
                    "All surface-water source sites "
                    "modeled jointly; no river/lake split"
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
                "Actual development target",

            "value":
                TARGET_DEV_SOURCE
        },

        {
            "item":
                "Actual 2025 target",

            "value":
                TARGET_2025_SOURCE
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
                "Development years",

            "value":
                "2021-2024"
        },

        {
            "item":
                "Independent test",

            "value":
                "2025"
        },

        {
            "item":
                "Internal temporal holdout",

            "value":
                TEST_SIZE
        },

        {
            "item":
                "Requested CV splits",

            "value":
                CV_SPLITS
        },

        {
            "item":
                "Actual CV splits",

            "value":
                len(
                    temporal_cv
                )
        },

        {
            "item":
                "CV design",

            "value":
                "Expanding-window temporal CV"
        },

        {
            "item":
                "Hyperparameter search",

            "value":
                "RandomizedSearchCV independently per model"
        },

        {
            "item":
                "Search iterations",

            "value":
                N_ITER_SEARCH
        },

        {
            "item":
                "Primary tuning metric",

            "value":
                PRIMARY_TUNING_METRIC
        },

        {
            "item":
                "Model-family selection",

            "value":
                (
                    "Lowest RMSE on development "
                    "internal temporal holdout"
                )
        },

        {
            "item":
                "Selected model",

            "value":
                SELECTED_MODEL_NAME
        },

        {
            "item":
                "2025 role",

            "value":
                (
                    "Independent evaluation only; "
                    "never used for tuning or selection"
                )
        }
    ]
)


# =============================================================================
# 29. SAVE EXCEL
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE ML RESULTS"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    # -------------------------------------------------------------------------
    # Main performance
    # -------------------------------------------------------------------------

    holdout_performance.to_excel(
        writer,
        sheet_name="Internal_holdout",
        index=False
    )


    dev_performance.to_excel(
        writer,
        sheet_name="Full_dev_performance",
        index=False
    )


    test_performance.to_excel(
        writer,
        sheet_name="Independent_2025",
        index=False
    )


    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------

    best_params_table.to_excel(
        writer,
        sheet_name="Best_parameters",
        index=False
    )


    # -------------------------------------------------------------------------
    # Temporal CV proof
    # -------------------------------------------------------------------------

    cv_summary.to_excel(
        writer,
        sheet_name="Temporal_CV_folds",
        index=False
    )


    # -------------------------------------------------------------------------
    # Dataset split proof
    # -------------------------------------------------------------------------

    dataset_summary.to_excel(
        writer,
        sheet_name="Dataset_split",
        index=False
    )


    # -------------------------------------------------------------------------
    # Features
    # -------------------------------------------------------------------------

    feature_table.to_excel(
        writer,
        sheet_name="Features",
        index=False
    )


    # -------------------------------------------------------------------------
    # Predictions
    # -------------------------------------------------------------------------

    predictions_dev.to_excel(
        writer,
        sheet_name="Predictions_dev",
        index=False
    )


    predictions_2025.to_excel(
        writer,
        sheet_name="Predictions_2025",
        index=False
    )


    # -------------------------------------------------------------------------
    # Search results
    # -------------------------------------------------------------------------

    if len(
        search_results_all
    ) > 0:

        search_results_all.to_excel(
            writer,
            sheet_name="Search_results",
            index=False
        )


    # -------------------------------------------------------------------------
    # Configuration
    # -------------------------------------------------------------------------

    methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 30. SAVE CSV
# =============================================================================

holdout_performance.to_csv(

    OUTPUT_DIR
    / "SW_ML_internal_holdout.csv",

    index=False,

    encoding="utf-8-sig"
)


test_performance.to_csv(

    OUTPUT_DIR
    / "SW_ML_2025_performance.csv",

    index=False,

    encoding="utf-8-sig"
)


predictions_2025.to_csv(

    OUTPUT_DIR
    / "SW_ML_2025_predictions.csv",

    index=False,

    encoding="utf-8-sig"
)


# =============================================================================
# 31. FINAL REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "ML PIPELINE COMPLETED"
)

print(
    "=" * 80
)


print(
    f"Features: "
    f"{len(FEATURE_COLS)}"
)


print(
    f"Models independently tuned: "
    f"{len(models)}"
)


print(
    f"Selected model: "
    f"{SELECTED_MODEL_NAME}"
)


print(
    "\nSelected model 2025 performance:"
)


print(
    selected_2025.to_string(
        index=False
    )
)


print(
    "\nMain output:"
)

print(
    OUTPUT_FILE
)


print(
    "\nSelected model:"
)

print(
    MODEL_DIR
    / "SELECTED_SW_ML_MODEL.joblib"
)
