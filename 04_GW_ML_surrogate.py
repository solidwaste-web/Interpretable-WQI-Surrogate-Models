# -*- coding: utf-8 -*-

"""
04_GW_ML_surrogate.py
===============================================================================

Groundwater Stage 4
Explainable ML surrogate for the frozen GW Reference WQI

STRICT TEMPORAL DESIGN
----------------------
Development:
    2021-2024

Independent test:
    2025

Because some groundwater development records lack a reliable exact
sampling date, groundwater ML uses YEAR as the temporal unit.

Model tuning window:
    2021-2023

Temporal CV inside tuning window:
    Fold 1:
        train = 2021
        validation = 2022

    Fold 2:
        train = 2021-2022
        validation = 2023

Model-family selection holdout:
    2024

2024 is NOT used for hyperparameter tuning.

After the model family is selected using 2024:
    refit frozen tuned model on all 2021-2024

Only then:
    evaluate 2025.

2025 NEVER determines:
    - hyperparameters
    - model family
    - feature set

TARGET
------
Frozen Stage-2 GW Reference WQI.

FEATURES
--------
All q_ indicators in Q_dev / Q_2025.

Interpretation
--------------
This is a surrogate/reconstruction model of the Reference WQI.
High R2 is expected because the WQI is mathematically constructed
from these q-score constituents.

Feature importance later reflects reconstruction information,
not causal environmental importance.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
import json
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

from sklearn.model_selection import RandomizedSearchCV

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

import joblib


warnings.filterwarnings(
    "ignore",
    category=UserWarning
)


# =============================================================================
# 1. OPTIONAL MODELS
# =============================================================================

HAS_XGB = False
HAS_LGBM = False


try:

    from xgboost import XGBRegressor

    HAS_XGB = True

except Exception:

    pass


try:

    from lightgbm import LGBMRegressor

    HAS_LGBM = True

except Exception:

    pass


# =============================================================================
# 2. PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


INPUT_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_02_reference_WQI_primary.xlsx"
)


OUTPUT_DIR = (
    BASE_DIR
    / "GW_WQI_outputs"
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
    / "GW_04_ML_surrogate_results.xlsx"
)


SELECTED_MODEL_FILE = (
    MODEL_DIR
    / "SELECTED_GW_ML_MODEL.joblib"
)


# =============================================================================
# 3. CONFIGURATION
# =============================================================================

TARGET_COL = "WQI_Game_CRITIC_Entropy_WQM"

FEATURE_PREFIX = "q_"

RANDOM_STATE = 42

N_ITER_SEARCH = 30


TUNING_YEARS = [
    2021,
    2022,
    2023
]


MODEL_SELECTION_YEAR = 2024

INDEPENDENT_TEST_YEAR = 2025


# =============================================================================
# 4. METRICS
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


def metrics(
    y_true,
    y_pred
):

    return {

        "R2":
            float(
                r2_score(
                    y_true,
                    y_pred
                )
            ),

        "RMSE":
            rmse(
                y_true,
                y_pred
            ),

        "MAE":
            float(
                mean_absolute_error(
                    y_true,
                    y_pred
                )
            )
    }


# =============================================================================
# 5. READ DATA
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ GW REFERENCE WQI"
)

print(
    "=" * 80
)


if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Input not found:\n{INPUT_FILE}"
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


# =============================================================================
# 6. TARGET RESOLUTION
# =============================================================================

def resolve_target(
    df,
    requested
):

    if requested in df.columns:

        print(
            f"Using requested target: {requested}"
        )

        return requested


    for candidate in [

        "WQI",
        "WQI_v1"

    ]:

        if candidate in df.columns:

            print(
                "\nWARNING:"
            )

            print(
                f"Requested target "
                f"'{requested}' not found."
            )

            print(
                f"Using frozen GW Reference WQI "
                f"target '{candidate}'."
            )

            return candidate


    raise KeyError(
        "No usable WQI target."
    )


TARGET_DEV = resolve_target(
    wqi_dev,
    TARGET_COL
)


TARGET_TEST = resolve_target(
    wqi_2025,
    TARGET_COL
)


# =============================================================================
# 7. FEATURES
# =============================================================================

FEATURES = [

    c

    for c in q_dev.columns

    if str(c).startswith(
        FEATURE_PREFIX
    )
]


if len(
    FEATURES
) == 0:

    raise ValueError(
        "No q_ features found."
    )


if set(
    FEATURES
) != set(
    [
        c
        for c in q_2025.columns
        if str(c).startswith(
            FEATURE_PREFIX
        )
    ]
):

    raise ValueError(
        "Development and 2025 feature universes differ."
    )


N_FEATURES = (
    len(
        FEATURES
    )
)


print(
    f"\nGW ML features = "
    f"{N_FEATURES}"
)


# =============================================================================
# 8. BUILD MODEL TABLES
# =============================================================================

META_COLS = [

    "record_id",
    "年份",
    "采样时间",
    "水源地名称",
    "行政区",
    "市县",
    "经度",
    "纬度"
]


META_DEV = [

    c

    for c in META_COLS

    if c in wqi_dev.columns
]


META_TEST = [

    c

    for c in META_COLS

    if c in wqi_2025.columns
]


dev_meta = (

    wqi_dev[
        META_DEV
        +
        [
            TARGET_DEV
        ]
    ]

    .copy()

    .rename(
        columns={
            TARGET_DEV:
                "__TARGET__"
        }
    )
)


test_meta = (

    wqi_2025[
        META_TEST
        +
        [
            TARGET_TEST
        ]
    ]

    .copy()

    .rename(
        columns={
            TARGET_TEST:
                "__TARGET__"
        }
    )
)


dev = (

    q_dev[
        [
            "record_id"
        ]
        +
        FEATURES
    ]

    .merge(
        dev_meta,
        on="record_id",
        how="inner",
        validate="one_to_one"
    )
)


test = (

    q_2025[
        [
            "record_id"
        ]
        +
        FEATURES
    ]

    .merge(
        test_meta,
        on="record_id",
        how="inner",
        validate="one_to_one"
    )
)


if len(
    dev
) != len(
    wqi_dev
):

    raise ValueError(
        "Development merge lost records."
    )


if len(
    test
) != len(
    wqi_2025
):

    raise ValueError(
        "2025 merge lost records."
    )


# =============================================================================
# 9. NUMERIC QC
# =============================================================================

for feature in FEATURES:

    dev[
        feature
    ] = pd.to_numeric(
        dev[
            feature
        ],
        errors="coerce"
    )


    test[
        feature
    ] = pd.to_numeric(
        test[
            feature
        ],
        errors="coerce"
    )


dev[
    "__TARGET__"
] = pd.to_numeric(
    dev[
        "__TARGET__"
    ],
    errors="coerce"
)


test[
    "__TARGET__"
] = pd.to_numeric(
    test[
        "__TARGET__"
    ],
    errors="coerce"
)


dev[
    "年份"
] = pd.to_numeric(
    dev[
        "年份"
    ],
    errors="coerce"
).astype(int)


test[
    "年份"
] = pd.to_numeric(
    test[
        "年份"
    ],
    errors="coerce"
).astype(int)


if (
    dev[
        FEATURES
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN remains in development features."
    )


if (
    test[
        FEATURES
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN remains in 2025 features."
    )


if dev[
    "__TARGET__"
].isna().any():

    raise ValueError(
        "NaN in development target."
    )


if test[
    "__TARGET__"
].isna().any():

    raise ValueError(
        "NaN in 2025 target."
    )


# =============================================================================
# 10. STRICT YEAR QC
# =============================================================================

dev_years = set(
    dev[
        "年份"
    ].unique()
)


test_years = set(
    test[
        "年份"
    ].unique()
)


expected_dev = set(
    TUNING_YEARS
    +
    [
        MODEL_SELECTION_YEAR
    ]
)


if dev_years != expected_dev:

    raise ValueError(
        f"Unexpected development years: "
        f"{sorted(dev_years)}"
    )


if test_years != {
    INDEPENDENT_TEST_YEAR
}:

    raise ValueError(
        f"Unexpected test years: "
        f"{sorted(test_years)}"
    )


print(
    "\n"
    + "=" * 80
)

print(
    "STRICT GW TEMPORAL DESIGN"
)

print(
    "=" * 80
)


print(
    f"Tuning years = "
    f"{TUNING_YEARS}"
)


print(
    f"Model-family holdout = "
    f"{MODEL_SELECTION_YEAR}"
)


print(
    f"Independent test = "
    f"{INDEPENDENT_TEST_YEAR}"
)


print(
    "\nDevelopment N by year:"
)


print(

    dev[
        "年份"
    ]

    .value_counts()

    .sort_index()

    .to_string()
)


# =============================================================================
# 11. PARTITION
# =============================================================================

tuning = (

    dev.loc[
        dev[
            "年份"
        ].isin(
            TUNING_YEARS
        )
    ]

    .copy()

    .reset_index(
        drop=True
    )
)


holdout = (

    dev.loc[
        dev[
            "年份"
        ].eq(
            MODEL_SELECTION_YEAR
        )
    ]

    .copy()

    .reset_index(
        drop=True
    )
)


if len(
    tuning
) == 0:

    raise ValueError(
        "Empty tuning dataset."
    )


if len(
    holdout
) == 0:

    raise ValueError(
        "Empty 2024 holdout."
    )


print(
    f"\nTuning N = {len(tuning)}"
)


print(
    f"2024 holdout N = {len(holdout)}"
)


print(
    f"2025 N = {len(test)}"
)


# =============================================================================
# 12. EXPANDING-YEAR CV
# =============================================================================

def make_year_cv(
    data
):

    folds = []

    rows = []


    # -------------------------------------------------------------------------
    # Fold 1:
    # 2021 -> 2022
    # -------------------------------------------------------------------------

    # Fold 2:
    # 2021+2022 -> 2023
    # -------------------------------------------------------------------------

    for fold_number, val_year in enumerate(
        TUNING_YEARS[
            1:
        ],
        start=1
    ):


        train_years = [

            y

            for y in TUNING_YEARS

            if y < val_year
        ]


        train_idx = np.where(

            data[
                "年份"
            ].isin(
                train_years
            )

        )[0]


        validation_idx = np.where(

            data[
                "年份"
            ].eq(
                val_year
            )

        )[0]


        if (
            len(
                train_idx
            ) == 0

            or

            len(
                validation_idx
            ) == 0
        ):

            raise ValueError(
                f"Empty CV fold for "
                f"validation year {val_year}."
            )


        if not (

            data.loc[
                train_idx,
                "年份"
            ].max()

            <

            data.loc[
                validation_idx,
                "年份"
            ].min()
        ):

            raise ValueError(
                "Temporal leakage."
            )


        folds.append(
            (
                train_idx,
                validation_idx
            )
        )


        rows.append({

            "fold":
                fold_number,

            "train_years":
                " | ".join(
                    map(
                        str,
                        train_years
                    )
                ),

            "validation_year":
                val_year,

            "train_N":
                len(
                    train_idx
                ),

            "validation_N":
                len(
                    validation_idx
                )
        })


    return (
        folds,
        pd.DataFrame(
            rows
        )
    )


temporal_cv, cv_design = (
    make_year_cv(
        tuning
    )
)


print(
    "\nTemporal tuning CV:"
)


print(
    cv_design.to_string(
        index=False
    )
)


# =============================================================================
# 13. MODEL DEFINITIONS
# =============================================================================

MODELS = {}


PARAM_DISTRIBUTIONS = {}


# =============================================================================
# Random Forest
# =============================================================================

MODELS[
    "RandomForest"
] = RandomForestRegressor(

    random_state=
        RANDOM_STATE,

    n_jobs=
        -1
)


PARAM_DISTRIBUTIONS[
    "RandomForest"
] = {

    "n_estimators":
        [
            200,
            300,
            500,
            700
        ],

    "max_depth":
        [
            None,
            4,
            6,
            8,
            12,
            16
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

    "max_features":
        [
            1.0,
            "sqrt",
            0.5,
            0.75
        ]
}


# =============================================================================
# Extra Trees
# =============================================================================

MODELS[
    "ExtraTrees"
] = ExtraTreesRegressor(

    random_state=
        RANDOM_STATE,

    n_jobs=
        -1
)


PARAM_DISTRIBUTIONS[
    "ExtraTrees"
] = {

    "n_estimators":
        [
            200,
            300,
            500,
            700
        ],

    "max_depth":
        [
            None,
            4,
            6,
            8,
            12,
            16
        ],

    "min_samples_split":
        [
            2,
            4,
            6
        ],

    "min_samples_leaf":
        [
            1,
            2,
            4
        ],

    "max_features":
        [
            1.0,
            "sqrt",
            0.5,
            0.75
        ]
}


# =============================================================================
# Gradient Boosting
# =============================================================================

MODELS[
    "GradientBoosting"
] = GradientBoostingRegressor(

    random_state=
        RANDOM_STATE
)


PARAM_DISTRIBUTIONS[
    "GradientBoosting"
] = {

    "n_estimators":
        [
            100,
            150,
            200,
            300,
            400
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
            1,
            2,
            3,
            4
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
            0.8,
            1.0
        ],

    "max_features":
        [
            None,
            "sqrt",
            0.5,
            0.75
        ]
}


# =============================================================================
# HistGradientBoosting
# =============================================================================

MODELS[
    "HistGradientBoosting"
] = HistGradientBoostingRegressor(

    random_state=
        RANDOM_STATE
)


PARAM_DISTRIBUTIONS[
    "HistGradientBoosting"
] = {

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
            500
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
            8
        ],

    "min_samples_leaf":
        [
            10,
            20,
            30,
            40
        ],

    "l2_regularization":
        [
            0.0,
            0.1,
            0.5,
            1.0
        ]
}


# =============================================================================
# XGBoost
# =============================================================================

if HAS_XGB:


    MODELS[
        "XGBoost"
    ] = XGBRegressor(

        objective=
            "reg:squarederror",

        random_state=
            RANDOM_STATE,

        n_jobs=
            -1,

        verbosity=
            0
    )


    PARAM_DISTRIBUTIONS[
        "XGBoost"
    ] = {

        "n_estimators":
            [
                100,
                200,
                300,
                500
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
                5,
                6
            ],

        "min_child_weight":
            [
                1,
                2,
                4,
                6
            ],

        "subsample":
            [
                0.6,
                0.8,
                1.0
            ],

        "colsample_bytree":
            [
                0.5,
                0.7,
                0.9,
                1.0
            ],

        "reg_alpha":
            [
                0.0,
                0.01,
                0.1,
                0.5
            ],

        "reg_lambda":
            [
                0.5,
                1.0,
                2.0,
                5.0
            ]
    }


# =============================================================================
# LightGBM
# =============================================================================

if HAS_LGBM:


    MODELS[
        "LightGBM"
    ] = LGBMRegressor(

        random_state=
            RANDOM_STATE,

        n_jobs=
            -1,

        verbosity=
            -1
    )


    PARAM_DISTRIBUTIONS[
        "LightGBM"
    ] = {

        "n_estimators":
            [
                100,
                200,
                300,
                500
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
                8
            ],

        "min_child_samples":
            [
                10,
                20,
                30,
                40
            ],

        "subsample":
            [
                0.6,
                0.8,
                1.0
            ],

        "colsample_bytree":
            [
                0.5,
                0.7,
                0.9,
                1.0
            ],

        "reg_alpha":
            [
                0.0,
                0.01,
                0.1
            ],

        "reg_lambda":
            [
                0.0,
                0.1,
                1.0
            ]
    }


print(
    "\nModels:"
)


for name in MODELS:

    print(
        f"  - {name}"
    )


# =============================================================================
# 14. HYPERPARAMETER TUNING
#
# ONLY 2021-2023
# =============================================================================

X_tuning = (
    tuning[
        FEATURES
    ]
)


y_tuning = (
    tuning[
        "__TARGET__"
    ]
)


search_rows = []

tuned_models = {}


print(
    "\n"
    + "=" * 80
)

print(
    "TEMPORAL HYPERPARAMETER SEARCH — 2021-2023 ONLY"
)

print(
    "=" * 80
)


for model_name, estimator in MODELS.items():


    print(
        f"\nSearching: "
        f"{model_name}"
    )


    search = RandomizedSearchCV(

        estimator=
            estimator,

        param_distributions=
            PARAM_DISTRIBUTIONS[
                model_name
            ],

        n_iter=
            N_ITER_SEARCH,

        scoring=
            "neg_root_mean_squared_error",

        cv=
            temporal_cv,

        random_state=
            RANDOM_STATE,

        n_jobs=
            -1,

        refit=
            True,

        verbose=
            0,

        error_score=
            "raise"
    )


    search.fit(
        X_tuning,
        y_tuning
    )


    tuned_models[
        model_name
    ] = (
        search.best_estimator_
    )


    search_rows.append({

        "model":
            model_name,

        "best_temporal_CV_RMSE":
            -float(
                search.best_score_
            ),

        "best_params":
            json.dumps(
                search.best_params_,
                ensure_ascii=False
            )
    })


    print(
        f"Best temporal-CV RMSE = "
        f"{-search.best_score_:.6f}"
    )


    print(
        f"Best params = "
        f"{search.best_params_}"
    )


search_summary = pd.DataFrame(
    search_rows
)


# =============================================================================
# 15. MODEL-FAMILY SELECTION ON 2024
#
# This is the ONLY dataset that determines model family.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "MODEL-FAMILY SELECTION — 2024 HOLDOUT"
)

print(
    "=" * 80
)


X_holdout = (
    holdout[
        FEATURES
    ]
)


y_holdout = (
    holdout[
        "__TARGET__"
    ]
)


selection_rows = []

holdout_predictions = pd.DataFrame({

    "record_id":
        holdout[
            "record_id"
        ].values,

    "observed_WQI":
        y_holdout.values
})


for model_name, tuned_model in (
    tuned_models.items()
):


    # -------------------------------------------------------------------------
    # Search.best_estimator_ was already refit on all 2021-2023.
    # -------------------------------------------------------------------------

    pred = tuned_model.predict(
        X_holdout
    )


    m = metrics(
        y_holdout,
        pred
    )


    selection_rows.append({

        "model":
            model_name,

        "R2":
            m[
                "R2"
            ],

        "RMSE":
            m[
                "RMSE"
            ],

        "MAE":
            m[
                "MAE"
            ]
    })


    holdout_predictions[
        "pred_" + model_name
    ] = pred


model_selection = pd.DataFrame(
    selection_rows
)


# =============================================================================
# Rank:
# Primary = RMSE
# Secondary = R2
# Tertiary = MAE
# =============================================================================

model_selection = (

    model_selection

    .sort_values(
        [
            "RMSE",
            "R2",
            "MAE",
            "model"
        ],
        ascending=[
            True,
            False,
            True,
            True
        ]
    )

    .reset_index(
        drop=True
    )
)


model_selection[
    "rank"
] = np.arange(
    1,
    len(
        model_selection
    ) + 1
)


rank_col = model_selection.pop(
    "rank"
)


model_selection.insert(
    0,
    "rank",
    rank_col
)


print(
    model_selection.to_string(
        index=False
    )
)


SELECTED_MODEL_NAME = str(
    model_selection.iloc[
        0
    ][
        "model"
    ]
)


SELECTED_TUNED_MODEL = (
    tuned_models[
        SELECTED_MODEL_NAME
    ]
)


print(
    "\n"
    + "=" * 80
)

print(
    "SELECTED BEFORE 2025"
)

print(
    "=" * 80
)


print(
    SELECTED_MODEL_NAME
)


print(
    SELECTED_TUNED_MODEL
)


# =============================================================================
# 16. FREEZE SELECTION BEFORE OPENING 2025 PERFORMANCE
# =============================================================================

selection_freeze = pd.DataFrame(
    [
        {
            "selected_model":
                SELECTED_MODEL_NAME,

            "selection_dataset":
                "2024 late-development holdout",

            "selection_metric_primary":
                "RMSE",

            "tuning_dataset":
                "2021-2023",

            "independent_test":
                "2025",

            "test_used_for_model_selection":
                False
        }
    ]
)


# =============================================================================
# 17. REFIT EVERY FROZEN MODEL ON ALL 2021-2024
#
# This permits 2025 reporting for all model families,
# but MUST NOT change the selected model.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "REFIT FROZEN MODELS ON ALL 2021-2024"
)

print(
    "=" * 80
)


X_dev_all = (
    dev[
        FEATURES
    ]
)


y_dev_all = (
    dev[
        "__TARGET__"
    ]
)


final_models = {}


for model_name, tuned_model in (
    tuned_models.items()
):


    final_model = clone(
        tuned_model
    )


    final_model.fit(
        X_dev_all,
        y_dev_all
    )


    final_models[
        model_name
    ] = (
        final_model
    )


    joblib.dump(

        final_model,

        MODEL_DIR
        /
        (
            f"GW_{model_name}_"
            f"full_development.joblib"
        )
    )


# =============================================================================
# Save selected final model
# =============================================================================

SELECTED_FINAL_MODEL = (
    final_models[
        SELECTED_MODEL_NAME
    ]
)


joblib.dump(
    SELECTED_FINAL_MODEL,
    SELECTED_MODEL_FILE
)


# =============================================================================
# 18. INDEPENDENT 2025 EVALUATION
#
# Selection has already been frozen.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "INDEPENDENT 2025 EVALUATION"
)

print(
    "=" * 80
)


X_test = (
    test[
        FEATURES
    ]
)


y_test = (
    test[
        "__TARGET__"
    ]
)


test_rows = []


predictions_2025 = pd.DataFrame({

    "record_id":
        test[
            "record_id"
        ].values,

    "observed_WQI":
        y_test.values
})


for model_name, model in (
    final_models.items()
):


    pred = model.predict(
        X_test
    )


    m = metrics(
        y_test,
        pred
    )


    test_rows.append({

        "model":
            model_name,

        "selected_before_2025":
            (
                model_name
                ==
                SELECTED_MODEL_NAME
            ),

        "R2":
            m[
                "R2"
            ],

        "RMSE":
            m[
                "RMSE"
            ],

        "MAE":
            m[
                "MAE"
            ]
    })


    predictions_2025[
        "pred_" + model_name
    ] = (
        pred
    )


test_results = pd.DataFrame(
    test_rows
)


test_results = (

    test_results

    .sort_values(
        [
            "selected_before_2025",
            "RMSE"
        ],
        ascending=[
            False,
            True
        ]
    )

    .reset_index(
        drop=True
    )
)


print(
    test_results.to_string(
        index=False
    )
)


# =============================================================================
# 19. SELECTED MODEL 2025 RECORD OUTPUT
# =============================================================================

selected_pred_2025 = (
    SELECTED_FINAL_MODEL.predict(
        X_test
    )
)


selected_prediction_table = pd.DataFrame({

    "record_id":
        test[
            "record_id"
        ].values,

    "observed_WQI":
        y_test.values,

    "predicted_WQI":
        selected_pred_2025,

    "error":
        (
            selected_pred_2025
            -
            y_test.values
        ),

    "absolute_error":
        np.abs(
            selected_pred_2025
            -
            y_test.values
        )
})


for col in [

    "年份",
    "采样时间",
    "水源地名称",
    "行政区",
    "市县"

]:

    if col in test.columns:

        selected_prediction_table[
            col
        ] = (
            test[
                col
            ].values
        )


# =============================================================================
# 20. SELECTED MODEL METRICS
# =============================================================================

selected_holdout_row = (

    model_selection.loc[
        model_selection[
            "model"
        ]
        .eq(
            SELECTED_MODEL_NAME
        )
    ]

    .iloc[
        0
    ]
)


selected_test_row = (

    test_results.loc[
        test_results[
            "model"
        ]
        .eq(
            SELECTED_MODEL_NAME
        )
    ]

    .iloc[
        0
    ]
)


selected_summary = pd.DataFrame(
    [

        {
            "dataset":
                "2024_internal_holdout",

            "model":
                SELECTED_MODEL_NAME,

            "R2":
                selected_holdout_row[
                    "R2"
                ],

            "RMSE":
                selected_holdout_row[
                    "RMSE"
                ],

            "MAE":
                selected_holdout_row[
                    "MAE"
                ]
        },

        {
            "dataset":
                "2025_independent_test",

            "model":
                SELECTED_MODEL_NAME,

            "R2":
                selected_test_row[
                    "R2"
                ],

            "RMSE":
                selected_test_row[
                    "RMSE"
                ],

            "MAE":
                selected_test_row[
                    "MAE"
                ]
        }

    ]
)


# =============================================================================
# 21. METHODS CONFIG
# =============================================================================

methods_config = pd.DataFrame(
    [

        {
            "item":
                "Water-source type",

            "value":
                "Groundwater"
        },

        {
            "item":
                "Target",

            "value":
                TARGET_DEV
        },

        {
            "item":
                "Feature universe",

            "value":
                f"{N_FEATURES} q-score indicators"
        },

        {
            "item":
                "Time unit",

            "value":
                "Year"
        },

        {
            "item":
                "Reason for annual time unit",

            "value":
                (
                    "Some development records lack "
                    "reliable exact sampling date; "
                    "year preserves all records without "
                    "inventing temporal order"
                )
        },

        {
            "item":
                "Tuning window",

            "value":
                "2021-2023"
        },

        {
            "item":
                "Temporal tuning CV",

            "value":
                (
                    "2021->2022; "
                    "2021-2022->2023"
                )
        },

        {
            "item":
                "Model-family selection",

            "value":
                "2024 holdout"
        },

        {
            "item":
                "Independent test",

            "value":
                "2025"
        },

        {
            "item":
                "Hyperparameter search",

            "value":
                f"RandomizedSearchCV, "
                f"n_iter={N_ITER_SEARCH}"
        },

        {
            "item":
                "Hyperparameter primary metric",

            "value":
                "Temporal CV RMSE"
        },

        {
            "item":
                "Model-family primary metric",

            "value":
                "2024 holdout RMSE"
        },

        {
            "item":
                "Final refit",

            "value":
                (
                    "Frozen tuned model refit "
                    "on all 2021-2024"
                )
        },

        {
            "item":
                "2025 model switching",

            "value":
                "Forbidden"
        },

        {
            "item":
                "Selected model",

            "value":
                SELECTED_MODEL_NAME
        }
    ]
)


# =============================================================================
# 22. WRITE OUTPUT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE GW ML RESULTS"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    cv_design.to_excel(
        writer,
        sheet_name="Temporal_CV_design",
        index=False
    )


    search_summary.to_excel(
        writer,
        sheet_name="Hyperparameter_search",
        index=False
    )


    model_selection.to_excel(
        writer,
        sheet_name="Model_selection_2024",
        index=False
    )


    selection_freeze.to_excel(
        writer,
        sheet_name="Selection_freeze",
        index=False
    )


    holdout_predictions.to_excel(
        writer,
        sheet_name="Predictions_2024",
        index=False
    )


    test_results.to_excel(
        writer,
        sheet_name="Independent_2025",
        index=False
    )


    predictions_2025.to_excel(
        writer,
        sheet_name="Predictions_2025_all",
        index=False
    )


    selected_prediction_table.to_excel(
        writer,
        sheet_name="Selected_predictions_2025",
        index=False
    )


    selected_summary.to_excel(
        writer,
        sheet_name="Selected_model_summary",
        index=False
    )


    methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 23. FINAL CONSOLE REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "GW STAGE 4 COMPLETED"
)

print(
    "=" * 80
)


print(
    "\nModel-family selection on 2024:"
)


print(
    model_selection.to_string(
        index=False
    )
)


print(
    "\nSelected BEFORE 2025:"
)


print(
    SELECTED_MODEL_NAME
)


print(
    "\nIndependent 2025:"
)


print(
    test_results.to_string(
        index=False
    )
)


print(
    "\nSelected-model summary:"
)


print(
    selected_summary.to_string(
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
    "\nSelected GW ML model:"
)


print(
    SELECTED_MODEL_FILE
)
