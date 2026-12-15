# -*- coding: utf-8 -*-

"""
05_GW_SHAP.py
===============================================================================

Groundwater Stage 5
Strict date-based temporal OOF SHAP

PRIMARY RANKING WINDOW
----------------------
2021-2023 records WITH valid sampling dates only.

Records with missing sampling dates:
    excluded ONLY from SHAP/PFI ranking.

They remain available for:
    - full-development refit
    - final model
    - later 2025 evaluation

TEMPORAL CV
-----------
Unique sampling dates in 2021-2023 are sorted and divided into
6 consecutive date blocks:

    B0 | B1 | B2 | B3 | B4 | B5

Five expanding temporal folds:

    Fold 1: B0                -> B1
    Fold 2: B0+B1             -> B2
    Fold 3: B0+B1+B2          -> B3
    Fold 4: B0+B1+B2+B3       -> B4
    Fold 5: B0+B1+B2+B3+B4    -> B5

The same sampling date can never occur in both training
and validation.

2024:
    excluded from PRIMARY SHAP ranking because it was used
    for Stage-4 model-family selection.

2025:
    NOT LOADED.

MODEL
-----
Frozen model family and hyperparameters from Stage 4:
    HistGradientBoostingRegressor

PRIMARY IMPORTANCE
------------------
Pooled OOF mean absolute SHAP.

FULL-DEVELOPMENT SHAP
---------------------
All 2021-2024 records, including records without exact dates.

Used ONLY for:
    - direction interpretation
    - beeswarm/dependence interpretation
    - descriptive full-development importance

It does NOT determine the minimum-panel ordering.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

import joblib
import shap


warnings.filterwarnings(
    "ignore",
    category=UserWarning
)


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


WQI_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_02_reference_WQI_primary.xlsx"
)


MODEL_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "ML"
    / "models"
    / "SELECTED_GW_ML_MODEL.joblib"
)


OUTPUT_DIR = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "SHAP"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "GW_05_SHAP_results.xlsx"
)


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

FEATURE_PREFIX = "q_"

TARGET_REQUESTED = (
    "WQI_Game_CRITIC_Entropy_WQM"
)


RANKING_YEARS = [
    2021,
    2022,
    2023
]


FULL_DEV_YEARS = [
    2021,
    2022,
    2023,
    2024
]


N_TEMPORAL_FOLDS = 5

N_TIME_BLOCKS = (
    N_TEMPORAL_FOLDS
    +
    1
)


# =============================================================================
# 3. HELPERS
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


def resolve_target(
    df,
    requested
):

    if requested in df.columns:

        print(
            f"Using requested target: "
            f"{requested}"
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
                f"'{candidate}'."
            )

            return candidate


    raise KeyError(
        "No usable GW Reference WQI target."
    )


def make_unique_rank(
    features,
    importance
):

    temp = pd.DataFrame(
        {
            "feature":
                features,

            "importance":
                importance
        }
    )


    temp = (
        temp
        .sort_values(
            [
                "importance",
                "feature"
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


    temp[
        "rank"
    ] = np.arange(
        1,
        len(temp) + 1
    )


    rank_map = (
        temp
        .set_index(
            "feature"
        )[
            "rank"
        ]
    )


    return np.asarray(
        [
            rank_map[
                feature
            ]

            for feature in features
        ],
        dtype=int
    )


# =============================================================================
# 4. SHAP HELPER
# =============================================================================

def calculate_shap_values(
    model,
    X
):

    """
    Primary:
        shap.TreeExplainer

    HistGradientBoostingRegressor is supported by modern SHAP.

    A generic fallback is retained for version differences.
    """

    try:

        explainer = shap.TreeExplainer(
            model
        )


        values = explainer.shap_values(
            X
        )


        if isinstance(
            values,
            list
        ):

            if len(values) != 1:

                raise ValueError(
                    "Unexpected multi-output SHAP."
                )

            values = values[0]


        values = np.asarray(
            values
        )


    except Exception as error:

        print(
            "\nTreeExplainer failed; "
            "trying shap.Explainer."
        )

        print(
            str(error)
        )


        explainer = shap.Explainer(
            model
        )


        explanation = explainer(
            X
        )


        values = np.asarray(
            explanation.values
        )


    if (
        values.ndim == 3
        and
        values.shape[-1] == 1
    ):

        values = values[
            :,
            :,
            0
        ]


    if values.ndim != 2:

        raise ValueError(
            f"Unexpected SHAP shape: "
            f"{values.shape}"
        )


    expected_shape = (
        len(X),
        X.shape[1]
    )


    if values.shape != expected_shape:

        raise ValueError(
            f"SHAP shape mismatch: "
            f"{values.shape} "
            f"vs {expected_shape}"
        )


    return values


# =============================================================================
# 5. FILE QC
# =============================================================================

for path in [
    WQI_FILE,
    MODEL_FILE
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n"
            f"{path}"
        )


# =============================================================================
# 6. READ DEVELOPMENT ONLY
#
# 2025 intentionally not loaded.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ GW DEVELOPMENT ONLY"
)

print(
    "=" * 80
)


wqi_dev = pd.read_excel(
    WQI_FILE,
    sheet_name="WQI_dev"
)


q_dev = pd.read_excel(
    WQI_FILE,
    sheet_name="Q_dev"
)


print(
    f"Development N = "
    f"{len(wqi_dev)}"
)


print(
    "2025 is NOT loaded."
)


# =============================================================================
# 7. TARGET
# =============================================================================

TARGET = resolve_target(
    wqi_dev,
    TARGET_REQUESTED
)


# =============================================================================
# 8. LOAD FROZEN MODEL
# =============================================================================

selected_model = joblib.load(
    MODEL_FILE
)


print(
    "\n"
    + "=" * 80
)

print(
    "FROZEN STAGE-4 GW MODEL"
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
# 9. FEATURES
# =============================================================================

q_features = [
    c
    for c in q_dev.columns
    if str(c).startswith(
        FEATURE_PREFIX
    )
]


if len(q_features) == 0:

    raise ValueError(
        "No q_ features found."
    )


if hasattr(
    selected_model,
    "feature_names_in_"
):

    model_features = list(
        selected_model
        .feature_names_in_
    )


    if set(model_features) != set(
        q_features
    ):

        raise ValueError(
            "Stage-4 model feature universe "
            "does not match Q_dev."
        )


    FEATURES = (
        model_features
    )


else:

    FEATURES = (
        q_features
    )


INDICATORS = [
    x[
        len(FEATURE_PREFIX):
    ]
    for x in FEATURES
]


N_FEATURES = (
    len(FEATURES)
)


print(
    f"\nGW SHAP features = "
    f"{N_FEATURES}"
)


# =============================================================================
# 10. BUILD DEVELOPMENT TABLE
# =============================================================================

META_CANDIDATES = [
    "record_id",
    "年份",
    "采样时间",
    "水源地名称",
    "行政区",
    "市县",
    "经度",
    "纬度"
]


META_COLS = [
    c
    for c in META_CANDIDATES
    if c in wqi_dev.columns
]


if "record_id" not in META_COLS:

    raise KeyError(
        "record_id missing."
    )


if "年份" not in META_COLS:

    raise KeyError(
        "年份 missing."
    )


if "采样时间" not in META_COLS:

    raise KeyError(
        "采样时间 missing."
    )


meta = (
    wqi_dev[
        META_COLS
        +
        [
            TARGET
        ]
    ]
    .copy()
    .rename(
        columns={
            TARGET:
                "__TARGET__"
        }
    )
)


data = (
    q_dev[
        [
            "record_id"
        ]
        +
        FEATURES
    ]
    .merge(
        meta,
        on="record_id",
        how="inner",
        validate="one_to_one"
    )
)


if len(data) != len(wqi_dev):

    raise ValueError(
        "Development merge lost records."
    )


# =============================================================================
# 11. NUMERIC / DATE QC
# =============================================================================

for feature in FEATURES:

    data[
        feature
    ] = pd.to_numeric(
        data[
            feature
        ],
        errors="coerce"
    )


data[
    "__TARGET__"
] = pd.to_numeric(
    data[
        "__TARGET__"
    ],
    errors="coerce"
)


data[
    "年份"
] = pd.to_numeric(
    data[
        "年份"
    ],
    errors="coerce"
)


data[
    "采样时间"
] = pd.to_datetime(
    data[
        "采样时间"
    ],
    errors="coerce"
)


if data[
    "年份"
].isna().any():

    raise ValueError(
        "Invalid development year."
    )


data[
    "年份"
] = (
    data[
        "年份"
    ].astype(int)
)


if (
    data[
        FEATURES
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN remains in q features."
    )


if data[
    "__TARGET__"
].isna().any():

    raise ValueError(
        "NaN in WQI target."
    )


actual_dev_years = set(
    data[
        "年份"
    ].unique()
)


if actual_dev_years != set(
    FULL_DEV_YEARS
):

    raise ValueError(
        f"Unexpected development years: "
        f"{sorted(actual_dev_years)}"
    )


# =============================================================================
# 12. DEFINE PRIMARY RANKING WINDOW
#
# 2021-2023 only.
# =============================================================================

ranking_all = (
    data.loc[
        data[
            "年份"
        ].isin(
            RANKING_YEARS
        )
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


ranking_missing_date = (
    ranking_all.loc[
        ranking_all[
            "采样时间"
        ].isna()
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


ranking_data = (
    ranking_all.loc[
        ranking_all[
            "采样时间"
        ].notna()
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


# =============================================================================
# Verify date/year consistency
# =============================================================================

date_year_mismatch = (
    ranking_data[
        "采样时间"
    ].dt.year
    !=
    ranking_data[
        "年份"
    ]
)


if date_year_mismatch.any():

    raise ValueError(
        "Sampling-date/year mismatch "
        "inside ranking window."
    )


ranking_data = (
    ranking_data
    .sort_values(
        [
            "采样时间",
            "record_id"
        ]
    )
    .reset_index(
        drop=True
    )
)


n_unique_dates = (
    ranking_data[
        "采样时间"
    ].nunique()
)


if n_unique_dates < N_TIME_BLOCKS:

    raise ValueError(
        f"Only {n_unique_dates} unique dates; "
        f"need at least {N_TIME_BLOCKS}."
    )


# =============================================================================
# 13. RANKING-WINDOW SUMMARY
# =============================================================================

ranking_window_summary = pd.DataFrame(
    [
        {
            "item":
                "Ranking years",

            "value":
                "2021-2023"
        },

        {
            "item":
                "Total ranking-window records",

            "value":
                len(
                    ranking_all
                )
        },

        {
            "item":
                "Valid-date ranking records",

            "value":
                len(
                    ranking_data
                )
        },

        {
            "item":
                "Excluded missing-date records",

            "value":
                len(
                    ranking_missing_date
                )
        },

        {
            "item":
                "Valid-date percentage",

            "value":
                (
                    100
                    *
                    len(ranking_data)
                    /
                    len(ranking_all)
                )
        },

        {
            "item":
                "Unique sampling dates",

            "value":
                n_unique_dates
        },

        {
            "item":
                "Earliest ranking date",

            "value":
                ranking_data[
                    "采样时间"
                ].min()
        },

        {
            "item":
                "Latest ranking date",

            "value":
                ranking_data[
                    "采样时间"
                ].max()
        }
    ]
)


print(
    "\n"
    + "=" * 80
)

print(
    "PRIMARY SHAP RANKING WINDOW"
)

print(
    "=" * 80
)


print(
    f"2021-2023 total N = "
    f"{len(ranking_all)}"
)


print(
    f"Valid-date N = "
    f"{len(ranking_data)}"
)


print(
    f"Missing-date excluded N = "
    f"{len(ranking_missing_date)}"
)


print(
    f"Valid-date percentage = "
    f"{100 * len(ranking_data)/len(ranking_all):.3f}%"
)


print(
    f"Unique dates = "
    f"{n_unique_dates}"
)


print(
    "Ranking period:"
)


print(
    ranking_data[
        "采样时间"
    ].min(),
    "->",
    ranking_data[
        "采样时间"
    ].max()
)


# =============================================================================
# 14. DATE AVAILABILITY BY YEAR
# =============================================================================

date_availability_rows = []


for year in RANKING_YEARS:

    g = (
        ranking_all.loc[
            ranking_all[
                "年份"
            ].eq(
                year
            )
        ]
    )


    n_valid = int(
        g[
            "采样时间"
        ].notna().sum()
    )


    n_missing = int(
        g[
            "采样时间"
        ].isna().sum()
    )


    date_availability_rows.append(
        {
            "year":
                year,

            "N":
                len(g),

            "Valid_date_N":
                n_valid,

            "Missing_date_N":
                n_missing,

            "Valid_date_pct":
                (
                    100
                    *
                    n_valid
                    /
                    len(g)
                )
        }
    )


date_availability = pd.DataFrame(
    date_availability_rows
)


print(
    "\nDate availability by ranking year:"
)


print(
    date_availability.to_string(
        index=False
    )
)


# =============================================================================
# 15. CREATE SIX CONTIGUOUS UNIQUE-DATE BLOCKS
#
# Same date is always assigned to exactly one block.
# =============================================================================

unique_dates = np.array(
    sorted(
        ranking_data[
            "采样时间"
        ].unique()
    ),
    dtype="datetime64[ns]"
)


date_blocks = np.array_split(
    unique_dates,
    N_TIME_BLOCKS
)


# =============================================================================
# Sanity check: no empty blocks.
# =============================================================================

for block_id, block in enumerate(
    date_blocks
):

    if len(block) == 0:

        raise ValueError(
            f"Empty temporal block: "
            f"{block_id}"
        )


# =============================================================================
# Date -> block mapping
# =============================================================================

date_to_block = {}


for block_id, block in enumerate(
    date_blocks
):

    for dt in block:

        date_to_block[
            pd.Timestamp(dt)
        ] = block_id


ranking_data[
    "time_block"
] = (
    ranking_data[
        "采样时间"
    ].map(
        date_to_block
    )
)


if ranking_data[
    "time_block"
].isna().any():

    raise ValueError(
        "Some valid dates were not assigned "
        "to a temporal block."
    )


ranking_data[
    "time_block"
] = (
    ranking_data[
        "time_block"
    ].astype(int)
)


# =============================================================================
# 16. BLOCK SUMMARY
# =============================================================================

block_rows = []


for block_id in range(
    N_TIME_BLOCKS
):

    g = (
        ranking_data.loc[
            ranking_data[
                "time_block"
            ].eq(
                block_id
            )
        ]
    )


    block_rows.append(
        {
            "block":
                block_id,

            "N_records":
                len(g),

            "N_unique_dates":
                g[
                    "采样时间"
                ].nunique(),

            "date_min":
                g[
                    "采样时间"
                ].min(),

            "date_max":
                g[
                    "采样时间"
                ].max(),

            "year_min":
                g[
                    "年份"
                ].min(),

            "year_max":
                g[
                    "年份"
                ].max()
        }
    )


block_summary = pd.DataFrame(
    block_rows
)


print(
    "\n"
    + "=" * 80
)

print(
    "SIX CONTIGUOUS DATE BLOCKS"
)

print(
    "=" * 80
)


print(
    block_summary.to_string(
        index=False
    )
)


# =============================================================================
# 17. CREATE FIVE EXPANDING TEMPORAL FOLDS
# =============================================================================

temporal_folds = []

cv_rows = []


for fold_number in range(
    1,
    N_TEMPORAL_FOLDS + 1
):

    validation_block = (
        fold_number
    )


    train_blocks = list(
        range(
            0,
            validation_block
        )
    )


    train_idx = np.where(
        ranking_data[
            "time_block"
        ].isin(
            train_blocks
        )
    )[0]


    validation_idx = np.where(
        ranking_data[
            "time_block"
        ].eq(
            validation_block
        )
    )[0]


    if (
        len(train_idx) == 0
        or
        len(validation_idx) == 0
    ):

        raise ValueError(
            f"Empty fold {fold_number}."
        )


    train_dates = (
        ranking_data.loc[
            train_idx,
            "采样时间"
        ]
    )


    validation_dates = (
        ranking_data.loc[
            validation_idx,
            "采样时间"
        ]
    )


    if not (
        train_dates.max()
        <
        validation_dates.min()
    ):

        raise ValueError(
            f"Temporal leakage in fold "
            f"{fold_number}."
        )


    temporal_folds.append(
        (
            train_idx,
            validation_idx
        )
    )


    cv_rows.append(
        {
            "fold":
                fold_number,

            "train_blocks":
                " | ".join(
                    map(
                        str,
                        train_blocks
                    )
                ),

            "validation_block":
                validation_block,

            "train_N":
                len(train_idx),

            "validation_N":
                len(validation_idx),

            "train_unique_dates":
                train_dates.nunique(),

            "validation_unique_dates":
                validation_dates.nunique(),

            "train_date_min":
                train_dates.min(),

            "train_date_max":
                train_dates.max(),

            "validation_date_min":
                validation_dates.min(),

            "validation_date_max":
                validation_dates.max()
        }
    )


cv_design = pd.DataFrame(
    cv_rows
)


print(
    "\n"
    + "=" * 80
)

print(
    "5-FOLD EXPANDING-DATE TEMPORAL CV"
)

print(
    "=" * 80
)


print(
    cv_design.to_string(
        index=False
    )
)


# =============================================================================
# 18. SAVE RECORD-LEVEL BLOCK ASSIGNMENT
# =============================================================================

cv_assignment_cols = [
    "record_id",
    "年份",
    "采样时间",
    "time_block"
]


for c in [
    "水源地名称",
    "行政区",
    "市县"
]:

    if c in ranking_data.columns:

        cv_assignment_cols.append(
            c
        )


cv_assignment = (
    ranking_data[
        cv_assignment_cols
    ]
    .copy()
)


cv_assignment[
    "OOF_validation_fold"
] = np.where(
    cv_assignment[
        "time_block"
    ].eq(
        0
    ),
    0,
    cv_assignment[
        "time_block"
    ]
)


cv_assignment[
    "OOF_role"
] = np.where(
    cv_assignment[
        "time_block"
    ].eq(
        0
    ),
    "initial_train_only",
    "OOF_validation"
)


# =============================================================================
# 19. OOF TEMPORAL SHAP
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "OOF TEMPORAL SHAP — PRIMARY GW RANKING"
)

print(
    "=" * 80
)


n_features = len(
    FEATURES
)


abs_shap_sum = np.zeros(
    n_features,
    dtype=float
)


signed_shap_sum = np.zeros(
    n_features,
    dtype=float
)


n_oof = 0


fold_rank_list = []

fold_importance_rows = []

fold_performance_rows = []

oof_record_rows = []


for fold_number, (
    train_idx,
    validation_idx
) in enumerate(
    temporal_folds,
    start=1
):


    train = (
        ranking_data.iloc[
            train_idx
        ]
    )


    validation = (
        ranking_data.iloc[
            validation_idx
        ]
    )


    X_train = (
        train[
            FEATURES
        ]
    )


    y_train = (
        train[
            "__TARGET__"
        ]
    )


    X_validation = (
        validation[
            FEATURES
        ]
    )


    y_validation = (
        validation[
            "__TARGET__"
        ]
    )


    model = clone(
        selected_model
    )


    model.fit(
        X_train,
        y_train
    )


    pred = model.predict(
        X_validation
    )


    fold_performance_rows.append(
        {
            "fold":
                fold_number,

            "train_N":
                len(train),

            "validation_N":
                len(validation),

            "R2":
                r2_score(
                    y_validation,
                    pred
                ),

            "RMSE":
                rmse(
                    y_validation,
                    pred
                ),

            "MAE":
                mean_absolute_error(
                    y_validation,
                    pred
                ),

            "validation_date_min":
                validation[
                    "采样时间"
                ].min(),

            "validation_date_max":
                validation[
                    "采样时间"
                ].max()
        }
    )


    shap_values = (
        calculate_shap_values(
            model,
            X_validation
        )
    )


    mean_abs_fold = (
        np.abs(
            shap_values
        )
        .mean(
            axis=0
        )
    )


    mean_signed_fold = (
        shap_values.mean(
            axis=0
        )
    )


    rank_fold = (
        make_unique_rank(
            FEATURES,
            mean_abs_fold
        )
    )


    fold_rank_list.append(
        rank_fold
    )


    abs_shap_sum += (
        np.abs(
            shap_values
        )
        .sum(
            axis=0
        )
    )


    signed_shap_sum += (
        shap_values.sum(
            axis=0
        )
    )


    n_oof += (
        len(validation)
    )


    for j, feature in enumerate(
        FEATURES
    ):

        fold_importance_rows.append(
            {
                "fold":
                    fold_number,

                "feature":
                    feature,

                "indicator":
                    INDICATORS[
                        j
                    ],

                "mean_abs_SHAP":
                    mean_abs_fold[
                        j
                    ],

                "mean_signed_SHAP":
                    mean_signed_fold[
                        j
                    ],

                "rank":
                    rank_fold[
                        j
                    ]
            }
        )


    # =========================================================================
    # Record-level OOF SHAP
    # =========================================================================

    for row_position in range(
        len(validation)
    ):

        row = {
            "record_id":
                validation[
                    "record_id"
                ].iloc[
                    row_position
                ],

            "fold":
                fold_number,

            "年份":
                validation[
                    "年份"
                ].iloc[
                    row_position
                ],

            "采样时间":
                validation[
                    "采样时间"
                ].iloc[
                    row_position
                ]
        }


        for j, feature in enumerate(
            FEATURES
        ):

            row[
                "SHAP_" + feature
            ] = (
                shap_values[
                    row_position,
                    j
                ]
            )


        oof_record_rows.append(
            row
        )


# =============================================================================
# 20. PRIMARY OOF RANKING
# =============================================================================

OOF_mean_abs_SHAP = (
    abs_shap_sum
    /
    n_oof
)


OOF_mean_signed_SHAP = (
    signed_shap_sum
    /
    n_oof
)


OOF_rank = make_unique_rank(
    FEATURES,
    OOF_mean_abs_SHAP
)


fold_ranks = np.asarray(
    fold_rank_list
)


fold_rank_mean = (
    fold_ranks.mean(
        axis=0
    )
)


fold_rank_sd = (
    fold_ranks.std(
        axis=0,
        ddof=1
    )
)


fold_rank_min = (
    fold_ranks.min(
        axis=0
    )
)


fold_rank_max = (
    fold_ranks.max(
        axis=0
    )
)


total_importance = (
    OOF_mean_abs_SHAP.sum()
)


OOF_importance_pct = (
    100
    *
    OOF_mean_abs_SHAP
    /
    total_importance
)


OOF_ranking = pd.DataFrame(
    {
        "feature":
            FEATURES,

        "indicator":
            INDICATORS,

        "OOF_mean_abs_SHAP":
            OOF_mean_abs_SHAP,

        "OOF_mean_signed_SHAP":
            OOF_mean_signed_SHAP,

        "OOF_importance_pct":
            OOF_importance_pct,

        "OOF_rank":
            OOF_rank,

        "fold_rank_mean":
            fold_rank_mean,

        "fold_rank_sd":
            fold_rank_sd,

        "fold_rank_min":
            fold_rank_min,

        "fold_rank_max":
            fold_rank_max,

        "top3_fold_frequency":
            np.mean(
                fold_ranks <= 3,
                axis=0
            ),

        "top5_fold_frequency":
            np.mean(
                fold_ranks <= 5,
                axis=0
            ),

        "top10_fold_frequency":
            np.mean(
                fold_ranks <= 10,
                axis=0
            )
    }
)


OOF_ranking = (
    OOF_ranking
    .sort_values(
        "OOF_rank"
    )
    .reset_index(
        drop=True
    )
)


OOF_by_fold = pd.DataFrame(
    fold_importance_rows
)


OOF_performance = pd.DataFrame(
    fold_performance_rows
)


OOF_record_SHAP = pd.DataFrame(
    oof_record_rows
)


print(
    "\nPrimary OOF SHAP ranking:"
)


print(
    OOF_ranking[
        [
            "OOF_rank",
            "indicator",
            "OOF_mean_abs_SHAP",
            "OOF_importance_pct",
            "fold_rank_mean",
            "fold_rank_sd",
            "top5_fold_frequency"
        ]
    ]
    .to_string(
        index=False
    )
)


print(
    "\nOOF model performance:"
)


print(
    OOF_performance.to_string(
        index=False
    )
)


# =============================================================================
# 21. FULL-DEVELOPMENT SHAP
#
# ALL 2021-2024 RECORDS.
# Missing exact dates are retained.
#
# Interpretation only.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "FULL-DEVELOPMENT SHAP — INTERPRETATION ONLY"
)

print(
    "=" * 80
)


X_full = (
    data[
        FEATURES
    ]
)


y_full = (
    data[
        "__TARGET__"
    ]
)


full_model = clone(
    selected_model
)


full_model.fit(
    X_full,
    y_full
)


full_shap_values = (
    calculate_shap_values(
        full_model,
        X_full
    )
)


full_mean_abs = (
    np.abs(
        full_shap_values
    )
    .mean(
        axis=0
    )
)


full_mean_signed = (
    full_shap_values.mean(
        axis=0
    )
)


full_rank = (
    make_unique_rank(
        FEATURES,
        full_mean_abs
    )
)


full_importance_pct = (
    100
    *
    full_mean_abs
    /
    full_mean_abs.sum()
)


FullDev_ranking = pd.DataFrame(
    {
        "feature":
            FEATURES,

        "indicator":
            INDICATORS,

        "FullDev_mean_abs_SHAP":
            full_mean_abs,

        "FullDev_mean_signed_SHAP":
            full_mean_signed,

        "FullDev_importance_pct":
            full_importance_pct,

        "FullDev_rank":
            full_rank
    }
)


FullDev_ranking = (
    FullDev_ranking
    .sort_values(
        "FullDev_rank"
    )
    .reset_index(
        drop=True
    )
)


# =============================================================================
# 22. FULL-DEVELOPMENT DIRECTION
#
# q higher = better WQI component score.
# =============================================================================

direction_rows = []


for j, feature in enumerate(
    FEATURES
):

    x = pd.Series(
        X_full[
            feature
        ].values
    )


    s = pd.Series(
        full_shap_values[
            :,
            j
        ]
    )


    q25 = (
        x.quantile(
            0.25
        )
    )


    q75 = (
        x.quantile(
            0.75
        )
    )


    low_mask = (
        x <= q25
    )


    high_mask = (
        x >= q75
    )


    low_mean = (
        s.loc[
            low_mask
        ].mean()
    )


    high_mean = (
        s.loc[
            high_mask
        ].mean()
    )


    direction_rows.append(
        {
            "feature":
                feature,

            "indicator":
                INDICATORS[
                    j
                ],

            "Spearman_q_vs_SHAP":
                x.corr(
                    s,
                    method="spearman"
                ),

            "q25_feature":
                q25,

            "q75_feature":
                q75,

            "mean_SHAP_low_q":
                low_mean,

            "mean_SHAP_high_q":
                high_mean,

            "high_minus_low_SHAP":
                (
                    high_mean
                    -
                    low_mean
                )
        }
    )


FullDev_direction = pd.DataFrame(
    direction_rows
)


# =============================================================================
# 23. FULL-DEVELOPMENT RECORD SHAP
# =============================================================================

FullDev_record_SHAP = pd.DataFrame(
    {
        "record_id":
            data[
                "record_id"
            ].values,

        "年份":
            data[
                "年份"
            ].values,

        "采样时间":
            data[
                "采样时间"
            ].values
    }
)


for j, feature in enumerate(
    FEATURES
):

    FullDev_record_SHAP[
        "SHAP_" + feature
    ] = (
        full_shap_values[
            :,
            j
        ]
    )


# =============================================================================
# 24. OOF VS FULL-DEVELOPMENT RANK
# =============================================================================

Rank_comparison = (
    OOF_ranking[
        [
            "feature",
            "indicator",
            "OOF_rank",
            "OOF_mean_abs_SHAP",
            "fold_rank_sd"
        ]
    ]
    .merge(
        FullDev_ranking[
            [
                "feature",
                "FullDev_rank",
                "FullDev_mean_abs_SHAP"
            ]
        ],
        on="feature",
        how="left",
        validate="one_to_one"
    )
)


Rank_comparison[
    "FullDev_minus_OOF_rank"
] = (
    Rank_comparison[
        "FullDev_rank"
    ]
    -
    Rank_comparison[
        "OOF_rank"
    ]
)


# =============================================================================
# 25. METHODS
# =============================================================================

Methods_config = pd.DataFrame(
    [
        {
            "item":
                "Water-source type",

            "value":
                "Groundwater"
        },

        {
            "item":
                "Frozen model family",

            "value":
                selected_model
                .__class__
                .__name__
        },

        {
            "item":
                "Hyperparameters",

            "value":
                "Frozen from Stage 4"
        },

        {
            "item":
                "Primary ranking window",

            "value":
                (
                    "2021-2023 records "
                    "with valid sampling dates"
                )
        },

        {
            "item":
                "Missing exact dates",

            "value":
                (
                    "Excluded only from "
                    "SHAP/PFI/panel ranking"
                )
        },

        {
            "item":
                "Temporal CV",

            "value":
                (
                    "5-fold expanding-time CV "
                    "over 6 contiguous unique-date blocks"
                )
        },

        {
            "item":
                "Same-day leakage",

            "value":
                "Forbidden"
        },

        {
            "item":
                "2024",

            "value":
                (
                    "Excluded from primary ranking; "
                    "previously used for model-family selection"
                )
        },

        {
            "item":
                "2025",

            "value":
                "Not loaded"
        },

        {
            "item":
                "Primary importance",

            "value":
                "Pooled OOF mean absolute SHAP"
        },

        {
            "item":
                "Full-development SHAP",

            "value":
                (
                    "All 2021-2024 records; "
                    "interpretation only"
                )
        },

        {
            "item":
                "Interpretation",

            "value":
                (
                    "WQI reconstruction information; "
                    "not causal or regulatory importance"
                )
        }
    ]
)


# =============================================================================
# 26. WRITE OUTPUT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE GW SHAP RESULTS"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    ranking_window_summary.to_excel(
        writer,
        sheet_name="Ranking_window_summary",
        index=False
    )


    date_availability.to_excel(
        writer,
        sheet_name="Date_availability",
        index=False
    )


    ranking_missing_date.to_excel(
        writer,
        sheet_name="Excluded_missing_date",
        index=False
    )


    block_summary.to_excel(
        writer,
        sheet_name="Temporal_blocks",
        index=False
    )


    cv_design.to_excel(
        writer,
        sheet_name="Temporal_CV_design",
        index=False
    )


    cv_assignment.to_excel(
        writer,
        sheet_name="Temporal_CV_assignment",
        index=False
    )


    OOF_performance.to_excel(
        writer,
        sheet_name="OOF_performance",
        index=False
    )


    OOF_ranking.to_excel(
        writer,
        sheet_name="OOF_SHAP_ranking",
        index=False
    )


    OOF_by_fold.to_excel(
        writer,
        sheet_name="OOF_SHAP_by_fold",
        index=False
    )


    OOF_record_SHAP.to_excel(
        writer,
        sheet_name="OOF_SHAP_values",
        index=False
    )


    FullDev_ranking.to_excel(
        writer,
        sheet_name="FullDev_SHAP_ranking",
        index=False
    )


    FullDev_direction.to_excel(
        writer,
        sheet_name="FullDev_direction",
        index=False
    )


    FullDev_record_SHAP.to_excel(
        writer,
        sheet_name="FullDev_SHAP_values",
        index=False
    )


    Rank_comparison.to_excel(
        writer,
        sheet_name="Rank_comparison",
        index=False
    )


    Methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 27. CSV EXPORT
# =============================================================================

OOF_ranking.to_csv(
    OUTPUT_DIR
    / "GW_05_OOF_SHAP_ranking.csv",
    index=False,
    encoding="utf-8-sig"
)


cv_assignment.to_csv(
    OUTPUT_DIR
    / "GW_05_temporal_CV_assignment.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 28. FINAL REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "GW STAGE 5 COMPLETED"
)

print(
    "=" * 80
)


print(
    "\nRanking-window QC:"
)


print(
    f"2021-2023 total = "
    f"{len(ranking_all)}"
)


print(
    f"Valid-date ranking N = "
    f"{len(ranking_data)}"
)


print(
    f"Excluded missing-date N = "
    f"{len(ranking_missing_date)}"
)


print(
    f"Unique dates = "
    f"{n_unique_dates}"
)


print(
    "\n5-fold temporal design:"
)


print(
    cv_design.to_string(
        index=False
    )
)


print(
    "\nOOF fold performance:"
)


print(
    OOF_performance.to_string(
        index=False
    )
)


print(
    "\nPRIMARY OOF TEMPORAL SHAP RANKING:"
)


print(
    OOF_ranking[
        [
            "OOF_rank",
            "indicator",
            "OOF_mean_abs_SHAP",
            "OOF_importance_pct",
            "fold_rank_mean",
            "fold_rank_sd",
            "top3_fold_frequency",
            "top5_fold_frequency",
            "top10_fold_frequency"
        ]
    ]
    .to_string(
        index=False
    )
)


print(
    "\nMain output:"
)


print(
    OUTPUT_FILE
)
