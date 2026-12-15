# -*- coding: utf-8 -*-

"""
07_SW_minimum_panel.py
================================================================================

Stage 7:
Strict temporal minimum-indicator benchmark for Surface-Water source sites

IMPORTANT RESEARCH DESIGN
-------------------------
Surface water is treated as ONE integrated system.
River-type and lake/reservoir-type sources are NOT separated.

Development:
    2021-2024

Independent temporal test:
    2025

Strict temporal architecture
----------------------------

PART A — PANEL SELECTION WINDOW
    Early 80% of unique development time points only

    Used for:
        - SHAP/PFI consensus ranking
          (already produced in Stages 5-6)
        - nested subsets
        - expanding-window temporal CV
        - one-standard-error selection
        - determination of k*
        - determination of P_SW_min

PART B — LATE DEVELOPMENT HOLDOUT
    Final 20% of development time points

    NOT used for:
        - SHAP ranking
        - PFI ranking
        - nested-subset performance estimation
        - one-SE threshold
        - k* selection
        - minimum-panel membership

    Used only AFTER P_SW_min is frozen for:
        panel-level internal temporal validation

NOTE:
    This late-development holdout was previously used at Stage 4
    for MODEL-FAMILY selection.

    Therefore it is not globally untouched across the whole study.

    However, it is strictly excluded from Stage-7 PANEL-SIZE and
    PANEL-MEMBERSHIP selection.

PART C — 2025
    2025 is not loaded until:
        - consensus ranking is fixed
        - nested CV is finished
        - k* is fixed
        - P_SW_min is frozen
        - late-development panel validation is completed

    Then:
        refit minimum and full models on ALL 2021-2024
        and evaluate once on 2025.

Model
-----
GradientBoostingRegressor selected at Stage 4.

The tuned hyperparameters are FROZEN.

Hyperparameters are NOT re-optimized for individual k.

This isolates the effect of changing the number of indicators.


ONE-STANDARD-ERROR RULE
-----------------------

For each nested subset size k:

    mean_R2_k
    SE_R2_k
    mean_RMSE_k

Find:

    k_best = argmax(mean_R2_k)

Then:

    R2_best = mean_R2_(k_best)

    SE_best = SE_R2_(k_best)

    threshold_1SE =
        R2_best - SE_best

Primary condition:

    mean_R2_k >= threshold_1SE

Auxiliary RMSE condition:

    mean_RMSE_k <=
        RMSE_TOLERANCE_RATIO
        * best_mean_RMSE

Final:

    k* = smallest k satisfying BOTH conditions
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


SHAP_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "SHAP"
    / "SW_05_SHAP_results.xlsx"
)


PFI_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "PFI"
    / "SW_06_PFI_results.xlsx"
)


OUTPUT_DIR = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "Minimum_panel"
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
    / "SW_07_minimum_panel_STRICT_TEMPORAL.xlsx"
)


# =============================================================================
# Research configuration
# =============================================================================

TARGET_COL = "WQI_Game_CRITIC_Entropy_WQM"

FEATURE_PREFIX = "q_"

TEST_SIZE = 0.20

CV_SPLITS = 5

RANDOM_STATE = 42


# =============================================================================
# Auxiliary RMSE criterion
# =============================================================================

RMSE_TOLERANCE_RATIO = 1.10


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
# 3. REQUIRED FILE QC
# =============================================================================

for file_path in [

    WQI_FILE,
    SELECTED_MODEL_FILE,
    SHAP_FILE,
    PFI_FILE
]:

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n"
            f"{file_path}"
        )


# =============================================================================
# 4. READ OOF SHAP + PFI
#
# No 2025 data are opened.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ OOF SHAP + PFI RANKINGS"
)

print(
    "=" * 80
)


shap_rank = pd.read_excel(
    SHAP_FILE,
    sheet_name="OOF_SHAP_ranking"
)


pfi_rank = pd.read_excel(
    PFI_FILE,
    sheet_name="PFI_ranking"
)


required_shap_cols = [

    "feature",
    "indicator",
    "OOF_rank",
    "OOF_mean_abs_SHAP",
    "fold_rank_sd"
]


required_pfi_cols = [

    "feature",
    "indicator",
    "PFI_rank",
    "PFI_RMSE_increase_mean",
    "fold_rank_sd"
]


for col in required_shap_cols:

    if col not in shap_rank.columns:

        raise KeyError(
            f"Missing SHAP column: "
            f"{col}"
        )


for col in required_pfi_cols:

    if col not in pfi_rank.columns:

        raise KeyError(
            f"Missing PFI column: "
            f"{col}"
        )


# =============================================================================
# 5. CONSENSUS RANKING
# =============================================================================

shap_small = (

    shap_rank[
        required_shap_cols
    ]

    .copy()

    .rename(
        columns={
            "fold_rank_sd":
                "SHAP_fold_rank_sd"
        }
    )
)


pfi_small = (

    pfi_rank[
        required_pfi_cols
    ]

    .copy()

    .rename(
        columns={
            "indicator":
                "indicator_PFI",

            "fold_rank_sd":
                "PFI_fold_rank_sd"
        }
    )
)


consensus = (

    shap_small

    .merge(
        pfi_small,
        on="feature",
        how="inner",
        validate="one_to_one"
    )
)


if len(
    consensus
) == 0:

    raise ValueError(
        "SHAP/PFI merge failed."
    )


# =============================================================================
# Indicator-name QC
# =============================================================================

mismatch = (

    consensus[
        "indicator"
    ].astype(str)

    !=

    consensus[
        "indicator_PFI"
    ].astype(str)
)


if mismatch.any():

    raise ValueError(
        "SHAP/PFI indicator-name mismatch."
    )


consensus = consensus.drop(
    columns=[
        "indicator_PFI"
    ]
)


# =============================================================================
# Consensus rank
# =============================================================================

consensus[
    "consensus_mean_rank"
] = (

    consensus[
        "OOF_rank"
    ]

    +

    consensus[
        "PFI_rank"
    ]

) / 2.0


consensus[
    "consensus_worst_rank"
] = (

    consensus[
        [
            "OOF_rank",
            "PFI_rank"
        ]
    ]

    .max(
        axis=1
    )
)


consensus[
    "combined_rank_instability"
] = np.sqrt(

    consensus[
        "SHAP_fold_rank_sd"
    ] ** 2

    +

    consensus[
        "PFI_fold_rank_sd"
    ] ** 2
)


# =============================================================================
# PRIMARY ORDER
#
# 1. Mean SHAP/PFI rank
# 2. PFI rank
# 3. Lower temporal instability
# 4. SHAP rank
# =============================================================================

consensus = (

    consensus

    .sort_values(
        [
            "consensus_mean_rank",
            "PFI_rank",
            "combined_rank_instability",
            "OOF_rank"
        ],
        ascending=[
            True,
            True,
            True,
            True
        ]
    )

    .reset_index(
        drop=True
    )
)


consensus[
    "consensus_rank"
] = np.arange(
    1,
    len(
        consensus
    ) + 1
)


rank_col = (
    consensus.pop(
        "consensus_rank"
    )
)


consensus.insert(
    0,
    "consensus_rank",
    rank_col
)


FEATURE_ORDER = (
    consensus[
        "feature"
    ]
    .tolist()
)


N_FEATURES = (
    len(
        FEATURE_ORDER
    )
)


print(
    "\nFrozen consensus ranking:"
)


print(

    consensus[
        [
            "consensus_rank",
            "indicator",
            "OOF_rank",
            "PFI_rank",
            "consensus_mean_rank",
            "SHAP_fold_rank_sd",
            "PFI_fold_rank_sd"
        ]
    ]

    .to_string(
        index=False
    )
)


# =============================================================================
# 6. READ DEVELOPMENT DATA ONLY
#
# Still NO 2025.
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
    "2025 remains unopened."
)


# =============================================================================
# 7. TARGET RESOLUTION
# =============================================================================

def resolve_target_column(
    data,
    requested
):

    if requested in data.columns:

        print(
            f"Using requested target: "
            f"{requested}"
        )

        return requested


    for candidate in [

        "WQI",
        "WQI_v1"
    ]:

        if candidate in data.columns:

            print(
                "\nWARNING:"
            )

            print(
                f"Requested target "
                f"'{requested}' not found."
            )

            print(
                f"Using V1 target "
                f"'{candidate}'."
            )

            return candidate


    raise KeyError(
        "No valid WQI target found."
    )


TARGET_DEV_SOURCE = (
    resolve_target_column(
        wqi_dev,
        TARGET_COL
    )
)


# =============================================================================
# 8. FEATURE UNIVERSE QC
# =============================================================================

available_features = [

    col

    for col in q_dev.columns

    if str(
        col
    ).startswith(
        FEATURE_PREFIX
    )
]


if set(
    available_features
) != set(
    FEATURE_ORDER
):

    raise ValueError(
        "\nFeature universe differs between "
        "Q_dev and SHAP/PFI ranking.\n"
        f"Ranking only: "
        f"{set(FEATURE_ORDER) - set(available_features)}\n"
        f"Q_dev only: "
        f"{set(available_features) - set(FEATURE_ORDER)}"
    )


print(
    f"N ranked features = "
    f"{N_FEATURES}"
)


# =============================================================================
# 9. MERGE DEVELOPMENT DATA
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


meta_dev = (

    wqi_dev[
        META_COLS
        + [
            TARGET_DEV_SOURCE
        ]
    ]

    .copy()

    .rename(
        columns={
            TARGET_DEV_SOURCE:
                "__TARGET__"
        }
    )
)


dev_data = (

    q_dev[
        [
            "record_id"
        ]
        + FEATURE_ORDER
    ]

    .merge(
        meta_dev,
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
# 10. NUMERIC QC
# =============================================================================

for feature in FEATURE_ORDER:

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
        FEATURE_ORDER
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "Development features contain NaN."
    )


if (
    dev_data[
        "__TARGET__"
    ]
    .isna()
    .any()
):

    raise ValueError(
        "Development target contains NaN."
    )


# =============================================================================
# 11. TEMPORAL KEY
# =============================================================================

def build_time_key(
    data,
    dataset_name
):

    # -------------------------------------------------------------------------
    # Preferred = actual sampling date
    # -------------------------------------------------------------------------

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
                f"{dataset_name}: "
                f"time key = sampling date"
            )


            print(
                f"{dataset_name}: "
                f"unique dates = "
                f"{unique_dates}"
            )


            return (
                t.dt.normalize()
            )


    # -------------------------------------------------------------------------
    # Fallback = year
    # -------------------------------------------------------------------------

    if "年份" not in data.columns:

        raise ValueError(
            f"{dataset_name}: "
            f"no usable time variable."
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
    dev_data,
    "Development"
)


if (
    dev_data[
        "__TIME__"
    ]
    .isna()
    .any()
):

    raise ValueError(
        "Invalid development time values."
    )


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
# 12. SPLIT DEVELOPMENT BY UNIQUE TIME
#
# EARLY 80%:
#     panel selection
#
# LATE 20%:
#     post-selection panel validation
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


if n_unique_times < 3:

    raise ValueError(
        "Too few unique development times."
    )


n_selection_times = int(
    np.floor(
        n_unique_times
        * (
            1
            - TEST_SIZE
        )
    )
)


n_selection_times = max(
    2,
    n_selection_times
)


n_selection_times = min(
    n_unique_times - 1,
    n_selection_times
)


selection_times = (
    unique_times[
        :n_selection_times
    ]
)


late_holdout_times = (
    unique_times[
        n_selection_times:
    ]
)


selection_cutoff = (
    selection_times[-1]
)


late_holdout_start = (
    late_holdout_times[0]
)


selection_data = (

    dev_data.loc[
        dev_data[
            "__TIME__"
        ]
        <= selection_cutoff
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
        >= late_holdout_start
    ]

    .copy()

    .reset_index(
        drop=True
    )
)


# =============================================================================
# Strict temporal assertion
# =============================================================================

if not (

    selection_data[
        "__TIME__"
    ].max()

    <

    late_holdout_data[
        "__TIME__"
    ].min()
):

    raise ValueError(
        "Selection and late holdout overlap."
    )


print(
    "\n"
    + "=" * 80
)

print(
    "STRICT STAGE-7 DEVELOPMENT SPLIT"
)

print(
    "=" * 80
)


print(
    f"Panel-selection N = "
    f"{len(selection_data)}"
)


print(
    "Selection period:"
)


print(
    selection_data[
        "__TIME__"
    ].min(),
    "->",
    selection_data[
        "__TIME__"
    ].max()
)


print(
    f"\nLate-development holdout N = "
    f"{len(late_holdout_data)}"
)


print(
    "Late holdout period:"
)


print(
    late_holdout_data[
        "__TIME__"
    ].min(),
    "->",
    late_holdout_data[
        "__TIME__"
    ].max()
)


print(
    "\nIMPORTANT:"
)


print(
    "Late-development holdout will NOT participate "
    "in k* or panel membership selection."
)


# =============================================================================
# 13. LOAD FROZEN MODEL
# =============================================================================

selected_model = joblib.load(
    SELECTED_MODEL_FILE
)


print(
    "\n"
    + "=" * 80
)

print(
    "FROZEN MODEL"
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
# Feature universe QC against original full model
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
        FEATURE_ORDER
    ):

        raise ValueError(
            "Frozen model feature universe differs "
            "from SHAP/PFI ranking universe."
        )


# =============================================================================
# 14. EXPANDING-TIME CV
#
# IMPORTANT:
# ONLY selection_data is used.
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
        len(
            times
        )
        - 1
    )


    actual_splits = min(
        n_splits,
        max_splits
    )


    if actual_splits < 2:

        raise ValueError(
            "Insufficient times for temporal CV."
        )


    blocks = np.array_split(
        times,
        actual_splits + 1
    )


    cv = []

    rows = []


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
            len(
                train_idx
            ) == 0

            or

            len(
                validation_idx
            ) == 0
        ):

            continue


        train_end = (

            data.loc[
                train_idx,
                "__TIME__"
            ]

            .max()
        )


        validation_start = (

            data.loc[
                validation_idx,
                "__TIME__"
            ]

            .min()
        )


        if not (
            train_end
            < validation_start
        ):

            raise ValueError(
                f"Temporal leakage in fold "
                f"{fold + 1}."
            )


        cv.append(
            (
                train_idx,
                validation_idx
            )
        )


        rows.append({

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


    if len(
        cv
    ) < 2:

        raise ValueError(
            "Fewer than two valid temporal folds."
        )


    return (
        cv,
        pd.DataFrame(
            rows
        )
    )


temporal_cv, cv_summary = (
    make_expanding_time_cv(
        selection_data,
        CV_SPLITS
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "PANEL-SELECTION TEMPORAL CV"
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
# 15. VERIFY THAT STAGE-7 SELECTION CV MATCHES SHAP/PFI TIME DESIGN
# =============================================================================

def normalize_cv_table(
    table
):

    out = table.copy()


    date_cols = [

        "train_start",
        "train_end",
        "validation_start",
        "validation_end"
    ]


    for col in date_cols:

        if col in out.columns:

            out[
                col
            ] = pd.to_datetime(
                out[
                    col
                ]
            )


    keep = [

        "fold",
        "train_N",
        "validation_N",
        "train_start",
        "train_end",
        "validation_start",
        "validation_end"
    ]


    return (

        out[
            keep
        ]

        .reset_index(
            drop=True
        )
    )


try:

    shap_cv = pd.read_excel(
        SHAP_FILE,
        sheet_name="Temporal_CV_folds"
    )


    pfi_cv = pd.read_excel(
        PFI_FILE,
        sheet_name="Temporal_CV_folds"
    )


    stage7_cv_norm = normalize_cv_table(
        cv_summary
    )


    shap_cv_norm = normalize_cv_table(
        shap_cv
    )


    pfi_cv_norm = normalize_cv_table(
        pfi_cv
    )


    shap_match = (
        stage7_cv_norm.equals(
            shap_cv_norm
        )
    )


    pfi_match = (
        stage7_cv_norm.equals(
            pfi_cv_norm
        )
    )


    print(
        "\nTemporal fold consistency:"
    )


    print(
        f"Stage 7 vs SHAP: "
        f"{'PASS' if shap_match else 'WARNING'}"
    )


    print(
        f"Stage 7 vs PFI : "
        f"{'PASS' if pfi_match else 'WARNING'}"
    )


except Exception as e:

    shap_match = np.nan
    pfi_match = np.nan


    print(
        "\nCould not verify SHAP/PFI CV match:"
    )


    print(
        str(e)
    )


# =============================================================================
# 16. BUILD NESTED SUBSETS
# =============================================================================

nested_subsets = {

    k:
        FEATURE_ORDER[
            :k
        ]

    for k in range(
        1,
        N_FEATURES + 1
    )
}


# =============================================================================
# 17. TEMPORAL CV FOR EVERY NESTED SUBSET
#
# ONLY early selection_data.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "EVALUATE NESTED SUBSETS — SELECTION WINDOW ONLY"
)

print(
    "=" * 80
)


fold_result_rows = []

summary_rows = []


for k in range(
    1,
    N_FEATURES + 1
):


    subset_features = (
        nested_subsets[
            k
        ]
    )


    subset_indicators = [

        feature[
            len(
                FEATURE_PREFIX
            ):
        ]

        for feature in subset_features
    ]


    print(
        f"\n{k:2d}/{N_FEATURES}: "
        f"k={k}"
    )


    fold_metrics = []


    for fold_number, (
        train_idx,
        validation_idx
    ) in enumerate(
        temporal_cv,
        start=1
    ):


        train = (
            selection_data.iloc[
                train_idx
            ]
        )


        validation = (
            selection_data.iloc[
                validation_idx
            ]
        )


        X_train = (
            train[
                subset_features
            ]
        )


        y_train = (
            train[
                "__TARGET__"
            ]
        )


        X_val = (
            validation[
                subset_features
            ]
        )


        y_val = (
            validation[
                "__TARGET__"
            ]
        )


        # ---------------------------------------------------------------------
        # Frozen algorithm + frozen tuned hyperparameters
        # ---------------------------------------------------------------------

        model = clone(
            selected_model
        )


        model.fit(
            X_train,
            y_train
        )


        pred = (
            model.predict(
                X_val
            )
        )


        metrics = (
            calculate_metrics(
                y_val,
                pred
            )
        )


        fold_metrics.append(
            metrics
        )


        fold_result_rows.append({

            "k":
                k,

            "fold":
                fold_number,

            "features":
                " | ".join(
                    subset_features
                ),

            "indicators":
                " | ".join(
                    subset_indicators
                ),

            "train_N":
                len(
                    train
                ),

            "validation_N":
                len(
                    validation
                ),

            "train_start":
                train[
                    "__TIME__"
                ].min(),

            "train_end":
                train[
                    "__TIME__"
                ].max(),

            "validation_start":
                validation[
                    "__TIME__"
                ].min(),

            "validation_end":
                validation[
                    "__TIME__"
                ].max(),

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


    fold_df = pd.DataFrame(
        fold_metrics
    )


    n_folds = (
        len(
            fold_df
        )
    )


    # -------------------------------------------------------------------------
    # R2
    # -------------------------------------------------------------------------

    mean_R2 = (
        fold_df[
            "R2"
        ].mean()
    )


    sd_R2 = (
        fold_df[
            "R2"
        ].std(
            ddof=1
        )
    )


    SE_R2 = (

        sd_R2
        / np.sqrt(
            n_folds
        )

        if n_folds > 1

        else np.nan
    )


    # -------------------------------------------------------------------------
    # RMSE
    # -------------------------------------------------------------------------

    mean_RMSE = (
        fold_df[
            "RMSE"
        ].mean()
    )


    sd_RMSE = (
        fold_df[
            "RMSE"
        ].std(
            ddof=1
        )
    )


    SE_RMSE = (

        sd_RMSE
        / np.sqrt(
            n_folds
        )

        if n_folds > 1

        else np.nan
    )


    # -------------------------------------------------------------------------
    # MAE
    # -------------------------------------------------------------------------

    mean_MAE = (
        fold_df[
            "MAE"
        ].mean()
    )


    sd_MAE = (
        fold_df[
            "MAE"
        ].std(
            ddof=1
        )
    )


    SE_MAE = (

        sd_MAE
        / np.sqrt(
            n_folds
        )

        if n_folds > 1

        else np.nan
    )


    summary_rows.append({

        "k":
            k,

        "N_features":
            k,

        "features":
            " | ".join(
                subset_features
            ),

        "indicators":
            " | ".join(
                subset_indicators
            ),

        "N_folds":
            n_folds,

        "mean_R2":
            mean_R2,

        "sd_R2":
            sd_R2,

        "SE_R2":
            SE_R2,

        "mean_RMSE":
            mean_RMSE,

        "sd_RMSE":
            sd_RMSE,

        "SE_RMSE":
            SE_RMSE,

        "mean_MAE":
            mean_MAE,

        "sd_MAE":
            sd_MAE,

        "SE_MAE":
            SE_MAE
    })


    print(
        f"    R2={mean_R2:.6f}, "
        f"SE={SE_R2:.6f}, "
        f"RMSE={mean_RMSE:.6f}"
    )


nested_fold_results = pd.DataFrame(
    fold_result_rows
)


nested_summary = pd.DataFrame(
    summary_rows
)


# =============================================================================
# 18. FIND BEST k
# =============================================================================

best_ordered = (

    nested_summary

    .sort_values(
        [
            "mean_R2",
            "mean_RMSE",
            "k"
        ],
        ascending=[
            False,
            True,
            True
        ]
    )

    .reset_index(
        drop=True
    )
)


best_row = (
    best_ordered.iloc[
        0
    ]
)


K_BEST = int(
    best_row[
        "k"
    ]
)


R2_BEST = float(
    best_row[
        "mean_R2"
    ]
)


SE_BEST = float(
    best_row[
        "SE_R2"
    ]
)


ONE_SE_THRESHOLD = (

    R2_BEST
    - SE_BEST
)


# =============================================================================
# 19. RMSE AUXILIARY THRESHOLD
# =============================================================================

BEST_MEAN_RMSE = float(

    nested_summary[
        "mean_RMSE"
    ].min()
)


RMSE_THRESHOLD = (

    RMSE_TOLERANCE_RATIO
    * BEST_MEAN_RMSE
)


# =============================================================================
# 20. ONE-SE + RMSE PASS/FAIL
# =============================================================================

nested_summary[
    "one_SE_R2_pass"
] = (

    nested_summary[
        "mean_R2"
    ]

    >=

    ONE_SE_THRESHOLD
)


nested_summary[
    "RMSE_aux_pass"
] = (

    nested_summary[
        "mean_RMSE"
    ]

    <=

    RMSE_THRESHOLD
)


nested_summary[
    "eligible_for_minimum"
] = (

    nested_summary[
        "one_SE_R2_pass"
    ]

    &

    nested_summary[
        "RMSE_aux_pass"
    ]
)


eligible = (

    nested_summary.loc[
        nested_summary[
            "eligible_for_minimum"
        ]
    ]

    .sort_values(
        "k"
    )
)


if len(
    eligible
) == 0:

    raise ValueError(
        "No subset satisfies both "
        "one-SE and RMSE constraints."
    )


selected_row = (
    eligible.iloc[
        0
    ]
)


K_STAR = int(
    selected_row[
        "k"
    ]
)


SELECTED_FEATURES = (
    nested_subsets[
        K_STAR
    ]
)


SELECTED_INDICATORS = [

    feature[
        len(
            FEATURE_PREFIX
        ):
    ]

    for feature in SELECTED_FEATURES
]


# =============================================================================
# 21. FULL-PANEL SELECTION-CV BENCHMARK
# =============================================================================

full_selection_row = (

    nested_summary.loc[
        nested_summary[
            "k"
        ]
        .eq(
            N_FEATURES
        )
    ]

    .iloc[
        0
    ]
)


FULL_SELECTION_R2 = float(
    full_selection_row[
        "mean_R2"
    ]
)


FULL_SELECTION_RMSE = float(
    full_selection_row[
        "mean_RMSE"
    ]
)


FULL_SELECTION_MAE = float(
    full_selection_row[
        "mean_MAE"
    ]
)


# =============================================================================
# 22. PERFORMANCE DIFFERENCES
# =============================================================================

nested_summary[
    "R2_difference_vs_full"
] = (

    nested_summary[
        "mean_R2"
    ]

    -

    FULL_SELECTION_R2
)


nested_summary[
    "RMSE_ratio_vs_full"
] = (

    nested_summary[
        "mean_RMSE"
    ]

    /

    FULL_SELECTION_RMSE
)


nested_summary[
    "RMSE_increase_pct_vs_full"
] = (

    100

    * (
        nested_summary[
            "mean_RMSE"
        ]

        -

        FULL_SELECTION_RMSE
    )

    /

    FULL_SELECTION_RMSE
)


# =============================================================================
# 23. FREEZE P_SW_min
# =============================================================================

selected_panel_table = pd.DataFrame({

    "panel_order":
        np.arange(
            1,
            K_STAR + 1
        ),

    "feature":
        SELECTED_FEATURES,

    "indicator":
        SELECTED_INDICATORS
})


consensus_indexed = (
    consensus.set_index(
        "feature"
    )
)


selected_panel_table[
    "SHAP_rank"
] = [

    consensus_indexed.loc[
        feature,
        "OOF_rank"
    ]

    for feature in SELECTED_FEATURES
]


selected_panel_table[
    "PFI_rank"
] = [

    consensus_indexed.loc[
        feature,
        "PFI_rank"
    ]

    for feature in SELECTED_FEATURES
]


selected_panel_table[
    "consensus_rank"
] = [

    consensus_indexed.loc[
        feature,
        "consensus_rank"
    ]

    for feature in SELECTED_FEATURES
]


print(
    "\n"
    + "=" * 80
)

print(
    "ONE-STANDARD-ERROR PANEL SELECTION"
)

print(
    "=" * 80
)


print(
    f"k_best = "
    f"{K_BEST}"
)


print(
    f"Best mean R2 = "
    f"{R2_BEST:.6f}"
)


print(
    f"SE(best) = "
    f"{SE_BEST:.6f}"
)


print(
    f"One-SE threshold = "
    f"{ONE_SE_THRESHOLD:.6f}"
)


print(
    f"Best mean RMSE = "
    f"{BEST_MEAN_RMSE:.6f}"
)


print(
    f"RMSE threshold = "
    f"{RMSE_THRESHOLD:.6f}"
)


print(
    "\n"
    + "=" * 80
)

print(
    "P_SW_min FROZEN"
)

print(
    "=" * 80
)


print(
    f"k* = {K_STAR}"
)


for i, indicator in enumerate(
    SELECTED_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


print(
    "\nSelection-window temporal CV:"
)


print(
    f"Minimum R2   = "
    f"{selected_row['mean_R2']:.6f}"
)


print(
    f"Minimum RMSE = "
    f"{selected_row['mean_RMSE']:.6f}"
)


print(
    f"Minimum MAE  = "
    f"{selected_row['mean_MAE']:.6f}"
)


print(
    f"\nFull-{N_FEATURES} R2   = "
    f"{FULL_SELECTION_R2:.6f}"
)


print(
    f"Full-{N_FEATURES} RMSE = "
    f"{FULL_SELECTION_RMSE:.6f}"
)


# =============================================================================
# 24. INTERNAL LATE-DEVELOPMENT VALIDATION
#
# P_SW_min is already frozen.
#
# Train only on early selection window.
# Test on late 20% development.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "LATE-DEVELOPMENT PANEL VALIDATION"
)

print(
    "=" * 80
)


X_selection_min = (
    selection_data[
        SELECTED_FEATURES
    ]
)


X_selection_full = (
    selection_data[
        FEATURE_ORDER
    ]
)


y_selection = (
    selection_data[
        "__TARGET__"
    ]
)


X_late_min = (
    late_holdout_data[
        SELECTED_FEATURES
    ]
)


X_late_full = (
    late_holdout_data[
        FEATURE_ORDER
    ]
)


y_late = (
    late_holdout_data[
        "__TARGET__"
    ]
)


# =============================================================================
# Fit selection-window minimum model
# =============================================================================

minimum_model_selection = clone(
    selected_model
)


minimum_model_selection.fit(
    X_selection_min,
    y_selection
)


# =============================================================================
# Fit selection-window full model
# =============================================================================

full_model_selection = clone(
    selected_model
)


full_model_selection.fit(
    X_selection_full,
    y_selection
)


# =============================================================================
# Predict late holdout
# =============================================================================

late_pred_min = (
    minimum_model_selection.predict(
        X_late_min
    )
)


late_pred_full = (
    full_model_selection.predict(
        X_late_full
    )
)


late_metrics_min = (
    calculate_metrics(
        y_late,
        late_pred_min
    )
)


late_metrics_full = (
    calculate_metrics(
        y_late,
        late_pred_full
    )
)


internal_late_holdout = pd.DataFrame(
    [

        {
            "panel":
                f"Full_{N_FEATURES}",

            "N_features":
                N_FEATURES,

            "R2":
                late_metrics_full[
                    "R2"
                ],

            "RMSE":
                late_metrics_full[
                    "RMSE"
                ],

            "MAE":
                late_metrics_full[
                    "MAE"
                ]
        },

        {
            "panel":
                "Minimum_panel",

            "N_features":
                K_STAR,

            "R2":
                late_metrics_min[
                    "R2"
                ],

            "RMSE":
                late_metrics_min[
                    "RMSE"
                ],

            "MAE":
                late_metrics_min[
                    "MAE"
                ]
        }
    ]
)


late_full_R2 = (
    late_metrics_full[
        "R2"
    ]
)


late_full_RMSE = (
    late_metrics_full[
        "RMSE"
    ]
)


internal_late_holdout[
    "R2_difference_vs_full"
] = (

    internal_late_holdout[
        "R2"
    ]

    -

    late_full_R2
)


internal_late_holdout[
    "RMSE_ratio_vs_full"
] = (

    internal_late_holdout[
        "RMSE"
    ]

    /

    late_full_RMSE
)


internal_late_holdout[
    "RMSE_increase_pct_vs_full"
] = (

    100

    * (
        internal_late_holdout[
            "RMSE"
        ]

        -

        late_full_RMSE
    )

    /

    late_full_RMSE
)


print(
    internal_late_holdout.to_string(
        index=False
    )
)


# =============================================================================
# 25. LATE-HOLDOUT RECORD-LEVEL PREDICTIONS
# =============================================================================

late_prediction_cols = [

    "record_id",
    "年份",
    "采样时间",
    "水源地名称",
    "水源地类型"
]


late_prediction_cols = [

    c

    for c in late_prediction_cols

    if c in late_holdout_data.columns
]


late_predictions = (

    late_holdout_data[
        late_prediction_cols
    ]

    .copy()
)


late_predictions[
    "observed_WQI"
] = (
    y_late.values
)


late_predictions[
    "pred_full"
] = (
    late_pred_full
)


late_predictions[
    "pred_minimum"
] = (
    late_pred_min
)


late_predictions[
    "error_full"
] = (

    late_predictions[
        "pred_full"
    ]

    -

    late_predictions[
        "observed_WQI"
    ]
)


late_predictions[
    "error_minimum"
] = (

    late_predictions[
        "pred_minimum"
    ]

    -

    late_predictions[
        "observed_WQI"
    ]
)


# =============================================================================
# 26. SAVE SELECTION-WINDOW MODELS
# =============================================================================

joblib.dump(

    minimum_model_selection,

    MODEL_DIR
    / "SW_MINIMUM_PANEL_MODEL_selection_window.joblib"
)


joblib.dump(

    full_model_selection,

    MODEL_DIR
    / "SW_FULL_MODEL_selection_window.joblib"
)


# =============================================================================
# 27. REFIT FROZEN PANELS ON ALL 2021-2024
#
# After:
#     ranking frozen
#     k* frozen
#     panel membership frozen
#     late-development validation completed
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "REFIT FROZEN PANELS ON ALL 2021-2024"
)

print(
    "=" * 80
)


X_dev_min = (
    dev_data[
        SELECTED_FEATURES
    ]
)


X_dev_full = (
    dev_data[
        FEATURE_ORDER
    ]
)


y_dev_full = (
    dev_data[
        "__TARGET__"
    ]
)


minimum_model_final = clone(
    selected_model
)


minimum_model_final.fit(
    X_dev_min,
    y_dev_full
)


full_model_final = clone(
    selected_model
)


full_model_final.fit(
    X_dev_full,
    y_dev_full
)


joblib.dump(

    minimum_model_final,

    MODEL_DIR
    / "SW_MINIMUM_PANEL_MODEL_final_all_dev.joblib"
)


joblib.dump(

    full_model_final,

    MODEL_DIR
    / "SW_FULL_MODEL_final_all_dev.joblib"
)


# =============================================================================
# 28. ONLY NOW LOAD 2025
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "P_SW_min IS FROZEN — NOW LOAD 2025"
)

print(
    "=" * 80
)


wqi_2025 = pd.read_excel(
    WQI_FILE,
    sheet_name="WQI_2025"
)


q_2025 = pd.read_excel(
    WQI_FILE,
    sheet_name="Q_2025"
)


TARGET_2025_SOURCE = (
    resolve_target_column(
        wqi_2025,
        TARGET_COL
    )
)


# =============================================================================
# 29. BUILD 2025 DATASET
# =============================================================================

META_2025 = [

    "record_id",
    "年份",
    "采样时间",
    "水源地名称",
    "水源地类型",
    "行政区",
    "区县"
]


META_2025 = [

    c

    for c in META_2025

    if c in wqi_2025.columns
]


meta_2025 = (

    wqi_2025[
        META_2025
        + [
            TARGET_2025_SOURCE
        ]
    ]

    .copy()

    .rename(
        columns={
            TARGET_2025_SOURCE:
                "__TARGET__"
        }
    )
)


test_data = (

    q_2025[
        [
            "record_id"
        ]
        + FEATURE_ORDER
    ]

    .merge(
        meta_2025,
        on="record_id",
        how="inner",
        validate="one_to_one"
    )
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
# Numeric QC
# =============================================================================

for feature in FEATURE_ORDER:

    test_data[
        feature
    ] = pd.to_numeric(
        test_data[
            feature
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
    test_data[
        FEATURE_ORDER
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "2025 features contain NaN."
    )


if (
    test_data[
        "__TARGET__"
    ]
    .isna()
    .any()
):

    raise ValueError(
        "2025 target contains NaN."
    )


# =============================================================================
# Temporal key
# =============================================================================

test_data[
    "__TIME__"
] = build_time_key(
    test_data,
    "2025"
)


if (
    test_data[
        "__TIME__"
    ]
    .isna()
    .any()
):

    raise ValueError(
        "Invalid 2025 time values."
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
# Final temporal leakage assertion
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


if not (
    dev_latest
    < test_earliest
):

    raise ValueError(
        "Development/2025 temporal overlap."
    )


print(
    "\nFinal temporal separation:"
)


print(
    "Development latest:",
    dev_latest
)


print(
    "2025 earliest:",
    test_earliest
)


print(
    "PASS"
)


# =============================================================================
# 30. 2025 INDEPENDENT EVALUATION
# =============================================================================

y_2025 = (
    test_data[
        "__TARGET__"
    ]
)


pred_min_2025 = (
    minimum_model_final.predict(
        test_data[
            SELECTED_FEATURES
        ]
    )
)


pred_full_2025 = (
    full_model_final.predict(
        test_data[
            FEATURE_ORDER
        ]
    )
)


metrics_min_2025 = (
    calculate_metrics(
        y_2025,
        pred_min_2025
    )
)


metrics_full_2025 = (
    calculate_metrics(
        y_2025,
        pred_full_2025
    )
)


independent_2025 = pd.DataFrame(
    [

        {
            "panel":
                f"Full_{N_FEATURES}",

            "N_features":
                N_FEATURES,

            "R2":
                metrics_full_2025[
                    "R2"
                ],

            "RMSE":
                metrics_full_2025[
                    "RMSE"
                ],

            "MAE":
                metrics_full_2025[
                    "MAE"
                ]
        },

        {
            "panel":
                "Minimum_panel",

            "N_features":
                K_STAR,

            "R2":
                metrics_min_2025[
                    "R2"
                ],

            "RMSE":
                metrics_min_2025[
                    "RMSE"
                ],

            "MAE":
                metrics_min_2025[
                    "MAE"
                ]
        }
    ]
)


full_2025_R2 = (
    metrics_full_2025[
        "R2"
    ]
)


full_2025_RMSE = (
    metrics_full_2025[
        "RMSE"
    ]
)


independent_2025[
    "R2_difference_vs_full"
] = (

    independent_2025[
        "R2"
    ]

    -

    full_2025_R2
)


independent_2025[
    "RMSE_ratio_vs_full"
] = (

    independent_2025[
        "RMSE"
    ]

    /

    full_2025_RMSE
)


independent_2025[
    "RMSE_increase_pct_vs_full"
] = (

    100

    * (
        independent_2025[
            "RMSE"
        ]

        -

        full_2025_RMSE
    )

    /

    full_2025_RMSE
)


# =============================================================================
# 31. 2025 RECORD-LEVEL PREDICTIONS
# =============================================================================

prediction_cols = [

    "record_id",
    "年份",
    "采样时间",
    "水源地名称",
    "水源地类型"
]


prediction_cols = [

    c

    for c in prediction_cols

    if c in test_data.columns
]


predictions_2025 = (

    test_data[
        prediction_cols
    ]

    .copy()
)


predictions_2025[
    "observed_WQI"
] = (
    y_2025.values
)


predictions_2025[
    "pred_full"
] = (
    pred_full_2025
)


predictions_2025[
    "pred_minimum"
] = (
    pred_min_2025
)


predictions_2025[
    "error_full"
] = (

    predictions_2025[
        "pred_full"
    ]

    -

    predictions_2025[
        "observed_WQI"
    ]
)


predictions_2025[
    "error_minimum"
] = (

    predictions_2025[
        "pred_minimum"
    ]

    -

    predictions_2025[
        "observed_WQI"
    ]
)


predictions_2025[
    "abs_error_full"
] = (

    predictions_2025[
        "error_full"
    ]
    .abs()
)


predictions_2025[
    "abs_error_minimum"
] = (

    predictions_2025[
        "error_minimum"
    ]
    .abs()
)


# =============================================================================
# 32. DATASET SPLIT SUMMARY
# =============================================================================

split_summary = pd.DataFrame(
    [

        {
            "dataset":
                "Panel_selection_window",

            "N":
                len(
                    selection_data
                ),

            "time_start":
                selection_data[
                    "__TIME__"
                ].min(),

            "time_end":
                selection_data[
                    "__TIME__"
                ].max(),

            "role":
                (
                    "SHAP/PFI ranking basis + "
                    "nested subsets + one-SE k* selection"
                )
        },

        {
            "dataset":
                "Late_development_holdout",

            "N":
                len(
                    late_holdout_data
                ),

            "time_start":
                late_holdout_data[
                    "__TIME__"
                ].min(),

            "time_end":
                late_holdout_data[
                    "__TIME__"
                ].max(),

            "role":
                (
                    "Post-selection panel-level "
                    "internal temporal validation only"
                )
        },

        {
            "dataset":
                "Full_development_refit",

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
                    "Final refit after minimum panel frozen"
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
                "Independent temporal test"
        }
    ]
)


# =============================================================================
# 33. SELECTION SUMMARY
# =============================================================================

selection_summary = pd.DataFrame(
    [

        {
            "item":
                "Total candidate features",

            "value":
                N_FEATURES
        },

        {
            "item":
                "Panel-selection N",

            "value":
                len(
                    selection_data
                )
        },

        {
            "item":
                "Late holdout N",

            "value":
                len(
                    late_holdout_data
                )
        },

        {
            "item":
                "Best-CV k",

            "value":
                K_BEST
        },

        {
            "item":
                "Best mean R2",

            "value":
                R2_BEST
        },

        {
            "item":
                "SE(best R2)",

            "value":
                SE_BEST
        },

        {
            "item":
                "One-SE threshold",

            "value":
                ONE_SE_THRESHOLD
        },

        {
            "item":
                "Best mean RMSE",

            "value":
                BEST_MEAN_RMSE
        },

        {
            "item":
                "RMSE tolerance ratio",

            "value":
                RMSE_TOLERANCE_RATIO
        },

        {
            "item":
                "RMSE threshold",

            "value":
                RMSE_THRESHOLD
        },

        {
            "item":
                "Selected k*",

            "value":
                K_STAR
        },

        {
            "item":
                "Selected indicators",

            "value":
                " | ".join(
                    SELECTED_INDICATORS
                )
        },

        {
            "item":
                "Selection CV minimum R2",

            "value":
                selected_row[
                    "mean_R2"
                ]
        },

        {
            "item":
                "Selection CV minimum RMSE",

            "value":
                selected_row[
                    "mean_RMSE"
                ]
        },

        {
            "item":
                "Late-holdout minimum R2",

            "value":
                late_metrics_min[
                    "R2"
                ]
        },

        {
            "item":
                "Late-holdout minimum RMSE",

            "value":
                late_metrics_min[
                    "RMSE"
                ]
        },

        {
            "item":
                "2025 minimum R2",

            "value":
                metrics_min_2025[
                    "R2"
                ]
        },

        {
            "item":
                "2025 minimum RMSE",

            "value":
                metrics_min_2025[
                    "RMSE"
                ]
        }
    ]
)


# =============================================================================
# 34. METHODS CONFIG
# =============================================================================

methods_config = pd.DataFrame(
    [

        {
            "item":
                "Surface-water design",

            "value":
                (
                    "All surface-water source sites "
                    "modeled jointly"
                )
        },

        {
            "item":
                "Development",

            "value":
                "2021-2024"
        },

        {
            "item":
                "Panel-selection window",

            "value":
                (
                    "Earliest 80% of unique "
                    "development sampling times"
                )
        },

        {
            "item":
                "Late development holdout",

            "value":
                (
                    "Latest 20% of development "
                    "sampling times"
                )
        },

        {
            "item":
                "Important late-holdout note",

            "value":
                (
                    "Previously used at Stage 4 for "
                    "model-family selection; excluded "
                    "from Stage-7 panel-size and "
                    "panel-membership selection"
                )
        },

        {
            "item":
                "Ranking",

            "value":
                (
                    "OOF temporal SHAP + "
                    "OOF temporal PFI"
                )
        },

        {
            "item":
                "Consensus rank",

            "value":
                (
                    "(SHAP rank + PFI rank)/2; "
                    "ties by PFI rank, then "
                    "temporal rank stability"
                )
        },

        {
            "item":
                "Model",

            "value":
                selected_model
                .__class__
                .__name__
        },

        {
            "item":
                "Hyperparameters",

            "value":
                (
                    "Frozen from Stage 4; "
                    "not re-tuned for each k"
                )
        },

        {
            "item":
                "Selection temporal CV",

            "value":
                (
                    "Expanding-window CV within "
                    "early development window only"
                )
        },

        {
            "item":
                "One-SE rule",

            "value":
                (
                    "Smallest k with mean R2 >= "
                    "best mean R2 - SE(best)"
                )
        },

        {
            "item":
                "RMSE auxiliary constraint",

            "value":
                (
                    f"mean RMSE <= "
                    f"{RMSE_TOLERANCE_RATIO:.2f} "
                    f"x best mean RMSE"
                )
        },

        {
            "item":
                "Internal panel validation",

            "value":
                (
                    "Train on early development; "
                    "test on late development only "
                    "after P_SW_min frozen"
                )
        },

        {
            "item":
                "Final refit",

            "value":
                (
                    "Frozen minimum/full panel refit "
                    "on all 2021-2024"
                )
        },

        {
            "item":
                "2025",

            "value":
                (
                    "Loaded only after panel selection "
                    "and late-development validation"
                )
        },

        {
            "item":
                "Stage7_SHAP_fold_match",

            "value":
                shap_match
        },

        {
            "item":
                "Stage7_PFI_fold_match",

            "value":
                pfi_match
        }
    ]
)


# =============================================================================
# 35. WRITE OUTPUT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE STRICT-TEMPORAL STAGE-7 RESULTS"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    consensus.to_excel(
        writer,
        sheet_name="Consensus_ranking",
        index=False
    )


    split_summary.to_excel(
        writer,
        sheet_name="Dataset_split",
        index=False
    )


    cv_summary.to_excel(
        writer,
        sheet_name="Selection_CV_folds",
        index=False
    )


    nested_summary.to_excel(
        writer,
        sheet_name="Nested_selection_CV",
        index=False
    )


    nested_fold_results.to_excel(
        writer,
        sheet_name="Nested_CV_by_fold",
        index=False
    )


    selection_summary.to_excel(
        writer,
        sheet_name="OneSE_selection",
        index=False
    )


    selected_panel_table.to_excel(
        writer,
        sheet_name="Selected_panel",
        index=False
    )


    internal_late_holdout.to_excel(
        writer,
        sheet_name="Late_internal_holdout",
        index=False
    )


    late_predictions.to_excel(
        writer,
        sheet_name="Late_predictions",
        index=False
    )


    independent_2025.to_excel(
        writer,
        sheet_name="Independent_2025",
        index=False
    )


    predictions_2025.to_excel(
        writer,
        sheet_name="Predictions_2025",
        index=False
    )


    methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 36. CSV OUTPUTS
# =============================================================================

consensus.to_csv(

    OUTPUT_DIR
    / "SW_07_STRICT_consensus_ranking.csv",

    index=False,

    encoding="utf-8-sig"
)


nested_summary.to_csv(

    OUTPUT_DIR
    / "SW_07_STRICT_nested_selection_CV.csv",

    index=False,

    encoding="utf-8-sig"
)


selected_panel_table.to_csv(

    OUTPUT_DIR
    / "SW_07_STRICT_selected_panel.csv",

    index=False,

    encoding="utf-8-sig"
)


internal_late_holdout.to_csv(

    OUTPUT_DIR
    / "SW_07_STRICT_late_holdout.csv",

    index=False,

    encoding="utf-8-sig"
)


independent_2025.to_csv(

    OUTPUT_DIR
    / "SW_07_STRICT_independent_2025.csv",

    index=False,

    encoding="utf-8-sig"
)


# =============================================================================
# 37. FINAL REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "STRICT-TEMPORAL STAGE 7 COMPLETED"
)

print(
    "=" * 80
)


print(
    f"\nBest-performing k "
    f"within selection window = "
    f"{K_BEST}"
)


print(
    f"One-SE selected k* = "
    f"{K_STAR}"
)


print(
    "\nP_SW_min:"
)


for i, indicator in enumerate(
    SELECTED_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


print(
    "\n"
    + "-" * 80
)

print(
    "SELECTION-WINDOW TEMPORAL CV"
)

print(
    "-" * 80
)


print(
    f"Minimum panel:"
)


print(
    f"  R2   = "
    f"{selected_row['mean_R2']:.6f}"
)


print(
    f"  RMSE = "
    f"{selected_row['mean_RMSE']:.6f}"
)


print(
    f"  MAE  = "
    f"{selected_row['mean_MAE']:.6f}"
)


print(
    f"\nFull {N_FEATURES}:"
)


print(
    f"  R2   = "
    f"{FULL_SELECTION_R2:.6f}"
)


print(
    f"  RMSE = "
    f"{FULL_SELECTION_RMSE:.6f}"
)


print(
    "\n"
    + "-" * 80
)

print(
    "LATE-DEVELOPMENT INTERNAL VALIDATION"
)

print(
    "-" * 80
)


print(
    internal_late_holdout.to_string(
        index=False
    )
)


print(
    "\n"
    + "-" * 80
)

print(
    "INDEPENDENT 2025"
)

print(
    "-" * 80
)


print(
    independent_2025.to_string(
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
    "\nFinal minimum-panel model:"
)


print(
    MODEL_DIR
    / "SW_MINIMUM_PANEL_MODEL_final_all_dev.joblib"
)
