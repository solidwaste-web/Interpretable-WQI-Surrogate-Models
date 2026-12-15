# -*- coding: utf-8 -*-

"""
06_SW_PFI.py
===============================================================================

Out-of-time Permutation Feature Importance (PFI)
for Surface-Water ML surrogate

Research design
---------------
Surface-water source sites are analyzed jointly.
NO river/lake separation.

Development:
    2021-2024

2025:
    NOT READ
    NOT USED

Selected model:
    Frozen GradientBoosting selected previously using
    development-only temporal validation.

Primary PFI design
------------------
Use the SAME ranking period as OOF-SHAP:

    Early 80% of development unique time points

Within this period:

    expanding-window temporal CV

For every fold:

    past observations
        -> fit frozen GradientBoosting configuration

    future validation observations
        -> baseline prediction

    then independently permute ONE feature
    inside that validation fold

        -> calculate performance degradation

Primary importance:
    Delta RMSE =
        RMSE_permuted - RMSE_baseline

Higher positive value = more important.

Secondary importance:
    Delta R2 =
        R2_baseline - R2_permuted

    Delta MAE =
        MAE_permuted - MAE_baseline

No future observations enter model fitting.

The late 20% development temporal holdout is excluded from
PFI ranking, matching the OOF-SHAP design.

2025 remains untouched.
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
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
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


OUTPUT_DIR = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "PFI"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "SW_06_PFI_results.xlsx"
)


# =============================================================================
# Same conventions as ML / SHAP
# =============================================================================

TARGET_COL = "WQI_Game_CRITIC_Entropy_WQM"

FEATURE_PREFIX = "q_"

TEST_SIZE = 0.20

CV_SPLITS = 5

RANDOM_STATE = 42


# =============================================================================
# PFI configuration
# =============================================================================

PERMUTATION_REPEATS = 30


# =============================================================================
# Primary ranking metric
# =============================================================================

PRIMARY_PFI_METRIC = "RMSE_increase"


# =============================================================================
# 2. METRIC FUNCTIONS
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
        f"WQI workbook not found:\n"
        f"{WQI_FILE}"
    )


if not SELECTED_MODEL_FILE.exists():

    raise FileNotFoundError(
        f"Selected model not found:\n"
        f"{SELECTED_MODEL_FILE}"
    )


# -------------------------------------------------------------------------
# Deliberately DO NOT read any 2025 sheet.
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
    "2025 is NOT loaded."
)


# =============================================================================
# 4. TARGET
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


    fallbacks = [
        "WQI",
        "WQI_v1"
    ]


    for candidate in fallbacks:

        if candidate in df.columns:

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
        "No valid target found."
    )


TARGET_SOURCE = (
    resolve_target_column(
        wqi_dev,
        TARGET_COL
    )
)


# =============================================================================
# 5. FEATURES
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
    "FEATURE SET"
)

print(
    "=" * 80
)


print(
    f"N features = {len(FEATURE_COLS)}"
)


for feature in FEATURE_COLS:

    print(
        feature
    )


# =============================================================================
# 6. MERGE FEATURES + TARGET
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

    bad = (

        dev_data[
            FEATURE_COLS
        ]
        .isna()
        .sum()
    )


    bad = (
        bad[
            bad > 0
        ]
    )


    raise ValueError(
        "Feature missing values detected:\n"
        + bad.to_string()
    )


if (
    dev_data[
        "__TARGET__"
    ]
    .isna()
    .any()
):

    raise ValueError(
        "Target contains missing values."
    )


# =============================================================================
# 8. TIME KEY
# =============================================================================

def build_time_key(
    data
):

    # ---------------------------------------------------------------------
    # Prefer actual sampling date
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


        n_unique_dates = (

            t
            .dropna()
            .dt.normalize()
            .nunique()
        )


        if (
            valid_fraction >= 0.90

            and

            n_unique_dates >= 3
        ):

            print(
                "\nTemporal key = sampling date"
            )

            print(
                f"Unique dates = "
                f"{n_unique_dates}"
            )


            return (
                t.dt.normalize()
            )


    # ---------------------------------------------------------------------
    # Fallback = year
    # ---------------------------------------------------------------------

    if "年份" not in data.columns:

        raise ValueError(
            "No valid temporal variable."
        )


    year = pd.to_numeric(
        data[
            "年份"
        ],
        errors="coerce"
    )


    print(
        "\nTemporal key fallback = year"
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
        "Invalid temporal values."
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
            "Current feature set does not "
            "match selected model."
        )


    FEATURE_COLS = (
        model_features
    )


# =============================================================================
# 12. SAME PRIMARY RANKING WINDOW AS OOF-SHAP
#
# First 80% unique development times only.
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
        "Too few unique time points."
    )


n_ranking_times = int(
    np.floor(
        n_unique_times
        * (
            1
            - TEST_SIZE
        )
    )
)


n_ranking_times = max(
    2,
    n_ranking_times
)


n_ranking_times = min(
    n_unique_times - 1,
    n_ranking_times
)


ranking_times = (
    unique_times[
        :n_ranking_times
    ]
)


ranking_cutoff = (
    ranking_times[-1]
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
    "PFI RANKING TIME WINDOW"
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
    f"\nLate-development holdout excluded: "
    f"N = {len(late_holdout_data)}"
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
            "Insufficient time points "
            "for temporal CV."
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
        # Strict leakage rule
        # -----------------------------------------------------------------

        if not (
            train_end
            < validation_start
        ):

            raise ValueError(
                f"Temporal leakage in "
                f"PFI fold {fold + 1}."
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
            "Fewer than two valid "
            "temporal folds."
        )


    return (
        cv,
        pd.DataFrame(
            rows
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
    "PFI TEMPORAL CV FOLDS"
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
# 14. OPTIONAL CHECK AGAINST SHAP FOLDS
# =============================================================================

if SHAP_FILE.exists():

    try:

        shap_cv = pd.read_excel(
            SHAP_FILE,
            sheet_name="Temporal_CV_folds"
        )


        comparable_cols = [

            "fold",
            "train_N",
            "validation_N",
            "train_start",
            "train_end",
            "validation_start",
            "validation_end"
        ]


        for c in [

            "train_start",
            "train_end",
            "validation_start",
            "validation_end"
        ]:

            if c in shap_cv.columns:

                shap_cv[c] = pd.to_datetime(
                    shap_cv[c]
                )


            if c in cv_summary.columns:

                cv_summary[c] = pd.to_datetime(
                    cv_summary[c]
                )


        same_shape = (
            len(
                shap_cv
            )
            ==
            len(
                cv_summary
            )
        )


        if same_shape:

            same_folds = (

                shap_cv[
                    comparable_cols
                ]
                .reset_index(
                    drop=True
                )
                .equals(

                    cv_summary[
                        comparable_cols
                    ]
                    .reset_index(
                        drop=True
                    )
                )
            )


        else:

            same_folds = False


        print(
            "\nSHAP/PFI temporal-fold match:"
        )

        print(
            "PASS"
            if same_folds
            else
            "WARNING: fold definitions differ"
        )


    except Exception as e:

        print(
            "\nCould not verify SHAP fold "
            "consistency:"
        )

        print(
            str(e)
        )


# =============================================================================
# 15. MANUAL TEMPORAL PFI
#
# Manual implementation rather than sklearn permutation_importance
# so all three metrics and repeat-level results are explicit.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "CALCULATE OUT-OF-TIME PFI"
)

print(
    "=" * 80
)


repeat_rows = []

fold_rows = []

baseline_rows = []


for fold_number, (
    train_idx,
    validation_idx
) in enumerate(
    temporal_cv,
    start=1
):


    print(
        "\n"
        + "-" * 80
    )

    print(
        f"Fold {fold_number}"
    )

    print(
        "-" * 80
    )


    train = (
        ranking_data.iloc[
            train_idx
        ]
        .copy()
    )


    validation = (
        ranking_data.iloc[
            validation_idx
        ]
        .copy()
    )


    X_train = (
        train[
            FEATURE_COLS
        ]
        .copy()
    )


    y_train = (
        train[
            "__TARGET__"
        ]
        .copy()
    )


    X_val = (
        validation[
            FEATURE_COLS
        ]
        .copy()
    )


    y_val = (
        validation[
            "__TARGET__"
        ]
        .copy()
    )


    # ---------------------------------------------------------------------
    # Same frozen hyperparameters, fit only on past observations
    # ---------------------------------------------------------------------

    fold_model = clone(
        selected_model
    )


    fold_model.fit(
        X_train,
        y_train
    )


    # ---------------------------------------------------------------------
    # Baseline future-time validation performance
    # ---------------------------------------------------------------------

    baseline_pred = (
        fold_model.predict(
            X_val
        )
    )


    baseline = (
        calculate_metrics(
            y_val,
            baseline_pred
        )
    )


    print(
        f"Baseline R2   = "
        f"{baseline['R2']:.6f}"
    )

    print(
        f"Baseline RMSE = "
        f"{baseline['RMSE']:.6f}"
    )

    print(
        f"Baseline MAE  = "
        f"{baseline['MAE']:.6f}"
    )


    baseline_rows.append({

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

        "baseline_R2":
            baseline[
                "R2"
            ],

        "baseline_RMSE":
            baseline[
                "RMSE"
            ],

        "baseline_MAE":
            baseline[
                "MAE"
            ]
    })


    # =====================================================================
    # Feature-by-feature PFI
    # =====================================================================

    for feature_number, feature in enumerate(
        FEATURE_COLS
    ):


        # -----------------------------------------------------------------
        # Diagnostics: constant feature in this future validation fold
        # -----------------------------------------------------------------

        n_unique = (
            X_val[
                feature
            ]
            .nunique(
                dropna=True
            )
        )


        feature_repeat_rows = []


        for repeat in range(
            PERMUTATION_REPEATS
        ):


            # -------------------------------------------------------------
            # Deterministic independent RNG
            # -------------------------------------------------------------

            seed = (

                RANDOM_STATE

                + fold_number
                * 100000

                + feature_number
                * 1000

                + repeat
            )


            rng = np.random.default_rng(
                seed
            )


            X_perm = (
                X_val.copy()
            )


            original_values = (

                X_perm[
                    feature
                ]
                .to_numpy(
                    copy=True
                )
            )


            permuted_values = (
                rng.permutation(
                    original_values
                )
            )


            X_perm[
                feature
            ] = (
                permuted_values
            )


            perm_pred = (
                fold_model.predict(
                    X_perm
                )
            )


            perm_metrics = (
                calculate_metrics(
                    y_val,
                    perm_pred
                )
            )


            rmse_increase = (

                perm_metrics[
                    "RMSE"
                ]

                - baseline[
                    "RMSE"
                ]
            )


            r2_drop = (

                baseline[
                    "R2"
                ]

                - perm_metrics[
                    "R2"
                ]
            )


            mae_increase = (

                perm_metrics[
                    "MAE"
                ]

                - baseline[
                    "MAE"
                ]
            )


            relative_rmse_increase_pct = (

                100
                * rmse_increase
                / baseline[
                    "RMSE"
                ]

                if baseline[
                    "RMSE"
                ] > 0

                else np.nan
            )


            row = {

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

                "repeat":
                    repeat + 1,

                "validation_N":
                    len(
                        validation
                    ),

                "validation_unique_feature_values":
                    n_unique,

                "baseline_R2":
                    baseline[
                        "R2"
                    ],

                "baseline_RMSE":
                    baseline[
                        "RMSE"
                    ],

                "baseline_MAE":
                    baseline[
                        "MAE"
                    ],

                "permuted_R2":
                    perm_metrics[
                        "R2"
                    ],

                "permuted_RMSE":
                    perm_metrics[
                        "RMSE"
                    ],

                "permuted_MAE":
                    perm_metrics[
                        "MAE"
                    ],

                "R2_drop":
                    r2_drop,

                "RMSE_increase":
                    rmse_increase,

                "relative_RMSE_increase_pct":
                    relative_rmse_increase_pct,

                "MAE_increase":
                    mae_increase
            }


            repeat_rows.append(
                row
            )


            feature_repeat_rows.append(
                row
            )


        # -----------------------------------------------------------------
        # Fold-feature summary
        # -----------------------------------------------------------------

        feature_repeat_df = pd.DataFrame(
            feature_repeat_rows
        )


        fold_rows.append({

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

            "validation_N":
                len(
                    validation
                ),

            "validation_unique_feature_values":
                n_unique,

            "baseline_R2":
                baseline[
                    "R2"
                ],

            "baseline_RMSE":
                baseline[
                    "RMSE"
                ],

            "baseline_MAE":
                baseline[
                    "MAE"
                ],

            "PFI_RMSE_increase_mean":
                feature_repeat_df[
                    "RMSE_increase"
                ].mean(),

            "PFI_RMSE_increase_sd":
                feature_repeat_df[
                    "RMSE_increase"
                ].std(),

            "PFI_RMSE_increase_median":
                feature_repeat_df[
                    "RMSE_increase"
                ].median(),

            "PFI_RMSE_increase_q025":
                feature_repeat_df[
                    "RMSE_increase"
                ].quantile(
                    0.025
                ),

            "PFI_RMSE_increase_q975":
                feature_repeat_df[
                    "RMSE_increase"
                ].quantile(
                    0.975
                ),

            "PFI_relative_RMSE_pct_mean":
                feature_repeat_df[
                    "relative_RMSE_increase_pct"
                ].mean(),

            "PFI_R2_drop_mean":
                feature_repeat_df[
                    "R2_drop"
                ].mean(),

            "PFI_R2_drop_sd":
                feature_repeat_df[
                    "R2_drop"
                ].std(),

            "PFI_MAE_increase_mean":
                feature_repeat_df[
                    "MAE_increase"
                ].mean(),

            "PFI_MAE_increase_sd":
                feature_repeat_df[
                    "MAE_increase"
                ].std()
        })


# =============================================================================
# 16. BUILD TABLES
# =============================================================================

repeat_level = pd.DataFrame(
    repeat_rows
)


fold_pfi = pd.DataFrame(
    fold_rows
)


baseline_performance = pd.DataFrame(
    baseline_rows
)


# =============================================================================
# 17. ASSIGN FEATURE RANK WITHIN EACH TEMPORAL FOLD
# =============================================================================

ranked_fold_frames = []


for fold_number, g in fold_pfi.groupby(
    "fold"
):

    g = (
        g.copy()
    )


    g[
        "fold_PFI_rank"
    ] = (

        g[
            "PFI_RMSE_increase_mean"
        ]

        .rank(
            method="min",
            ascending=False
        )

        .astype(int)
    )


    ranked_fold_frames.append(
        g
    )


fold_pfi = pd.concat(
    ranked_fold_frames,
    ignore_index=True
)


# =============================================================================
# 18. AGGREGATE TEMPORAL PFI
#
# Primary overall importance:
#     equal-weight average across temporal folds
#
# Also output validation-N weighted estimate.
# =============================================================================

ranking_rows = []


for feature in FEATURE_COLS:

    g = (

        fold_pfi.loc[
            fold_pfi[
                "feature"
            ]
            .eq(
                feature
            )
        ]

        .copy()
    )


    weights = (
        g[
            "validation_N"
        ]
        .astype(float)
    )


    pfi = (
        g[
            "PFI_RMSE_increase_mean"
        ]
        .astype(float)
    )


    r2_drop = (
        g[
            "PFI_R2_drop_mean"
        ]
        .astype(float)
    )


    mae_inc = (
        g[
            "PFI_MAE_increase_mean"
        ]
        .astype(float)
    )


    rel_rmse = (
        g[
            "PFI_relative_RMSE_pct_mean"
        ]
        .astype(float)
    )


    ranks = (
        g[
            "fold_PFI_rank"
        ]
        .astype(float)
    )


    # ---------------------------------------------------------------------
    # Equal-time-fold mean
    # ---------------------------------------------------------------------

    equal_fold_mean = (
        pfi.mean()
    )


    # ---------------------------------------------------------------------
    # Validation-N weighted mean
    # ---------------------------------------------------------------------

    weighted_mean = (

        np.average(
            pfi,
            weights=weights
        )

        if weights.sum() > 0

        else np.nan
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

        # -------------------------------------------------------------
        # Primary PFI
        # -------------------------------------------------------------

        "PFI_RMSE_increase_mean":
            equal_fold_mean,

        "PFI_RMSE_increase_sd_across_folds":
            pfi.std(),

        "PFI_RMSE_increase_median":
            pfi.median(),

        "PFI_RMSE_increase_min":
            pfi.min(),

        "PFI_RMSE_increase_max":
            pfi.max(),

        "PFI_RMSE_increase_weighted_by_N":
            weighted_mean,

        # -------------------------------------------------------------
        # Relative effect
        # -------------------------------------------------------------

        "PFI_relative_RMSE_pct_mean":
            rel_rmse.mean(),

        "PFI_relative_RMSE_pct_sd":
            rel_rmse.std(),

        # -------------------------------------------------------------
        # Secondary metrics
        # -------------------------------------------------------------

        "PFI_R2_drop_mean":
            r2_drop.mean(),

        "PFI_R2_drop_sd":
            r2_drop.std(),

        "PFI_MAE_increase_mean":
            mae_inc.mean(),

        "PFI_MAE_increase_sd":
            mae_inc.std(),

        # -------------------------------------------------------------
        # Temporal rank stability
        # -------------------------------------------------------------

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
            ).mean(),

        # -------------------------------------------------------------
        # Does PFI remain positive in every fold?
        # -------------------------------------------------------------

        "positive_PFI_fold_frequency":
            (
                pfi > 0
            ).mean()
    })


pfi_ranking = pd.DataFrame(
    ranking_rows
)


# =============================================================================
# 19. PRIMARY SORTING
# =============================================================================

pfi_ranking = (

    pfi_ranking

    .sort_values(
        "PFI_RMSE_increase_mean",
        ascending=False
    )

    .reset_index(
        drop=True
    )
)


pfi_ranking[
    "PFI_rank"
] = (

    np.arange(
        1,
        len(
            pfi_ranking
        )
        + 1
    )
)


rank_col = (
    pfi_ranking.pop(
        "PFI_rank"
    )
)


pfi_ranking.insert(
    0,
    "PFI_rank",
    rank_col
)


# =============================================================================
# 20. PFI IMPORTANCE PERCENT
#
# Use positive PFI only for percentage calculation.
#
# Negative values are retained in raw ranking but do not contribute
# to positive importance mass.
# =============================================================================

positive_importance = (

    pfi_ranking[
        "PFI_RMSE_increase_mean"
    ]

    .clip(
        lower=0
    )
)


positive_total = (
    positive_importance.sum()
)


if positive_total > 0:

    pfi_ranking[
        "PFI_positive_importance_pct"
    ] = (

        100
        * positive_importance
        / positive_total
    )


else:

    pfi_ranking[
        "PFI_positive_importance_pct"
    ] = 0.0


# =============================================================================
# 21. READ SHAP RANKING FOR COMPARISON
# =============================================================================

shap_pfi_comparison = pd.DataFrame()


rank_spearman = np.nan


if SHAP_FILE.exists():

    try:

        shap_ranking = pd.read_excel(
            SHAP_FILE,
            sheet_name="OOF_SHAP_ranking"
        )


        required_shap_cols = [

            "feature",
            "OOF_rank",
            "OOF_mean_abs_SHAP",
            "OOF_importance_pct",
            "fold_rank_mean",
            "fold_rank_sd",
            "top5_frequency"
        ]


        shap_small = (
            shap_ranking[
                required_shap_cols
            ]
            .copy()
        )


        shap_small = shap_small.rename(
            columns={

                "fold_rank_mean":
                    "SHAP_fold_rank_mean",

                "fold_rank_sd":
                    "SHAP_fold_rank_sd",

                "top5_frequency":
                    "SHAP_top5_frequency"
            }
        )


        pfi_small = (
            pfi_ranking[
                [
                    "feature",
                    "indicator",
                    "PFI_rank",
                    "PFI_RMSE_increase_mean",
                    "PFI_RMSE_increase_sd_across_folds",
                    "PFI_relative_RMSE_pct_mean",
                    "PFI_R2_drop_mean",
                    "PFI_positive_importance_pct",
                    "fold_rank_mean",
                    "fold_rank_sd",
                    "top5_frequency",
                    "positive_PFI_fold_frequency"
                ]
            ]
            .copy()
        )


        pfi_small = pfi_small.rename(
            columns={

                "fold_rank_mean":
                    "PFI_fold_rank_mean",

                "fold_rank_sd":
                    "PFI_fold_rank_sd",

                "top5_frequency":
                    "PFI_top5_frequency"
            }
        )


        shap_pfi_comparison = (

            shap_small

            .merge(
                pfi_small,
                on="feature",
                how="inner"
            )
        )


        rank_spearman = (

            shap_pfi_comparison[
                [
                    "OOF_rank",
                    "PFI_rank"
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


        shap_pfi_comparison[
            "SHAP_minus_PFI_rank"
        ] = (

            shap_pfi_comparison[
                "OOF_rank"
            ]

            - shap_pfi_comparison[
                "PFI_rank"
            ]
        )


        shap_pfi_comparison[
            "abs_rank_difference"
        ] = (

            shap_pfi_comparison[
                "SHAP_minus_PFI_rank"
            ]
            .abs()
        )


        shap_pfi_comparison = (

            shap_pfi_comparison

            .sort_values(
                "PFI_rank"
            )

            .reset_index(
                drop=True
            )
        )


    except Exception as e:

        print(
            "\nCould not load SHAP ranking "
            "for comparison:"
        )

        print(
            str(e)
        )


# =============================================================================
# 22. CONSOLE RESULTS
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "PRIMARY OUT-OF-TIME PFI RANKING"
)

print(
    "=" * 80
)


print(

    pfi_ranking[
        [
            "PFI_rank",
            "indicator",
            "PFI_RMSE_increase_mean",
            "PFI_relative_RMSE_pct_mean",
            "PFI_R2_drop_mean",
            "PFI_positive_importance_pct",
            "fold_rank_mean",
            "fold_rank_sd",
            "top5_frequency",
            "positive_PFI_fold_frequency"
        ]
    ]

    .to_string(
        index=False
    )
)


if not shap_pfi_comparison.empty:

    print(
        "\n"
        + "=" * 80
    )

    print(
        "SHAP vs PFI RANK CONSISTENCY"
    )

    print(
        "=" * 80
    )


    print(
        f"Spearman rank correlation = "
        f"{rank_spearman:.6f}"
    )


    print(
        "\nLargest SHAP/PFI rank disagreements:"
    )


    print(

        shap_pfi_comparison[
            [
                "indicator",
                "OOF_rank",
                "PFI_rank",
                "abs_rank_difference"
            ]
        ]

        .sort_values(
            "abs_rank_difference",
            ascending=False
        )

        .head(
            10
        )

        .to_string(
            index=False
        )
    )


# =============================================================================
# 23. FOLD-LEVEL TOP FEATURES
# =============================================================================

fold_top_rows = []


for fold_number, g in fold_pfi.groupby(
    "fold"
):

    top = (

        g

        .sort_values(
            "PFI_RMSE_increase_mean",
            ascending=False
        )

        .head(
            10
        )
    )


    for _, row in top.iterrows():

        fold_top_rows.append({

            "fold":
                fold_number,

            "rank":
                row[
                    "fold_PFI_rank"
                ],

            "indicator":
                row[
                    "indicator"
                ],

            "PFI_RMSE_increase":
                row[
                    "PFI_RMSE_increase_mean"
                ],

            "relative_RMSE_increase_pct":
                row[
                    "PFI_relative_RMSE_pct_mean"
                ]
        })


fold_top_features = pd.DataFrame(
    fold_top_rows
)


# =============================================================================
# 24. CONFIG TABLE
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
                "Feature set",

            "value":
                (
                    f"{len(FEATURE_COLS)} q-score features"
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
                "PFI ranking period",

            "value":
                (
                    "Early 80% development unique times"
                )
        },

        {
            "item":
                "Validation design",

            "value":
                (
                    "Expanding-window temporal CV"
                )
        },

        {
            "item":
                "CV folds",

            "value":
                len(
                    temporal_cv
                )
        },

        {
            "item":
                "Permutation repeats",

            "value":
                PERMUTATION_REPEATS
        },

        {
            "item":
                "Primary PFI metric",

            "value":
                (
                    "Increase in validation RMSE after "
                    "within-fold feature permutation"
                )
        },

        {
            "item":
                "Secondary metrics",

            "value":
                (
                    "R2 decrease and MAE increase"
                )
        },

        {
            "item":
                "Late 20% development",

            "value":
                (
                    "Excluded from PFI ranking"
                )
        },

        {
            "item":
                "2025",

            "value":
                (
                    "Not loaded / not used"
                )
        },

        {
            "item":
                "SHAP/PFI rank Spearman",

            "value":
                rank_spearman
        }
    ]
)


# =============================================================================
# 25. GLOBAL SUMMARY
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
                "PFI ranking period N",

            "value":
                len(
                    ranking_data
                )
        },

        {
            "metric":
                "Late development holdout N",

            "value":
                len(
                    late_holdout_data
                )
        },

        {
            "metric":
                "N features",

            "value":
                len(
                    FEATURE_COLS
                )
        },

        {
            "metric":
                "N temporal folds",

            "value":
                len(
                    temporal_cv
                )
        },

        {
            "metric":
                "Permutation repeats per feature/fold",

            "value":
                PERMUTATION_REPEATS
        },

        {
            "metric":
                "SHAP/PFI rank Spearman",

            "value":
                rank_spearman
        }
    ]
)


# =============================================================================
# 26. SAVE EXCEL
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE PFI RESULTS"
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

    pfi_ranking.to_excel(
        writer,
        sheet_name="PFI_ranking",
        index=False
    )


    # ---------------------------------------------------------------------
    # Fold-level PFI
    # ---------------------------------------------------------------------

    fold_pfi.to_excel(
        writer,
        sheet_name="PFI_by_fold",
        index=False
    )


    # ---------------------------------------------------------------------
    # Repeat-level values
    # ---------------------------------------------------------------------

    repeat_level.to_excel(
        writer,
        sheet_name="PFI_repeat_level",
        index=False
    )


    # ---------------------------------------------------------------------
    # Fold baseline performance
    # ---------------------------------------------------------------------

    baseline_performance.to_excel(
        writer,
        sheet_name="Fold_baseline",
        index=False
    )


    # ---------------------------------------------------------------------
    # Temporal fold proof
    # ---------------------------------------------------------------------

    cv_summary.to_excel(
        writer,
        sheet_name="Temporal_CV_folds",
        index=False
    )


    # ---------------------------------------------------------------------
    # Fold top features
    # ---------------------------------------------------------------------

    fold_top_features.to_excel(
        writer,
        sheet_name="Fold_top_features",
        index=False
    )


    # ---------------------------------------------------------------------
    # SHAP comparison
    # ---------------------------------------------------------------------

    if not shap_pfi_comparison.empty:

        shap_pfi_comparison.to_excel(
            writer,
            sheet_name="SHAP_PFI_compare",
            index=False
        )


    # ---------------------------------------------------------------------
    # Config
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
# 27. CSV EXPORT
# =============================================================================

pfi_ranking.to_csv(

    OUTPUT_DIR
    / "SW_06_PFI_ranking.csv",

    index=False,

    encoding="utf-8-sig"
)


if not shap_pfi_comparison.empty:

    shap_pfi_comparison.to_csv(

        OUTPUT_DIR
        / "SW_06_SHAP_PFI_comparison.csv",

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
    "PFI ANALYSIS COMPLETED"
)

print(
    "=" * 80
)


print(
    "\nTop 15 PFI indicators:"
)


print(

    pfi_ranking[
        [
            "PFI_rank",
            "indicator",
            "PFI_RMSE_increase_mean",
            "PFI_relative_RMSE_pct_mean",
            "PFI_R2_drop_mean",
            "fold_rank_sd",
            "top5_frequency",
            "positive_PFI_fold_frequency"
        ]
    ]

    .head(
        15
    )

    .to_string(
        index=False
    )
)


if not shap_pfi_comparison.empty:

    print(
        "\nSHAP/PFI rank Spearman:"
    )

    print(
        f"{rank_spearman:.6f}"
    )


print(
    "\nIMPORTANT:"
)

print(
    "PFI ranking is based only on future-time "
    "validation folds within the development ranking period."
)

print(
    "Late-development holdout is not used."
)

print(
    "2025 is not used."
)


print(
    "\nMain output:"
)

print(
    OUTPUT_FILE
)
