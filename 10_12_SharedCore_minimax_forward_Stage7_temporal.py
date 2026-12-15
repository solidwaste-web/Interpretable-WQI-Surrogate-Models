# -*- coding: utf-8 -*-

"""
11_12_SharedCore_minimax_forward.py
===============================================================================

Stage 11:
    Minimax joint performance objective

Stage 12:
    Forward selection + one-SE/Pareto Shared Core selection

FROZEN STAGE-9 COMMON POOL
--------------------------
U_common = Stage-9 Shared_Core_candidates

NO:
    - SHAP Top20 intersection
    - unified SW/GW WQI
    - 2025 information
    - requirement to reproduce historical Stage-7 RMSE exactly

WATER-SPECIFIC CORE OPTIMIZATION DESIGN
---------------------------------------

SW:
    2021-2024 development records
    all 1700 records
    temporal expanding-window design
    block sizes inherited from the original
    SW_07_minimum_panel.xlsx Stage-7 design

GW:
    2021-2023 valid-date records
    901 records
    exact frozen Stage-5 Temporal_CV_assignment

The difference is intentional and must be reported transparently.

For a common indicator subset C:

    E_SW(C) =
        RMSE_SW(C) / RMSE_SW(Full)

    E_GW(C) =
        RMSE_GW(C) / RMSE_GW(Full)

    J(C) =
        max(E_SW(C), E_GW(C))

The Full denominators are recomputed inside THIS Stage-11
evaluation engine using each water type's own frozen design.

Forward selection:
    C0 = empty

At each step:
    add the remaining indicator that minimizes J(C)

Core size:
    lower-is-better one-SE rule on J
    + forward-path Pareto efficiency

2025:
    NEVER LOADED.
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
# 1. PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


# -----------------------------------------------------------------------------
# Stage 9
# -----------------------------------------------------------------------------

STAGE9_FILE = (
    BASE_DIR
    / "Shared_core"
    / "SW_GW_09_Shared_Core_candidate_pool.xlsx"
)


# -----------------------------------------------------------------------------
# SW
# -----------------------------------------------------------------------------

SW_WQI_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "SW_02_reference_WQI_primary.xlsx"
)


# IMPORTANT:
# This is the OLD/full-development Stage-7 file,
# used ONLY to inherit the 2021-2024 temporal block-size design.
SW_STAGE7_FULLDEV_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "Minimum_panel"
    / "SW_07_minimum_panel.xlsx"
)


SW_MODEL_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "ML"
    / "models"
    / "SELECTED_SW_ML_MODEL.joblib"
)


# -----------------------------------------------------------------------------
# GW
# -----------------------------------------------------------------------------

GW_WQI_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_02_reference_WQI_primary.xlsx"
)


GW_SHAP_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "SHAP"
    / "GW_05_SHAP_results.xlsx"
)


GW_MODEL_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "ML"
    / "models"
    / "SELECTED_GW_ML_MODEL.joblib"
)


# -----------------------------------------------------------------------------
# OUTPUT
# -----------------------------------------------------------------------------

OUTPUT_DIR = (
    BASE_DIR
    / "Shared_core"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "SW_GW_11_12_minimax_forward_selection.xlsx"
)


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

TARGET_COLUMN = "WQI"

FEATURE_PREFIX = "q_"

EXPECTED_FOLDS = 5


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


def check_target(
    df,
    water
):

    if TARGET_COLUMN not in df.columns:

        raise KeyError(
            f"{water}: frozen Reference WQI "
            f"column '{TARGET_COLUMN}' not found."
        )


def evaluate_cv(
    data,
    folds,
    model_template,
    features
):

    rows = []


    for fold_number, (
        train_idx,
        validation_idx
    ) in enumerate(
        folds,
        start=1
    ):

        train = (
            data.iloc[
                train_idx
            ]
        )


        validation = (
            data.iloc[
                validation_idx
            ]
        )


        model = clone(
            model_template
        )


        model.fit(
            train[
                features
            ],
            train[
                "__TARGET__"
            ]
        )


        pred = model.predict(
            validation[
                features
            ]
        )


        y = (
            validation[
                "__TARGET__"
            ]
            .to_numpy(
                dtype=float
            )
        )


        rows.append(
            {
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
                    float(
                        r2_score(
                            y,
                            pred
                        )
                    ),

                "RMSE":
                    rmse(
                        y,
                        pred
                    ),

                "MAE":
                    float(
                        mean_absolute_error(
                            y,
                            pred
                        )
                    )
            }
        )


    fold_df = pd.DataFrame(
        rows
    )


    summary = {
        "mean_R2":
            float(
                fold_df[
                    "R2"
                ].mean()
            ),

        "mean_RMSE":
            float(
                fold_df[
                    "RMSE"
                ].mean()
            ),

        "mean_MAE":
            float(
                fold_df[
                    "MAE"
                ].mean()
            )
    }


    return (
        fold_df,
        summary
    )


# =============================================================================
# 4. FILE QC
# =============================================================================

for path in [
    STAGE9_FILE,
    SW_WQI_FILE,
    SW_STAGE7_FULLDEV_FILE,
    SW_MODEL_FILE,
    GW_WQI_FILE,
    GW_SHAP_FILE,
    GW_MODEL_FILE
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file missing:\n"
            f"{path}"
        )


# =============================================================================
# 5. READ FROZEN COMMON POOL
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ FROZEN STAGE-9 SHARED CORE CANDIDATE POOL"
)

print(
    "=" * 80
)


common_pool = pd.read_excel(
    STAGE9_FILE,
    sheet_name="Shared_Core_candidates"
)


required_cols = [
    "canonical_indicator",
    "SW_indicator",
    "GW_indicator"
]


for col in required_cols:

    if col not in common_pool.columns:

        raise KeyError(
            f"Stage-9 pool missing: {col}"
        )


COMMON_INDICATORS = (
    common_pool[
        "canonical_indicator"
    ]
    .tolist()
)


N_COMMON = len(
    COMMON_INDICATORS
)


if N_COMMON == 0:

    raise ValueError(
        "Frozen common pool is empty."
    )


print(
    f"Frozen U_common size = "
    f"{N_COMMON}"
)


for i, indicator in enumerate(
    COMMON_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


# =============================================================================
# 6. GENERIC DEVELOPMENT DATA LOADER
#
# IMPORTANT:
# 2025 sheets are never read.
# =============================================================================

def load_development(
    water,
    file,
    model_file
):

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"LOAD {water} DEVELOPMENT"
    )

    print(
        "=" * 80
    )


    wqi = pd.read_excel(
        file,
        sheet_name="WQI_dev"
    )


    q = pd.read_excel(
        file,
        sheet_name="Q_dev"
    )


    check_target(
        wqi,
        water
    )


    model = joblib.load(
        model_file
    )


    q_features = [
        col
        for col in q.columns
        if str(
            col
        ).startswith(
            FEATURE_PREFIX
        )
    ]


    if hasattr(
        model,
        "feature_names_in_"
    ):

        full_features = list(
            model.feature_names_in_
        )


        if set(
            full_features
        ) != set(
            q_features
        ):

            raise ValueError(
                f"{water}: frozen model "
                f"feature universe differs "
                f"from Q_dev."
            )


    else:

        full_features = (
            q_features
        )


    metadata = [
        col
        for col in [
            "record_id",
            "年份",
            "采样时间",
            "水源地名称",
            "行政区",
            "市县"
        ]
        if col in wqi.columns
    ]


    if "record_id" not in metadata:

        raise KeyError(
            f"{water}: record_id missing."
        )


    meta = (
        wqi[
            metadata
            +
            [
                TARGET_COLUMN
            ]
        ]
        .copy()
        .rename(
            columns={
                TARGET_COLUMN:
                    "__TARGET__"
            }
        )
    )


    data = (
        q[
            [
                "record_id"
            ]
            +
            full_features
        ]
        .merge(
            meta,
            on="record_id",
            how="inner",
            validate="one_to_one"
        )
    )


    if len(
        data
    ) != len(
        wqi
    ):

        raise ValueError(
            f"{water}: development "
            f"merge lost records."
        )


    for feature in full_features:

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


    if (
        data[
            full_features
        ]
        .isna()
        .any()
        .any()
    ):

        raise ValueError(
            f"{water}: NaN remains "
            f"in q features."
        )


    if data[
        "__TARGET__"
    ].isna().any():

        raise ValueError(
            f"{water}: NaN target."
        )


    if "采样时间" in data.columns:

        data[
            "采样时间"
        ] = pd.to_datetime(
            data[
                "采样时间"
            ],
            errors="coerce"
        )


    # =========================================================================
    # Recover Excel serial dates misparsed as nanoseconds after 1970-01-01.
    #
    # Example:
    #   1970-01-01 00:00:00.000044348
    #       -> internal ns value = 44348
    #       -> Excel serial date 44348
    #       -> 2021-06-01
    #
    # This correction is applied after pandas parsing because legacy Excel
    # formatted dates may already have become Timestamp objects.
    # =========================================================================

    def recover_misparsed_excel_date(ts):

        if pd.isna(ts):

            return pd.NaT


        ts = pd.Timestamp(ts)


        if (
            ts.year == 1970
            and
            20000 <= ts.value <= 80000
        ):

            return pd.to_datetime(
                float(ts.value),
                unit="D",
                origin="1899-12-30"
            )


        return ts


    if "采样时间" in data.columns:

        data[
            "采样时间"
        ] = (
            data[
                "采样时间"
            ]
            .map(
                recover_misparsed_excel_date
            )
        )


        bad_1970 = data.loc[
            data[
                "采样时间"
            ].dt.year.eq(1970),
            [
                "record_id",
                "年份",
                "采样时间"
            ]
        ]


        if len(bad_1970) > 0:

            raise ValueError(
                f"{water}: still contains "
                f"{len(bad_1970)} misparsed 1970 sampling dates."
            )


    data[
        "年份"
    ] = pd.to_numeric(
        data[
            "年份"
        ],
        errors="coerce"
    ).astype(int)


    return {
        "data":
            data,

        "model":
            model,

        "full_features":
            full_features
    }


SW = load_development(
    "SW",
    SW_WQI_FILE,
    SW_MODEL_FILE
)


GW = load_development(
    "GW",
    GW_WQI_FILE,
    GW_MODEL_FILE
)


# =============================================================================
# 7. COMMON INDICATOR -> WATER-SPECIFIC FEATURE MAP
# =============================================================================

SW_COMMON_MAP = {}

GW_COMMON_MAP = {}


for _, row in common_pool.iterrows():

    canonical = (
        row[
            "canonical_indicator"
        ]
    )


    sw_feature = (
        FEATURE_PREFIX
        +
        str(
            row[
                "SW_indicator"
            ]
        )
    )


    gw_feature = (
        FEATURE_PREFIX
        +
        str(
            row[
                "GW_indicator"
            ]
        )
    )


    if sw_feature not in SW[
        "full_features"
    ]:

        raise KeyError(
            f"SW common feature missing: "
            f"{sw_feature}"
        )


    if gw_feature not in GW[
        "full_features"
    ]:

        raise KeyError(
            f"GW common feature missing: "
            f"{gw_feature}"
        )


    SW_COMMON_MAP[
        canonical
    ] = (
        sw_feature
    )


    GW_COMMON_MAP[
        canonical
    ] = (
        gw_feature
    )


# =============================================================================
# 8. SW SHARED-CORE TEMPORAL DESIGN
#
# Stage-11 frozen design:
#     2021-2024 development
#     N = 1700
#
# Six sequential temporal blocks:
#
#     B0 = 325   initial training
#     B1 = 317   fold-1 validation
#     B2 = 205   fold-2 validation
#     B3 = 246   fold-3 validation
#     B4 = 326   fold-4 validation
#     B5 = 281   fold-5 validation
#
# Expanding-window CV:
#
#     Fold 1: B0             -> B1
#     Fold 2: B0+B1          -> B2
#     Fold 3: B0+B1+B2       -> B3
#     Fold 4: B0+B1+B2+B3    -> B4
#     Fold 5: B0+...+B4      -> B5
#
# This is now the frozen Stage-11 Shared-Core SW design.
# It is NOT required to reproduce historical Stage-7 metrics.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "BUILD SW 2021-2024 CORE-OPTIMIZATION DESIGN"
)

print(
    "=" * 80
)


SW_data = (
    SW[
        "data"
    ]
    .copy()
)


# =============================================================================
# Basic QC
# =============================================================================

expected_sw_years = {
    2021,
    2022,
    2023,
    2024
}


actual_sw_years = set(
    SW_data[
        "年份"
    ].unique()
)


if actual_sw_years != expected_sw_years:

    raise ValueError(
        f"Unexpected SW development years: "
        f"{actual_sw_years}"
    )


if len(
    SW_data
) != 1700:

    raise ValueError(
        f"Expected SW development N=1700, "
        f"found {len(SW_data)}."
    )


if SW_data[
    "采样时间"
].isna().any():

    missing_n = int(
        SW_data[
            "采样时间"
        ].isna().sum()
    )

    raise ValueError(
        f"SW development contains "
        f"{missing_n} missing sampling dates."
    )


# =============================================================================
# Chronological ordering
#
# record_id is used ONLY as deterministic secondary ordering
# when multiple records share the same sampling date.
# =============================================================================

SW_selection = (
    SW_data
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


# =============================================================================
# Frozen Stage-11 block sizes
# =============================================================================

SW_BLOCK_SIZES = [
    325,
    317,
    205,
    246,
    326,
    281
]


if sum(
    SW_BLOCK_SIZES
) != len(
    SW_selection
):

    raise ValueError(
        f"SW frozen block sizes sum to "
        f"{sum(SW_BLOCK_SIZES)}, "
        f"but SW development N="
        f"{len(SW_selection)}."
    )


INITIAL_TRAIN_N = (
    SW_BLOCK_SIZES[
        0
    ]
)


VALIDATION_SIZES = (
    SW_BLOCK_SIZES[
        1:
    ]
)


if len(
    VALIDATION_SIZES
) != EXPECTED_FOLDS:

    raise ValueError(
        "SW frozen temporal design "
        "must contain 5 validation blocks."
    )


# =============================================================================
# Record-level time-block assignment
# =============================================================================

SW_selection[
    "time_block"
] = -1


start = 0


for block_number, block_size in enumerate(
    SW_BLOCK_SIZES
):

    end = (
        start
        +
        block_size
    )


    SW_selection.loc[
        start:
        end - 1,
        "time_block"
    ] = (
        block_number
    )


    start = end


SW_selection[
    "time_block"
] = pd.to_numeric(
    SW_selection[
        "time_block"
    ],
    errors="raise"
).astype(int)


if (
    SW_selection[
        "time_block"
    ]
    <
    0
).any():

    raise ValueError(
        "SW temporal block assignment failed."
    )


# =============================================================================
# Build 5-fold expanding-window CV
# =============================================================================

SW_folds = []

SW_design_rows = []


for fold in range(
    1,
    EXPECTED_FOLDS + 1
):

    train_idx = np.where(
        SW_selection[
            "time_block"
        ]
        <
        fold
    )[0]


    validation_idx = np.where(
        SW_selection[
            "time_block"
        ]
        ==
        fold
    )[0]


    expected_train_n = sum(
        SW_BLOCK_SIZES[
            :fold
        ]
    )


    expected_validation_n = (
        SW_BLOCK_SIZES[
            fold
        ]
    )


    if len(
        train_idx
    ) != expected_train_n:

        raise ValueError(
            f"SW fold {fold}: "
            f"train_N mismatch. "
            f"Expected {expected_train_n}, "
            f"obtained {len(train_idx)}."
        )


    if len(
        validation_idx
    ) != expected_validation_n:

        raise ValueError(
            f"SW fold {fold}: "
            f"validation_N mismatch. "
            f"Expected {expected_validation_n}, "
            f"obtained {len(validation_idx)}."
        )


    train_date_min = (
        SW_selection.iloc[
            train_idx
        ][
            "采样时间"
        ].min()
    )


    train_date_max = (
        SW_selection.iloc[
            train_idx
        ][
            "采样时间"
        ].max()
    )


    validation_date_min = (
        SW_selection.iloc[
            validation_idx
        ][
            "采样时间"
        ].min()
    )


    validation_date_max = (
        SW_selection.iloc[
            validation_idx
        ][
            "采样时间"
        ].max()
    )


    if (
        train_date_max
        >
        validation_date_min
    ):

        raise ValueError(
            f"SW fold {fold}: "
            f"chronological ordering failed."
        )


    same_day_boundary = (
        train_date_max
        ==
        validation_date_min
    )


    SW_folds.append(
        (
            train_idx,
            validation_idx
        )
    )


    SW_design_rows.append(
        {
            "water_type":
                "SW",

            "fold":
                fold,

            "train_N":
                len(
                    train_idx
                ),

            "validation_N":
                len(
                    validation_idx
                ),

            "train_date_min":
                train_date_min,

            "train_date_max":
                train_date_max,

            "validation_date_min":
                validation_date_min,

            "validation_date_max":
                validation_date_max,

            "same_day_boundary":
                same_day_boundary,

            "design_source":
                (
                    "Frozen Stage-11 "
                    "Shared-Core design"
                )
        }
    )


SW_design = pd.DataFrame(
    SW_design_rows
)


# =============================================================================
# Report
# =============================================================================

print(
    f"\nSW Core optimization N = "
    f"{len(SW_selection)}"
)


print(
    f"SW frozen block sizes = "
    f"{SW_BLOCK_SIZES}"
)


print(
    "\nSW expanding-window structure:"
)


print(
    SW_design.to_string(
        index=False
    )
)
# =============================================================================
# 9. GW SHARED-CORE TEMPORAL DESIGN
#
# Exact Stage-5 assignment.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "LOAD GW FROZEN CORE-OPTIMIZATION DESIGN"
)

print(
    "=" * 80
)


gw_assignment = pd.read_excel(
    GW_SHAP_FILE,
    sheet_name="Temporal_CV_assignment"
)


for col in [
    "record_id",
    "time_block"
]:

    if col not in gw_assignment.columns:

        raise KeyError(
            f"GW assignment missing "
            f"{col}."
        )


GW_selection = (
    gw_assignment[
        [
            "record_id",
            "time_block"
        ]
    ]
    .merge(
        GW[
            "data"
        ],
        on="record_id",
        how="left",
        validate="one_to_one"
    )
)


GW_selection[
    "time_block"
] = pd.to_numeric(
    GW_selection[
        "time_block"
    ],
    errors="raise"
).astype(int)


if len(
    GW_selection
) != 901:

    raise ValueError(
        f"Expected GW ranking N=901, "
        f"found {len(GW_selection)}."
    )


GW_folds = []

GW_design_rows = []


for fold in range(
    1,
    EXPECTED_FOLDS + 1
):

    train_idx = np.where(
        GW_selection[
            "time_block"
        ]
        <
        fold
    )[0]


    validation_idx = np.where(
        GW_selection[
            "time_block"
        ]
        ==
        fold
    )[0]


    if (
        len(train_idx) == 0
        or
        len(validation_idx) == 0
    ):

        raise ValueError(
            f"GW fold {fold}: empty fold."
        )


    GW_folds.append(
        (
            train_idx,
            validation_idx
        )
    )


    row = {
        "water_type":
            "GW",

        "fold":
            fold,

        "train_N":
            len(
                train_idx
            ),

        "validation_N":
            len(
                validation_idx
            )
    }


    if "采样时间" in GW_selection.columns:

        row[
            "train_date_min"
        ] = (
            GW_selection.iloc[
                train_idx
            ][
                "采样时间"
            ].min()
        )


        row[
            "train_date_max"
        ] = (
            GW_selection.iloc[
                train_idx
            ][
                "采样时间"
            ].max()
        )


        row[
            "validation_date_min"
        ] = (
            GW_selection.iloc[
                validation_idx
            ][
                "采样时间"
            ].min()
        )


        row[
            "validation_date_max"
        ] = (
            GW_selection.iloc[
                validation_idx
            ][
                "采样时间"
            ].max()
        )


    GW_design_rows.append(
        row
    )


GW_design = pd.DataFrame(
    GW_design_rows
)


print(
    f"GW Core optimization N = "
    f"{len(GW_selection)}"
)


print(
    GW_design.to_string(
        index=False
    )
)


# =============================================================================
# 10. SAVE RECORD-LEVEL CORE-OPTIMIZATION ASSIGNMENTS
#
# From now on Stage 13-17 should reuse THESE assignments.
# =============================================================================

SW_assignment = (
    SW_selection[
        [
            "record_id",
            "年份",
            "采样时间",
            "time_block"
        ]
    ]
    .copy()
)


GW_assignment_out = (
    GW_selection[
        [
            "record_id",
            "年份",
            "采样时间",
            "time_block"
        ]
    ]
    .copy()
)


# =============================================================================
# 11. FULL-PANEL BASELINES INSIDE STAGE-11 ENGINE
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "STAGE-11 SAME-ENGINE FULL-PANEL BASELINES"
)

print(
    "=" * 80
)


SW_full_fold, SW_full = evaluate_cv(
    SW_selection,
    SW_folds,
    SW[
        "model"
    ],
    SW[
        "full_features"
    ]
)


GW_full_fold, GW_full = evaluate_cv(
    GW_selection,
    GW_folds,
    GW[
        "model"
    ],
    GW[
        "full_features"
    ]
)


print(
    f"SW Full ({len(SW['full_features'])}): "
    f"R2={SW_full['mean_R2']:.6f}, "
    f"RMSE={SW_full['mean_RMSE']:.6f}, "
    f"MAE={SW_full['mean_MAE']:.6f}"
)


print(
    f"GW Full ({len(GW['full_features'])}): "
    f"R2={GW_full['mean_R2']:.6f}, "
    f"RMSE={GW_full['mean_RMSE']:.6f}, "
    f"MAE={GW_full['mean_MAE']:.6f}"
)


# =============================================================================
# 12. EVALUATE ONE COMMON SUBSET
# =============================================================================

def evaluate_common_subset(
    canonical_subset
):

    sw_features = [
        SW_COMMON_MAP[
            indicator
        ]
        for indicator in canonical_subset
    ]


    gw_features = [
        GW_COMMON_MAP[
            indicator
        ]
        for indicator in canonical_subset
    ]


    sw_fold, sw_summary = evaluate_cv(
        SW_selection,
        SW_folds,
        SW[
            "model"
        ],
        sw_features
    )


    gw_fold, gw_summary = evaluate_cv(
        GW_selection,
        GW_folds,
        GW[
            "model"
        ],
        gw_features
    )


    # =========================================================================
    # Primary relative error
    # =========================================================================

    E_SW = (
        sw_summary[
            "mean_RMSE"
        ]
        /
        SW_full[
            "mean_RMSE"
        ]
    )


    E_GW = (
        gw_summary[
            "mean_RMSE"
        ]
        /
        GW_full[
            "mean_RMSE"
        ]
    )


    J = max(
        E_SW,
        E_GW
    )


    # =========================================================================
    # Temporal uncertainty of relative error
    #
    # Fold-level subset RMSE / corresponding Full RMSE.
    # =========================================================================

    sw_ratios = (
        sw_fold[
            "RMSE"
        ].to_numpy(
            dtype=float
        )
        /
        SW_full_fold[
            "RMSE"
        ].to_numpy(
            dtype=float
        )
    )


    gw_ratios = (
        gw_fold[
            "RMSE"
        ].to_numpy(
            dtype=float
        )
        /
        GW_full_fold[
            "RMSE"
        ].to_numpy(
            dtype=float
        )
    )


    SE_E_SW = float(
        np.std(
            sw_ratios,
            ddof=1
        )
        /
        np.sqrt(
            EXPECTED_FOLDS
        )
    )


    SE_E_GW = float(
        np.std(
            gw_ratios,
            ddof=1
        )
        /
        np.sqrt(
            EXPECTED_FOLDS
        )
    )


    if E_SW >= E_GW:

        bottleneck = "SW"

        SE_J = (
            SE_E_SW
        )

    else:

        bottleneck = "GW"

        SE_J = (
            SE_E_GW
        )


    return {

        "SW_mean_R2":
            sw_summary[
                "mean_R2"
            ],

        "SW_mean_RMSE":
            sw_summary[
                "mean_RMSE"
            ],

        "SW_mean_MAE":
            sw_summary[
                "mean_MAE"
            ],

        "E_SW":
            E_SW,

        "SE_E_SW":
            SE_E_SW,

        "GW_mean_R2":
            gw_summary[
                "mean_R2"
            ],

        "GW_mean_RMSE":
            gw_summary[
                "mean_RMSE"
            ],

        "GW_mean_MAE":
            gw_summary[
                "mean_MAE"
            ],

        "E_GW":
            E_GW,

        "SE_E_GW":
            SE_E_GW,

        "J":
            J,

        "joint_bottleneck":
            bottleneck,

        "SE_J":
            SE_J,

        "SW_fold_RMSE":
            sw_fold[
                "RMSE"
            ].tolist(),

        "GW_fold_RMSE":
            gw_fold[
                "RMSE"
            ].tolist()
    }


# =============================================================================
# 13. MINIMAX FORWARD SELECTION
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "MINIMAX JOINT FORWARD SELECTION"
)

print(
    "=" * 80
)


selected = []

remaining = list(
    COMMON_INDICATORS
)


all_candidate_rows = []

forward_rows = []

winning_fold_rows = []


for step in range(
    1,
    N_COMMON + 1
):

    print(
        "\n"
        + "-" * 80
    )

    print(
        f"FORWARD STEP {step}/{N_COMMON}"
    )

    print(
        "-" * 80
    )


    step_rows = []


    for candidate in remaining:

        subset = (
            selected
            +
            [
                candidate
            ]
        )


        result = (
            evaluate_common_subset(
                subset
            )
        )


        row = {

            "step":
                step,

            "k":
                len(
                    subset
                ),

            "candidate_added":
                candidate,

            "subset":
                " | ".join(
                    subset
                ),

            "SW_mean_R2":
                result[
                    "SW_mean_R2"
                ],

            "SW_mean_RMSE":
                result[
                    "SW_mean_RMSE"
                ],

            "E_SW":
                result[
                    "E_SW"
                ],

            "SE_E_SW":
                result[
                    "SE_E_SW"
                ],

            "GW_mean_R2":
                result[
                    "GW_mean_R2"
                ],

            "GW_mean_RMSE":
                result[
                    "GW_mean_RMSE"
                ],

            "E_GW":
                result[
                    "E_GW"
                ],

            "SE_E_GW":
                result[
                    "SE_E_GW"
                ],

            "J":
                result[
                    "J"
                ],

            "joint_bottleneck":
                result[
                    "joint_bottleneck"
                ],

            "SE_J":
                result[
                    "SE_J"
                ]
        }


        step_rows.append(
            row
        )


        all_candidate_rows.append(
            row.copy()
        )


        print(
            f"{candidate:<14} "
            f"E_SW={result['E_SW']:.4f}  "
            f"E_GW={result['E_GW']:.4f}  "
            f"J={result['J']:.4f}  "
            f"[{result['joint_bottleneck']}]"
        )


    step_df = pd.DataFrame(
        step_rows
    )


    # =========================================================================
    # Tie-break:
    #
    # 1. minimum J
    # 2. minimum E_SW + E_GW
    # 3. minimum SE_J
    # 4. name only as deterministic last resort
    # =========================================================================

    step_df[
        "E_sum"
    ] = (
        step_df[
            "E_SW"
        ]
        +
        step_df[
            "E_GW"
        ]
    )


    step_df = (
        step_df
        .sort_values(
            [
                "J",
                "E_sum",
                "SE_J",
                "candidate_added"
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


    winner = (
        step_df.iloc[
            0
        ]
    )


    chosen = (
        winner[
            "candidate_added"
        ]
    )


    selected.append(
        chosen
    )


    remaining.remove(
        chosen
    )


    winner_dict = (
        winner.drop(
            labels=[
                "E_sum"
            ]
        )
        .to_dict()
    )


    forward_rows.append(
        winner_dict
    )


    # =========================================================================
    # Re-evaluate only winner to save fold-level RMSE explicitly.
    # =========================================================================

    winner_result = (
        evaluate_common_subset(
            selected
        )
    )


    for fold in range(
        1,
        EXPECTED_FOLDS + 1
    ):

        winning_fold_rows.append(
            {
                "k":
                    step,

                "fold":
                    fold,

                "subset":
                    " | ".join(
                        selected
                    ),

                "SW_RMSE":
                    winner_result[
                        "SW_fold_RMSE"
                    ][
                        fold - 1
                    ],

                "SW_relative_RMSE":
                    (
                        winner_result[
                            "SW_fold_RMSE"
                        ][
                            fold - 1
                        ]
                        /
                        SW_full_fold.loc[
                            fold - 1,
                            "RMSE"
                        ]
                    ),

                "GW_RMSE":
                    winner_result[
                        "GW_fold_RMSE"
                    ][
                        fold - 1
                    ],

                "GW_relative_RMSE":
                    (
                        winner_result[
                            "GW_fold_RMSE"
                        ][
                            fold - 1
                        ]
                        /
                        GW_full_fold.loc[
                            fold - 1,
                            "RMSE"
                        ]
                    )
            }
        )


    print(
        f"\nSELECTED: "
        f"{chosen}"
    )


    print(
        f"Current subset: "
        f"{' | '.join(selected)}"
    )


    print(
        f"J = "
        f"{float(winner['J']):.6f}"
    )


    print(
        f"E_SW = "
        f"{float(winner['E_SW']):.6f}"
    )


    print(
        f"E_GW = "
        f"{float(winner['E_GW']):.6f}"
    )


    print(
        f"Bottleneck = "
        f"{winner['joint_bottleneck']}"
    )


Forward_all_candidates = pd.DataFrame(
    all_candidate_rows
)


Forward_path = pd.DataFrame(
    forward_rows
)


Forward_path_by_fold = pd.DataFrame(
    winning_fold_rows
)


# =============================================================================
# 14. IMPROVEMENT ALONG FORWARD PATH
# =============================================================================

Forward_path[
    "Delta_J_vs_previous"
] = np.nan


for i in range(
    1,
    len(
        Forward_path
    )
):

    Forward_path.loc[
        i,
        "Delta_J_vs_previous"
    ] = (
        Forward_path.loc[
            i - 1,
            "J"
        ]
        -
        Forward_path.loc[
            i,
            "J"
        ]
    )


# =============================================================================
# 15. PARETO FRONTIER
#
# Smaller k is better.
# Smaller J is better.
#
# A path point is Pareto efficient if it achieves a new lowest J
# relative to all smaller panels.
# =============================================================================

best_so_far = np.inf

pareto = []


for _, row in Forward_path.iterrows():

    current_J = float(
        row[
            "J"
        ]
    )


    efficient = (
        current_J
        <
        best_so_far
    )


    pareto.append(
        efficient
    )


    best_so_far = min(
        best_so_far,
        current_J
    )


Forward_path[
    "Pareto_frontier"
] = pareto


# =============================================================================
# 16. BEST JOINT PERFORMANCE
# =============================================================================

best_idx = (
    Forward_path[
        "J"
    ].idxmin()
)


best_row = (
    Forward_path.loc[
        best_idx
    ]
)


K_JOINT_BEST = int(
    best_row[
        "k"
    ]
)


J_BEST = float(
    best_row[
        "J"
    ]
)


SE_J_BEST = float(
    best_row[
        "SE_J"
    ]
)


# =============================================================================
# 17. LOWER-IS-BETTER ONE-SE RULE
#
# Smallest Pareto-efficient panel satisfying:
#
#       J(k) <= J_best + SE(J_best)
# =============================================================================

ONE_SE_J_THRESHOLD = (
    J_BEST
    +
    SE_J_BEST
)


Forward_path[
    "passes_oneSE"
] = (
    Forward_path[
        "J"
    ]
    <=
    ONE_SE_J_THRESHOLD
)


Forward_path[
    "eligible_Core"
] = (
    Forward_path[
        "passes_oneSE"
    ]
    &
    Forward_path[
        "Pareto_frontier"
    ]
)


eligible = (
    Forward_path.loc[
        Forward_path[
            "eligible_Core"
        ]
    ]
)


if len(
    eligible
) == 0:

    raise ValueError(
        "No Shared Core candidate "
        "passes one-SE/Pareto rule."
    )


K_CORE = int(
    eligible[
        "k"
    ].min()
)


CORE_ROW = (
    Forward_path.loc[
        Forward_path[
            "k"
        ].eq(
            K_CORE
        )
    ]
    .iloc[
        0
    ]
)


C_STAR = (
    Forward_path.loc[
        Forward_path[
            "k"
        ]
        .le(
            K_CORE
        ),
        "candidate_added"
    ]
    .tolist()
)


# =============================================================================
# 18. FINAL CORE TABLE
# =============================================================================

Shared_Core = pd.DataFrame(
    {
        "Core_position":
            np.arange(
                1,
                K_CORE + 1
            ),

        "canonical_indicator":
            C_STAR
    }
)


Shared_Core = (
    Shared_Core
    .merge(
        common_pool[
            [
                "canonical_indicator",
                "SW_indicator",
                "GW_indicator",
                "SW_Detection_pct",
                "GW_Detection_pct"
            ]
        ],
        on="canonical_indicator",
        how="left",
        validate="one_to_one"
    )
)


# =============================================================================
# 19. CORE-SELECTION SUMMARY
# =============================================================================

Core_selection_rule = pd.DataFrame(
    [
        {
            "Common_pool_size":
                N_COMMON,

            "k_joint_best":
                K_JOINT_BEST,

            "J_best":
                J_BEST,

            "SE_J_at_best":
                SE_J_BEST,

            "One_SE_J_threshold":
                ONE_SE_J_THRESHOLD,

            "k_core":
                K_CORE,

            "Core_J":
                CORE_ROW[
                    "J"
                ],

            "Core_E_SW":
                CORE_ROW[
                    "E_SW"
                ],

            "Core_E_GW":
                CORE_ROW[
                    "E_GW"
                ],

            "Core_SW_R2":
                CORE_ROW[
                    "SW_mean_R2"
                ],

            "Core_GW_R2":
                CORE_ROW[
                    "GW_mean_R2"
                ],

            "Core_bottleneck":
                CORE_ROW[
                    "joint_bottleneck"
                ]
        }
    ]
)


# =============================================================================
# 20. SAME-ENGINE FULL BASELINES
# =============================================================================

Full_baselines = pd.DataFrame(
    [
        {
            "water_type":
                "SW",

            "optimization_window":
                "2021-2024 development",

            "N":
                len(
                    SW_selection
                ),

            "Full_panel_k":
                len(
                    SW[
                        "full_features"
                    ]
                ),

            "mean_R2":
                SW_full[
                    "mean_R2"
                ],

            "mean_RMSE":
                SW_full[
                    "mean_RMSE"
                ],

            "mean_MAE":
                SW_full[
                    "mean_MAE"
                ],

            "Relative_RMSE":
                1.0
        },

        {
            "water_type":
                "GW",

            "optimization_window":
                (
                    "2021-2023 valid-date "
                    "frozen ranking window"
                ),

            "N":
                len(
                    GW_selection
                ),

            "Full_panel_k":
                len(
                    GW[
                        "full_features"
                    ]
                ),

            "mean_R2":
                GW_full[
                    "mean_R2"
                ],

            "mean_RMSE":
                GW_full[
                    "mean_RMSE"
                ],

            "mean_MAE":
                GW_full[
                    "mean_MAE"
                ],

            "Relative_RMSE":
                1.0
        }
    ]
)


# =============================================================================
# 21. CORE PERFORMANCE
# =============================================================================

Core_performance = pd.DataFrame(
    [
        {
            "water_type":
                "SW",

            "k_core":
                K_CORE,

            "mean_R2":
                CORE_ROW[
                    "SW_mean_R2"
                ],

            "mean_RMSE":
                CORE_ROW[
                    "SW_mean_RMSE"
                ],

            "Relative_RMSE_E":
                CORE_ROW[
                    "E_SW"
                ]
        },

        {
            "water_type":
                "GW",

            "k_core":
                K_CORE,

            "mean_R2":
                CORE_ROW[
                    "GW_mean_R2"
                ],

            "mean_RMSE":
                CORE_ROW[
                    "GW_mean_RMSE"
                ],

            "Relative_RMSE_E":
                CORE_ROW[
                    "E_GW"
                ]
        }
    ]
)


# =============================================================================
# 22. METHODS CONFIG
# =============================================================================

Methods_config = pd.DataFrame(
    [
        {
            "item":
                "Common pool",

            "value":
                (
                    "Frozen Stage-9 "
                    "Shared Core candidates"
                )
        },

        {
            "item":
                "Common pool size",

            "value":
                N_COMMON
        },

        {
            "item":
                "Top20 intersection",

            "value":
                "Not used"
        },

        {
            "item":
                "SW Core optimization",

            "value":
                (
                    "All 2021-2024 "
                    "development records"
                )
        },

        {
            "item":
                "SW N",

            "value":
                len(
                    SW_selection
                )
        },

        {
            "item":
                "SW temporal design",

            "value":
                (
                    "5-fold expanding-window; "
        "frozen Stage-11 block sizes "
        "[325,317,205,246,326,281]"
                )
        },

        {
            "item":
                "GW Core optimization",

            "value":
                (
                    "2021-2023 valid-date "
                    "records"
                )
        },

        {
            "item":
                "GW N",

            "value":
                len(
                    GW_selection
                )
        },

        {
            "item":
                "GW temporal design",

            "value":
                (
                    "Exact Stage-5 frozen "
                    "Temporal_CV_assignment"
                )
        },

        {
            "item":
                "SW model",

            "value":
                SW[
                    "model"
                ].__class__.__name__
        },

        {
            "item":
                "GW model",

            "value":
                GW[
                    "model"
                ].__class__.__name__
        },

        {
            "item":
                "Objective",

            "value":
                (
                    "J=max("
                    "RMSE_SW(C)/RMSE_SW(Full),"
                    "RMSE_GW(C)/RMSE_GW(Full))"
                )
        },

        {
            "item":
                "Full denominator",

            "value":
                (
                    "Recomputed inside the "
                    "same Stage-11 evaluation "
                    "engine for each water type"
                )
        },

        {
            "item":
                "Search algorithm",

            "value":
                "Minimax forward selection"
        },

        {
            "item":
                "Core size",

            "value":
                (
                    "Smallest Pareto-efficient "
                    "k with J <= J_best + "
                    "SE_J(best)"
                )
        },

        {
            "item":
                "2025",

            "value":
                "Never loaded"
        },

        {
            "item":
                "Interpretation",

            "value":
                (
                    "Shared monitoring-information "
                    "core; not required to "
                    "fully reconstruct either WQI"
                )
        }
    ]
)


# =============================================================================
# 23. CONSOLE REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "SHARED-CORE SIZE-JOINT PERFORMANCE CURVE"
)

print(
    "=" * 80
)


print(
    Forward_path[
        [
            "k",
            "candidate_added",
            "E_SW",
            "E_GW",
            "J",
            "joint_bottleneck",
            "SE_J",
            "Delta_J_vs_previous",
            "Pareto_frontier",
            "passes_oneSE"
        ]
    ]
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "SHARED CORE ONE-SE / PARETO RESULT"
)

print(
    "=" * 80
)


print(
    Core_selection_rule.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "FROZEN SHARED CORE C*"
)

print(
    "=" * 80
)


for i, indicator in enumerate(
    C_STAR,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


print(
    "\nCore performance:"
)


print(
    Core_performance.to_string(
        index=False
    )
)


# =============================================================================
# 24. WRITE OUTPUT
# =============================================================================

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    common_pool.to_excel(
        writer,
        sheet_name="Frozen_common_pool",
        index=False
    )


    SW_assignment.to_excel(
        writer,
        sheet_name="SW_Core_CV_assignment",
        index=False
    )


    GW_assignment_out.to_excel(
        writer,
        sheet_name="GW_Core_CV_assignment",
        index=False
    )


    SW_design.to_excel(
        writer,
        sheet_name="SW_Core_CV_design",
        index=False
    )


    GW_design.to_excel(
        writer,
        sheet_name="GW_Core_CV_design",
        index=False
    )


    Full_baselines.to_excel(
        writer,
        sheet_name="Full_baselines",
        index=False
    )


    SW_full_fold.to_excel(
        writer,
        sheet_name="SW_Full_by_fold",
        index=False
    )


    GW_full_fold.to_excel(
        writer,
        sheet_name="GW_Full_by_fold",
        index=False
    )


    Forward_all_candidates.to_excel(
        writer,
        sheet_name="Forward_all_candidates",
        index=False
    )


    Forward_path.to_excel(
        writer,
        sheet_name="Forward_path",
        index=False
    )


    Forward_path_by_fold.to_excel(
        writer,
        sheet_name="Forward_path_by_fold",
        index=False
    )


    Core_selection_rule.to_excel(
        writer,
        sheet_name="Core_selection_rule",
        index=False
    )


    Shared_Core.to_excel(
        writer,
        sheet_name="Shared_Core_Cstar",
        index=False
    )


    Core_performance.to_excel(
        writer,
        sheet_name="Core_performance",
        index=False
    )


    Methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 25. FINAL
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "STAGES 11-12 COMPLETED"
)

print(
    "=" * 80
)


print(
    f"\nFrozen U_common = "
    f"{N_COMMON}"
)


print(
    f"Best joint-performance k = "
    f"{K_JOINT_BEST}"
)


print(
    f"Selected Shared Core k* = "
    f"{K_CORE}"
)


print(
    "\nMain output:"
)


print(
    OUTPUT_FILE
)
