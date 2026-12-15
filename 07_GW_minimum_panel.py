# -*- coding: utf-8 -*-

"""
07_GW_minimum_panel.py
===============================================================================

Groundwater Stage 7
Strict temporal minimum-panel selection

INPUTS
------
Stage 2:
    Frozen GW Reference WQI + q matrices

Stage 5:
    Frozen valid-date 2021-2023 ranking window
    Frozen 5-fold expanding-date temporal assignment

Stage 6:
    Frozen SHAP + PFI consensus ranking

Stage 4:
    Frozen selected model family/hyperparameters
    HistGradientBoostingRegressor

STRICT DESIGN
-------------
PANEL SIZE + PANEL MEMBERSHIP:
    selected ONLY using the Stage-5/6 ranking window:
        2021-2023
        valid sampling dates
        exactly the same 5 temporal folds

2024:
    NOT used to choose k
    NOT used to choose panel membership

    Used only AFTER P_GW_min has been frozen for
    late-development panel-level temporal validation.

IMPORTANT:
    2024 was already used in Stage 4 for model-family selection.
    Therefore it is not a globally untouched holdout.

2025:
    NOT loaded until:
        - ranking frozen
        - k* frozen
        - minimum panel frozen
        - 2024 panel validation completed

ONE-SE RULE
-----------
Primary:
    mean temporal-CV R2

    k* = smallest k such that:

        mean_R2(k) >= best_mean_R2 - SE_R2(best)

Auxiliary predeclared RMSE condition:

        mean_RMSE(k) <= 1.10 * minimum_mean_RMSE

MODEL
-----
Frozen Stage-4 model family and hyperparameters for every k.
No model-family switching across panel sizes.

FINAL
-----
After panel selection and 2024 validation:
    refit full-37 and minimum-panel models on ALL 2021-2024 records

Only then:
    load/evaluate independent 2025.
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


WQI_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_02_reference_WQI_primary.xlsx"
)


SHAP_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "SHAP"
    / "GW_05_SHAP_results.xlsx"
)


PFI_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "PFI"
    / "GW_06_PFI_results.xlsx"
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
    / "GW_07_minimum_panel_STRICT_TEMPORAL.xlsx"
)


FINAL_MODEL_FILE = (
    MODEL_DIR
    / "GW_MINIMUM_PANEL_MODEL_final_all_dev.joblib"
)


FINAL_FULL_MODEL_FILE = (
    MODEL_DIR
    / "GW_FULL_PANEL_MODEL_final_all_dev.joblib"
)


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

FEATURE_PREFIX = "q_"

TARGET_REQUESTED = (
    "WQI_Game_CRITIC_Entropy_WQM"
)


EXPECTED_FOLDS = 5

RMSE_AUXILIARY_FACTOR = 1.10

LATE_HOLDOUT_YEAR = 2024

INDEPENDENT_TEST_YEAR = 2025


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


def resolve_target(
    df,
    requested
):

    if requested in df.columns:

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
        "No usable GW WQI target."
    )


# =============================================================================
# 4. FILE QC
# =============================================================================

for path in [
    WQI_FILE,
    SHAP_FILE,
    PFI_FILE,
    MODEL_FILE
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing required file:\n"
            f"{path}"
        )


# =============================================================================
# 5. LOAD DEVELOPMENT ONLY FIRST
#
# CRITICAL:
# 2025 sheets are NOT read here.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ GW DEVELOPMENT + FROZEN RANKING DESIGN"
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


cv_assignment = pd.read_excel(
    SHAP_FILE,
    sheet_name="Temporal_CV_assignment"
)


cv_design = pd.read_excel(
    SHAP_FILE,
    sheet_name="Temporal_CV_design"
)


consensus = pd.read_excel(
    PFI_FILE,
    sheet_name="Consensus_input"
)


selected_model = joblib.load(
    MODEL_FILE
)


print(
    f"Development N = "
    f"{len(wqi_dev)}"
)


print(
    f"Frozen ranking-window N = "
    f"{len(cv_assignment)}"
)


print(
    "2025 has NOT been loaded."
)


# =============================================================================
# 6. TARGET
# =============================================================================

TARGET = resolve_target(
    wqi_dev,
    TARGET_REQUESTED
)


# =============================================================================
# 7. FEATURE UNIVERSE
# =============================================================================

ALL_FEATURES = [
    c
    for c in q_dev.columns
    if str(c).startswith(
        FEATURE_PREFIX
    )
]


if hasattr(
    selected_model,
    "feature_names_in_"
):

    MODEL_FEATURES = list(
        selected_model
        .feature_names_in_
    )


    if set(
        MODEL_FEATURES
    ) != set(
        ALL_FEATURES
    ):

        raise ValueError(
            "Stage-4 model feature universe "
            "differs from Stage-2 Q_dev."
        )


    ALL_FEATURES = MODEL_FEATURES


N_FULL = len(
    ALL_FEATURES
)


print(
    f"\nFull GW feature universe = "
    f"{N_FULL}"
)


# =============================================================================
# 8. CONSENSUS RANKING QC
# =============================================================================

required_consensus_cols = [
    "Consensus_rank",
    "feature",
    "indicator",
    "SHAP_rank",
    "PFI_rank",
    "Consensus_mean_rank"
]


for col in required_consensus_cols:

    if col not in consensus.columns:

        raise KeyError(
            f"Consensus_input missing: "
            f"{col}"
        )


if set(
    consensus[
        "feature"
    ]
) != set(
    ALL_FEATURES
):

    raise ValueError(
        "Consensus ranking feature universe "
        "does not match full GW universe."
    )


consensus = (
    consensus
    .sort_values(
        "Consensus_rank"
    )
    .reset_index(
        drop=True
    )
)


RANKED_FEATURES = (
    consensus[
        "feature"
    ]
    .tolist()
)


RANKED_INDICATORS = (
    consensus[
        "indicator"
    ]
    .tolist()
)


# =============================================================================
# 9. DISPLAY FROZEN CONSENSUS ORDER
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "FROZEN GW CONSENSUS RANKING"
)

print(
    "=" * 80
)


print(
    consensus[
        [
            "Consensus_rank",
            "indicator",
            "SHAP_rank",
            "PFI_rank",
            "Consensus_mean_rank"
        ]
    ]
    .to_string(
        index=False
    )
)


# =============================================================================
# 10. BUILD FULL DEVELOPMENT TABLE
# =============================================================================

meta_cols = [
    c
    for c in [
        "record_id",
        "年份",
        "采样时间",
        "水源地名称",
        "行政区",
        "市县",
        "经度",
        "纬度"
    ]
    if c in wqi_dev.columns
]


meta = (
    wqi_dev[
        meta_cols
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


dev_all = (
    q_dev[
        [
            "record_id"
        ]
        +
        ALL_FEATURES
    ]
    .merge(
        meta,
        on="record_id",
        how="inner",
        validate="one_to_one"
    )
)


if len(dev_all) != len(
    wqi_dev
):

    raise ValueError(
        "Full-development merge lost records."
    )


for feature in ALL_FEATURES:

    dev_all[
        feature
    ] = pd.to_numeric(
        dev_all[
            feature
        ],
        errors="coerce"
    )


dev_all[
    "__TARGET__"
] = pd.to_numeric(
    dev_all[
        "__TARGET__"
    ],
    errors="coerce"
)


dev_all[
    "年份"
] = pd.to_numeric(
    dev_all[
        "年份"
    ],
    errors="coerce"
).astype(int)


if (
    dev_all[
        ALL_FEATURES
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN in full development features."
    )


if dev_all[
    "__TARGET__"
].isna().any():

    raise ValueError(
        "NaN in development target."
    )


# =============================================================================
# 11. RECONSTRUCT EXACT STAGE-5 SELECTION WINDOW
# =============================================================================

assignment_required = [
    "record_id",
    "time_block"
]


for col in assignment_required:

    if col not in cv_assignment.columns:

        raise KeyError(
            f"Temporal_CV_assignment missing "
            f"{col}"
        )


selection_data = (
    cv_assignment[
        [
            "record_id",
            "time_block"
        ]
    ]
    .merge(
        dev_all,
        on="record_id",
        how="left",
        validate="one_to_one"
    )
)


if len(selection_data) != len(
    cv_assignment
):

    raise ValueError(
        "Selection-window merge lost records."
    )


selection_data[
    "time_block"
] = pd.to_numeric(
    selection_data[
        "time_block"
    ],
    errors="coerce"
).astype(int)


# =============================================================================
# 12. EXACT FIVE FOLDS
# =============================================================================

temporal_folds = []


for fold_number in range(
    1,
    EXPECTED_FOLDS + 1
):

    train_idx = np.where(
        selection_data[
            "time_block"
        ]
        <
        fold_number
    )[0]


    validation_idx = np.where(
        selection_data[
            "time_block"
        ]
        ==
        fold_number
    )[0]


    if (
        len(train_idx) == 0
        or
        len(validation_idx) == 0
    ):

        raise ValueError(
            f"Empty Stage-7 fold "
            f"{fold_number}."
        )


    stage5 = (
        cv_design.loc[
            cv_design[
                "fold"
            ]
            .eq(
                fold_number
            )
        ]
    )


    if len(stage5) != 1:

        raise ValueError(
            f"Cannot locate frozen fold "
            f"{fold_number}."
        )


    expected_train_n = int(
        stage5.iloc[
            0
        ][
            "train_N"
        ]
    )


    expected_val_n = int(
        stage5.iloc[
            0
        ][
            "validation_N"
        ]
    )


    if len(train_idx) != expected_train_n:

        raise ValueError(
            f"Fold {fold_number} train N "
            f"does not match Stage 5."
        )


    if len(validation_idx) != expected_val_n:

        raise ValueError(
            f"Fold {fold_number} validation N "
            f"does not match Stage 5."
        )


    temporal_folds.append(
        (
            train_idx,
            validation_idx
        )
    )


print(
    "\nStage-5/6 temporal-fold reproduction: PASS"
)


# =============================================================================
# 13. NESTED SUBSETS
#
# S_k = top k indicators in frozen consensus order.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "NESTED PANEL TEMPORAL CV"
)

print(
    "=" * 80
)


fold_rows = []

summary_rows = []


for k in range(
    1,
    N_FULL + 1
):


    panel_features = (
        RANKED_FEATURES[
            :k
        ]
    )


    panel_indicators = (
        RANKED_INDICATORS[
            :k
        ]
    )


    fold_r2 = []

    fold_rmse = []

    fold_mae = []


    for fold_number, (
        train_idx,
        validation_idx
    ) in enumerate(
        temporal_folds,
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
                panel_features
            ]
        )


        y_train = (
            train[
                "__TARGET__"
            ]
        )


        X_validation = (
            validation[
                panel_features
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


        m = metrics(
            y_validation,
            pred
        )


        fold_r2.append(
            m[
                "R2"
            ]
        )


        fold_rmse.append(
            m[
                "RMSE"
            ]
        )


        fold_mae.append(
            m[
                "MAE"
            ]
        )


        fold_rows.append(
            {
                "k":
                    k,

                "fold":
                    fold_number,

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
                    ],

                "panel":
                    " | ".join(
                        panel_indicators
                    )
            }
        )


    fold_r2 = np.asarray(
        fold_r2,
        dtype=float
    )


    fold_rmse = np.asarray(
        fold_rmse,
        dtype=float
    )


    fold_mae = np.asarray(
        fold_mae,
        dtype=float
    )


    summary_rows.append(
        {
            "k":
                k,

            "mean_R2":
                fold_r2.mean(),

            "sd_R2":
                fold_r2.std(
                    ddof=1
                ),

            "SE_R2":
                (
                    fold_r2.std(
                        ddof=1
                    )
                    /
                    np.sqrt(
                        EXPECTED_FOLDS
                    )
                ),

            "mean_RMSE":
                fold_rmse.mean(),

            "sd_RMSE":
                fold_rmse.std(
                    ddof=1
                ),

            "SE_RMSE":
                (
                    fold_rmse.std(
                        ddof=1
                    )
                    /
                    np.sqrt(
                        EXPECTED_FOLDS
                    )
                ),

            "mean_MAE":
                fold_mae.mean(),

            "panel":
                " | ".join(
                    panel_indicators
                )
        }
    )


Panel_CV_by_fold = pd.DataFrame(
    fold_rows
)


Panel_CV_summary = pd.DataFrame(
    summary_rows
)


# =============================================================================
# 14. BEST COMPLEXITY
#
# Primary optimization:
# maximum mean temporal-CV R2.
# =============================================================================

best_idx = (
    Panel_CV_summary[
        "mean_R2"
    ]
    .idxmax()
)


best_row = (
    Panel_CV_summary.loc[
        best_idx
    ]
)


K_BEST = int(
    best_row[
        "k"
    ]
)


BEST_MEAN_R2 = float(
    best_row[
        "mean_R2"
    ]
)


BEST_SE_R2 = float(
    best_row[
        "SE_R2"
    ]
)


ONE_SE_R2_THRESHOLD = (
    BEST_MEAN_R2
    -
    BEST_SE_R2
)


# =============================================================================
# RMSE auxiliary rule
# =============================================================================

MIN_MEAN_RMSE = float(
    Panel_CV_summary[
        "mean_RMSE"
    ].min()
)


RMSE_THRESHOLD = (
    RMSE_AUXILIARY_FACTOR
    *
    MIN_MEAN_RMSE
)


Panel_CV_summary[
    "passes_oneSE_R2"
] = (
    Panel_CV_summary[
        "mean_R2"
    ]
    >=
    ONE_SE_R2_THRESHOLD
)


Panel_CV_summary[
    "passes_RMSE_auxiliary"
] = (
    Panel_CV_summary[
        "mean_RMSE"
    ]
    <=
    RMSE_THRESHOLD
)


Panel_CV_summary[
    "eligible_for_minimum"
] = (
    Panel_CV_summary[
        "passes_oneSE_R2"
    ]
    &
    Panel_CV_summary[
        "passes_RMSE_auxiliary"
    ]
)


eligible_k = (
    Panel_CV_summary.loc[
        Panel_CV_summary[
            "eligible_for_minimum"
        ],
        "k"
    ]
    .tolist()
)


if len(
    eligible_k
) == 0:

    raise ValueError(
        "No panel satisfies one-SE + "
        "RMSE auxiliary condition."
    )


K_STAR = int(
    min(
        eligible_k
    )
)


MIN_FEATURES = (
    RANKED_FEATURES[
        :K_STAR
    ]
)


MIN_INDICATORS = (
    RANKED_INDICATORS[
        :K_STAR
    ]
)


# =============================================================================
# 15. FREEZE MINIMUM PANEL
# =============================================================================

Minimum_panel = (
    consensus.iloc[
        :K_STAR
    ]
    .copy()
)


Minimum_panel[
    "P_GW_min"
] = True


Minimum_panel[
    "k_star"
] = (
    K_STAR
)


Minimum_panel[
    "selection_rule"
] = (
    "one-SE R2 + 1.10x minimum mean RMSE"
)


selection_rule = pd.DataFrame(
    [
        {
            "k_best":
                K_BEST,

            "best_mean_R2":
                BEST_MEAN_R2,

            "SE_R2_at_best":
                BEST_SE_R2,

            "one_SE_R2_threshold":
                ONE_SE_R2_THRESHOLD,

            "minimum_mean_RMSE":
                MIN_MEAN_RMSE,

            "RMSE_auxiliary_factor":
                RMSE_AUXILIARY_FACTOR,

            "RMSE_threshold":
                RMSE_THRESHOLD,

            "k_star":
                K_STAR,

            "full_panel_k":
                N_FULL
        }
    ]
)


print(
    "\n"
    + "=" * 80
)

print(
    "ONE-STANDARD-ERROR RESULT"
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
    f"{BEST_MEAN_R2:.6f}"
)


print(
    f"SE(best) = "
    f"{BEST_SE_R2:.6f}"
)


print(
    f"One-SE R2 threshold = "
    f"{ONE_SE_R2_THRESHOLD:.6f}"
)


print(
    f"Minimum mean RMSE = "
    f"{MIN_MEAN_RMSE:.6f}"
)


print(
    f"RMSE threshold = "
    f"{RMSE_THRESHOLD:.6f}"
)


print(
    f"\nGW k* = "
    f"{K_STAR}"
)


print(
    "\nFROZEN P_GW_min:"
)


for i, indicator in enumerate(
    MIN_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


# =============================================================================
# 16. SELECTION-WINDOW PERFORMANCE
# =============================================================================

minimum_cv_row = (
    Panel_CV_summary.loc[
        Panel_CV_summary[
            "k"
        ]
        .eq(
            K_STAR
        )
    ]
    .iloc[
        0
    ]
)


full_cv_row = (
    Panel_CV_summary.loc[
        Panel_CV_summary[
            "k"
        ]
        .eq(
            N_FULL
        )
    ]
    .iloc[
        0
    ]
)


selection_window_comparison = pd.DataFrame(
    [
        {
            "panel":
                "Minimum",

            "k":
                K_STAR,

            "mean_R2":
                minimum_cv_row[
                    "mean_R2"
                ],

            "mean_RMSE":
                minimum_cv_row[
                    "mean_RMSE"
                ],

            "mean_MAE":
                minimum_cv_row[
                    "mean_MAE"
                ]
        },

        {
            "panel":
                "Full",

            "k":
                N_FULL,

            "mean_R2":
                full_cv_row[
                    "mean_R2"
                ],

            "mean_RMSE":
                full_cv_row[
                    "mean_RMSE"
                ],

            "mean_MAE":
                full_cv_row[
                    "mean_MAE"
                ]
        }
    ]
)


# =============================================================================
# 17. PANEL COMPLEXITY REDUCTION
# =============================================================================

indicator_reduction_pct = (
    100
    *
    (
        N_FULL
        -
        K_STAR
    )
    /
    N_FULL
)


# =============================================================================
# 18. LATE-DEVELOPMENT VALIDATION
#
# Panel is ALREADY frozen.
#
# Training:
#     all 2021-2023 records
#     including records lacking exact sampling dates
#
# This is safe because their year is known to precede 2024.
#
# Validation:
#     all 2024 records
#
# IMPORTANT:
# 2024 was previously used for Stage-4 model-family selection.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "LATE-DEVELOPMENT PANEL VALIDATION — 2024"
)

print(
    "=" * 80
)


early_train = (
    dev_all.loc[
        dev_all[
            "年份"
        ]
        .isin(
            [
                2021,
                2022,
                2023
            ]
        )
    ]
    .copy()
)


late_2024 = (
    dev_all.loc[
        dev_all[
            "年份"
        ]
        .eq(
            LATE_HOLDOUT_YEAR
        )
    ]
    .copy()
)


print(
    f"Early train N = "
    f"{len(early_train)}"
)


print(
    f"2024 validation N = "
    f"{len(late_2024)}"
)


late_rows = []

late_predictions = pd.DataFrame(
    {
        "record_id":
            late_2024[
                "record_id"
            ].values,

        "observed_WQI":
            late_2024[
                "__TARGET__"
            ].values
    }
)


for panel_name, features in [
    (
        "Full",
        ALL_FEATURES
    ),
    (
        "Minimum",
        MIN_FEATURES
    )
]:

    model = clone(
        selected_model
    )


    model.fit(
        early_train[
            features
        ],
        early_train[
            "__TARGET__"
        ]
    )


    pred = model.predict(
        late_2024[
            features
        ]
    )


    m = metrics(
        late_2024[
            "__TARGET__"
        ],
        pred
    )


    late_rows.append(
        {
            "panel":
                panel_name,

            "k":
                len(
                    features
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
        }
    )


    late_predictions[
        f"pred_{panel_name}"
    ] = pred


Late2024_comparison = pd.DataFrame(
    late_rows
)


late_full = (
    Late2024_comparison.loc[
        Late2024_comparison[
            "panel"
        ]
        .eq(
            "Full"
        )
    ]
    .iloc[
        0
    ]
)


late_min = (
    Late2024_comparison.loc[
        Late2024_comparison[
            "panel"
        ]
        .eq(
            "Minimum"
        )
    ]
    .iloc[
        0
    ]
)


late_panel_difference = pd.DataFrame(
    [
        {
            "R2_min_minus_full":
                (
                    late_min[
                        "R2"
                    ]
                    -
                    late_full[
                        "R2"
                    ]
                ),

            "RMSE_pct_change_min_vs_full":
                (
                    100
                    *
                    (
                        late_min[
                            "RMSE"
                        ]
                        -
                        late_full[
                            "RMSE"
                        ]
                    )
                    /
                    late_full[
                        "RMSE"
                    ]
                ),

            "MAE_pct_change_min_vs_full":
                (
                    100
                    *
                    (
                        late_min[
                            "MAE"
                        ]
                        -
                        late_full[
                            "MAE"
                        ]
                    )
                    /
                    late_full[
                        "MAE"
                    ]
                )
        }
    ]
)


print(
    Late2024_comparison.to_string(
        index=False
    )
)


print(
    "\nPanel difference:"
)


print(
    late_panel_difference.to_string(
        index=False
    )
)


# =============================================================================
# 19. FREEZE EVERYTHING BEFORE LOADING 2025
# =============================================================================

freeze_record = pd.DataFrame(
    [
        {
            "consensus_ranking_frozen":
                True,

            "k_star_frozen":
                K_STAR,

            "minimum_panel_frozen":
                True,

            "model_family_frozen":
                selected_model
                .__class__
                .__name__,

            "2024_used_for_panel_selection":
                False,

            "2024_used_for_prior_model_family_selection":
                True,

            "2025_loaded_before_freeze":
                False
        }
    ]
)


# =============================================================================
# 20. FINAL REFIT ON ALL 2021-2024
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "FINAL REFIT — ALL 2021-2024"
)

print(
    "=" * 80
)


final_full_model = clone(
    selected_model
)


final_min_model = clone(
    selected_model
)


final_full_model.fit(
    dev_all[
        ALL_FEATURES
    ],
    dev_all[
        "__TARGET__"
    ]
)


final_min_model.fit(
    dev_all[
        MIN_FEATURES
    ],
    dev_all[
        "__TARGET__"
    ]
)


joblib.dump(
    final_full_model,
    FINAL_FULL_MODEL_FILE
)


joblib.dump(
    final_min_model,
    FINAL_MODEL_FILE
)


# =============================================================================
# 21. ONLY NOW LOAD 2025
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "LOAD INDEPENDENT 2025 — AFTER PANEL FREEZE"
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


TARGET_2025 = resolve_target(
    wqi_2025,
    TARGET_REQUESTED
)


test_meta_cols = [
    c
    for c in [
        "record_id",
        "年份",
        "采样时间",
        "水源地名称",
        "行政区",
        "市县"
    ]
    if c in wqi_2025.columns
]


test_meta = (
    wqi_2025[
        test_meta_cols
        +
        [
            TARGET_2025
        ]
    ]
    .copy()
    .rename(
        columns={
            TARGET_2025:
                "__TARGET__"
        }
    )
)


test_2025 = (
    q_2025[
        [
            "record_id"
        ]
        +
        ALL_FEATURES
    ]
    .merge(
        test_meta,
        on="record_id",
        how="inner",
        validate="one_to_one"
    )
)


for feature in ALL_FEATURES:

    test_2025[
        feature
    ] = pd.to_numeric(
        test_2025[
            feature
        ],
        errors="coerce"
    )


test_2025[
    "__TARGET__"
] = pd.to_numeric(
    test_2025[
        "__TARGET__"
    ],
    errors="coerce"
)


if (
    test_2025[
        ALL_FEATURES
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN in 2025 q features."
    )


# =============================================================================
# 22. INDEPENDENT 2025 PANEL EVALUATION
# =============================================================================

full_2025_pred = (
    final_full_model.predict(
        test_2025[
            ALL_FEATURES
        ]
    )
)


min_2025_pred = (
    final_min_model.predict(
        test_2025[
            MIN_FEATURES
        ]
    )
)


full_2025_metrics = metrics(
    test_2025[
        "__TARGET__"
    ],
    full_2025_pred
)


min_2025_metrics = metrics(
    test_2025[
        "__TARGET__"
    ],
    min_2025_pred
)


Test2025_comparison = pd.DataFrame(
    [
        {
            "panel":
                "Full",

            "k":
                N_FULL,

            **full_2025_metrics
        },

        {
            "panel":
                "Minimum",

            "k":
                K_STAR,

            **min_2025_metrics
        }
    ]
)


Test2025_difference = pd.DataFrame(
    [
        {
            "R2_min_minus_full":
                (
                    min_2025_metrics[
                        "R2"
                    ]
                    -
                    full_2025_metrics[
                        "R2"
                    ]
                ),

            "RMSE_pct_change_min_vs_full":
                (
                    100
                    *
                    (
                        min_2025_metrics[
                            "RMSE"
                        ]
                        -
                        full_2025_metrics[
                            "RMSE"
                        ]
                    )
                    /
                    full_2025_metrics[
                        "RMSE"
                    ]
                ),

            "MAE_pct_change_min_vs_full":
                (
                    100
                    *
                    (
                        min_2025_metrics[
                            "MAE"
                        ]
                        -
                        full_2025_metrics[
                            "MAE"
                        ]
                    )
                    /
                    full_2025_metrics[
                        "MAE"
                    ]
                )
        }
    ]
)


test_predictions = pd.DataFrame(
    {
        "record_id":
            test_2025[
                "record_id"
            ].values,

        "observed_WQI":
            test_2025[
                "__TARGET__"
            ].values,

        "pred_full":
            full_2025_pred,

        "pred_minimum":
            min_2025_pred
    }
)


# =============================================================================
# 23. TEMPORAL SEPARATION QC
# =============================================================================

dev_year_max = int(
    dev_all[
        "年份"
    ].max()
)


test_year_min = int(
    pd.to_numeric(
        test_2025[
            "年份"
        ],
        errors="coerce"
    ).min()
)


TEMPORAL_PASS = (
    dev_year_max
    <
    test_year_min
)


if not TEMPORAL_PASS:

    raise ValueError(
        "Development/2025 temporal separation failed."
    )


temporal_separation = pd.DataFrame(
    [
        {
            "development_latest_year":
                dev_year_max,

            "test_earliest_year":
                test_year_min,

            "strict_separation":
                TEMPORAL_PASS
        }
    ]
)


# =============================================================================
# 24. SUMMARY
# =============================================================================

Summary = pd.DataFrame(
    [
        {
            "item":
                "Full GW indicators",

            "value":
                N_FULL
        },

        {
            "item":
                "k_best",

            "value":
                K_BEST
        },

        {
            "item":
                "k_star",

            "value":
                K_STAR
        },

        {
            "item":
                "Indicator reduction percent",

            "value":
                indicator_reduction_pct
        },

        {
            "item":
                "Best mean temporal-CV R2",

            "value":
                BEST_MEAN_R2
        },

        {
            "item":
                "SE at best",

            "value":
                BEST_SE_R2
        },

        {
            "item":
                "One-SE R2 threshold",

            "value":
                ONE_SE_R2_THRESHOLD
        },

        {
            "item":
                "Minimum mean RMSE",

            "value":
                MIN_MEAN_RMSE
        },

        {
            "item":
                "RMSE auxiliary threshold",

            "value":
                RMSE_THRESHOLD
        },

        {
            "item":
                "Selection-window minimum-panel R2",

            "value":
                minimum_cv_row[
                    "mean_R2"
                ]
        },

        {
            "item":
                "Selection-window full-panel R2",

            "value":
                full_cv_row[
                    "mean_R2"
                ]
        },

        {
            "item":
                "2025 used for k selection",

            "value":
                False
        }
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
                "Selection window",

            "value":
                (
                    "Frozen Stage-5/6 valid-date "
                    "2021-2023 records"
                )
        },

        {
            "item":
                "Temporal folds",

            "value":
                (
                    "Exact frozen five "
                    "expanding-date folds"
                )
        },

        {
            "item":
                "Feature ordering",

            "value":
                (
                    "Stage-6 SHAP+PFI "
                    "consensus ranking"
                )
        },

        {
            "item":
                "Nested panels",

            "value":
                "S1 ... S37"
        },

        {
            "item":
                "Primary panel metric",

            "value":
                "Mean temporal-CV R2"
        },

        {
            "item":
                "One-SE rule",

            "value":
                (
                    "smallest k with "
                    "mean_R2 >= best_mean_R2 "
                    "- SE(best)"
                )
        },

        {
            "item":
                "RMSE auxiliary",

            "value":
                (
                    "mean RMSE <= "
                    "1.10 x minimum mean RMSE"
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
                json.dumps(
                    selected_model.get_params(),
                    ensure_ascii=False,
                    default=str
                )
        },

        {
            "item":
                "2024 role",

            "value":
                (
                    "Panel-level validation "
                    "after panel freeze; "
                    "previously used for "
                    "Stage-4 model-family selection"
                )
        },

        {
            "item":
                "2025 role",

            "value":
                (
                    "Independent test loaded "
                    "only after panel freeze"
                )
        },

        {
            "item":
                "Final refit",

            "value":
                (
                    "All 2021-2024 records, "
                    "including missing exact dates"
                )
        }
    ]
)


# =============================================================================
# 26. CONSOLE RESULTS
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "SELECTION-WINDOW COMPARISON"
)

print(
    "=" * 80
)


print(
    selection_window_comparison.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "INDEPENDENT 2025 PANEL COMPARISON"
)

print(
    "=" * 80
)


print(
    Test2025_comparison.to_string(
        index=False
    )
)


print(
    "\nDifference:"
)


print(
    Test2025_difference.to_string(
        index=False
    )
)


# =============================================================================
# 27. WRITE
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE GW MINIMUM-PANEL RESULTS"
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


    Panel_CV_summary.to_excel(
        writer,
        sheet_name="Panel_CV_summary",
        index=False
    )


    Panel_CV_by_fold.to_excel(
        writer,
        sheet_name="Panel_CV_by_fold",
        index=False
    )


    selection_rule.to_excel(
        writer,
        sheet_name="One_SE_rule",
        index=False
    )


    Minimum_panel.to_excel(
        writer,
        sheet_name="Minimum_panel",
        index=False
    )


    selection_window_comparison.to_excel(
        writer,
        sheet_name="Selection_window_compare",
        index=False
    )


    Late2024_comparison.to_excel(
        writer,
        sheet_name="Late2024_compare",
        index=False
    )


    late_panel_difference.to_excel(
        writer,
        sheet_name="Late2024_difference",
        index=False
    )


    late_predictions.to_excel(
        writer,
        sheet_name="Late2024_predictions",
        index=False
    )


    freeze_record.to_excel(
        writer,
        sheet_name="Freeze_record",
        index=False
    )


    Test2025_comparison.to_excel(
        writer,
        sheet_name="Test2025_compare",
        index=False
    )


    Test2025_difference.to_excel(
        writer,
        sheet_name="Test2025_difference",
        index=False
    )


    test_predictions.to_excel(
        writer,
        sheet_name="Test2025_predictions",
        index=False
    )


    temporal_separation.to_excel(
        writer,
        sheet_name="Temporal_separation",
        index=False
    )


    Summary.to_excel(
        writer,
        sheet_name="Summary",
        index=False
    )


    Methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 28. FINAL REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "GW STAGE 7 COMPLETED"
)

print(
    "=" * 80
)


print(
    f"\nFull indicators = "
    f"{N_FULL}"
)


print(
    f"k_best = "
    f"{K_BEST}"
)


print(
    f"k* = "
    f"{K_STAR}"
)


print(
    f"Indicator reduction = "
    f"{indicator_reduction_pct:.2f}%"
)


print(
    "\nP_GW_min:"
)


for i, indicator in enumerate(
    MIN_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


print(
    "\nSelection-window:"
)


print(
    selection_window_comparison.to_string(
        index=False
    )
)


print(
    "\nLate-development 2024:"
)


print(
    Late2024_comparison.to_string(
        index=False
    )
)


print(
    "\nIndependent 2025:"
)


print(
    Test2025_comparison.to_string(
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
    FINAL_MODEL_FILE
)
