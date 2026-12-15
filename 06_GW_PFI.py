# -*- coding: utf-8 -*-

"""
06_GW_PFI.py
===============================================================================

Groundwater Stage 6
Strict temporal permutation feature importance (PFI)

PRIMARY RANKING WINDOW
----------------------
Exactly the same records and temporal folds as Stage 5 SHAP:

    2021-2023
    valid sampling dates only
    5-fold expanding-date temporal CV

CRITICAL
--------
Stage-5 Temporal_CV_assignment is reused directly.
This script does NOT independently rebuild temporal folds.

2024:
    excluded from PFI ranking because it was already used
    for Stage-4 model-family selection.

2025:
    NOT LOADED.

MODEL
-----
Frozen Stage-4 model family and hyperparameters:
    HistGradientBoostingRegressor

PFI
---
For every temporal fold:

    1. fit frozen model on past training block(s)
    2. evaluate baseline RMSE on future validation block
    3. permute ONE feature only within that validation block
    4. recalculate RMSE
    5. importance = RMSE_permuted - RMSE_baseline

Positive Delta RMSE:
    permutation worsens WQI reconstruction -> informative feature

Negative Delta RMSE:
    no stable positive incremental information in that fold

Primary PFI ranking:
    mean Delta RMSE across the 5 temporal validation folds

Permutation repeats:
    30 per indicator per fold

Interpretation:
    PFI measures predictive reconstruction information for the
    frozen Reference WQI. It is NOT causal or regulatory importance.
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
    / "PFI"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "GW_06_PFI_results.xlsx"
)


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

FEATURE_PREFIX = "q_"

TARGET_REQUESTED = (
    "WQI_Game_CRITIC_Entropy_WQM"
)


N_REPEATS = 30

RANDOM_STATE = 42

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
        "No usable GW WQI target."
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
# 4. REQUIRED FILE QC
# =============================================================================

for path in [
    WQI_FILE,
    SHAP_FILE,
    MODEL_FILE
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file missing:\n"
            f"{path}"
        )


# =============================================================================
# 5. READ DEVELOPMENT ONLY
#
# 2025 is intentionally NOT loaded.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ GW DEVELOPMENT + FROZEN STAGE-5 FOLDS"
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


shap_ranking = pd.read_excel(
    SHAP_FILE,
    sheet_name="OOF_SHAP_ranking"
)


print(
    f"Full development N = "
    f"{len(wqi_dev)}"
)


print(
    f"Stage-5 ranking assignment N = "
    f"{len(cv_assignment)}"
)


print(
    "2025 is NOT loaded."
)


# =============================================================================
# 6. TARGET
# =============================================================================

TARGET = resolve_target(
    wqi_dev,
    TARGET_REQUESTED
)


# =============================================================================
# 7. LOAD FROZEN MODEL
# =============================================================================

selected_model = joblib.load(
    MODEL_FILE
)


print(
    "\nFrozen model:"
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
# 8. FEATURE UNIVERSE
# =============================================================================

q_features = [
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

    FEATURES = list(
        selected_model
        .feature_names_in_
    )


    if set(FEATURES) != set(
        q_features
    ):

        raise ValueError(
            "Frozen Stage-4 model feature universe "
            "differs from Q_dev."
        )


else:

    FEATURES = q_features


INDICATORS = [
    feature[
        len(FEATURE_PREFIX):
    ]
    for feature in FEATURES
]


N_FEATURES = len(
    FEATURES
)


print(
    f"\nPFI indicators = "
    f"{N_FEATURES}"
)


# =============================================================================
# 9. VERIFY SHAP FEATURE UNIVERSE
# =============================================================================

if set(
    shap_ranking[
        "feature"
    ]
) != set(
    FEATURES
):

    raise ValueError(
        "SHAP and PFI feature universes differ."
    )


# =============================================================================
# 10. BUILD RANKING DATA FROM STAGE-5 ASSIGNMENT
#
# The assignment file itself defines eligibility for ranking.
# Therefore no new date filter is created here.
# =============================================================================

meta_cols = [
    c
    for c in [
        "record_id",
        "年份",
        "采样时间",
        "水源地名称",
        "行政区",
        "市县"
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


data_all = (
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


if len(data_all) != len(
    wqi_dev
):

    raise ValueError(
        "Development merge lost records."
    )


# =============================================================================
# Keep ONLY records frozen by Stage 5.
# =============================================================================

assignment_cols = [
    "record_id",
    "time_block",
    "OOF_validation_fold",
    "OOF_role"
]


for col in assignment_cols:

    if col not in cv_assignment.columns:

        raise KeyError(
            f"Stage-5 assignment missing: "
            f"{col}"
        )


ranking_data = (
    cv_assignment[
        assignment_cols
    ]
    .merge(
        data_all,
        on="record_id",
        how="left",
        validate="one_to_one"
    )
)


if len(ranking_data) != len(
    cv_assignment
):

    raise ValueError(
        "Stage-5 assignment merge lost records."
    )


# =============================================================================
# 11. NUMERIC QC
# =============================================================================

for feature in FEATURES:

    ranking_data[
        feature
    ] = pd.to_numeric(
        ranking_data[
            feature
        ],
        errors="coerce"
    )


ranking_data[
    "__TARGET__"
] = pd.to_numeric(
    ranking_data[
        "__TARGET__"
    ],
    errors="coerce"
)


ranking_data[
    "time_block"
] = pd.to_numeric(
    ranking_data[
        "time_block"
    ],
    errors="coerce"
)


if (
    ranking_data[
        FEATURES
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN in ranking features."
    )


if ranking_data[
    "__TARGET__"
].isna().any():

    raise ValueError(
        "NaN in ranking WQI target."
    )


if ranking_data[
    "time_block"
].isna().any():

    raise ValueError(
        "Invalid Stage-5 time block."
    )


ranking_data[
    "time_block"
] = (
    ranking_data[
        "time_block"
    ].astype(int)
)


# =============================================================================
# 12. VERIFY EXACT TEMPORAL BLOCK STRUCTURE
# =============================================================================

blocks = sorted(
    ranking_data[
        "time_block"
    ].unique()
)


expected_blocks = list(
    range(
        EXPECTED_FOLDS + 1
    )
)


if blocks != expected_blocks:

    raise ValueError(
        f"Expected blocks "
        f"{expected_blocks}, "
        f"found {blocks}"
    )


if len(cv_design) != EXPECTED_FOLDS:

    raise ValueError(
        f"Expected {EXPECTED_FOLDS} "
        f"Stage-5 folds, "
        f"found {len(cv_design)}."
    )


print(
    "\n"
    + "=" * 80
)

print(
    "FROZEN STAGE-5 TEMPORAL DESIGN"
)

print(
    "=" * 80
)


print(
    cv_design.to_string(
        index=False
    )
)


print(
    f"\nRanking N = "
    f"{len(ranking_data)}"
)


# =============================================================================
# 13. RECONSTRUCT THE SAME FIVE FOLDS
#
# Important:
# We reconstruct them ONLY from the frozen block assignment,
# not by recalculating dates.
# =============================================================================

temporal_folds = []


for fold_number in range(
    1,
    EXPECTED_FOLDS + 1
):

    train_idx = np.where(
        ranking_data[
            "time_block"
        ]
        <
        fold_number
    )[0]


    validation_idx = np.where(
        ranking_data[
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
            f"Empty PFI fold "
            f"{fold_number}."
        )


    # -------------------------------------------------------------------------
    # Cross-check record counts against Stage 5.
    # -------------------------------------------------------------------------

    stage5_row = (
        cv_design.loc[
            cv_design[
                "fold"
            ]
            .eq(
                fold_number
            )
        ]
    )


    if len(stage5_row) != 1:

        raise ValueError(
            f"Cannot identify Stage-5 fold "
            f"{fold_number}."
        )


    expected_train_n = int(
        stage5_row.iloc[
            0
        ][
            "train_N"
        ]
    )


    expected_val_n = int(
        stage5_row.iloc[
            0
        ][
            "validation_N"
        ]
    )


    if len(train_idx) != expected_train_n:

        raise ValueError(
            f"Fold {fold_number}: "
            f"training N mismatch."
        )


    if len(validation_idx) != expected_val_n:

        raise ValueError(
            f"Fold {fold_number}: "
            f"validation N mismatch."
        )


    temporal_folds.append(
        (
            train_idx,
            validation_idx
        )
    )


print(
    "\nStage-5 fold reproduction: PASS"
)


# =============================================================================
# 14. RUN TEMPORAL PFI
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "TEMPORAL OOF PFI"
)

print(
    "=" * 80
)


fold_performance_rows = []

fold_feature_rows = []

repeat_rows = []


# =============================================================================
# Matrix to hold one mean PFI per feature per fold.
# Shape:
#     5 x 37
# =============================================================================

fold_mean_pfi = np.zeros(
    (
        EXPECTED_FOLDS,
        N_FEATURES
    ),
    dtype=float
)


for fold_number, (
    train_idx,
    validation_idx
) in enumerate(
    temporal_folds,
    start=1
):

    print(
        f"\nFold {fold_number}/"
        f"{EXPECTED_FOLDS}"
    )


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
        .copy()
    )


    y_train = (
        train[
            "__TARGET__"
        ]
        .to_numpy(
            dtype=float
        )
    )


    X_validation = (
        validation[
            FEATURES
        ]
        .copy()
    )


    y_validation = (
        validation[
            "__TARGET__"
        ]
        .to_numpy(
            dtype=float
        )
    )


    # =========================================================================
    # Frozen family/hyperparameters; refit only on past data.
    # =========================================================================

    model = clone(
        selected_model
    )


    model.fit(
        X_train,
        y_train
    )


    baseline_prediction = (
        model.predict(
            X_validation
        )
    )


    baseline_rmse = rmse(
        y_validation,
        baseline_prediction
    )


    baseline_r2 = float(
        r2_score(
            y_validation,
            baseline_prediction
        )
    )


    baseline_mae = float(
        mean_absolute_error(
            y_validation,
            baseline_prediction
        )
    )


    fold_performance_rows.append(
        {
            "fold":
                fold_number,

            "train_N":
                len(train),

            "validation_N":
                len(validation),

            "baseline_R2":
                baseline_r2,

            "baseline_RMSE":
                baseline_rmse,

            "baseline_MAE":
                baseline_mae
        }
    )


    # =========================================================================
    # Permute one feature at a time ONLY inside validation fold.
    # =========================================================================

    for j, feature in enumerate(
        FEATURES
    ):

        deltas = []


        original_feature_values = (
            X_validation[
                feature
            ]
            .to_numpy(
                copy=True
            )
        )


        for repeat in range(
            1,
            N_REPEATS + 1
        ):

            # -----------------------------------------------------------------
            # Feature/fold/repeat-specific deterministic seed.
            # -----------------------------------------------------------------

            seed = (
                RANDOM_STATE
                +
                100000
                *
                fold_number
                +
                1000
                *
                j
                +
                repeat
            )


            rng = np.random.RandomState(
                seed
            )


            X_permuted = (
                X_validation.copy()
            )


            X_permuted[
                feature
            ] = rng.permutation(
                original_feature_values
            )


            permuted_prediction = (
                model.predict(
                    X_permuted
                )
            )


            permuted_rmse = rmse(
                y_validation,
                permuted_prediction
            )


            delta_rmse = (
                permuted_rmse
                -
                baseline_rmse
            )


            deltas.append(
                delta_rmse
            )


            repeat_rows.append(
                {
                    "fold":
                        fold_number,

                    "feature":
                        feature,

                    "indicator":
                        INDICATORS[
                            j
                        ],

                    "repeat":
                        repeat,

                    "baseline_RMSE":
                        baseline_rmse,

                    "permuted_RMSE":
                        permuted_rmse,

                    "Delta_RMSE":
                        delta_rmse
                }
            )


        deltas = np.asarray(
            deltas,
            dtype=float
        )


        mean_delta = float(
            np.mean(
                deltas
            )
        )


        fold_mean_pfi[
            fold_number - 1,
            j
        ] = mean_delta


        fold_feature_rows.append(
            {
                "fold":
                    fold_number,

                "feature":
                    feature,

                "indicator":
                    INDICATORS[
                        j
                    ],

                "baseline_RMSE":
                    baseline_rmse,

                "PFI_mean_Delta_RMSE":
                    mean_delta,

                "PFI_sd_Delta_RMSE":
                    float(
                        np.std(
                            deltas,
                            ddof=1
                        )
                    ),

                "PFI_median_Delta_RMSE":
                    float(
                        np.median(
                            deltas
                        )
                    ),

                "PFI_q25_Delta_RMSE":
                    float(
                        np.quantile(
                            deltas,
                            0.25
                        )
                    ),

                "PFI_q75_Delta_RMSE":
                    float(
                        np.quantile(
                            deltas,
                            0.75
                        )
                    ),

                "positive_repeat_frequency":
                    float(
                        np.mean(
                            deltas > 0
                        )
                    )
            }
        )


# =============================================================================
# 15. FOLD PERFORMANCE
# =============================================================================

fold_performance = pd.DataFrame(
    fold_performance_rows
)


PFI_by_fold = pd.DataFrame(
    fold_feature_rows
)


PFI_repeats = pd.DataFrame(
    repeat_rows
)


print(
    "\nBaseline fold performance:"
)


print(
    fold_performance.to_string(
        index=False
    )
)


# =============================================================================
# 16. FOLD-SPECIFIC PFI RANKS
# =============================================================================

fold_rank_matrix = np.zeros(
    (
        EXPECTED_FOLDS,
        N_FEATURES
    ),
    dtype=int
)


for fold_index in range(
    EXPECTED_FOLDS
):

    fold_rank_matrix[
        fold_index,
        :
    ] = make_unique_rank(
        FEATURES,
        fold_mean_pfi[
            fold_index,
            :
        ]
    )


# =============================================================================
# 17. PRIMARY AGGREGATE PFI
#
# Primary ranking = equal-fold mean Delta RMSE.
#
# Each future temporal validation period contributes equally,
# matching the goal of temporal stability rather than allowing
# a larger block to dominate merely because it contains more rows.
# =============================================================================

mean_delta_rmse = (
    fold_mean_pfi.mean(
        axis=0
    )
)


median_delta_rmse = (
    np.median(
        fold_mean_pfi,
        axis=0
    )
)


sd_between_folds = (
    fold_mean_pfi.std(
        axis=0,
        ddof=1
    )
)


positive_fold_frequency = (
    np.mean(
        fold_mean_pfi
        >
        0,
        axis=0
    )
)


fold_rank_mean = (
    fold_rank_matrix.mean(
        axis=0
    )
)


fold_rank_sd = (
    fold_rank_matrix.std(
        axis=0,
        ddof=1
    )
)


fold_rank_min = (
    fold_rank_matrix.min(
        axis=0
    )
)


fold_rank_max = (
    fold_rank_matrix.max(
        axis=0
    )
)


PFI_rank = make_unique_rank(
    FEATURES,
    mean_delta_rmse
)


PFI_ranking = pd.DataFrame(
    {
        "feature":
            FEATURES,

        "indicator":
            INDICATORS,

        "PFI_mean_Delta_RMSE":
            mean_delta_rmse,

        "PFI_median_Delta_RMSE":
            median_delta_rmse,

        "PFI_between_fold_SD":
            sd_between_folds,

        "positive_fold_frequency":
            positive_fold_frequency,

        "PFI_rank":
            PFI_rank,

        "fold_rank_mean":
            fold_rank_mean,

        "fold_rank_sd":
            fold_rank_sd,

        "fold_rank_min":
            fold_rank_min,

        "fold_rank_max":
            fold_rank_max
    }
)


PFI_ranking = (
    PFI_ranking
    .sort_values(
        "PFI_rank"
    )
    .reset_index(
        drop=True
    )
)


# =============================================================================
# 18. ADD EACH FOLD'S DELTA RMSE TO RANKING TABLE
# =============================================================================

for fold_number in range(
    1,
    EXPECTED_FOLDS + 1
):

    fold_map = dict(
        zip(
            FEATURES,
            fold_mean_pfi[
                fold_number - 1,
                :
            ]
        )
    )


    PFI_ranking[
        f"Fold{fold_number}_Delta_RMSE"
    ] = (
        PFI_ranking[
            "feature"
        ].map(
            fold_map
        )
    )


# =============================================================================
# 19. SHAP + PFI COMPARISON
# =============================================================================

comparison = (
    shap_ranking[
        [
            "feature",
            "indicator",
            "OOF_rank",
            "OOF_mean_abs_SHAP",
            "OOF_importance_pct",
            "fold_rank_sd"
        ]
    ]
    .rename(
        columns={
            "OOF_rank":
                "SHAP_rank",

            "fold_rank_sd":
                "SHAP_fold_rank_sd"
        }
    )
    .merge(
        PFI_ranking[
            [
                "feature",
                "PFI_rank",
                "PFI_mean_Delta_RMSE",
                "positive_fold_frequency",
                "fold_rank_sd"
            ]
        ]
        .rename(
            columns={
                "fold_rank_sd":
                    "PFI_fold_rank_sd"
            }
        ),
        on="feature",
        how="inner",
        validate="one_to_one"
    )
)


comparison[
    "SHAP_PFI_rank_difference"
] = (
    comparison[
        "SHAP_rank"
    ]
    -
    comparison[
        "PFI_rank"
    ]
)


# =============================================================================
# Spearman rank agreement
# =============================================================================

spearman_rank = (
    comparison[
        "SHAP_rank"
    ]
    .corr(
        comparison[
            "PFI_rank"
        ],
        method="spearman"
    )
)


rank_agreement = pd.DataFrame(
    [
        {
            "N_features":
                len(
                    comparison
                ),

            "Spearman_SHAP_vs_PFI_rank":
                spearman_rank
        }
    ]
)


# =============================================================================
# 20. PREPARE CONSENSUS INPUT
#
# Stage 7 will use:
#
# R_consensus =
#     (SHAP_rank + PFI_rank) / 2
#
# Tie breakers:
#     1. lower PFI rank
#     2. lower temporal instability
#     3. lower SHAP rank
#
# No panel is selected in Stage 6.
# =============================================================================

consensus_input = comparison.copy()


consensus_input[
    "Consensus_mean_rank"
] = (
    (
        consensus_input[
            "SHAP_rank"
        ]
        +
        consensus_input[
            "PFI_rank"
        ]
    )
    /
    2.0
)


consensus_input[
    "Temporal_rank_instability"
] = (
    (
        consensus_input[
            "SHAP_fold_rank_sd"
        ]
        +
        consensus_input[
            "PFI_fold_rank_sd"
        ]
    )
    /
    2.0
)


consensus_input = (
    consensus_input
    .sort_values(
        [
            "Consensus_mean_rank",
            "PFI_rank",
            "Temporal_rank_instability",
            "SHAP_rank",
            "feature"
        ],
        ascending=[
            True,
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


consensus_input[
    "Consensus_rank"
] = np.arange(
    1,
    len(
        consensus_input
    ) + 1
)


rank_col = consensus_input.pop(
    "Consensus_rank"
)


consensus_input.insert(
    0,
    "Consensus_rank",
    rank_col
)


# =============================================================================
# 21. METHODS CONFIG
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
                "PFI ranking window",

            "value":
                (
                    "Exactly frozen Stage-5 "
                    "2021-2023 valid-date window"
                )
        },

        {
            "item":
                "Temporal folds",

            "value":
                (
                    "Exactly Stage-5 5-fold "
                    "expanding-date assignment"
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
                "Frozen from Stage 4"
        },

        {
            "item":
                "Permutation repeats",

            "value":
                N_REPEATS
        },

        {
            "item":
                "Permutation location",

            "value":
                (
                    "Within each future "
                    "validation fold only"
                )
        },

        {
            "item":
                "Primary importance",

            "value":
                (
                    "Equal-fold mean "
                    "Delta RMSE"
                )
        },

        {
            "item":
                "Delta RMSE",

            "value":
                (
                    "RMSE after permutation "
                    "- baseline RMSE"
                )
        },

        {
            "item":
                "2024",

            "value":
                (
                    "Excluded from ranking; "
                    "used previously for "
                    "model-family selection"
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
                "Consensus preparation",

            "value":
                (
                    "(SHAP rank + PFI rank)/2; "
                    "actual minimum-panel "
                    "selection deferred to Stage 7"
                )
        },

        {
            "item":
                "Interpretation",

            "value":
                (
                    "WQI reconstruction "
                    "importance, not causal "
                    "or regulatory importance"
                )
        }
    ]
)


# =============================================================================
# 22. CONSOLE RESULTS
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "PRIMARY TEMPORAL PFI RANKING"
)

print(
    "=" * 80
)


print(
    PFI_ranking[
        [
            "PFI_rank",
            "indicator",
            "PFI_mean_Delta_RMSE",
            "PFI_median_Delta_RMSE",
            "PFI_between_fold_SD",
            "positive_fold_frequency",
            "fold_rank_mean",
            "fold_rank_sd"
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
    "SHAP-PFI RANK AGREEMENT"
)

print(
    "=" * 80
)


print(
    f"Spearman rho = "
    f"{spearman_rank:.6f}"
)


print(
    "\n"
    + "=" * 80
)

print(
    "CONSENSUS RANKING INPUT FOR STAGE 7"
)

print(
    "=" * 80
)


print(
    consensus_input[
        [
            "Consensus_rank",
            "indicator",
            "SHAP_rank",
            "PFI_rank",
            "Consensus_mean_rank",
            "Temporal_rank_instability",
            "PFI_mean_Delta_RMSE",
            "positive_fold_frequency"
        ]
    ]
    .to_string(
        index=False
    )
)


# =============================================================================
# 23. WRITE OUTPUT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE GW PFI RESULTS"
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


    cv_assignment.to_excel(
        writer,
        sheet_name="Temporal_CV_assignment",
        index=False
    )


    fold_performance.to_excel(
        writer,
        sheet_name="Fold_performance",
        index=False
    )


    PFI_ranking.to_excel(
        writer,
        sheet_name="PFI_ranking",
        index=False
    )


    PFI_by_fold.to_excel(
        writer,
        sheet_name="PFI_by_fold",
        index=False
    )


    PFI_repeats.to_excel(
        writer,
        sheet_name="PFI_repeats",
        index=False
    )


    comparison.to_excel(
        writer,
        sheet_name="SHAP_PFI_comparison",
        index=False
    )


    rank_agreement.to_excel(
        writer,
        sheet_name="Rank_agreement",
        index=False
    )


    consensus_input.to_excel(
        writer,
        sheet_name="Consensus_input",
        index=False
    )


    Methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 24. CSV EXPORT
# =============================================================================

PFI_ranking.to_csv(
    OUTPUT_DIR
    / "GW_06_PFI_ranking.csv",
    index=False,
    encoding="utf-8-sig"
)


consensus_input.to_csv(
    OUTPUT_DIR
    / "GW_06_consensus_input.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 25. FINAL REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "GW STAGE 6 COMPLETED"
)

print(
    "=" * 80
)


print(
    f"\nPFI repeats per feature/fold = "
    f"{N_REPEATS}"
)


print(
    f"Temporal folds = "
    f"{EXPECTED_FOLDS}"
)


print(
    f"Ranking records = "
    f"{len(ranking_data)}"
)


print(
    f"SHAP-PFI Spearman = "
    f"{spearman_rank:.6f}"
)


print(
    "\nMain output:"
)


print(
    OUTPUT_FILE
)
