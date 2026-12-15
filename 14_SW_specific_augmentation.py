# -*- coding: utf-8 -*-

"""
14_SW_specific_augmentation.py
===============================================================================

Stage 14: SW-specific augmentation

Frozen Shared Core:
    C* = {氨氮-N, 氯化物, pH, 硫酸盐}

Goal:
    Keep C* fixed.
    Add remaining SW indicators by forward selection until the integrated
    panel reaches the one-SE-equivalent performance region of the
    independently frozen SW minimum panel P_SW_min.

IMPORTANT
---------
1. C* never changes.
2. P_SW_min remains the frozen Stage-7 13-indicator panel.
3. P_SW_min is NOT re-selected.
4. Candidate additions are ALL remaining SW eligible q indicators,
   not only indicators in P_SW_min.
5. Same Stage-11 SW record-level CV assignment is reused exactly.
6. 2025 is never loaded.
7. Primary augmentation criterion is RMSE.

Target:
    RMSE(P_SW_int)
        <=
    mean_RMSE(P_SW_min) + SE_RMSE(P_SW_min)

where all quantities above are evaluated in the SAME Stage-11
SW temporal evaluation engine.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)


warnings.filterwarnings(
    "ignore",
    category=UserWarning
)


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


SHARED_DIR = (
    BASE_DIR
    / "Shared_core"
)


STAGE9_FILE = (
    SHARED_DIR
    / "SW_GW_09_Shared_Core_candidate_pool.xlsx"
)


STAGE11_FILE = (
    SHARED_DIR
    / "SW_GW_11_12_minimax_forward_selection.xlsx"
)


STAGE13_FILE = (
    SHARED_DIR
    / "SW_GW_13_information_coverage.xlsx"
)


SW_WQI_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "SW_02_reference_WQI_primary.xlsx"
)


SW_STAGE7_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "Minimum_panel"
    / "SW_07_minimum_panel_STRICT_TEMPORAL.xlsx"
)


SW_MODEL_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "ML"
    / "models"
    / "SELECTED_SW_ML_MODEL.joblib"
)


OUTPUT_FILE = (
    SHARED_DIR
    / "SW_14_specific_augmentation.xlsx"
)


# =============================================================================
# 2. CONFIG
# =============================================================================

TARGET_COLUMN = "WQI"

EXPECTED_N = 1700

EXPECTED_FOLDS = 5

EXPECTED_CORE_K = 4

EXPECTED_PMIN_K = 13

TOL = 1e-8


EXPECTED_CORE_SET = {
    "氨氮-N",
    "氯化物",
    "pH",
    "硫酸盐"
}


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


def evaluate_panel(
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

        train = data.iloc[
            train_idx
        ]


        validation = data.iloc[
            validation_idx
        ]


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
                        train_idx
                    ),

                "validation_N":
                    len(
                        validation_idx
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

        "sd_R2":
            float(
                fold_df[
                    "R2"
                ].std(
                    ddof=1
                )
            ),

        "SE_R2":
            float(
                fold_df[
                    "R2"
                ].std(
                    ddof=1
                )
                /
                np.sqrt(
                    len(
                        fold_df
                    )
                )
            ),

        "mean_RMSE":
            float(
                fold_df[
                    "RMSE"
                ].mean()
            ),

        "sd_RMSE":
            float(
                fold_df[
                    "RMSE"
                ].std(
                    ddof=1
                )
            ),

        "SE_RMSE":
            float(
                fold_df[
                    "RMSE"
                ].std(
                    ddof=1
                )
                /
                np.sqrt(
                    len(
                        fold_df
                    )
                )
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


def feature_to_indicator(
    feature
):

    text = str(
        feature
    )

    if text.startswith(
        "q_"
    ):

        return text[
            2:
        ]

    return text


# =============================================================================
# 4. FILE QC
# =============================================================================

for file in [
    STAGE9_FILE,
    STAGE11_FILE,
    STAGE13_FILE,
    SW_WQI_FILE,
    SW_STAGE7_FILE,
    SW_MODEL_FILE
]:

    if not file.exists():

        raise FileNotFoundError(
            f"Required file missing:\n"
            f"{file}"
        )


# =============================================================================
# 5. LOAD FROZEN CORE
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "LOAD FROZEN SHARED CORE C*"
)

print(
    "=" * 92
)


core = pd.read_excel(
    STAGE11_FILE,
    sheet_name="Shared_Core_Cstar"
)


CORE_LIST = (
    core[
        "canonical_indicator"
    ]
    .astype(str)
    .str.strip()
    .tolist()
)


CORE_SET = set(
    CORE_LIST
)


if CORE_SET != EXPECTED_CORE_SET:

    raise ValueError(
        f"Frozen Core mismatch.\n"
        f"Expected={EXPECTED_CORE_SET}\n"
        f"Observed={CORE_SET}"
    )


if len(
    CORE_LIST
) != EXPECTED_CORE_K:

    raise ValueError(
        f"Expected Core k=4, "
        f"found {len(CORE_LIST)}."
    )


print(
    f"Frozen C* k = "
    f"{len(CORE_LIST)}"
)


for i, x in enumerate(
    CORE_LIST,
    start=1
):

    print(
        f"{i:2d}. {x}"
    )


# =============================================================================
# 6. LOAD STAGE-9 CANONICAL -> SW INDICATOR MAP
# =============================================================================

common_pool = pd.read_excel(
    STAGE9_FILE,
    sheet_name="Shared_Core_candidates"
)


SW_CANONICAL_MAP = {
    str(
        row[
            "canonical_indicator"
        ]
    ).strip():
        str(
            row[
                "SW_indicator"
            ]
        ).strip()

    for _, row in common_pool.iterrows()
}


CORE_FEATURES = []


for canonical in CORE_LIST:

    if canonical not in SW_CANONICAL_MAP:

        raise KeyError(
            f"Core indicator missing from "
            f"Stage-9 mapping: {canonical}"
        )


    CORE_FEATURES.append(
        "q_"
        +
        SW_CANONICAL_MAP[
            canonical
        ]
    )


# =============================================================================
# 7. LOAD SW Q + WQI DEVELOPMENT
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "LOAD SW DEVELOPMENT AND FROZEN STAGE-11 CV ASSIGNMENT"
)

print(
    "=" * 92
)


wqi = pd.read_excel(
    SW_WQI_FILE,
    sheet_name="WQI_dev"
)


q = pd.read_excel(
    SW_WQI_FILE,
    sheet_name="Q_dev"
)


assignment = pd.read_excel(
    STAGE11_FILE,
    sheet_name="SW_Core_CV_assignment"
)


if TARGET_COLUMN not in wqi.columns:

    raise KeyError(
        "Frozen Reference WQI column "
        "'WQI' not found."
    )


if len(
    assignment
) != EXPECTED_N:

    raise ValueError(
        f"Expected Stage-11 SW assignment "
        f"N={EXPECTED_N}, "
        f"found {len(assignment)}."
    )


# =============================================================================
# 8. LOAD FROZEN SW MODEL
# =============================================================================

model_template = joblib.load(
    SW_MODEL_FILE
)


if hasattr(
    model_template,
    "feature_names_in_"
):

    FULL_FEATURES = list(
        model_template.feature_names_in_
    )

else:

    FULL_FEATURES = [
        col
        for col in q.columns
        if str(
            col
        ).startswith(
            "q_"
        )
    ]


if len(
    FULL_FEATURES
) != 24:

    raise ValueError(
        f"Expected SW Full panel k=24, "
        f"found {len(FULL_FEATURES)}."
    )


for feature in CORE_FEATURES:

    if feature not in FULL_FEATURES:

        raise KeyError(
            f"Core SW feature not found: "
            f"{feature}"
        )


# =============================================================================
# 9. BUILD EXACT STAGE-11 DATASET
# =============================================================================

data = (
    assignment[
        [
            "record_id",
            "time_block"
        ]
    ]
    .merge(
        q[
            [
                "record_id"
            ]
            +
            FULL_FEATURES
        ],
        on="record_id",
        how="left",
        validate="one_to_one"
    )
    .merge(
        wqi[
            [
                "record_id",
                TARGET_COLUMN
            ]
        ],
        on="record_id",
        how="left",
        validate="one_to_one"
    )
    .rename(
        columns={
            TARGET_COLUMN:
                "__TARGET__"
        }
    )
)


if len(
    data
) != EXPECTED_N:

    raise ValueError(
        "SW Stage-11 dataset merge "
        "did not retain all 1700 records."
    )


data[
    "time_block"
] = pd.to_numeric(
    data[
        "time_block"
    ],
    errors="raise"
).astype(int)


for feature in FULL_FEATURES:

    data[
        feature
    ] = pd.to_numeric(
        data[
            feature
        ],
        errors="coerce"
    )


if (
    data[
        FULL_FEATURES
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN remains in SW q features."
    )


data[
    "__TARGET__"
] = pd.to_numeric(
    data[
        "__TARGET__"
    ],
    errors="raise"
)


# =============================================================================
# 10. REBUILD EXACT FOLDS FROM SAVED TIME_BLOCK
# =============================================================================

folds = []

fold_design_rows = []


for fold in range(
    1,
    EXPECTED_FOLDS + 1
):

    train_idx = np.where(
        data[
            "time_block"
        ]
        <
        fold
    )[0]


    validation_idx = np.where(
        data[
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
            f"SW fold {fold} empty."
        )


    folds.append(
        (
            train_idx,
            validation_idx
        )
    )


    fold_design_rows.append(
        {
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
    )


fold_design = pd.DataFrame(
    fold_design_rows
)


print(
    fold_design.to_string(
        index=False
    )
)


# =============================================================================
# 11. LOAD FROZEN P_SW_min
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "LOAD FROZEN P_SW_min"
)

print(
    "=" * 92
)


pmin = pd.read_excel(
    SW_STAGE7_FILE,
    sheet_name="Selected_panel"
)


if "feature" not in pmin.columns:

    raise KeyError(
        "SW Selected_panel missing "
        "'feature' column."
    )


PMIN_FEATURES = (
    pmin[
        "feature"
    ]
    .astype(str)
    .str.strip()
    .tolist()
)


if len(
    PMIN_FEATURES
) != EXPECTED_PMIN_K:

    raise ValueError(
        f"Expected P_SW_min k=13, "
        f"found {len(PMIN_FEATURES)}."
    )


for feature in PMIN_FEATURES:

    if feature not in FULL_FEATURES:

        raise KeyError(
            f"P_SW_min feature missing "
            f"from Full panel: {feature}"
        )


print(
    f"Frozen P_SW_min k = "
    f"{len(PMIN_FEATURES)}"
)


for i, feature in enumerate(
    PMIN_FEATURES,
    start=1
):

    print(
        f"{i:2d}. "
        f"{feature_to_indicator(feature)}"
    )


# =============================================================================
# 12. SAME-ENGINE REFERENCE PERFORMANCE
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "SAME-ENGINE REFERENCE PERFORMANCE"
)

print(
    "=" * 92
)


full_fold, full_summary = evaluate_panel(
    data,
    folds,
    model_template,
    FULL_FEATURES
)


core_fold, core_summary = evaluate_panel(
    data,
    folds,
    model_template,
    CORE_FEATURES
)


pmin_fold, pmin_summary = evaluate_panel(
    data,
    folds,
    model_template,
    PMIN_FEATURES
)


print(
    "\nFull-24:"
)

print(
    f"  R2   = "
    f"{full_summary['mean_R2']:.6f}"
)

print(
    f"  RMSE = "
    f"{full_summary['mean_RMSE']:.6f}"
)

print(
    f"  MAE  = "
    f"{full_summary['mean_MAE']:.6f}"
)


print(
    "\nFrozen Core-4:"
)

print(
    f"  R2   = "
    f"{core_summary['mean_R2']:.6f}"
)

print(
    f"  RMSE = "
    f"{core_summary['mean_RMSE']:.6f}"
)

print(
    f"  MAE  = "
    f"{core_summary['mean_MAE']:.6f}"
)


print(
    "\nFrozen P_SW_min-13:"
)

print(
    f"  R2      = "
    f"{pmin_summary['mean_R2']:.6f}"
)

print(
    f"  RMSE    = "
    f"{pmin_summary['mean_RMSE']:.6f}"
)

print(
    f"  SE_RMSE = "
    f"{pmin_summary['SE_RMSE']:.6f}"
)

print(
    f"  MAE     = "
    f"{pmin_summary['mean_MAE']:.6f}"
)


# =============================================================================
# 13. HARD QC — CORE MUST REPRODUCE STAGE 11
# =============================================================================

stage11_core = pd.read_excel(
    STAGE11_FILE,
    sheet_name="Core_performance"
)


stage11_sw_core = (
    stage11_core.loc[
        stage11_core[
            "water_type"
        ].eq(
            "SW"
        )
    ]
    .iloc[
        0
    ]
)


if abs(
    core_summary[
        "mean_RMSE"
    ]
    -
    float(
        stage11_sw_core[
            "mean_RMSE"
        ]
    )
) > TOL:

    raise ValueError(
        "Stage-14 Core RMSE does not "
        "reproduce frozen Stage-11 Core."
    )


print(
    "\nStage-11 Core reproduction: PASS"
)


# =============================================================================
# 14. DEFINE AUGMENTATION TARGET
#
# Lower-is-better one-SE-equivalent region around frozen P_SW_min.
# =============================================================================

RMSE_TARGET = (
    pmin_summary[
        "mean_RMSE"
    ]
    +
    pmin_summary[
        "SE_RMSE"
    ]
)


# Auxiliary descriptive R2 target
R2_TARGET_AUX = (
    pmin_summary[
        "mean_R2"
    ]
    -
    pmin_summary[
        "SE_R2"
    ]
)


print(
    "\n"
    + "=" * 92
)

print(
    "SW AUGMENTATION TARGET"
)

print(
    "=" * 92
)


print(
    f"P_SW_min mean RMSE = "
    f"{pmin_summary['mean_RMSE']:.6f}"
)


print(
    f"P_SW_min SE(RMSE)  = "
    f"{pmin_summary['SE_RMSE']:.6f}"
)


print(
    f"PRIMARY RMSE target = "
    f"{RMSE_TARGET:.6f}"
)


print(
    f"Auxiliary R2 target = "
    f"{R2_TARGET_AUX:.6f}"
)


# =============================================================================
# 15. ALL POSSIBLE SW ADDITIONS
#
# IMPORTANT:
# ALL remaining SW eligible features are candidates.
# =============================================================================

remaining = [
    feature
    for feature in FULL_FEATURES
    if feature not in CORE_FEATURES
]


print(
    "\nCandidate additions = "
    f"{len(remaining)}"
)


for i, feature in enumerate(
    remaining,
    start=1
):

    print(
        f"{i:2d}. "
        f"{feature_to_indicator(feature)}"
    )


# =============================================================================
# 16. CHECK WHETHER CORE ALREADY PASSES TARGET
# =============================================================================

selected_additions = []

all_candidate_rows = []

forward_rows = []

winning_fold_rows = []


if (
    core_summary[
        "mean_RMSE"
    ]
    <=
    RMSE_TARGET
):

    print(
        "\nCore already lies inside "
        "P_SW_min one-SE-equivalent region."
    )


else:

    # =========================================================================
    # Forward augmentation
    # =========================================================================

    print(
        "\n"
        + "=" * 92
    )

    print(
        "SW-SPECIFIC FORWARD AUGMENTATION"
    )

    print(
        "=" * 92
    )


    for step in range(
        1,
        len(
            remaining
        )
        +
        1
    ):

        print(
            "\n"
            + "-"
            * 92
        )

        print(
            f"AUGMENTATION STEP {step}"
        )

        print(
            "-"
            * 92
        )


        step_rows = []


        for candidate in remaining:

            current_features = (
                CORE_FEATURES
                +
                selected_additions
                +
                [
                    candidate
                ]
            )


            fold_df, summary = evaluate_panel(
                data,
                folds,
                model_template,
                current_features
            )


            row = {

                "step":
                    step,

                "candidate_feature":
                    candidate,

                "candidate_indicator":
                    feature_to_indicator(
                        candidate
                    ),

                "integrated_k":
                    len(
                        current_features
                    ),

                "N_additions":
                    len(
                        selected_additions
                    )
                    +
                    1,

                "mean_R2":
                    summary[
                        "mean_R2"
                    ],

                "SE_R2":
                    summary[
                        "SE_R2"
                    ],

                "mean_RMSE":
                    summary[
                        "mean_RMSE"
                    ],

                "SE_RMSE":
                    summary[
                        "SE_RMSE"
                    ],

                "mean_MAE":
                    summary[
                        "mean_MAE"
                    ],

                "RMSE_ratio_vs_Full":
                    (
                        summary[
                            "mean_RMSE"
                        ]
                        /
                        full_summary[
                            "mean_RMSE"
                        ]
                    ),

                "RMSE_ratio_vs_Pmin":
                    (
                        summary[
                            "mean_RMSE"
                        ]
                        /
                        pmin_summary[
                            "mean_RMSE"
                        ]
                    ),

                "passes_primary_target":
                    (
                        summary[
                            "mean_RMSE"
                        ]
                        <=
                        RMSE_TARGET
                    ),

                "passes_aux_R2_target":
                    (
                        summary[
                            "mean_R2"
                        ]
                        >=
                        R2_TARGET_AUX
                    )
            }


            step_rows.append(
                row
            )


            all_candidate_rows.append(
                row.copy()
            )


            print(
                f"{feature_to_indicator(candidate):<18}"
                f" RMSE="
                f"{summary['mean_RMSE']:.6f}"
                f"  R2="
                f"{summary['mean_R2']:.6f}"
            )


        step_df = pd.DataFrame(
            step_rows
        )


        # =====================================================================
        # Primary selection:
        #
        # 1. lowest mean RMSE
        # 2. lowest RMSE SE
        # 3. highest R2
        # 4. deterministic feature name
        # =====================================================================

        step_df = (
            step_df
            .sort_values(
                [
                    "mean_RMSE",
                    "SE_RMSE",
                    "mean_R2",
                    "candidate_feature"
                ],
                ascending=[
                    True,
                    True,
                    False,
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


        chosen = str(
            winner[
                "candidate_feature"
            ]
        )


        selected_additions.append(
            chosen
        )


        remaining.remove(
            chosen
        )


        forward_rows.append(
            winner.to_dict()
        )


        current_features = (
            CORE_FEATURES
            +
            selected_additions
        )


        winner_fold, winner_summary = (
            evaluate_panel(
                data,
                folds,
                model_template,
                current_features
            )
        )


        for _, fold_row in (
            winner_fold.iterrows()
        ):

            winning_fold_rows.append(
                {
                    "step":
                        step,

                    "integrated_k":
                        len(
                            current_features
                        ),

                    "fold":
                        int(
                            fold_row[
                                "fold"
                            ]
                        ),

                    "R2":
                        fold_row[
                            "R2"
                        ],

                    "RMSE":
                        fold_row[
                            "RMSE"
                        ],

                    "MAE":
                        fold_row[
                            "MAE"
                        ]
                }
            )


        print(
            f"\nSELECTED ADDITION: "
            f"{feature_to_indicator(chosen)}"
        )


        print(
            f"Current integrated k = "
            f"{len(current_features)}"
        )


        print(
            f"Current RMSE = "
            f"{winner_summary['mean_RMSE']:.6f}"
        )


        print(
            f"Target RMSE  = "
            f"{RMSE_TARGET:.6f}"
        )


        if (
            winner_summary[
                "mean_RMSE"
            ]
            <=
            RMSE_TARGET
        ):

            print(
                "\nPRIMARY TARGET REACHED."
            )

            break


# =============================================================================
# 17. FINAL INTEGRATED PANEL
# =============================================================================

P_SW_INT_FEATURES = (
    CORE_FEATURES
    +
    selected_additions
)


final_fold, final_summary = evaluate_panel(
    data,
    folds,
    model_template,
    P_SW_INT_FEATURES
)


TARGET_REACHED = (
    final_summary[
        "mean_RMSE"
    ]
    <=
    RMSE_TARGET
)


if not TARGET_REACHED:

    raise ValueError(
        "All remaining SW features were "
        "exhausted before augmentation "
        "target was reached."
    )


A_SW = [
    feature_to_indicator(
        feature
    )
    for feature in selected_additions
]


P_SW_INT = [
    feature_to_indicator(
        feature
    )
    for feature in P_SW_INT_FEATURES
]


# =============================================================================
# 18. OUTPUT TABLES
# =============================================================================

forward_path = pd.DataFrame(
    forward_rows
)


forward_by_fold = pd.DataFrame(
    winning_fold_rows
)


reference_performance = pd.DataFrame(
    [
        {
            "panel":
                "Full_24",

            "k":
                len(
                    FULL_FEATURES
                ),

            "mean_R2":
                full_summary[
                    "mean_R2"
                ],

            "mean_RMSE":
                full_summary[
                    "mean_RMSE"
                ],

            "SE_RMSE":
                full_summary[
                    "SE_RMSE"
                ],

            "mean_MAE":
                full_summary[
                    "mean_MAE"
                ]
        },

        {
            "panel":
                "Frozen_Core_Cstar",

            "k":
                len(
                    CORE_FEATURES
                ),

            "mean_R2":
                core_summary[
                    "mean_R2"
                ],

            "mean_RMSE":
                core_summary[
                    "mean_RMSE"
                ],

            "SE_RMSE":
                core_summary[
                    "SE_RMSE"
                ],

            "mean_MAE":
                core_summary[
                    "mean_MAE"
                ]
        },

        {
            "panel":
                "Frozen_P_SW_min",

            "k":
                len(
                    PMIN_FEATURES
                ),

            "mean_R2":
                pmin_summary[
                    "mean_R2"
                ],

            "mean_RMSE":
                pmin_summary[
                    "mean_RMSE"
                ],

            "SE_RMSE":
                pmin_summary[
                    "SE_RMSE"
                ],

            "mean_MAE":
                pmin_summary[
                    "mean_MAE"
                ]
        },

        {
            "panel":
                "P_SW_int",

            "k":
                len(
                    P_SW_INT_FEATURES
                ),

            "mean_R2":
                final_summary[
                    "mean_R2"
                ],

            "mean_RMSE":
                final_summary[
                    "mean_RMSE"
                ],

            "SE_RMSE":
                final_summary[
                    "SE_RMSE"
                ],

            "mean_MAE":
                final_summary[
                    "mean_MAE"
                ]
        }
    ]
)


augmentation_set = pd.DataFrame(
    {
        "augmentation_order":
            np.arange(
                1,
                len(
                    A_SW
                )
                +
                1
            ),

        "indicator":
            A_SW,

        "feature":
            selected_additions
    }
)


integrated_panel = pd.DataFrame(
    {
        "panel_order":
            np.arange(
                1,
                len(
                    P_SW_INT
                )
                +
                1
            ),

        "indicator":
            P_SW_INT,

        "feature":
            P_SW_INT_FEATURES,

        "panel_role":
            (
                [
                    "Shared Core"
                ]
                *
                len(
                    CORE_FEATURES
                )
                +
                [
                    "SW-specific augmentation"
                ]
                *
                len(
                    selected_additions
                )
            )
    }
)


target_table = pd.DataFrame(
    [
        {
            "P_SW_min_mean_RMSE":
                pmin_summary[
                    "mean_RMSE"
                ],

            "P_SW_min_SE_RMSE":
                pmin_summary[
                    "SE_RMSE"
                ],

            "RMSE_target":
                RMSE_TARGET,

            "P_SW_min_mean_R2":
                pmin_summary[
                    "mean_R2"
                ],

            "P_SW_min_SE_R2":
                pmin_summary[
                    "SE_R2"
                ],

            "Aux_R2_target":
                R2_TARGET_AUX,

            "P_SW_int_RMSE":
                final_summary[
                    "mean_RMSE"
                ],

            "P_SW_int_R2":
                final_summary[
                    "mean_R2"
                ],

            "Target_reached":
                TARGET_REACHED,

            "Core_k":
                len(
                    CORE_FEATURES
                ),

            "N_SW_additions":
                len(
                    selected_additions
                ),

            "P_SW_int_k":
                len(
                    P_SW_INT_FEATURES
                )
        }
    ]
)


methods = pd.DataFrame(
    [
        {
            "item":
                "Frozen C*",

            "value":
                "氨氮-N | 氯化物 | pH | 硫酸盐"
        },

        {
            "item":
                "C* modification",

            "value":
                "Not allowed"
        },

        {
            "item":
                "SW optimization data",

            "value":
                (
                    "Exact Stage-11 "
                    "SW_Core_CV_assignment"
                )
        },

        {
            "item":
                "SW development N",

            "value":
                EXPECTED_N
        },

        {
            "item":
                "Candidate augmentation universe",

            "value":
                (
                    "All SW Full-panel features "
                    "excluding frozen C*"
                )
        },

        {
            "item":
                "P_SW_min",

            "value":
                (
                    "Frozen Stage-7 "
                    "13-indicator panel"
                )
        },

        {
            "item":
                "P_SW_min re-selected",

            "value":
                "No"
        },

        {
            "item":
                "Primary augmentation metric",

            "value":
                "mean temporal-CV RMSE"
        },

        {
            "item":
                "Stopping rule",

            "value":
                (
                    "P_SW_int RMSE <= "
                    "P_SW_min mean RMSE + "
                    "SE_RMSE(P_SW_min)"
                )
        },

        {
            "item":
                "Forward tie-breaking",

            "value":
                (
                    "lowest RMSE; "
                    "lowest SE_RMSE; "
                    "highest R2; "
                    "feature name"
                )
        },

        {
            "item":
                "2025",

            "value":
                "Never loaded"
        }
    ]
)


# =============================================================================
# 19. CONSOLE REPORT
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "STAGE-14 SW AUGMENTATION RESULT"
)

print(
    "=" * 92
)


print(
    f"\nFrozen Core k = "
    f"{len(CORE_FEATURES)}"
)


print(
    f"Number of SW additions = "
    f"{len(A_SW)}"
)


print(
    "\nA_SW:"
)


for i, indicator in enumerate(
    A_SW,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


print(
    "\nP_SW_int:"
)


for i, indicator in enumerate(
    P_SW_INT,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


print(
    "\nPerformance comparison:"
)


print(
    reference_performance.to_string(
        index=False
    )
)


print(
    "\nTarget:"
)


print(
    target_table.to_string(
        index=False
    )
)


# =============================================================================
# 20. WRITE OUTPUT
# =============================================================================

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    reference_performance.to_excel(
        writer,
        sheet_name="Reference_performance",
        index=False
    )


    target_table.to_excel(
        writer,
        sheet_name="Augmentation_target",
        index=False
    )


    pd.DataFrame(
        all_candidate_rows
    ).to_excel(
        writer,
        sheet_name="All_candidate_steps",
        index=False
    )


    forward_path.to_excel(
        writer,
        sheet_name="Forward_path",
        index=False
    )


    forward_by_fold.to_excel(
        writer,
        sheet_name="Forward_by_fold",
        index=False
    )


    augmentation_set.to_excel(
        writer,
        sheet_name="A_SW",
        index=False
    )


    integrated_panel.to_excel(
        writer,
        sheet_name="P_SW_int",
        index=False
    )


    full_fold.to_excel(
        writer,
        sheet_name="Full_by_fold",
        index=False
    )


    core_fold.to_excel(
        writer,
        sheet_name="Core_by_fold",
        index=False
    )


    pmin_fold.to_excel(
        writer,
        sheet_name="Pmin_by_fold",
        index=False
    )


    final_fold.to_excel(
        writer,
        sheet_name="Pint_by_fold",
        index=False
    )


    fold_design.to_excel(
        writer,
        sheet_name="Temporal_design",
        index=False
    )


    methods.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 21. FINAL
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "STAGE 14 COMPLETED"
)

print(
    "=" * 92
)


print(
    f"\nOutput:\n{OUTPUT_FILE}"
)
