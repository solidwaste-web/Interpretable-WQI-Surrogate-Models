# -*- coding: utf-8 -*-

"""
15_GW_specific_augmentation.py
===============================================================================

Stage 15: GW-specific augmentation

Frozen Shared Core:
    C* = {氨氮-N, 氯化物, pH, 硫酸盐}

Goal:
    Keep C* fixed.
    Add remaining GW indicators by forward selection until the integrated
    panel reaches the one-SE-equivalent performance region of the
    independently frozen GW minimum panel P_GW_min.

IMPORTANT
---------
1. C* never changes.
2. P_GW_min remains the frozen Stage-7 12-indicator panel.
3. P_GW_min is NOT re-selected.
4. Candidate additions are ALL remaining GW eligible q indicators,
   not only indicators in P_GW_min.
5. Exact Stage-11 GW record-level CV assignment is reused.
6. Ranking/augmentation window remains the frozen 2021-2023 valid-date
   GW design, N=901.
7. 2024 and 2025 are not used for augmentation selection.
8. Primary augmentation criterion is RMSE.

Stopping rule
-------------

    RMSE(P_GW_int)
        <=
    mean_RMSE(P_GW_min) + SE_RMSE(P_GW_min)

All quantities are evaluated using the SAME Stage-11 GW temporal
evaluation engine.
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


GW_WQI_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_02_reference_WQI_primary.xlsx"
)


GW_STAGE7_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "Minimum_panel"
    / "GW_07_minimum_panel_STRICT_TEMPORAL.xlsx"
)


GW_MODEL_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "ML"
    / "models"
    / "SELECTED_GW_ML_MODEL.joblib"
)


OUTPUT_FILE = (
    SHARED_DIR
    / "GW_15_specific_augmentation.xlsx"
)


# =============================================================================
# 2. CONFIG
# =============================================================================

TARGET_COLUMN = "WQI"

EXPECTED_N = 901

EXPECTED_FOLDS = 5

EXPECTED_CORE_K = 4

EXPECTED_PMIN_K = 12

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


    n_folds = len(
        fold_df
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
                    n_folds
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
                    n_folds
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
    GW_WQI_FILE,
    GW_STAGE7_FILE,
    GW_MODEL_FILE
]:

    if not file.exists():

        raise FileNotFoundError(
            f"Required file missing:\n"
            f"{file}"
        )


# =============================================================================
# 5. LOAD FROZEN SHARED CORE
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


if "canonical_indicator" not in core.columns:

    raise KeyError(
        "Shared_Core_Cstar missing "
        "'canonical_indicator'."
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


for i, indicator in enumerate(
    CORE_LIST,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


# =============================================================================
# 6. LOAD STAGE-9 CANONICAL -> GW INDICATOR MAP
# =============================================================================

common_pool = pd.read_excel(
    STAGE9_FILE,
    sheet_name="Shared_Core_candidates"
)


for col in [
    "canonical_indicator",
    "GW_indicator"
]:

    if col not in common_pool.columns:

        raise KeyError(
            f"Stage-9 common pool "
            f"missing '{col}'."
        )


GW_CANONICAL_MAP = {

    str(
        row[
            "canonical_indicator"
        ]
    ).strip():
        str(
            row[
                "GW_indicator"
            ]
        ).strip()

    for _, row in common_pool.iterrows()
}


CORE_FEATURES = []


for canonical in CORE_LIST:

    if canonical not in GW_CANONICAL_MAP:

        raise KeyError(
            f"Core indicator missing from "
            f"GW Stage-9 mapping: "
            f"{canonical}"
        )


    CORE_FEATURES.append(
        "q_"
        +
        GW_CANONICAL_MAP[
            canonical
        ]
    )


print(
    "\nGW feature representation of C*:"
)


for feature in CORE_FEATURES:

    print(
        f"  {feature}"
    )


# =============================================================================
# 7. LOAD GW DEVELOPMENT Q + WQI
#
# Only WQI_dev / Q_dev are loaded.
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "LOAD GW DEVELOPMENT AND FROZEN STAGE-11 CV ASSIGNMENT"
)

print(
    "=" * 92
)


wqi = pd.read_excel(
    GW_WQI_FILE,
    sheet_name="WQI_dev"
)


q = pd.read_excel(
    GW_WQI_FILE,
    sheet_name="Q_dev"
)


assignment = pd.read_excel(
    STAGE11_FILE,
    sheet_name="GW_Core_CV_assignment"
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
        f"Expected Stage-11 GW assignment "
        f"N={EXPECTED_N}, "
        f"found {len(assignment)}."
    )


# =============================================================================
# 8. LOAD FROZEN GW MODEL
# =============================================================================

model_template = joblib.load(
    GW_MODEL_FILE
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
) != 37:

    raise ValueError(
        f"Expected GW Full panel k=37, "
        f"found {len(FULL_FEATURES)}."
    )


for feature in CORE_FEATURES:

    if feature not in FULL_FEATURES:

        raise KeyError(
            f"Core GW feature not found "
            f"in Full panel: {feature}"
        )


# =============================================================================
# 9. BUILD EXACT STAGE-11 GW DATASET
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
        "GW Stage-11 dataset merge "
        "did not retain all 901 records."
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
        "NaN remains in GW q features."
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
# 10. REBUILD EXACT GW FOLDS FROM FROZEN TIME_BLOCK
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
            f"GW fold {fold} empty."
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
    "\nGW frozen temporal design:"
)


print(
    fold_design.to_string(
        index=False
    )
)


# =============================================================================
# 11. LOAD FROZEN P_GW_min
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "LOAD FROZEN P_GW_min"
)

print(
    "=" * 92
)






# =============================================================================
# 11. LOAD FROZEN P_GW_min
#
# GW Stage-7 workbook may use a different sheet name from SW.
# Auto-detect the frozen minimum-panel sheet.
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "LOAD FROZEN P_GW_min"
)

print(
    "=" * 92
)


gw_stage7_sheets = pd.ExcelFile(
    GW_STAGE7_FILE
).sheet_names


print(
    "\nAvailable GW Stage-7 sheets:"
)

for i, sheet in enumerate(
    gw_stage7_sheets,
    start=1
):

    print(
        f"{i:2d}. {sheet}"
    )


candidate_sheets = [
    "Selected_panel",
    "Minimum_panel",
    "Selected_features"
]


pmin_sheet = None


# -----------------------------------------------------------------------------
# Priority 1:
# known panel sheet names
# -----------------------------------------------------------------------------

for sheet in candidate_sheets:

    if sheet in gw_stage7_sheets:

        tmp = pd.read_excel(
            GW_STAGE7_FILE,
            sheet_name=sheet
        )

        if (
            "feature" in tmp.columns
            and
            len(tmp) == EXPECTED_PMIN_K
        ):

            pmin_sheet = sheet
            pmin = tmp.copy()

            break


# -----------------------------------------------------------------------------
# Priority 2:
# search other sheets, but require:
#   - feature column
#   - exactly 12 rows
#
# This prevents accidentally reading ranking tables.
# -----------------------------------------------------------------------------

if pmin_sheet is None:

    for sheet in gw_stage7_sheets:

        tmp = pd.read_excel(
            GW_STAGE7_FILE,
            sheet_name=sheet
        )


        if (
            "feature" in tmp.columns
            and
            len(tmp) == EXPECTED_PMIN_K
        ):

            pmin_sheet = sheet
            pmin = tmp.copy()

            break


if pmin_sheet is None:

    raise ValueError(
        "Cannot locate frozen GW minimum-panel "
        "sheet containing exactly 12 rows "
        "and a 'feature' column."
    )


print(
    f"\nFrozen P_GW_min sheet = "
    f"{pmin_sheet}"
)


if "feature" not in pmin.columns:

    raise KeyError(
        f"GW minimum-panel sheet "
        f"'{pmin_sheet}' missing "
        f"'feature' column."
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
        f"Expected P_GW_min k=12, "
        f"found {len(PMIN_FEATURES)}."
    )


if len(
    set(
        PMIN_FEATURES
    )
) != EXPECTED_PMIN_K:

    raise ValueError(
        "Duplicated features found in "
        "frozen P_GW_min."
    )


for feature in PMIN_FEATURES:

    if feature not in FULL_FEATURES:

        raise KeyError(
            f"P_GW_min feature missing "
            f"from GW Full panel: "
            f"{feature}"
        )


print(
    f"\nFrozen P_GW_min k = "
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
    "\nFull-37:"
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
    "\nFrozen P_GW_min-12:"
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


stage11_gw_core = (
    stage11_core.loc[
        stage11_core[
            "water_type"
        ].eq(
            "GW"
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
        stage11_gw_core[
            "mean_RMSE"
        ]
    )
) > TOL:

    raise ValueError(
        "Stage-15 Core RMSE does not "
        "reproduce frozen Stage-11 GW Core."
    )


print(
    "\nStage-11 GW Core reproduction: PASS"
)


# =============================================================================
# 14. DEFINE GW AUGMENTATION TARGET
#
# PRIMARY:
#
# mean_RMSE(P_GW_int)
#     <=
# mean_RMSE(P_GW_min) + SE_RMSE(P_GW_min)
#
# R2 is descriptive auxiliary only.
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
    "GW AUGMENTATION TARGET"
)

print(
    "=" * 92
)


print(
    f"P_GW_min mean RMSE = "
    f"{pmin_summary['mean_RMSE']:.6f}"
)


print(
    f"P_GW_min SE(RMSE)  = "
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
# 15. ALL REMAINING GW FEATURES ARE ELIGIBLE ADDITIONS
# =============================================================================

remaining = [
    feature
    for feature in FULL_FEATURES
    if feature not in CORE_FEATURES
]


print(
    "\nCandidate GW additions = "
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
# 16. FORWARD AUGMENTATION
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
        "P_GW_min one-SE-equivalent region."
    )


else:

    print(
        "\n"
        + "=" * 92
    )

    print(
        "GW-SPECIFIC FORWARD AUGMENTATION"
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
                f"{feature_to_indicator(candidate):<24}"
                f" RMSE="
                f"{summary['mean_RMSE']:.6f}"
                f"  R2="
                f"{summary['mean_R2']:.6f}"
            )


        step_df = pd.DataFrame(
            step_rows
        )


        # =====================================================================
        # Forward choice:
        #
        # 1. minimum mean RMSE
        # 2. minimum SE RMSE
        # 3. maximum mean R2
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
# 17. FINAL GW INTEGRATED PANEL
# =============================================================================

P_GW_INT_FEATURES = (
    CORE_FEATURES
    +
    selected_additions
)


final_fold, final_summary = (
    evaluate_panel(
        data,
        folds,
        model_template,
        P_GW_INT_FEATURES
    )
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
        "All remaining GW features were "
        "exhausted before augmentation "
        "target was reached."
    )


A_GW = [
    feature_to_indicator(
        feature
    )
    for feature in selected_additions
]


P_GW_INT = [
    feature_to_indicator(
        feature
    )
    for feature in P_GW_INT_FEATURES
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
                "Full_37",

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
                "Frozen_P_GW_min",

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
                "P_GW_int",

            "k":
                len(
                    P_GW_INT_FEATURES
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
                    A_GW
                )
                +
                1
            ),

        "indicator":
            A_GW,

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
                    P_GW_INT
                )
                +
                1
            ),

        "indicator":
            P_GW_INT,

        "feature":
            P_GW_INT_FEATURES,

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
                    "GW-specific augmentation"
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
            "P_GW_min_mean_RMSE":
                pmin_summary[
                    "mean_RMSE"
                ],

            "P_GW_min_SE_RMSE":
                pmin_summary[
                    "SE_RMSE"
                ],

            "RMSE_target":
                RMSE_TARGET,

            "P_GW_min_mean_R2":
                pmin_summary[
                    "mean_R2"
                ],

            "P_GW_min_SE_R2":
                pmin_summary[
                    "SE_R2"
                ],

            "Aux_R2_target":
                R2_TARGET_AUX,

            "P_GW_int_RMSE":
                final_summary[
                    "mean_RMSE"
                ],

            "P_GW_int_R2":
                final_summary[
                    "mean_R2"
                ],

            "Target_reached":
                TARGET_REACHED,

            "Core_k":
                len(
                    CORE_FEATURES
                ),

            "N_GW_additions":
                len(
                    selected_additions
                ),

            "P_GW_int_k":
                len(
                    P_GW_INT_FEATURES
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
                "GW optimization data",

            "value":
                (
                    "Exact Stage-11 "
                    "GW_Core_CV_assignment"
                )
        },

        {
            "item":
                "GW optimization N",

            "value":
                EXPECTED_N
        },

        {
            "item":
                "GW temporal window",

            "value":
                (
                    "Frozen 2021-2023 "
                    "valid-date temporal design"
                )
        },

        {
            "item":
                "Candidate augmentation universe",

            "value":
                (
                    "All GW Full-panel features "
                    "excluding frozen C*"
                )
        },

        {
            "item":
                "P_GW_min",

            "value":
                (
                    "Frozen Stage-7 "
                    "12-indicator panel"
                )
        },

        {
            "item":
                "P_GW_min re-selected",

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
                    "P_GW_int RMSE <= "
                    "P_GW_min mean RMSE + "
                    "SE_RMSE(P_GW_min)"
                )
        },

        {
            "item":
                "Auxiliary R2",

            "value":
                (
                    "Descriptive only; "
                    "not a hard stopping criterion"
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
                "2024",

            "value":
                "Not used for augmentation selection"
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
    "STAGE-15 GW AUGMENTATION RESULT"
)

print(
    "=" * 92
)


print(
    f"\nFrozen Core k = "
    f"{len(CORE_FEATURES)}"
)


print(
    f"Number of GW additions = "
    f"{len(A_GW)}"
)


print(
    "\nA_GW:"
)


for i, indicator in enumerate(
    A_GW,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


print(
    "\nP_GW_int:"
)


for i, indicator in enumerate(
    P_GW_INT,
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
        sheet_name="A_GW",
        index=False
    )


    integrated_panel.to_excel(
        writer,
        sheet_name="P_GW_int",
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
    "STAGE 15 COMPLETED"
)

print(
    "=" * 92
)


print(
    f"\nOutput:\n{OUTPUT_FILE}"
)
