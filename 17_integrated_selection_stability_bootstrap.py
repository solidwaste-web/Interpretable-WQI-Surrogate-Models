# -*- coding: utf-8 -*-

"""
17_integrated_selection_stability_bootstrap.py
===============================================================================

Stage 17
--------
Source-level cluster-bootstrap stability of the COMPLETE integration pipeline:

    frozen U_common
        ->
    minimax Shared Core forward selection
        ->
    one-SE / Pareto C*
        ->
    SW-specific augmentation
        ->
    GW-specific augmentation

IMPORTANT
---------
1. Stage-9 U_common is FROZEN and is NOT re-screened.
2. Each water type is bootstrapped independently at SOURCE level.
3. A sampled source contributes its entire temporal trajectory.
4. Repeated source draws are duplicated as independent bootstrap instances.
5. Every record retains the frozen Stage-11 time_block.
6. SW therefore retains its Stage-11 2021-2024 temporal design.
7. GW retains its frozen 2021-2023 valid-date temporal design.
8. 2025 is never loaded.
9. P_SW_min and P_GW_min membership remain frozen.
10. Their bootstrap performance is re-evaluated within each replicate only
    to define the replicate-specific augmentation one-SE target.

Outputs
-------
SF_Core_j
SF_SWadd_j
SF_GWadd_j
SF_SWint_j
SF_GWint_j

plus:
    distributions of core size / augmentation size / integrated size
    Jaccard similarity to the main-analysis solution
    pairwise bootstrap Jaccard stability

Checkpointing
-------------
Set B_BOOTSTRAP = 200 initially.

Later change:
    B_BOOTSTRAP = 500

Existing valid checkpoints are reused automatically.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
import shutil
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
# 1. CONFIG
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


SHARED_DIR = (
    BASE_DIR
    / "Shared_core"
)


B_BOOTSTRAP = 200

BASE_SEED = 20260901

EXPECTED_FOLDS = 5

RESET_CHECKPOINTS = False

MAX_RESAMPLE_ATTEMPTS = 50


PIPELINE_VERSION = (
    "Stage17_integrated_bootstrap_v1_"
    "frozen_Ucommon_Stage11_timeblocks_"
    "replicate_specific_Pmin_oneSE"
)


CHECKPOINT_DIR = (
    SHARED_DIR
    / "Stage17_checkpoints"
)


OUTPUT_FILE = (
    SHARED_DIR
    / "SW_GW_17_integrated_selection_stability_bootstrap.xlsx"
)


# =============================================================================
# 2. INPUT PATHS
# =============================================================================

STAGE9_FILE = (
    SHARED_DIR
    / "SW_GW_09_Shared_Core_candidate_pool.xlsx"
)


STAGE11_FILE = (
    SHARED_DIR
    / "SW_GW_11_12_minimax_forward_selection.xlsx"
)


SW_STAGE14_FILE = (
    SHARED_DIR
    / "SW_14_specific_augmentation.xlsx"
)


GW_STAGE15_FILE = (
    SHARED_DIR
    / "GW_15_specific_augmentation.xlsx"
)


SW_WQI_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "SW_02_reference_WQI_primary.xlsx"
)


GW_WQI_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_02_reference_WQI_primary.xlsx"
)


SW_STAGE7_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "Minimum_panel"
    / "SW_07_minimum_panel_STRICT_TEMPORAL.xlsx"
)


GW_STAGE7_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "Minimum_panel"
    / "GW_07_minimum_panel_STRICT_TEMPORAL.xlsx"
)


SW_MODEL_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "ML"
    / "models"
    / "SELECTED_SW_ML_MODEL.joblib"
)


GW_MODEL_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "ML"
    / "models"
    / "SELECTED_GW_ML_MODEL.joblib"
)


# =============================================================================
# 3. BASIC HELPERS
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


def feature_to_indicator(
    feature
):

    feature = str(
        feature
    )

    if feature.startswith(
        "q_"
    ):

        return feature[
            2:
        ]

    return feature


def safe_r2(
    y,
    pred
):

    if len(
        y
    ) < 2:

        return np.nan


    if np.std(
        y
    ) == 0:

        return np.nan


    return float(
        r2_score(
            y,
            pred
        )
    )


def jaccard(
    a,
    b
):

    a = set(
        a
    )

    b = set(
        b
    )


    union = (
        a
        |
        b
    )


    if len(
        union
    ) == 0:

        return 1.0


    return (
        len(
            a
            &
            b
        )
        /
        len(
            union
        )
    )


# =============================================================================
# 4. FILE QC
# =============================================================================

for file in [
    STAGE9_FILE,
    STAGE11_FILE,
    SW_STAGE14_FILE,
    GW_STAGE15_FILE,
    SW_WQI_FILE,
    GW_WQI_FILE,
    SW_STAGE7_FILE,
    GW_STAGE7_FILE,
    SW_MODEL_FILE,
    GW_MODEL_FILE
]:

    if not file.exists():

        raise FileNotFoundError(
            f"Required file missing:\n{file}"
        )


# =============================================================================
# 5. CHECKPOINT INITIALIZATION
# =============================================================================

if RESET_CHECKPOINTS:

    if CHECKPOINT_DIR.exists():

        shutil.rmtree(
            CHECKPOINT_DIR
        )


CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# 6. FROZEN COMMON POOL + CROSS-WATER MAP
# =============================================================================

common_pool = pd.read_excel(
    STAGE9_FILE,
    sheet_name="Shared_Core_candidates"
)


required_common = [
    "canonical_indicator",
    "SW_indicator",
    "GW_indicator"
]


for col in required_common:

    if col not in common_pool.columns:

        raise KeyError(
            f"Stage-9 pool missing {col}"
        )


COMMON = (
    common_pool[
        "canonical_indicator"
    ]
    .astype(str)
    .str.strip()
    .tolist()
)


if len(
    COMMON
) != 10:

    raise ValueError(
        f"Expected |U_common|=10, "
        f"found {len(COMMON)}."
    )


SW_COMMON_MAP = {

    str(
        row[
            "canonical_indicator"
        ]
    ).strip():

    "q_"
    +
    str(
        row[
            "SW_indicator"
        ]
    ).strip()

    for _, row in common_pool.iterrows()
}


GW_COMMON_MAP = {

    str(
        row[
            "canonical_indicator"
        ]
    ).strip():

    "q_"
    +
    str(
        row[
            "GW_indicator"
        ]
    ).strip()

    for _, row in common_pool.iterrows()
}


# =============================================================================
# 7. REFERENCE MAIN-ANALYSIS SOLUTION
# =============================================================================

reference_core_df = pd.read_excel(
    STAGE11_FILE,
    sheet_name="Shared_Core_Cstar"
)


REFERENCE_CORE = set(
    reference_core_df[
        "canonical_indicator"
    ]
    .astype(str)
    .str.strip()
)


reference_sw_add_df = pd.read_excel(
    SW_STAGE14_FILE,
    sheet_name="A_SW"
)


REFERENCE_SW_ADD = set(
    reference_sw_add_df[
        "feature"
    ]
    .astype(str)
    .str.strip()
)


reference_gw_add_df = pd.read_excel(
    GW_STAGE15_FILE,
    sheet_name="A_GW"
)


REFERENCE_GW_ADD = set(
    reference_gw_add_df[
        "feature"
    ]
    .astype(str)
    .str.strip()
)


reference_sw_int_df = pd.read_excel(
    SW_STAGE14_FILE,
    sheet_name="P_SW_int"
)


REFERENCE_SW_INT = set(
    reference_sw_int_df[
        "feature"
    ]
    .astype(str)
    .str.strip()
)


reference_gw_int_df = pd.read_excel(
    GW_STAGE15_FILE,
    sheet_name="P_GW_int"
)


REFERENCE_GW_INT = set(
    reference_gw_int_df[
        "feature"
    ]
    .astype(str)
    .str.strip()
)


# =============================================================================
# 8. READ FROZEN PMIN FEATURES
# =============================================================================

def read_pmin_features(
    file,
    expected_k
):

    sheets = pd.ExcelFile(
        file
    ).sheet_names


    preferred = [
        "Selected_panel",
        "Minimum_panel",
        "Selected_features"
    ]


    for sheet in preferred:

        if sheet not in sheets:

            continue


        df = pd.read_excel(
            file,
            sheet_name=sheet
        )


        if (
            "feature" in df.columns
            and
            len(df) == expected_k
        ):

            return (
                df[
                    "feature"
                ]
                .astype(str)
                .str.strip()
                .tolist()
            )


    for sheet in sheets:

        df = pd.read_excel(
            file,
            sheet_name=sheet
        )


        if (
            "feature" in df.columns
            and
            len(df) == expected_k
        ):

            return (
                df[
                    "feature"
                ]
                .astype(str)
                .str.strip()
                .tolist()
            )


    raise ValueError(
        f"Cannot locate frozen Pmin "
        f"k={expected_k} in {file}"
    )


SW_PMIN = read_pmin_features(
    SW_STAGE7_FILE,
    13
)


GW_PMIN = read_pmin_features(
    GW_STAGE7_FILE,
    12
)


# =============================================================================
# 9. LOAD MODELS
# =============================================================================

SW_MODEL = joblib.load(
    SW_MODEL_FILE
)


GW_MODEL = joblib.load(
    GW_MODEL_FILE
)


# =============================================================================
# 10. BUILD WATER-SPECIFIC STAGE-11 DATA
# =============================================================================

def build_water_data(
    water,
    wqi_file,
    assignment_sheet,
    model
):

    wqi = pd.read_excel(
        wqi_file,
        sheet_name="WQI_dev"
    )


    q = pd.read_excel(
        wqi_file,
        sheet_name="Q_dev"
    )


    assignment = pd.read_excel(
        STAGE11_FILE,
        sheet_name=assignment_sheet
    )


    if "WQI" not in wqi.columns:

        raise KeyError(
            f"{water}: WQI not found."
        )


    if "水源地名称" not in wqi.columns:

        raise KeyError(
            f"{water}: 水源地名称 not found."
        )


    if hasattr(
        model,
        "feature_names_in_"
    ):

        full_features = list(
            model.feature_names_in_
        )


    else:

        full_features = [
            col
            for col in q.columns
            if str(
                col
            ).startswith(
                "q_"
            )
        ]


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
                full_features
            ],
            on="record_id",
            how="left",
            validate="one_to_one"
        )
        .merge(
            wqi[
                [
                    "record_id",
                    "水源地名称",
                    "WQI"
                ]
            ],
            on="record_id",
            how="left",
            validate="one_to_one"
        )
        .rename(
            columns={
                "WQI":
                    "__TARGET__"
            }
        )
    )


    data[
        "time_block"
    ] = pd.to_numeric(
        data[
            "time_block"
        ],
        errors="raise"
    ).astype(int)


    data[
        "水源地名称"
    ] = (
        data[
            "水源地名称"
        ]
        .astype(str)
        .str.strip()
    )


    if (
        data[
            "水源地名称"
        ]
        .eq("")
        .any()
    ):

        raise ValueError(
            f"{water}: blank source names."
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


    if (
        data[
            full_features
        ]
        .isna()
        .any()
        .any()
    ):

        raise ValueError(
            f"{water}: NaN q values remain."
        )


    data[
        "__TARGET__"
    ] = pd.to_numeric(
        data[
            "__TARGET__"
        ],
        errors="raise"
    )


    return (
        data,
        full_features
    )


SW_DATA, SW_FULL = build_water_data(
    "SW",
    SW_WQI_FILE,
    "SW_Core_CV_assignment",
    SW_MODEL
)


GW_DATA, GW_FULL = build_water_data(
    "GW",
    GW_WQI_FILE,
    "GW_Core_CV_assignment",
    GW_MODEL
)


# =============================================================================
# 11. BASIC DESIGN QC
# =============================================================================

if len(
    SW_DATA
) != 1700:

    raise ValueError(
        f"Expected SW N=1700, "
        f"found {len(SW_DATA)}."
    )


if len(
    GW_DATA
) != 901:

    raise ValueError(
        f"Expected GW N=901, "
        f"found {len(GW_DATA)}."
    )


N_SW_SOURCES = (
    SW_DATA[
        "水源地名称"
    ]
    .nunique()
)


N_GW_SOURCES = (
    GW_DATA[
        "水源地名称"
    ]
    .nunique()
)


print(
    "\n"
    + "=" * 96
)

print(
    "STAGE-17 SOURCE-LEVEL BOOTSTRAP DESIGN"
)

print(
    "=" * 96
)


print(
    f"SW records = {len(SW_DATA)}"
)


print(
    f"SW sources = {N_SW_SOURCES}"
)


print(
    f"GW records = {len(GW_DATA)}"
)


print(
    f"GW sources = {N_GW_SOURCES}"
)


print(
    f"Bootstrap replicates requested = "
    f"{B_BOOTSTRAP}"
)


# =============================================================================
# 12. SOURCE-LEVEL CLUSTER BOOTSTRAP
# =============================================================================

def bootstrap_sources(
    data,
    rng,
    water
):

    sources = np.array(
        sorted(
            data[
                "水源地名称"
            ].unique()
        ),
        dtype=object
    )


    draws = rng.choice(
        sources,
        size=len(
            sources
        ),
        replace=True
    )


    parts = []


    for draw_number, source in enumerate(
        draws,
        start=1
    ):

        block = (
            data.loc[
                data[
                    "水源地名称"
                ].eq(
                    source
                )
            ]
            .copy()
        )


        block[
            "__BOOT_SOURCE_INSTANCE__"
        ] = (
            f"{water}_"
            f"{draw_number:04d}_"
            f"{source}"
        )


        parts.append(
            block
        )


    out = pd.concat(
        parts,
        axis=0,
        ignore_index=True
    )


    out = (
        out
        .sort_values(
            [
                "time_block",
                "__BOOT_SOURCE_INSTANCE__",
                "record_id"
            ]
        )
        .reset_index(
            drop=True
        )
    )


    return out


# =============================================================================
# 13. TEMPORAL FOLDS
# =============================================================================

def make_folds(
    data
):

    folds = []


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


        val_idx = np.where(
            data[
                "time_block"
            ]
            ==
            fold
        )[0]


        if (
            len(train_idx) == 0
            or
            len(val_idx) < 2
        ):

            return None


        folds.append(
            (
                train_idx,
                val_idx
            )
        )


    return folds


# =============================================================================
# 14. PANEL EVALUATION
# =============================================================================

def evaluate_panel(
    data,
    folds,
    model_template,
    features
):

    rows = []


    for fold_number, (
        train_idx,
        val_idx
    ) in enumerate(
        folds,
        start=1
    ):

        train = data.iloc[
            train_idx
        ]


        val = data.iloc[
            val_idx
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
            val[
                features
            ]
        )


        y = (
            val[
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

                "R2":
                    safe_r2(
                        y,
                        pred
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


    mean_r2 = float(
        np.nanmean(
            fold_df[
                "R2"
            ]
        )
    )


    mean_rmse = float(
        fold_df[
            "RMSE"
        ].mean()
    )


    se_rmse = float(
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
    )


    return (
        fold_df,
        {
            "mean_R2":
                mean_r2,

            "mean_RMSE":
                mean_rmse,

            "SE_RMSE":
                se_rmse,

            "mean_MAE":
                float(
                    fold_df[
                        "MAE"
                    ].mean()
                )
        }
    )


# =============================================================================
# 15. ONE BOOTSTRAP CORE SELECTION
# =============================================================================

def bootstrap_core_selection(
    sw_data,
    sw_folds,
    gw_data,
    gw_folds
):

    sw_full_fold, sw_full = evaluate_panel(
        sw_data,
        sw_folds,
        SW_MODEL,
        SW_FULL
    )


    gw_full_fold, gw_full = evaluate_panel(
        gw_data,
        gw_folds,
        GW_MODEL,
        GW_FULL
    )


    selected = []

    remaining = list(
        COMMON
    )

    path = []


    for step in range(
        1,
        len(
            COMMON
        )
        +
        1
    ):

        candidates = []


        for candidate in remaining:

            subset = (
                selected
                +
                [
                    candidate
                ]
            )


            sw_features = [
                SW_COMMON_MAP[
                    x
                ]
                for x in subset
            ]


            gw_features = [
                GW_COMMON_MAP[
                    x
                ]
                for x in subset
            ]


            sw_fold, sw_summary = (
                evaluate_panel(
                    sw_data,
                    sw_folds,
                    SW_MODEL,
                    sw_features
                )
            )


            gw_fold, gw_summary = (
                evaluate_panel(
                    gw_data,
                    gw_folds,
                    GW_MODEL,
                    gw_features
                )
            )


            E_SW = (
                sw_summary[
                    "mean_RMSE"
                ]
                /
                sw_full[
                    "mean_RMSE"
                ]
            )


            E_GW = (
                gw_summary[
                    "mean_RMSE"
                ]
                /
                gw_full[
                    "mean_RMSE"
                ]
            )


            sw_ratios = (
                sw_fold[
                    "RMSE"
                ].to_numpy()
                /
                sw_full_fold[
                    "RMSE"
                ].to_numpy()
            )


            gw_ratios = (
                gw_fold[
                    "RMSE"
                ].to_numpy()
                /
                gw_full_fold[
                    "RMSE"
                ].to_numpy()
            )


            SE_SW = float(
                np.std(
                    sw_ratios,
                    ddof=1
                )
                /
                np.sqrt(
                    EXPECTED_FOLDS
                )
            )


            SE_GW = float(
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

                SE_J = SE_SW

            else:

                bottleneck = "GW"

                SE_J = SE_GW


            candidates.append(
                {
                    "candidate":
                        candidate,

                    "E_SW":
                        E_SW,

                    "E_GW":
                        E_GW,

                    "E_sum":
                        E_SW
                        +
                        E_GW,

                    "J":
                        max(
                            E_SW,
                            E_GW
                        ),

                    "SE_J":
                        SE_J,

                    "bottleneck":
                        bottleneck
                }
            )


        cdf = pd.DataFrame(
            candidates
        )


        winner = (
            cdf
            .sort_values(
                [
                    "J",
                    "E_sum",
                    "SE_J",
                    "candidate"
                ]
            )
            .iloc[
                0
            ]
        )


        chosen = str(
            winner[
                "candidate"
            ]
        )


        selected.append(
            chosen
        )


        remaining.remove(
            chosen
        )


        path.append(
            {
                "k":
                    step,

                "candidate_added":
                    chosen,

                "J":
                    float(
                        winner[
                            "J"
                        ]
                    ),

                "SE_J":
                    float(
                        winner[
                            "SE_J"
                        ]
                    ),

                "E_SW":
                    float(
                        winner[
                            "E_SW"
                        ]
                    ),

                "E_GW":
                    float(
                        winner[
                            "E_GW"
                        ]
                    )
            }
        )


    path_df = pd.DataFrame(
        path
    )


    # -------------------------------------------------------------------------
    # Pareto frontier
    # -------------------------------------------------------------------------

    best_so_far = np.inf

    pareto = []


    for value in path_df[
        "J"
    ]:

        is_pareto = (
            value
            <
            best_so_far
        )


        pareto.append(
            is_pareto
        )


        best_so_far = min(
            best_so_far,
            value
        )


    path_df[
        "Pareto"
    ] = pareto


    # -------------------------------------------------------------------------
    # One-SE
    # -------------------------------------------------------------------------

    best_idx = (
        path_df[
            "J"
        ].idxmin()
    )


    best_row = (
        path_df.loc[
            best_idx
        ]
    )


    threshold = (
        float(
            best_row[
                "J"
            ]
        )
        +
        float(
            best_row[
                "SE_J"
            ]
        )
    )


    path_df[
        "oneSE_pass"
    ] = (
        path_df[
            "J"
        ]
        <=
        threshold
    )


    eligible = (
        path_df.loc[
            path_df[
                "Pareto"
            ]
            &
            path_df[
                "oneSE_pass"
            ]
        ]
    )


    if len(
        eligible
    ) == 0:

        raise RuntimeError(
            "No bootstrap Core passes "
            "one-SE/Pareto."
        )


    k_core = int(
        eligible[
            "k"
        ].min()
    )


    core = (
        path_df.loc[
            path_df[
                "k"
            ]
            <=
            k_core,
            "candidate_added"
        ]
        .tolist()
    )


    core_row = (
        path_df.loc[
            path_df[
                "k"
            ]
            .eq(
                k_core
            )
        ]
        .iloc[
            0
        ]
    )


    return {
        "core":
            core,

        "k_core":
            k_core,

        "J_core":
            float(
                core_row[
                    "J"
                ]
            ),

        "J_best":
            float(
                best_row[
                    "J"
                ]
            ),

        "k_joint_best":
            int(
                best_row[
                    "k"
                ]
            )
    }


# =============================================================================
# 16. ONE WATER-SPECIFIC AUGMENTATION
# =============================================================================

def bootstrap_augmentation(
    data,
    folds,
    model_template,
    full_features,
    common_feature_map,
    core_canonical,
    pmin_features
):

    core_features = [
        common_feature_map[
            x
        ]
        for x in core_canonical
    ]


    _, pmin_summary = evaluate_panel(
        data,
        folds,
        model_template,
        pmin_features
    )


    target = (
        pmin_summary[
            "mean_RMSE"
        ]
        +
        pmin_summary[
            "SE_RMSE"
        ]
    )


    _, core_summary = evaluate_panel(
        data,
        folds,
        model_template,
        core_features
    )


    if (
        core_summary[
            "mean_RMSE"
        ]
        <=
        target
    ):

        return {
            "additions":
                [],

            "integrated":
                core_features,

            "pmin_RMSE":
                pmin_summary[
                    "mean_RMSE"
                ],

            "pmin_SE_RMSE":
                pmin_summary[
                    "SE_RMSE"
                ],

            "target":
                target,

            "pint_RMSE":
                core_summary[
                    "mean_RMSE"
                ]
        }


    selected_additions = []


    remaining = [
        f
        for f in full_features
        if f not in core_features
    ]


    final_summary = None


    while len(
        remaining
    ) > 0:

        rows = []


        for candidate in remaining:

            features = (
                core_features
                +
                selected_additions
                +
                [
                    candidate
                ]
            )


            _, summary = evaluate_panel(
                data,
                folds,
                model_template,
                features
            )


            rows.append(
                {
                    "candidate":
                        candidate,

                    "mean_RMSE":
                        summary[
                            "mean_RMSE"
                        ],

                    "SE_RMSE":
                        summary[
                            "SE_RMSE"
                        ],

                    "mean_R2":
                        summary[
                            "mean_R2"
                        ]
                }
            )


        cdf = pd.DataFrame(
            rows
        )


        cdf[
            "__R2_SORT__"
        ] = (
            cdf[
                "mean_R2"
            ]
            .fillna(
                -np.inf
            )
        )


        winner = (
            cdf
            .sort_values(
                [
                    "mean_RMSE",
                    "SE_RMSE",
                    "__R2_SORT__",
                    "candidate"
                ],
                ascending=[
                    True,
                    True,
                    False,
                    True
                ]
            )
            .iloc[
                0
            ]
        )


        chosen = str(
            winner[
                "candidate"
            ]
        )


        selected_additions.append(
            chosen
        )


        remaining.remove(
            chosen
        )


        final_features = (
            core_features
            +
            selected_additions
        )


        _, final_summary = evaluate_panel(
            data,
            folds,
            model_template,
            final_features
        )


        if (
            final_summary[
                "mean_RMSE"
            ]
            <=
            target
        ):

            return {
                "additions":
                    selected_additions,

                "integrated":
                    final_features,

                "pmin_RMSE":
                    pmin_summary[
                        "mean_RMSE"
                    ],

                "pmin_SE_RMSE":
                    pmin_summary[
                        "SE_RMSE"
                    ],

                "target":
                    target,

                "pint_RMSE":
                    final_summary[
                        "mean_RMSE"
                    ]
            }


    raise RuntimeError(
        "Bootstrap augmentation exhausted "
        "all features before target."
    )


# =============================================================================
# 17. ONE COMPLETE BOOTSTRAP REPLICATE
# =============================================================================

def run_replicate(
    replicate
):

    for attempt in range(
        MAX_RESAMPLE_ATTEMPTS
    ):

        sw_rng = np.random.default_rng(
            BASE_SEED
            +
            replicate
            *
            10007
            +
            attempt
        )


        gw_rng = np.random.default_rng(
            BASE_SEED
            +
            replicate
            *
            20011
            +
            attempt
            +
            7919
        )


        sw_boot = bootstrap_sources(
            SW_DATA,
            sw_rng,
            "SW"
        )


        gw_boot = bootstrap_sources(
            GW_DATA,
            gw_rng,
            "GW"
        )


        sw_folds = make_folds(
            sw_boot
        )


        gw_folds = make_folds(
            gw_boot
        )


        if (
            sw_folds is None
            or
            gw_folds is None
        ):

            continue


        core_result = bootstrap_core_selection(
            sw_boot,
            sw_folds,
            gw_boot,
            gw_folds
        )


        core = core_result[
            "core"
        ]


        sw_aug = bootstrap_augmentation(
            sw_boot,
            sw_folds,
            SW_MODEL,
            SW_FULL,
            SW_COMMON_MAP,
            core,
            SW_PMIN
        )


        gw_aug = bootstrap_augmentation(
            gw_boot,
            gw_folds,
            GW_MODEL,
            GW_FULL,
            GW_COMMON_MAP,
            core,
            GW_PMIN
        )


        return {
            "pipeline_version":
                PIPELINE_VERSION,

            "replicate":
                replicate,

            "resample_attempt":
                attempt + 1,

            "core":
                core,

            "k_core":
                core_result[
                    "k_core"
                ],

            "J_core":
                core_result[
                    "J_core"
                ],

            "J_best":
                core_result[
                    "J_best"
                ],

            "k_joint_best":
                core_result[
                    "k_joint_best"
                ],

            "sw_additions":
                sw_aug[
                    "additions"
                ],

            "sw_integrated":
                sw_aug[
                    "integrated"
                ],

            "sw_pmin_RMSE":
                sw_aug[
                    "pmin_RMSE"
                ],

            "sw_target":
                sw_aug[
                    "target"
                ],

            "sw_pint_RMSE":
                sw_aug[
                    "pint_RMSE"
                ],

            "gw_additions":
                gw_aug[
                    "additions"
                ],

            "gw_integrated":
                gw_aug[
                    "integrated"
                ],

            "gw_pmin_RMSE":
                gw_aug[
                    "pmin_RMSE"
                ],

            "gw_target":
                gw_aug[
                    "target"
                ],

            "gw_pint_RMSE":
                gw_aug[
                    "pint_RMSE"
                ]
        }


    raise RuntimeError(
        f"Replicate {replicate}: "
        f"could not obtain valid temporal "
        f"cluster-bootstrap sample after "
        f"{MAX_RESAMPLE_ATTEMPTS} attempts."
    )


# =============================================================================
# 18. RUN / RESUME
# =============================================================================

print(
    "\n"
    + "=" * 96
)

print(
    "RUN / RESUME INTEGRATED SOURCE BOOTSTRAP"
)

print(
    "=" * 96
)


for replicate in range(
    1,
    B_BOOTSTRAP + 1
):

    checkpoint = (
        CHECKPOINT_DIR
        / f"rep_{replicate:04d}.joblib"
    )


    if checkpoint.exists():

        saved = joblib.load(
            checkpoint
        )


        if (
            saved.get(
                "pipeline_version"
            )
            ==
            PIPELINE_VERSION
        ):

            if (
                replicate % 10 == 0
                or
                replicate == B_BOOTSTRAP
            ):

                print(
                    f"Replicate "
                    f"{replicate}/{B_BOOTSTRAP}: "
                    f"checkpoint reused"
                )

            continue


    result = run_replicate(
        replicate
    )


    joblib.dump(
        result,
        checkpoint
    )


    if (
        replicate <= 5
        or
        replicate % 5 == 0
        or
        replicate == B_BOOTSTRAP
    ):

        print(
            f"Replicate "
            f"{replicate}/{B_BOOTSTRAP}: "
            f"k_core={result['k_core']}, "
            f"SWadd={len(result['sw_additions'])}, "
            f"GWadd={len(result['gw_additions'])}"
        )


# =============================================================================
# 19. LOAD COMPLETED REPLICATES
# =============================================================================

results = []


for replicate in range(
    1,
    B_BOOTSTRAP + 1
):

    checkpoint = (
        CHECKPOINT_DIR
        / f"rep_{replicate:04d}.joblib"
    )


    if not checkpoint.exists():

        raise RuntimeError(
            f"Missing checkpoint: "
            f"{checkpoint}"
        )


    result = joblib.load(
        checkpoint
    )


    if (
        result.get(
            "pipeline_version"
        )
        !=
        PIPELINE_VERSION
    ):

        raise RuntimeError(
            f"Checkpoint version mismatch: "
            f"{checkpoint}"
        )


    results.append(
        result
    )


B_COMPLETED = len(
    results
)


# =============================================================================
# 20. REPLICATE SUMMARY
# =============================================================================

replicate_rows = []


for result in results:

    replicate_rows.append(
        {
            "replicate":
                result[
                    "replicate"
                ],

            "resample_attempt":
                result[
                    "resample_attempt"
                ],

            "k_core":
                result[
                    "k_core"
                ],

            "core":
                " | ".join(
                    result[
                        "core"
                    ]
                ),

            "k_joint_best":
                result[
                    "k_joint_best"
                ],

            "J_best":
                result[
                    "J_best"
                ],

            "J_core":
                result[
                    "J_core"
                ],

            "N_SW_add":
                len(
                    result[
                        "sw_additions"
                    ]
                ),

            "SW_additions":
                " | ".join(
                    feature_to_indicator(
                        x
                    )
                    for x in result[
                        "sw_additions"
                    ]
                ),

            "k_SW_int":
                len(
                    result[
                        "sw_integrated"
                    ]
                ),

            "SW_Pmin_RMSE":
                result[
                    "sw_pmin_RMSE"
                ],

            "SW_target":
                result[
                    "sw_target"
                ],

            "SW_Pint_RMSE":
                result[
                    "sw_pint_RMSE"
                ],

            "N_GW_add":
                len(
                    result[
                        "gw_additions"
                    ]
                ),

            "GW_additions":
                " | ".join(
                    feature_to_indicator(
                        x
                    )
                    for x in result[
                        "gw_additions"
                    ]
                ),

            "k_GW_int":
                len(
                    result[
                        "gw_integrated"
                    ]
                ),

            "GW_Pmin_RMSE":
                result[
                    "gw_pmin_RMSE"
                ],

            "GW_target":
                result[
                    "gw_target"
                ],

            "GW_Pint_RMSE":
                result[
                    "gw_pint_RMSE"
                ],

            "Jaccard_Core_vs_reference":
                jaccard(
                    result[
                        "core"
                    ],
                    REFERENCE_CORE
                ),

            "Jaccard_SWint_vs_reference":
                jaccard(
                    result[
                        "sw_integrated"
                    ],
                    REFERENCE_SW_INT
                ),

            "Jaccard_GWint_vs_reference":
                jaccard(
                    result[
                        "gw_integrated"
                    ],
                    REFERENCE_GW_INT
                )
        }
    )


replicate_summary = pd.DataFrame(
    replicate_rows
)


# =============================================================================
# 21. FREQUENCY HELPERS
# =============================================================================

def selection_frequency(
    universe,
    selections,
    reference_set,
    display_function=lambda x: x
):

    rows = []


    B = len(
        selections
    )


    for item in universe:

        count = sum(
            item
            in
            set(
                selection
            )
            for selection in selections
        )


        p = (
            count
            /
            B
        )


        mc_se = np.sqrt(
            p
            *
            (
                1
                -
                p
            )
            /
            B
        )


        rows.append(
            {
                "item":
                    item,

                "indicator":
                    display_function(
                        item
                    ),

                "selection_count":
                    count,

                "selection_frequency":
                    p,

                "selection_frequency_pct":
                    100
                    *
                    p,

                "MC_SE_pct":
                    100
                    *
                    mc_se,

                "in_reference_solution":
                    item
                    in
                    reference_set
            }
        )


    return (
        pd.DataFrame(
            rows
        )
        .sort_values(
            [
                "selection_frequency",
                "in_reference_solution",
                "indicator"
            ],
            ascending=[
                False,
                False,
                True
            ]
        )
        .reset_index(
            drop=True
        )
    )


# =============================================================================
# 22. CORE FREQUENCY
# =============================================================================

Core_frequency = selection_frequency(
    COMMON,
    [
        r[
            "core"
        ]
        for r in results
    ],
    REFERENCE_CORE
)


# =============================================================================
# 23. AUGMENTATION FREQUENCY
# =============================================================================

SW_add_frequency = selection_frequency(
    SW_FULL,
    [
        r[
            "sw_additions"
        ]
        for r in results
    ],
    REFERENCE_SW_ADD,
    feature_to_indicator
)


GW_add_frequency = selection_frequency(
    GW_FULL,
    [
        r[
            "gw_additions"
        ]
        for r in results
    ],
    REFERENCE_GW_ADD,
    feature_to_indicator
)


# =============================================================================
# 24. INTEGRATED PANEL FREQUENCY
# =============================================================================

SW_int_frequency = selection_frequency(
    SW_FULL,
    [
        r[
            "sw_integrated"
        ]
        for r in results
    ],
    REFERENCE_SW_INT,
    feature_to_indicator
)


GW_int_frequency = selection_frequency(
    GW_FULL,
    [
        r[
            "gw_integrated"
        ]
        for r in results
    ],
    REFERENCE_GW_INT,
    feature_to_indicator
)


# =============================================================================
# 25. SIZE DISTRIBUTIONS
# =============================================================================

def describe_size(
    series,
    name
):

    series = pd.Series(
        series,
        dtype=float
    )


    return {
        "quantity":
            name,

        "mean":
            series.mean(),

        "sd":
            series.std(
                ddof=1
            ),

        "median":
            series.median(),

        "q25":
            series.quantile(
                0.25
            ),

        "q75":
            series.quantile(
                0.75
            ),

        "min":
            series.min(),

        "max":
            series.max()
    }


Size_stability = pd.DataFrame(
    [
        describe_size(
            replicate_summary[
                "k_core"
            ],
            "k_core"
        ),

        describe_size(
            replicate_summary[
                "N_SW_add"
            ],
            "N_SW_add"
        ),

        describe_size(
            replicate_summary[
                "k_SW_int"
            ],
            "k_SW_int"
        ),

        describe_size(
            replicate_summary[
                "N_GW_add"
            ],
            "N_GW_add"
        ),

        describe_size(
            replicate_summary[
                "k_GW_int"
            ],
            "k_GW_int"
        )
    ]
)


# =============================================================================
# 26. PAIRWISE JACCARD
# =============================================================================

def pairwise_jaccard_summary(
    sets,
    label
):

    values = []


    for i in range(
        len(
            sets
        )
    ):

        for j in range(
            i + 1,
            len(
                sets
            )
        ):

            values.append(
                jaccard(
                    sets[
                        i
                    ],
                    sets[
                        j
                    ]
                )
            )


    values = np.asarray(
        values,
        dtype=float
    )


    return {
        "solution":
            label,

        "N_pairs":
            len(
                values
            ),

        "mean_pairwise_Jaccard":
            np.mean(
                values
            ),

        "median_pairwise_Jaccard":
            np.median(
                values
            ),

        "q25":
            np.quantile(
                values,
                0.25
            ),

        "q75":
            np.quantile(
                values,
                0.75
            )
    }


Pairwise_stability = pd.DataFrame(
    [
        pairwise_jaccard_summary(
            [
                set(
                    r[
                        "core"
                    ]
                )
                for r in results
            ],
            "Shared Core"
        ),

        pairwise_jaccard_summary(
            [
                set(
                    r[
                        "sw_integrated"
                    ]
                )
                for r in results
            ],
            "SW integrated panel"
        ),

        pairwise_jaccard_summary(
            [
                set(
                    r[
                        "gw_integrated"
                    ]
                )
                for r in results
            ],
            "GW integrated panel"
        )
    ]
)


# =============================================================================
# 27. REFERENCE-JACCARD SUMMARY
# =============================================================================

Reference_similarity = pd.DataFrame(
    [
        describe_size(
            replicate_summary[
                "Jaccard_Core_vs_reference"
            ],
            "Core vs main-analysis C*"
        ),

        describe_size(
            replicate_summary[
                "Jaccard_SWint_vs_reference"
            ],
            "SW Pint vs main-analysis Pint"
        ),

        describe_size(
            replicate_summary[
                "Jaccard_GWint_vs_reference"
            ],
            "GW Pint vs main-analysis Pint"
        )
    ]
)


# =============================================================================
# 28. METHODS
# =============================================================================

Methods_config = pd.DataFrame(
    [
        {
            "item":
                "Bootstrap unit",

            "value":
                "Water-source name / source cluster"
        },

        {
            "item":
                "SW bootstrap",

            "value":
                (
                    "Sample SW sources with replacement; "
                    "duplicate entire source trajectories"
                )
        },

        {
            "item":
                "GW bootstrap",

            "value":
                (
                    "Sample GW sources with replacement; "
                    "duplicate entire source trajectories"
                )
        },

        {
            "item":
                "Temporal design",

            "value":
                (
                    "Every record inherits frozen "
                    "Stage-11 time_block"
                )
        },

        {
            "item":
                "U_common",

            "value":
                "Frozen Stage-9 10-indicator pool"
        },

        {
            "item":
                "Core selection",

            "value":
                (
                    "Full minimax forward selection + "
                    "one-SE/Pareto rerun per replicate"
                )
        },

        {
            "item":
                "Pmin membership",

            "value":
                "Frozen; not re-selected"
        },

        {
            "item":
                "Augmentation target",

            "value":
                (
                    "Replicate-specific Pmin mean RMSE "
                    "+ replicate-specific SE(RMSE)"
                )
        },

        {
            "item":
                "Augmentation",

            "value":
                (
                    "Full source-specific forward "
                    "augmentation rerun per replicate"
                )
        },

        {
            "item":
                "B",

            "value":
                B_COMPLETED
        },

        {
            "item":
                "Checkpointing",

            "value":
                "One joblib file per replicate"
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
# 29. CONSOLE RESULTS
# =============================================================================

print(
    "\n"
    + "=" * 96
)

print(
    "STAGE-17 SHARED CORE SELECTION FREQUENCY"
)

print(
    "=" * 96
)


print(
    Core_frequency[
        [
            "indicator",
            "selection_frequency_pct",
            "MC_SE_pct",
            "in_reference_solution"
        ]
    ]
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 96
)

print(
    "STAGE-17 SW AUGMENTATION SELECTION FREQUENCY"
)

print(
    "=" * 96
)


print(
    SW_add_frequency[
        [
            "indicator",
            "selection_frequency_pct",
            "in_reference_solution"
        ]
    ]
    .head(
        20
    )
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 96
)

print(
    "STAGE-17 GW AUGMENTATION SELECTION FREQUENCY"
)

print(
    "=" * 96
)


print(
    GW_add_frequency[
        [
            "indicator",
            "selection_frequency_pct",
            "in_reference_solution"
        ]
    ]
    .head(
        25
    )
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 96
)

print(
    "SIZE STABILITY"
)

print(
    "=" * 96
)


print(
    Size_stability.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 96
)

print(
    "PAIRWISE JACCARD STABILITY"
)

print(
    "=" * 96
)


print(
    Pairwise_stability.to_string(
        index=False
    )
)


# =============================================================================
# 30. WRITE OUTPUT
# =============================================================================

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    replicate_summary.to_excel(
        writer,
        sheet_name="Bootstrap_replicates",
        index=False
    )


    Core_frequency.to_excel(
        writer,
        sheet_name="SF_Core",
        index=False
    )


    SW_add_frequency.to_excel(
        writer,
        sheet_name="SF_SWadd",
        index=False
    )


    GW_add_frequency.to_excel(
        writer,
        sheet_name="SF_GWadd",
        index=False
    )


    SW_int_frequency.to_excel(
        writer,
        sheet_name="SF_SWint",
        index=False
    )


    GW_int_frequency.to_excel(
        writer,
        sheet_name="SF_GWint",
        index=False
    )


    Size_stability.to_excel(
        writer,
        sheet_name="Size_stability",
        index=False
    )


    Reference_similarity.to_excel(
        writer,
        sheet_name="Reference_similarity",
        index=False
    )


    Pairwise_stability.to_excel(
        writer,
        sheet_name="Pairwise_Jaccard",
        index=False
    )


    common_pool.to_excel(
        writer,
        sheet_name="Frozen_common_pool",
        index=False
    )


    Methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 31. FINAL
# =============================================================================

print(
    "\n"
    + "=" * 96
)

print(
    "STAGE 17 COMPLETED"
)

print(
    "=" * 96
)


print(
    f"\nCompleted bootstrap replicates = "
    f"{B_COMPLETED}"
)


print(
    f"\nOutput:\n{OUTPUT_FILE}"
)


print(
    f"\nCheckpoint directory:\n"
    f"{CHECKPOINT_DIR}"
)
