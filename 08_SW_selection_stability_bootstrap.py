# -*- coding: utf-8 -*-

"""
08_SW_selection_stability_bootstrap.py
===============================================================================

Stage 8:
Source-level cluster bootstrap selection stability
for Surface-Water minimum monitoring panel

SCIENTIFIC PURPOSE
------------------
Stage 7 produced:

    P_SW_min

as a lower-complexity benchmark.

Stage 8 asks:

    Is that minimum panel stable to source-level sampling variation?

Bootstrap unit
--------------
    水源地名称

NOT individual monitoring records.

When a source is sampled, ALL observations belonging to that
source within the Stage-7 panel-selection time window are sampled together.

If a source is selected more than once, its whole trajectory is
duplicated accordingly, as required by cluster bootstrap sampling.


STRICT TEMPORAL DESIGN
----------------------
Only the EARLY-development Stage-7 panel-selection window is used.

Late-development holdout:
    NOT USED

2025:
    NOT LOADED
    NOT USED

Each bootstrap replicate repeats:

    source-level resampling
        ↓
    expanding-time ML
        ↓
    OOF temporal SHAP
        ↓
    OOF temporal PFI
        ↓
    SHAP/PFI consensus ranking
        ↓
    nested subsets
        ↓
    one-SE minimum-panel selection

Model family and hyperparameters remain frozen from Stage 4.

Therefore Stage 8 measures mainly:

    indicator-selection uncertainty

rather than repeatedly introducing:
    model-family selection uncertainty
    or hyperparameter-search uncertainty.


OUTPUTS
-------
Indicator-level:
    SelectionFrequency_j
    MedianRank_j
    IQR(Rank_j)
    SHAP rank summaries
    PFI rank summaries

Panel-size level:
    distribution of k*_b
    median
    IQR
    min/max

Panel-composition level:
    Jaccard versus original Stage-7 P_SW_min

    pairwise Jaccard among bootstrap-selected panels


CHECKPOINT / RESUME
-------------------
Every successful bootstrap is written immediately to CSV checkpoints.

For initial testing:

    B_BOOTSTRAP = 20

Later:

    B_BOOTSTRAP = 500
    RESET_CHECKPOINTS = False

The script will continue from completed replicates instead of restarting.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
from itertools import combinations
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


try:
    import shap

except ImportError:

    raise ImportError(
        "\nSHAP is required.\n"
        "Install using:\n\n"
        "pip install shap\n"
    )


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


STAGE7_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "Minimum_panel"
    / "SW_07_minimum_panel_STRICT_TEMPORAL.xlsx"
)


OUTPUT_DIR = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "Selection_stability"
)


CHECKPOINT_DIR = (
    OUTPUT_DIR
    / "checkpoints"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "SW_08_selection_stability_bootstrap1.xlsx"
)


# =============================================================================
# BOOTSTRAP SETTINGS
# =============================================================================

# -------------------------------------------------------------------------
# TEST FIRST
# -------------------------------------------------------------------------

B_BOOTSTRAP = 200


# -------------------------------------------------------------------------
# Later change only to:
#
# B_BOOTSTRAP = 500
# -------------------------------------------------------------------------


# =============================================================================
# IMPORTANT:
#
# False:
#     continue from existing bootstrap checkpoints
#
# True:
#     delete previous bootstrap checkpoints and restart
# =============================================================================

RESET_CHECKPOINTS = False


# =============================================================================
# Cluster
# =============================================================================

SOURCE_COL = "水源地名称"


# =============================================================================
# Same model / WQI configuration
# =============================================================================

TARGET_COL = "WQI_Game_CRITIC_Entropy_WQM"

FEATURE_PREFIX = "q_"

CV_SPLITS = 5

RANDOM_STATE = 42


# =============================================================================
# PFI
#
# Keep consistent with Stage 6.
# =============================================================================

PFI_REPEATS = 30


# =============================================================================
# Minimum panel rule
# =============================================================================

RMSE_TOLERANCE_RATIO = 1.10


# =============================================================================
# Safety:
# allow failed bootstrap attempts, but require B_BOOTSTRAP successful runs.
# =============================================================================

MAX_ATTEMPTS_MULTIPLIER = 5


# =============================================================================
# Checkpoint files
# =============================================================================

SUMMARY_CHECKPOINT = (
    CHECKPOINT_DIR
    / "bootstrap_summary.csv"
)


FEATURE_CHECKPOINT = (
    CHECKPOINT_DIR
    / "bootstrap_feature_results.csv"
)


PANEL_CHECKPOINT = (
    CHECKPOINT_DIR
    / "bootstrap_selected_panels.csv"
)


FAILURE_CHECKPOINT = (
    CHECKPOINT_DIR
    / "bootstrap_failed_attempts.csv"
)


# =============================================================================
# 2. RESET CHECKPOINTS IF REQUESTED
# =============================================================================

if RESET_CHECKPOINTS:

    for path in [

        SUMMARY_CHECKPOINT,
        FEATURE_CHECKPOINT,
        PANEL_CHECKPOINT,
        FAILURE_CHECKPOINT
    ]:

        if path.exists():

            path.unlink()


# =============================================================================
# 3. BASIC FUNCTIONS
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
# CSV append helper
# =============================================================================

def append_csv(
    df,
    path
):

    if df is None:

        return


    if len(
        df
    ) == 0:

        return


    df.to_csv(

        path,

        mode="a",

        header=not path.exists(),

        index=False,

        encoding="utf-8-sig"
    )


# =============================================================================
# SHAP normalizer
# =============================================================================

def normalize_shap_values(
    values
):

    if isinstance(
        values,
        list
    ):

        if len(
            values
        ) != 1:

            raise ValueError(
                "Unexpected multi-output SHAP."
            )

        values = (
            values[0]
        )


    values = np.asarray(
        values
    )


    if values.ndim != 2:

        raise ValueError(
            f"Unexpected SHAP shape: "
            f"{values.shape}"
        )


    return values


# =============================================================================
# Deterministic unique ranking
#
# Importance descending.
#
# Exact ties are resolved by feature name.
# =============================================================================

def unique_rank(
    features,
    importance
):

    temp = pd.DataFrame({

        "feature":
            features,

        "importance":
            importance
    })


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
        len(
            temp
        ) + 1
    )


    rank_map = (
        temp.set_index(
            "feature"
        )[
            "rank"
        ]
    )


    return np.array(
        [
            rank_map[
                feature
            ]

            for feature in features
        ],
        dtype=int
    )


# =============================================================================
# Jaccard
# =============================================================================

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
        | b
    )


    if len(
        union
    ) == 0:

        return np.nan


    return (

        len(
            a
            & b
        )

        /

        len(
            union
        )
    )


# =============================================================================
# 4. REQUIRED FILES
# =============================================================================

for file_path in [

    WQI_FILE,
    SELECTED_MODEL_FILE,
    STAGE7_FILE
]:

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n"
            f"{file_path}"
        )


# =============================================================================
# 5. READ STAGE-7 REFERENCE PANEL
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ STRICT STAGE-7 REFERENCE"
)

print(
    "=" * 80
)


reference_panel_df = pd.read_excel(
    STAGE7_FILE,
    sheet_name="Selected_panel"
)


dataset_split = pd.read_excel(
    STAGE7_FILE,
    sheet_name="Dataset_split"
)


stage7_consensus = pd.read_excel(
    STAGE7_FILE,
    sheet_name="Consensus_ranking"
)


if "feature" not in reference_panel_df.columns:

    raise KeyError(
        "Selected_panel sheet has no 'feature'."
    )


REFERENCE_FEATURES = (
    reference_panel_df[
        "feature"
    ]
    .astype(str)
    .tolist()
)


REFERENCE_INDICATORS = (
    reference_panel_df[
        "indicator"
    ]
    .astype(str)
    .tolist()
)


REFERENCE_K = (
    len(
        REFERENCE_FEATURES
    )
)


print(
    f"Reference Stage-7 k* = "
    f"{REFERENCE_K}"
)


print(
    "\nReference P_SW_min:"
)


for i, indicator in enumerate(
    REFERENCE_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


# =============================================================================
# 6. READ DEVELOPMENT DATA ONLY
#
# 2025 is intentionally NOT read.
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
    "2025 is NOT loaded."
)


# =============================================================================
# 7. TARGET
# =============================================================================

def resolve_target_column(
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
                f"\nRequested target "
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
# 8. FEATURE UNIVERSE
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


# =============================================================================
# Use original model feature order
# =============================================================================

selected_model = joblib.load(
    SELECTED_MODEL_FILE
)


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
        FEATURES
    ):

        raise ValueError(
            "Model and Q_dev feature universes differ."
        )


    FEATURES = (
        model_features
    )


N_FEATURES = (
    len(
        FEATURES
    )
)


print(
    f"N features = "
    f"{N_FEATURES}"
)


# =============================================================================
# 9. MERGE DEVELOPMENT DATA
# =============================================================================

META_COLS = [

    "record_id",
    "年份",
    "采样时间",
    SOURCE_COL,
    "水源地类型",
    "行政区",
    "区县"
]


META_COLS = [

    c

    for c in META_COLS

    if c in wqi_dev.columns
]


if SOURCE_COL not in META_COLS:

    raise KeyError(
        f"Source cluster column "
        f"'{SOURCE_COL}' not found."
    )


meta = (

    wqi_dev[
        META_COLS
        + [
            TARGET_SOURCE
        ]
    ]

    .copy()

    .rename(
        columns={
            TARGET_SOURCE:
                "__TARGET__"
        }
    )
)


dev_data = (

    q_dev[
        [
            "record_id"
        ]
        + FEATURES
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
# 10. NUMERIC QC
# =============================================================================

for feature in FEATURES:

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
        FEATURES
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


if (
    dev_data[
        SOURCE_COL
    ]
    .isna()
    .any()
):

    raise ValueError(
        f"{SOURCE_COL} contains missing values."
    )


# =============================================================================
# 11. TEMPORAL KEY
# =============================================================================

def build_time_key(
    data
):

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


        n_unique = (

            t
            .dropna()
            .dt.normalize()
            .nunique()
        )


        if (
            valid_fraction >= 0.90

            and

            n_unique >= 3
        ):

            print(
                "Temporal key = sampling date"
            )


            return (
                t.dt.normalize()
            )


    if "年份" not in data.columns:

        raise ValueError(
            "No usable time field."
        )


    year = pd.to_numeric(
        data[
            "年份"
        ],
        errors="coerce"
    )


    print(
        "Temporal key fallback = year"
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
        "Invalid time values."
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
# 12. EXACT STAGE-7 SELECTION WINDOW
# =============================================================================

selection_row = (

    dataset_split.loc[
        dataset_split[
            "dataset"
        ]
        .eq(
            "Panel_selection_window"
        )
    ]
)


if len(
    selection_row
) != 1:

    raise ValueError(
        "Cannot uniquely identify "
        "Panel_selection_window."
    )


SELECTION_START = pd.to_datetime(
    selection_row.iloc[
        0
    ][
        "time_start"
    ]
)


SELECTION_END = pd.to_datetime(
    selection_row.iloc[
        0
    ][
        "time_end"
    ]
)


selection_data = (

    dev_data.loc[
        (
            dev_data[
                "__TIME__"
            ]
            >=
            SELECTION_START
        )

        &

        (
            dev_data[
                "__TIME__"
            ]
            <=
            SELECTION_END
        )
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
    "BOOTSTRAP SELECTION WINDOW"
)

print(
    "=" * 80
)


print(
    f"N = {len(selection_data)}"
)


print(
    f"Period: "
    f"{selection_data['__TIME__'].min()} "
    f"-> "
    f"{selection_data['__TIME__'].max()}"
)


# =============================================================================
# 13. SOURCE CLUSTERS
# =============================================================================

SOURCE_IDS = (

    selection_data[
        SOURCE_COL
    ]
    .astype(str)
    .unique()
)


SOURCE_IDS = np.array(
    sorted(
        SOURCE_IDS
    )
)


N_SOURCES = (
    len(
        SOURCE_IDS
    )
)


if N_SOURCES < 2:

    raise ValueError(
        "Too few source clusters."
    )


print(
    f"\nBootstrap cluster column: "
    f"{SOURCE_COL}"
)


print(
    f"N unique source clusters = "
    f"{N_SOURCES}"
)


# =============================================================================
# 14. FIXED TEMPORAL FOLDS
#
# The time boundaries remain fixed across bootstrap replicates.
# =============================================================================

BASE_TIMES = np.array(
    sorted(
        selection_data[
            "__TIME__"
        ].unique()
    )
)


actual_splits = min(
    CV_SPLITS,
    len(
        BASE_TIMES
    ) - 1
)


if actual_splits < 2:

    raise ValueError(
        "Insufficient selection-window time points."
    )


BASE_TIME_BLOCKS = np.array_split(
    BASE_TIMES,
    actual_splits + 1
)


def make_fixed_temporal_cv(
    data
):

    folds = []

    rows = []


    for fold in range(
        actual_splits
    ):

        train_times = np.concatenate(
            BASE_TIME_BLOCKS[
                :fold + 1
            ]
        )


        validation_times = (
            BASE_TIME_BLOCKS[
                fold + 1
            ]
        )


        train_idx = np.where(

            data[
                "__TIME__"
            ].isin(
                train_times
            )

        )[0]


        validation_idx = np.where(

            data[
                "__TIME__"
            ].isin(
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

            raise ValueError(
                f"Empty temporal fold "
                f"{fold + 1}."
            )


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


        if not (
            train_end
            <
            validation_start
        ):

            raise ValueError(
                f"Temporal leakage in fold "
                f"{fold + 1}."
            )


        folds.append(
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


    return (
        folds,
        pd.DataFrame(
            rows
        )
    )


# =============================================================================
# 15. BASE TEMPORAL FOLD QC
# =============================================================================

base_cv, base_cv_summary = (
    make_fixed_temporal_cv(
        selection_data
    )
)


print(
    "\nFixed bootstrap temporal folds:"
)


print(
    base_cv_summary.to_string(
        index=False
    )
)


# =============================================================================
# 16. CLUSTER BOOTSTRAP SAMPLE
# =============================================================================

def make_source_bootstrap(
    data,
    sampled_sources,
    bootstrap_id
):

    frames = []


    for draw_number, source in enumerate(
        sampled_sources,
        start=1
    ):

        cluster = (

            data.loc[
                data[
                    SOURCE_COL
                ]
                .astype(str)
                .eq(
                    str(
                        source
                    )
                )
            ]

            .copy()
        )


        if len(
            cluster
        ) == 0:

            continue


        cluster[
            "__BOOT_DRAW__"
        ] = (
            draw_number
        )


        cluster[
            "__BOOT_SOURCE_INSTANCE__"
        ] = (

            str(
                source
            )

            + "__draw_"

            + str(
                draw_number
            )
        )


        cluster[
            "__BOOT_RECORD_ID__"
        ] = (

            cluster[
                "record_id"
            ]
            .astype(str)

            + "__B"

            + str(
                bootstrap_id
            )

            + "__D"

            + str(
                draw_number
            )
        )


        frames.append(
            cluster
        )


    if len(
        frames
    ) == 0:

        raise ValueError(
            "Bootstrap sample is empty."
        )


    boot = pd.concat(
        frames,
        ignore_index=True
    )


    boot = (

        boot

        .sort_values(
            [
                "__TIME__",
                "__BOOT_RECORD_ID__"
            ]
        )

        .reset_index(
            drop=True
        )
    )


    return boot


# =============================================================================
# 17. SHAP + PFI FOR ONE BOOTSTRAP
# =============================================================================

def calculate_bootstrap_importance(
    boot_data,
    folds,
    bootstrap_seed
):

    n_features = (
        len(
            FEATURES
        )
    )


    # -------------------------------------------------------------------------
    # OOF SHAP pooling
    # -------------------------------------------------------------------------

    shap_abs_sum = np.zeros(
        n_features,
        dtype=float
    )


    shap_n = 0


    shap_fold_ranks = []


    # -------------------------------------------------------------------------
    # PFI
    # -------------------------------------------------------------------------

    pfi_fold_values = []

    pfi_fold_ranks = []


    for fold_number, (
        train_idx,
        validation_idx
    ) in enumerate(
        folds,
        start=1
    ):


        train = (
            boot_data.iloc[
                train_idx
            ]
        )


        validation = (
            boot_data.iloc[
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


        X_val = (
            validation[
                FEATURES
            ]
            .copy()
        )


        y_val = (
            validation[
                "__TARGET__"
            ]
        )


        # ---------------------------------------------------------------------
        # Fit frozen model on past only
        # ---------------------------------------------------------------------

        model = clone(
            selected_model
        )


        model.fit(
            X_train,
            y_train
        )


        # =====================================================================
        # SHAP
        # =====================================================================

        explainer = shap.TreeExplainer(
            model
        )


        shap_values = (
            explainer.shap_values(
                X_val
            )
        )


        shap_values = (
            normalize_shap_values(
                shap_values
            )
        )


        fold_mean_abs = (

            np.abs(
                shap_values
            )

            .mean(
                axis=0
            )
        )


        fold_shap_rank = (
            unique_rank(
                FEATURES,
                fold_mean_abs
            )
        )


        shap_fold_ranks.append(
            fold_shap_rank
        )


        shap_abs_sum += (

            np.abs(
                shap_values
            )

            .sum(
                axis=0
            )
        )


        shap_n += (
            len(
                X_val
            )
        )


        # =====================================================================
        # PFI
        # =====================================================================

        baseline_pred = (
            model.predict(
                X_val
            )
        )


        baseline_metrics = (
            calculate_metrics(
                y_val,
                baseline_pred
            )
        )


        fold_pfi = np.zeros(
            n_features,
            dtype=float
        )


        for feature_index, feature in enumerate(
            FEATURES
        ):


            repeat_values = []


            original_values = (

                X_val[
                    feature
                ]
                .to_numpy(
                    copy=True
                )
            )


            for repeat in range(
                PFI_REPEATS
            ):


                seed = (

                    int(
                        bootstrap_seed
                    )

                    + fold_number
                    * 100000

                    + feature_index
                    * 1000

                    + repeat
                )


                rng = np.random.default_rng(
                    seed
                )


                X_perm = (
                    X_val.copy()
                )


                X_perm[
                    feature
                ] = rng.permutation(
                    original_values
                )


                perm_pred = (
                    model.predict(
                        X_perm
                    )
                )


                perm_rmse = rmse(
                    y_val,
                    perm_pred
                )


                repeat_values.append(

                    perm_rmse

                    -

                    baseline_metrics[
                        "RMSE"
                    ]
                )


            fold_pfi[
                feature_index
            ] = np.mean(
                repeat_values
            )


        pfi_fold_values.append(
            fold_pfi
        )


        fold_pfi_rank = (
            unique_rank(
                FEATURES,
                fold_pfi
            )
        )


        pfi_fold_ranks.append(
            fold_pfi_rank
        )


    # =============================================================================
    # Aggregate OOF SHAP
    # =============================================================================

    if shap_n == 0:

        raise ValueError(
            "No OOF SHAP observations."
        )


    shap_importance = (

        shap_abs_sum
        / shap_n
    )


    SHAP_rank = (
        unique_rank(
            FEATURES,
            shap_importance
        )
    )


    shap_fold_ranks = np.asarray(
        shap_fold_ranks
    )


    SHAP_rank_sd = (

        shap_fold_ranks.std(
            axis=0,
            ddof=1
        )

        if len(
            shap_fold_ranks
        ) > 1

        else np.zeros(
            n_features
        )
    )


    # =============================================================================
    # Aggregate PFI
    #
    # Equal weight across temporal folds,
    # consistent with Stage 6.
    # =============================================================================

    pfi_fold_values = np.asarray(
        pfi_fold_values
    )


    PFI_importance = (

        pfi_fold_values.mean(
            axis=0
        )
    )


    PFI_rank = (
        unique_rank(
            FEATURES,
            PFI_importance
        )
    )


    pfi_fold_ranks = np.asarray(
        pfi_fold_ranks
    )


    PFI_rank_sd = (

        pfi_fold_ranks.std(
            axis=0,
            ddof=1
        )

        if len(
            pfi_fold_ranks
        ) > 1

        else np.zeros(
            n_features
        )
    )


    # =============================================================================
    # Consensus
    # =============================================================================

    importance_df = pd.DataFrame({

        "feature":
            FEATURES,

        "indicator":
            [
                f[
                    len(
                        FEATURE_PREFIX
                    ):
                ]

                for f in FEATURES
            ],

        "SHAP_mean_abs":
            shap_importance,

        "SHAP_rank":
            SHAP_rank,

        "SHAP_fold_rank_sd":
            SHAP_rank_sd,

        "PFI_RMSE_increase":
            PFI_importance,

        "PFI_rank":
            PFI_rank,

        "PFI_fold_rank_sd":
            PFI_rank_sd
    })


    importance_df[
        "consensus_mean_rank"
    ] = (

        importance_df[
            "SHAP_rank"
        ]

        +

        importance_df[
            "PFI_rank"
        ]

    ) / 2.0


    importance_df[
        "combined_rank_instability"
    ] = np.sqrt(

        importance_df[
            "SHAP_fold_rank_sd"
        ] ** 2

        +

        importance_df[
            "PFI_fold_rank_sd"
        ] ** 2
    )


    # -------------------------------------------------------------------------
    # Same predefined consensus logic as Stage 7
    # -------------------------------------------------------------------------

    importance_df = (

        importance_df

        .sort_values(
            [
                "consensus_mean_rank",
                "PFI_rank",
                "combined_rank_instability",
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


    importance_df[
        "consensus_rank"
    ] = np.arange(
        1,
        len(
            importance_df
        ) + 1
    )


    return importance_df


# =============================================================================
# 18. NESTED SUBSET SELECTION FOR ONE BOOTSTRAP
# =============================================================================

def select_minimum_panel(
    boot_data,
    folds,
    consensus_df
):

    ordered_features = (
        consensus_df[
            "feature"
        ]
        .tolist()
    )


    rows = []


    for k in range(
        1,
        len(
            ordered_features
        ) + 1
    ):


        subset = (
            ordered_features[
                :k
            ]
        )


        fold_metrics = []


        for train_idx, validation_idx in folds:


            train = (
                boot_data.iloc[
                    train_idx
                ]
            )


            validation = (
                boot_data.iloc[
                    validation_idx
                ]
            )


            model = clone(
                selected_model
            )


            model.fit(
                train[
                    subset
                ],
                train[
                    "__TARGET__"
                ]
            )


            pred = (
                model.predict(
                    validation[
                        subset
                    ]
                )
            )


            metrics = (
                calculate_metrics(
                    validation[
                        "__TARGET__"
                    ],
                    pred
                )
            )


            fold_metrics.append(
                metrics
            )


        fold_df = pd.DataFrame(
            fold_metrics
        )


        n_folds = (
            len(
                fold_df
            )
        )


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


        mean_RMSE = (
            fold_df[
                "RMSE"
            ].mean()
        )


        mean_MAE = (
            fold_df[
                "MAE"
            ].mean()
        )


        rows.append({

            "k":
                k,

            "mean_R2":
                mean_R2,

            "SE_R2":
                SE_R2,

            "mean_RMSE":
                mean_RMSE,

            "mean_MAE":
                mean_MAE
        })


    nested = pd.DataFrame(
        rows
    )


    # =========================================================================
    # Best R2
    # =========================================================================

    best_order = (

        nested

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


    best = (
        best_order.iloc[
            0
        ]
    )


    k_best = int(
        best[
            "k"
        ]
    )


    R2_best = float(
        best[
            "mean_R2"
        ]
    )


    SE_best = float(
        best[
            "SE_R2"
        ]
    )


    one_SE_threshold = (

        R2_best
        -
        SE_best
    )


    best_mean_RMSE = float(

        nested[
            "mean_RMSE"
        ].min()
    )


    RMSE_threshold = (

        RMSE_TOLERANCE_RATIO

        *

        best_mean_RMSE
    )


    nested[
        "one_SE_pass"
    ] = (

        nested[
            "mean_R2"
        ]

        >=

        one_SE_threshold
    )


    nested[
        "RMSE_pass"
    ] = (

        nested[
            "mean_RMSE"
        ]

        <=

        RMSE_threshold
    )


    nested[
        "eligible"
    ] = (

        nested[
            "one_SE_pass"
        ]

        &

        nested[
            "RMSE_pass"
        ]
    )


    eligible = (

        nested.loc[
            nested[
                "eligible"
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
            "No nested subset satisfies "
            "one-SE + RMSE constraints."
        )


    selected = (
        eligible.iloc[
            0
        ]
    )


    k_star = int(
        selected[
            "k"
        ]
    )


    selected_features = (
        ordered_features[
            :k_star
        ]
    )


    return {

        "k_best":
            k_best,

        "R2_best":
            R2_best,

        "SE_best":
            SE_best,

        "one_SE_threshold":
            one_SE_threshold,

        "best_mean_RMSE":
            best_mean_RMSE,

        "RMSE_threshold":
            RMSE_threshold,

        "k_star":
            k_star,

        "selected_features":
            selected_features,

        "selected_mean_R2":
            float(
                selected[
                    "mean_R2"
                ]
            ),

        "selected_mean_RMSE":
            float(
                selected[
                    "mean_RMSE"
                ]
            ),

        "selected_mean_MAE":
            float(
                selected[
                    "mean_MAE"
                ]
            )
    }


# =============================================================================
# 19. RESUME STATUS
# =============================================================================

if SUMMARY_CHECKPOINT.exists():

    previous_summary = pd.read_csv(
        SUMMARY_CHECKPOINT,
        encoding="utf-8-sig"
    )


    completed_bootstrap_ids = (

        previous_summary[
            "bootstrap_id"
        ]
        .astype(int)
        .unique()
    )


    valid_count = (
        len(
            completed_bootstrap_ids
        )
    )


    last_attempt = int(

        previous_summary[
            "attempt_id"
        ].max()
    )


else:

    previous_summary = pd.DataFrame()

    valid_count = 0

    last_attempt = 0


print(
    "\n"
    + "=" * 80
)

print(
    "BOOTSTRAP RESUME STATUS"
)

print(
    "=" * 80
)


print(
    f"Requested valid bootstrap replicates = "
    f"{B_BOOTSTRAP}"
)


print(
    f"Already completed = "
    f"{valid_count}"
)


if valid_count >= B_BOOTSTRAP:

    print(
        "Requested bootstrap total already completed."
    )


# =============================================================================
# 20. BOOTSTRAP LOOP
# =============================================================================

attempt_id = (
    last_attempt
)


max_total_attempts = (

    max(
        B_BOOTSTRAP,
        1
    )

    *

    MAX_ATTEMPTS_MULTIPLIER
)


while valid_count < B_BOOTSTRAP:


    attempt_id += 1


    if attempt_id > max_total_attempts:

        raise RuntimeError(
            "Too many failed bootstrap attempts."
        )


    bootstrap_id = (
        valid_count
        + 1
    )


    seed = (

        RANDOM_STATE

        +

        attempt_id
        * 10007
    )


    print(
        "\n"
        + "=" * 80
    )


    print(
        f"BOOTSTRAP "
        f"{bootstrap_id}/{B_BOOTSTRAP} "
        f"(attempt {attempt_id})"
    )


    print(
        "=" * 80
    )


    try:

        # =====================================================================
        # Source-level resampling
        # =====================================================================

        rng = np.random.default_rng(
            seed
        )


        sampled_sources = rng.choice(

            SOURCE_IDS,

            size=
                N_SOURCES,

            replace=
                True
        )


        boot_data = (
            make_source_bootstrap(

                selection_data,

                sampled_sources,

                bootstrap_id
            )
        )


        n_unique_sampled_sources = (
            len(
                np.unique(
                    sampled_sources
                )
            )
        )


        print(
            f"Bootstrap rows = "
            f"{len(boot_data)}"
        )


        print(
            f"Unique source clusters represented = "
            f"{n_unique_sampled_sources}/"
            f"{N_SOURCES}"
        )


        # =====================================================================
        # Fixed strict temporal folds
        # =====================================================================

        folds, fold_summary = (
            make_fixed_temporal_cv(
                boot_data
            )
        )


        # =====================================================================
        # SHAP + PFI
        # =====================================================================

        importance_df = (
            calculate_bootstrap_importance(

                boot_data,

                folds,

                seed
            )
        )


        # =====================================================================
        # Nested subsets + one-SE
        # =====================================================================

        selection_result = (
            select_minimum_panel(

                boot_data,

                folds,

                importance_df
            )
        )


        k_star = (
            selection_result[
                "k_star"
            ]
        )


        selected_features = (
            selection_result[
                "selected_features"
            ]
        )


        selected_indicators = [

            feature[
                len(
                    FEATURE_PREFIX
                ):
            ]

            for feature in selected_features
        ]


        jaccard_reference = jaccard(

            selected_features,

            REFERENCE_FEATURES
        )


        print(
            f"k* = {k_star}"
        )


        print(
            "Selected:"
        )


        print(
            " | ".join(
                selected_indicators
            )
        )


        print(
            f"Jaccard vs Stage-7 panel = "
            f"{jaccard_reference:.4f}"
        )


        # =====================================================================
        # Feature-level output
        # =====================================================================

        importance_df[
            "bootstrap_id"
        ] = (
            bootstrap_id
        )


        importance_df[
            "attempt_id"
        ] = (
            attempt_id
        )


        importance_df[
            "selected"
        ] = (

            importance_df[
                "feature"
            ]
            .isin(
                selected_features
            )
            .astype(int)
        )


        feature_output_cols = [

            "bootstrap_id",
            "attempt_id",

            "feature",
            "indicator",

            "SHAP_mean_abs",
            "SHAP_rank",
            "SHAP_fold_rank_sd",

            "PFI_RMSE_increase",
            "PFI_rank",
            "PFI_fold_rank_sd",

            "consensus_mean_rank",
            "combined_rank_instability",
            "consensus_rank",

            "selected"
        ]


        append_csv(

            importance_df[
                feature_output_cols
            ],

            FEATURE_CHECKPOINT
        )


        # =====================================================================
        # Selected-panel checkpoint
        # =====================================================================

        panel_rows = []


        for panel_order, feature in enumerate(
            selected_features,
            start=1
        ):

            panel_rows.append({

                "bootstrap_id":
                    bootstrap_id,

                "attempt_id":
                    attempt_id,

                "panel_order":
                    panel_order,

                "feature":
                    feature,

                "indicator":
                    feature[
                        len(
                            FEATURE_PREFIX
                        ):
                    ]
            })


        append_csv(

            pd.DataFrame(
                panel_rows
            ),

            PANEL_CHECKPOINT
        )


        # =====================================================================
        # Summary checkpoint
        # =====================================================================

        summary_row = pd.DataFrame(
            [
                {
                    "bootstrap_id":
                        bootstrap_id,

                    "attempt_id":
                        attempt_id,

                    "seed":
                        seed,

                    "bootstrap_N":
                        len(
                            boot_data
                        ),

                    "N_source_draws":
                        N_SOURCES,

                    "N_unique_sources":
                        n_unique_sampled_sources,

                    "k_best":
                        selection_result[
                            "k_best"
                        ],

                    "R2_best":
                        selection_result[
                            "R2_best"
                        ],

                    "SE_best":
                        selection_result[
                            "SE_best"
                        ],

                    "one_SE_threshold":
                        selection_result[
                            "one_SE_threshold"
                        ],

                    "best_mean_RMSE":
                        selection_result[
                            "best_mean_RMSE"
                        ],

                    "RMSE_threshold":
                        selection_result[
                            "RMSE_threshold"
                        ],

                    "k_star":
                        k_star,

                    "selected_mean_R2":
                        selection_result[
                            "selected_mean_R2"
                        ],

                    "selected_mean_RMSE":
                        selection_result[
                            "selected_mean_RMSE"
                        ],

                    "selected_mean_MAE":
                        selection_result[
                            "selected_mean_MAE"
                        ],

                    "jaccard_vs_reference":
                        jaccard_reference,

                    "selected_indicators":
                        " | ".join(
                            selected_indicators
                        )
                }
            ]
        )


        append_csv(
            summary_row,
            SUMMARY_CHECKPOINT
        )


        valid_count += 1


        print(
            f"Completed valid bootstrap "
            f"{valid_count}/{B_BOOTSTRAP}"
        )


    except Exception as e:


        print(
            "\nBOOTSTRAP FAILED:"
        )


        print(
            str(e)
        )


        failure_row = pd.DataFrame(
            [
                {
                    "attempt_id":
                        attempt_id,

                    "seed":
                        seed,

                    "error":
                        str(
                            e
                        )
                }
            ]
        )


        append_csv(
            failure_row,
            FAILURE_CHECKPOINT
        )


# =============================================================================
# 21. READ COMPLETE CHECKPOINT RESULTS
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "AGGREGATE BOOTSTRAP RESULTS"
)

print(
    "=" * 80
)


bootstrap_summary = pd.read_csv(
    SUMMARY_CHECKPOINT,
    encoding="utf-8-sig"
)


bootstrap_features = pd.read_csv(
    FEATURE_CHECKPOINT,
    encoding="utf-8-sig"
)


bootstrap_panels = pd.read_csv(
    PANEL_CHECKPOINT,
    encoding="utf-8-sig"
)


# =============================================================================
# Only use first B_BOOTSTRAP valid replicates
# =============================================================================

valid_ids = (

    sorted(
        bootstrap_summary[
            "bootstrap_id"
        ]
        .astype(int)
        .unique()
    )

    [
        :B_BOOTSTRAP
    ]
)


bootstrap_summary = (

    bootstrap_summary.loc[
        bootstrap_summary[
            "bootstrap_id"
        ]
        .isin(
            valid_ids
        )
    ]

    .copy()
)


bootstrap_features = (

    bootstrap_features.loc[
        bootstrap_features[
            "bootstrap_id"
        ]
        .isin(
            valid_ids
        )
    ]

    .copy()
)


bootstrap_panels = (

    bootstrap_panels.loc[
        bootstrap_panels[
            "bootstrap_id"
        ]
        .isin(
            valid_ids
        )
    ]

    .copy()
)


N_VALID = (
    len(
        valid_ids
    )
)


print(
    f"Valid bootstrap replicates used = "
    f"{N_VALID}"
)


# =============================================================================
# 22. INDICATOR SELECTION STABILITY
# =============================================================================

stability_rows = []


reference_rank_map = (

    stage7_consensus

    .set_index(
        "feature"
    )[
        "consensus_rank"
    ]

    .to_dict()
)


for feature in FEATURES:


    g = (

        bootstrap_features.loc[
            bootstrap_features[
                "feature"
            ]
            .eq(
                feature
            )
        ]

        .copy()
    )


    if len(
        g
    ) == 0:

        continue


    indicator = (
        g[
            "indicator"
        ]
        .iloc[
            0
        ]
    )


    rank_q25 = (
        g[
            "consensus_rank"
        ]
        .quantile(
            0.25
        )
    )


    rank_q75 = (
        g[
            "consensus_rank"
        ]
        .quantile(
            0.75
        )
    )


    stability_rows.append({

        "feature":
            feature,

        "indicator":
            indicator,

        "Stage7_consensus_rank":
            reference_rank_map.get(
                feature,
                np.nan
            ),

        "Stage7_selected":
            int(
                feature
                in REFERENCE_FEATURES
            ),

        # ---------------------------------------------------------------------
        # Main outcome
        # ---------------------------------------------------------------------

        "SelectionFrequency":
            g[
                "selected"
            ].mean(),

        "SelectionPercent":
            100
            * g[
                "selected"
            ].mean(),

        # ---------------------------------------------------------------------
        # Consensus rank
        # ---------------------------------------------------------------------

        "MedianRank":
            g[
                "consensus_rank"
            ].median(),

        "Rank_Q25":
            rank_q25,

        "Rank_Q75":
            rank_q75,

        "Rank_IQR":
            (
                rank_q75
                -
                rank_q25
            ),

        "Rank_min":
            g[
                "consensus_rank"
            ].min(),

        "Rank_max":
            g[
                "consensus_rank"
            ].max(),

        # ---------------------------------------------------------------------
        # SHAP stability
        # ---------------------------------------------------------------------

        "Median_SHAP_rank":
            g[
                "SHAP_rank"
            ].median(),

        "IQR_SHAP_rank":
            (
                g[
                    "SHAP_rank"
                ]
                .quantile(
                    0.75
                )

                -

                g[
                    "SHAP_rank"
                ]
                .quantile(
                    0.25
                )
            ),

        "Median_SHAP_mean_abs":
            g[
                "SHAP_mean_abs"
            ].median(),

        # ---------------------------------------------------------------------
        # PFI stability
        # ---------------------------------------------------------------------

        "Median_PFI_rank":
            g[
                "PFI_rank"
            ].median(),

        "IQR_PFI_rank":
            (
                g[
                    "PFI_rank"
                ]
                .quantile(
                    0.75
                )

                -

                g[
                    "PFI_rank"
                ]
                .quantile(
                    0.25
                )
            ),

        "Median_PFI_RMSE_increase":
            g[
                "PFI_RMSE_increase"
            ].median()
    })


selection_stability = pd.DataFrame(
    stability_rows
)


selection_stability = (

    selection_stability

    .sort_values(
        [
            "SelectionFrequency",
            "MedianRank",
            "Stage7_consensus_rank"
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


selection_stability[
    "stability_order"
] = np.arange(
    1,
    len(
        selection_stability
    ) + 1
)


order_col = (
    selection_stability.pop(
        "stability_order"
    )
)


selection_stability.insert(
    0,
    "stability_order",
    order_col
)


# =============================================================================
# 23. PANEL SIZE STABILITY
# =============================================================================

k_values = (

    bootstrap_summary[
        "k_star"
    ]
    .astype(int)
)


panel_size_summary = pd.DataFrame(
    [
        {
            "B_valid":
                N_VALID,

            "Stage7_reference_k":
                REFERENCE_K,

            "mean_k":
                k_values.mean(),

            "sd_k":
                k_values.std(
                    ddof=1
                ),

            "median_k":
                k_values.median(),

            "q25_k":
                k_values.quantile(
                    0.25
                ),

            "q75_k":
                k_values.quantile(
                    0.75
                ),

            "IQR_k":
                (
                    k_values.quantile(
                        0.75
                    )

                    -

                    k_values.quantile(
                        0.25
                    )
                ),

            "min_k":
                k_values.min(),

            "max_k":
                k_values.max()
        }
    ]
)


panel_size_distribution = (

    k_values

    .value_counts()

    .sort_index()

    .rename_axis(
        "k_star"
    )

    .reset_index(
        name="N_bootstrap"
    )
)


panel_size_distribution[
    "frequency"
] = (

    panel_size_distribution[
        "N_bootstrap"
    ]

    /

    N_VALID
)


panel_size_distribution[
    "percent"
] = (

    100

    * panel_size_distribution[
        "frequency"
    ]
)


# =============================================================================
# 24. JACCARD VS ORIGINAL STAGE-7 PANEL
# =============================================================================

jaccard_vs_reference = (

    bootstrap_summary[
        [
            "bootstrap_id",
            "k_star",
            "jaccard_vs_reference",
            "selected_indicators"
        ]
    ]

    .copy()
)


jaccard_reference_summary = pd.DataFrame(
    [
        {
            "mean_Jaccard":
                jaccard_vs_reference[
                    "jaccard_vs_reference"
                ].mean(),

            "sd_Jaccard":
                jaccard_vs_reference[
                    "jaccard_vs_reference"
                ].std(
                    ddof=1
                ),

            "median_Jaccard":
                jaccard_vs_reference[
                    "jaccard_vs_reference"
                ].median(),

            "q25_Jaccard":
                jaccard_vs_reference[
                    "jaccard_vs_reference"
                ].quantile(
                    0.25
                ),

            "q75_Jaccard":
                jaccard_vs_reference[
                    "jaccard_vs_reference"
                ].quantile(
                    0.75
                ),

            "min_Jaccard":
                jaccard_vs_reference[
                    "jaccard_vs_reference"
                ].min(),

            "max_Jaccard":
                jaccard_vs_reference[
                    "jaccard_vs_reference"
                ].max()
        }
    ]
)


# =============================================================================
# 25. PAIRWISE BOOTSTRAP PANEL JACCARD
# =============================================================================

panel_sets = {}


for bootstrap_id, g in bootstrap_panels.groupby(
    "bootstrap_id"
):

    panel_sets[
        int(
            bootstrap_id
        )
    ] = set(
        g[
            "feature"
        ]
        .astype(str)
        .tolist()
    )


pairwise_rows = []


for b1, b2 in combinations(
    sorted(
        panel_sets.keys()
    ),
    2
):

    J = jaccard(
        panel_sets[
            b1
        ],
        panel_sets[
            b2
        ]
    )


    pairwise_rows.append({

        "bootstrap_1":
            b1,

        "bootstrap_2":
            b2,

        "Jaccard":
            J
    })


pairwise_jaccard = pd.DataFrame(
    pairwise_rows
)


if len(
    pairwise_jaccard
) > 0:

    pairwise_jaccard_summary = pd.DataFrame(
        [
            {
                "N_pairs":
                    len(
                        pairwise_jaccard
                    ),

                "mean_Jaccard":
                    pairwise_jaccard[
                        "Jaccard"
                    ].mean(),

                "sd_Jaccard":
                    pairwise_jaccard[
                        "Jaccard"
                    ].std(
                        ddof=1
                    ),

                "median_Jaccard":
                    pairwise_jaccard[
                        "Jaccard"
                    ].median(),

                "q25_Jaccard":
                    pairwise_jaccard[
                        "Jaccard"
                    ].quantile(
                        0.25
                    ),

                "q75_Jaccard":
                    pairwise_jaccard[
                        "Jaccard"
                    ].quantile(
                        0.75
                    ),

                "min_Jaccard":
                    pairwise_jaccard[
                        "Jaccard"
                    ].min(),

                "max_Jaccard":
                    pairwise_jaccard[
                        "Jaccard"
                    ].max()
            }
        ]
    )


else:

    pairwise_jaccard_summary = (
        pd.DataFrame()
    )


# =============================================================================
# 26. FAILED ATTEMPTS
# =============================================================================

if FAILURE_CHECKPOINT.exists():

    failed_attempts = pd.read_csv(
        FAILURE_CHECKPOINT,
        encoding="utf-8-sig"
    )


else:

    failed_attempts = pd.DataFrame(
        columns=[
            "attempt_id",
            "seed",
            "error"
        ]
    )


# =============================================================================
# 27. METHODS CONFIG
# =============================================================================

methods_config = pd.DataFrame(
    [

        {
            "item":
                "System",

            "value":
                (
                    "All surface-water source sites "
                    "analyzed jointly"
                )
        },

        {
            "item":
                "Bootstrap unit",

            "value":
                SOURCE_COL
        },

        {
            "item":
                "Requested successful bootstrap B",

            "value":
                B_BOOTSTRAP
        },

        {
            "item":
                "Valid bootstrap B",

            "value":
                N_VALID
        },

        {
            "item":
                "Stage-7 reference k",

            "value":
                REFERENCE_K
        },

        {
            "item":
                "Bootstrap time window",

            "value":
                (
                    f"{SELECTION_START} "
                    f"to "
                    f"{SELECTION_END}"
                )
        },

        {
            "item":
                "Temporal CV",

            "value":
                (
                    "Fixed expanding-window folds "
                    "from Stage-7 selection window"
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
                    "not re-tuned in bootstrap"
                )
        },

        {
            "item":
                "SHAP",

            "value":
                (
                    "OOF temporal TreeSHAP "
                    "recomputed in every bootstrap"
                )
        },

        {
            "item":
                "PFI repeats",

            "value":
                PFI_REPEATS
        },

        {
            "item":
                "PFI",

            "value":
                (
                    "OOF future-validation RMSE "
                    "increase after permutation"
                )
        },

        {
            "item":
                "Consensus rank",

            "value":
                (
                    "(SHAP rank + PFI rank)/2; "
                    "ties by PFI rank, "
                    "then rank stability"
                )
        },

        {
            "item":
                "Nested panel selection",

            "value":
                (
                    "One-SE R2 rule + "
                    "RMSE auxiliary constraint"
                )
        },

        {
            "item":
                "RMSE tolerance ratio",

            "value":
                RMSE_TOLERANCE_RATIO
        },

        {
            "item":
                "Late development",

            "value":
                "Not used"
        },

        {
            "item":
                "2025",

            "value":
                "Not loaded / not used"
        },

        {
            "item":
                "Checkpoint resume",

            "value":
                True
        }
    ]
)


# =============================================================================
# 28. CONSOLE SUMMARY
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "SELECTION STABILITY RESULTS"
)

print(
    "=" * 80
)


print(
    "\nPanel size:"
)


print(
    panel_size_summary.to_string(
        index=False
    )
)


print(
    "\nTop selection frequencies:"
)


print(

    selection_stability[
        [
            "stability_order",
            "indicator",
            "Stage7_selected",
            "SelectionPercent",
            "MedianRank",
            "Rank_IQR",
            "Median_SHAP_rank",
            "Median_PFI_rank"
        ]
    ]

    .to_string(
        index=False
    )
)


print(
    "\nJaccard vs Stage-7 reference:"
)


print(
    jaccard_reference_summary.to_string(
        index=False
    )
)


if len(
    pairwise_jaccard_summary
) > 0:

    print(
        "\nBootstrap-panel pairwise Jaccard:"
    )


    print(
        pairwise_jaccard_summary.to_string(
            index=False
        )
    )


# =============================================================================
# 29. WRITE FINAL WORKBOOK
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE STAGE-8 WORKBOOK"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    reference_panel_df.to_excel(
        writer,
        sheet_name="Stage7_reference_panel",
        index=False
    )


    base_cv_summary.to_excel(
        writer,
        sheet_name="Temporal_CV_design",
        index=False
    )


    selection_stability.to_excel(
        writer,
        sheet_name="Selection_stability",
        index=False
    )


    panel_size_summary.to_excel(
        writer,
        sheet_name="Panel_size_summary",
        index=False
    )


    panel_size_distribution.to_excel(
        writer,
        sheet_name="Panel_size_distribution",
        index=False
    )


    bootstrap_summary.to_excel(
        writer,
        sheet_name="Bootstrap_summary",
        index=False
    )


    bootstrap_features.to_excel(
        writer,
        sheet_name="Bootstrap_feature_results",
        index=False
    )


    bootstrap_panels.to_excel(
        writer,
        sheet_name="Bootstrap_panels",
        index=False
    )


    jaccard_vs_reference.to_excel(
        writer,
        sheet_name="Jaccard_vs_reference",
        index=False
    )


    jaccard_reference_summary.to_excel(
        writer,
        sheet_name="Jaccard_ref_summary",
        index=False
    )


    if len(
        pairwise_jaccard
    ) > 0:

        pairwise_jaccard.to_excel(
            writer,
            sheet_name="Pairwise_Jaccard",
            index=False
        )


    if len(
        pairwise_jaccard_summary
    ) > 0:

        pairwise_jaccard_summary.to_excel(
            writer,
            sheet_name="Pairwise_J_summary",
            index=False
        )


    failed_attempts.to_excel(
        writer,
        sheet_name="Failed_attempts",
        index=False
    )


    methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 30. MAIN CSV EXPORTS
# =============================================================================

selection_stability.to_csv(

    OUTPUT_DIR
    / "SW_08_selection_stability.csv",

    index=False,

    encoding="utf-8-sig"
)


panel_size_distribution.to_csv(

    OUTPUT_DIR
    / "SW_08_panel_size_distribution.csv",

    index=False,

    encoding="utf-8-sig"
)


bootstrap_summary.to_csv(

    OUTPUT_DIR
    / "SW_08_bootstrap_summary_final.csv",

    index=False,

    encoding="utf-8-sig"
)


# =============================================================================
# 31. FINAL REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "STAGE 8 COMPLETED"
)

print(
    "=" * 80
)


print(
    f"\nValid source-level bootstrap replicates: "
    f"{N_VALID}"
)


print(
    f"Stage-7 reference panel size: "
    f"{REFERENCE_K}"
)


print(
    f"Bootstrap median k*: "
    f"{k_values.median():.2f}"
)


print(
    f"Bootstrap IQR k*: "
    f"{k_values.quantile(0.25):.2f} "
    f"to "
    f"{k_values.quantile(0.75):.2f}"
)


print(
    "\nMain output:"
)


print(
    OUTPUT_FILE
)


print(
    "\nCheckpoint directory:"
)


print(
    CHECKPOINT_DIR
)


print(
    "\nTo extend to B=500:"
)


print(
    "1. Set B_BOOTSTRAP = 500"
)


print(
    "2. Keep RESET_CHECKPOINTS = False"
)


print(
    "3. Run this same script again"
)
