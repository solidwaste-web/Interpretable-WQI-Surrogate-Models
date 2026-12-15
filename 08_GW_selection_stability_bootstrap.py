# -*- coding: utf-8 -*-

"""
08_GW_selection_stability_bootstrap.py
===============================================================================

Groundwater Stage 8
Source-level cluster bootstrap selection stability

STRICT DESIGN
-------------
Selection window:
    exactly Stage-5/6/7 frozen 2021-2023 valid-date records

Temporal folds:
    exactly Stage-5 frozen 5 expanding-date folds

Bootstrap unit:
    水源地名称

If a source is sampled:
    ALL observations of that source in the frozen selection window
    are included.

If the same source is sampled multiple times:
    its complete trajectory is duplicated with a unique bootstrap
    source-instance ID.

Each bootstrap replicate repeats:
    source cluster resampling
    -> temporal OOF SHAP
    -> temporal OOF PFI
    -> SHAP/PFI consensus ranking
    -> nested panels S1...S37
    -> one-SE + RMSE auxiliary selection
    -> bootstrap k*
    -> bootstrap minimum panel

FROZEN:
    HistGradientBoosting model family/hyperparameters from Stage 4

NOT USED:
    2024
    2025

This stage estimates INDICATOR-SELECTION uncertainty,
not model-family uncertainty.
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
import shap


warnings.filterwarnings("ignore", category=UserWarning)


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

STAGE7_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "Minimum_panel"
    / "GW_07_minimum_panel_STRICT_TEMPORAL.xlsx"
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
    / "Selection_stability"
)

CHECKPOINT_DIR = (
    OUTPUT_DIR
    / "checkpoints"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "GW_08_selection_stability_bootstrap1.xlsx"
)

SUMMARY_CSV = CHECKPOINT_DIR / "bootstrap_summary1.csv"
FEATURE_CSV = CHECKPOINT_DIR / "bootstrap_feature_results1.csv"
PANEL_CSV = CHECKPOINT_DIR / "bootstrap_selected_panels1.csv"
FAILED_CSV = CHECKPOINT_DIR / "bootstrap_failed_attempts1.csv"


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

B_BOOTSTRAP = 200

PFI_REPEATS = 30

EXPECTED_FOLDS = 5

RMSE_AUXILIARY_FACTOR = 1.10

RANDOM_STATE = 42

SOURCE_COL = "水源地名称"

FEATURE_PREFIX = "q_"

TARGET_REQUESTED = "WQI_Game_CRITIC_Entropy_WQM"

# Set True ONLY if you intentionally want to erase all previous bootstrap runs.
RESET_CHECKPOINTS = False

# First run performs an exact non-bootstrap reproduction check.
RUN_BASELINE_QC = True


# =============================================================================
# 3. HELPERS
# =============================================================================

def rmse(y_true, y_pred):

    return float(
        np.sqrt(
            mean_squared_error(
                y_true,
                y_pred
            )
        )
    )


def resolve_target(df, requested):

    if requested in df.columns:
        return requested

    for candidate in ["WQI", "WQI_v1"]:

        if candidate in df.columns:

            print(
                f"\nWARNING: requested target '{requested}' not found."
            )

            print(
                f"Using frozen GW Reference WQI '{candidate}'."
            )

            return candidate

    raise KeyError("No usable GW WQI target.")


def make_unique_rank(features, importance):

    temp = pd.DataFrame({
        "feature": features,
        "importance": importance
    })

    temp = (
        temp
        .sort_values(
            ["importance", "feature"],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    temp["rank"] = np.arange(
        1,
        len(temp) + 1
    )

    rank_map = (
        temp
        .set_index("feature")["rank"]
    )

    return np.asarray(
        [
            rank_map[x]
            for x in features
        ],
        dtype=int
    )


def calculate_shap_values(model, X):

    try:

        explainer = shap.TreeExplainer(model)

        values = explainer.shap_values(X)

        if isinstance(values, list):

            if len(values) != 1:
                raise ValueError("Unexpected SHAP output.")

            values = values[0]

        values = np.asarray(values)

    except Exception:

        explainer = shap.Explainer(model)

        values = np.asarray(
            explainer(X).values
        )

    if (
        values.ndim == 3
        and
        values.shape[-1] == 1
    ):
        values = values[:, :, 0]

    if values.shape != (
        len(X),
        X.shape[1]
    ):

        raise ValueError(
            f"SHAP shape mismatch: {values.shape}"
        )

    return values


def jaccard(a, b):

    a = set(a)
    b = set(b)

    union = a | b

    if len(union) == 0:
        return np.nan

    return len(a & b) / len(union)


def load_csv_or_empty(path):

    if path.exists():

        return pd.read_csv(
            path,
            encoding="utf-8-sig"
        )

    return pd.DataFrame()


def save_checkpoints(
    summary,
    feature_results,
    selected_panels,
    failed
):

    summary.to_csv(
        SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    feature_results.to_csv(
        FEATURE_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    selected_panels.to_csv(
        PANEL_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    failed.to_csv(
        FAILED_CSV,
        index=False,
        encoding="utf-8-sig"
    )


# =============================================================================
# 4. RESET CHECKPOINTS IF EXPLICITLY REQUESTED
# =============================================================================

if RESET_CHECKPOINTS:

    for path in [
        SUMMARY_CSV,
        FEATURE_CSV,
        PANEL_CSV,
        FAILED_CSV
    ]:

        if path.exists():
            path.unlink()


# =============================================================================
# 5. READ INPUTS
#
# CRITICAL:
# 2025 is NEVER loaded.
# 2024 is not part of Stage-8 selection stability.
# =============================================================================

print("\n" + "=" * 80)
print("READ FROZEN GW SELECTION DESIGN")
print("=" * 80)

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

stage7_consensus = pd.read_excel(
    STAGE7_FILE,
    sheet_name="Consensus_ranking"
)

stage7_panel = pd.read_excel(
    STAGE7_FILE,
    sheet_name="Minimum_panel"
)

stage7_rule = pd.read_excel(
    STAGE7_FILE,
    sheet_name="One_SE_rule"
)

selected_model = joblib.load(
    MODEL_FILE
)

TARGET = resolve_target(
    wqi_dev,
    TARGET_REQUESTED
)


# =============================================================================
# 6. FEATURES
# =============================================================================

q_features = [
    c
    for c in q_dev.columns
    if str(c).startswith(FEATURE_PREFIX)
]

if hasattr(
    selected_model,
    "feature_names_in_"
):

    FEATURES = list(
        selected_model.feature_names_in_
    )

else:

    FEATURES = q_features


if set(FEATURES) != set(q_features):

    raise ValueError(
        "Stage-4 model and Q_dev feature universes differ."
    )


INDICATORS = [
    f[len(FEATURE_PREFIX):]
    for f in FEATURES
]

N_FEATURES = len(FEATURES)


# =============================================================================
# 7. ORIGINAL STAGE-7 REFERENCE
# =============================================================================

stage7_consensus = (
    stage7_consensus
    .sort_values("Consensus_rank")
    .reset_index(drop=True)
)

STAGE7_RANK_MAP = dict(
    zip(
        stage7_consensus["feature"],
        stage7_consensus["Consensus_rank"]
    )
)

STAGE7_INDICATOR_MAP = dict(
    zip(
        stage7_consensus["feature"],
        stage7_consensus["indicator"]
    )
)

REFERENCE_FEATURES = (
    stage7_panel["feature"]
    .tolist()
)

REFERENCE_SET = set(
    REFERENCE_FEATURES
)

REFERENCE_K = len(
    REFERENCE_FEATURES
)


print(
    f"\nFull feature universe = {N_FEATURES}"
)

print(
    f"Stage-7 reference k = {REFERENCE_K}"
)


# =============================================================================
# 8. BUILD EXACT STAGE-5 SELECTION WINDOW
# =============================================================================

meta_cols = [
    c
    for c in [
        "record_id",
        "年份",
        "采样时间",
        SOURCE_COL,
        "行政区",
        "市县"
    ]
    if c in wqi_dev.columns
]


if SOURCE_COL not in meta_cols:

    raise KeyError(
        f"{SOURCE_COL} missing."
    )


meta = (
    wqi_dev[
        meta_cols + [TARGET]
    ]
    .copy()
    .rename(
        columns={
            TARGET: "__TARGET__"
        }
    )
)


dev_all = (
    q_dev[
        ["record_id"] + FEATURES
    ]
    .merge(
        meta,
        on="record_id",
        how="inner",
        validate="one_to_one"
    )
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


if len(selection_data) != len(cv_assignment):

    raise ValueError(
        "Selection-window merge lost records."
    )


selection_data["time_block"] = pd.to_numeric(
    selection_data["time_block"],
    errors="coerce"
).astype(int)


for feature in FEATURES:

    selection_data[feature] = pd.to_numeric(
        selection_data[feature],
        errors="coerce"
    )


selection_data["__TARGET__"] = pd.to_numeric(
    selection_data["__TARGET__"],
    errors="coerce"
)


if (
    selection_data[FEATURES]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN in selection-window q features."
    )


if selection_data["__TARGET__"].isna().any():

    raise ValueError(
        "NaN in selection-window target."
    )


if selection_data[SOURCE_COL].isna().any():

    raise ValueError(
        "Missing source names in bootstrap window."
    )


selection_data[SOURCE_COL] = (
    selection_data[SOURCE_COL]
    .astype(str)
)


# =============================================================================
# 9. SOURCE-LEVEL BOOTSTRAP UNIVERSE
# =============================================================================

SOURCES = (
    selection_data[SOURCE_COL]
    .drop_duplicates()
    .tolist()
)

N_SOURCES = len(SOURCES)


print(
    f"Frozen selection-window N = {len(selection_data)}"
)

print(
    f"Unique groundwater sources = {N_SOURCES}"
)

print(
    "2024 not used."
)

print(
    "2025 not loaded."
)


# =============================================================================
# 10. TEMPORAL-FOLD QC
# =============================================================================

expected_blocks = list(
    range(EXPECTED_FOLDS + 1)
)

actual_blocks = sorted(
    selection_data["time_block"].unique()
)


if actual_blocks != expected_blocks:

    raise ValueError(
        f"Unexpected time blocks: {actual_blocks}"
    )


if len(cv_design) != EXPECTED_FOLDS:

    raise ValueError(
        "Stage-5 temporal design is not five-fold."
    )


# =============================================================================
# 11. SOURCE CLUSTER RESAMPLING
# =============================================================================

def cluster_bootstrap(
    original,
    seed,
    bootstrap_id
):

    rng = np.random.RandomState(seed)

    sampled_sources = rng.choice(
        SOURCES,
        size=N_SOURCES,
        replace=True
    )

    pieces = []

    for draw_number, source in enumerate(
        sampled_sources,
        start=1
    ):

        g = (
            original.loc[
                original[SOURCE_COL].eq(source)
            ]
            .copy()
        )

        instance_id = (
            f"B{bootstrap_id:04d}_"
            f"D{draw_number:04d}"
        )

        g["bootstrap_source_instance"] = (
            instance_id
        )

        g["bootstrap_record_id"] = (
            g["record_id"].astype(str)
            + "__"
            + instance_id
        )

        pieces.append(g)


    boot = pd.concat(
        pieces,
        ignore_index=True
    )


    return (
        boot,
        len(set(sampled_sources))
    )


# =============================================================================
# 12. CHECK BOOTSTRAP FOLDS
# =============================================================================

def make_bootstrap_folds(data):

    folds = []

    for fold in range(
        1,
        EXPECTED_FOLDS + 1
    ):

        train_idx = np.where(
            data["time_block"] < fold
        )[0]

        validation_idx = np.where(
            data["time_block"] == fold
        )[0]


        if len(train_idx) < 2:

            raise ValueError(
                f"Fold {fold}: too few training records."
            )


        if len(validation_idx) < 2:

            raise ValueError(
                f"Fold {fold}: too few validation records."
            )


        y_validation = (
            data.iloc[
                validation_idx
            ]["__TARGET__"]
        )


        if np.isclose(
            y_validation.var(ddof=0),
            0
        ):

            raise ValueError(
                f"Fold {fold}: zero validation-target variance."
            )


        folds.append(
            (
                train_idx,
                validation_idx
            )
        )


    return folds


# =============================================================================
# 13. SHAP + PFI CONSENSUS FOR ONE DATASET
# =============================================================================

def importance_pipeline(
    data,
    folds,
    seed_offset=0
):

    n_features = len(FEATURES)

    shap_abs_sum = np.zeros(
        n_features
    )

    shap_n = 0

    shap_fold_ranks = []

    pfi_fold_values = np.zeros(
        (
            EXPECTED_FOLDS,
            n_features
        )
    )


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


        X_train = train[
            FEATURES
        ]

        y_train = train[
            "__TARGET__"
        ]

        X_val = validation[
            FEATURES
        ]

        y_val = validation[
            "__TARGET__"
        ].to_numpy(
            dtype=float
        )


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

        shap_values = calculate_shap_values(
            model,
            X_val
        )


        mean_abs_fold = (
            np.abs(shap_values)
            .mean(axis=0)
        )


        shap_fold_ranks.append(
            make_unique_rank(
                FEATURES,
                mean_abs_fold
            )
        )


        shap_abs_sum += (
            np.abs(shap_values)
            .sum(axis=0)
        )


        shap_n += len(
            validation
        )


        # =====================================================================
        # PFI
        # =====================================================================

        baseline_pred = model.predict(
            X_val
        )


        baseline_rmse = rmse(
            y_val,
            baseline_pred
        )


        X_val_np = X_val.to_numpy(
            dtype=float,
            copy=True
        )


        for j in range(
            n_features
        ):

            original_col = (
                X_val_np[:, j]
                .copy()
            )

            deltas = []


            for repeat in range(
                1,
                PFI_REPEATS + 1
            ):

                seed = (
                    RANDOM_STATE
                    + seed_offset
                    + 100000 * fold_number
                    + 1000 * j
                    + repeat
                )


                rng = np.random.RandomState(
                    seed
                )


                X_perm = (
                    X_val_np.copy()
                )


                X_perm[:, j] = (
                    rng.permutation(
                        original_col
                    )
                )


                pred_perm = model.predict(
                    X_perm
                )


                deltas.append(
                    rmse(
                        y_val,
                        pred_perm
                    )
                    -
                    baseline_rmse
                )


            pfi_fold_values[
                fold_number - 1,
                j
            ] = np.mean(
                deltas
            )


    # =========================================================================
    # SHAP aggregate
    # =========================================================================

    shap_mean_abs = (
        shap_abs_sum
        /
        shap_n
    )


    shap_rank = make_unique_rank(
        FEATURES,
        shap_mean_abs
    )


    shap_fold_ranks = np.asarray(
        shap_fold_ranks
    )


    shap_rank_sd = (
        shap_fold_ranks.std(
            axis=0,
            ddof=1
        )
    )


    # =========================================================================
    # PFI aggregate
    # =========================================================================

    pfi_mean = (
        pfi_fold_values.mean(
            axis=0
        )
    )


    pfi_rank = make_unique_rank(
        FEATURES,
        pfi_mean
    )


    pfi_fold_ranks = np.asarray(
        [
            make_unique_rank(
                FEATURES,
                pfi_fold_values[
                    fold,
                    :
                ]
            )
            for fold in range(
                EXPECTED_FOLDS
            )
        ]
    )


    pfi_rank_sd = (
        pfi_fold_ranks.std(
            axis=0,
            ddof=1
        )
    )


    positive_fold_frequency = (
        np.mean(
            pfi_fold_values > 0,
            axis=0
        )
    )


    # =========================================================================
    # Consensus
    # =========================================================================

    result = pd.DataFrame({
        "feature":
            FEATURES,

        "indicator":
            INDICATORS,

        "SHAP_mean_abs":
            shap_mean_abs,

        "SHAP_rank":
            shap_rank,

        "SHAP_fold_rank_sd":
            shap_rank_sd,

        "PFI_mean_Delta_RMSE":
            pfi_mean,

        "PFI_rank":
            pfi_rank,

        "PFI_fold_rank_sd":
            pfi_rank_sd,

        "PFI_positive_fold_frequency":
            positive_fold_frequency
    })


    result[
        "Consensus_mean_rank"
    ] = (
        result["SHAP_rank"]
        +
        result["PFI_rank"]
    ) / 2.0


    result[
        "Temporal_rank_instability"
    ] = (
        result["SHAP_fold_rank_sd"]
        +
        result["PFI_fold_rank_sd"]
    ) / 2.0


    result = (
        result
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
        .reset_index(drop=True)
    )


    result[
        "Consensus_rank"
    ] = np.arange(
        1,
        len(result) + 1
    )


    return result


# =============================================================================
# 14. NESTED ONE-SE PANEL SELECTION
# =============================================================================

def nested_panel_selection(
    data,
    folds,
    ranking
):

    ranked_features = (
        ranking["feature"]
        .tolist()
    )


    rows = []


    for k in range(
        1,
        N_FEATURES + 1
    ):

        features = ranked_features[
            :k
        ]

        fold_r2 = []
        fold_rmse = []
        fold_mae = []


        for train_idx, val_idx in folds:

            train = data.iloc[
                train_idx
            ]

            validation = data.iloc[
                val_idx
            ]


            model = clone(
                selected_model
            )


            model.fit(
                train[features],
                train["__TARGET__"]
            )


            pred = model.predict(
                validation[features]
            )


            y = validation[
                "__TARGET__"
            ]


            fold_r2.append(
                r2_score(
                    y,
                    pred
                )
            )


            fold_rmse.append(
                rmse(
                    y,
                    pred
                )
            )


            fold_mae.append(
                mean_absolute_error(
                    y,
                    pred
                )
            )


        fold_r2 = np.asarray(
            fold_r2,
            dtype=float
        )

        fold_rmse = np.asarray(
            fold_rmse,
            dtype=float
        )


        rows.append({
            "k":
                k,

            "mean_R2":
                fold_r2.mean(),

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

            "mean_MAE":
                np.mean(
                    fold_mae
                )
        })


    summary = pd.DataFrame(
        rows
    )


    best_idx = (
        summary["mean_R2"]
        .idxmax()
    )


    best = summary.loc[
        best_idx
    ]


    k_best = int(
        best["k"]
    )


    best_mean_r2 = float(
        best["mean_R2"]
    )


    best_se = float(
        best["SE_R2"]
    )


    one_se_threshold = (
        best_mean_r2
        -
        best_se
    )


    minimum_rmse = float(
        summary[
            "mean_RMSE"
        ].min()
    )


    rmse_threshold = (
        RMSE_AUXILIARY_FACTOR
        *
        minimum_rmse
    )


    eligible = summary.loc[
        (
            summary["mean_R2"]
            >=
            one_se_threshold
        )
        &
        (
            summary["mean_RMSE"]
            <=
            rmse_threshold
        )
    ]


    if len(eligible) == 0:

        raise ValueError(
            "No bootstrap panel passes selection rule."
        )


    k_star = int(
        eligible["k"].min()
    )


    selected = ranked_features[
        :k_star
    ]


    return {
        "k_star":
            k_star,

        "k_best":
            k_best,

        "best_mean_R2":
            best_mean_r2,

        "SE_best":
            best_se,

        "one_SE_threshold":
            one_se_threshold,

        "minimum_mean_RMSE":
            minimum_rmse,

        "RMSE_threshold":
            rmse_threshold,

        "selected_features":
            selected
    }


# =============================================================================
# 15. BASELINE REPRODUCTION QC
#
# Before bootstrapping, Stage 8 must reproduce Stage 7 on the
# original unresampled selection window.
# =============================================================================

if RUN_BASELINE_QC:

    print("\n" + "=" * 80)
    print("STAGE-7 BASELINE REPRODUCTION QC")
    print("=" * 80)


    original_folds = (
        make_bootstrap_folds(
            selection_data
        )
    )


    baseline_ranking = (
        importance_pipeline(
            selection_data,
            original_folds,
            seed_offset=0
        )
    )


    baseline_selection = (
        nested_panel_selection(
            selection_data,
            original_folds,
            baseline_ranking
        )
    )


    baseline_order = (
        baseline_ranking[
            "feature"
        ].tolist()
    )


    reference_order = (
        stage7_consensus[
            "feature"
        ].tolist()
    )


    rank_match = (
        baseline_order
        ==
        reference_order
    )


    k_match = (
        baseline_selection[
            "k_star"
        ]
        ==
        REFERENCE_K
    )


    panel_match = (
        set(
            baseline_selection[
                "selected_features"
            ]
        )
        ==
        REFERENCE_SET
    )


    print(
        f"Consensus ranking exact match = "
        f"{rank_match}"
    )

    print(
        f"k* exact match = "
        f"{k_match}"
    )

    print(
        f"Panel exact match = "
        f"{panel_match}"
    )


    if not (
        rank_match
        and
        k_match
        and
        panel_match
    ):

        raise ValueError(
            "Stage-8 implementation does not "
            "exactly reproduce Stage 7 baseline."
        )


    print(
        "Baseline reproduction: PASS"
    )


# =============================================================================
# 16. LOAD EXISTING CHECKPOINTS
# =============================================================================

bootstrap_summary = load_csv_or_empty(
    SUMMARY_CSV
)

bootstrap_features = load_csv_or_empty(
    FEATURE_CSV
)

bootstrap_panels = load_csv_or_empty(
    PANEL_CSV
)

failed_attempts = load_csv_or_empty(
    FAILED_CSV
)


if len(bootstrap_summary) > 0:

    valid_count = int(
        bootstrap_summary[
            "bootstrap_id"
        ].nunique()
    )

else:

    valid_count = 0


if (
    len(bootstrap_summary) > 0
    and
    "attempt_id" in bootstrap_summary.columns
):

    last_attempt = int(
        bootstrap_summary[
            "attempt_id"
        ].max()
    )

else:

    last_attempt = 0


if (
    len(failed_attempts) > 0
    and
    "attempt_id" in failed_attempts.columns
):

    last_attempt = max(
        last_attempt,
        int(
            failed_attempts[
                "attempt_id"
            ].max()
        )
    )


print("\n" + "=" * 80)
print("BOOTSTRAP CHECKPOINT STATUS")
print("=" * 80)

print(
    f"Existing valid replicates = "
    f"{valid_count}"
)

print(
    f"Target valid replicates = "
    f"{B_BOOTSTRAP}"
)


# =============================================================================
# 17. BOOTSTRAP LOOP
# =============================================================================

remaining = max(
    B_BOOTSTRAP
    -
    valid_count,
    0
)

max_new_attempts = max(
    remaining * 10,
    100
)

new_attempts = 0


while (
    valid_count < B_BOOTSTRAP
    and
    new_attempts < max_new_attempts
):

    attempt_id = (
        last_attempt
        +
        new_attempts
        +
        1
    )

    proposed_bootstrap_id = (
        valid_count
        +
        1
    )


    print(
        f"\nBootstrap "
        f"{proposed_bootstrap_id}/"
        f"{B_BOOTSTRAP} "
        f"(attempt {attempt_id})"
    )


    try:

        # =====================================================================
        # SOURCE-LEVEL CLUSTER RESAMPLE
        # =====================================================================

        sample_seed = (
            RANDOM_STATE
            +
            10000000
            +
            attempt_id
        )


        boot, n_unique_sources = (
            cluster_bootstrap(
                selection_data,
                sample_seed,
                proposed_bootstrap_id
            )
        )


        folds = make_bootstrap_folds(
            boot
        )


        # =====================================================================
        # SHAP + PFI
        # =====================================================================

        ranking = importance_pipeline(
            boot,
            folds,
            seed_offset=(
                proposed_bootstrap_id
                *
                10000000
            )
        )


        # =====================================================================
        # NESTED ONE-SE PANEL
        # =====================================================================

        selection = (
            nested_panel_selection(
                boot,
                folds,
                ranking
            )
        )


        selected_features = (
            selection[
                "selected_features"
            ]
        )


        selected_set = set(
            selected_features
        )


        reference_jaccard = (
            jaccard(
                selected_set,
                REFERENCE_SET
            )
        )


        # =====================================================================
        # SUMMARY ROW
        # =====================================================================

        summary_row = pd.DataFrame(
            [
                {
                    "bootstrap_id":
                        proposed_bootstrap_id,

                    "attempt_id":
                        attempt_id,

                    "N_source_draws":
                        N_SOURCES,

                    "N_unique_sources":
                        n_unique_sources,

                    "N_bootstrap_rows":
                        len(boot),

                    "k_star":
                        selection[
                            "k_star"
                        ],

                    "k_best":
                        selection[
                            "k_best"
                        ],

                    "best_mean_R2":
                        selection[
                            "best_mean_R2"
                        ],

                    "SE_best":
                        selection[
                            "SE_best"
                        ],

                    "one_SE_threshold":
                        selection[
                            "one_SE_threshold"
                        ],

                    "minimum_mean_RMSE":
                        selection[
                            "minimum_mean_RMSE"
                        ],

                    "RMSE_threshold":
                        selection[
                            "RMSE_threshold"
                        ],

                    "Jaccard_vs_Stage7":
                        reference_jaccard
                }
            ]
        )


        # =====================================================================
        # FEATURE ROWS
        # =====================================================================

        ranking = ranking.copy()


        ranking[
            "bootstrap_id"
        ] = (
            proposed_bootstrap_id
        )


        ranking[
            "attempt_id"
        ] = (
            attempt_id
        )


        ranking[
            "selected"
        ] = (
            ranking[
                "feature"
            ].isin(
                selected_set
            )
        )


        ranking[
            "Stage7_consensus_rank"
        ] = (
            ranking[
                "feature"
            ].map(
                STAGE7_RANK_MAP
            )
        )


        ranking[
            "Stage7_selected"
        ] = (
            ranking[
                "feature"
            ].isin(
                REFERENCE_SET
            )
        )


        # =====================================================================
        # SELECTED PANEL ROWS
        # =====================================================================

        panel_rows = []


        for position, feature in enumerate(
            selected_features,
            start=1
        ):

            panel_rows.append(
                {
                    "bootstrap_id":
                        proposed_bootstrap_id,

                    "attempt_id":
                        attempt_id,

                    "position":
                        position,

                    "feature":
                        feature,

                    "indicator":
                        STAGE7_INDICATOR_MAP[
                            feature
                        ]
                }
            )


        panel_df = pd.DataFrame(
            panel_rows
        )


        # =====================================================================
        # APPEND CHECKPOINTS
        # =====================================================================

        bootstrap_summary = pd.concat(
            [
                bootstrap_summary,
                summary_row
            ],
            ignore_index=True
        )


        bootstrap_features = pd.concat(
            [
                bootstrap_features,
                ranking
            ],
            ignore_index=True
        )


        bootstrap_panels = pd.concat(
            [
                bootstrap_panels,
                panel_df
            ],
            ignore_index=True
        )


        valid_count += 1


        save_checkpoints(
            bootstrap_summary,
            bootstrap_features,
            bootstrap_panels,
            failed_attempts
        )


        print(
            f"  PASS | "
            f"k*={selection['k_star']} | "
            f"J={reference_jaccard:.3f} | "
            f"unique sources={n_unique_sources}"
        )


    except Exception as error:

        print(
            f"  FAILED: {error}"
        )


        failed_row = pd.DataFrame(
            [
                {
                    "attempt_id":
                        attempt_id,

                    "proposed_bootstrap_id":
                        proposed_bootstrap_id,

                    "error":
                        str(error)
                }
            ]
        )


        failed_attempts = pd.concat(
            [
                failed_attempts,
                failed_row
            ],
            ignore_index=True
        )


        save_checkpoints(
            bootstrap_summary,
            bootstrap_features,
            bootstrap_panels,
            failed_attempts
        )


    new_attempts += 1


if valid_count < B_BOOTSTRAP:

    raise RuntimeError(
        f"Only {valid_count} valid replicates obtained. "
        f"Check failed-attempt log."
    )


# =============================================================================
# 18. USE ALL CURRENT VALID CHECKPOINTS
#
# Thus 200 -> 500 continuation automatically works.
# =============================================================================

bootstrap_summary = (
    bootstrap_summary
    .sort_values("bootstrap_id")
    .reset_index(drop=True)
)


bootstrap_features = (
    bootstrap_features
    .sort_values(
        [
            "bootstrap_id",
            "Consensus_rank"
        ]
    )
    .reset_index(drop=True)
)


bootstrap_panels = (
    bootstrap_panels
    .sort_values(
        [
            "bootstrap_id",
            "position"
        ]
    )
    .reset_index(drop=True)
)


B_VALID = int(
    bootstrap_summary[
        "bootstrap_id"
    ].nunique()
)


# =============================================================================
# 19. INDICATOR-LEVEL SELECTION STABILITY
# =============================================================================

stability_rows = []


for feature in FEATURES:

    g = (
        bootstrap_features.loc[
            bootstrap_features[
                "feature"
            ].eq(
                feature
            )
        ]
    )


    if len(g) != B_VALID:

        raise ValueError(
            f"Incomplete bootstrap feature data: "
            f"{feature}"
        )


    rank_q25 = g[
        "Consensus_rank"
    ].quantile(
        0.25
    )


    rank_q75 = g[
        "Consensus_rank"
    ].quantile(
        0.75
    )


    shap_q25 = g[
        "SHAP_rank"
    ].quantile(
        0.25
    )


    shap_q75 = g[
        "SHAP_rank"
    ].quantile(
        0.75
    )


    pfi_q25 = g[
        "PFI_rank"
    ].quantile(
        0.25
    )


    pfi_q75 = g[
        "PFI_rank"
    ].quantile(
        0.75
    )


    stability_rows.append(
        {
            "feature":
                feature,

            "indicator":
                STAGE7_INDICATOR_MAP[
                    feature
                ],

            "Stage7_consensus_rank":
                STAGE7_RANK_MAP[
                    feature
                ],

            "Stage7_selected":
                feature
                in
                REFERENCE_SET,

            "SelectionFrequency":
                g[
                    "selected"
                ].mean(),

            "SelectionPercent":
                100
                *
                g[
                    "selected"
                ].mean(),

            "MedianRank":
                g[
                    "Consensus_rank"
                ].median(),

            "Rank_Q25":
                rank_q25,

            "Rank_Q75":
                rank_q75,

            "Rank_IQR":
                rank_q75
                -
                rank_q25,

            "Rank_min":
                g[
                    "Consensus_rank"
                ].min(),

            "Rank_max":
                g[
                    "Consensus_rank"
                ].max(),

            "Median_SHAP_rank":
                g[
                    "SHAP_rank"
                ].median(),

            "IQR_SHAP_rank":
                shap_q75
                -
                shap_q25,

            "Median_SHAP_mean_abs":
                g[
                    "SHAP_mean_abs"
                ].median(),

            "Median_PFI_rank":
                g[
                    "PFI_rank"
                ].median(),

            "IQR_PFI_rank":
                pfi_q75
                -
                pfi_q25,

            "Median_PFI_RMSE_increase":
                g[
                    "PFI_mean_Delta_RMSE"
                ].median()
        }
    )


Selection_stability = pd.DataFrame(
    stability_rows
)


Selection_stability = (
    Selection_stability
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
    .reset_index(drop=True)
)


Selection_stability[
    "stability_order"
] = np.arange(
    1,
    len(
        Selection_stability
    ) + 1
)


order_col = (
    Selection_stability.pop(
        "stability_order"
    )
)


Selection_stability.insert(
    0,
    "stability_order",
    order_col
)


# =============================================================================
# 20. PANEL SIZE SUMMARY
# =============================================================================

k_values = (
    bootstrap_summary[
        "k_star"
    ].astype(float)
)


Panel_size_summary = pd.DataFrame(
    [
        {
            "B_valid":
                B_VALID,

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


Panel_size_distribution = (
    bootstrap_summary[
        "k_star"
    ]
    .value_counts()
    .sort_index()
    .rename_axis("k_star")
    .reset_index(name="N")
)


Panel_size_distribution[
    "Percent"
] = (
    100
    *
    Panel_size_distribution[
        "N"
    ]
    /
    B_VALID
)


# =============================================================================
# 21. JACCARD VS ORIGINAL STAGE-7 PANEL
# =============================================================================

j_ref = (
    bootstrap_summary[
        "Jaccard_vs_Stage7"
    ].astype(float)
)


Jaccard_ref_summary = pd.DataFrame(
    [
        {
            "mean_Jaccard":
                j_ref.mean(),

            "sd_Jaccard":
                j_ref.std(
                    ddof=1
                ),

            "median_Jaccard":
                j_ref.median(),

            "q25_Jaccard":
                j_ref.quantile(
                    0.25
                ),

            "q75_Jaccard":
                j_ref.quantile(
                    0.75
                ),

            "min_Jaccard":
                j_ref.min(),

            "max_Jaccard":
                j_ref.max()
        }
    ]
)


# =============================================================================
# 22. PAIRWISE BOOTSTRAP-PANEL JACCARD
# =============================================================================

panel_sets = {
    int(bootstrap_id):
        set(
            g["feature"]
        )

    for bootstrap_id, g in (
        bootstrap_panels
        .groupby(
            "bootstrap_id"
        )
    )
}


pair_rows = []


for b1, b2 in combinations(
    sorted(panel_sets),
    2
):

    pair_rows.append(
        {
            "bootstrap_1":
                b1,

            "bootstrap_2":
                b2,

            "Jaccard":
                jaccard(
                    panel_sets[b1],
                    panel_sets[b2]
                )
        }
    )


Pairwise_J_values = pd.DataFrame(
    pair_rows
)


pair_j = (
    Pairwise_J_values[
        "Jaccard"
    ]
)


Pairwise_J_summary = pd.DataFrame(
    [
        {
            "N_pairs":
                len(
                    Pairwise_J_values
                ),

            "mean_Jaccard":
                pair_j.mean(),

            "sd_Jaccard":
                pair_j.std(
                    ddof=1
                ),

            "median_Jaccard":
                pair_j.median(),

            "q25_Jaccard":
                pair_j.quantile(
                    0.25
                ),

            "q75_Jaccard":
                pair_j.quantile(
                    0.75
                ),

            "min_Jaccard":
                pair_j.min(),

            "max_Jaccard":
                pair_j.max()
        }
    ]
)


# =============================================================================
# 23. SIMPLE MONTE-CARLO CONVERGENCE SUMMARY
# =============================================================================

checkpoints = [
    x
    for x in [
        50,
        100,
        150,
        200,
        300,
        400,
        500
    ]
    if x <= B_VALID
]


convergence_rows = []


for n in checkpoints:

    s = (
        bootstrap_summary.loc[
            bootstrap_summary[
                "bootstrap_id"
            ]
            <=
            n
        ]
    )


    convergence_rows.append(
        {
            "B":
                n,

            "mean_k":
                s[
                    "k_star"
                ].mean(),

            "median_k":
                s[
                    "k_star"
                ].median(),

            "median_Jaccard_vs_Stage7":
                s[
                    "Jaccard_vs_Stage7"
                ].median()
        }
    )


Convergence_summary = pd.DataFrame(
    convergence_rows
)


# =============================================================================
# 24. METHODS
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
                "Bootstrap unit",
            "value":
                SOURCE_COL
        },
        {
            "item":
                "Bootstrap design",
            "value":
                (
                    "Source-level cluster bootstrap; "
                    "entire source trajectory resampled"
                )
        },
        {
            "item":
                "Duplicate source draw",
            "value":
                (
                    "Entire trajectory duplicated with "
                    "unique bootstrap source-instance ID"
                )
        },
        {
            "item":
                "Selection window",
            "value":
                "Frozen Stage-5/6/7 2021-2023 valid-date window"
        },
        {
            "item":
                "Temporal folds",
            "value":
                "Exact frozen five expanding-date folds"
        },
        {
            "item":
                "Model",
            "value":
                selected_model.__class__.__name__
        },
        {
            "item":
                "Hyperparameters",
            "value":
                "Frozen from Stage 4"
        },
        {
            "item":
                "SHAP",
            "value":
                "Pooled OOF mean absolute SHAP"
        },
        {
            "item":
                "PFI",
            "value":
                f"{PFI_REPEATS} repeats per feature/fold"
        },
        {
            "item":
                "Consensus",
            "value":
                "(SHAP rank + PFI rank)/2"
        },
        {
            "item":
                "Panel rule",
            "value":
                "one-SE R2 + 1.10x minimum mean RMSE"
        },
        {
            "item":
                "Stage7 reference k",
            "value":
                REFERENCE_K
        },
        {
            "item":
                "2024",
            "value":
                "Not used"
        },
        {
            "item":
                "2025",
            "value":
                "Not loaded"
        },
        {
            "item":
                "Target B",
            "value":
                B_BOOTSTRAP
        }
    ]
)


# =============================================================================
# 25. WRITE FINAL WORKBOOK
# =============================================================================

print("\n" + "=" * 80)
print("WRITE GW SELECTION-STABILITY RESULTS")
print("=" * 80)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:

    Selection_stability.to_excel(
        writer,
        sheet_name="Selection_stability",
        index=False
    )

    Panel_size_summary.to_excel(
        writer,
        sheet_name="Panel_size_summary",
        index=False
    )

    Panel_size_distribution.to_excel(
        writer,
        sheet_name="Panel_size_distribution",
        index=False
    )

    Jaccard_ref_summary.to_excel(
        writer,
        sheet_name="Jaccard_ref_summary",
        index=False
    )

    Pairwise_J_summary.to_excel(
        writer,
        sheet_name="Pairwise_J_summary",
        index=False
    )

    Pairwise_J_values.to_excel(
        writer,
        sheet_name="Pairwise_J_values",
        index=False
    )

    bootstrap_summary.to_excel(
        writer,
        sheet_name="Bootstrap_summary",
        index=False
    )

    bootstrap_features.to_excel(
        writer,
        sheet_name="Bootstrap_features",
        index=False
    )

    bootstrap_panels.to_excel(
        writer,
        sheet_name="Bootstrap_panels",
        index=False
    )

    stage7_panel.to_excel(
        writer,
        sheet_name="Stage7_reference_panel",
        index=False
    )

    Convergence_summary.to_excel(
        writer,
        sheet_name="Convergence_summary",
        index=False
    )

    failed_attempts.to_excel(
        writer,
        sheet_name="Failed_attempts",
        index=False
    )

    Methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 26. FINAL REPORT
# =============================================================================

print("\n" + "=" * 80)
print("GW STAGE 8 COMPLETED")
print("=" * 80)

print(
    f"\nValid bootstrap replicates = "
    f"{B_VALID}"
)

print(
    f"Stage-7 reference k = "
    f"{REFERENCE_K}"
)


print(
    "\nPanel-size stability:"
)

print(
    Panel_size_summary.to_string(
        index=False
    )
)


print(
    "\nJaccard vs Stage-7 reference:"
)

print(
    Jaccard_ref_summary.to_string(
        index=False
    )
)


print(
    "\nPairwise bootstrap-panel Jaccard:"
)

print(
    Pairwise_J_summary.to_string(
        index=False
    )
)


print(
    "\nIndicator stability:"
)

print(
    Selection_stability[
        [
            "stability_order",
            "indicator",
            "Stage7_consensus_rank",
            "Stage7_selected",
            "SelectionFrequency",
            "SelectionPercent",
            "MedianRank",
            "Rank_Q25",
            "Rank_Q75",
            "Rank_IQR"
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
