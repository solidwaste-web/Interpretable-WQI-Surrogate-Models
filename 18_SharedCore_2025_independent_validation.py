# -*- coding: utf-8 -*-
"""
18_SharedCore_2025_independent_validation.py
===============================================================================

Stage 18: Shared-Core framework 2025 independent temporal validation
(SAME-ENGINE VERSION)

WHY THIS VERSION
----------------
The previously stored Stage-7 2025 predictions (pred_full / pred_minimum) cannot
be exactly reproduced by simply cloning the currently frozen model template and
fitting all WQI_dev/Q_dev records. Therefore those historical predictions are
NOT used as the primary comparator for the Shared-Core framework.

Instead, Stage 18 performs a fair SAME-ENGINE independent temporal test:

    SAME frozen estimator / hyperparameters
    SAME pre-2025 development records
    SAME 2025 test records
    DIFFERENT frozen feature panels only

For each water type, Stage 18 freshly fits:
    1. Full panel
    2. Frozen Shared Core C*
    3. Frozen independent minimum panel P_min
    4. Frozen integrated panel P_int = C* + source-specific augmentation

All four models are trained ONLY on WQI_dev/Q_dev and are evaluated ONCE on
WQI_2025/Q_2025.

STRICT INDEPENDENT-TEST RULES
-----------------------------
1. 2025 is never used for feature selection.
2. 2025 is never used for augmentation selection.
3. 2025 is never used for hyperparameter tuning.
4. 2025 is never used for model fitting.
5. C* is frozen from Stage 11-12.
6. P_SW_int is frozen from Stage 14.
7. P_GW_int is frozen from Stage 15.
8. P_SW_min / P_GW_min are frozen Stage-7 panels; they are NOT re-selected.
9. The selected estimator/hyperparameters are reused as a model template.
10. Historical Stage-7 pred_full/pred_minimum are retained only as LEGACY
    diagnostics and are not used to determine any Stage-18 model.

PRIMARY 2025 COMPARISONS
------------------------
A. Shared-Core generalization:
       Full vs Core

B. Stage-13-style information coverage:
       IC_RMSE_2025 = RMSE(Full_2025) / RMSE(Core_2025)

C. Stage-14/15 augmentation benefit:
       RMSE(Core_2025) - RMSE(Pint_2025)

D. Stage-16 monitoring integration cost:
       RMSE(Pint_2025) - RMSE(Pmin_2025)

OUTPUT
------
release_root / "Shared_core" / "SW_GW_18_2025_independent_validation.xlsx"

MODELS
------
release_root / "Shared_core" / "Stage18_models"
    SW_Full_pre2025.joblib
    SW_Core_Cstar_pre2025.joblib
    SW_Pmin_pre2025.joblib
    SW_Pint_pre2025.joblib
    GW_Full_pre2025.joblib
    GW_Core_Cstar_pre2025.joblib
    GW_Pmin_pre2025.joblib
    GW_Pint_pre2025.joblib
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
    mean_absolute_error,
)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
)


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
release_root = BASE_DIR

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

# Frozen Stage-7 files:
#   - minimum-panel composition
#   - historical independent-test pred_full / pred_minimum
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

OUTPUT_FILE = (
    SHARED_DIR
    / "SW_GW_18_2025_independent_validation.xlsx"
)

MODEL_OUTPUT_DIR = (
    SHARED_DIR
    / "Stage18_models"
)


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

TARGET_COLUMN = "WQI"
FEATURE_PREFIX = "q_"
TEST_YEAR = 2025

SW_LEGACY_PRED_SHEET = "Predictions_2025"
GW_LEGACY_PRED_SHEET = "Test2025_predictions"

EXPECTED_SW_FULL_K = 24
EXPECTED_GW_FULL_K = 37
EXPECTED_CORE_K = 4
EXPECTED_SW_PMIN_K = 13
EXPECTED_GW_PMIN_K = 12

SAVE_STAGE18_MODELS = True


# =============================================================================
# 3. HELPERS
# =============================================================================

def rmse(y_true, y_pred):
    return float(
        np.sqrt(
            mean_squared_error(
                y_true,
                y_pred,
            )
        )
    )


def performance(y_true, y_pred):
    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    return {
        "R2":
            (
                float(
                    r2_score(
                        y_true,
                        y_pred,
                    )
                )
                if len(y_true) >= 2
                else np.nan
            ),

        "RMSE":
            rmse(
                y_true,
                y_pred,
            ),

        "MAE":
            float(
                mean_absolute_error(
                    y_true,
                    y_pred,
                )
            ),
    }


def clean_text(value):
    if pd.isna(value):
        return None

    return str(
        value
    ).strip()


def as_feature(indicator):
    text = clean_text(
        indicator
    )

    if text is None:
        return None

    if text.startswith(
        FEATURE_PREFIX
    ):
        return text

    return (
        FEATURE_PREFIX
        +
        text
    )


def check_unique_record_id(df, label):
    if "record_id" not in df.columns:
        raise KeyError(
            f"{label}: missing 'record_id'."
        )

    if df["record_id"].isna().any():
        raise ValueError(
            f"{label}: record_id contains NaN."
        )

    duplicated = df.loc[
        df[
            "record_id"
        ].duplicated(
            keep=False
        ),
        "record_id",
    ]

    if len(
        duplicated
    ) > 0:
        raise ValueError(
            f"{label}: duplicated record_id. "
            f"Examples={duplicated.head(10).tolist()}"
        )


def numeric_check(df, columns, label):
    for col in columns:
        if col not in df.columns:
            raise KeyError(
                f"{label}: missing '{col}'."
            )

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    if df[
        columns
    ].isna().any().any():
        bad = (
            df[
                columns
            ]
            .isna()
            .sum()
        )

        bad = bad.loc[
            bad > 0
        ]

        raise ValueError(
            f"{label}: NaN/non-numeric values remain:\n"
            f"{bad.to_string()}"
        )


def fit_predict(
    model_template,
    train,
    test,
    features,
):
    model = clone(
        model_template
    )

    model.fit(
        train[
            features
        ],
        train[
            "__TARGET__"
        ],
    )

    pred = model.predict(
        test[
            features
        ]
    )

    return (
        model,
        np.asarray(
            pred,
            dtype=float,
        ),
    )


def get_perf_row(
    perf_df,
    panel,
):
    row = perf_df.loc[
        perf_df[
            "panel"
        ].eq(
            panel
        )
    ]

    if len(
        row
    ) != 1:
        raise ValueError(
            f"Expected one performance row for panel='{panel}', "
            f"found {len(row)}."
        )

    return row.iloc[
        0
    ]


def model_params_table(
    model,
    water,
):
    if not hasattr(
        model,
        "get_params"
    ):
        return pd.DataFrame(
            [
                {
                    "water_type":
                        water,

                    "parameter":
                        "__model_repr__",

                    "value":
                        repr(
                            model
                        ),
                }
            ]
        )

    rows = []

    for key, value in sorted(
        model.get_params(
            deep=True
        ).items()
    ):
        if isinstance(
            value,
            (
                str,
                int,
                float,
                bool,
                type(None),
                np.integer,
                np.floating,
            ),
        ):
            stored = value

        else:
            stored = repr(
                value
            )

        rows.append(
            {
                "water_type":
                    water,

                "parameter":
                    key,

                "value":
                    stored,
            }
        )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 4. FILE QC
# =============================================================================

required_files = [
    STAGE9_FILE,
    STAGE11_FILE,
    SW_STAGE14_FILE,
    GW_STAGE15_FILE,
    SW_WQI_FILE,
    GW_WQI_FILE,
    SW_STAGE7_FILE,
    GW_STAGE7_FILE,
    SW_MODEL_FILE,
    GW_MODEL_FILE,
]

for file in required_files:
    if not file.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{file}"
        )

SHARED_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MODEL_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# 5. LOAD FROZEN CORE AND CANONICAL MAP
# =============================================================================

print(
    "\n"
    + "=" * 100
)

print(
    "STAGE 18 - LOAD FROZEN SHARED CORE"
)

print(
    "=" * 100
)

common_pool = pd.read_excel(
    STAGE9_FILE,
    sheet_name="Shared_Core_candidates",
)

for col in [
    "canonical_indicator",
    "SW_indicator",
    "GW_indicator",
]:
    if col not in common_pool.columns:
        raise KeyError(
            f"Stage-9 common pool missing '{col}'."
        )

    common_pool[col] = (
        common_pool[col]
        .map(
            clean_text
        )
    )

core = pd.read_excel(
    STAGE11_FILE,
    sheet_name="Shared_Core_Cstar",
)

if "canonical_indicator" not in core.columns:
    raise KeyError(
        "Shared_Core_Cstar missing 'canonical_indicator'."
    )

CORE_CANONICAL = (
    core[
        "canonical_indicator"
    ]
    .map(
        clean_text
    )
    .tolist()
)

if len(
    CORE_CANONICAL
) != EXPECTED_CORE_K:
    raise ValueError(
        f"Expected Core k={EXPECTED_CORE_K}, "
        f"found {len(CORE_CANONICAL)}."
    )

SW_MAP = {
    row[
        "canonical_indicator"
    ]:
        as_feature(
            row[
                "SW_indicator"
            ]
        )

    for _, row in common_pool.iterrows()
}

GW_MAP = {
    row[
        "canonical_indicator"
    ]:
        as_feature(
            row[
                "GW_indicator"
            ]
        )

    for _, row in common_pool.iterrows()
}

SW_CORE_FEATURES = [
    SW_MAP[
        x
    ]
    for x in CORE_CANONICAL
]

GW_CORE_FEATURES = [
    GW_MAP[
        x
    ]
    for x in CORE_CANONICAL
]

print(
    "\nFrozen C*:"
)

for i, indicator in enumerate(
    CORE_CANONICAL,
    start=1,
):
    print(
        f"{i:2d}. {indicator}"
    )


# =============================================================================
# 6. LOAD FROZEN P_INT
# =============================================================================

sw_pint_table = pd.read_excel(
    SW_STAGE14_FILE,
    sheet_name="P_SW_int",
)

gw_pint_table = pd.read_excel(
    GW_STAGE15_FILE,
    sheet_name="P_GW_int",
)

for label, table in [
    (
        "SW P_int",
        sw_pint_table,
    ),
    (
        "GW P_int",
        gw_pint_table,
    ),
]:
    if "feature" not in table.columns:
        raise KeyError(
            f"{label}: missing 'feature' column."
        )

SW_PINT_FEATURES = (
    sw_pint_table[
        "feature"
    ]
    .map(
        clean_text
    )
    .tolist()
)

GW_PINT_FEATURES = (
    gw_pint_table[
        "feature"
    ]
    .map(
        clean_text
    )
    .tolist()
)


# =============================================================================
# 7. LOAD FROZEN P_MIN
# =============================================================================

def read_frozen_pmin(
    file,
    expected_k,
    water,
):
    sheets = pd.ExcelFile(
        file
    ).sheet_names

    preferred = [
        "Selected_panel",
        "Minimum_panel",
        "Selected_features",
    ]

    checked = []

    for sheet in (
        preferred
        +
        [
            x
            for x in sheets
            if x not in preferred
        ]
    ):
        if sheet not in sheets:
            continue

        tmp = pd.read_excel(
            file,
            sheet_name=sheet,
        )

        checked.append(
            (
                sheet,
                len(
                    tmp
                ),
                list(
                    tmp.columns
                ),
            )
        )

        if (
            "feature" in tmp.columns
            and
            len(
                tmp
            ) == expected_k
        ):
            features = (
                tmp[
                    "feature"
                ]
                .map(
                    clean_text
                )
                .tolist()
            )

            if len(
                set(
                    features
                )
            ) != expected_k:
                raise ValueError(
                    f"{water}: frozen Pmin in sheet '{sheet}' "
                    f"contains duplicated feature names."
                )

            print(
                f"{water}: frozen Pmin sheet = '{sheet}', "
                f"k={len(features)}"
            )

            return (
                features,
                tmp.copy(),
                sheet,
            )

    raise ValueError(
        f"{water}: cannot locate frozen minimum panel with "
        f"k={expected_k} and a 'feature' column in:\n{file}\n"
        f"Available sheets={sheets}\n"
        f"Checked summary={checked}"
    )


(
    SW_PMIN_FEATURES,
    sw_pmin_table,
    SW_PMIN_SHEET,
) = read_frozen_pmin(
    SW_STAGE7_FILE,
    EXPECTED_SW_PMIN_K,
    "SW",
)

(
    GW_PMIN_FEATURES,
    gw_pmin_table,
    GW_PMIN_SHEET,
) = read_frozen_pmin(
    GW_STAGE7_FILE,
    EXPECTED_GW_PMIN_K,
    "GW",
)


# =============================================================================
# 8. LOAD MODEL TEMPLATES
# =============================================================================

print(
    "\n"
    + "=" * 100
)

print(
    "LOAD FROZEN MODEL TEMPLATES / HYPERPARAMETERS"
)

print(
    "=" * 100
)

SW_MODEL_TEMPLATE = joblib.load(
    SW_MODEL_FILE
)

GW_MODEL_TEMPLATE = joblib.load(
    GW_MODEL_FILE
)


# =============================================================================
# 9. WATER DATA LOADER
# =============================================================================

def load_water(
    water,
    wqi_file,
    legacy_file,
    legacy_sheet,
    model_template,
    expected_full_k,
    required_panel_features,
):
    print(
        "\n"
        + "-" * 100
    )

    print(
        f"LOAD {water}: DEVELOPMENT + 2025"
    )

    print(
        "-" * 100
    )

    wqi_dev = pd.read_excel(
        wqi_file,
        sheet_name="WQI_dev",
    )

    q_dev = pd.read_excel(
        wqi_file,
        sheet_name="Q_dev",
    )

    wqi_2025 = pd.read_excel(
        wqi_file,
        sheet_name="WQI_2025",
    )

    q_2025 = pd.read_excel(
        wqi_file,
        sheet_name="Q_2025",
    )

    for label, df in [
        (
            f"{water} WQI_dev",
            wqi_dev,
        ),
        (
            f"{water} Q_dev",
            q_dev,
        ),
        (
            f"{water} WQI_2025",
            wqi_2025,
        ),
        (
            f"{water} Q_2025",
            q_2025,
        ),
    ]:
        check_unique_record_id(
            df,
            label,
        )

    if TARGET_COLUMN not in wqi_dev.columns:
        raise KeyError(
            f"{water}: WQI_dev missing '{TARGET_COLUMN}'."
        )

    if TARGET_COLUMN not in wqi_2025.columns:
        raise KeyError(
            f"{water}: WQI_2025 missing '{TARGET_COLUMN}'."
        )

    # -------------------------------------------------------------------------
    # Frozen Full feature universe
    # -------------------------------------------------------------------------

    if hasattr(
        model_template,
        "feature_names_in_"
    ):
        full_features = list(
            model_template.feature_names_in_
        )

    else:
        full_features = [
            col
            for col in q_dev.columns
            if str(
                col
            ).startswith(
                FEATURE_PREFIX
            )
        ]

    if len(
        full_features
    ) != expected_full_k:
        raise ValueError(
            f"{water}: expected Full k={expected_full_k}, "
            f"found {len(full_features)}."
        )

    for feature in full_features:
        if feature not in q_dev.columns:
            raise KeyError(
                f"{water}: Q_dev missing Full feature '{feature}'."
            )

        if feature not in q_2025.columns:
            raise KeyError(
                f"{water}: Q_2025 missing Full feature '{feature}'."
            )

    for panel_name, features in required_panel_features.items():
        missing = [
            x
            for x in features
            if x not in full_features
        ]

        if missing:
            raise KeyError(
                f"{water}: frozen {panel_name} contains features "
                f"outside Full universe:\n{missing}"
            )

    # -------------------------------------------------------------------------
    # Build development set
    # -------------------------------------------------------------------------

    dev_meta = [
        col
        for col in [
            "record_id",
            "年份",
            "采样时间",
            "水源地名称",
            "水源地类型",
            "行政区",
            "区县",
            "市县",
        ]
        if col in wqi_dev.columns
    ]

    if "record_id" not in dev_meta:
        dev_meta.insert(
            0,
            "record_id",
        )

    train = (
        q_dev[
            [
                "record_id"
            ]
            +
            full_features
        ]
        .merge(
            wqi_dev[
                dev_meta
                +
                [
                    TARGET_COLUMN
                ]
            ],
            on="record_id",
            how="inner",
            validate="one_to_one",
        )
        .rename(
            columns={
                TARGET_COLUMN:
                    "__TARGET__"
            }
        )
    )

    if len(
        train
    ) != len(
        wqi_dev
    ):
        raise ValueError(
            f"{water}: development merge lost records. "
            f"WQI_dev={len(wqi_dev)}, merged={len(train)}."
        )

    numeric_check(
        train,
        full_features
        +
        [
            "__TARGET__"
        ],
        f"{water} development",
    )

    # Explicit no-2025 leakage check when year is available.
    train_year_min = np.nan
    train_year_max = np.nan

    if "年份" in train.columns:
        train["年份"] = pd.to_numeric(
            train[
                "年份"
            ],
            errors="coerce",
        )

        if train[
            "年份"
        ].isna().any():
            raise ValueError(
                f"{water}: NaN in development year."
            )

        train_year_min = int(
            train[
                "年份"
            ].min()
        )

        train_year_max = int(
            train[
                "年份"
            ].max()
        )

        if (
            train[
                "年份"
            ]
            >=
            TEST_YEAR
        ).any():
            bad_years = sorted(
                train.loc[
                    train[
                        "年份"
                    ]
                    >=
                    TEST_YEAR,
                    "年份",
                ]
                .unique()
                .tolist()
            )

            raise ValueError(
                f"{water}: development data contains year(s) "
                f"{bad_years} >= {TEST_YEAR}. Potential leakage."
            )

    # -------------------------------------------------------------------------
    # Build COMPLETE 2025 same-engine test set from WQI_2025 + Q_2025.
    # -------------------------------------------------------------------------

    test_meta = [
        col
        for col in [
            "record_id",
            "年份",
            "采样时间",
            "水源地名称",
            "水源地类型",
            "行政区",
            "区县",
            "市县",
            "水系",
            "经度",
            "纬度",
            "水质类别",
        ]
        if col in wqi_2025.columns
    ]

    if "record_id" not in test_meta:
        test_meta.insert(
            0,
            "record_id",
        )

    test = (
        wqi_2025[
            test_meta
            +
            [
                TARGET_COLUMN
            ]
        ]
        .merge(
            q_2025[
                [
                    "record_id"
                ]
                +
                full_features
            ],
            on="record_id",
            how="inner",
            validate="one_to_one",
        )
        .rename(
            columns={
                TARGET_COLUMN:
                    "__TARGET__"
            }
        )
    )

    if len(
        test
    ) != len(
        wqi_2025
    ):
        missing_ids = sorted(
            set(
                wqi_2025[
                    "record_id"
                ]
            )
            -
            set(
                test[
                    "record_id"
                ]
            )
        )

        raise ValueError(
            f"{water}: some WQI_2025 records are absent from Q_2025. "
            f"Missing N={len(missing_ids)}, "
            f"examples={missing_ids[:10]}"
        )

    numeric_check(
        test,
        full_features
        +
        [
            "__TARGET__"
        ],
        f"{water} 2025",
    )

    if "年份" in test.columns:
        test_years = set(
            pd.to_numeric(
                test[
                    "年份"
                ],
                errors="coerce",
            )
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )

        if test_years != {
            TEST_YEAR
        }:
            raise ValueError(
                f"{water}: WQI_2025 contains unexpected years "
                f"{test_years}."
            )

    overlap = (
        set(
            train[
                "record_id"
            ]
        )
        &
        set(
            test[
                "record_id"
            ]
        )
    )

    if overlap:
        raise ValueError(
            f"{water}: train/test record overlap. "
            f"Examples={list(overlap)[:10]}"
        )

    # -------------------------------------------------------------------------
    # Historical Stage-7 predictions: supplementary diagnostics only.
    # -------------------------------------------------------------------------

    legacy = None

    legacy_sheets = pd.ExcelFile(
        legacy_file
    ).sheet_names

    if legacy_sheet in legacy_sheets:
        legacy = pd.read_excel(
            legacy_file,
            sheet_name=legacy_sheet,
        )

        check_unique_record_id(
            legacy,
            f"{water} legacy 2025 predictions",
        )

        required_legacy = [
            "record_id",
            "observed_WQI",
            "pred_full",
            "pred_minimum",
        ]

        for col in required_legacy:
            if col not in legacy.columns:
                raise KeyError(
                    f"{water}: legacy sheet '{legacy_sheet}' "
                    f"missing '{col}'."
                )

        numeric_check(
            legacy,
            [
                "observed_WQI",
                "pred_full",
                "pred_minimum",
            ],
            f"{water} legacy predictions",
        )

    else:
        print(
            f"WARNING: {water} legacy prediction sheet "
            f"'{legacy_sheet}' not found; legacy diagnostic skipped."
        )

    coverage = {
        "water_type":
            water,

        "train_N":
            len(
                train
            ),

        "train_year_min":
            train_year_min,

        "train_year_max":
            train_year_max,

        "test_N":
            len(
                test
            ),

        "test_year":
            TEST_YEAR,

        "Full_k":
            len(
                full_features
            ),
    }

    print(
        f"{water}: train N={len(train)}, "
        f"test2025 N={len(test)}, "
        f"Full k={len(full_features)}"
    )

    return {
        "train":
            train,

        "test":
            test,

        "legacy":
            legacy,

        "full_features":
            full_features,

        "coverage":
            coverage,
    }


SW = load_water(
    water="SW",
    wqi_file=SW_WQI_FILE,
    legacy_file=SW_STAGE7_FILE,
    legacy_sheet=SW_LEGACY_PRED_SHEET,
    model_template=SW_MODEL_TEMPLATE,
    expected_full_k=EXPECTED_SW_FULL_K,
    required_panel_features={
        "Core":
            SW_CORE_FEATURES,

        "Pmin":
            SW_PMIN_FEATURES,

        "Pint":
            SW_PINT_FEATURES,
    },
)

GW = load_water(
    water="GW",
    wqi_file=GW_WQI_FILE,
    legacy_file=GW_STAGE7_FILE,
    legacy_sheet=GW_LEGACY_PRED_SHEET,
    model_template=GW_MODEL_TEMPLATE,
    expected_full_k=EXPECTED_GW_FULL_K,
    required_panel_features={
        "Core":
            GW_CORE_FEATURES,

        "Pmin":
            GW_PMIN_FEATURES,

        "Pint":
            GW_PINT_FEATURES,
    },
)


# =============================================================================
# 10. SAME-ENGINE 2025 INDEPENDENT TEST
# =============================================================================

def evaluate_same_engine(
    water,
    model_template,
    train,
    test,
    full_features,
    core_features,
    pmin_features,
    pint_features,
):
    print(
        "\n"
        + "=" * 100
    )

    print(
        f"{water}: SAME-ENGINE 2025 INDEPENDENT TEST"
    )

    print(
        "=" * 100
    )

    panel_specs = [
        (
            "Full",
            full_features,
        ),
        (
            "Frozen_Core_Cstar",
            core_features,
        ),
        (
            "Frozen_Pmin",
            pmin_features,
        ),
        (
            "Frozen_Pint",
            pint_features,
        ),
    ]

    models = {}
    predictions = {}
    rows = []

    y = test[
        "__TARGET__"
    ].to_numpy(
        dtype=float
    )

    for panel, features in panel_specs:
        model, pred = fit_predict(
            model_template,
            train,
            test,
            features,
        )

        models[
            panel
        ] = model

        predictions[
            panel
        ] = pred

        perf = performance(
            y,
            pred,
        )

        rows.append(
            {
                "water_type":
                    water,

                "panel":
                    panel,

                "k":
                    len(
                        features
                    ),

                "train_N":
                    len(
                        train
                    ),

                "test_N":
                    len(
                        test
                    ),

                "R2":
                    perf[
                        "R2"
                    ],

                "RMSE":
                    perf[
                        "RMSE"
                    ],

                "MAE":
                    perf[
                        "MAE"
                    ],

                "evaluation_engine":
                    "Stage18_same_engine",
            }
        )

        print(
            f"{panel:22s} "
            f"k={len(features):2d}  "
            f"R2={perf['R2']:.6f}  "
            f"RMSE={perf['RMSE']:.6f}  "
            f"MAE={perf['MAE']:.6f}"
        )

    perf_df = pd.DataFrame(
        rows
    )

    pred_out = (
        test
        .copy()
    )

    pred_out[
        "observed_WQI"
    ] = pred_out[
        "__TARGET__"
    ]

    pred_out[
        "pred_stage18_full"
    ] = predictions[
        "Full"
    ]

    pred_out[
        "pred_stage18_core"
    ] = predictions[
        "Frozen_Core_Cstar"
    ]

    pred_out[
        "pred_stage18_minimum"
    ] = predictions[
        "Frozen_Pmin"
    ]

    pred_out[
        "pred_stage18_integrated"
    ] = predictions[
        "Frozen_Pint"
    ]

    for suffix in [
        "full",
        "core",
        "minimum",
        "integrated",
    ]:
        pred_col = (
            "pred_stage18_"
            +
            suffix
        )

        error_col = (
            "error_stage18_"
            +
            suffix
        )

        abs_error_col = (
            "abs_error_stage18_"
            +
            suffix
        )

        pred_out[
            error_col
        ] = (
            pred_out[
                pred_col
            ]
            -
            pred_out[
                "observed_WQI"
            ]
        )

        pred_out[
            abs_error_col
        ] = (
            pred_out[
                error_col
            ]
            .abs()
        )

    preferred = [
        "record_id",
        "年份",
        "采样时间",
        "水源地名称",
        "水源地类型",
        "行政区",
        "区县",
        "市县",
        "水系",
        "经度",
        "纬度",
        "水质类别",
        "observed_WQI",
        "pred_stage18_full",
        "pred_stage18_core",
        "pred_stage18_minimum",
        "pred_stage18_integrated",
        "error_stage18_full",
        "error_stage18_core",
        "error_stage18_minimum",
        "error_stage18_integrated",
        "abs_error_stage18_full",
        "abs_error_stage18_core",
        "abs_error_stage18_minimum",
        "abs_error_stage18_integrated",
    ]

    pred_out = pred_out[
        [
            x
            for x in preferred
            if x in pred_out.columns
        ]
    ]

    return {
        "models":
            models,

        "predictions":
            pred_out,

        "performance":
            perf_df,
    }


SW_RESULT = evaluate_same_engine(
    water="SW",
    model_template=SW_MODEL_TEMPLATE,
    train=SW[
        "train"
    ],
    test=SW[
        "test"
    ],
    full_features=SW[
        "full_features"
    ],
    core_features=SW_CORE_FEATURES,
    pmin_features=SW_PMIN_FEATURES,
    pint_features=SW_PINT_FEATURES,
)

GW_RESULT = evaluate_same_engine(
    water="GW",
    model_template=GW_MODEL_TEMPLATE,
    train=GW[
        "train"
    ],
    test=GW[
        "test"
    ],
    full_features=GW[
        "full_features"
    ],
    core_features=GW_CORE_FEATURES,
    pmin_features=GW_PMIN_FEATURES,
    pint_features=GW_PINT_FEATURES,
)


# =============================================================================
# 11. LEGACY STAGE-7 DIAGNOSTIC
# =============================================================================

def legacy_diagnostic(
    water,
    same_engine_predictions,
    legacy,
):
    if legacy is None:
        return pd.DataFrame()

    merged = (
        same_engine_predictions[
            [
                "record_id",
                "observed_WQI",
                "pred_stage18_full",
                "pred_stage18_minimum",
            ]
        ]
        .merge(
            legacy[
                [
                    "record_id",
                    "observed_WQI",
                    "pred_full",
                    "pred_minimum",
                ]
            ].rename(
                columns={
                    "observed_WQI":
                        "legacy_observed_WQI",

                    "pred_full":
                        "legacy_pred_full",

                    "pred_minimum":
                        "legacy_pred_minimum",
                }
            ),
            on="record_id",
            how="inner",
            validate="one_to_one",
        )
    )

    if len(
        merged
    ) == 0:
        return pd.DataFrame(
            [
                {
                    "water_type":
                        water,

                    "note":
                        "No overlapping record_id with legacy predictions.",
                }
            ]
        )

    observed_diff = np.abs(
        merged[
            "observed_WQI"
        ].to_numpy(
            dtype=float
        )
        -
        merged[
            "legacy_observed_WQI"
        ].to_numpy(
            dtype=float
        )
    )

    if observed_diff.max() > 1e-8:
        raise ValueError(
            f"{water}: observed WQI differs between Stage18 and "
            f"legacy prediction records; max abs diff="
            f"{observed_diff.max():.12g}"
        )

    y = merged[
        "observed_WQI"
    ].to_numpy(
        dtype=float
    )

    rows = []

    for panel, stage18_col, legacy_col in [
        (
            "Full",
            "pred_stage18_full",
            "legacy_pred_full",
        ),
        (
            "Minimum",
            "pred_stage18_minimum",
            "legacy_pred_minimum",
        ),
    ]:
        new_pred = merged[
            stage18_col
        ].to_numpy(
            dtype=float
        )

        old_pred = merged[
            legacy_col
        ].to_numpy(
            dtype=float
        )

        new_perf = performance(
            y,
            new_pred,
        )

        old_perf = performance(
            y,
            old_pred,
        )

        rows.append(
            {
                "water_type":
                    water,

                "panel":
                    panel,

                "N_common":
                    len(
                        merged
                    ),

                "Stage18_R2":
                    new_perf[
                        "R2"
                    ],

                "Stage18_RMSE":
                    new_perf[
                        "RMSE"
                    ],

                "Stage18_MAE":
                    new_perf[
                        "MAE"
                    ],

                "Legacy_R2":
                    old_perf[
                        "R2"
                    ],

                "Legacy_RMSE":
                    old_perf[
                        "RMSE"
                    ],

                "Legacy_MAE":
                    old_perf[
                        "MAE"
                    ],

                "prediction_RMSE_Stage18_vs_Legacy":
                    rmse(
                        old_pred,
                        new_pred,
                    ),

                "max_abs_prediction_diff":
                    float(
                        np.max(
                            np.abs(
                                new_pred
                                -
                                old_pred
                            )
                        )
                    ),

                "interpretation":
                    (
                        "Diagnostic only. Difference indicates the historical "
                        "Stage-7 final-fitting pipeline is not identical to "
                        "the Stage-18 same-engine refit."
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


legacy_diagnostics = pd.concat(
    [
        legacy_diagnostic(
            "SW",
            SW_RESULT[
                "predictions"
            ],
            SW[
                "legacy"
            ],
        ),
        legacy_diagnostic(
            "GW",
            GW_RESULT[
                "predictions"
            ],
            GW[
                "legacy"
            ],
        ),
    ],
    ignore_index=True,
)


# =============================================================================
# 12. SHARED-CORE JOINT 2025 METRIC
# =============================================================================

sw_full = get_perf_row(
    SW_RESULT[
        "performance"
    ],
    "Full",
)

sw_core = get_perf_row(
    SW_RESULT[
        "performance"
    ],
    "Frozen_Core_Cstar",
)

gw_full = get_perf_row(
    GW_RESULT[
        "performance"
    ],
    "Full",
)

gw_core = get_perf_row(
    GW_RESULT[
        "performance"
    ],
    "Frozen_Core_Cstar",
)

E_SW_2025 = (
    float(
        sw_core[
            "RMSE"
        ]
    )
    /
    float(
        sw_full[
            "RMSE"
        ]
    )
)

E_GW_2025 = (
    float(
        gw_core[
            "RMSE"
        ]
    )
    /
    float(
        gw_full[
            "RMSE"
        ]
    )
)

J_2025 = max(
    E_SW_2025,
    E_GW_2025,
)

sharedcore_joint_2025 = pd.DataFrame(
    [
        {
            "panel":
                "Frozen_Shared_Core_Cstar",

            "k":
                EXPECTED_CORE_K,

            "SW_Full_RMSE_2025":
                float(
                    sw_full[
                        "RMSE"
                    ]
                ),

            "SW_Core_RMSE_2025":
                float(
                    sw_core[
                        "RMSE"
                    ]
                ),

            "E_SW_2025_Core_over_Full":
                E_SW_2025,

            "GW_Full_RMSE_2025":
                float(
                    gw_full[
                        "RMSE"
                    ]
                ),

            "GW_Core_RMSE_2025":
                float(
                    gw_core[
                        "RMSE"
                    ]
                ),

            "E_GW_2025_Core_over_Full":
                E_GW_2025,

            "J_2025_max_relative_RMSE":
                J_2025,

            "note":
                (
                    "Pure independent-test diagnostic. "
                    "No re-selection of C*."
                ),
        }
    ]
)


# =============================================================================
# 13. STAGE-13 STYLE INFORMATION COVERAGE
# =============================================================================

coverage_rows = []

for water, perf_df in [
    (
        "SW",
        SW_RESULT[
            "performance"
        ],
    ),
    (
        "GW",
        GW_RESULT[
            "performance"
        ],
    ),
]:
    full_row = get_perf_row(
        perf_df,
        "Full",
    )

    core_row = get_perf_row(
        perf_df,
        "Frozen_Core_Cstar",
    )

    full_rmse = float(
        full_row[
            "RMSE"
        ]
    )

    core_rmse = float(
        core_row[
            "RMSE"
        ]
    )

    full_r2 = float(
        full_row[
            "R2"
        ]
    )

    core_r2 = float(
        core_row[
            "R2"
        ]
    )

    E = (
        core_rmse
        /
        full_rmse
    )

    IC_RMSE = (
        full_rmse
        /
        core_rmse
    )

    IC_R2 = (
        core_r2
        /
        full_r2
        if not np.isclose(
            full_r2,
            0.0,
        )
        else np.nan
    )

    coverage_rows.append(
        {
            "water_type":
                water,

            "Full_RMSE_2025":
                full_rmse,

            "Core_RMSE_2025":
                core_rmse,

            "E_RMSE_Core_over_Full_2025":
                E,

            "IC_RMSE_2025":
                IC_RMSE,

            "IC_RMSE_pct_2025":
                100
                *
                IC_RMSE,

            "Normalized_efficiency_gap_2025":
                1
                -
                IC_RMSE,

            "Normalized_efficiency_gap_pct_2025":
                100
                *
                (
                    1
                    -
                    IC_RMSE
                ),

            "Full_R2_2025":
                full_r2,

            "Core_R2_2025":
                core_r2,

            "IC_R2_2025":
                IC_R2,
        }
    )

information_coverage_2025 = pd.DataFrame(
    coverage_rows
)


# =============================================================================
# 14. AUGMENTATION BENEFIT
# =============================================================================

augmentation_rows = []

for water, perf_df in [
    (
        "SW",
        SW_RESULT[
            "performance"
        ],
    ),
    (
        "GW",
        GW_RESULT[
            "performance"
        ],
    ),
]:
    core_row = get_perf_row(
        perf_df,
        "Frozen_Core_Cstar",
    )

    pint_row = get_perf_row(
        perf_df,
        "Frozen_Pint",
    )

    core_rmse = float(
        core_row[
            "RMSE"
        ]
    )

    pint_rmse = float(
        pint_row[
            "RMSE"
        ]
    )

    augmentation_rows.append(
        {
            "water_type":
                water,

            "Core_k":
                int(
                    core_row[
                        "k"
                    ]
                ),

            "Pint_k":
                int(
                    pint_row[
                        "k"
                    ]
                ),

            "N_specific_additions":
                int(
                    pint_row[
                        "k"
                    ]
                    -
                    core_row[
                        "k"
                    ]
                ),

            "Core_RMSE_2025":
                core_rmse,

            "Pint_RMSE_2025":
                pint_rmse,

            "RMSE_reduction_Core_minus_Pint":
                core_rmse
                -
                pint_rmse,

            "RMSE_reduction_pct_vs_Core":
                100
                *
                (
                    1
                    -
                    pint_rmse
                    /
                    core_rmse
                ),

            "Core_R2_2025":
                float(
                    core_row[
                        "R2"
                    ]
                ),

            "Pint_R2_2025":
                float(
                    pint_row[
                        "R2"
                    ]
                ),

            "Delta_R2_Pint_minus_Core":
                float(
                    pint_row[
                        "R2"
                    ]
                    -
                    core_row[
                        "R2"
                    ]
                ),

            "augmentation_improved_RMSE":
                bool(
                    pint_rmse
                    <
                    core_rmse
                ),
        }
    )

augmentation_benefit_2025 = pd.DataFrame(
    augmentation_rows
)


# =============================================================================
# 15. INTEGRATION COST
# =============================================================================

integration_rows = []

for water, perf_df in [
    (
        "SW",
        SW_RESULT[
            "performance"
        ],
    ),
    (
        "GW",
        GW_RESULT[
            "performance"
        ],
    ),
]:
    pmin_row = get_perf_row(
        perf_df,
        "Frozen_Pmin",
    )

    pint_row = get_perf_row(
        perf_df,
        "Frozen_Pint",
    )

    pmin_rmse = float(
        pmin_row[
            "RMSE"
        ]
    )

    pint_rmse = float(
        pint_row[
            "RMSE"
        ]
    )

    ratio = (
        pint_rmse
        /
        pmin_rmse
    )

    integration_rows.append(
        {
            "water_type":
                water,

            "Pmin_k":
                int(
                    pmin_row[
                        "k"
                    ]
                ),

            "Pint_k":
                int(
                    pint_row[
                        "k"
                    ]
                ),

            "Delta_n_Pint_minus_Pmin":
                int(
                    pint_row[
                        "k"
                    ]
                    -
                    pmin_row[
                        "k"
                    ]
                ),

            "Pmin_RMSE_2025":
                pmin_rmse,

            "Pint_RMSE_2025":
                pint_rmse,

            "Delta_RMSE_Pint_minus_Pmin_2025":
                pint_rmse
                -
                pmin_rmse,

            "RMSE_ratio_Pint_vs_Pmin_2025":
                ratio,

            "RMSE_increase_pct_2025":
                100
                *
                (
                    ratio
                    -
                    1
                ),

            "Pmin_R2_2025":
                float(
                    pmin_row[
                        "R2"
                    ]
                ),

            "Pint_R2_2025":
                float(
                    pint_row[
                        "R2"
                    ]
                ),

            "Delta_R2_Pint_minus_Pmin_2025":
                float(
                    pint_row[
                        "R2"
                    ]
                    -
                    pmin_row[
                        "R2"
                    ]
                ),

            "note":
                (
                    "Same-engine independent-test comparison. "
                    "The development one-SE stopping rule is NOT "
                    "re-applied on 2025."
                ),
        }
    )

integration_cost_2025 = pd.DataFrame(
    integration_rows
)


# =============================================================================
# 16. SUMMARY / FEATURES / METHODS
# =============================================================================

summary_2025 = pd.concat(
    [
        SW_RESULT[
            "performance"
        ],
        GW_RESULT[
            "performance"
        ],
    ],
    ignore_index=True,
)

data_coverage = pd.DataFrame(
    [
        SW[
            "coverage"
        ],
        GW[
            "coverage"
        ],
    ]
)

sw_core_features_table = pd.DataFrame(
    {
        "canonical_indicator":
            CORE_CANONICAL,

        "feature":
            SW_CORE_FEATURES,
    }
)

gw_core_features_table = pd.DataFrame(
    {
        "canonical_indicator":
            CORE_CANONICAL,

        "feature":
            GW_CORE_FEATURES,
    }
)

model_hyperparameters = pd.concat(
    [
        model_params_table(
            SW_MODEL_TEMPLATE,
            "SW",
        ),
        model_params_table(
            GW_MODEL_TEMPLATE,
            "GW",
        ),
    ],
    ignore_index=True,
)

methods = pd.DataFrame(
    [
        {
            "item":
                "Stage",

            "value":
                "18",
        },
        {
            "item":
                "Primary design",

            "value":
                (
                    "Same-engine independent temporal test: "
                    "Full/Core/Pmin/Pint all freshly fit using the "
                    "same frozen estimator/hyperparameters and the "
                    "same pre-2025 WQI_dev/Q_dev records"
                ),
        },
        {
            "item":
                "Test set",

            "value":
                "WQI_2025 + Q_2025; test year = 2025",
        },
        {
            "item":
                "Feature selection using 2025",

            "value":
                "None",
        },
        {
            "item":
                "Augmentation selection using 2025",

            "value":
                "None",
        },
        {
            "item":
                "Hyperparameter tuning using 2025",

            "value":
                "None",
        },
        {
            "item":
                "Model fitting using 2025",

            "value":
                "None",
        },
        {
            "item":
                "Final fitting data",

            "value":
                (
                    "All records in frozen WQI_dev/Q_dev; "
                    "explicitly checked to contain no year >= 2025 "
                    "when year metadata is available"
                ),
        },
        {
            "item":
                "Shared Core",

            "value":
                "Frozen Stage-11/12 C*; not modified",
        },
        {
            "item":
                "SW integrated panel",

            "value":
                "Frozen Stage-14 P_SW_int; not modified",
        },
        {
            "item":
                "GW integrated panel",

            "value":
                "Frozen Stage-15 P_GW_int; not modified",
        },
        {
            "item":
                "Minimum panels",

            "value":
                (
                    f"Frozen Stage-7 panels; SW sheet={SW_PMIN_SHEET}, "
                    f"GW sheet={GW_PMIN_SHEET}; not re-selected"
                ),
        },
        {
            "item":
                "Historical Stage-7 pred_full/pred_minimum",

            "value":
                (
                    "Supplementary legacy diagnostic only; not used "
                    "to train, select, or define Stage-18 primary results"
                ),
        },
        {
            "item":
                "Stage-13 2025 IC_RMSE",

            "value":
                "RMSE(Full_2025) / RMSE(Core_2025)",
        },
        {
            "item":
                "Stage-14/15 2025 augmentation benefit",

            "value":
                "RMSE(Core_2025) - RMSE(Pint_2025)",
        },
        {
            "item":
                "Stage-16 2025 integration cost",

            "value":
                "RMSE(Pint_2025) - RMSE(Pmin_2025)",
        },
    ]
)


# =============================================================================
# 17. SAVE MODELS
# =============================================================================

if SAVE_STAGE18_MODELS:
    model_name_map = {
        "Full":
            "Full_pre2025",

        "Frozen_Core_Cstar":
            "Core_Cstar_pre2025",

        "Frozen_Pmin":
            "Pmin_pre2025",

        "Frozen_Pint":
            "Pint_pre2025",
    }

    for water, result in [
        (
            "SW",
            SW_RESULT,
        ),
        (
            "GW",
            GW_RESULT,
        ),
    ]:
        for panel, model in result[
            "models"
        ].items():
            joblib.dump(
                model,
                MODEL_OUTPUT_DIR
                /
                (
                    f"{water}_"
                    f"{model_name_map[panel]}"
                    f".joblib"
                ),
            )


# =============================================================================
# 18. WRITE EXCEL
# =============================================================================

print(
    "\n"
    + "=" * 100
)

print(
    "WRITE STAGE-18 OUTPUT"
)

print(
    "=" * 100
)

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl",
) as writer:

    summary_2025.to_excel(
        writer,
        sheet_name="Summary_2025",
        index=False,
    )

    SW_RESULT[
        "performance"
    ].to_excel(
        writer,
        sheet_name="SW_Performance_2025",
        index=False,
    )

    GW_RESULT[
        "performance"
    ].to_excel(
        writer,
        sheet_name="GW_Performance_2025",
        index=False,
    )

    sharedcore_joint_2025.to_excel(
        writer,
        sheet_name="SharedCore_joint_2025",
        index=False,
    )

    information_coverage_2025.to_excel(
        writer,
        sheet_name="Information_Coverage_2025",
        index=False,
    )

    augmentation_benefit_2025.to_excel(
        writer,
        sheet_name="Augmentation_Benefit_2025",
        index=False,
    )

    integration_cost_2025.to_excel(
        writer,
        sheet_name="Integration_Cost_2025",
        index=False,
    )

    legacy_diagnostics.to_excel(
        writer,
        sheet_name="Legacy_Stage7_Diagnostic",
        index=False,
    )

    SW_RESULT[
        "predictions"
    ].to_excel(
        writer,
        sheet_name="SW_Predictions_2025",
        index=False,
    )

    GW_RESULT[
        "predictions"
    ].to_excel(
        writer,
        sheet_name="GW_Predictions_2025",
        index=False,
    )

    data_coverage.to_excel(
        writer,
        sheet_name="Data_Coverage",
        index=False,
    )

    sw_core_features_table.to_excel(
        writer,
        sheet_name="SW_Core_features",
        index=False,
    )

    gw_core_features_table.to_excel(
        writer,
        sheet_name="GW_Core_features",
        index=False,
    )

    sw_pmin_table.to_excel(
        writer,
        sheet_name="SW_Pmin_features",
        index=False,
    )

    gw_pmin_table.to_excel(
        writer,
        sheet_name="GW_Pmin_features",
        index=False,
    )

    sw_pint_table.to_excel(
        writer,
        sheet_name="SW_Pint_features",
        index=False,
    )

    gw_pint_table.to_excel(
        writer,
        sheet_name="GW_Pint_features",
        index=False,
    )

    model_hyperparameters.to_excel(
        writer,
        sheet_name="Model_hyperparameters",
        index=False,
    )

    methods.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False,
    )

    # Basic formatting
    workbook = writer.book

    for sheet_name in workbook.sheetnames:
        ws = workbook[
            sheet_name
        ]

        ws.freeze_panes = "A2"

        if ws.max_row >= 1:
            ws.auto_filter.ref = ws.dimensions

        for column_cells in ws.columns:
            column_letter = column_cells[
                0
            ].column_letter

            max_len = 0

            for cell in column_cells[:200]:
                if cell.value is None:
                    continue

                max_len = max(
                    max_len,
                    len(
                        str(
                            cell.value
                        )
                    ),
                )

            ws.column_dimensions[
                column_letter
            ].width = min(
                max(
                    max_len
                    +
                    2,
                    10,
                ),
                45,
            )


# =============================================================================
# 19. FINAL CONSOLE
# =============================================================================

print(
    "\n"
    + "=" * 100
)

print(
    "STAGE 18 COMPLETE"
)

print(
    "=" * 100
)

print(
    f"\nOutput:\n{OUTPUT_FILE}"
)

if SAVE_STAGE18_MODELS:
    print(
        f"\nModels:\n{MODEL_OUTPUT_DIR}"
    )

print(
    "\nPRIMARY SAME-ENGINE 2025 PERFORMANCE:"
)

print(
    summary_2025.to_string(
        index=False
    )
)

print(
    "\nSHARED-CORE JOINT 2025:"
)

print(
    sharedcore_joint_2025.to_string(
        index=False
    )
)

print(
    "\nINFORMATION COVERAGE 2025:"
)

print(
    information_coverage_2025.to_string(
        index=False
    )
)

print(
    "\nAUGMENTATION BENEFIT 2025:"
)

print(
    augmentation_benefit_2025.to_string(
        index=False
    )
)

print(
    "\nINTEGRATION COST 2025:"
)

print(
    integration_cost_2025.to_string(
        index=False
    )
)

if len(
    legacy_diagnostics
) > 0:
    print(
        "\nLEGACY STAGE-7 DIAGNOSTIC:"
    )

    print(
        legacy_diagnostics.to_string(
            index=False
        )
    )
