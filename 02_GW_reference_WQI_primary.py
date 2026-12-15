# -*- coding: utf-8 -*-

"""
02_GW_reference_WQI_primary.py
===============================================================================

Groundwater Stage 2
Primary transparent reference WQI

INPUT
-----
GW_01_screening.xlsx

STRICT TEMPORAL DESIGN
----------------------
Development:
    2021-2024

Independent test:
    2025

2025 does NOT participate in:
    - information eligibility
    - missing-value imputation fitting
    - WQI parameter determination

REFERENCE STANDARD
------------------
GB/T 14848-2017
Standard for groundwater quality

PRIMARY WQI
-----------
Uses frozen information-eligible GW indicators from Stage 1.

For ordinary graded indicators:
    GB/T 14848-2017 class thresholds are used as q-score anchors.

For pH:
    special bidirectional transformation.

For total alpha / beta radioactivity:
    class-III guidance value is treated as a single-limit anchor.

Equal weights:

    d_ij = 100 - q_ij

    D_i = sqrt(mean_j(d_ij^2))

    WQI_i = 100 - D_i

Interpretation:
    This is a transparent analytical Reference WQI constructed
    from GB/T 14848-2017 thresholds.

    It is NOT an official WQI published in GB/T 14848-2017.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd


warnings.filterwarnings(
    "ignore",
    category=UserWarning
)


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


SCREENING_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_01_screening.xlsx"
)


OUTPUT_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_02_reference_WQI_primary.xlsx"
)


# =============================================================================
# 2. BASIC CONFIGURATION
# =============================================================================

FEATURE_PREFIX = "q_"

EXPECTED_DEV_YEARS = {
    2021,
    2022,
    2023,
    2024
}

EXPECTED_TEST_YEAR = 2025


# =============================================================================
# Single-limit exponential transformation
#
# q(S) = 60
#
# q = 100 * exp(-alpha * x/S)
#
# alpha = -ln(0.6)
# =============================================================================

SINGLE_LIMIT_Q_AT_S = 60.0

SINGLE_LIMIT_ALPHA = (
    -np.log(
        SINGLE_LIMIT_Q_AT_S
        / 100.0
    )
)


# =============================================================================
# 3. GB/T 14848-2017 THRESHOLDS
#
# Values are in the SAME units as the raw GW dataset.
#
# Most:
#     mg/L
#
# VOCs:
#     microgram/L
#
# Total alpha/beta:
#     Bq/L
#
# Threshold structure:
#     class I
#     class II
#     class III
#     class IV
#
# Class V is "> class IV threshold", therefore there is no finite class-V
# upper boundary.
# =============================================================================

GW_THRESHOLDS = {

    "色":
        [5.0, 5.0, 15.0, 25.0],

    "浑浊度":
        [3.0, 3.0, 3.0, 10.0],

    "总硬度(以CaCO3计)":
        [150.0, 300.0, 450.0, 650.0],

    "溶解性总固体":
        [300.0, 500.0, 1000.0, 2000.0],

    "硫酸盐":
        [50.0, 150.0, 250.0, 350.0],

    "氯化物":
        [50.0, 150.0, 250.0, 350.0],

    "铁":
        [0.10, 0.20, 0.30, 2.00],

    "锰":
        [0.05, 0.05, 0.10, 1.50],

    "铜":
        [0.01, 0.05, 1.00, 1.50],

    "锌":
        [0.05, 0.50, 1.00, 5.00],

    "铝":
        [0.01, 0.05, 0.20, 0.50],

    "挥发性酚类(以苯酚计)":
        [0.001, 0.001, 0.002, 0.010],

    # Class I = "不得检出".
    # Operational numerical origin = 0.
    "阴离子表面活性剂":
        [0.0, 0.10, 0.30, 0.30],

    "耗氧量(以CODMn法.以O2计)":
        [1.0, 2.0, 3.0, 10.0],

    "氨氮(以N计)":
        [0.02, 0.10, 0.50, 1.50],

    "硫化物":
        [0.005, 0.010, 0.020, 0.100],

    "钠":
        [100.0, 150.0, 200.0, 400.0],

    "总大肠菌群":
        [3.0, 3.0, 3.0, 100.0],

    "菌落总数":
        [100.0, 100.0, 100.0, 1000.0],

    "亚硝酸盐(以N计)":
        [0.01, 0.10, 1.00, 4.80],

    "硝酸盐(以N计)":
        [2.0, 5.0, 20.0, 30.0],

    "氰化物":
        [0.001, 0.010, 0.050, 0.100],

    "氟化物":
        [1.0, 1.0, 1.0, 2.0],

    "碘化物":
        [0.04, 0.04, 0.08, 0.50],

    "汞":
        [0.0001, 0.0001, 0.001, 0.002],

    "砷":
        [0.001, 0.001, 0.010, 0.050],

    "硒":
        [0.010, 0.010, 0.010, 0.100],

    "镉":
        [0.0001, 0.001, 0.005, 0.010],

    "铬(六价)":
        [0.005, 0.010, 0.050, 0.100],

    "铅":
        [0.005, 0.005, 0.010, 0.100],

    # IMPORTANT:
    # Raw GW VOC values such as 0.4L are assumed to be in µg/L,
    # consistent with GB/T 14848-2017 table units.
    "三氯甲烷":
        [0.5, 6.0, 60.0, 300.0],

    "四氯化碳":
        [0.5, 0.5, 2.0, 50.0],

    "苯":
        [0.5, 1.0, 10.0, 120.0],

    "甲苯":
        [0.5, 140.0, 700.0, 1400.0]
}


# =============================================================================
# Radioactivity class-III guidance values
# =============================================================================

RADIOACTIVITY_LIMITS = {

    "总α放射性":
        0.5,

    "总β放射性":
        1.0
}


# =============================================================================
# 4. Q SCORE ANCHORS
#
# For class thresholds:
#
# I   -> 100
# II  -> 80
# III -> 60
# IV  -> 40
#
# If limits are duplicated, duplicate x-nodes are collapsed conservatively
# using the LOWEST q attached to that threshold.
#
# Example:
#
#   Mn:
#       0.05 = I and II threshold
#
#   collapsed anchor:
#       0.05 -> q=80
#
# Above the largest finite threshold:
# q decreases linearly from 40 at class-IV threshold
# to 0 at 2 × class-IV threshold.
# =============================================================================

CLASS_Q = np.array(
    [
        100.0,
        80.0,
        60.0,
        40.0
    ],
    dtype=float
)


# =============================================================================
# 5. LOAD STAGE-1 DATA
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ GW STAGE-1 SCREENING OUTPUT"
)

print(
    "=" * 80
)


if not SCREENING_FILE.exists():

    raise FileNotFoundError(
        f"Stage-1 file not found:\n"
        f"{SCREENING_FILE}"
    )


eligibility = pd.read_excel(
    SCREENING_FILE,
    sheet_name="Eligibility"
)


eligible_sheet = pd.read_excel(
    SCREENING_FILE,
    sheet_name="Eligible_indicators"
)


dev_metadata = pd.read_excel(
    SCREENING_FILE,
    sheet_name="Dev_metadata"
)


test_metadata = pd.read_excel(
    SCREENING_FILE,
    sheet_name="Test_metadata"
)


X_dev_raw = pd.read_excel(
    SCREENING_FILE,
    sheet_name="X_dev_eligible"
)


X_2025_raw = pd.read_excel(
    SCREENING_FILE,
    sheet_name="X_2025_eligible"
)


# =============================================================================
# 6. FREEZE ELIGIBLE SET
# =============================================================================

ELIGIBLE_INDICATORS = (

    eligible_sheet[
        "indicator"
    ]

    .astype(str)

    .tolist()
)


print(
    f"Frozen information-eligible GW indicators = "
    f"{len(ELIGIBLE_INDICATORS)}"
)


for i, indicator in enumerate(
    ELIGIBLE_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


# =============================================================================
# Expected exclusions from Stage 1
# =============================================================================

EXPECTED_EXCLUDED = {
    "嗅和味",
    "肉眼可见物"
}


actual_excluded = set(

    eligibility.loc[
        ~eligibility[
            "Information_eligible"
        ],
        "indicator"
    ].astype(str)
)


if actual_excluded != EXPECTED_EXCLUDED:

    print(
        "\nWARNING:"
    )

    print(
        "Stage-1 exclusions differ from expected current run."
    )

    print(
        actual_excluded
    )


# =============================================================================
# 7. WQI INDICATOR UNIVERSE
#
# All 37 information-eligible indicators have a usable GB/T 14848-2017
# transformation:
#
# 34 ordinary graded indicators
# 1 pH
# 2 radioactive guidance indicators
# =============================================================================

WQI_INDICATORS = (
    ELIGIBLE_INDICATORS.copy()
)


EXPECTED_STANDARD_SET = (

    set(
        GW_THRESHOLDS.keys()
    )

    |

    {
        "pH"
    }

    |

    set(
        RADIOACTIVITY_LIMITS.keys()
    )
)


if set(
    WQI_INDICATORS
) != EXPECTED_STANDARD_SET:

    raise ValueError(

        "\nEligible indicator universe does not exactly match "
        "the configured GW standard universe.\n"

        f"Eligible but no WQI transform:\n"
        f"{set(WQI_INDICATORS) - EXPECTED_STANDARD_SET}\n\n"

        f"Configured but not eligible:\n"
        f"{EXPECTED_STANDARD_SET - set(WQI_INDICATORS)}"
    )


N_WQI = (
    len(
        WQI_INDICATORS
    )
)


print(
    f"\nPrimary GW WQI indicators = "
    f"{N_WQI}"
)


# =============================================================================
# 8. TEMPORAL METADATA QC
# =============================================================================

for name, data in [

    (
        "Development",
        dev_metadata
    ),

    (
        "2025",
        test_metadata
    )
]:

    if "年份" not in data.columns:

        raise KeyError(
            f"{name}: 年份 missing."
        )


    data[
        "年份"
    ] = pd.to_numeric(
        data[
            "年份"
        ],
        errors="coerce"
    )


dev_years = set(

    dev_metadata[
        "年份"
    ]
    .dropna()
    .astype(int)
    .unique()
)


test_years = set(

    test_metadata[
        "年份"
    ]
    .dropna()
    .astype(int)
    .unique()
)


if not dev_years.issubset(
    EXPECTED_DEV_YEARS
):

    raise ValueError(
        f"Unexpected development years: "
        f"{dev_years}"
    )


if test_years != {
    EXPECTED_TEST_YEAR
}:

    raise ValueError(
        f"Unexpected test years: "
        f"{test_years}"
    )


print(
    "\nTemporal separation:"
)


print(
    f"Development years = "
    f"{sorted(dev_years)}"
)


print(
    f"Test years = "
    f"{sorted(test_years)}"
)


print(
    "PASS"
)


# =============================================================================
# 9. RECORD-ID QC
# =============================================================================

for name, df in [

    (
        "X_dev",
        X_dev_raw
    ),

    (
        "X_2025",
        X_2025_raw
    ),

    (
        "Dev_metadata",
        dev_metadata
    ),

    (
        "Test_metadata",
        test_metadata
    )
]:

    if "record_id" not in df.columns:

        raise KeyError(
            f"{name}: record_id missing."
        )


if not X_dev_raw[
    "record_id"
].is_unique:

    raise ValueError(
        "X_dev record_id not unique."
    )


if not X_2025_raw[
    "record_id"
].is_unique:

    raise ValueError(
        "X_2025 record_id not unique."
    )


# =============================================================================
# 10. NUMERIC MATRICES
# =============================================================================

X_dev = (

    X_dev_raw[
        [
            "record_id"
        ]
        + WQI_INDICATORS
    ]

    .copy()
)


X_2025 = (

    X_2025_raw[
        [
            "record_id"
        ]
        + WQI_INDICATORS
    ]

    .copy()
)


for indicator in WQI_INDICATORS:

    X_dev[
        indicator
    ] = pd.to_numeric(
        X_dev[
            indicator
        ],
        errors="coerce"
    )


    X_2025[
        indicator
    ] = pd.to_numeric(
        X_2025[
            indicator
        ],
        errors="coerce"
    )


# =============================================================================
# 11. DEV-ONLY MEDIAN IMPUTATION
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "FIT DEVELOPMENT-ONLY IMPUTATION"
)

print(
    "=" * 80
)


imputation_rows = []


DEV_MEDIANS = {}


for indicator in WQI_INDICATORS:


    dev_values = (
        X_dev[
            indicator
        ]
    )


    missing_dev_before = int(
        dev_values
        .isna()
        .sum()
    )


    missing_2025_before = int(

        X_2025[
            indicator
        ]
        .isna()
        .sum()
    )


    median = (
        dev_values
        .median(
            skipna=True
        )
    )


    if pd.isna(
        median
    ):

        raise ValueError(
            f"Development median is NaN: "
            f"{indicator}"
        )


    DEV_MEDIANS[
        indicator
    ] = float(
        median
    )


    X_dev[
        indicator
    ] = (

        X_dev[
            indicator
        ]

        .fillna(
            median
        )
    )


    X_2025[
        indicator
    ] = (

        X_2025[
            indicator
        ]

        .fillna(
            median
        )
    )


    imputation_rows.append({

        "indicator":
            indicator,

        "development_median":
            median,

        "dev_missing_before":
            missing_dev_before,

        "test2025_missing_before":
            missing_2025_before,

        "imputation_source":
            "Development_2021_2024_only"
    })


imputation_table = pd.DataFrame(
    imputation_rows
)


TOTAL_DEV_IMPUTED = int(
    imputation_table[
        "dev_missing_before"
    ].sum()
)


TOTAL_2025_IMPUTED = int(
    imputation_table[
        "test2025_missing_before"
    ].sum()
)


print(
    f"Development imputed cells = "
    f"{TOTAL_DEV_IMPUTED}"
)


print(
    f"2025 imputed cells using frozen dev medians = "
    f"{TOTAL_2025_IMPUTED}"
)


if (
    X_dev[
        WQI_INDICATORS
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN remains in development matrix."
    )


if (
    X_2025[
        WQI_INDICATORS
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN remains in 2025 matrix."
    )


# =============================================================================
# 12. STANDARD-THRESHOLD TABLE
# =============================================================================

standard_rows = []


for indicator, thresholds in (
    GW_THRESHOLDS.items()
):


    standard_rows.append({

        "indicator":
            indicator,

        "transform":
            "graded_upper_limit",

        "Class_I":
            thresholds[
                0
            ],

        "Class_II":
            thresholds[
                1
            ],

        "Class_III":
            thresholds[
                2
            ],

        "Class_IV":
            thresholds[
                3
            ],

        "single_limit":
            np.nan
    })


standard_rows.append({

    "indicator":
        "pH",

    "transform":
        "pH_bidirectional",

    "Class_I":
        np.nan,

    "Class_II":
        np.nan,

    "Class_III":
        np.nan,

    "Class_IV":
        np.nan,

    "single_limit":
        np.nan
})


for indicator, limit in (
    RADIOACTIVITY_LIMITS.items()
):


    standard_rows.append({

        "indicator":
            indicator,

        "transform":
            "single_limit_exponential",

        "Class_I":
            np.nan,

        "Class_II":
            np.nan,

        "Class_III":
            limit,

        "Class_IV":
            np.nan,

        "single_limit":
            limit
    })


standard_table = pd.DataFrame(
    standard_rows
)


# =============================================================================
# 13. COLLAPSE DUPLICATED STANDARD THRESHOLDS
# =============================================================================

def make_collapsed_anchors(
    thresholds
):

    """
    Convert:
        thresholds = [I, II, III, IV]
        q          = [100,80,60,40]

    Duplicate x thresholds are collapsed conservatively
    to the lowest associated q.

    Example:
        [0.05, 0.05, 0.10, 1.50]

    becomes:
        0.05 -> 80
        0.10 -> 60
        1.50 -> 40
    """


    pairs = pd.DataFrame({

        "x":
            np.asarray(
                thresholds,
                dtype=float
            ),

        "q":
            CLASS_Q
    })


    collapsed = (

        pairs

        .groupby(
            "x",
            as_index=False
        )

        .agg(
            q=(
                "q",
                "min"
            )
        )

        .sort_values(
            "x"
        )

        .reset_index(
            drop=True
        )
    )


    return (
        collapsed[
            "x"
        ].to_numpy(
            dtype=float
        ),

        collapsed[
            "q"
        ].to_numpy(
            dtype=float
        )
    )


# =============================================================================
# 14. GRADED SCORE
# =============================================================================

def score_graded_upper_limit(
    x,
    thresholds
):

    """
    Lower concentration = better.

    q-score:
        range [0,100]

    Within/between regulatory anchors:
        piecewise linear interpolation.

    Below first anchor:
        q = first-anchor q or up to 100 at zero.

    Above class-IV limit:
        q declines linearly to 0 at 2 * class-IV limit.
    """


    x = np.asarray(
        x,
        dtype=float
    )


    anchors_x, anchors_q = (
        make_collapsed_anchors(
            thresholds
        )
    )


    q = np.full(
        x.shape,
        np.nan,
        dtype=float
    )


    # -------------------------------------------------------------------------
    # Valid non-negative concentrations
    # -------------------------------------------------------------------------

    valid = np.isfinite(
        x
    )


    xv = np.maximum(
        x[
            valid
        ],
        0.0
    )


    first_x = float(
        anchors_x[
            0
        ]
    )


    first_q = float(
        anchors_q[
            0
        ]
    )


    last_x = float(
        anchors_x[
            -1
        ]
    )


    last_q = float(
        anchors_q[
            -1
        ]
    )


    qv = np.empty_like(
        xv,
        dtype=float
    )


    # -------------------------------------------------------------------------
    # Below first standard anchor
    # -------------------------------------------------------------------------

    low_mask = (
        xv
        <=
        first_x
    )


    if first_x > 0:

        # 0 concentration -> 100
        # first anchor -> corresponding q
        qv[
            low_mask
        ] = (

            100.0

            +

            (
                first_q
                -
                100.0
            )

            *
            (
                xv[
                    low_mask
                ]
                /
                first_x
            )
        )


    else:

        qv[
            low_mask
        ] = (
            first_q
        )


    # -------------------------------------------------------------------------
    # Between anchors
    # -------------------------------------------------------------------------

    for i in range(
        len(
            anchors_x
        ) - 1
    ):


        x1 = (
            anchors_x[
                i
            ]
        )


        x2 = (
            anchors_x[
                i + 1
            ]
        )


        q1 = (
            anchors_q[
                i
            ]
        )


        q2 = (
            anchors_q[
                i + 1
            ]
        )


        mask = (

            (xv > x1)

            &

            (xv <= x2)
        )


        qv[
            mask
        ] = (

            q1

            +

            (
                q2
                -
                q1
            )

            *
            (
                (
                    xv[
                        mask
                    ]
                    -
                    x1
                )

                /

                (
                    x2
                    -
                    x1
                )
            )
        )


    # -------------------------------------------------------------------------
    # Above class-IV upper limit
    #
    # class-IV upper threshold -> q=40
    # 2*threshold              -> q=0
    # -------------------------------------------------------------------------

    high_mask = (
        xv
        >
        last_x
    )


    if last_x > 0:

        high_zero = (
            2.0
            *
            last_x
        )


        qv[
            high_mask
        ] = (

            last_q

            *

            (
                1.0

                -

                (
                    xv[
                        high_mask
                    ]
                    -
                    last_x
                )

                /

                (
                    high_zero
                    -
                    last_x
                )
            )
        )


    else:

        qv[
            high_mask
        ] = 0.0


    qv = np.clip(
        qv,
        0.0,
        100.0
    )


    q[
        valid
    ] = qv


    return q


# =============================================================================
# 15. pH SCORE
#
# GB/T 14848-2017:
#
# I-III:
#     6.5 <= pH <= 8.5
#
# IV:
#     5.5 <= pH < 6.5
#     8.5 < pH <= 9.0
#
# V:
#     pH < 5.5
#     pH > 9.0
#
# Continuous operational score:
#
# 6.5-8.5:
#     q = 100
#
# 5.5 / 9.0:
#     q = 40
#
# 4.5 / 10.0:
#     q = 0
#
# This does NOT invent distinctions among I/II/III where the
# standard itself does not distinguish pH.
# =============================================================================

def score_pH(
    x
):


    x = np.asarray(
        x,
        dtype=float
    )


    q = np.full(
        x.shape,
        np.nan,
        dtype=float
    )


    valid = np.isfinite(
        x
    )


    xv = (
        x[
            valid
        ]
    )


    qv = np.zeros_like(
        xv,
        dtype=float
    )


    # -------------------------------------------------------------------------
    # Ideal / I-III regulatory range
    # -------------------------------------------------------------------------

    ideal = (

        (xv >= 6.5)

        &

        (xv <= 8.5)
    )


    qv[
        ideal
    ] = 100.0


    # -------------------------------------------------------------------------
    # Acid-side class IV
    # 6.5 -> 100
    # 5.5 -> 40
    # -------------------------------------------------------------------------

    acid_iv = (

        (xv >= 5.5)

        &

        (xv < 6.5)
    )


    qv[
        acid_iv
    ] = (

        40.0

        +

        60.0

        *
        (
            xv[
                acid_iv
            ]
            -
            5.5
        )
    )


    # -------------------------------------------------------------------------
    # Acid-side class V
    # 5.5 -> 40
    # 4.5 -> 0
    # -------------------------------------------------------------------------

    acid_v = (

        (xv >= 4.5)

        &

        (xv < 5.5)
    )


    qv[
        acid_v
    ] = (

        40.0

        *
        (
            xv[
                acid_v
            ]
            -
            4.5
        )
    )


    # -------------------------------------------------------------------------
    # Alkaline-side class IV
    # 8.5 -> 100
    # 9.0 -> 40
    # -------------------------------------------------------------------------

    alk_iv = (

        (xv > 8.5)

        &

        (xv <= 9.0)
    )


    qv[
        alk_iv
    ] = (

        100.0

        -

        60.0

        *
        (
            (
                xv[
                    alk_iv
                ]
                -
                8.5
            )

            /

            0.5
        )
    )


    # -------------------------------------------------------------------------
    # Alkaline-side class V
    # 9.0 -> 40
    # 10.0 -> 0
    # -------------------------------------------------------------------------

    alk_v = (

        (xv > 9.0)

        &

        (xv <= 10.0)
    )


    qv[
        alk_v
    ] = (

        40.0

        *

        (
            1.0

            -

            (
                xv[
                    alk_v
                ]
                -
                9.0
            )
        )
    )


    qv = np.clip(
        qv,
        0.0,
        100.0
    )


    q[
        valid
    ] = qv


    return q


# =============================================================================
# 16. SINGLE-LIMIT SCORE
# =============================================================================

def score_single_limit(
    x,
    limit
):


    x = np.asarray(
        x,
        dtype=float
    )


    x = np.maximum(
        x,
        0.0
    )


    q = (

        100.0

        *

        np.exp(

            -SINGLE_LIMIT_ALPHA

            *

            (
                x
                /
                limit
            )
        )
    )


    return np.clip(
        q,
        0.0,
        100.0
    )


# =============================================================================
# 17. BUILD Q MATRIX
# =============================================================================

def build_q_matrix(
    X
):


    Q = pd.DataFrame({

        "record_id":
            X[
                "record_id"
            ].values
    })


    transform_rows = []


    for indicator in WQI_INDICATORS:


        values = (

            X[
                indicator
            ]

            .to_numpy(
                dtype=float
            )
        )


        if indicator == "pH":


            q = score_pH(
                values
            )


            transform = (
                "pH_bidirectional"
            )


        elif indicator in (
            RADIOACTIVITY_LIMITS
        ):


            limit = (
                RADIOACTIVITY_LIMITS[
                    indicator
                ]
            )


            q = score_single_limit(
                values,
                limit
            )


            transform = (
                "single_limit_exponential"
            )


        else:


            thresholds = (
                GW_THRESHOLDS[
                    indicator
                ]
            )


            q = (
                score_graded_upper_limit(
                    values,
                    thresholds
                )
            )


            transform = (
                "graded_upper_limit"
            )


        feature = (
            FEATURE_PREFIX
            +
            indicator
        )


        Q[
            feature
        ] = q


        transform_rows.append({

            "indicator":
                indicator,

            "feature":
                feature,

            "transformation":
                transform
        })


    return (
        Q,
        pd.DataFrame(
            transform_rows
        )
    )


# =============================================================================
# 18. BUILD DEVELOPMENT / 2025 Q
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "BUILD GW q-SCORES"
)

print(
    "=" * 80
)


Q_dev, transformations = (
    build_q_matrix(
        X_dev
    )
)


Q_2025, _ = (
    build_q_matrix(
        X_2025
    )
)


Q_FEATURES = [

    FEATURE_PREFIX
    +
    indicator

    for indicator in WQI_INDICATORS
]


if (
    Q_dev[
        Q_FEATURES
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN in development Q matrix."
    )


if (
    Q_2025[
        Q_FEATURES
    ]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "NaN in 2025 Q matrix."
    )


# =============================================================================
# 19. REFERENCE WQI
# =============================================================================

def calculate_reference_wqi(
    Q
):


    q_values = (

        Q[
            Q_FEATURES
        ]

        .to_numpy(
            dtype=float
        )
    )


    d = (

        100.0

        -
        q_values
    )


    squared_distance = (
        d ** 2
    )


    D = np.sqrt(

        squared_distance.mean(
            axis=1
        )
    )


    WQI = (

        100.0

        -
        D
    )


    WQI = np.clip(
        WQI,
        0.0,
        100.0
    )


    return (
        WQI,
        d,
        squared_distance
    )


WQI_dev_values, D_dev_matrix, SQ_dev = (
    calculate_reference_wqi(
        Q_dev
    )
)


WQI_2025_values, D_2025_matrix, SQ_2025 = (
    calculate_reference_wqi(
        Q_2025
    )
)


# =============================================================================
# 20. WQI TABLES WITH METADATA
# =============================================================================

def build_wqi_output(
    metadata,
    X,
    WQI_values
):


    out = (

        metadata

        .merge(
            X[
                [
                    "record_id"
                ]
            ],
            on="record_id",
            how="inner",
            validate="one_to_one"
        )

        .copy()
    )


    out[
        "WQI"
    ] = (
        WQI_values
    )


    return out


WQI_dev = build_wqi_output(
    dev_metadata,
    X_dev,
    WQI_dev_values
)


WQI_2025 = build_wqi_output(
    test_metadata,
    X_2025,
    WQI_2025_values
)


# =============================================================================
# 21. DISTANCE / CONTRIBUTION TABLES
#
# contribution numerator:
#     (100 - q)^2
#
# normalized contribution:
#     indicator squared-distance /
#     total squared-distance in sample
# =============================================================================

D_dev = pd.DataFrame({

    "record_id":
        Q_dev[
            "record_id"
        ]
})


D_2025 = pd.DataFrame({

    "record_id":
        Q_2025[
            "record_id"
        ]
})


SQDEV_dev = pd.DataFrame({

    "record_id":
        Q_dev[
            "record_id"
        ]
})


SQDEV_2025 = pd.DataFrame({

    "record_id":
        Q_2025[
            "record_id"
        ]
})


for j, indicator in enumerate(
    WQI_INDICATORS
):


    D_dev[
        "d_" + indicator
    ] = (
        D_dev_matrix[
            :,
            j
        ]
    )


    D_2025[
        "d_" + indicator
    ] = (
        D_2025_matrix[
            :,
            j
        ]
    )


    SQDEV_dev[
        "sq_" + indicator
    ] = (
        SQ_dev[
            :,
            j
        ]
    )


    SQDEV_2025[
        "sq_" + indicator
    ] = (
        SQ_2025[
            :,
            j
        ]
    )


# =============================================================================
# Normalized within-sample contributions
# =============================================================================

def normalized_contribution_table(
    record_ids,
    squared_matrix
):


    total = (
        squared_matrix.sum(
            axis=1
        )
    )


    contribution = np.divide(

        squared_matrix,

        total[
            :,
            None
        ],

        out=np.zeros_like(
            squared_matrix,
            dtype=float
        ),

        where=(
            total[
                :,
                None
            ]
            >
            0
        )
    )


    out = pd.DataFrame({

        "record_id":
            record_ids
    })


    for j, indicator in enumerate(
        WQI_INDICATORS
    ):


        out[
            "contrib_" + indicator
        ] = (

            contribution[
                :,
                j
            ]
        )


    return out


CONTRIB_dev = (
    normalized_contribution_table(

        Q_dev[
            "record_id"
        ].values,

        SQ_dev
    )
)


CONTRIB_2025 = (
    normalized_contribution_table(

        Q_2025[
            "record_id"
        ].values,

        SQ_2025
    )
)


# =============================================================================
# 22. SUMMARY STATISTICS
# =============================================================================

def wqi_summary(
    values,
    dataset
):


    values = pd.Series(
        values
    )


    return {

        "dataset":
            dataset,

        "N":
            len(
                values
            ),

        "mean":
            values.mean(),

        "sd":
            values.std(
                ddof=1
            ),

        "min":
            values.min(),

        "q25":
            values.quantile(
                0.25
            ),

        "median":
            values.median(),

        "q75":
            values.quantile(
                0.75
            ),

        "max":
            values.max()
    }


WQI_summary = pd.DataFrame(
    [

        wqi_summary(
            WQI_dev_values,
            "Development_2021_2024"
        ),

        wqi_summary(
            WQI_2025_values,
            "Independent_2025"
        )
    ]
)


DEV_MEAN = float(
    np.mean(
        WQI_dev_values
    )
)


TEST_MEAN = float(
    np.mean(
        WQI_2025_values
    )
)


DEV_SD = float(
    np.std(
        WQI_dev_values,
        ddof=1
    )
)


MEAN_SHIFT = (
    TEST_MEAN
    -
    DEV_MEAN
)


STANDARDIZED_SHIFT = (

    MEAN_SHIFT
    /
    DEV_SD

    if DEV_SD > 0

    else np.nan
)


shift_summary = pd.DataFrame(
    [
        {
            "dev_mean":
                DEV_MEAN,

            "test2025_mean":
                TEST_MEAN,

            "mean_shift_2025_minus_dev":
                MEAN_SHIFT,

            "development_SD":
                DEV_SD,

            "standardized_shift":
                STANDARDIZED_SHIFT
        }
    ]
)


# =============================================================================
# 23. q DISTRIBUTION DIAGNOSTICS
# =============================================================================

q_diagnostic_rows = []


for indicator in WQI_INDICATORS:


    feature = (
        FEATURE_PREFIX
        +
        indicator
    )


    for dataset_name, qdf in [

        (
            "Development_2021_2024",
            Q_dev
        ),

        (
            "Independent_2025",
            Q_2025
        )
    ]:


        values = (
            qdf[
                feature
            ]
        )


        q_diagnostic_rows.append({

            "dataset":
                dataset_name,

            "indicator":
                indicator,

            "mean_q":
                values.mean(),

            "sd_q":
                values.std(
                    ddof=1
                ),

            "min_q":
                values.min(),

            "median_q":
                values.median(),

            "max_q":
                values.max(),

            "q100_N":
                int(
                    np.isclose(
                        values,
                        100.0
                    ).sum()
                ),

            "q100_pct":
                100
                * np.isclose(
                    values,
                    100.0
                ).mean(),

            "q_below60_pct":
                100
                * (
                    values
                    <
                    60.0
                ).mean(),

            "q_below40_pct":
                100
                * (
                    values
                    <
                    40.0
                ).mean()
        })


q_diagnostics = pd.DataFrame(
    q_diagnostic_rows
)


# =============================================================================
# 24. MEAN CONTRIBUTIONS
# =============================================================================

contribution_rows = []


for dataset_name, contribution_df in [

    (
        "Development_2021_2024",
        CONTRIB_dev
    ),

    (
        "Independent_2025",
        CONTRIB_2025
    )
]:


    for indicator in WQI_INDICATORS:


        col = (
            "contrib_"
            +
            indicator
        )


        contribution_rows.append({

            "dataset":
                dataset_name,

            "indicator":
                indicator,

            "mean_contribution":
                contribution_df[
                    col
                ].mean(),

            "mean_contribution_pct":
                100
                * contribution_df[
                    col
                ].mean(),

            "median_contribution_pct":
                100
                * contribution_df[
                    col
                ].median(),

            "top1_frequency_pct":
                np.nan
        })


contribution_summary = pd.DataFrame(
    contribution_rows
)


# =============================================================================
# Top-1 contribution frequency
# =============================================================================

for dataset_name, contribution_df in [

    (
        "Development_2021_2024",
        CONTRIB_dev
    ),

    (
        "Independent_2025",
        CONTRIB_2025
    )
]:


    contribution_cols = [

        "contrib_"
        +
        indicator

        for indicator in WQI_INDICATORS
    ]


    top1 = (

        contribution_df[
            contribution_cols
        ]

        .idxmax(
            axis=1
        )

        .str.replace(
            "contrib_",
            "",
            regex=False
        )
    )


    frequencies = (

        top1

        .value_counts(
            normalize=True
        )

        *
        100
    )


    for indicator in WQI_INDICATORS:


        mask = (

            (
                contribution_summary[
                    "dataset"
                ]
                ==
                dataset_name
            )

            &

            (
                contribution_summary[
                    "indicator"
                ]
                ==
                indicator
            )
        )


        contribution_summary.loc[
            mask,
            "top1_frequency_pct"
        ] = (

            frequencies.get(
                indicator,
                0.0
            )
        )


# =============================================================================
# 25. WQI PARAMETER TABLE
# =============================================================================

parameter_rows = []


for indicator in WQI_INDICATORS:


    if indicator == "pH":


        parameter_rows.append({

            "indicator":
                indicator,

            "type":
                "pH_bidirectional",

            "parameters":
                (
                    "q=100 for 6.5-8.5; "
                    "q=40 at pH 5.5 and 9.0; "
                    "q=0 at pH 4.5 and 10.0"
                )
        })


    elif indicator in RADIOACTIVITY_LIMITS:


        S = (
            RADIOACTIVITY_LIMITS[
                indicator
            ]
        )


        parameter_rows.append({

            "indicator":
                indicator,

            "type":
                "single_limit_exponential",

            "parameters":
                (
                    f"S={S}; "
                    f"q(S)=60; "
                    f"alpha={SINGLE_LIMIT_ALPHA:.12f}"
                )
        })


    else:


        t = (
            GW_THRESHOLDS[
                indicator
            ]
        )


        anchors_x, anchors_q = (
            make_collapsed_anchors(
                t
            )
        )


        anchor_text = (
            "; ".join(

                [
                    f"{x:g}->{q:g}"

                    for x, q in zip(
                        anchors_x,
                        anchors_q
                    )
                ]
            )
        )


        parameter_rows.append({

            "indicator":
                indicator,

            "type":
                "graded_upper_limit",

            "parameters":
                (
                    f"raw I-IV={t}; "
                    f"collapsed anchors={anchor_text}; "
                    f"q=0 at {2*t[-1]:g}"
                )
        })


parameter_table = pd.DataFrame(
    parameter_rows
)


# =============================================================================
# 26. METHODS CONFIG
# =============================================================================

methods_config = pd.DataFrame(
    [

        {
            "item":
                "Water-source type",

            "value":
                "Groundwater"
        },

        {
            "item":
                "Standard",

            "value":
                "GB/T 14848-2017"
        },

        {
            "item":
                "Development",

            "value":
                "2021-2024"
        },

        {
            "item":
                "Independent test",

            "value":
                "2025"
        },

        {
            "item":
                "Information-eligible N",

            "value":
                len(
                    ELIGIBLE_INDICATORS
                )
        },

        {
            "item":
                "Primary WQI N",

            "value":
                N_WQI
        },

        {
            "item":
                "Excluded qualitative indicators",

            "value":
                "嗅和味 | 肉眼可见物"
        },

        {
            "item":
                "ND handling",

            "value":
                (
                    "LOD/2 inherited from "
                    "frozen Stage-1 parser"
                )
        },

        {
            "item":
                "Missing-value imputation",

            "value":
                (
                    "Indicator median fitted on "
                    "2021-2024 development only; "
                    "frozen for 2025"
                )
        },

        {
            "item":
                "Ordinary q transformation",

            "value":
                (
                    "Piecewise linear using "
                    "GB/T 14848-2017 I-IV limits"
                )
        },

        {
            "item":
                "Duplicate threshold rule",

            "value":
                (
                    "Duplicate standard limits "
                    "collapsed to lowest associated q"
                )
        },

        {
            "item":
                "Class q anchors",

            "value":
                "I=100, II=80, III=60, IV=40"
        },

        {
            "item":
                "Beyond class IV",

            "value":
                (
                    "Linear decrease from q=40 "
                    "at IV threshold to q=0 "
                    "at 2x IV threshold"
                )
        },

        {
            "item":
                "pH",

            "value":
                (
                    "q=100 within 6.5-8.5; "
                    "q=40 at 5.5/9.0; "
                    "q=0 at 4.5/10.0"
                )
        },

        {
            "item":
                "Radioactivity",

            "value":
                (
                    "Single-limit exponential; "
                    "q(S)=60 at class-III "
                    "guidance value"
                )
        },

        {
            "item":
                "Weighting",

            "value":
                (
                    f"Equal weights, "
                    f"1/{N_WQI}"
                )
        },

        {
            "item":
                "WQI formula",

            "value":
                (
                    "WQI = 100 - "
                    "sqrt(mean((100-q_j)^2))"
                )
        },

        {
            "item":
                "2025 selection role",

            "value":
                (
                    "None; independent temporal "
                    "evaluation only"
                )
        }
    ]
)


# =============================================================================
# 27. WRITE OUTPUT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE GW PRIMARY REFERENCE WQI"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    WQI_dev.to_excel(
        writer,
        sheet_name="WQI_dev",
        index=False
    )


    WQI_2025.to_excel(
        writer,
        sheet_name="WQI_2025",
        index=False
    )


    X_dev.to_excel(
        writer,
        sheet_name="X_dev",
        index=False
    )


    X_2025.to_excel(
        writer,
        sheet_name="X_2025",
        index=False
    )


    Q_dev.to_excel(
        writer,
        sheet_name="Q_dev",
        index=False
    )


    Q_2025.to_excel(
        writer,
        sheet_name="Q_2025",
        index=False
    )


    D_dev.to_excel(
        writer,
        sheet_name="D_dev",
        index=False
    )


    D_2025.to_excel(
        writer,
        sheet_name="D_2025",
        index=False
    )


    SQDEV_dev.to_excel(
        writer,
        sheet_name="SquaredDistance_dev",
        index=False
    )


    SQDEV_2025.to_excel(
        writer,
        sheet_name="SquaredDistance_2025",
        index=False
    )


    CONTRIB_dev.to_excel(
        writer,
        sheet_name="Contributions_dev",
        index=False
    )


    CONTRIB_2025.to_excel(
        writer,
        sheet_name="Contributions_2025",
        index=False
    )


    WQI_summary.to_excel(
        writer,
        sheet_name="WQI_summary",
        index=False
    )


    shift_summary.to_excel(
        writer,
        sheet_name="Temporal_shift",
        index=False
    )


    q_diagnostics.to_excel(
        writer,
        sheet_name="Q_diagnostics",
        index=False
    )


    contribution_summary.to_excel(
        writer,
        sheet_name="Contribution_summary",
        index=False
    )


    imputation_table.to_excel(
        writer,
        sheet_name="Imputation_parameters",
        index=False
    )


    standard_table.to_excel(
        writer,
        sheet_name="GB14848_thresholds",
        index=False
    )


    parameter_table.to_excel(
        writer,
        sheet_name="WQI_parameters",
        index=False
    )


    transformations.to_excel(
        writer,
        sheet_name="Transformations",
        index=False
    )


    methods_config.to_excel(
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
    "GW REFERENCE WQI COMPLETED"
)

print(
    "=" * 80
)


print(
    f"\nPrimary GW WQI indicators = "
    f"{N_WQI}"
)


print(
    "\nDevelopment WQI:"
)


print(
    f"N      = "
    f"{len(WQI_dev_values)}"
)


print(
    f"Mean   = "
    f"{np.mean(WQI_dev_values):.6f}"
)


print(
    f"SD     = "
    f"{np.std(WQI_dev_values, ddof=1):.6f}"
)


print(
    f"Min    = "
    f"{np.min(WQI_dev_values):.6f}"
)


print(
    f"Median = "
    f"{np.median(WQI_dev_values):.6f}"
)


print(
    f"Max    = "
    f"{np.max(WQI_dev_values):.6f}"
)


print(
    "\nIndependent 2025 WQI:"
)


print(
    f"N      = "
    f"{len(WQI_2025_values)}"
)


print(
    f"Mean   = "
    f"{np.mean(WQI_2025_values):.6f}"
)


print(
    f"SD     = "
    f"{np.std(WQI_2025_values, ddof=1):.6f}"
)


print(
    f"Min    = "
    f"{np.min(WQI_2025_values):.6f}"
)


print(
    f"Median = "
    f"{np.median(WQI_2025_values):.6f}"
)


print(
    f"Max    = "
    f"{np.max(WQI_2025_values):.6f}"
)


print(
    "\nTemporal shift:"
)


print(
    f"2025 - dev mean = "
    f"{MEAN_SHIFT:.6f}"
)


print(
    f"Standardized shift = "
    f"{STANDARDIZED_SHIFT:.6f}"
)


print(
    "\nImputation:"
)


print(
    f"Development cells = "
    f"{TOTAL_DEV_IMPUTED}"
)


print(
    f"2025 cells = "
    f"{TOTAL_2025_IMPUTED}"
)


print(
    "\nTop development WQI contributions:"
)


print(

    contribution_summary.loc[
        contribution_summary[
            "dataset"
        ]
        .eq(
            "Development_2021_2024"
        )
    ]

    .sort_values(
        "mean_contribution_pct",
        ascending=False
    )

    [
        [
            "indicator",
            "mean_contribution_pct",
            "top1_frequency_pct"
        ]
    ]

    .head(
        15
    )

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
