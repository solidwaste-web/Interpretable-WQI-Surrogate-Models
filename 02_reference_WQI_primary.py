# -*- coding: utf-8 -*-

"""
02_SW_reference_WQI.py
============================================================

Primary Surface-Water Reference WQI

Study design
------------
Raw official SW monitoring data
    ↓
Development / independent test separation
    Development = 2021–2024
    Test        = 2025
    ↓
Read information-eligible indicators
    from SW_01_indicator_eligibility.xlsx
    ↓
Regulatory applicability
    - TN remains information-eligible
    - TN excluded from Primary cross-type SW-WQI
    ↓
ND preprocessing
    Primary: LOD / 2
    ↓
True missing values
    median fitted ONLY on 2021–2024 development data
    same medians applied to 2025
    ↓
Regulatory-standardized sub-indices q_ij ∈ [0,100]
    - pH: symmetric Gaussian
    - DO: class-based piecewise
    - Table 1 pollutants: class-based piecewise
    - Table 2/3 pollutants: single-limit exponential
    ↓
Equal-weight quadratic aggregation

    d_ij = 100 - q_ij

    D_i = sqrt(mean(d_ij^2))

    WQI_i = 100 - D_i

Important
---------
2025 is NEVER used to:
- select indicators
- fit missing-value medians
- define transformations
- determine WQI structure

2025 is transform/evaluate only.
"""


from pathlib import Path
import re
import datetime as dt
import json

import numpy as np
import pandas as pd

from openpyxl.utils.datetime import to_excel


# ============================================================
# 0. PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "surface_water_raw.xlsx"
)

ELIGIBILITY_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "SW_01_indicator_eligibility.xlsx"
)

OUTPUT_DIR = (
    BASE_DIR
    / "SW_WQI_outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "SW_02_reference_WQI_primary.xlsx"
)


# ============================================================
# 1. STUDY DESIGN
# ============================================================

DEV_YEARS = [
    2021,
    2022,
    2023,
    2024
]

TEST_YEARS = [
    2025
]


# Primary ND replacement
ND_METHOD = "LOD/2"


# ============================================================
# 2. PRIMARY REGULATORY APPLICABILITY
# ============================================================

# Information-eligible does NOT automatically mean
# Primary-WQI eligible.
#
# TN is information-eligible but GB3838 class limits
# are specified for lakes/reservoirs.
#
# Therefore TN is excluded from the Primary
# cross-type SW Reference WQI.

PRIMARY_EXCLUSIONS = {

    "总氮":
        "Information-eligible, but GB3838 class thresholds "
        "for TN apply to lakes/reservoirs; excluded from "
        "primary cross-type SW-WQI."
}


# ============================================================
# 3. GB3838 TABLE 1 CLASS THRESHOLDS
#
# Scores:
# Class I   -> 100
# Class II  -> 80
# Class III -> 60
# Class IV  -> 40
# Class V   -> 20
#
# For duplicate regulatory thresholds, the highest score at
# that threshold is retained so that the transformation
# remains continuous and monotonic.
# ============================================================

CLASS_SCORES = np.array(
    [100, 80, 60, 40, 20],
    dtype=float
)


TABLE1_COST_THRESHOLDS = {

    # I, II, III, IV, V

    "高锰酸盐指数":
        [2, 4, 6, 10, 15],

    # COD is currently information-ineligible because
    # Missing > 30%, but retained here for completeness.
    "化学需氧量":
        [15, 15, 20, 30, 40],

    "五日生化需氧量":
        [3, 3, 4, 6, 10],

    "氨氮":
        [0.15, 0.5, 1.0, 1.5, 2.0],

    # TP handled separately according to water type

    "铜":
        [0.01, 1.0, 1.0, 1.0, 1.0],

    "锌":
        [0.05, 1.0, 1.0, 2.0, 2.0],

    "氟化物":
        [1.0, 1.0, 1.0, 1.5, 1.5],

    "硒":
        [0.01, 0.01, 0.01, 0.02, 0.02],

    "砷":
        [0.05, 0.05, 0.05, 0.10, 0.10],

    "汞":
        [
            0.00005,
            0.00005,
            0.0001,
            0.001,
            0.001
        ],

    "镉":
        [
            0.001,
            0.005,
            0.005,
            0.005,
            0.01
        ],

    "六价铬":
        [
            0.01,
            0.05,
            0.05,
            0.05,
            0.10
        ],

    "铅":
        [
            0.01,
            0.01,
            0.05,
            0.05,
            0.10
        ],

    "氰化物":
        [
            0.005,
            0.05,
            0.20,
            0.20,
            0.20
        ],

    "挥发酚":
        [
            0.002,
            0.002,
            0.005,
            0.01,
            0.10
        ],

    "石油类":
        [
            0.05,
            0.05,
            0.05,
            0.50,
            1.0
        ],

    "阴离子表面活性剂":
        [
            0.20,
            0.20,
            0.20,
            0.30,
            0.30
        ],

    "硫化物":
        [
            0.05,
            0.10,
            0.20,
            0.50,
            1.0
        ],

    "粪大肠菌群":
        [
            200,
            2000,
            10000,
            20000,
            40000
        ]
}


TP_THRESHOLDS = {

    "river":
        [
            0.02,
            0.10,
            0.20,
            0.30,
            0.40
        ],

    "lake":
        [
            0.01,
            0.025,
            0.05,
            0.10,
            0.20
        ]
}


# ============================================================
# 4. TABLE 2 / TABLE 3 SINGLE LIMITS
#
# These indicators do not have complete Class I–V gradients.
#
# q = 100 exp(-alpha * x/S)
#
# alpha = -ln(0.6)
#
# Therefore:
#
# x = 0   -> q = 100
# x = S   -> q = 60
# x = 2S  -> q = 36
# x = 3S  -> q = 21.6
#
# This gives the regulatory limit the same q=60 semantic
# anchor as the Class III reference level.
# ============================================================

SINGLE_LIMITS = {

    # Table 2
    "硫酸盐": 250,
    "氯化物": 250,
    "硝酸盐": 10,
    "铁": 0.3,
    "锰": 0.1,

    # Table 3
    "甲醛": 0.9,

    "邻苯二甲酸二丁酯":
        0.003,

    "邻苯二甲酸二（2-乙基己基）酯":
        0.008,

    "钼": 0.07,
    "钴": 1.0,
    "铍": 0.002,
    "硼": 0.5,
    "锑": 0.005,
    "镍": 0.02,
    "钡": 0.7,
    "钒": 0.05,
    "铊": 0.0001
}


SINGLE_LIMIT_ALPHA = (
    -np.log(0.60)
)


# ============================================================
# 5. pH PARAMETERS
#
# Symmetric around pH 7.5.
#
# q(7.5) = 100
# q(6.0) = 60
# q(9.0) = 60
# ============================================================

PH_CENTER = 7.5

PH_BOUNDARY_SCORE = 60.0

PH_K = (
    -np.log(
        PH_BOUNDARY_SCORE
        / 100
    )
    / (1.5 ** 2)
)


# ============================================================
# 6. RAW-VALUE PARSER
# ============================================================

MISSING_STRINGS = {

    "",
    "-",
    "--",

    "na",
    "n/a",
    "nan",
    "none",
    "null",

    "-1",
    "-1.0"
}


def excel_datetime_to_number(x):

    if isinstance(
        x,
        (
            dt.datetime,
            dt.date,
            dt.time,
            pd.Timestamp
        )
    ):

        try:

            return float(
                to_excel(x)
            )

        except Exception:

            return None

    return None


def parse_time_string(s):

    m = re.fullmatch(
        r"(\d{1,2}):"
        r"(\d{2}):"
        r"(\d{2}(?:\.\d+)?)",
        s
    )

    if m is None:

        return None

    hour = float(
        m.group(1)
    )

    minute = float(
        m.group(2)
    )

    second = float(
        m.group(3)
    )

    total_seconds = (
        hour * 3600
        + minute * 60
        + second
    )

    return (
        total_seconds
        / 86400
    )


def parse_1900_date_string(s):

    if not re.match(
        r"^1900-\d{1,2}-\d{1,2}",
        s
    ):

        return None

    try:

        timestamp = (
            pd.Timestamp(s)
        )

        return float(
            to_excel(
                timestamp
                .to_pydatetime()
            )
        )

    except Exception:

        return None


def parse_water_value(x):

    """
    Returns
    -------
    detected_value
    is_nd
    lod
    is_gt
    status
    """

    if pd.isna(x):

        return (
            np.nan,
            False,
            np.nan,
            False,
            "missing"
        )


    excel_value = (
        excel_datetime_to_number(
            x
        )
    )

    if excel_value is not None:

        return (
            excel_value,
            False,
            np.nan,
            False,
            "excel_recovered"
        )


    s = str(x).strip()

    s = (
        s
        .replace("＜", "<")
        .replace("＞", ">")
        .replace("≤", "<=")
        .replace("≥", ">=")
        .replace(" ", "")
    )


    if s.lower() in MISSING_STRINGS:

        return (
            np.nan,
            False,
            np.nan,
            False,
            "missing"
        )


    # Excel time represented as string
    time_value = (
        parse_time_string(s)
    )

    if time_value is not None:

        return (
            time_value,
            False,
            np.nan,
            False,
            "excel_recovered"
        )


    # Excel 1900 date represented as string
    date_value = (
        parse_1900_date_string(s)
    )

    if date_value is not None:

        return (
            date_value,
            False,
            np.nan,
            False,
            "excel_recovered"
        )


    # ND: 0.001L
    m = re.fullmatch(
        r"([-+]?"
        r"(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?)"
        r"[Ll]",
        s
    )

    if m:

        lod = float(
            m.group(1)
        )

        return (
            np.nan,
            True,
            lod,
            False,
            "nd"
        )


    # ND: <0.001 / <=0.001
    m = re.fullmatch(
        r"(?:<|<=)"
        r"([-+]?"
        r"(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?)",
        s
    )

    if m:

        lod = float(
            m.group(1)
        )

        return (
            np.nan,
            True,
            lod,
            False,
            "nd"
        )


    # Right-censored >24000
    m = re.fullmatch(
        r"(?:>|>=)"
        r"([-+]?"
        r"(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?)",
        s
    )

    if m:

        lower_bound = float(
            m.group(1)
        )

        return (
            lower_bound,
            False,
            np.nan,
            True,
            "gt"
        )


    # ordinary numeric value
    try:

        value = float(s)

        if value == -1:

            return (
                np.nan,
                False,
                np.nan,
                False,
                "missing"
            )

        return (
            value,
            False,
            np.nan,
            False,
            "detected"
        )

    except Exception:

        return (
            np.nan,
            False,
            np.nan,
            False,
            "unparsed"
        )


def parse_parameter(series):

    parsed = series.apply(
        parse_water_value
    )

    return pd.DataFrame(
        parsed.tolist(),
        index=series.index,
        columns=[
            "detected_value",
            "is_nd",
            "lod",
            "is_gt",
            "status"
        ]
    )


def get_analysis_value(
    parsed,
    nd_method="LOD/2"
):

    values = (
        parsed[
            "detected_value"
        ].copy()
    )

    nd_mask = (
        parsed[
            "is_nd"
        ]
    )


    if nd_method == "LOD/2":

        values.loc[
            nd_mask
        ] = (
            parsed.loc[
                nd_mask,
                "lod"
            ]
            / 2
        )


    elif nd_method == "LOD/sqrt2":

        values.loc[
            nd_mask
        ] = (
            parsed.loc[
                nd_mask,
                "lod"
            ]
            / np.sqrt(2)
        )


    else:

        raise ValueError(
            f"Unknown ND method: "
            f"{nd_method}"
        )


    return values


# ============================================================
# 7. SUB-INDEX FUNCTIONS
# ============================================================

def clip_score(q):

    return np.clip(
        np.asarray(
            q,
            dtype=float
        ),
        0,
        100
    )


# ------------------------------------------------------------
# pH
# ------------------------------------------------------------

def ph_index(x):

    x = np.asarray(
        x,
        dtype=float
    )

    q = (
        100
        * np.exp(
            -PH_K
            * (
                x
                - PH_CENTER
            ) ** 2
        )
    )

    return clip_score(q)


# ------------------------------------------------------------
# DO
# ------------------------------------------------------------

def do_index(x):

    """
    GB3838 class-based interpolation

    DO:
        7.5 -> 100
        6.0 -> 80
        5.0 -> 60
        3.0 -> 40
        2.0 -> 20
        0.0 -> 0

    Higher is better.
    """

    x = np.asarray(
        x,
        dtype=float
    )

    q = np.zeros_like(
        x,
        dtype=float
    )


    q = np.where(
        x >= 7.5,
        100,
        q
    )


    q = np.where(
        (x >= 6)
        & (x < 7.5),

        80
        + 20
        * (
            x - 6
        )
        / (
            7.5 - 6
        ),

        q
    )


    q = np.where(
        (x >= 5)
        & (x < 6),

        60
        + 20
        * (
            x - 5
        ),

        q
    )


    q = np.where(
        (x >= 3)
        & (x < 5),

        40
        + 20
        * (
            x - 3
        )
        / 2,

        q
    )


    q = np.where(
        (x >= 2)
        & (x < 3),

        20
        + 20
        * (
            x - 2
        ),

        q
    )


    q = np.where(
        x < 2,

        10 * x,

        q
    )


    return clip_score(q)


# ------------------------------------------------------------
# Table 1 cost-type transformation
# ------------------------------------------------------------

def collapse_duplicate_thresholds(
    thresholds,
    scores
):

    """
    Some GB3838 indicators have repeated thresholds across
    classes.

    Example:
        BOD5 = [3, 3, 4, 6, 10]

    At a repeated threshold, retain the highest available
    quality score.

    This creates a monotonic continuous transformation.
    """

    mapping = {}

    for threshold, score in zip(
        thresholds,
        scores
    ):

        threshold = float(
            threshold
        )

        score = float(
            score
        )

        if threshold not in mapping:

            mapping[
                threshold
            ] = score

        else:

            mapping[
                threshold
            ] = max(
                mapping[
                    threshold
                ],
                score
            )


    xs = np.array(
        sorted(
            mapping.keys()
        ),
        dtype=float
    )

    ys = np.array(
        [
            mapping[x]
            for x in xs
        ],
        dtype=float
    )


    return xs, ys


def class_cost_index(
    x,
    thresholds
):

    """
    Lower concentration = better.

    Uses GB3838 I-V class thresholds.

    Between distinct regulatory anchors:
        linear interpolation.

    Below first threshold:
        q = 100.

    Above largest threshold:
        smooth linear decline from q(last threshold)
        to q = 0 at 2 × last threshold.

    This avoids abrupt discontinuities for indicators with
    duplicate regulatory thresholds.
    """

    x = np.asarray(
        x,
        dtype=float
    )


    xs, ys = (
        collapse_duplicate_thresholds(
            thresholds,
            CLASS_SCORES
        )
    )


    q = np.full_like(
        x,
        np.nan,
        dtype=float
    )


    # Best region
    q[
        x <= xs[0]
    ] = 100


    # Internal interpolation
    for i in range(
        len(xs) - 1
    ):

        x0 = xs[i]
        x1 = xs[i + 1]

        y0 = ys[i]
        y1 = ys[i + 1]

        mask = (
            (x > x0)
            & (x <= x1)
        )

        q[
            mask
        ] = (
            y0
            + (
                y1 - y0
            )
            * (
                x[mask] - x0
            )
            / (
                x1 - x0
            )
        )


    # Tail beyond largest regulatory threshold
    last_x = xs[-1]
    last_q = ys[-1]

    zero_x = (
        2 * last_x
    )


    mask_tail = (
        (x > last_x)
        & (x < zero_x)
    )


    if zero_x > last_x:

        q[
            mask_tail
        ] = (
            last_q
            * (
                zero_x
                - x[
                    mask_tail
                ]
            )
            / (
                zero_x
                - last_x
            )
        )


    q[
        x >= zero_x
    ] = 0


    return clip_score(q)


# ------------------------------------------------------------
# Single regulatory limit transformation
# ------------------------------------------------------------

def single_limit_index(
    x,
    standard
):

    """
    q = 100 exp(-alpha * x/S)

    alpha = -ln(0.6)

    Therefore:
        q(0) = 100
        q(S) = 60
    """

    x = np.asarray(
        x,
        dtype=float
    )


    q = (
        100
        * np.exp(
            -SINGLE_LIMIT_ALPHA
            * x
            / float(
                standard
            )
        )
    )


    return clip_score(q)


# ============================================================
# 8. WATER TYPE CLASSIFICATION
# ============================================================

def classify_water_type(x):

    s = str(x).strip()


    if "河流" in s:

        return "river"


    if any(
        term in s
        for term in [
            "湖库",
            "湖泊",
            "水库"
        ]
    ):

        return "lake"


    return "unknown"


# ============================================================
# 9. CALCULATE ONE PARAMETER SUB-INDEX
# ============================================================

def calculate_subindex(
    parameter,
    values,
    water_type=None
):

    values = np.asarray(
        values,
        dtype=float
    )


    # pH
    if parameter == "pH值":

        return ph_index(
            values
        )


    # DO
    if parameter == "溶解氧":

        return do_index(
            values
        )


    # TP
    if parameter == "总磷":

        if water_type is None:

            raise ValueError(
                "Water type required for TP."
            )


        water_type = pd.Series(
            water_type
        ).reset_index(
            drop=True
        )


        values_series = pd.Series(
            values
        )


        q = np.full(
            len(values),
            np.nan,
            dtype=float
        )


        type_class = (
            water_type
            .apply(
                classify_water_type
            )
        )


        river_mask = (
            type_class
            .eq(
                "river"
            )
            .to_numpy()
        )


        lake_mask = (
            type_class
            .eq(
                "lake"
            )
            .to_numpy()
        )


        unknown_mask = (
            type_class
            .eq(
                "unknown"
            )
            .to_numpy()
        )


        if unknown_mask.any():

            bad_types = (
                water_type[
                    unknown_mask
                ]
                .unique()
                .tolist()
            )

            raise ValueError(
                "Unknown water-source type "
                f"for TP: {bad_types}"
            )


        q[
            river_mask
        ] = class_cost_index(
            values_series[
                river_mask
            ].to_numpy(),
            TP_THRESHOLDS[
                "river"
            ]
        )


        q[
            lake_mask
        ] = class_cost_index(
            values_series[
                lake_mask
            ].to_numpy(),
            TP_THRESHOLDS[
                "lake"
            ]
        )


        return clip_score(q)


    # Table 1 cost-type
    if parameter in TABLE1_COST_THRESHOLDS:

        return class_cost_index(
            values,
            TABLE1_COST_THRESHOLDS[
                parameter
            ]
        )


    # Table 2 / 3
    if parameter in SINGLE_LIMITS:

        return single_limit_index(
            values,
            SINGLE_LIMITS[
                parameter
            ]
        )


    raise KeyError(
        "No sub-index transformation "
        f"configured for: {parameter}"
    )


# ============================================================
# 10. READ RAW DATA
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "READ RAW SURFACE-WATER DATA"
)

print(
    "=" * 78
)


df = pd.read_excel(
    INPUT_FILE,
    dtype=object
)


df.columns = [
    str(c).strip()
    for c in df.columns
]


df["年份"] = pd.to_numeric(
    df["年份"],
    errors="coerce"
)


# Original source row information
df["source_index"] = (
    df.index
)

df["excel_row"] = (
    df.index
    + 2
)

df["record_id"] = [
    f"SW_{i:06d}"
    for i in range(
        1,
        len(df) + 1
    )
]


print(
    f"Raw N = {len(df)}"
)


# ============================================================
# 11. TEMPORAL SPLIT
# ============================================================

dev = df[
    df["年份"].isin(
        DEV_YEARS
    )
].copy()


test = df[
    df["年份"].isin(
        TEST_YEARS
    )
].copy()


assert len(dev) == 1700
assert len(test) == 503


assert set(
    dev["年份"]
).isdisjoint(
    set(
        test["年份"]
    )
)


print(
    "\nDevelopment:",
    len(dev)
)

print(
    "Independent test:",
    len(test)
)


# ============================================================
# 12. READ INFORMATION-ELIGIBLE PARAMETERS
# ============================================================

eligibility = pd.read_excel(
    ELIGIBILITY_FILE,
    sheet_name="All_parameters"
)


def to_bool(x):

    if isinstance(
        x,
        bool
    ):

        return x

    return (
        str(x)
        .strip()
        .lower()
        in {
            "true",
            "1",
            "yes"
        }
    )


eligibility[
    "eligible_primary"
] = (
    eligibility[
        "eligible_primary"
    ]
    .apply(
        to_bool
    )
)


information_eligible = (
    eligibility.loc[
        eligibility[
            "eligible_primary"
        ],
        "parameter"
    ]
    .tolist()
)


print(
    "\n"
    + "=" * 78
)

print(
    "INFORMATION-ELIGIBLE SET"
)

print(
    "=" * 78
)


print(
    f"N = {len(information_eligible)}"
)


for x in information_eligible:

    print(
        x
    )


# ============================================================
# 13. DEFINE PRIMARY SW-WQI PARAMETERS
# ============================================================

primary_parameters = [

    p
    for p in information_eligible

    if p not in PRIMARY_EXCLUSIONS
]


print(
    "\n"
    + "=" * 78
)

print(
    "PRIMARY SW-WQI PARAMETERS"
)

print(
    "=" * 78
)


print(
    f"Information-eligible: "
    f"{len(information_eligible)}"
)

print(
    f"Primary SW-WQI: "
    f"{len(primary_parameters)}"
)


for p in primary_parameters:

    print(
        p
    )


print(
    "\nExcluded only for regulatory applicability:"
)

for p, reason in PRIMARY_EXCLUSIONS.items():

    if p in information_eligible:

        print(
            f"{p}: {reason}"
        )


# ============================================================
# 14. VERIFY ALL PRIMARY PARAMETERS HAVE TRANSFORMATIONS
# ============================================================

def transformation_name(
    parameter
):

    if parameter == "pH值":

        return "pH_symmetric_gaussian"

    if parameter == "溶解氧":

        return "DO_class_piecewise"

    if parameter == "总磷":

        return "TP_water_type_class_piecewise"

    if parameter in TABLE1_COST_THRESHOLDS:

        return "GB3838_class_piecewise"

    if parameter in SINGLE_LIMITS:

        return "single_limit_exponential"

    return "UNDEFINED"


undefined = [

    p
    for p in primary_parameters

    if transformation_name(
        p
    ) == "UNDEFINED"
]


if undefined:

    raise ValueError(
        "No transformation configured for: "
        + ", ".join(
            undefined
        )
    )


# ============================================================
# 15. PARSE DATA MATRICES
# ============================================================

def build_analysis_matrix(
    raw_df,
    parameters,
    nd_method
):

    X = pd.DataFrame(
        index=raw_df.index
    )

    ND = pd.DataFrame(
        index=raw_df.index
    )

    LOD = pd.DataFrame(
        index=raw_df.index
    )

    GT = pd.DataFrame(
        index=raw_df.index
    )

    STATUS = pd.DataFrame(
        index=raw_df.index
    )


    parser_qc = []


    for parameter in parameters:

        parsed = parse_parameter(
            raw_df[
                parameter
            ]
        )


        values = get_analysis_value(
            parsed,
            nd_method=nd_method
        )


        X[
            parameter
        ] = values


        ND[
            parameter
        ] = (
            parsed[
                "is_nd"
            ]
        )


        LOD[
            parameter
        ] = (
            parsed[
                "lod"
            ]
        )


        GT[
            parameter
        ] = (
            parsed[
                "is_gt"
            ]
        )


        STATUS[
            parameter
        ] = (
            parsed[
                "status"
            ]
        )


        parser_qc.append({

            "parameter":
                parameter,

            "N":
                len(parsed),

            "N_detected":
                parsed[
                    "status"
                ]
                .eq(
                    "detected"
                )
                .sum(),

            "N_excel_recovered":
                parsed[
                    "status"
                ]
                .eq(
                    "excel_recovered"
                )
                .sum(),

            "N_ND":
                parsed[
                    "status"
                ]
                .eq(
                    "nd"
                )
                .sum(),

            "N_GT":
                parsed[
                    "status"
                ]
                .eq(
                    "gt"
                )
                .sum(),

            "N_missing":
                parsed[
                    "status"
                ]
                .eq(
                    "missing"
                )
                .sum(),

            "N_unparsed":
                parsed[
                    "status"
                ]
                .eq(
                    "unparsed"
                )
                .sum()
        })


    return (
        X,
        ND,
        LOD,
        GT,
        STATUS,
        pd.DataFrame(
            parser_qc
        )
    )


(
    X_dev_raw,
    ND_dev,
    LOD_dev,
    GT_dev,
    STATUS_dev,
    parser_dev_qc

) = build_analysis_matrix(

    dev,
    primary_parameters,
    ND_METHOD
)


(
    X_test_raw,
    ND_test,
    LOD_test,
    GT_test,
    STATUS_test,
    parser_test_qc

) = build_analysis_matrix(

    test,
    primary_parameters,
    ND_METHOD
)


# ============================================================
# 16. STRICT PARSER QC
# ============================================================

if (
    parser_dev_qc[
        "N_unparsed"
    ].sum()
    > 0
):

    raise ValueError(
        "Development data still contain "
        "unparsed values."
    )


if (
    parser_test_qc[
        "N_unparsed"
    ].sum()
    > 0
):

    raise ValueError(
        "2025 test data contain "
        "unparsed values."
    )


# ============================================================
# 17. CHECK NEGATIVE VALUES
# ============================================================

negative_dev = (
    X_dev_raw
    .lt(0)
    .sum()
    .sum()
)


negative_test = (
    X_test_raw
    .lt(0)
    .sum()
    .sum()
)


if negative_dev > 0:

    raise ValueError(
        f"Development contains "
        f"{negative_dev} negative "
        f"analysis values."
    )


if negative_test > 0:

    raise ValueError(
        f"Test contains "
        f"{negative_test} negative "
        f"analysis values."
    )


# ============================================================
# 18. DEVELOPMENT-ONLY MEDIAN IMPUTATION
# ============================================================

development_medians = (
    X_dev_raw
    .median(
        axis=0,
        skipna=True
    )
)


if (
    development_medians
    .isna()
    .any()
):

    bad = (
        development_medians[
            development_medians
            .isna()
        ]
        .index
        .tolist()
    )

    raise ValueError(
        "Unable to fit development "
        f"median for: {bad}"
    )


# Record TRUE missing before imputation
dev_missing_mask = (
    X_dev_raw
    .isna()
)

test_missing_mask = (
    X_test_raw
    .isna()
)


# Apply same DEVELOPMENT medians
X_dev = (
    X_dev_raw
    .fillna(
        development_medians
    )
)


X_test = (
    X_test_raw
    .fillna(
        development_medians
    )
)


assert not (
    X_dev
    .isna()
    .any()
    .any()
)


assert not (
    X_test
    .isna()
    .any()
    .any()
)


# ============================================================
# 19. RECORD-LEVEL PREPROCESSING QC
# ============================================================

dev_record_qc = pd.DataFrame(
    index=dev.index
)

test_record_qc = pd.DataFrame(
    index=test.index
)


dev_record_qc[
    "n_ND"
] = (
    ND_dev
    .sum(
        axis=1
    )
)


test_record_qc[
    "n_ND"
] = (
    ND_test
    .sum(
        axis=1
    )
)


dev_record_qc[
    "n_GT"
] = (
    GT_dev
    .sum(
        axis=1
    )
)


test_record_qc[
    "n_GT"
] = (
    GT_test
    .sum(
        axis=1
    )
)


dev_record_qc[
    "n_missing_imputed"
] = (
    dev_missing_mask
    .sum(
        axis=1
    )
)


test_record_qc[
    "n_missing_imputed"
] = (
    test_missing_mask
    .sum(
        axis=1
    )
)


p = len(
    primary_parameters
)


dev_record_qc[
    "missing_imputed_fraction"
] = (
    dev_record_qc[
        "n_missing_imputed"
    ]
    / p
)


test_record_qc[
    "missing_imputed_fraction"
] = (
    test_record_qc[
        "n_missing_imputed"
    ]
    / p
)


dev_record_qc[
    "ND_fraction"
] = (
    dev_record_qc[
        "n_ND"
    ]
    / p
)


test_record_qc[
    "ND_fraction"
] = (
    test_record_qc[
        "n_ND"
    ]
    / p
)


# ============================================================
# 20. CALCULATE Q MATRICES
# ============================================================

def build_q_matrix(
    X,
    metadata,
    parameters
):

    Q = pd.DataFrame(
        index=X.index
    )


    for parameter in parameters:

        q = calculate_subindex(

            parameter=parameter,

            values=X[
                parameter
            ].to_numpy(),

            water_type=metadata[
                "水源地类型"
            ].to_numpy()
        )


        Q[
            parameter
        ] = q


    return Q


Q_dev = build_q_matrix(
    X_dev,
    dev,
    primary_parameters
)


Q_test = build_q_matrix(
    X_test,
    test,
    primary_parameters
)


# ============================================================
# 21. Q MATRIX QC
# ============================================================

for name, Q in [

    (
        "Development",
        Q_dev
    ),

    (
        "Test",
        Q_test
    )

]:

    if (
        Q
        .isna()
        .any()
        .any()
    ):

        raise ValueError(
            f"{name} Q matrix "
            f"contains missing values."
        )


    if (
        Q
        .lt(0)
        .any()
        .any()
        or
        Q
        .gt(100)
        .any()
        .any()
    ):

        raise ValueError(
            f"{name} Q matrix "
            f"contains values outside "
            f"[0,100]."
        )


# ============================================================
# 22. EQUAL-WEIGHT QUADRATIC WQI
# ============================================================

def calculate_wqi(
    Q
):

    deviation = (
        100
        - Q
    )


    squared_deviation = (
        deviation ** 2
    )


    # Equal weight:
    # each indicator weight = 1 / p
    weighted_squared = (
        squared_deviation
        / Q.shape[1]
    )


    D_squared = (
        weighted_squared
        .sum(
            axis=1
        )
    )


    D = np.sqrt(
        D_squared
    )


    WQI = (
        100
        - D
    )


    # Fractional contribution to total squared deviation
    contribution_fraction = (
        squared_deviation
        .div(
            squared_deviation
            .sum(
                axis=1
            )
            .replace(
                0,
                np.nan
            ),
            axis=0
        )
        .fillna(0)
    )


    return {

        "deviation":
            deviation,

        "squared_deviation":
            squared_deviation,

        "weighted_squared":
            weighted_squared,

        "contribution_fraction":
            contribution_fraction,

        "D":
            D,

        "WQI":
            WQI
    }


wqi_dev_obj = (
    calculate_wqi(
        Q_dev
    )
)


wqi_test_obj = (
    calculate_wqi(
        Q_test
    )
)


# ============================================================
# 23. BUILD MAIN RECORD-LEVEL OUTPUT
# ============================================================

META_COLUMNS = [

    "record_id",
    "source_index",
    "excel_row",

    "序号",
    "行政区",
    "区县",
    "水系",
    "水源地名称",

    "经度",
    "纬度",

    "水源地类型",
    "年份",
    "水质类别",
    "取水量",
    "采样时间",
    "水期"
]


META_COLUMNS = [

    c
    for c in META_COLUMNS

    if c in df.columns
]


def build_record_output(
    metadata,
    record_qc,
    wqi_obj
):

    out = (
        metadata[
            META_COLUMNS
        ]
        .copy()
    )


    out[
        "N_WQI_parameters"
    ] = p


    out[
        "ND_method"
    ] = ND_METHOD


    out[
        "n_ND"
    ] = (
        record_qc[
            "n_ND"
        ]
    )


    out[
        "ND_fraction"
    ] = (
        record_qc[
            "ND_fraction"
        ]
    )


    out[
        "n_GT"
    ] = (
        record_qc[
            "n_GT"
        ]
    )


    out[
        "n_missing_imputed"
    ] = (
        record_qc[
            "n_missing_imputed"
        ]
    )


    out[
        "missing_imputed_fraction"
    ] = (
        record_qc[
            "missing_imputed_fraction"
        ]
    )


    out[
        "D_quadratic"
    ] = (
        wqi_obj[
            "D"
        ]
    )


    out[
        "WQI"
    ] = (
        wqi_obj[
            "WQI"
        ]
    )


    return out


result_dev = build_record_output(
    dev,
    dev_record_qc,
    wqi_dev_obj
)


result_test = build_record_output(
    test,
    test_record_qc,
    wqi_test_obj
)


# ============================================================
# 24. PARAMETER-LEVEL QC
# ============================================================

def build_parameter_qc(
    parameters
):

    rows = []


    for parameter in parameters:

        if parameter == "总磷":

            standard_description = (
                "River: "
                + str(
                    TP_THRESHOLDS[
                        "river"
                    ]
                )
                + " | Lake/reservoir: "
                + str(
                    TP_THRESHOLDS[
                        "lake"
                    ]
                )
            )


        elif parameter in TABLE1_COST_THRESHOLDS:

            standard_description = str(
                TABLE1_COST_THRESHOLDS[
                    parameter
                ]
            )


        elif parameter in SINGLE_LIMITS:

            standard_description = (
                f"Single limit = "
                f"{SINGLE_LIMITS[parameter]}"
            )


        elif parameter == "溶解氧":

            standard_description = (
                "7.5, 6, 5, 3, 2"
            )


        elif parameter == "pH值":

            standard_description = (
                "Symmetric around 7.5; "
                "q(6)=q(9)=60"
            )


        else:

            standard_description = ""


        rows.append({

            "parameter":
                parameter,

            "transformation":
                transformation_name(
                    parameter
                ),

            "standard":
                standard_description,

            "development_median":
                development_medians[
                    parameter
                ],

            "dev_N_ND":
                ND_dev[
                    parameter
                ].sum(),

            "test_N_ND":
                ND_test[
                    parameter
                ].sum(),

            "dev_N_missing_imputed":
                dev_missing_mask[
                    parameter
                ].sum(),

            "test_N_missing_imputed":
                test_missing_mask[
                    parameter
                ].sum(),

            "dev_x_min":
                X_dev[
                    parameter
                ].min(),

            "dev_x_median":
                X_dev[
                    parameter
                ].median(),

            "dev_x_max":
                X_dev[
                    parameter
                ].max(),

            "dev_q_min":
                Q_dev[
                    parameter
                ].min(),

            "dev_q_median":
                Q_dev[
                    parameter
                ].median(),

            "dev_q_mean":
                Q_dev[
                    parameter
                ].mean(),

            "dev_q_max":
                Q_dev[
                    parameter
                ].max(),

            "dev_q_zero_N":
                (
                    Q_dev[
                        parameter
                    ]
                    <= 1e-12
                ).sum(),

            "dev_q_100_N":
                (
                    Q_dev[
                        parameter
                    ]
                    >= 100 - 1e-12
                ).sum(),

            "test_q_min":
                Q_test[
                    parameter
                ].min(),

            "test_q_median":
                Q_test[
                    parameter
                ].median(),

            "test_q_mean":
                Q_test[
                    parameter
                ].mean(),

            "test_q_max":
                Q_test[
                    parameter
                ].max()
        })


    return pd.DataFrame(
        rows
    )


parameter_qc = (
    build_parameter_qc(
        primary_parameters
    )
)


# ============================================================
# 25. WQI SUMMARY BY DATASET / YEAR / WATER TYPE
# ============================================================

all_results = pd.concat(
    [

        result_dev.assign(
            dataset="Development"
        ),

        result_test.assign(
            dataset="Independent_test"
        )
    ],
    ignore_index=True
)


def summarize_wqi_group(g):

    x = (
        g[
            "WQI"
        ]
        .astype(float)
    )


    return pd.Series({

        "N":
            len(x),

        "mean":
            x.mean(),

        "sd":
            x.std(),

        "median":
            x.median(),

        "Q1":
            x.quantile(
                0.25
            ),

        "Q3":
            x.quantile(
                0.75
            ),

        "min":
            x.min(),

        "max":
            x.max()
    })


summary_year = (

    all_results

    .groupby(
        [
            "dataset",
            "年份"
        ],
        dropna=False
    )

    .apply(
        summarize_wqi_group,
        include_groups=False
    )

    .reset_index()
)


summary_water_type = (

    all_results

    .groupby(
        [
            "dataset",
            "水源地类型"
        ],
        dropna=False
    )

    .apply(
        summarize_wqi_group,
        include_groups=False
    )

    .reset_index()
)


summary_year_water_type = (

    all_results

    .groupby(
        [
            "dataset",
            "年份",
            "水源地类型"
        ],
        dropna=False
    )

    .apply(
        summarize_wqi_group,
        include_groups=False
    )

    .reset_index()
)


# ============================================================
# 26. CONTRIBUTION TABLES
# ============================================================

def rename_matrix(
    matrix,
    prefix
):

    out = (
        matrix
        .copy()
    )


    out.columns = [

        f"{prefix}_{c}"

        for c in out.columns
    ]


    return out


X_dev_out = (
    X_dev.copy()
)

X_test_out = (
    X_test.copy()
)


Q_dev_out = rename_matrix(
    Q_dev,
    "q"
)

Q_test_out = rename_matrix(
    Q_test,
    "q"
)


D_dev_out = rename_matrix(
    wqi_dev_obj[
        "deviation"
    ],
    "d"
)

D_test_out = rename_matrix(
    wqi_test_obj[
        "deviation"
    ],
    "d"
)


WS_dev_out = rename_matrix(
    wqi_dev_obj[
        "weighted_squared"
    ],
    "sq_contrib"
)

WS_test_out = rename_matrix(
    wqi_test_obj[
        "weighted_squared"
    ],
    "sq_contrib"
)


CF_dev_out = rename_matrix(
    wqi_dev_obj[
        "contribution_fraction"
    ]
    * 100,
    "contrib_pct"
)

CF_test_out = rename_matrix(
    wqi_test_obj[
        "contribution_fraction"
    ]
    * 100,
    "contrib_pct"
)


# Attach record IDs
for table, metadata in [

    (
        X_dev_out,
        dev
    ),

    (
        Q_dev_out,
        dev
    ),

    (
        D_dev_out,
        dev
    ),

    (
        WS_dev_out,
        dev
    ),

    (
        CF_dev_out,
        dev
    ),

    (
        X_test_out,
        test
    ),

    (
        Q_test_out,
        test
    ),

    (
        D_test_out,
        test
    ),

    (
        WS_test_out,
        test
    ),

    (
        CF_test_out,
        test
    )
]:

    table.insert(
        0,
        "record_id",
        metadata[
            "record_id"
        ]
    )


# ============================================================
# 27. DEVELOPMENT MEDIAN TABLE
# ============================================================

median_table = pd.DataFrame({

    "parameter":
        development_medians
        .index,

    "development_median":
        development_medians
        .values,

    "fitted_using":
        "2021-2024 only",

    "applied_to_2025":
        True
})


# ============================================================
# 28. PRIMARY PARAMETER TABLE
# ============================================================

primary_parameter_table = pd.DataFrame({

    "parameter":
        primary_parameters
})


primary_parameter_table[
    "transformation"
] = (

    primary_parameter_table[
        "parameter"
    ]

    .apply(
        transformation_name
    )
)


primary_parameter_table[
    "equal_weight"
] = (
    1
    / len(
        primary_parameters
    )
)


# ============================================================
# 29. REGULATORY EXCLUSION TABLE
# ============================================================

regulatory_exclusion_table = pd.DataFrame([

    {

        "parameter":
            p,

        "information_eligible":
            p in information_eligible,

        "primary_WQI":
            False,

        "reason":
            reason
    }

    for p, reason
    in PRIMARY_EXCLUSIONS.items()

    if p in information_eligible
])


# ============================================================
# 30. CONFIGURATION / METHODS TABLE
# ============================================================

config_table = pd.DataFrame(
    [

        {
            "item":
                "Development years",

            "value":
                "2021-2024"
        },

        {
            "item":
                "Independent temporal test",

            "value":
                "2025"
        },

        {
            "item":
                "Information-eligible N",

            "value":
                len(
                    information_eligible
                )
        },

        {
            "item":
                "Primary SW-WQI N",

            "value":
                len(
                    primary_parameters
                )
        },

        {
            "item":
                "Primary regulatory exclusion",

            "value":
                "TN"
        },

        {
            "item":
                "ND replacement",

            "value":
                ND_METHOD
        },

        {
            "item":
                "True missing imputation",

            "value":
                "Development median"
        },

        {
            "item":
                "pH transformation",

            "value":
                (
                    "Symmetric Gaussian; "
                    "center=7.5; "
                    "q(6)=q(9)=60"
                )
        },

        {
            "item":
                "DO transformation",

            "value":
                (
                    "GB3838 class-based "
                    "piecewise linear"
                )
        },

        {
            "item":
                "Table 1 pollutant transformation",

            "value":
                (
                    "GB3838 class-based "
                    "piecewise linear"
                )
        },

        {
            "item":
                "Table 2/3 transformation",

            "value":
                (
                    "Single-limit exponential; "
                    "q(S)=60"
                )
        },

        {
            "item":
                "Aggregation",

            "value":
                (
                    "Equal-weight quadratic "
                    "deviation"
                )
        },

        {
            "item":
                "WQI formula",

            "value":
                (
                    "WQI = 100 - "
                    "sqrt(mean((100-q)^2))"
                )
        }
    ]
)


# ============================================================
# 31. FINAL GLOBAL QC
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "FINAL QC"
)

print(
    "=" * 78
)


print(
    "Primary WQI indicators:",
    len(
        primary_parameters
    )
)


print(
    "Equal weight:",
    1
    / len(
        primary_parameters
    )
)


print(
    "\nDevelopment WQI:"
)

print(
    result_dev[
        "WQI"
    ]
    .describe()
)


print(
    "\n2025 WQI:"
)

print(
    result_test[
        "WQI"
    ]
    .describe()
)


print(
    "\nDevelopment missing imputations:",
    dev_record_qc[
        "n_missing_imputed"
    ].sum()
)


print(
    "2025 missing imputations:",
    test_record_qc[
        "n_missing_imputed"
    ].sum()
)


print(
    "\nDevelopment ND replacements:",
    dev_record_qc[
        "n_ND"
    ].sum()
)


print(
    "2025 ND replacements:",
    test_record_qc[
        "n_ND"
    ].sum()
)


# ------------------------------------------------------------
# WQI range
# ------------------------------------------------------------

if not (
    result_dev[
        "WQI"
    ]
    .between(
        0,
        100
    )
    .all()
):

    raise ValueError(
        "Development WQI outside [0,100]."
    )


if not (
    result_test[
        "WQI"
    ]
    .between(
        0,
        100
    )
    .all()
):

    raise ValueError(
        "Test WQI outside [0,100]."
    )


# ============================================================
# 32. SAVE EXCEL WORKBOOK
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "WRITE OUTPUT WORKBOOK"
)

print(
    "=" * 78
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    # ----------------------------------------
    # Main WQI results
    # ----------------------------------------

    result_dev.to_excel(
        writer,
        sheet_name="WQI_dev",
        index=False
    )


    result_test.to_excel(
        writer,
        sheet_name="WQI_2025",
        index=False
    )


    # ----------------------------------------
    # Processed concentrations
    # ----------------------------------------

    X_dev_out.to_excel(
        writer,
        sheet_name="X_dev",
        index=False
    )


    X_test_out.to_excel(
        writer,
        sheet_name="X_2025",
        index=False
    )


    # ----------------------------------------
    # q matrices
    # ----------------------------------------

    Q_dev_out.to_excel(
        writer,
        sheet_name="Q_dev",
        index=False
    )


    Q_test_out.to_excel(
        writer,
        sheet_name="Q_2025",
        index=False
    )


    # ----------------------------------------
    # Deviations
    # ----------------------------------------

    D_dev_out.to_excel(
        writer,
        sheet_name="Deviation_dev",
        index=False
    )


    D_test_out.to_excel(
        writer,
        sheet_name="Deviation_2025",
        index=False
    )


    # ----------------------------------------
    # Equal-weight squared contributions
    # ----------------------------------------

    WS_dev_out.to_excel(
        writer,
        sheet_name="SqContribution_dev",
        index=False
    )


    WS_test_out.to_excel(
        writer,
        sheet_name="SqContribution_2025",
        index=False
    )


    # ----------------------------------------
    # Percentage contribution to total D^2
    # ----------------------------------------

    CF_dev_out.to_excel(
        writer,
        sheet_name="ContributionPct_dev",
        index=False
    )


    CF_test_out.to_excel(
        writer,
        sheet_name="ContributionPct_2025",
        index=False
    )


    # ----------------------------------------
    # QC / configuration
    # ----------------------------------------

    parameter_qc.to_excel(
        writer,
        sheet_name="Parameter_QC",
        index=False
    )


    median_table.to_excel(
        writer,
        sheet_name="Dev_medians",
        index=False
    )


    primary_parameter_table.to_excel(
        writer,
        sheet_name="Primary_parameters",
        index=False
    )


    regulatory_exclusion_table.to_excel(
        writer,
        sheet_name="Regulatory_exclusions",
        index=False
    )


    parser_dev_qc.to_excel(
        writer,
        sheet_name="Parser_QC_dev",
        index=False
    )


    parser_test_qc.to_excel(
        writer,
        sheet_name="Parser_QC_2025",
        index=False
    )


    # ----------------------------------------
    # Summary statistics
    # ----------------------------------------

    summary_year.to_excel(
        writer,
        sheet_name="Summary_year",
        index=False
    )


    summary_water_type.to_excel(
        writer,
        sheet_name="Summary_water_type",
        index=False
    )


    summary_year_water_type.to_excel(
        writer,
        sheet_name="Summary_year_type",
        index=False
    )


    config_table.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# ============================================================
# 33. SAVE SIMPLE CSV OUTPUTS
# ============================================================

result_dev.to_csv(
    OUTPUT_DIR
    / "SW_02_WQI_dev.csv",
    index=False,
    encoding="utf-8-sig"
)


result_test.to_csv(
    OUTPUT_DIR
    / "SW_02_WQI_2025.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 34. DONE
# ============================================================

print(
    "\nReference WQI calculation completed."
)

print(
    "\nMain output:"
)

print(
    OUTPUT_FILE
)

print(
    "\nDevelopment CSV:"
)

print(
    OUTPUT_DIR
    / "SW_02_WQI_dev.csv"
)

print(
    "\n2025 CSV:"
)

print(
    OUTPUT_DIR
    / "SW_02_WQI_2025.csv"
)
