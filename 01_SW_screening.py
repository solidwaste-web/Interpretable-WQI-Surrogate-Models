# -*- coding: utf-8 -*-

"""
SW information-eligibility screening
====================================

Purpose
-------
1. Read official surface-water monitoring data.
2. Strictly separate:
       Development = 2021-2024
       Independent temporal test = 2025
3. Recover numeric values accidentally stored/formatted by Excel
   as time/date.
4. Parse:
       - ordinary detected values
       - ND values such as 0.001L
       - ND values such as <0.001
       - right-censored values such as >24000
       - missing values such as -1
5. Screen indicators using DEVELOPMENT DATA ONLY:
       Missing > 30%   -> exclude
       ND >= 95%       -> exclude
       Near-zero variance -> exclude
6. Save:
       - eligibility table
       - eligible parameter list
       - unparsed-value audit
       - Excel-recovered-value audit
       - development/test sample summary


Important
---------
2025 is NEVER used to determine indicator eligibility.
"""


from pathlib import Path
import re
import datetime as dt

import numpy as np
import pandas as pd

from openpyxl.utils.datetime import to_excel


# ============================================================
# 0. Configuration
# ============================================================

INPUT_FILE = Path(
    Path(__file__).resolve().parent / "data" / "raw" / "surface_water_raw.xlsx"
)

OUTPUT_DIR = Path(
    Path(__file__).resolve().parent / "SW_WQI_outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# Temporal design
# ------------------------------------------------------------

DEV_YEARS = [
    2021,
    2022,
    2023,
    2024
]

TEST_YEARS = [
    2025
]


# ------------------------------------------------------------
# Primary eligibility thresholds
# ------------------------------------------------------------

MISSING_THRESHOLD = 0.30

ND_THRESHOLD = 0.95


# ------------------------------------------------------------
# Primary ND replacement used ONLY for NZV evaluation
# and later primary analysis.
#
# Eligibility ND proportion itself does NOT depend on
# replacement method.
# ------------------------------------------------------------

PRIMARY_ND_METHOD = "LOD/2"


# ============================================================
# 1. Missing-value strings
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


# ============================================================
# 2. Regulatory grouping
# ============================================================

BASIC_PARAMETERS = {

    "pH值",
    "溶解氧",
    "高锰酸盐指数",
    "化学需氧量",
    "五日生化需氧量",
    "氨氮",
    "总磷",
    "总氮",

    "铜",
    "锌",
    "氟化物",
    "硒",
    "砷",
    "汞",
    "镉",
    "六价铬",
    "铅",

    "氰化物",
    "挥发酚",
    "石油类",
    "阴离子表面活性剂",
    "硫化物",

    "粪大肠菌群"
}


SUPPLEMENTARY_PARAMETERS = {

    "硫酸盐",
    "氯化物",
    "硝酸盐",
    "铁",
    "锰"
}


def regulatory_group(parameter):

    if parameter in BASIC_PARAMETERS:
        return "Basic"

    if parameter in SUPPLEMENTARY_PARAMETERS:
        return "Supplementary"

    return "Specific"


# ============================================================
# 3. Excel date/time recovery
# ============================================================

def excel_datetime_to_number(x):
    """
    Recover an underlying Excel numeric value when pandas /
    openpyxl reads a numeric concentration as date/time because
    the Excel cell has an incorrect date/time format.

    Examples
    --------
    00:01:26.400000
        -> 0.001

    00:14:24
        -> 0.01

    1900-01-17 14:24:00
        -> approximately 17.6

    Returns
    -------
    float or None
    """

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
    """
    Convert a string such as:

        00:01:26.400000

    back to its Excel numeric fraction of one day.

    86.4 seconds / 86400 = 0.001
    """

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
        / 86400.0
    )


def parse_1900_date_string(s):
    """
    Recover Excel numeric serial from strings such as:

        1900-01-17 14:24:00

    Returns
    -------
    float or None
    """

    if not re.match(
        r"^1900-\d{1,2}-\d{1,2}",
        s
    ):
        return None

    try:

        timestamp = pd.Timestamp(s)

        return float(
            to_excel(
                timestamp.to_pydatetime()
            )
        )

    except Exception:

        return None


# ============================================================
# 4. Main single-value parser
# ============================================================

def parse_water_value(x):
    """
    Parse one raw monitoring value.

    Returns
    -------
    detected_value : float
        Numerical concentration for detected / recovered / > values.
        For ND values this is NaN before replacement.

    is_nd : bool
        True when the value is left-censored / non-detect.

    lod : float
        Record-specific limit of detection/reporting limit.

    is_gt : bool
        True when value is right-censored, e.g. >24000.

    status : str
        One of:
            detected
            nd
            gt
            missing
            excel_recovered
            unparsed
    """

    # --------------------------------------------------------
    # A. True missing
    # --------------------------------------------------------

    if pd.isna(x):

        return (
            np.nan,
            False,
            np.nan,
            False,
            "missing"
        )


    # --------------------------------------------------------
    # B. Excel date/time object
    # --------------------------------------------------------

    excel_value = (
        excel_datetime_to_number(x)
    )

    if excel_value is not None:

        return (
            excel_value,
            False,
            np.nan,
            False,
            "excel_recovered"
        )


    # --------------------------------------------------------
    # C. Convert to cleaned string
    # --------------------------------------------------------

    s = str(x).strip()

    s = (
        s
        .replace("＜", "<")
        .replace("＞", ">")
        .replace("≤", "<=")
        .replace("≥", ">=")
        .replace(" ", "")
    )


    # --------------------------------------------------------
    # D. Missing string
    # --------------------------------------------------------

    if s.lower() in MISSING_STRINGS:

        return (
            np.nan,
            False,
            np.nan,
            False,
            "missing"
        )


    # --------------------------------------------------------
    # E. Excel time represented as a string
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # F. Excel 1900 date represented as a string
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # G. ND format:
    #
    # 0.001L
    # 0.00004L
    #
    # The number preceding L is interpreted as the
    # record-specific LOD/reporting limit.
    # --------------------------------------------------------

    m = re.fullmatch(
        r"([-+]?"
        r"(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?)"
        r"[Ll]",
        s
    )

    if m is not None:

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


    # --------------------------------------------------------
    # H. ND format:
    #
    # <0.001
    # <=0.001
    # --------------------------------------------------------

    m = re.fullmatch(
        r"(?:<|<=)"
        r"([-+]?"
        r"(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?)",
        s
    )

    if m is not None:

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


    # --------------------------------------------------------
    # I. Right-censored / above measurement range:
    #
    # >24000
    # >=24000
    #
    # Use the reported lower bound as the analysis value.
    # This is particularly suitable when later sub-index
    # transformation already truncates severe exceedance at q=0.
    # --------------------------------------------------------

    m = re.fullmatch(
        r"(?:>|>=)"
        r"([-+]?"
        r"(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?)",
        s
    )

    if m is not None:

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


    # --------------------------------------------------------
    # J. Ordinary detected numeric value
    # --------------------------------------------------------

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


# ============================================================
# 5. Parse complete parameter
# ============================================================

def parse_parameter(series):

    parsed = series.apply(
        parse_water_value
    )

    result = pd.DataFrame(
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

    return result


# ============================================================
# 6. ND replacement
# ============================================================

def get_analysis_value(
    parsed,
    nd_method="LOD/2"
):
    """
    Convert parsed results to numerical analysis values.

    ND replacement:
        Primary:
            LOD / 2

        Sensitivity:
            LOD / sqrt(2)
    """

    values = (
        parsed[
            "detected_value"
        ].copy()
    )

    nd_mask = (
        parsed["is_nd"]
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
            f"Unknown ND replacement method: "
            f"{nd_method}"
        )

    return values


# ============================================================
# 7. Near-zero variance
# ============================================================

def detect_nzv(values):
    """
    Operational near-zero variance rule.

    NZV = True if:

    A. only one unique non-missing value

    OR

    B. both:
       percent unique <= 10%
       frequency ratio >= 19

    Frequency ratio:
       frequency of most common value
       --------------------------------
       frequency of second-most common value

    This is evaluated on DEVELOPMENT DATA ONLY,
    after primary ND replacement (LOD/2).

    Returns
    -------
    nzv
    frequency_ratio
    percent_unique
    n_unique
    """

    x = (
        pd.Series(values)
        .dropna()
    )

    n = len(x)


    if n == 0:

        return (
            True,
            np.nan,
            np.nan,
            0
        )


    counts = (
        x.value_counts(
            dropna=False
        )
    )

    n_unique = len(
        counts
    )

    percent_unique = (
        100
        * n_unique
        / n
    )


    if n_unique <= 1:

        return (
            True,
            np.inf,
            percent_unique,
            n_unique
        )


    frequency_ratio = (
        counts.iloc[0]
        / counts.iloc[1]
    )


    nzv = (

        (percent_unique <= 10)

        and

        (frequency_ratio >= 19)
    )


    return (
        nzv,
        frequency_ratio,
        percent_unique,
        n_unique
    )


# ============================================================
# 8. Read raw dataset
# ============================================================

print(
    "\n"
    + "=" * 72
)

print(
    "READ RAW SURFACE-WATER DATA"
)

print(
    "=" * 72
)


df = pd.read_excel(
    INPUT_FILE,
    dtype=object
)


# Clean column names
df.columns = [

    str(c).strip()

    for c in df.columns
]


print(
    f"Input file: {INPUT_FILE}"
)

print(
    f"Raw rows: {len(df)}"
)

print(
    f"Raw columns: {len(df.columns)}"
)


# ============================================================
# 9. Validate required metadata columns
# ============================================================

REQUIRED_COLUMNS = [

    "年份",
    "水源地名称",
    "水源地类型",
    "采样时间",
    "pH值",
    "铊"
]


missing_required = [

    col

    for col in REQUIRED_COLUMNS

    if col not in df.columns
]


if missing_required:

    raise KeyError(
        "Required columns missing: "
        + ", ".join(
            missing_required
        )
    )


# ============================================================
# 10. Normalize year
# ============================================================

df["年份"] = pd.to_numeric(
    df["年份"],
    errors="coerce"
)


# ============================================================
# 11. Strict temporal separation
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


if len(dev) == 0:

    raise ValueError(
        "No development records found."
    )


if len(test) == 0:

    raise ValueError(
        "No 2025 independent test records found."
    )


assert set(
    dev["年份"]
    .dropna()
    .astype(int)
).isdisjoint(
    set(
        test["年份"]
        .dropna()
        .astype(int)
    )
)


print(
    "\n"
    + "=" * 72
)

print(
    "TEMPORAL SPLIT"
)

print(
    "=" * 72
)


print(
    f"Development: {len(dev)}"
)

print(
    dev[
        "年份"
    ]
    .value_counts()
    .sort_index()
)


print(
    f"\nIndependent test: {len(test)}"
)

print(
    test[
        "年份"
    ]
    .value_counts()
    .sort_index()
)


# ============================================================
# 12. Water-source-type summary
# ============================================================

print(
    "\n"
    + "=" * 72
)

print(
    "DEVELOPMENT WATER-SOURCE TYPES"
)

print(
    "=" * 72
)


print(
    dev[
        "水源地类型"
    ]
    .value_counts(
        dropna=False
    )
)


# ============================================================
# 13. Define candidate parameters
# ============================================================

# Primary screening universe:
#
# All columns from pH值 through 铊 in the original Excel
# ordering.
#
# Excludes:
#   water temperature
#   transparency
#   chlorophyll-a
#
# Those can be evaluated separately if necessary.


start_idx = (
    df.columns.get_loc(
        "pH值"
    )
)

end_idx = (
    df.columns.get_loc(
        "铊"
    )
)


candidate_parameters = list(
    df.columns[
        start_idx:
        end_idx + 1
    ]
)


print(
    "\n"
    + "=" * 72
)

print(
    "CANDIDATE PARAMETERS"
)

print(
    "=" * 72
)


print(
    f"Number of candidate parameters: "
    f"{len(candidate_parameters)}"
)


# ============================================================
# 14. Screening containers
# ============================================================

screening_results = []

unparsed_records = []

excel_recovered_records = []

right_censored_records = []


# ============================================================
# 15. Development-only eligibility screening
# ============================================================

for parameter in candidate_parameters:

    # --------------------------------------------------------
    # Parse parameter
    # --------------------------------------------------------

    parsed = parse_parameter(
        dev[parameter]
    )


    # --------------------------------------------------------
    # Status counts
    # --------------------------------------------------------

    n_total = len(
        parsed
    )


    n_missing = (
        parsed[
            "status"
        ]
        .eq(
            "missing"
        )
        .sum()
    )


    n_unparsed = (
        parsed[
            "status"
        ]
        .eq(
            "unparsed"
        )
        .sum()
    )


    n_nd = (
        parsed[
            "status"
        ]
        .eq(
            "nd"
        )
        .sum()
    )


    n_gt = (
        parsed[
            "status"
        ]
        .eq(
            "gt"
        )
        .sum()
    )


    n_excel_recovered = (
        parsed[
            "status"
        ]
        .eq(
            "excel_recovered"
        )
        .sum()
    )


    n_plain_detected = (
        parsed[
            "status"
        ]
        .eq(
            "detected"
        )
        .sum()
    )


    # Detected information includes:
    #
    # detected
    # excel-recovered values
    # right-censored lower bounds

    n_detected = (
        n_plain_detected
        + n_excel_recovered
        + n_gt
    )


    # --------------------------------------------------------
    # Missing rate
    #
    # Unparsed values are conservatively treated as missing
    # for eligibility calculation.
    # --------------------------------------------------------

    missing_rate = (
        n_missing
        + n_unparsed
    ) / n_total


    # --------------------------------------------------------
    # ND rate
    #
    # True missing and unparsed values do NOT enter denominator.
    # --------------------------------------------------------

    measurable_n = (
        n_detected
        + n_nd
    )


    if measurable_n > 0:

        nd_rate = (
            n_nd
            / measurable_n
        )

    else:

        nd_rate = np.nan


    # --------------------------------------------------------
    # Analysis value for NZV
    #
    # Primary:
    # ND -> LOD/2
    # --------------------------------------------------------

    analysis_value = (
        get_analysis_value(
            parsed,
            nd_method=PRIMARY_ND_METHOD
        )
    )


    # --------------------------------------------------------
    # NZV
    # --------------------------------------------------------

    (
        nzv,
        frequency_ratio,
        percent_unique,
        n_unique
    ) = detect_nzv(
        analysis_value
    )


    # --------------------------------------------------------
    # Numeric descriptive statistics
    # --------------------------------------------------------

    valid_values = (
        analysis_value
        .dropna()
    )


    if len(valid_values) > 0:

        value_min = (
            valid_values.min()
        )

        value_median = (
            valid_values.median()
        )

        value_max = (
            valid_values.max()
        )

        value_mean = (
            valid_values.mean()
        )

        value_sd = (
            valid_values.std()
        )

    else:

        value_min = np.nan
        value_median = np.nan
        value_max = np.nan
        value_mean = np.nan
        value_sd = np.nan


    # --------------------------------------------------------
    # Eligibility decision
    # --------------------------------------------------------

    reasons = []


    if missing_rate > MISSING_THRESHOLD:

        reasons.append(
            "Missing>30%"
        )


    if pd.isna(
        nd_rate
    ):

        reasons.append(
            "No measurable observations"
        )

    elif nd_rate >= ND_THRESHOLD:

        reasons.append(
            "ND>=95%"
        )


    if nzv:

        reasons.append(
            "Near-zero variance"
        )


    # IMPORTANT:
    #
    # Presence of a small number of unparsed records does NOT
    # automatically exclude the entire indicator.
    #
    # They are counted toward missing_rate instead.


    eligible = (
        len(reasons)
        == 0
    )


    # --------------------------------------------------------
    # Regulatory applicability note
    # --------------------------------------------------------

    regulatory_note = ""


    if parameter == "总磷":

        regulatory_note = (
            "Water-type-specific standard required: "
            "river vs lake/reservoir"
        )


    elif parameter == "总氮":

        regulatory_note = (
            "Information eligibility only; "
            "GB3838 class standard for TN is "
            "specified for lakes/reservoirs. "
            "Primary cross-type SW-WQI applicability "
            "must be decided separately."
        )


    # --------------------------------------------------------
    # Append screening result
    # --------------------------------------------------------

    screening_results.append({

        "parameter":
            parameter,

        "regulatory_group":
            regulatory_group(
                parameter
            ),

        "N_total":
            n_total,

        "N_detected":
            n_detected,

        "N_plain_detected":
            n_plain_detected,

        "N_excel_recovered":
            n_excel_recovered,

        "N_GT":
            n_gt,

        "N_ND":
            n_nd,

        "N_missing":
            n_missing,

        "N_unparsed":
            n_unparsed,

        "N_measurable":
            measurable_n,

        "missing_rate":
            missing_rate,

        "missing_percent":
            missing_rate * 100,

        "ND_rate":
            nd_rate,

        "ND_percent":
            (
                nd_rate * 100
                if pd.notna(nd_rate)
                else np.nan
            ),

        "N_unique_after_LOD2":
            n_unique,

        "percent_unique":
            percent_unique,

        "frequency_ratio":
            frequency_ratio,

        "near_zero_variance":
            nzv,

        "analysis_min":
            value_min,

        "analysis_median":
            value_median,

        "analysis_mean":
            value_mean,

        "analysis_sd":
            value_sd,

        "analysis_max":
            value_max,

        "eligible_primary":
            eligible,

        "exclusion_reason":
            "; ".join(
                reasons
            ),

        "regulatory_note":
            regulatory_note
    })


    # ========================================================
    # Audit unparsed records
    # ========================================================

    if n_unparsed > 0:

        idx_bad = parsed.index[
            parsed[
                "status"
            ]
            .eq(
                "unparsed"
            )
        ]


        for idx in idx_bad:

            unparsed_records.append({

                "row_index":
                    idx,

                "年份":
                    dev.at[
                        idx,
                        "年份"
                    ],

                "水源地名称":
                    dev.at[
                        idx,
                        "水源地名称"
                    ],

                "水源地类型":
                    dev.at[
                        idx,
                        "水源地类型"
                    ],

                "采样时间":
                    dev.at[
                        idx,
                        "采样时间"
                    ],

                "parameter":
                    parameter,

                "raw_value":
                    dev.at[
                        idx,
                        parameter
                    ]
            })


    # ========================================================
    # Audit Excel-recovered records
    # ========================================================

    if n_excel_recovered > 0:

        idx_recovered = parsed.index[
            parsed[
                "status"
            ]
            .eq(
                "excel_recovered"
            )
        ]


        for idx in idx_recovered:

            excel_recovered_records.append({

                "row_index":
                    idx,

                "年份":
                    dev.at[
                        idx,
                        "年份"
                    ],

                "水源地名称":
                    dev.at[
                        idx,
                        "水源地名称"
                    ],

                "水源地类型":
                    dev.at[
                        idx,
                        "水源地类型"
                    ],

                "采样时间":
                    dev.at[
                        idx,
                        "采样时间"
                    ],

                "parameter":
                    parameter,

                "raw_value":
                    dev.at[
                        idx,
                        parameter
                    ],

                "recovered_numeric_value":
                    parsed.at[
                        idx,
                        "detected_value"
                    ]
            })


    # ========================================================
    # Audit > values
    # ========================================================

    if n_gt > 0:

        idx_gt = parsed.index[
            parsed[
                "status"
            ]
            .eq(
                "gt"
            )
        ]


        for idx in idx_gt:

            right_censored_records.append({

                "row_index":
                    idx,

                "年份":
                    dev.at[
                        idx,
                        "年份"
                    ],

                "水源地名称":
                    dev.at[
                        idx,
                        "水源地名称"
                    ],

                "水源地类型":
                    dev.at[
                        idx,
                        "水源地类型"
                    ],

                "采样时间":
                    dev.at[
                        idx,
                        "采样时间"
                    ],

                "parameter":
                    parameter,

                "raw_value":
                    dev.at[
                        idx,
                        parameter
                    ],

                "lower_bound_used":
                    parsed.at[
                        idx,
                        "detected_value"
                    ]
            })


# ============================================================
# 16. Build screening table
# ============================================================

screening = pd.DataFrame(
    screening_results
)


# Sort:
#
# eligible first
# then lower ND rate
# then lower missing rate

screening = screening.sort_values(

    by=[
        "eligible_primary",
        "ND_rate",
        "missing_rate"
    ],

    ascending=[
        False,
        True,
        True
    ],

    na_position="last"

).reset_index(
    drop=True
)


# ============================================================
# 17. Eligible parameter list
# ============================================================

eligible_parameters = (

    screening.loc[
        screening[
            "eligible_primary"
        ],
        "parameter"
    ]
    .tolist()
)


excluded_parameters = (

    screening.loc[
        ~screening[
            "eligible_primary"
        ],
        "parameter"
    ]
    .tolist()
)


# ============================================================
# 18. Console output
# ============================================================

print(
    "\n"
    + "=" * 72
)

print(
    "PRIMARY INFORMATION-ELIGIBLE PARAMETERS"
)

print(
    "=" * 72
)


print(
    f"Eligible: "
    f"{len(eligible_parameters)} "
    f"/ "
    f"{len(candidate_parameters)}"
)


for parameter in eligible_parameters:

    print(
        parameter
    )


print(
    "\n"
    + "=" * 72
)

print(
    "EXCLUDED PARAMETERS"
)

print(
    "=" * 72
)


for _, row in screening.loc[
    ~screening[
        "eligible_primary"
    ]
].iterrows():

    print(
        f"{row['parameter']}: "
        f"{row['exclusion_reason']}"
    )


# ============================================================
# 19. Summary by regulatory group
# ============================================================

eligible_summary = (

    screening.loc[
        screening[
            "eligible_primary"
        ]
    ]
    .groupby(
        "regulatory_group"
    )
    .size()
    .reset_index(
        name="N_eligible"
    )
)


print(
    "\n"
    + "=" * 72
)

print(
    "ELIGIBLE PARAMETERS BY REGULATORY GROUP"
)

print(
    "=" * 72
)


print(
    eligible_summary.to_string(
        index=False
    )
)


# ============================================================
# 20. Development/test summary
# ============================================================

dataset_summary_rows = []


for dataset_name, data in [

    (
        "Development",
        dev
    ),

    (
        "Independent_test",
        test
    )

]:

    for year, group in data.groupby(
        "年份"
    ):

        dataset_summary_rows.append({

            "dataset":
                dataset_name,

            "year":
                int(year),

            "N":
                len(group),

            "N_river":
                (
                    group[
                        "水源地类型"
                    ]
                    .astype(str)
                    .str.contains(
                        "河流",
                        na=False
                    )
                    .sum()
                ),

            "N_lake_reservoir":
                (
                    group[
                        "水源地类型"
                    ]
                    .astype(str)
                    .str.contains(
                        "湖库|湖泊|水库",
                        regex=True,
                        na=False
                    )
                    .sum()
                )
        })


dataset_summary = pd.DataFrame(
    dataset_summary_rows
)


# ============================================================
# 21. Save main Excel workbook
# ============================================================

OUTPUT_MAIN = (
    OUTPUT_DIR
    / "SW_01_indicator_eligibility.xlsx"
)


eligible_table = screening.loc[
    screening[
        "eligible_primary"
    ]
].copy()


excluded_table = screening.loc[
    ~screening[
        "eligible_primary"
    ]
].copy()


with pd.ExcelWriter(
    OUTPUT_MAIN,
    engine="openpyxl"
) as writer:

    screening.to_excel(
        writer,
        sheet_name="All_parameters",
        index=False
    )

    eligible_table.to_excel(
        writer,
        sheet_name="Eligible",
        index=False
    )

    excluded_table.to_excel(
        writer,
        sheet_name="Excluded",
        index=False
    )

    eligible_summary.to_excel(
        writer,
        sheet_name="Eligible_summary",
        index=False
    )

    dataset_summary.to_excel(
        writer,
        sheet_name="Dataset_summary",
        index=False
    )


# ============================================================
# 22. Save eligible parameter list
# ============================================================

OUTPUT_ELIGIBLE = (
    OUTPUT_DIR
    / "SW_01_eligible_parameter_list.xlsx"
)


pd.DataFrame({

    "parameter":
        eligible_parameters

}).to_excel(

    OUTPUT_ELIGIBLE,
    index=False
)


# ============================================================
# 23. Save unparsed-value audit
# ============================================================

OUTPUT_UNPARSED = (
    OUTPUT_DIR
    / "SW_01_unparsed_values.xlsx"
)


if len(
    unparsed_records
) > 0:

    unparsed_df = pd.DataFrame(
        unparsed_records
    )

else:

    unparsed_df = pd.DataFrame(
        columns=[
            "row_index",
            "年份",
            "水源地名称",
            "水源地类型",
            "采样时间",
            "parameter",
            "raw_value"
        ]
    )


unparsed_df.to_excel(
    OUTPUT_UNPARSED,
    index=False
)


# ============================================================
# 24. Save Excel-recovered-value audit
# ============================================================

OUTPUT_RECOVERED = (
    OUTPUT_DIR
    / "SW_01_excel_recovered_values.xlsx"
)


if len(
    excel_recovered_records
) > 0:

    recovered_df = pd.DataFrame(
        excel_recovered_records
    )

else:

    recovered_df = pd.DataFrame(
        columns=[
            "row_index",
            "年份",
            "水源地名称",
            "水源地类型",
            "采样时间",
            "parameter",
            "raw_value",
            "recovered_numeric_value"
        ]
    )


recovered_df.to_excel(
    OUTPUT_RECOVERED,
    index=False
)


# ============================================================
# 25. Save right-censored-value audit
# ============================================================

OUTPUT_GT = (
    OUTPUT_DIR
    / "SW_01_right_censored_values.xlsx"
)


if len(
    right_censored_records
) > 0:

    gt_df = pd.DataFrame(
        right_censored_records
    )

else:

    gt_df = pd.DataFrame(
        columns=[
            "row_index",
            "年份",
            "水源地名称",
            "水源地类型",
            "采样时间",
            "parameter",
            "raw_value",
            "lower_bound_used"
        ]
    )


gt_df.to_excel(
    OUTPUT_GT,
    index=False
)


# ============================================================
# 26. Final QC
# ============================================================

print(
    "\n"
    + "=" * 72
)

print(
    "PARSER QC"
)

print(
    "=" * 72
)


print(
    f"Excel-recovered records: "
    f"{len(excel_recovered_records)}"
)

print(
    f"Right-censored (> value) records: "
    f"{len(right_censored_records)}"
)

print(
    f"Remaining unparsed records: "
    f"{len(unparsed_records)}"
)


if len(
    unparsed_records
) == 0:

    print(
        "OK: all candidate monitoring values "
        "were successfully interpreted."
    )

else:

    print(
        "WARNING: remaining unparsed values exist. "
        "Review SW_01_unparsed_values.xlsx."
    )


# ============================================================
# 27. Output locations
# ============================================================

print(
    "\n"
    + "=" * 72
)

print(
    "OUTPUT FILES"
)

print(
    "=" * 72
)


print(
    OUTPUT_MAIN
)

print(
    OUTPUT_ELIGIBLE
)

print(
    OUTPUT_UNPARSED
)

print(
    OUTPUT_RECOVERED
)

print(
    OUTPUT_GT
)


print(
    "\nEligibility screening completed."
)
