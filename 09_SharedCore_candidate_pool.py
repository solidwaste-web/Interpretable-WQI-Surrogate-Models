# -*- coding: utf-8 -*-

"""
09_SharedCore_candidate_pool.py
===============================================================================

Stage 9
Build a genuine SW-GW Shared Core candidate pool.

NO SHAP/PFI RANKING IS USED HERE.

Candidate construction:

    frozen information-eligible SW universe
        intersection
    frozen information-eligible GW universe

after indicator harmonization, then require:

    1. comparable indicator definition
    2. comparable analytical meaning/method
    3. monitored throughout development years
    4. development missingness <= 30% in BOTH water types
    5. detection rate > 20% in BOTH water types

Development only:
    2021-2024

2025:
    never used for Shared Core candidate eligibility.

Detection rate:
    detected / (detected + ND)

Missing values are excluded from the detection-rate denominator.

IMPORTANT
---------
Shared Core eligibility is a MONITORABILITY criterion.

Failure to enter the Shared Core candidate pool does NOT mean:
    - environmentally unimportant
    - regulatorily unimportant
    - unnecessary for source-specific monitoring
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
import datetime as dt
import re
import warnings
import unicodedata

import numpy as np
import pandas as pd

from openpyxl.utils.datetime import to_excel


warnings.filterwarnings(
    "ignore",
    category=UserWarning
)


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


SW_RAW_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "surface_water_raw.xlsx"
)


GW_RAW_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "groundwater_raw.xlsx"
)


OUTPUT_DIR = (
    BASE_DIR
    / "Shared_core"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "SW_GW_09_Shared_Core_candidate_pool.xlsx"
)


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

DEVELOPMENT_YEARS = [
    2021,
    2022,
    2023,
    2024
]


MAX_MISSING_PCT = 30.0


# Shared Core is deliberately stricter than WQI eligibility.
MIN_DETECTION_RATE = 0.20


# =============================================================================
# 3. FROZEN STAGE-1 INFORMATION-ELIGIBLE UNIVERSES
#
# These are NOT recomputed here.
# Stage 9 consumes the already frozen Stage-1 results.
# =============================================================================

SW_ELIGIBLE = [

    "pH值",
    "总氮",
    "溶解氧",
    "硫酸盐",
    "氟化物",
    "硝酸盐",
    "钡",
    "氯化物",
    "五日生化需氧量",
    "高锰酸盐指数",
    "氨氮",
    "硼",
    "钼",
    "钒",
    "砷",
    "总磷",
    "粪大肠菌群",
    "镍",
    "钴",
    "锑",
    "铜",
    "铁",
    "锰",
    "锌",
    "铅"
]


GW_ELIGIBLE = [

    "色",
    "浑浊度",
    "pH",
    "总硬度(以CaCO3计)",
    "溶解性总固体",
    "硫酸盐",
    "氯化物",
    "铁",
    "锰",
    "铜",
    "锌",
    "铝",
    "挥发性酚类(以苯酚计)",
    "阴离子表面活性剂",
    "耗氧量(以CODMn法.以O2计)",
    "氨氮(以N计)",
    "硫化物",
    "钠",
    "总大肠菌群",
    "菌落总数",
    "亚硝酸盐(以N计)",
    "硝酸盐(以N计)",
    "氰化物",
    "氟化物",
    "碘化物",
    "汞",
    "砷",
    "硒",
    "镉",
    "铬(六价)",
    "铅",
    "三氯甲烷",
    "四氯化碳",
    "苯",
    "甲苯",
    "总α放射性",
    "总β放射性"
]


# =============================================================================
# 4. EXPLICIT CROSS-WATER HARMONIZATION TABLE
#
# NEVER use string-name intersection alone.
#
# comparable_status:
#
#     ACCEPT
#         definition/method regarded as comparable for Shared Core
#
#     REVIEW
#         plausible correspondence but needs explicit methodological
#         confirmation before entering the primary Common Pool.
#
# =============================================================================

HARMONIZATION = [

    {
        "canonical_indicator":
            "pH",

        "SW_indicator":
            "pH值",

        "GW_indicator":
            "pH",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Same physicochemical indicator; naming difference only."
    },


    {
        "canonical_indicator":
            "硫酸盐",

        "SW_indicator":
            "硫酸盐",

        "GW_indicator":
            "硫酸盐",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Directly comparable analyte."
    },


    {
        "canonical_indicator":
            "氯化物",

        "SW_indicator":
            "氯化物",

        "GW_indicator":
            "氯化物",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Directly comparable analyte."
    },


    {
        "canonical_indicator":
            "氟化物",

        "SW_indicator":
            "氟化物",

        "GW_indicator":
            "氟化物",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Directly comparable analyte."
    },


    {
        "canonical_indicator":
            "硝酸盐-N",

        "SW_indicator":
            "硝酸盐",

        "GW_indicator":
            "硝酸盐(以N计)",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            (
                "Harmonized as nitrate expressed as N; "
                "retain only if SW source variable uses the same basis."
            )
    },


    {
        "canonical_indicator":
            "氨氮-N",

        "SW_indicator":
            "氨氮",

        "GW_indicator":
            "氨氮(以N计)",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Ammonia nitrogen expressed on N basis."
    },


    {
        "canonical_indicator":
            "砷",

        "SW_indicator":
            "砷",

        "GW_indicator":
            "砷",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Directly comparable analyte."
    },


    {
        "canonical_indicator":
            "铜",

        "SW_indicator":
            "铜",

        "GW_indicator":
            "铜",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Directly comparable analyte."
    },


    {
        "canonical_indicator":
            "铁",

        "SW_indicator":
            "铁",

        "GW_indicator":
            "铁",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Directly comparable analyte."
    },


    {
        "canonical_indicator":
            "锰",

        "SW_indicator":
            "锰",

        "GW_indicator":
            "锰",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Directly comparable analyte."
    },


    {
        "canonical_indicator":
            "锌",

        "SW_indicator":
            "锌",

        "GW_indicator":
            "锌",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Directly comparable analyte."
    },


    {
        "canonical_indicator":
            "铅",

        "SW_indicator":
            "铅",

        "GW_indicator":
            "铅",

        "comparable_status":
            "ACCEPT",

        "definition_note":
            "Directly comparable analyte."
    },


    # -------------------------------------------------------------------------
    # Possible analytical correspondence, but DO NOT silently include it.
    # -------------------------------------------------------------------------

    {
        "canonical_indicator":
            "CODMn/高锰酸盐耗氧量",

        "SW_indicator":
            "高锰酸盐指数",

        "GW_indicator":
            "耗氧量(以CODMn法.以O2计)",

        "comparable_status":
            "REVIEW",

        "definition_note":
            (
                "Potentially comparable permanganate-based oxygen-demand "
                "measure, but analytical equivalence should be explicitly "
                "confirmed before primary Shared Core inclusion."
            )
    }
]


harmonization = pd.DataFrame(
    HARMONIZATION
)


# =============================================================================
# 5. YEAR PARSER
# =============================================================================

def parse_year(value):

    if pd.isna(value):

        return np.nan


    if isinstance(
        value,
        (int, np.integer)
    ):

        year = int(value)

        if 1900 <= year <= 2100:
            return year


    if isinstance(
        value,
        (float, np.floating)
    ):

        if np.isfinite(value):

            year = int(round(value))

            if 1900 <= year <= 2100:
                return year


    text = str(value).strip()


    match = re.search(
        r"(20\d{2})",
        text
    )


    if match:

        return int(
            match.group(1)
        )


    return np.nan


# =============================================================================
# 6. RAW-CELL STATUS CLASSIFIER
#
# We only need:
#
#     missing
#     ND
#     detected
#     unparsed
#
# No numerical substitution is needed here.
# =============================================================================

MISSING_TEXT = {
    "",
    "nan",
    "none",
    "null",
    "-1",
    "-1.0",
    "/",
    "\\",
    "-",
    "--",
    "—",
    "未测",
    "缺测"
}


ND_PATTERN = re.compile(
    r"""
    ^\s*
    ([<>≤≥]?\s*)?
    ([+-]?
        (?:
            \d+(?:\.\d*)?
            |
            \.\d+
        )
        (?:[eE][+-]?\d+)?
    )
    \s*[lL]\s*$
    """,
    flags=re.VERBOSE
)


NUMERIC_PATTERN = re.compile(
    r"""
    ^\s*
    [+-]?
    (?:
        \d+(?:\.\d*)?
        |
        \.\d+
    )
    (?:[eE][+-]?\d+)?
    \s*$
    """,
    flags=re.VERBOSE
)


RIGHT_CENSORED_PATTERN = re.compile(
    r"""
    ^\s*>\s*
    [+-]?
    (?:
        \d+(?:\.\d*)?
        |
        \.\d+
    )
    (?:[eE][+-]?\d+)?
    \s*$
    """,
    flags=re.VERBOSE
)


# =============================================================================
# ROBUST RAW-CELL CLASSIFIER
#
# This classifier is deliberately aligned with Stage-1 semantics:
#
# missing:
#     blank, -1, /, etc.
#
# ND:
#     numeric + L
#     < numeric
#     <= numeric
#     ＜ numeric
#     ≤ numeric
#     ND / N.D. / 未检出
#
# detected:
#     ordinary numeric
#     > numeric / >= numeric
#
# Anything else:
#     unparsed
# =============================================================================

import unicodedata


MISSING_TEXT = {
    "",
    "nan",
    "none",
    "null",
    "-1",
    "-1.0",
    "/",
    "\\",
    "-",
    "--",
    "—",
    "未测",
    "缺测",
    "未检测",
    "无数据"
}


ND_TEXT = {
    "nd",
    "n.d.",
    "n.d",
    "未检出",
    "未检出值",
    "未检出到",
    "低于检出限"
}


NUMBER_PATTERN = (
    r"[+-]?"
    r"(?:"
    r"\d+(?:\.\d*)?"
    r"|"
    r"\.\d+"
    r")"
    r"(?:[eE][+-]?\d+)?"
)


def normalize_raw_text(value):

    text = str(value)

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = (
        text
        .replace("\u00A0", " ")
        .replace("\u3000", " ")
        .replace("\u200B", "")
        .replace("\ufeff", "")
    )

    text = text.strip()

    return text


# =============================================================================
# RECOVER NUMERIC VALUES MISFORMATTED AS EXCEL DATE/TIME
#
# Excel may store numeric concentration values with a date/time number format.
# pandas/openpyxl then returns datetime/time objects instead of numbers.
#
# Examples:
#     1900-01-17 14:24:00 -> 17.6
#     00:01:26.400000     -> 0.001
#
# These are valid detected concentrations, not missing values or ND.
# =============================================================================

def recover_excel_numeric(value):

    if isinstance(
        value,
        pd.Timestamp
    ):

        value = value.to_pydatetime()


    if isinstance(
        value,
        (
            dt.datetime,
            dt.date,
            dt.time
        )
    ):

        try:

            recovered = float(
                to_excel(
                    value
                )
            )

            if np.isfinite(
                recovered
            ):

                return recovered

        except Exception:

            return None


    return None


def classify_cell(value):

    # -------------------------------------------------------------------------
    # True missing
    # -------------------------------------------------------------------------

    if pd.isna(value):

        return "missing"


    # -------------------------------------------------------------------------
    # Excel numeric value incorrectly formatted as date/time
    # -------------------------------------------------------------------------

    excel_numeric = (
        recover_excel_numeric(
            value
        )
    )


    if excel_numeric is not None:

        if excel_numeric == -1:

            return "missing"

        return "detected"


    # -------------------------------------------------------------------------
    # Native numeric Excel cell
    # -------------------------------------------------------------------------

    if isinstance(
        value,
        (
            int,
            float,
            np.integer,
            np.floating
        )
    ):

        if not np.isfinite(value):

            return "missing"

        if float(value) == -1:

            return "missing"

        return "detected"


    # -------------------------------------------------------------------------
    # Normalize string
    # -------------------------------------------------------------------------

    text = normalize_raw_text(
        value
    )


    text_lower = (
        text.lower()
    )


    # -------------------------------------------------------------------------
    # Missing codes
    # -------------------------------------------------------------------------

    if (
        text in MISSING_TEXT
        or
        text_lower in MISSING_TEXT
    ):

        return "missing"


    # -------------------------------------------------------------------------
    # Explicit ND words
    # -------------------------------------------------------------------------

    if (
        text in ND_TEXT
        or
        text_lower in ND_TEXT
    ):

        return "ND"


    # -------------------------------------------------------------------------
    # Remove ordinary internal spaces for analytical strings
    #
    # e.g.
    #     0.001 L
    #     < 0.01
    # -------------------------------------------------------------------------

    compact = re.sub(
        r"\s+",
        "",
        text
    )


    # -------------------------------------------------------------------------
    # ND with LOD suffix
    #
    # Examples:
    #     0.001L
    #     5L
    #     0.03l
    # -------------------------------------------------------------------------

    if re.fullmatch(
        rf"{NUMBER_PATTERN}[lL]",
        compact
    ):

        return "ND"


    # -------------------------------------------------------------------------
    # Left-censored values are treated as ND
    #
    # Examples:
    #     <0.01
    #     <=0.01
    #     ≤0.01
    #
    # Unicode NFKC converts ＜ to <
    # -------------------------------------------------------------------------

    if re.fullmatch(
        rf"(?:<|<=|≤){NUMBER_PATTERN}",
        compact
    ):

        return "ND"


    # -------------------------------------------------------------------------
    # Right-censored values:
    #
    #     >24000
    #     >=24000
    #     ≥24000
    #
    # These indicate a detected concentration.
    # -------------------------------------------------------------------------

    if re.fullmatch(
        rf"(?:>|>=|≥){NUMBER_PATTERN}",
        compact
    ):

        return "detected"


    # -------------------------------------------------------------------------
    # Plain numeric strings
    # -------------------------------------------------------------------------

    if re.fullmatch(
        NUMBER_PATTERN,
        compact
    ):

        try:

            number = float(
                compact
            )

            if number == -1:

                return "missing"

            return "detected"

        except Exception:

            pass


    return "unparsed"
# =============================================================================
# COLUMN-NAME NORMALIZATION
#
# Purpose:
#     Reproduce the robust header handling already used conceptually in Stage 1.
#
# Handles:
#     - leading/trailing spaces
#     - spaces embedded by Excel formatting
#     - tabs / CR / LF
#     - non-breaking spaces
#     - full-width characters
#     - full-width parentheses / punctuation
#
# IMPORTANT:
#     This changes COLUMN LABELS only.
#     It does NOT change any measurement values.
# =============================================================================

def normalize_column_name(name):

    if pd.isna(name):
        return ""

    text = str(name)

    # Unicode compatibility normalization:
    # e.g. full-width （ ） → ( )
    text = unicodedata.normalize(
        "NFKC",
        text
    )

    # Special invisible / wide spaces
    text = (
        text
        .replace("\u00A0", " ")
        .replace("\u3000", " ")
        .replace("\u200B", "")
        .replace("\ufeff", "")
    )

    # Remove line breaks and tabs
    text = re.sub(
        r"[\r\n\t]+",
        "",
        text
    )

    # Remove remaining whitespace
    text = re.sub(
        r"\s+",
        "",
        text
    )

    return text.strip()


def normalize_dataframe_columns(
    df,
    dataset_name
):

    original_columns = list(
        df.columns
    )

    normalized_columns = [
        normalize_column_name(c)
        for c in original_columns
    ]


    # -------------------------------------------------------------------------
    # Do NOT silently allow two raw columns to collapse to one normalized name.
    # -------------------------------------------------------------------------

    duplicated = pd.Series(
        normalized_columns
    ).duplicated(
        keep=False
    )


    if duplicated.any():

        duplicated_names = (
            pd.Series(
                normalized_columns
            )
            .loc[
                duplicated
            ]
            .tolist()
        )

        raise ValueError(
            f"{dataset_name}: duplicate column names "
            f"after normalization:\n"
            f"{duplicated_names}"
        )


    mapping_rows = []


    for old, new in zip(
        original_columns,
        normalized_columns
    ):

        if str(old) != new:

            mapping_rows.append(
                {
                    "dataset":
                        dataset_name,

                    "original_column":
                        repr(old),

                    "normalized_column":
                        new
                }
            )


    df = df.copy()

    df.columns = (
        normalized_columns
    )


    mapping = pd.DataFrame(
        mapping_rows
    )


    return (
        df,
        mapping
    )
# =============================================================================
# 7. READ RAW DATA
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ SW + GW RAW DATA"
)

print(
    "=" * 80
)


for path in [
    SW_RAW_FILE,
    GW_RAW_FILE
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing file:\n{path}"
        )


sw_raw = pd.read_excel(
    SW_RAW_FILE
)


gw_raw = pd.read_excel(
    GW_RAW_FILE
)

# =============================================================================
# NORMALIZE RAW EXCEL HEADERS
# =============================================================================

sw_raw, sw_header_mapping = (
    normalize_dataframe_columns(
        sw_raw,
        "SW"
    )
)


gw_raw, gw_header_mapping = (
    normalize_dataframe_columns(
        gw_raw,
        "GW"
    )
)


header_mapping = pd.concat(
    [
        sw_header_mapping,
        gw_header_mapping
    ],
    ignore_index=True
)


print(
    "\n"
    + "=" * 80
)

print(
    "RAW HEADER NORMALIZATION QC"
)

print(
    "=" * 80
)


print(
    f"SW headers changed = "
    f"{len(sw_header_mapping)}"
)


print(
    f"GW headers changed = "
    f"{len(gw_header_mapping)}"
)


if len(
    gw_header_mapping
) > 0:

    print(
        "\nGW normalized headers:"
    )

    print(
        gw_header_mapping.to_string(
            index=False
        )
    )
if "年份" not in sw_raw.columns:

    raise KeyError(
        "SW raw file has no 年份 column."
    )


if "年份" not in gw_raw.columns:

    raise KeyError(
        "GW raw file has no 年份 column."
    )


sw_raw["__YEAR__"] = (
    sw_raw[
        "年份"
    ].map(
        parse_year
    )
)


gw_raw["__YEAR__"] = (
    gw_raw[
        "年份"
    ].map(
        parse_year
    )
)


sw_dev = (
    sw_raw.loc[
        sw_raw[
            "__YEAR__"
        ].isin(
            DEVELOPMENT_YEARS
        )
    ]
    .copy()
)


gw_dev = (
    gw_raw.loc[
        gw_raw[
            "__YEAR__"
        ].isin(
            DEVELOPMENT_YEARS
        )
    ]
    .copy()
)


print(
    f"SW development N = "
    f"{len(sw_dev)}"
)


print(
    f"GW development N = "
    f"{len(gw_dev)}"
)


if len(sw_dev) != 1700:

    print(
        "WARNING: expected SW development N=1700."
    )


if len(gw_dev) != 1156:

    print(
        "WARNING: expected GW development N=1156."
    )


# =============================================================================
# 8. VERIFY FROZEN ELIGIBLE INDICATORS EXIST
# =============================================================================

missing_sw_columns = [
    x
    for x in SW_ELIGIBLE
    if x not in sw_raw.columns
]


missing_gw_columns = [
    x
    for x in GW_ELIGIBLE
    if x not in gw_raw.columns
]


if missing_sw_columns:

    raise KeyError(
        "Frozen SW eligible indicators missing "
        f"from raw file: {missing_sw_columns}"
    )


if missing_gw_columns:

    raise KeyError(
        "Frozen GW eligible indicators missing "
        f"from raw file: {missing_gw_columns}"
    )


# =============================================================================
# 9. INDICATOR MONITORABILITY STATISTICS
# =============================================================================

def indicator_monitorability(
    df,
    indicator,
    water_type
):

    status = (
        df[
            indicator
        ].map(
            classify_cell
        )
    )


    n_total = len(status)

    n_missing = int(
        status.eq(
            "missing"
        ).sum()
    )

    n_nd = int(
        status.eq(
            "ND"
        ).sum()
    )

    n_detected = int(
        status.eq(
            "detected"
        ).sum()
    )

    n_unparsed = int(
        status.eq(
            "unparsed"
        ).sum()
    )


    n_measured = (
        n_nd
        +
        n_detected
    )


    missing_pct = (
        100
        *
        n_missing
        /
        n_total
    )


    if n_measured > 0:

        nd_pct_among_measured = (
            100
            *
            n_nd
            /
            n_measured
        )


        detection_rate = (
            n_detected
            /
            n_measured
        )


    else:

        nd_pct_among_measured = np.nan
        detection_rate = np.nan


    row = {

        "water_type":
            water_type,

        "indicator":
            indicator,

        "N":
            n_total,

        "N_missing":
            n_missing,

        "Missing_pct":
            missing_pct,

        "N_ND":
            n_nd,

        "N_detected":
            n_detected,

        "N_measured":
            n_measured,

        "ND_pct_among_measured":
            nd_pct_among_measured,

        "Detection_rate":
            detection_rate,

        "Detection_pct":
            (
                100
                *
                detection_rate
                if pd.notna(
                    detection_rate
                )
                else np.nan
            ),

        "N_unparsed":
            n_unparsed
    }


    # =========================================================================
    # Year-specific monitoring availability.
    # =========================================================================

    years_with_measurement = 0


    for year in DEVELOPMENT_YEARS:

        g = (
            df.loc[
                df[
                    "__YEAR__"
                ].eq(
                    year
                )
            ]
        )


        s = (
            g[
                indicator
            ].map(
                classify_cell
            )
        )


        measured_n = int(
            s.isin(
                [
                    "ND",
                    "detected"
                ]
            ).sum()
        )


        year_detected = int(
            s.eq(
                "detected"
            ).sum()
        )


        year_nd = int(
            s.eq(
                "ND"
            ).sum()
        )


        if measured_n > 0:

            years_with_measurement += 1


        row[
            f"{year}_N"
        ] = len(g)


        row[
            f"{year}_measured_N"
        ] = measured_n


        row[
            f"{year}_detected_N"
        ] = year_detected


        row[
            f"{year}_ND_N"
        ] = year_nd


        row[
            f"{year}_measured_pct"
        ] = (
            100
            *
            measured_n
            /
            len(g)
            if len(g) > 0
            else np.nan
        )


        row[
            f"{year}_detection_pct_among_measured"
        ] = (
            100
            *
            year_detected
            /
            measured_n
            if measured_n > 0
            else np.nan
        )


    row[
        "Years_with_measurement"
    ] = (
        years_with_measurement
    )


    row[
        "Long_term_monitored"
    ] = (
        years_with_measurement
        ==
        len(
            DEVELOPMENT_YEARS
        )
    )


    return row


# =============================================================================
# 10. CALCULATE STATS FOR HARMONIZED INDICATORS
# =============================================================================

sw_stats_rows = []

gw_stats_rows = []


for indicator in sorted(
    set(
        harmonization[
            "SW_indicator"
        ]
    )
):

    if indicator not in sw_dev.columns:

        raise KeyError(
            f"SW harmonization indicator "
            f"missing: {indicator}"
        )


    sw_stats_rows.append(
        indicator_monitorability(
            sw_dev,
            indicator,
            "SW"
        )
    )


for indicator in sorted(
    set(
        harmonization[
            "GW_indicator"
        ]
    )
):

    if indicator not in gw_dev.columns:

        raise KeyError(
            f"GW harmonization indicator "
            f"missing: {indicator}"
        )


    gw_stats_rows.append(
        indicator_monitorability(
            gw_dev,
            indicator,
            "GW"
        )
    )


SW_monitorability = pd.DataFrame(
    sw_stats_rows
)


GW_monitorability = pd.DataFrame(
    gw_stats_rows
)

# =============================================================================
# EXCEL DATE/TIME-FORMATTED NUMERIC RECOVERY QC
# =============================================================================

def audit_excel_numeric_recovery(
    df,
    indicators,
    water_type
):

    rows = []

    for indicator in indicators:

        if indicator not in df.columns:

            continue


        recovered_values = []


        for value in df[indicator]:

            recovered = recover_excel_numeric(value)

            if recovered is not None:

                recovered_values.append(
                    recovered
                )


        if len(recovered_values) > 0:

            rows.append(
                {
                    "water_type":
                        water_type,

                    "indicator":
                        indicator,

                    "N_excel_numeric_recovered":
                        len(recovered_values),

                    "Recovered_min":
                        np.min(recovered_values),

                    "Recovered_max":
                        np.max(recovered_values)
                }
            )


    return pd.DataFrame(rows)


SW_excel_recovery = audit_excel_numeric_recovery(
    sw_dev,
    sorted(
        set(
            harmonization["SW_indicator"]
        )
    ),
    "SW"
)


GW_excel_recovery = audit_excel_numeric_recovery(
    gw_dev,
    sorted(
        set(
            harmonization["GW_indicator"]
        )
    ),
    "GW"
)


Excel_numeric_recovery = pd.concat(
    [
        SW_excel_recovery,
        GW_excel_recovery
    ],
    ignore_index=True
)


print(
    "\n"
    + "=" * 80
)

print(
    "EXCEL NUMERIC RECOVERY QC"
)

print(
    "=" * 80
)


if len(Excel_numeric_recovery) == 0:

    print(
        "No Excel date/time-formatted numeric cells."
    )

else:

    print(
        Excel_numeric_recovery.to_string(
            index=False
        )
    )

    print(
        "\nTotal recovered in harmonized indicators = "
        f"{int(Excel_numeric_recovery['N_excel_numeric_recovered'].sum())}"
    )


# =============================================================================
# UNPARSED-VALUE AUDIT
# =============================================================================

def audit_unparsed_values(
    df,
    indicators,
    water_type
):

    rows = []


    for indicator in indicators:

        if indicator not in df.columns:
            continue


        status = (
            df[
                indicator
            ].map(
                classify_cell
            )
        )


        mask = status.eq(
            "unparsed"
        )


        if not mask.any():
            continue


        counts = (
            df.loc[
                mask,
                indicator
            ]
            .astype(str)
            .value_counts(
                dropna=False
            )
        )


        for raw_value, n in counts.items():

            rows.append(
                {
                    "water_type":
                        water_type,

                    "indicator":
                        indicator,

                    "raw_value":
                        raw_value,

                    "N":
                        int(n)
                }
            )


    return pd.DataFrame(
        rows
    )


SW_unparsed_audit = (
    audit_unparsed_values(
        sw_dev,
        sorted(
            set(
                harmonization[
                    "SW_indicator"
                ]
            )
        ),
        "SW"
    )
)


GW_unparsed_audit = (
    audit_unparsed_values(
        gw_dev,
        sorted(
            set(
                harmonization[
                    "GW_indicator"
                ]
            )
        ),
        "GW"
    )
)


Unparsed_audit = pd.concat(
    [
        SW_unparsed_audit,
        GW_unparsed_audit
    ],
    ignore_index=True
)


print(
    "\n"
    + "=" * 80
)

print(
    "UNPARSED RAW-VALUE AUDIT"
)

print(
    "=" * 80
)


if len(
    Unparsed_audit
) == 0:

    print(
        "PASS: no unparsed values."
    )

else:

    print(
        Unparsed_audit.to_string(
            index=False
        )
    )
# =============================================================================
# 11. JOIN HARMONIZATION + FROZEN STAGE-1 ELIGIBILITY + MONITORABILITY
# =============================================================================

pool = harmonization.copy()


pool[
    "SW_information_eligible"
] = (
    pool[
        "SW_indicator"
    ].isin(
        SW_ELIGIBLE
    )
)


pool[
    "GW_information_eligible"
] = (
    pool[
        "GW_indicator"
    ].isin(
        GW_ELIGIBLE
    )
)


sw_small = (
    SW_monitorability[
        [
            "indicator",
            "Missing_pct",
            "Detection_rate",
            "Detection_pct",
            "N_unparsed",
            "Years_with_measurement",
            "Long_term_monitored"
        ]
    ]
    .rename(
        columns={
            "indicator":
                "SW_indicator",

            "Missing_pct":
                "SW_Missing_pct",

            "Detection_rate":
                "SW_Detection_rate",

            "Detection_pct":
                "SW_Detection_pct",

            "N_unparsed":
                "SW_Unparsed_N",

            "Years_with_measurement":
                "SW_Years_with_measurement",

            "Long_term_monitored":
                "SW_Long_term_monitored"
        }
    )
)


gw_small = (
    GW_monitorability[
        [
            "indicator",
            "Missing_pct",
            "Detection_rate",
            "Detection_pct",
            "N_unparsed",
            "Years_with_measurement",
            "Long_term_monitored"
        ]
    ]
    .rename(
        columns={
            "indicator":
                "GW_indicator",

            "Missing_pct":
                "GW_Missing_pct",

            "Detection_rate":
                "GW_Detection_rate",

            "Detection_pct":
                "GW_Detection_pct",

            "N_unparsed":
                "GW_Unparsed_N",

            "Years_with_measurement":
                "GW_Years_with_measurement",

            "Long_term_monitored":
                "GW_Long_term_monitored"
        }
    )
)


pool = (
    pool
    .merge(
        sw_small,
        on="SW_indicator",
        how="left",
        validate="many_to_one"
    )
    .merge(
        gw_small,
        on="GW_indicator",
        how="left",
        validate="many_to_one"
    )
)


# =============================================================================
# 12. SHARED CORE ELIGIBILITY RULES
# =============================================================================

pool[
    "Comparable_pass"
] = (
    pool[
        "comparable_status"
    ].eq(
        "ACCEPT"
    )
)


pool[
    "Stage1_eligibility_pass"
] = (
    pool[
        "SW_information_eligible"
    ]
    &
    pool[
        "GW_information_eligible"
    ]
)


pool[
    "Completeness_pass"
] = (
    pool[
        "SW_Missing_pct"
    ].le(
        MAX_MISSING_PCT
    )
    &
    pool[
        "GW_Missing_pct"
    ].le(
        MAX_MISSING_PCT
    )
)


pool[
    "Long_term_monitoring_pass"
] = (
    pool[
        "SW_Long_term_monitored"
    ]
    &
    pool[
        "GW_Long_term_monitored"
    ]
)


pool[
    "Detectability_pass"
] = (
    pool[
        "SW_Detection_rate"
    ].gt(
        MIN_DETECTION_RATE
    )
    &
    pool[
        "GW_Detection_rate"
    ].gt(
        MIN_DETECTION_RATE
    )
)


pool[
    "Parser_pass"
] = (
    pool[
        "SW_Unparsed_N"
    ].eq(
        0
    )
    &
    pool[
        "GW_Unparsed_N"
    ].eq(
        0
    )
)


pool[
    "Shared_Core_candidate"
] = (
    pool[
        "Comparable_pass"
    ]
    &
    pool[
        "Stage1_eligibility_pass"
    ]
    &
    pool[
        "Completeness_pass"
    ]
    &
    pool[
        "Long_term_monitoring_pass"
    ]
    &
    pool[
        "Detectability_pass"
    ]
    &
    pool[
        "Parser_pass"
    ]
)


# =============================================================================
# 13. EXCLUSION REASON
# =============================================================================

def exclusion_reason(row):

    reasons = []


    if not row[
        "Comparable_pass"
    ]:

        reasons.append(
            "Definition/method comparability not frozen"
        )


    if not row[
        "Stage1_eligibility_pass"
    ]:

        reasons.append(
            "Not information-eligible in both systems"
        )


    if not row[
        "Completeness_pass"
    ]:

        reasons.append(
            "Development missingness >30%"
        )


    if not row[
        "Long_term_monitoring_pass"
    ]:

        reasons.append(
            "Not monitored in all development years"
        )


    if not row[
        "Detectability_pass"
    ]:

        reasons.append(
            "Detection rate <=20% in SW and/or GW"
        )


    if not row[
        "Parser_pass"
    ]:

        reasons.append(
            "Unparsed raw values remain"
        )


    if not reasons:

        return "PASS"


    return " | ".join(
        reasons
    )


pool[
    "Eligibility_reason"
] = (
    pool.apply(
        exclusion_reason,
        axis=1
    )
)


# =============================================================================
# 14. FINAL COMMON POOL
# =============================================================================

Common_pool = (
    pool.loc[
        pool[
            "Shared_Core_candidate"
        ]
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


Common_pool[
    "Common_pool_index"
] = np.arange(
    1,
    len(Common_pool) + 1
)


index_col = (
    Common_pool.pop(
        "Common_pool_index"
    )
)


Common_pool.insert(
    0,
    "Common_pool_index",
    index_col
)


Excluded_or_review = (
    pool.loc[
        ~pool[
            "Shared_Core_candidate"
        ]
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


# =============================================================================
# 15. REVIEW TABLE
# =============================================================================

Manual_review = (
    pool.loc[
        pool[
            "comparable_status"
        ].eq(
            "REVIEW"
        )
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


# =============================================================================
# 16. METHODS CONFIG
# =============================================================================

Methods_config = pd.DataFrame(
    [
        {
            "item":
                "Stage",

            "value":
                "Stage 9 Shared Core candidate pool"
        },

        {
            "item":
                "Development years",

            "value":
                "2021-2024"
        },

        {
            "item":
                "2025 used",

            "value":
                False
        },

        {
            "item":
                "Base universe",

            "value":
                (
                    "Frozen Stage-1 information-eligible "
                    "SW and GW universes"
                )
        },

        {
            "item":
                "Name intersection alone",

            "value":
                "Forbidden"
        },

        {
            "item":
                "Definition/method harmonization",

            "value":
                "Explicit mapping table"
        },

        {
            "item":
                "Maximum missing percentage",

            "value":
                MAX_MISSING_PCT
        },

        {
            "item":
                "Detection-rate definition",

            "value":
                (
                    "Detected / (Detected + ND); "
                    "missing excluded from denominator"
                )
        },

        {
            "item":
                "Minimum detection rate",

            "value":
                MIN_DETECTION_RATE
        },

        {
            "item":
                "Long-term monitoring",

            "value":
                (
                    "At least one measured observation "
                    "in every development year 2021-2024"
                )
        },

        {
            "item":
                "Old Top20 intersection",

            "value":
                "Deleted / not used"
        },

        {
            "item":
                "CODMn correspondence",

            "value":
                (
                    "Manual review; excluded from primary "
                    "pool until comparability is confirmed"
                )
        },

        {
            "item":
                "Interpretation",

            "value":
                (
                    "Common pool represents cross-water "
                    "monitorability, not regulatory importance"
                )
        }
    ]
)


# =============================================================================
# 17. CONSOLE REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "HARMONIZED COMMON-INDICATOR QC"
)

print(
    "=" * 80
)


print(
    pool[
        [
            "canonical_indicator",
            "SW_indicator",
            "GW_indicator",
            "comparable_status",
            "SW_Missing_pct",
            "GW_Missing_pct",
            "SW_Detection_pct",
            "GW_Detection_pct",
            "SW_Years_with_measurement",
            "GW_Years_with_measurement",
            "Shared_Core_candidate",
            "Eligibility_reason"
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
    "FROZEN SHARED CORE CANDIDATE POOL"
)

print(
    "=" * 80
)


if len(Common_pool) == 0:

    print(
        "NO candidate passed."
    )


else:

    print(
        Common_pool[
            [
                "Common_pool_index",
                "canonical_indicator",
                "SW_indicator",
                "GW_indicator",
                "SW_Detection_pct",
                "GW_Detection_pct"
            ]
        ]
        .to_string(
            index=False
        )
    )


print(
    "\nCandidate pool size = "
    f"{len(Common_pool)}"
)


if len(Manual_review) > 0:

    print(
        "\n"
        + "=" * 80
    )

    print(
        "MANUAL COMPARABILITY REVIEW"
    )

    print(
        "=" * 80
    )


    print(
        Manual_review[
            [
                "canonical_indicator",
                "SW_indicator",
                "GW_indicator",
                "definition_note",
                "SW_Detection_pct",
                "GW_Detection_pct",
                "Eligibility_reason"
            ]
        ]
        .to_string(
            index=False
        )
    )


# =============================================================================
# 18. WRITE WORKBOOK
# =============================================================================


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    harmonization.to_excel(
        writer,
        sheet_name="Harmonization",
        index=False
    )


    SW_monitorability.to_excel(
        writer,
        sheet_name="SW_monitorability",
        index=False
    )


    GW_monitorability.to_excel(
        writer,
        sheet_name="GW_monitorability",
        index=False
    )


    pool.to_excel(
        writer,
        sheet_name="Common_pool_QC",
        index=False
    )


    Common_pool.to_excel(
        writer,
        sheet_name="Shared_Core_candidates",
        index=False
    )


    Excluded_or_review.to_excel(
        writer,
        sheet_name="Excluded_or_review",
        index=False
    )


    Manual_review.to_excel(
        writer,
        sheet_name="Manual_review",
        index=False
    )


    Excel_numeric_recovery.to_excel(
        writer,
        sheet_name="Excel_numeric_recovery",
        index=False
    )


    Methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 19. CSV
# =============================================================================

Common_pool.to_csv(
    OUTPUT_DIR
    / "SW_GW_09_Shared_Core_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 20. FINAL
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "STAGE 9 COMPLETED"
)

print(
    "=" * 80
)


print(
    "\nOutput:"
)


print(
    OUTPUT_FILE
)
