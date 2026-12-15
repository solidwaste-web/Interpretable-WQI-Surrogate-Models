# -*- coding: utf-8 -*-

"""
01_GW_screening.py
===============================================================================

Groundwater Stage 1
Information-eligible indicator screening

STRICT TEMPORAL DESIGN
----------------------
Development:
    2021-2024

Independent test:
    2025

CRITICAL:
2025 does NOT participate in:
    - missing-rate screening
    - ND-rate screening
    - near-zero-variance screening
    - indicator eligibility decisions

Candidate indicator range:
    色 -> 总β放射性

Eligibility rules, based ONLY on 2021-2024:
    Missing > 30%       -> exclude
    ND >= 95%           -> exclude
    Near-zero variance  -> exclude

ND primary numerical substitution:
    x* = LOD / 2

Important distinction:
    "无" in qualitative indicators such as 嗅和味 / 肉眼可见物
    is a valid observed state, encoded as 0.
    It is NOT treated as missing and NOT treated as ND.

Surface-water and groundwater are analyzed separately.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path
from datetime import datetime, date, time
import re
import warnings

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


INPUT_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "groundwater_raw.xlsx"
)


OUTPUT_DIR = (
    BASE_DIR
    / "GW_WQI_outputs"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "GW_01_screening.xlsx"
)


# =============================================================================
# 2. TEMPORAL DESIGN
# =============================================================================

DEV_YEARS = [
    2021,
    2022,
    2023,
    2024
]


TEST_YEAR = 2025


# =============================================================================
# 3. ELIGIBILITY THRESHOLDS
# =============================================================================

MISSING_THRESHOLD = 0.30

ND_THRESHOLD = 0.95


# =============================================================================
# Near-zero variance definition
#
# Unit-free frequency-based rule:
#
# 1. <= 1 unique valid value
#
# OR
#
# 2. dominant value >= 99%
#    AND
#    unique-value proportion <= 1%
#
# This is evaluated only on development data.
# =============================================================================

NZV_DOMINANT_FREQ = 0.99

NZV_UNIQUE_RATIO = 0.01


# =============================================================================
# 4. ND SUBSTITUTION
# =============================================================================

ND_SUBSTITUTION_DIVISOR = 2.0


# =============================================================================
# 5. CANDIDATE COLUMN RANGE
# =============================================================================

FIRST_INDICATOR = "色"

LAST_INDICATOR = "总β放射性"


# =============================================================================
# 6. READ RAW DATA
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ GROUNDWATER DATA"
)

print(
    "=" * 80
)


if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Input file not found:\n"
        f"{INPUT_FILE}"
    )


raw = pd.read_excel(
    INPUT_FILE
)


print(
    f"Raw rows = {len(raw)}"
)


print(
    f"Raw columns = {len(raw.columns)}"
)


# =============================================================================
# 7. NORMALIZE COLUMN NAMES
#
# Groundwater headers contain trailing spaces in several fields.
# Example:
#     "硫酸盐 "
#     "总β放射性 "
#
# Strip surrounding whitespace only.
# =============================================================================

original_columns = list(
    raw.columns
)


normalized_columns = [

    str(c).strip()

    for c in raw.columns
]


if (
    len(
        normalized_columns
    )
    !=
    len(
        set(
            normalized_columns
        )
    )
):

    duplicated = pd.Series(
        normalized_columns
    )[
        pd.Series(
            normalized_columns
        ).duplicated(
            keep=False
        )
    ].tolist()


    raise ValueError(
        "Column stripping created duplicated names:\n"
        + str(
            duplicated
        )
    )


raw.columns = (
    normalized_columns
)


# =============================================================================
# 8. REQUIRED METADATA QC
# =============================================================================

required_meta = [

    "年份",
    "采样时间",
    "水源地名称"
]


for col in required_meta:

    if col not in raw.columns:

        raise KeyError(
            f"Required column not found: "
            f"{col}"
        )


# =============================================================================
# 9. CREATE STABLE RECORD ID
# =============================================================================

if (
    "序号" in raw.columns
    and
    raw[
        "序号"
    ].notna().all()
    and
    raw[
        "序号"
    ].is_unique
):

    raw[
        "record_id"
    ] = (

        "GW_"

        +

        raw[
            "序号"
        ]
        .astype(str)
        .str.strip()
    )


else:

    raw[
        "record_id"
    ] = [

        f"GW_{i:06d}"

        for i in range(
            1,
            len(
                raw
            ) + 1
        )
    ]


if not raw[
    "record_id"
].is_unique:

    raise ValueError(
        "record_id is not unique."
    )


# =============================================================================
# 10. YEAR QC
# =============================================================================

raw[
    "年份"
] = pd.to_numeric(
    raw[
        "年份"
    ],
    errors="coerce"
)


if raw[
    "年份"
].isna().any():

    raise ValueError(
        "Some 年份 values cannot be parsed."
    )


raw[
    "年份"
] = raw[
    "年份"
].astype(int)


# =============================================================================
# 11. IDENTIFY CANDIDATE INDICATORS
# =============================================================================

if FIRST_INDICATOR not in raw.columns:

    raise KeyError(
        f"First indicator not found: "
        f"{FIRST_INDICATOR}"
    )


if LAST_INDICATOR not in raw.columns:

    raise KeyError(
        f"Last indicator not found: "
        f"{LAST_INDICATOR}"
    )


first_idx = (
    raw.columns.get_loc(
        FIRST_INDICATOR
    )
)


last_idx = (
    raw.columns.get_loc(
        LAST_INDICATOR
    )
)


if first_idx > last_idx:

    raise ValueError(
        "Candidate indicator range reversed."
    )


CANDIDATE_INDICATORS = list(

    raw.columns[
        first_idx:
        last_idx + 1
    ]
)


print(
    f"\nCandidate indicators = "
    f"{len(CANDIDATE_INDICATORS)}"
)


for i, col in enumerate(
    CANDIDATE_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {col}"
    )


# =============================================================================
# Expected 39 groundwater indicators
# =============================================================================

if len(
    CANDIDATE_INDICATORS
) != 39:

    print(
        "\nWARNING:"
    )

    print(
        f"Expected 39 candidate indicators "
        f"from the supplied structure, "
        f"but found "
        f"{len(CANDIDATE_INDICATORS)}."
    )


# =============================================================================
# 12. STRICT TEMPORAL SPLIT
# =============================================================================

dev_raw = (

    raw.loc[
        raw[
            "年份"
        ].isin(
            DEV_YEARS
        )
    ]

    .copy()

    .reset_index(
        drop=True
    )
)


test_raw = (

    raw.loc[
        raw[
            "年份"
        ].eq(
            TEST_YEAR
        )
    ]

    .copy()

    .reset_index(
        drop=True
    )
)


other_years = (

    sorted(

        set(
            raw[
                "年份"
            ].unique()
        )

        -

        set(
            DEV_YEARS
            + [
                TEST_YEAR
            ]
        )
    )
)


if len(
    other_years
) > 0:

    print(
        "\nWARNING:"
    )

    print(
        "Rows from other years are ignored:"
    )

    print(
        other_years
    )


print(
    "\n"
    + "=" * 80
)

print(
    "STRICT TEMPORAL SPLIT"
)

print(
    "=" * 80
)


print(
    f"Development N = "
    f"{len(dev_raw)}"
)


print(
    "\nDevelopment years:"
)


print(

    dev_raw[
        "年份"
    ]

    .value_counts()

    .sort_index()

    .to_string()
)


print(
    f"\nIndependent 2025 N = "
    f"{len(test_raw)}"
)


if len(
    test_raw
) > 0:

    print(

        test_raw[
            "年份"
        ]

        .value_counts()

        .sort_index()

        .to_string()
    )


if len(
    dev_raw
) == 0:

    raise ValueError(
        "No development records."
    )


if len(
    test_raw
) == 0:

    print(
        "\nWARNING:"
    )

    print(
        "No 2025 records found."
    )


# =============================================================================
# 13. ROBUST SAMPLING-DATE PARSER + TEMPORAL QC
# =============================================================================

def parse_sampling_date(value):
    """
    Robust parser for groundwater sampling dates.

    Supported:
        datetime / Timestamp
        2021/1/4
        2021-01-04
        2021年1月4日
        YYYYMMDD
        Excel serial dates

    Missing / invalid:
        -1
        blank
        NA
        time-only values
    """

    # -------------------------------------------------------------------------
    # Missing
    # -------------------------------------------------------------------------

    if pd.isna(value):
        return pd.NaT


    # -------------------------------------------------------------------------
    # Native datetime/date
    # -------------------------------------------------------------------------

    if isinstance(
        value,
        (
            pd.Timestamp,
            datetime,
            date
        )
    ):

        try:

            return pd.Timestamp(
                value
            ).normalize()

        except Exception:

            return pd.NaT


    # -------------------------------------------------------------------------
    # Native numeric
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

        x = float(value)


        # -1 = missing/unmeasured
        if np.isclose(
            x,
            -1.0
        ):

            return pd.NaT


        # ---------------------------------------------------------------------
        # YYYYMMDD numeric form
        # Example:
        # 20210104
        # ---------------------------------------------------------------------

        if (
            x >= 19000101
            and
            x <= 21001231
            and
            float(x).is_integer()
        ):

            text = str(
                int(x)
            )


            try:

                dt = pd.to_datetime(
                    text,
                    format="%Y%m%d",
                    errors="raise"
                )

                return dt.normalize()

            except Exception:

                return pd.NaT


        # ---------------------------------------------------------------------
        # Excel serial date
        #
        # Approximate valid modern range.
        # ---------------------------------------------------------------------

        if (
            x >= 20000
            and
            x <= 80000
        ):

            try:

                dt = pd.to_datetime(
                    x,
                    unit="D",
                    origin="1899-12-30"
                )

                return dt.normalize()

            except Exception:

                return pd.NaT


        # Other small numbers such as:
        # 0
        # time fractions
        # invalid numeric values
        return pd.NaT


    # -------------------------------------------------------------------------
    # String
    # -------------------------------------------------------------------------

    text = str(
        value
    ).strip()


    text_lower = (
        text.lower()
    )


    if text_lower in {

        "",
        "-1",
        "-1.0",
        "na",
        "n/a",
        "nan",
        "none",
        "null",
        "未测",
        "未监测",
        "缺测"

    }:

        return pd.NaT


    # -------------------------------------------------------------------------
    # Reject time-only strings
    #
    # Examples:
    # 08:30
    # 8:30:00
    # -------------------------------------------------------------------------

    if re.fullmatch(
        r"\d{1,2}:\d{2}(?::\d{2})?",
        text
    ):

        return pd.NaT


    # -------------------------------------------------------------------------
    # Numeric-looking string
    # -------------------------------------------------------------------------

    try:

        x = float(
            text
        )


        # YYYYMMDD
        if (
            x >= 19000101
            and
            x <= 21001231
            and
            float(x).is_integer()
        ):

            dt = pd.to_datetime(
                str(
                    int(x)
                ),
                format="%Y%m%d",
                errors="coerce"
            )


            if not pd.isna(
                dt
            ):

                return dt.normalize()


        # Excel serial
        if (
            x >= 20000
            and
            x <= 80000
        ):

            dt = pd.to_datetime(
                x,
                unit="D",
                origin="1899-12-30",
                errors="coerce"
            )


            if not pd.isna(
                dt
            ):

                return dt.normalize()


        return pd.NaT


    except Exception:

        pass


    # -------------------------------------------------------------------------
    # Chinese date normalization
    # -------------------------------------------------------------------------

    normalized = (

        text
        .replace(
            "年",
            "-"
        )
        .replace(
            "月",
            "-"
        )
        .replace(
            "日",
            ""
        )
        .replace(
            ".",
            "-"
        )
    )


    dt = pd.to_datetime(
        normalized,
        errors="coerce"
    )


    if pd.isna(
        dt
    ):

        return pd.NaT


    return dt.normalize()


# =============================================================================
# Preserve original values
# =============================================================================

dev_raw[
    "采样时间_raw"
] = dev_raw[
    "采样时间"
]


test_raw[
    "采样时间_raw"
] = test_raw[
    "采样时间"
]


# =============================================================================
# Parse
# =============================================================================

dev_raw[
    "采样时间"
] = dev_raw[
    "采样时间_raw"
].apply(
    parse_sampling_date
)


test_raw[
    "采样时间"
] = test_raw[
    "采样时间_raw"
].apply(
    parse_sampling_date
)



# =============================================================================
# SAMPLING DATE RAW-VS-PARSER QC
# =============================================================================

def raw_date_blank_mask(series):

    text = (
        series
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return (
        series.isna()
        |
        text.isin(
            [
                "",
                "nan",
                "none",
                "null"
            ]
        )
    )


# -----------------------------------------------------------------------------
# Development
# -----------------------------------------------------------------------------

dev_raw_blank = raw_date_blank_mask(
    dev_raw["采样时间_raw"]
)

dev_parse_failed = (
    dev_raw["采样时间"].isna()
)

dev_nonblank_failed = (
    (~dev_raw_blank)
    &
    dev_parse_failed
)


# -----------------------------------------------------------------------------
# 2025
# -----------------------------------------------------------------------------

test_raw_blank = raw_date_blank_mask(
    test_raw["采样时间_raw"]
)

test_parse_failed = (
    test_raw["采样时间"].isna()
)

test_nonblank_failed = (
    (~test_raw_blank)
    &
    test_parse_failed
)


print(
    "\n"
    + "=" * 80
)

print(
    "RAW SAMPLING-DATE PARSER CHECK"
)

print(
    "=" * 80
)


print(
    "\nDevelopment:"
)

print(
    f"Raw blank dates       = {int(dev_raw_blank.sum())}"
)

print(
    f"Parser missing dates  = {int(dev_parse_failed.sum())}"
)

print(
    f"NON-BLANK parse fails = {int(dev_nonblank_failed.sum())}"
)


print(
    "\n2025:"
)

print(
    f"Raw blank dates       = {int(test_raw_blank.sum())}"
)

print(
    f"Parser missing dates  = {int(test_parse_failed.sum())}"
)

print(
    f"NON-BLANK parse fails = {int(test_nonblank_failed.sum())}"
)


# -----------------------------------------------------------------------------
# Show problematic nonblank values, if any
# -----------------------------------------------------------------------------

if dev_nonblank_failed.any():

    print(
        "\nDevelopment non-blank values that failed parsing:"
    )

    print(
        dev_raw.loc[
            dev_nonblank_failed,
            [
                "record_id",
                "年份",
                "水源地名称",
                "采样时间_raw"
            ]
        ]
        .head(50)
        .to_string(index=False)
    )


if test_nonblank_failed.any():

    print(
        "\n2025 non-blank values that failed parsing:"
    )

    print(
        test_raw.loc[
            test_nonblank_failed,
            [
                "record_id",
                "年份",
                "水源地名称",
                "采样时间_raw"
            ]
        ]
        .head(50)
        .to_string(index=False)
    )


# =============================================================================
# Date QC table
# =============================================================================

def sampling_date_qc(
    data,
    dataset_name
):

    valid = (
        data[
            "采样时间"
        ].notna()
    )


    valid_fraction = (
        valid.mean()
    )


    year_mismatch = (

        valid

        &

        (
            data[
                "采样时间"
            ].dt.year

            !=

            data[
                "年份"
            ]
        )
    )


    return {

        "dataset":
            dataset_name,

        "N":
            len(
                data
            ),

        "Valid_date_N":
            int(
                valid.sum()
            ),

        "Missing_invalid_date_N":
            int(
                (~valid).sum()
            ),

        "Valid_date_pct":
            100
            * valid_fraction,

        "Unique_dates":
            int(
                data.loc[
                    valid,
                    "采样时间"
                ].nunique()
            ),

        "Year_mismatch_N":
            int(
                year_mismatch.sum()
            ),

        "Date_min":
            (
                data.loc[
                    valid,
                    "采样时间"
                ].min()

                if valid.any()

                else pd.NaT
            ),

        "Date_max":
            (
                data.loc[
                    valid,
                    "采样时间"
                ].max()

                if valid.any()

                else pd.NaT
            )
    }


date_qc = pd.DataFrame(
    [

        sampling_date_qc(
            dev_raw,
            "Development_2021_2024"
        ),

        sampling_date_qc(
            test_raw,
            "Independent_2025"
        )
    ]
)


print(
    "\n"
    + "=" * 80
)

print(
    "SAMPLING DATE QC"
)

print(
    "=" * 80
)


print(
    date_qc.to_string(
        index=False
    )
)


# =============================================================================
# Year/date consistency
# =============================================================================

dev_mismatch = (

    dev_raw[
        "采样时间"
    ].notna()

    &

    (
        dev_raw[
            "采样时间"
        ].dt.year

        !=

        dev_raw[
            "年份"
        ]
    )
)


test_mismatch = (

    test_raw[
        "采样时间"
    ].notna()

    &

    (
        test_raw[
            "采样时间"
        ].dt.year

        !=

        test_raw[
            "年份"
        ]
    )
)


if (
    dev_mismatch.any()
    or
    test_mismatch.any()
):

    mismatch_rows = pd.concat(

        [

            dev_raw.loc[
                dev_mismatch,
                [
                    "record_id",
                    "年份",
                    "采样时间_raw",
                    "采样时间",
                    "水源地名称"
                ]
            ],

            test_raw.loc[
                test_mismatch,
                [
                    "record_id",
                    "年份",
                    "采样时间_raw",
                    "采样时间",
                    "水源地名称"
                ]
            ]

        ],

        ignore_index=True
    )


    print(
        "\nERROR:"
    )


    print(
        "Sampling-date year differs from 年份:"
    )


    print(
        mismatch_rows
        .head(
            50
        )
        .to_string(
            index=False
        )
    )


    raise ValueError(
        "Sampling-date / 年份 mismatch detected."
    )


# =============================================================================
# Strict dev / 2025 temporal separation
# =============================================================================

dev_valid_dates = (

    dev_raw[
        "采样时间"
    ]
    .dropna()
)


test_valid_dates = (

    test_raw[
        "采样时间"
    ]
    .dropna()
)


if (
    len(
        dev_valid_dates
    ) > 0

    and

    len(
        test_valid_dates
    ) > 0
):


    print(
        "\nDevelopment sampling period:"
    )


    print(
        dev_valid_dates.min(),
        "->",
        dev_valid_dates.max()
    )


    print(
        "\n2025 sampling period:"
    )


    print(
        test_valid_dates.min(),
        "->",
        test_valid_dates.max()
    )


    if not (

        dev_valid_dates.max()

        <

        test_valid_dates.min()
    ):

        raise ValueError(
            "Development and 2025 dates overlap."
        )


# =============================================================================
# 14. PARSER DEFINITIONS
# =============================================================================

MISSING_TEXT = {

    "",
    "-",
    "--",
    "---",
    "/",
    "\\",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "未测",
    "未检测",
    "未监测",
    "缺测",
    "空白"
}


# =============================================================================
# Qualitative valid absence / normal observations
#
# These are NOT ND.
# =============================================================================

QUALITATIVE_ABSENCE = {

    "无",
    "未见",
    "未发现",
    "无异味",
    "无异嗅",
    "无异嗅、异味",
    "无异嗅异味",
    "无异臭",
    "无肉眼可见物",
    "正常"
}


# =============================================================================
# Explicit positive qualitative states
#
# Only conservative tokens are mapped to 1.
# Any unusual descriptive text remains "unparsed" for QC.
# =============================================================================

QUALITATIVE_PRESENCE = {

    "有",
    "可见",
    "检出"
}


# =============================================================================
# Numeric regex
# =============================================================================

NUMBER_PATTERN = re.compile(

    r"""
    ^\s*
    ([+-]?
    (?:
        \d+(?:\.\d*)?
        |
        \.\d+
    )
    (?:[eE][+-]?\d+)?)
    \s*$
    """,

    re.VERBOSE
)


ND_L_PATTERN = re.compile(

    r"""
    ^\s*
    ([+-]?
    (?:
        \d+(?:\.\d*)?
        |
        \.\d+
    )
    (?:[eE][+-]?\d+)?)
    \s*[Ll]\s*$
    """,

    re.VERBOSE
)


LESS_THAN_PATTERN = re.compile(

    r"""
    ^\s*
    [<＜≤]
    \s*
    ([+-]?
    (?:
        \d+(?:\.\d*)?
        |
        \.\d+
    )
    (?:[eE][+-]?\d+)?)
    \s*$
    """,

    re.VERBOSE
)


GREATER_THAN_PATTERN = re.compile(

    r"""
    ^\s*
    [>＞≥]
    \s*
    ([+-]?
    (?:
        \d+(?:\.\d*)?
        |
        \.\d+
    )
    (?:[eE][+-]?\d+)?)
    \s*$
    """,

    re.VERBOSE
)


# =============================================================================
# 15. CELL PARSER
# =============================================================================

def parse_groundwater_cell(
    value
):

    """
    Returns
    -------
    dict:
        value_numeric
        is_missing
        is_nd
        lod
        is_right_censored
        parser_status
        raw_text
    """


    result = {

        "value_numeric":
            np.nan,

        "is_missing":
            False,

        "is_nd":
            False,

        "lod":
            np.nan,

        "is_right_censored":
            False,

        "parser_status":
            None,

        "raw_text":
            ""
    }


    # -------------------------------------------------------------------------
    # Native missing
    # -------------------------------------------------------------------------

    if pd.isna(
        value
    ):

        result[
            "is_missing"
        ] = True

        result[
            "parser_status"
        ] = "missing"

        return result


    # -------------------------------------------------------------------------
    # Native numeric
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

        numeric = float(
            value
        )


        # SW/GW raw convention:
        # -1 = missing/unmeasured
        if np.isclose(
            numeric,
            -1.0
        ):

            result[
                "is_missing"
            ] = True

            result[
                "parser_status"
            ] = "minus1_missing"

            return result


        result[
            "value_numeric"
        ] = numeric

        result[
            "parser_status"
        ] = "numeric"

        return result


    # -------------------------------------------------------------------------
    # Excel-formatted numeric accidentally read as date/time
    #
    # Same recovery strategy as SW.
    # -------------------------------------------------------------------------

    if isinstance(
        value,
        (
            datetime,
            date,
            time
        )
    ):

        try:

            recovered = float(
                to_excel(
                    value
                )
            )


            result[
                "value_numeric"
            ] = recovered

            result[
                "parser_status"
            ] = "excel_numeric_recovered"

            return result


        except Exception:

            pass


    # -------------------------------------------------------------------------
    # Text
    # -------------------------------------------------------------------------

    text = str(
        value
    ).strip()


    result[
        "raw_text"
    ] = text


    text_lower = (
        text.lower()
    )


    # -------------------------------------------------------------------------
    # Missing text
    # -------------------------------------------------------------------------

    if text_lower in MISSING_TEXT:

        result[
            "is_missing"
        ] = True

        result[
            "parser_status"
        ] = "missing_text"

        return result


    # -------------------------------------------------------------------------
    # String "-1"
    # -------------------------------------------------------------------------

    if text_lower in {
        "-1",
        "-1.0"
    }:

        result[
            "is_missing"
        ] = True

        result[
            "parser_status"
        ] = "minus1_missing"

        return result


    # -------------------------------------------------------------------------
    # Qualitative absence / normal state
    #
    # IMPORTANT:
    # observed = 0
    # NOT ND
    # NOT missing
    # -------------------------------------------------------------------------

    if text in QUALITATIVE_ABSENCE:

        result[
            "value_numeric"
        ] = 0.0

        result[
            "parser_status"
        ] = "qualitative_absence"

        return result


    # -------------------------------------------------------------------------
    # Conservative positive qualitative state
    # -------------------------------------------------------------------------

    if text in QUALITATIVE_PRESENCE:

        result[
            "value_numeric"
        ] = 1.0

        result[
            "parser_status"
        ] = "qualitative_presence"

        return result


    # -------------------------------------------------------------------------
    # ND form:
    # 0.03L
    # 5L
    # -------------------------------------------------------------------------

    match = ND_L_PATTERN.match(
        text
    )


    if match:

        lod = float(
            match.group(
                1
            )
        )


        if lod < 0:

            result[
                "is_missing"
            ] = True

            result[
                "parser_status"
            ] = "invalid_negative_lod"

            return result


        result[
            "is_nd"
        ] = True

        result[
            "lod"
        ] = lod

        result[
            "value_numeric"
        ] = (

            lod
            /
            ND_SUBSTITUTION_DIVISOR
        )

        result[
            "parser_status"
        ] = "nd_L"

        return result


    # -------------------------------------------------------------------------
    # ND form:
    # <0.03
    # ≤0.03
    # -------------------------------------------------------------------------

    match = LESS_THAN_PATTERN.match(
        text
    )


    if match:

        lod = float(
            match.group(
                1
            )
        )


        if lod < 0:

            result[
                "is_missing"
            ] = True

            result[
                "parser_status"
            ] = "invalid_negative_lod"

            return result


        result[
            "is_nd"
        ] = True

        result[
            "lod"
        ] = lod

        result[
            "value_numeric"
        ] = (

            lod
            /
            ND_SUBSTITUTION_DIVISOR
        )

        result[
            "parser_status"
        ] = "nd_less_than"

        return result


    # -------------------------------------------------------------------------
    # Right-censored:
    # >24000
    #
    # Retain stated lower bound.
    # -------------------------------------------------------------------------

    match = GREATER_THAN_PATTERN.match(
        text
    )


    if match:

        lower_bound = float(
            match.group(
                1
            )
        )


        result[
            "value_numeric"
        ] = lower_bound

        result[
            "is_right_censored"
        ] = True

        result[
            "parser_status"
        ] = "right_censored"

        return result


    # -------------------------------------------------------------------------
    # Ordinary numeric string
    # -------------------------------------------------------------------------

    match = NUMBER_PATTERN.match(
        text
    )


    if match:

        numeric = float(
            match.group(
                1
            )
        )


        if np.isclose(
            numeric,
            -1.0
        ):

            result[
                "is_missing"
            ] = True

            result[
                "parser_status"
            ] = "minus1_missing"

            return result


        result[
            "value_numeric"
        ] = numeric

        result[
            "parser_status"
        ] = "numeric_text"

        return result


    # -------------------------------------------------------------------------
    # Generic ND tokens without LOD
    #
    # They are recognized as ND but cannot receive LOD/2.
    # Flag them as missing numerically so they are visible in QC.
    # -------------------------------------------------------------------------

    if text_lower in {

        "nd",
        "n.d.",
        "未检出",
        "未检",
        "低于检出限"

    }:

        result[
            "is_nd"
        ] = True

        result[
            "is_missing"
        ] = True

        result[
            "parser_status"
        ] = "nd_without_lod"

        return result


    # -------------------------------------------------------------------------
    # Anything else
    # -------------------------------------------------------------------------

    result[
        "is_missing"
    ] = True

    result[
        "parser_status"
    ] = "unparsed"

    return result


# =============================================================================
# 16. PARSE WHOLE DATASET
# =============================================================================

def parse_indicator_matrix(
    data,
    dataset_label
):


    numeric_df = pd.DataFrame(
        index=data.index
    )


    nd_df = pd.DataFrame(
        index=data.index
    )


    lod_df = pd.DataFrame(
        index=data.index
    )


    right_censored_df = pd.DataFrame(
        index=data.index
    )


    qc_rows = []

    unparsed_rows = []


    for indicator in CANDIDATE_INDICATORS:


        numeric_values = []

        nd_values = []

        lod_values = []

        right_values = []

        statuses = []


        for row_idx, value in data[
            indicator
        ].items():


            parsed = (
                parse_groundwater_cell(
                    value
                )
            )


            numeric_values.append(
                parsed[
                    "value_numeric"
                ]
            )


            nd_values.append(
                parsed[
                    "is_nd"
                ]
            )


            lod_values.append(
                parsed[
                    "lod"
                ]
            )


            right_values.append(
                parsed[
                    "is_right_censored"
                ]
            )


            statuses.append(
                parsed[
                    "parser_status"
                ]
            )


            if parsed[
                "parser_status"
            ] == "unparsed":

                unparsed_rows.append({

                    "dataset":
                        dataset_label,

                    "record_id":
                        data.loc[
                            row_idx,
                            "record_id"
                        ],

                    "indicator":
                        indicator,

                    "raw_value":
                        value
                })


        numeric_df[
            indicator
        ] = numeric_values


        nd_df[
            indicator
        ] = nd_values


        lod_df[
            indicator
        ] = lod_values


        right_censored_df[
            indicator
        ] = right_values


        status_series = pd.Series(
            statuses
        )


        counts = (
            status_series
            .value_counts(
                dropna=False
            )
        )


        for status, count in counts.items():

            qc_rows.append({

                "dataset":
                    dataset_label,

                "indicator":
                    indicator,

                "parser_status":
                    status,

                "N":
                    int(
                        count
                    )
            })


    return {

        "numeric":
            numeric_df,

        "nd":
            nd_df.astype(bool),

        "lod":
            lod_df,

        "right_censored":
            right_censored_df.astype(bool),

        "parser_qc":
            pd.DataFrame(
                qc_rows
            ),

        "unparsed":
            pd.DataFrame(
                unparsed_rows
            )
    }


# =============================================================================
# 17. PARSE DEVELOPMENT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "PARSE DEVELOPMENT 2021-2024"
)

print(
    "=" * 80
)


dev_parsed = (
    parse_indicator_matrix(
        dev_raw,
        "Development_2021_2024"
    )
)


# =============================================================================
# 18. PARSE 2025
#
# IMPORTANT:
# Parsed only for future frozen processing/QC.
# NOT used in eligibility decisions.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "PARSE INDEPENDENT 2025"
)

print(
    "=" * 80
)


test_parsed = (
    parse_indicator_matrix(
        test_raw,
        "Independent_2025"
    )
)


# =============================================================================
# 19. NEAR-ZERO VARIANCE FUNCTION
# =============================================================================

def near_zero_variance(
    series
):

    x = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()


    n = len(
        x
    )


    if n == 0:

        return True, np.nan, 0, np.nan


    counts = (
        x.value_counts(
            dropna=False
        )
    )


    n_unique = (
        len(
            counts
        )
    )


    dominant_frequency = (

        counts.iloc[
            0
        ]

        /

        n
    )


    unique_ratio = (

        n_unique
        /
        n
    )


    # -------------------------------------------------------------------------
    # Exact zero variance
    # -------------------------------------------------------------------------

    if n_unique <= 1:

        return (
            True,
            dominant_frequency,
            n_unique,
            unique_ratio
        )


    # -------------------------------------------------------------------------
    # Near-zero variance
    # -------------------------------------------------------------------------

    nzv = (

        dominant_frequency
        >=
        NZV_DOMINANT_FREQ

        and

        unique_ratio
        <=
        NZV_UNIQUE_RATIO
    )


    return (
        bool(
            nzv
        ),
        dominant_frequency,
        n_unique,
        unique_ratio
    )


# =============================================================================
# 20. INFORMATION ELIGIBILITY
#
# CRITICAL:
# ONLY DEVELOPMENT DATA HERE.
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "INFORMATION-ELIGIBILITY SCREENING — DEVELOPMENT ONLY"
)

print(
    "=" * 80
)


eligibility_rows = []


for indicator in CANDIDATE_INDICATORS:


    raw_col = (
        dev_raw[
            indicator
        ]
    )


    numeric_col = (
        dev_parsed[
            "numeric"
        ][
            indicator
        ]
    )


    nd_col = (
        dev_parsed[
            "nd"
        ][
            indicator
        ]
    )


    # -------------------------------------------------------------------------
    # Missing is defined from parsed numerical availability.
    #
    # ND with known LOD is NOT missing because LOD/2 is available.
    # "无" qualitative valid state is also NOT missing.
    # -------------------------------------------------------------------------

    missing_rate = (
        numeric_col
        .isna()
        .mean()
    )


    nd_rate = (
        nd_col.mean()
    )


    nzv, dominant_freq, n_unique, unique_ratio = (
        near_zero_variance(
            numeric_col
        )
    )


    exclude_missing = (
        missing_rate
        >
        MISSING_THRESHOLD
    )


    exclude_nd = (
        nd_rate
        >=
        ND_THRESHOLD
    )


    exclude_nzv = (
        nzv
    )


    eligible = not (

        exclude_missing
        or
        exclude_nd
        or
        exclude_nzv
    )


    exclusion_reasons = []


    if exclude_missing:

        exclusion_reasons.append(
            "Missing>30%"
        )


    if exclude_nd:

        exclusion_reasons.append(
            "ND>=95%"
        )


    if exclude_nzv:

        exclusion_reasons.append(
            "Near-zero variance"
        )


    eligibility_rows.append({

        "indicator":
            indicator,

        "Development_N":
            len(
                dev_raw
            ),

        "Missing_N":
            int(
                numeric_col
                .isna()
                .sum()
            ),

        "Missing_pct":
            100
            * missing_rate,

        "ND_N":
            int(
                nd_col.sum()
            ),

        "ND_pct":
            100
            * nd_rate,

        "Nonmissing_N":
            int(
                numeric_col
                .notna()
                .sum()
            ),

        "N_unique_numeric":
            n_unique,

        "Unique_ratio":
            unique_ratio,

        "Dominant_value_frequency":
            dominant_freq,

        "Near_zero_variance":
            exclude_nzv,

        "Exclude_missing":
            exclude_missing,

        "Exclude_ND":
            exclude_nd,

        "Exclude_NZV":
            exclude_nzv,

        "Information_eligible":
            eligible,

        "Exclusion_reason":
            (
                " | ".join(
                    exclusion_reasons
                )

                if len(
                    exclusion_reasons
                ) > 0

                else ""
            )
    })


eligibility = pd.DataFrame(
    eligibility_rows
)


# =============================================================================
# 21. FREEZE INFORMATION-ELIGIBLE SET
# =============================================================================

ELIGIBLE_INDICATORS = (

    eligibility.loc[
        eligibility[
            "Information_eligible"
        ],
        "indicator"
    ]

    .tolist()
)


EXCLUDED_INDICATORS = (

    eligibility.loc[
        ~eligibility[
            "Information_eligible"
        ],
        "indicator"
    ]

    .tolist()
)


print(
    f"\nEligible = "
    f"{len(ELIGIBLE_INDICATORS)}"
    f"/"
    f"{len(CANDIDATE_INDICATORS)}"
)


print(
    "\n"
    + "=" * 80
)

print(
    "FROZEN U_information-eligible^GW"
)

print(
    "=" * 80
)


for i, indicator in enumerate(
    ELIGIBLE_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


print(
    "\nExcluded indicators:"
)


print(

    eligibility.loc[
        ~eligibility[
            "Information_eligible"
        ],
        [
            "indicator",
            "Missing_pct",
            "ND_pct",
            "Near_zero_variance",
            "Exclusion_reason"
        ]
    ]

    .to_string(
        index=False
    )
)


# =============================================================================
# 22. PARSER QC SUMMARY
# =============================================================================

def parser_summary(
    parsed,
    label
):

    qc = (
        parsed[
            "parser_qc"
        ]
    )


    totals = {

        "dataset":
            label,

        "N_cells":
            int(
                len(
                    CANDIDATE_INDICATORS
                )
                *
                (
                    len(
                        dev_raw
                    )

                    if label.startswith(
                        "Development"
                    )

                    else len(
                        test_raw
                    )
                )
            ),

        "Excel_numeric_recovered":
            int(

                qc.loc[
                    qc[
                        "parser_status"
                    ]
                    .eq(
                        "excel_numeric_recovered"
                    ),
                    "N"
                ].sum()
            ),

        "ND_with_LOD":
            int(

                qc.loc[
                    qc[
                        "parser_status"
                    ]
                    .isin(
                        [
                            "nd_L",
                            "nd_less_than"
                        ]
                    ),
                    "N"
                ].sum()
            ),

        "Qualitative_absence":
            int(

                qc.loc[
                    qc[
                        "parser_status"
                    ]
                    .eq(
                        "qualitative_absence"
                    ),
                    "N"
                ].sum()
            ),

        "Right_censored":
            int(

                qc.loc[
                    qc[
                        "parser_status"
                    ]
                    .eq(
                        "right_censored"
                    ),
                    "N"
                ].sum()
            ),

        "Unparsed":
            int(

                qc.loc[
                    qc[
                        "parser_status"
                    ]
                    .eq(
                        "unparsed"
                    ),
                    "N"
                ].sum()
            )
    }


    return totals


parser_global = pd.DataFrame(
    [
        parser_summary(
            dev_parsed,
            "Development_2021_2024"
        ),

        parser_summary(
            test_parsed,
            "Independent_2025"
        )
    ]
)


print(
    "\n"
    + "=" * 80
)

print(
    "PARSER QC"
)

print(
    "=" * 80
)


print(
    parser_global.to_string(
        index=False
    )
)


# =============================================================================
# 23. UNPARSED QC
# =============================================================================

unparsed_all = pd.concat(

    [
        dev_parsed[
            "unparsed"
        ],

        test_parsed[
            "unparsed"
        ]
    ],

    ignore_index=True
)


if len(
    unparsed_all
) > 0:

    print(
        "\nWARNING:"
    )


    print(
        f"Unparsed cells = "
        f"{len(unparsed_all)}"
    )


    print(
        "\nFirst 30:"
    )


    print(
        unparsed_all
        .head(
            30
        )
        .to_string(
            index=False
        )
    )


else:

    print(
        "\nRemaining unparsed cells = 0"
    )


# =============================================================================
# 24. METADATA TABLES
# =============================================================================

META_OUTPUT_COLS = [

    c

    for c in raw.columns

    if c not in CANDIDATE_INDICATORS
]


dev_metadata = (
    dev_raw[
        META_OUTPUT_COLS
    ]
    .copy()
)


test_metadata = (
    test_raw[
        META_OUTPUT_COLS
    ]
    .copy()
)


# =============================================================================
# 25. ADD RECORD ID TO PARSED MATRICES
# =============================================================================

X_dev = (
    dev_parsed[
        "numeric"
    ]
    .copy()
)


X_dev.insert(
    0,
    "record_id",
    dev_raw[
        "record_id"
    ].values
)


X_2025 = (
    test_parsed[
        "numeric"
    ]
    .copy()
)


X_2025.insert(
    0,
    "record_id",
    test_raw[
        "record_id"
    ].values
)


# =============================================================================
# ND matrices
# =============================================================================

ND_dev = (
    dev_parsed[
        "nd"
    ]
    .copy()
)


ND_dev.insert(
    0,
    "record_id",
    dev_raw[
        "record_id"
    ].values
)


ND_2025 = (
    test_parsed[
        "nd"
    ]
    .copy()
)


ND_2025.insert(
    0,
    "record_id",
    test_raw[
        "record_id"
    ].values
)


# =============================================================================
# LOD matrices
# =============================================================================

LOD_dev = (
    dev_parsed[
        "lod"
    ]
    .copy()
)


LOD_dev.insert(
    0,
    "record_id",
    dev_raw[
        "record_id"
    ].values
)


LOD_2025 = (
    test_parsed[
        "lod"
    ]
    .copy()
)


LOD_2025.insert(
    0,
    "record_id",
    test_raw[
        "record_id"
    ].values
)


# =============================================================================
# 26. ELIGIBLE-ONLY MATRICES
# =============================================================================

X_dev_eligible = (
    X_dev[
        [
            "record_id"
        ]
        + ELIGIBLE_INDICATORS
    ]
    .copy()
)


X_2025_eligible = (
    X_2025[
        [
            "record_id"
        ]
        + ELIGIBLE_INDICATORS
    ]
    .copy()
)


# =============================================================================
# 27. YEAR SUMMARY
# =============================================================================

year_summary = (

    raw[
        "年份"
    ]

    .value_counts()

    .sort_index()

    .rename_axis(
        "year"
    )

    .reset_index(
        name="N"
    )
)


# =============================================================================
# 28. SOURCE SUMMARY
# =============================================================================

source_summary_dev = (

    dev_raw

    .groupby(
        "水源地名称",
        dropna=False
    )

    .agg(

        N=(
            "record_id",
            "size"
        ),

        first_year=(
            "年份",
            "min"
        ),

        last_year=(
            "年份",
            "max"
        )
    )

    .reset_index()
)


# =============================================================================
# 29. METHODS CONFIG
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
                "Development period",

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
                "Candidate range",

            "value":
                (
                    f"{FIRST_INDICATOR} "
                    f"through "
                    f"{LAST_INDICATOR}"
                )
        },

        {
            "item":
                "Candidate N",

            "value":
                len(
                    CANDIDATE_INDICATORS
                )
        },

        {
            "item":
                "Eligibility data",

            "value":
                (
                    "2021-2024 development only"
                )
        },

        {
            "item":
                "Missing exclusion",

            "value":
                (
                    f"> "
                    f"{100*MISSING_THRESHOLD:.0f}%"
                )
        },

        {
            "item":
                "ND exclusion",

            "value":
                (
                    f">= "
                    f"{100*ND_THRESHOLD:.0f}%"
                )
        },

        {
            "item":
                "ND substitution",

            "value":
                "LOD/2"
        },

        {
            "item":
                "Near-zero variance",

            "value":
                (
                    "one unique value OR "
                    f"dominant frequency >= "
                    f"{100*NZV_DOMINANT_FREQ:.0f}% "
                    f"and unique ratio <= "
                    f"{100*NZV_UNIQUE_RATIO:.0f}%"
                )
        },

        {
            "item":
                "Qualitative '无'",

            "value":
                (
                    "Valid observed absence = 0; "
                    "not missing and not ND"
                )
        },

        {
            "item":
                "Eligible N",

            "value":
                len(
                    ELIGIBLE_INDICATORS
                )
        },

        {
            "item":
                "2025 role",

            "value":
                (
                    "Parsed/QC only; "
                    "not used in eligibility"
                )
        }
    ]
)


# =============================================================================
# 30. WRITE OUTPUT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE GW SCREENING OUTPUT"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    eligibility.to_excel(
        writer,
        sheet_name="Eligibility",
        index=False
    )


    pd.DataFrame({

        "indicator":
            ELIGIBLE_INDICATORS

    }).to_excel(

        writer,
        sheet_name="Eligible_indicators",
        index=False
    )


    eligibility.loc[
        ~eligibility[
            "Information_eligible"
        ]
    ].to_excel(

        writer,
        sheet_name="Excluded_indicators",
        index=False
    )


    dev_metadata.to_excel(
        writer,
        sheet_name="Dev_metadata",
        index=False
    )


    test_metadata.to_excel(
        writer,
        sheet_name="Test_metadata",
        index=False
    )


    X_dev.to_excel(
        writer,
        sheet_name="X_dev_all",
        index=False
    )


    X_2025.to_excel(
        writer,
        sheet_name="X_2025_all",
        index=False
    )


    X_dev_eligible.to_excel(
        writer,
        sheet_name="X_dev_eligible",
        index=False
    )


    X_2025_eligible.to_excel(
        writer,
        sheet_name="X_2025_eligible",
        index=False
    )


    ND_dev.to_excel(
        writer,
        sheet_name="ND_dev",
        index=False
    )


    ND_2025.to_excel(
        writer,
        sheet_name="ND_2025",
        index=False
    )


    LOD_dev.to_excel(
        writer,
        sheet_name="LOD_dev",
        index=False
    )


    LOD_2025.to_excel(
        writer,
        sheet_name="LOD_2025",
        index=False
    )


    dev_parsed[
        "parser_qc"
    ].to_excel(

        writer,
        sheet_name="Parser_QC_dev",
        index=False
    )


    test_parsed[
        "parser_qc"
    ].to_excel(

        writer,
        sheet_name="Parser_QC_2025",
        index=False
    )


    parser_global.to_excel(
        writer,
        sheet_name="Parser_QC_global",
        index=False
    )


    unparsed_all.to_excel(
        writer,
        sheet_name="Unparsed_QC",
        index=False
    )


    year_summary.to_excel(
        writer,
        sheet_name="Year_summary",
        index=False
    )


    source_summary_dev.to_excel(
        writer,
        sheet_name="Source_summary_dev",
        index=False
    )
    date_qc.to_excel(
        writer,
        sheet_name="Sampling_date_QC",
        index=False
    )

    methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 31. CSV EXPORTS
# =============================================================================

eligibility.to_csv(

    OUTPUT_DIR
    / "GW_01_eligibility.csv",

    index=False,

    encoding="utf-8-sig"
)


pd.DataFrame({

    "indicator":
        ELIGIBLE_INDICATORS

}).to_csv(

    OUTPUT_DIR
    / "GW_01_information_eligible_indicators.csv",

    index=False,

    encoding="utf-8-sig"
)


# =============================================================================
# 32. FINAL REPORT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "GW STAGE 1 COMPLETED"
)

print(
    "=" * 80
)


print(
    f"\nDevelopment records: "
    f"{len(dev_raw)}"
)


print(
    f"Independent 2025 records: "
    f"{len(test_raw)}"
)


print(
    f"\nCandidate indicators: "
    f"{len(CANDIDATE_INDICATORS)}"
)


print(
    f"Information-eligible indicators: "
    f"{len(ELIGIBLE_INDICATORS)}"
)


print(
    f"Excluded indicators: "
    f"{len(EXCLUDED_INDICATORS)}"
)


print(
    "\nFrozen U_information-eligible^GW:"
)


for i, indicator in enumerate(
    ELIGIBLE_INDICATORS,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


print(
    "\nParser QC:"
)


print(
    parser_global.to_string(
        index=False
    )
)


print(
    "\nMain output:"
)


print(
    OUTPUT_FILE
)
