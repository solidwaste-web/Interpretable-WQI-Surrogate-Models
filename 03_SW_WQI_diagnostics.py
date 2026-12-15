# -*- coding: utf-8 -*-

"""
03_SW_WQI_diagnostics.py
============================================================

Diagnostics for Primary Surface-Water Reference WQI

Purpose
-------
This script DOES NOT modify the WQI.

It evaluates whether the frozen Primary SW Reference WQI has
reasonable internal structure.

Main questions
--------------
A. Are individual q_ij sub-index distributions reasonable?

B. Is the equal-weight quadratic WQI actually dominated by
   one or a few indicators?

C. Are there systematic differences between:
       - years
       - river vs lake/reservoir
       - development vs 2025

D. Which indicators most frequently dominate individual
   sample-level WQI degradation?

E. Are high-ND indicators mechanically influencing the WQI?

Inputs
------
SW_02_reference_WQI_primary.xlsx

Outputs
-------
SW_03_WQI_diagnostics.xlsx

Figures:
    SW_03_F01_WQI_distribution.png
    SW_03_F02_parameter_mean_q.png
    SW_03_F03_parameter_contribution.png
    SW_03_F04_top_contributor_frequency.png
    SW_03_F05_WQI_by_year.png
    SW_03_F06_WQI_by_water_type.png

Important
---------
2025 is used ONLY for diagnostic comparison.
No selection or transformation is fitted using 2025.
"""


from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt


# ============================================================
# 0. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "SW_WQI_outputs"
    / "SW_02_reference_WQI_primary.xlsx"
)

OUTPUT_DIR = (
    BASE_DIR
    / "SW_WQI_outputs"
)

FIGURE_DIR = (
    OUTPUT_DIR
    / "figures"
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "SW_03_WQI_diagnostics.xlsx"
)


# ------------------------------------------------------------
# Numerical tolerance
# ------------------------------------------------------------

EPS = 1e-10


# ------------------------------------------------------------
# Diagnostic warning thresholds
#
# These do NOT alter the WQI.
# They are only flags for interpretation.
# ------------------------------------------------------------

FLAG_Q_ZERO_RATE = 0.25

FLAG_Q100_RATE = 0.80

FLAG_CONTRIBUTION_SHARE = 0.25

FLAG_ND_RATE = 0.90

FLAG_MEDIAN_Q_LOW = 40

FLAG_EFFECTIVE_N_LOW = 3


# ============================================================
# 1. READ WORKBOOK
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "READ PRIMARY SW-WQI WORKBOOK"
)

print(
    "=" * 78
)


if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Input file not found:\n"
        f"{INPUT_FILE}"
    )


xls = pd.ExcelFile(
    INPUT_FILE
)


required_sheets = [

    "WQI_dev",
    "WQI_2025",

    "Q_dev",
    "Q_2025",

    "SqContribution_dev",
    "SqContribution_2025",

    "ContributionPct_dev",
    "ContributionPct_2025",

    "Parameter_QC",
    "Primary_parameters"
]


missing_sheets = [

    s
    for s in required_sheets

    if s not in xls.sheet_names
]


if missing_sheets:

    raise ValueError(
        "Missing required sheets: "
        + ", ".join(
            missing_sheets
        )
    )


wqi_dev = pd.read_excel(
    INPUT_FILE,
    sheet_name="WQI_dev"
)

wqi_test = pd.read_excel(
    INPUT_FILE,
    sheet_name="WQI_2025"
)


q_dev_raw = pd.read_excel(
    INPUT_FILE,
    sheet_name="Q_dev"
)

q_test_raw = pd.read_excel(
    INPUT_FILE,
    sheet_name="Q_2025"
)


sq_dev_raw = pd.read_excel(
    INPUT_FILE,
    sheet_name="SqContribution_dev"
)

sq_test_raw = pd.read_excel(
    INPUT_FILE,
    sheet_name="SqContribution_2025"
)


pct_dev_raw = pd.read_excel(
    INPUT_FILE,
    sheet_name="ContributionPct_dev"
)

pct_test_raw = pd.read_excel(
    INPUT_FILE,
    sheet_name="ContributionPct_2025"
)


parameter_qc = pd.read_excel(
    INPUT_FILE,
    sheet_name="Parameter_QC"
)

primary_table = pd.read_excel(
    INPUT_FILE,
    sheet_name="Primary_parameters"
)


print(
    f"Development N = {len(wqi_dev)}"
)

print(
    f"2025 N = {len(wqi_test)}"
)


# ============================================================
# 2. EXTRACT PARAMETER NAMES
# ============================================================

primary_parameters = (

    primary_table[
        "parameter"
    ]
    .dropna()
    .astype(str)
    .tolist()
)


P = len(
    primary_parameters
)


print(
    f"Primary WQI parameters = {P}"
)


if P == 0:

    raise ValueError(
        "No Primary WQI parameters found."
    )


# ============================================================
# 3. CLEAN MATRIX COLUMN NAMES
# ============================================================

def extract_matrix(
    df,
    prefix,
    parameters
):
    """
    Convert columns such as:

        q_总磷
        q_氨氮

    back to:

        总磷
        氨氮
    """

    if "record_id" not in df.columns:

        raise ValueError(
            "Matrix sheet missing record_id."
        )


    matrix = pd.DataFrame(
        index=df.index
    )


    for parameter in parameters:

        col = (
            f"{prefix}_{parameter}"
        )


        if col not in df.columns:

            raise KeyError(
                f"Expected column not found: "
                f"{col}"
            )


        matrix[
            parameter
        ] = pd.to_numeric(
            df[
                col
            ],
            errors="coerce"
        )


    matrix.index = (
        df[
            "record_id"
        ]
        .astype(str)
    )


    return matrix


Q_dev = extract_matrix(
    q_dev_raw,
    "q",
    primary_parameters
)


Q_test = extract_matrix(
    q_test_raw,
    "q",
    primary_parameters
)


SQ_dev = extract_matrix(
    sq_dev_raw,
    "sq_contrib",
    primary_parameters
)


SQ_test = extract_matrix(
    sq_test_raw,
    "sq_contrib",
    primary_parameters
)


PCT_dev = extract_matrix(
    pct_dev_raw,
    "contrib_pct",
    primary_parameters
)


PCT_test = extract_matrix(
    pct_test_raw,
    "contrib_pct",
    primary_parameters
)


# ============================================================
# 4. MATRIX QC
# ============================================================

for name, matrix in [

    ("Q_dev", Q_dev),
    ("Q_2025", Q_test),

    ("SQ_dev", SQ_dev),
    ("SQ_2025", SQ_test),

    ("PCT_dev", PCT_dev),
    ("PCT_2025", PCT_test)
]:

    if (
        matrix
        .isna()
        .any()
        .any()
    ):

        raise ValueError(
            f"{name} contains missing values."
        )


if (
    (Q_dev < 0).any().any()
    or
    (Q_dev > 100).any().any()
):

    raise ValueError(
        "Development q values outside [0,100]."
    )


if (
    (Q_test < 0).any().any()
    or
    (Q_test > 100).any().any()
):

    raise ValueError(
        "2025 q values outside [0,100]."
    )


# ============================================================
# 5. PARAMETER-LEVEL Q DISTRIBUTIONS
# ============================================================

def summarize_q(
    Q,
    dataset_name
):

    rows = []


    for parameter in Q.columns:

        x = (
            Q[
                parameter
            ]
            .astype(float)
        )


        rows.append({

            "dataset":
                dataset_name,

            "parameter":
                parameter,

            "N":
                len(x),

            "mean_q":
                x.mean(),

            "sd_q":
                x.std(),

            "min_q":
                x.min(),

            "q05":
                x.quantile(
                    0.05
                ),

            "q25":
                x.quantile(
                    0.25
                ),

            "median_q":
                x.median(),

            "q75":
                x.quantile(
                    0.75
                ),

            "q95":
                x.quantile(
                    0.95
                ),

            "max_q":
                x.max(),

            "N_q0":
                (
                    x <= EPS
                ).sum(),

            "pct_q0":
                100
                * (
                    x <= EPS
                ).mean(),

            "N_q100":
                (
                    x
                    >=
                    100 - EPS
                ).sum(),

            "pct_q100":
                100
                * (
                    x
                    >=
                    100 - EPS
                ).mean(),

            "pct_q_lt20":
                100
                * (
                    x < 20
                ).mean(),

            "pct_q_lt40":
                100
                * (
                    x < 40
                ).mean(),

            "pct_q_lt60":
                100
                * (
                    x < 60
                ).mean(),

            "pct_q_lt80":
                100
                * (
                    x < 80
                ).mean()
        })


    return pd.DataFrame(
        rows
    )


q_summary_dev = summarize_q(
    Q_dev,
    "Development"
)


q_summary_test = summarize_q(
    Q_test,
    "Independent_test"
)


q_summary_all = pd.concat(
    [
        q_summary_dev,
        q_summary_test
    ],
    ignore_index=True
)


# ============================================================
# 6. OVERALL PARAMETER CONTRIBUTIONS
# ============================================================

def summarize_contribution(
    SQ,
    PCT,
    dataset_name
):

    total_sq = (
        SQ
        .sum(
            axis=0
        )
    )


    grand_total = (
        total_sq.sum()
    )


    rows = []


    for parameter in SQ.columns:

        sq = (
            SQ[
                parameter
            ]
            .astype(float)
        )


        pct = (
            PCT[
                parameter
            ]
            .astype(float)
        )


        overall_share = (

            100
            * total_sq[
                parameter
            ]
            / grand_total

            if grand_total > 0

            else 0
        )


        rows.append({

            "dataset":
                dataset_name,

            "parameter":
                parameter,

            "mean_squared_contribution":
                sq.mean(),

            "median_squared_contribution":
                sq.median(),

            "total_squared_contribution":
                sq.sum(),

            "overall_contribution_pct":
                overall_share,

            "mean_sample_contribution_pct":
                pct.mean(),

            "median_sample_contribution_pct":
                pct.median(),

            "q95_sample_contribution_pct":
                pct.quantile(
                    0.95
                ),

            "max_sample_contribution_pct":
                pct.max()
        })


    out = pd.DataFrame(
        rows
    )


    out = out.sort_values(
        "overall_contribution_pct",
        ascending=False
    ).reset_index(
        drop=True
    )


    out[
        "contribution_rank"
    ] = (
        np.arange(
            1,
            len(out) + 1
        )
    )


    return out


contrib_dev = summarize_contribution(
    SQ_dev,
    PCT_dev,
    "Development"
)


contrib_test = summarize_contribution(
    SQ_test,
    PCT_test,
    "Independent_test"
)


contrib_all = pd.concat(
    [
        contrib_dev,
        contrib_test
    ],
    ignore_index=True
)


# ============================================================
# 7. SAMPLE-LEVEL DOMINANCE
# ============================================================

def sample_dominance(
    PCT,
    metadata,
    dataset_name
):

    rows = []


    for record_id in PCT.index:

        values = (
            PCT.loc[
                record_id
            ]
            .astype(float)
            .sort_values(
                ascending=False
            )
        )


        shares = (
            values.to_numpy()
            / 100
        )


        hhi = (
            np.square(
                shares
            )
            .sum()
        )


        effective_n = (

            1 / hhi

            if hhi > 0

            else np.nan
        )


        top1_parameter = (
            values.index[0]
        )


        top1_pct = (
            values.iloc[0]
        )


        top2_parameter = (
            values.index[1]
            if len(values) >= 2
            else np.nan
        )


        top2_pct = (
            values.iloc[1]
            if len(values) >= 2
            else np.nan
        )


        top3_parameter = (
            values.index[2]
            if len(values) >= 3
            else np.nan
        )


        top3_pct = (
            values.iloc[2]
            if len(values) >= 3
            else np.nan
        )


        top3_cumulative = (
            values.iloc[
                :3
            ].sum()
        )


        rows.append({

            "record_id":
                record_id,

            "dataset":
                dataset_name,

            "top1_parameter":
                top1_parameter,

            "top1_contribution_pct":
                top1_pct,

            "top2_parameter":
                top2_parameter,

            "top2_contribution_pct":
                top2_pct,

            "top3_parameter":
                top3_parameter,

            "top3_contribution_pct":
                top3_pct,

            "top3_cumulative_pct":
                top3_cumulative,

            "contribution_HHI":
                hhi,

            "effective_number_of_contributors":
                effective_n,

            "N_contributors_ge_10pct":
                (
                    values >= 10
                ).sum(),

            "N_contributors_ge_5pct":
                (
                    values >= 5
                ).sum()
        })


    out = pd.DataFrame(
        rows
    )


    meta_cols = [

        "record_id",
        "年份",
        "水源地类型",
        "水源地名称",
        "水质类别",
        "WQI"
    ]


    meta_cols = [

        c
        for c in meta_cols

        if c in metadata.columns
    ]


    out = out.merge(
        metadata[
            meta_cols
        ],
        on="record_id",
        how="left"
    )


    return out


dominance_dev = sample_dominance(
    PCT_dev,
    wqi_dev,
    "Development"
)


dominance_test = sample_dominance(
    PCT_test,
    wqi_test,
    "Independent_test"
)


dominance_all = pd.concat(
    [
        dominance_dev,
        dominance_test
    ],
    ignore_index=True
)


# ============================================================
# 8. TOP CONTRIBUTOR FREQUENCY
# ============================================================

def top_contributor_frequency(
    dominance,
    dataset_name
):

    counts = (

        dominance[
            "top1_parameter"
        ]
        .value_counts()
        .rename_axis(
            "parameter"
        )
        .reset_index(
            name="N_top1"
        )
    )


    counts[
        "pct_samples"
    ] = (
        100
        * counts[
            "N_top1"
        ]
        / len(
            dominance
        )
    )


    counts[
        "dataset"
    ] = (
        dataset_name
    )


    counts[
        "rank"
    ] = (
        np.arange(
            1,
            len(counts) + 1
        )
    )


    return counts


topfreq_dev = top_contributor_frequency(
    dominance_dev,
    "Development"
)


topfreq_test = top_contributor_frequency(
    dominance_test,
    "Independent_test"
)


topfreq_all = pd.concat(
    [
        topfreq_dev,
        topfreq_test
    ],
    ignore_index=True
)


# ============================================================
# 9. WQI SUMMARY FUNCTIONS
# ============================================================

def wqi_summary(
    data,
    group_columns
):

    rows = []


    grouped = (
        data.groupby(
            group_columns,
            dropna=False
        )
    )


    for key, g in grouped:

        if not isinstance(
            key,
            tuple
        ):

            key = (
                key,
            )


        x = pd.to_numeric(
            g[
                "WQI"
            ],
            errors="coerce"
        ).dropna()


        row = {

            col:
                value

            for col, value
            in zip(
                group_columns,
                key
            )
        }


        row.update({

            "N":
                len(x),

            "mean_WQI":
                x.mean(),

            "sd_WQI":
                x.std(),

            "min_WQI":
                x.min(),

            "q05_WQI":
                x.quantile(
                    0.05
                ),

            "q25_WQI":
                x.quantile(
                    0.25
                ),

            "median_WQI":
                x.median(),

            "q75_WQI":
                x.quantile(
                    0.75
                ),

            "q95_WQI":
                x.quantile(
                    0.95
                ),

            "max_WQI":
                x.max()
        })


        rows.append(
            row
        )


    return pd.DataFrame(
        rows
    )


combined_wqi = pd.concat(
    [

        wqi_dev.assign(
            dataset="Development"
        ),

        wqi_test.assign(
            dataset="Independent_test"
        )
    ],
    ignore_index=True
)


summary_dataset = wqi_summary(
    combined_wqi,
    [
        "dataset"
    ]
)


summary_year = wqi_summary(
    combined_wqi,
    [
        "年份"
    ]
)


summary_dataset_year = wqi_summary(
    combined_wqi,
    [
        "dataset",
        "年份"
    ]
)


summary_water_type = wqi_summary(
    combined_wqi,
    [
        "dataset",
        "水源地类型"
    ]
)


summary_year_type = wqi_summary(
    combined_wqi,
    [
        "年份",
        "水源地类型"
    ]
)


# ============================================================
# 10. PARAMETER DIAGNOSTICS BY WATER TYPE
# ============================================================

def q_by_water_type(
    Q,
    metadata,
    dataset_name
):

    # --------------------------------------------------------
    # IMPORTANT:
    # Q index is already record_id.
    #
    # Reset index explicitly so that record_id exists ONLY
    # as a normal column, avoiding ambiguity during merge.
    # --------------------------------------------------------

    temp = (
        Q.copy()
        .rename_axis("record_id")
        .reset_index()
    )


    meta = (
        metadata[
            [
                "record_id",
                "水源地类型"
            ]
        ]
        .copy()
    )


    # Ensure consistent type for merge key
    temp["record_id"] = (
        temp["record_id"]
        .astype(str)
    )

    meta["record_id"] = (
        meta["record_id"]
        .astype(str)
    )


    temp = temp.merge(
        meta,
        on="record_id",
        how="left",
        validate="one_to_one"
    )


    # QC: every record should have water-source type
    if (
        temp["水源地类型"]
        .isna()
        .any()
    ):

        n_missing = (
            temp["水源地类型"]
            .isna()
            .sum()
        )

        raise ValueError(
            f"{dataset_name}: "
            f"{n_missing} records failed "
            f"water-type merge."
        )


    rows = []


    for water_type, g in temp.groupby(
        "水源地类型",
        dropna=False
    ):

        for parameter in primary_parameters:

            x = pd.to_numeric(
                g[
                    parameter
                ],
                errors="coerce"
            )


            rows.append({

                "dataset":
                    dataset_name,

                "水源地类型":
                    water_type,

                "parameter":
                    parameter,

                "N":
                    x.notna().sum(),

                "mean_q":
                    x.mean(),

                "median_q":
                    x.median(),

                "sd_q":
                    x.std(),

                "min_q":
                    x.min(),

                "q25":
                    x.quantile(
                        0.25
                    ),

                "q75":
                    x.quantile(
                        0.75
                    ),

                "max_q":
                    x.max(),

                "pct_q_lt60":
                    100
                    * (
                        x < 60
                    ).mean(),

                "pct_q0":
                    100
                    * (
                        x <= EPS
                    ).mean(),

                "pct_q100":
                    100
                    * (
                        x >= 100 - EPS
                    ).mean()
            })


    return pd.DataFrame(
        rows
    )


q_type_dev = q_by_water_type(
    Q_dev,
    wqi_dev,
    "Development"
)


q_type_test = q_by_water_type(
    Q_test,
    wqi_test,
    "Independent_test"
)


q_type_all = pd.concat(
    [
        q_type_dev,
        q_type_test
    ],
    ignore_index=True
)


# ============================================================
# 11. CONTRIBUTION BY WATER TYPE
# ============================================================

def contribution_by_water_type(
    PCT,
    metadata,
    dataset_name
):

    # --------------------------------------------------------
    # PCT index is record_id.
    # Convert it into a normal column before merging.
    # --------------------------------------------------------

    temp = (
        PCT.copy()
        .rename_axis("record_id")
        .reset_index()
    )


    meta = (
        metadata[
            [
                "record_id",
                "水源地类型"
            ]
        ]
        .copy()
    )


    temp["record_id"] = (
        temp["record_id"]
        .astype(str)
    )

    meta["record_id"] = (
        meta["record_id"]
        .astype(str)
    )


    temp = temp.merge(
        meta,
        on="record_id",
        how="left",
        validate="one_to_one"
    )


    # QC
    if (
        temp["水源地类型"]
        .isna()
        .any()
    ):

        n_missing = (
            temp["水源地类型"]
            .isna()
            .sum()
        )

        raise ValueError(
            f"{dataset_name}: "
            f"{n_missing} records failed "
            f"water-type merge."
        )


    rows = []


    for water_type, g in temp.groupby(
        "水源地类型",
        dropna=False
    ):

        for parameter in primary_parameters:

            x = pd.to_numeric(
                g[
                    parameter
                ],
                errors="coerce"
            )


            rows.append({

                "dataset":
                    dataset_name,

                "水源地类型":
                    water_type,

                "parameter":
                    parameter,

                "N":
                    x.notna().sum(),

                "mean_sample_contribution_pct":
                    x.mean(),

                "median_sample_contribution_pct":
                    x.median(),

                "q75_sample_contribution_pct":
                    x.quantile(
                        0.75
                    ),

                "q95_sample_contribution_pct":
                    x.quantile(
                        0.95
                    ),

                "max_sample_contribution_pct":
                    x.max()
            })


    return pd.DataFrame(
        rows
    )

contrib_type_dev = contribution_by_water_type(
    PCT_dev,
    wqi_dev,
    "Development"
)


contrib_type_test = contribution_by_water_type(
    PCT_test,
    wqi_test,
    "Independent_test"
)


contrib_type_all = pd.concat(
    [
        contrib_type_dev,
        contrib_type_test
    ],
    ignore_index=True
)


# ============================================================
# 12. MERGE DEVELOPMENT PARAMETER QC
# ============================================================

dev_parameter_diagnostic = (

    q_summary_dev

    .merge(
        contrib_dev[
            [
                "parameter",
                "overall_contribution_pct",
                "mean_squared_contribution",
                "mean_sample_contribution_pct",
                "q95_sample_contribution_pct",
                "contribution_rank"
            ]
        ],
        on="parameter",
        how="left"
    )

    .merge(
        parameter_qc[
            [
                "parameter",
                "dev_N_ND",
                "dev_N_missing_imputed",
                "development_median"
            ]
        ],
        on="parameter",
        how="left"
    )
)


dev_parameter_diagnostic[
    "ND_rate"
] = (

    dev_parameter_diagnostic[
        "dev_N_ND"
    ]
    / len(
        wqi_dev
    )
)


dev_parameter_diagnostic[
    "ND_percent"
] = (

    100
    * dev_parameter_diagnostic[
        "ND_rate"
    ]
)


# ============================================================
# 13. DIAGNOSTIC FLAGS
# ============================================================

def create_flags(row):

    flags = []


    if (
        row[
            "pct_q0"
        ]
        / 100
        >= FLAG_Q_ZERO_RATE
    ):

        flags.append(
            "High_q0_fraction"
        )


    if (
        row[
            "pct_q100"
        ]
        / 100
        >= FLAG_Q100_RATE
    ):

        flags.append(
            "High_q100_fraction"
        )


    if (
        row[
            "overall_contribution_pct"
        ]
        / 100
        >= FLAG_CONTRIBUTION_SHARE
    ):

        flags.append(
            "High_WQI_contribution"
        )


    if (
        row[
            "ND_rate"
        ]
        >= FLAG_ND_RATE
    ):

        flags.append(
            "High_ND_rate"
        )


    if (
        row[
            "median_q"
        ]
        <= FLAG_MEDIAN_Q_LOW
    ):

        flags.append(
            "Low_median_q"
        )


    return (
        "; ".join(
            flags
        )
        if flags
        else ""
    )


dev_parameter_diagnostic[
    "diagnostic_flag"
] = (

    dev_parameter_diagnostic
    .apply(
        create_flags,
        axis=1
    )
)


dev_parameter_diagnostic[
    "flagged"
] = (

    dev_parameter_diagnostic[
        "diagnostic_flag"
    ]
    .ne(
        ""
    )
)


dev_parameter_diagnostic = (

    dev_parameter_diagnostic

    .sort_values(
        [
            "overall_contribution_pct",
            "mean_q"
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


# ============================================================
# 14. DOMINANCE SUMMARY
# ============================================================

def dominance_summary(
    dominance,
    dataset_name
):

    x = (
        dominance[
            "top1_contribution_pct"
        ]
        .astype(float)
    )


    e = (
        dominance[
            "effective_number_of_contributors"
        ]
        .astype(float)
    )


    top3 = (
        dominance[
            "top3_cumulative_pct"
        ]
        .astype(float)
    )


    return pd.DataFrame(
        [
            {

                "dataset":
                    dataset_name,

                "N":
                    len(dominance),

                "mean_top1_contribution_pct":
                    x.mean(),

                "median_top1_contribution_pct":
                    x.median(),

                "q95_top1_contribution_pct":
                    x.quantile(
                        0.95
                    ),

                "pct_samples_top1_gt50":
                    100
                    * (
                        x > 50
                    ).mean(),

                "pct_samples_top1_gt75":
                    100
                    * (
                        x > 75
                    ).mean(),

                "mean_top3_cumulative_pct":
                    top3.mean(),

                "median_top3_cumulative_pct":
                    top3.median(),

                "mean_effective_N":
                    e.mean(),

                "median_effective_N":
                    e.median(),

                "pct_effective_N_lt3":
                    100
                    * (
                        e
                        < FLAG_EFFECTIVE_N_LOW
                    ).mean()
            }
        ]
    )


dominance_summary_all = pd.concat(
    [

        dominance_summary(
            dominance_dev,
            "Development"
        ),

        dominance_summary(
            dominance_test,
            "Independent_test"
        )
    ],
    ignore_index=True
)


# ============================================================
# 15. DEVELOPMENT VS 2025 PARAMETER SHIFT
# ============================================================

q_shift = (

    q_summary_dev[
        [
            "parameter",
            "mean_q",
            "median_q",
            "sd_q"
        ]
    ]

    .rename(
        columns={
            "mean_q":
                "dev_mean_q",

            "median_q":
                "dev_median_q",

            "sd_q":
                "dev_sd_q"
        }
    )

    .merge(
        q_summary_test[
            [
                "parameter",
                "mean_q",
                "median_q",
                "sd_q"
            ]
        ]
        .rename(
            columns={
                "mean_q":
                    "test_mean_q",

                "median_q":
                    "test_median_q",

                "sd_q":
                    "test_sd_q"
            }
        ),
        on="parameter",
        how="left"
    )
)


q_shift[
    "mean_q_change_2025_minus_dev"
] = (

    q_shift[
        "test_mean_q"
    ]

    - q_shift[
        "dev_mean_q"
    ]
)


q_shift[
    "standardized_mean_shift"
] = (

    q_shift[
        "mean_q_change_2025_minus_dev"
    ]

    / q_shift[
        "dev_sd_q"
    ]
    .replace(
        0,
        np.nan
    )
)


q_shift[
    "abs_standardized_shift"
] = (

    q_shift[
        "standardized_mean_shift"
    ]
    .abs()
)


q_shift = q_shift.sort_values(
    "abs_standardized_shift",
    ascending=False
)


# ============================================================
# 16. WQI TEMPORAL SHIFT
# ============================================================

dev_wqi_values = pd.to_numeric(
    wqi_dev[
        "WQI"
    ],
    errors="coerce"
)


test_wqi_values = pd.to_numeric(
    wqi_test[
        "WQI"
    ],
    errors="coerce"
)


wqi_shift = pd.DataFrame(
    [
        {

            "dev_mean":
                dev_wqi_values.mean(),

            "test_mean":
                test_wqi_values.mean(),

            "mean_change_2025_minus_dev":
                (
                    test_wqi_values.mean()
                    -
                    dev_wqi_values.mean()
                ),

            "dev_sd":
                dev_wqi_values.std(),

            "test_sd":
                test_wqi_values.std(),

            "standardized_mean_shift":
                (
                    (
                        test_wqi_values.mean()
                        -
                        dev_wqi_values.mean()
                    )
                    /
                    dev_wqi_values.std()
                ),

            "dev_median":
                dev_wqi_values.median(),

            "test_median":
                test_wqi_values.median(),

            "median_change":
                (
                    test_wqi_values.median()
                    -
                    dev_wqi_values.median()
                )
        }
    ]
)


# ============================================================
# 17. GLOBAL QC SUMMARY
# ============================================================

global_qc = pd.DataFrame(
    [

        {
            "diagnostic":
                "Primary parameters",

            "value":
                P,

            "interpretation":
                "Frozen Primary SW-WQI parameter count"
        },

        {
            "diagnostic":
                "Development N",

            "value":
                len(
                    wqi_dev
                ),

            "interpretation":
                "2021-2024"
        },

        {
            "diagnostic":
                "2025 N",

            "value":
                len(
                    wqi_test
                ),

            "interpretation":
                "Independent temporal comparison"
        },

        {
            "diagnostic":
                "Development mean WQI",

            "value":
                dev_wqi_values.mean(),

            "interpretation":
                ""
        },

        {
            "diagnostic":
                "2025 mean WQI",

            "value":
                test_wqi_values.mean(),

            "interpretation":
                ""
        },

        {
            "diagnostic":
                "Standardized temporal mean shift",

            "value":
                wqi_shift.loc[
                    0,
                    "standardized_mean_shift"
                ],

            "interpretation":
                (
                    "2025-minus-development "
                    "difference / development SD"
                )
        },

        {
            "diagnostic":
                "Largest development parameter contribution",

            "value":
                contrib_dev[
                    "overall_contribution_pct"
                ].max(),

            "interpretation":
                "Percent of total squared deviation"
        },

        {
            "diagnostic":
                "Most influential parameter",

            "value":
                contrib_dev.iloc[
                    0
                ][
                    "parameter"
                ],

            "interpretation":
                "Largest overall squared contribution"
        },

        {
            "diagnostic":
                "Median effective contributor N",

            "value":
                dominance_dev[
                    "effective_number_of_contributors"
                ].median(),

            "interpretation":
                (
                    "Lower values indicate stronger "
                    "sample-level concentration"
                )
        },

        {
            "diagnostic":
                "Median top-1 contribution %",

            "value":
                dominance_dev[
                    "top1_contribution_pct"
                ].median(),

            "interpretation":
                ""
        },

        {
            "diagnostic":
                "Median top-3 cumulative contribution %",

            "value":
                dominance_dev[
                    "top3_cumulative_pct"
                ].median(),

            "interpretation":
                ""
        },

        {
            "diagnostic":
                "Flagged parameters",

            "value":
                dev_parameter_diagnostic[
                    "flagged"
                ].sum(),

            "interpretation":
                "Diagnostic flags only; no automatic exclusion"
        }
    ]
)


# ============================================================
# 18. CONSOLE REPORT
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "A. WQI TEMPORAL DIAGNOSTIC"
)

print(
    "=" * 78
)


print(
    wqi_shift.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 78
)

print(
    "B. TOP DEVELOPMENT WQI CONTRIBUTORS"
)

print(
    "=" * 78
)


print(
    contrib_dev[
        [
            "contribution_rank",
            "parameter",
            "overall_contribution_pct",
            "mean_sample_contribution_pct",
            "q95_sample_contribution_pct"
        ]
    ]
    .head(
        10
    )
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 78
)

print(
    "C. MOST FREQUENT TOP-1 CONTRIBUTORS"
)

print(
    "=" * 78
)


print(
    topfreq_dev
    .head(
        10
    )
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 78
)

print(
    "D. SAMPLE-LEVEL DOMINANCE"
)

print(
    "=" * 78
)


print(
    dominance_summary_all
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 78
)

print(
    "E. FLAGGED PARAMETERS"
)

print(
    "=" * 78
)


flagged = (

    dev_parameter_diagnostic[
        dev_parameter_diagnostic[
            "flagged"
        ]
    ]
)


if len(
    flagged
) == 0:

    print(
        "No parameters triggered diagnostic flags."
    )

else:

    print(
        flagged[
            [
                "parameter",
                "mean_q",
                "median_q",
                "pct_q0",
                "pct_q100",
                "ND_percent",
                "overall_contribution_pct",
                "diagnostic_flag"
            ]
        ]
        .to_string(
            index=False
        )
    )


# ============================================================
# 19. FIGURE 1
# WQI DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        8,
        5
    )
)


ax.hist(
    dev_wqi_values,
    bins=30,
    alpha=0.65,
    label="2021–2024 Development"
)


ax.hist(
    test_wqi_values,
    bins=30,
    alpha=0.65,
    label="2025 Independent test"
)


ax.set_xlabel(
    "Reference WQI"
)

ax.set_ylabel(
    "Number of samples"
)

ax.set_title(
    "Distribution of Primary SW Reference WQI"
)

ax.legend()

fig.tight_layout()


fig.savefig(
    FIGURE_DIR
    / "SW_03_F01_WQI_distribution.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(
    fig
)


# ============================================================
# 20. FIGURE 2
# PARAMETER MEAN Q
# ============================================================

plot_q = (

    q_summary_dev

    .sort_values(
        "mean_q",
        ascending=True
    )
)


fig, ax = plt.subplots(
    figsize=(
        9,
        8
    )
)


ax.barh(
    plot_q[
        "parameter"
    ],
    plot_q[
        "mean_q"
    ]
)


ax.set_xlabel(
    "Mean sub-index q"
)

ax.set_ylabel(
    "Indicator"
)

ax.set_xlim(
    0,
    100
)

ax.set_title(
    "Development-period mean sub-index"
)

fig.tight_layout()


fig.savefig(
    FIGURE_DIR
    / "SW_03_F02_parameter_mean_q.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(
    fig
)


# ============================================================
# 21. FIGURE 3
# OVERALL CONTRIBUTION
# ============================================================

plot_contrib = (

    contrib_dev

    .sort_values(
        "overall_contribution_pct",
        ascending=True
    )
)


fig, ax = plt.subplots(
    figsize=(
        9,
        8
    )
)


ax.barh(
    plot_contrib[
        "parameter"
    ],
    plot_contrib[
        "overall_contribution_pct"
    ]
)


ax.set_xlabel(
    "Overall contribution to total squared deviation (%)"
)

ax.set_ylabel(
    "Indicator"
)

ax.set_title(
    "Contribution structure of Primary SW Reference WQI"
)

fig.tight_layout()


fig.savefig(
    FIGURE_DIR
    / "SW_03_F03_parameter_contribution.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(
    fig
)


# ============================================================
# 22. FIGURE 4
# TOP CONTRIBUTOR FREQUENCY
# ============================================================

plot_top = (

    topfreq_dev

    .head(
        15
    )

    .sort_values(
        "pct_samples",
        ascending=True
    )
)


fig, ax = plt.subplots(
    figsize=(
        9,
        7
    )
)


ax.barh(
    plot_top[
        "parameter"
    ],
    plot_top[
        "pct_samples"
    ]
)


ax.set_xlabel(
    "Samples for which indicator is largest contributor (%)"
)

ax.set_ylabel(
    "Indicator"
)

ax.set_title(
    "Most frequent dominant WQI pressure indicators"
)

fig.tight_layout()


fig.savefig(
    FIGURE_DIR
    / "SW_03_F04_top_contributor_frequency.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(
    fig
)


# ============================================================
# 23. FIGURE 5
# WQI BY YEAR
# ============================================================

year_order = sorted(
    combined_wqi[
        "年份"
    ]
    .dropna()
    .unique()
)


year_values = [

    pd.to_numeric(
        combined_wqi.loc[
            combined_wqi[
                "年份"
            ]
            == year,
            "WQI"
        ],
        errors="coerce"
    )
    .dropna()
    .values

    for year in year_order
]


fig, ax = plt.subplots(
    figsize=(
        8,
        5
    )
)


ax.boxplot(
    year_values,
    labels=[
        str(
            int(y)
        )
        for y in year_order
    ],
    showfliers=False
)


ax.set_xlabel(
    "Year"
)

ax.set_ylabel(
    "Reference WQI"
)

ax.set_title(
    "Primary SW Reference WQI by year"
)

fig.tight_layout()


fig.savefig(
    FIGURE_DIR
    / "SW_03_F05_WQI_by_year.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(
    fig
)


# ============================================================
# 24. FIGURE 6
# WQI BY WATER TYPE
# ============================================================

water_types = (

    combined_wqi[
        "水源地类型"
    ]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)


water_values = [

    pd.to_numeric(
        combined_wqi.loc[
            combined_wqi[
                "水源地类型"
            ]
            .astype(str)
            .eq(
                wt
            ),
            "WQI"
        ],
        errors="coerce"
    )
    .dropna()
    .values

    for wt in water_types
]


fig, ax = plt.subplots(
    figsize=(
        7,
        5
    )
)


ax.boxplot(
    water_values,
    labels=water_types,
    showfliers=False
)


ax.set_xlabel(
    "Water-source type"
)

ax.set_ylabel(
    "Reference WQI"
)

ax.set_title(
    "Primary SW Reference WQI by water-source type"
)

fig.tight_layout()


fig.savefig(
    FIGURE_DIR
    / "SW_03_F06_WQI_by_water_type.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(
    fig
)


# ============================================================
# 25. SAVE DIAGNOSTIC WORKBOOK
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "WRITE DIAGNOSTIC WORKBOOK"
)

print(
    "=" * 78
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    global_qc.to_excel(
        writer,
        sheet_name="Global_QC",
        index=False
    )


    wqi_shift.to_excel(
        writer,
        sheet_name="WQI_temporal_shift",
        index=False
    )


    dev_parameter_diagnostic.to_excel(
        writer,
        sheet_name="Parameter_diagnostic",
        index=False
    )


    q_summary_all.to_excel(
        writer,
        sheet_name="Q_distribution",
        index=False
    )


    contrib_all.to_excel(
        writer,
        sheet_name="Contribution_summary",
        index=False
    )


    dominance_summary_all.to_excel(
        writer,
        sheet_name="Dominance_summary",
        index=False
    )


    dominance_dev.to_excel(
        writer,
        sheet_name="Dominance_dev",
        index=False
    )


    dominance_test.to_excel(
        writer,
        sheet_name="Dominance_2025",
        index=False
    )


    topfreq_all.to_excel(
        writer,
        sheet_name="Top1_frequency",
        index=False
    )


    summary_dataset.to_excel(
        writer,
        sheet_name="WQI_by_dataset",
        index=False
    )


    summary_year.to_excel(
        writer,
        sheet_name="WQI_by_year",
        index=False
    )


    summary_dataset_year.to_excel(
        writer,
        sheet_name="WQI_dataset_year",
        index=False
    )


    summary_water_type.to_excel(
        writer,
        sheet_name="WQI_by_water_type",
        index=False
    )


    summary_year_type.to_excel(
        writer,
        sheet_name="WQI_year_type",
        index=False
    )


    q_type_all.to_excel(
        writer,
        sheet_name="Q_by_water_type",
        index=False
    )


    contrib_type_all.to_excel(
        writer,
        sheet_name="Contrib_by_water_type",
        index=False
    )


    q_shift.to_excel(
        writer,
        sheet_name="Parameter_2025_shift",
        index=False
    )


# ============================================================
# 26. DONE
# ============================================================

print(
    "\nDiagnostics completed."
)


print(
    "\nMain output:"
)

print(
    OUTPUT_FILE
)


print(
    "\nFigures:"
)

print(
    FIGURE_DIR
)
