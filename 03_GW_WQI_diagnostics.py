# -*- coding: utf-8 -*-

"""
03_GW_WQI_diagnostics.py
===============================================================================

Groundwater Stage 3
Reference WQI diagnostics

PURPOSE
-------
Diagnose the frozen GW Reference WQI from Stage 2.

This stage does NOT:
    - change information-eligible indicators
    - change WQI transformations
    - change weights
    - select ML features
    - tune models
    - use 2025 for any selection decision

It only describes:
    1. WQI distribution
    2. year-to-year WQI behavior
    3. q-score distributions
    4. indicator contribution structure
    5. sample-level concentration/dominance
    6. effective number of contributing indicators
    7. imputation burden

2025 is descriptive only.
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


INPUT_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_02_reference_WQI_primary.xlsx"
)


OUTPUT_FILE = (
    BASE_DIR
    / "GW_WQI_outputs"
    / "GW_03_WQI_diagnostics.xlsx"
)


FEATURE_PREFIX = "q_"

CONTRIB_PREFIX = "contrib_"


# =============================================================================
# 2. READ INPUT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "READ GW REFERENCE WQI"
)

print(
    "=" * 80
)


if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Input not found:\n{INPUT_FILE}"
    )


WQI_dev = pd.read_excel(
    INPUT_FILE,
    sheet_name="WQI_dev"
)


WQI_2025 = pd.read_excel(
    INPUT_FILE,
    sheet_name="WQI_2025"
)


Q_dev = pd.read_excel(
    INPUT_FILE,
    sheet_name="Q_dev"
)


Q_2025 = pd.read_excel(
    INPUT_FILE,
    sheet_name="Q_2025"
)


CONTRIB_dev = pd.read_excel(
    INPUT_FILE,
    sheet_name="Contributions_dev"
)


CONTRIB_2025 = pd.read_excel(
    INPUT_FILE,
    sheet_name="Contributions_2025"
)


imputation = pd.read_excel(
    INPUT_FILE,
    sheet_name="Imputation_parameters"
)


# =============================================================================
# 3. BASIC QC
# =============================================================================

for name, df in [

    ("WQI_dev", WQI_dev),
    ("WQI_2025", WQI_2025),
    ("Q_dev", Q_dev),
    ("Q_2025", Q_2025),
    ("CONTRIB_dev", CONTRIB_dev),
    ("CONTRIB_2025", CONTRIB_2025)

]:

    if "record_id" not in df.columns:

        raise KeyError(
            f"{name}: record_id missing."
        )


if "WQI" not in WQI_dev.columns:

    raise KeyError(
        "WQI column missing in WQI_dev."
    )


if "WQI" not in WQI_2025.columns:

    raise KeyError(
        "WQI column missing in WQI_2025."
    )


Q_FEATURES = [

    c

    for c in Q_dev.columns

    if str(c).startswith(
        FEATURE_PREFIX
    )
]


CONTRIB_COLS = [

    c

    for c in CONTRIB_dev.columns

    if str(c).startswith(
        CONTRIB_PREFIX
    )
]


if len(
    Q_FEATURES
) == 0:

    raise ValueError(
        "No q_ features."
    )


if len(
    Q_FEATURES
) != len(
    CONTRIB_COLS
):

    raise ValueError(
        "Q and contribution dimensions differ."
    )


INDICATORS = [

    c[
        len(
            FEATURE_PREFIX
        ):
    ]

    for c in Q_FEATURES
]


N_INDICATORS = (
    len(
        INDICATORS
    )
)


print(
    f"GW WQI indicators = "
    f"{N_INDICATORS}"
)


print(
    f"Development N = "
    f"{len(WQI_dev)}"
)


print(
    f"2025 N = "
    f"{len(WQI_2025)}"
)


# =============================================================================
# 4. WQI SUMMARY
# =============================================================================

def describe_wqi(
    values,
    dataset
):

    x = pd.Series(
        values
    ).dropna()


    return {

        "dataset":
            dataset,

        "N":
            len(
                x
            ),

        "mean":
            x.mean(),

        "sd":
            x.std(
                ddof=1
            ),

        "min":
            x.min(),

        "q05":
            x.quantile(
                0.05
            ),

        "q25":
            x.quantile(
                0.25
            ),

        "median":
            x.median(),

        "q75":
            x.quantile(
                0.75
            ),

        "q95":
            x.quantile(
                0.95
            ),

        "max":
            x.max()
    }


WQI_summary = pd.DataFrame(
    [

        describe_wqi(
            WQI_dev[
                "WQI"
            ],
            "Development_2021_2024"
        ),

        describe_wqi(
            WQI_2025[
                "WQI"
            ],
            "Independent_2025"
        )

    ]
)


# =============================================================================
# 5. TEMPORAL SHIFT
# =============================================================================

dev_mean = float(
    WQI_dev[
        "WQI"
    ].mean()
)


test_mean = float(
    WQI_2025[
        "WQI"
    ].mean()
)


dev_sd = float(
    WQI_dev[
        "WQI"
    ].std(
        ddof=1
    )
)


mean_shift = (
    test_mean
    -
    dev_mean
)


standardized_shift = (

    mean_shift
    /
    dev_sd

    if dev_sd > 0

    else np.nan
)


temporal_shift = pd.DataFrame(
    [
        {
            "dev_mean":
                dev_mean,

            "test2025_mean":
                test_mean,

            "mean_shift":
                mean_shift,

            "development_sd":
                dev_sd,

            "standardized_shift":
                standardized_shift
        }
    ]
)


# =============================================================================
# 6. YEAR-BY-YEAR WQI
# =============================================================================

all_wqi = pd.concat(

    [

        WQI_dev.assign(
            dataset="Development"
        ),

        WQI_2025.assign(
            dataset="Independent_2025"
        )

    ],

    ignore_index=True
)


if "年份" not in all_wqi.columns:

    raise KeyError(
        "年份 missing from WQI metadata."
    )


all_wqi[
    "年份"
] = pd.to_numeric(
    all_wqi[
        "年份"
    ],
    errors="coerce"
)


year_rows = []


for year, g in all_wqi.groupby(
    "年份"
):


    x = (
        g[
            "WQI"
        ]
        .dropna()
    )


    year_rows.append({

        "year":
            int(
                year
            ),

        "N":
            len(
                x
            ),

        "mean":
            x.mean(),

        "sd":
            x.std(
                ddof=1
            ),

        "min":
            x.min(),

        "q25":
            x.quantile(
                0.25
            ),

        "median":
            x.median(),

        "q75":
            x.quantile(
                0.75
            ),

        "max":
            x.max()
    })


WQI_by_year = pd.DataFrame(
    year_rows
)


# =============================================================================
# 7. Q-SCORE DIAGNOSTICS
# =============================================================================

q_rows = []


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


    for indicator in INDICATORS:


        feature = (
            FEATURE_PREFIX
            +
            indicator
        )


        x = pd.to_numeric(
            qdf[
                feature
            ],
            errors="coerce"
        )


        q_rows.append({

            "dataset":
                dataset_name,

            "indicator":
                indicator,

            "N":
                x.notna().sum(),

            "mean_q":
                x.mean(),

            "sd_q":
                x.std(
                    ddof=1
                ),

            "min_q":
                x.min(),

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

            "max_q":
                x.max(),

            "q100_pct":
                100
                *
                np.isclose(
                    x,
                    100.0
                ).mean(),

            "q90plus_pct":
                100
                *
                (
                    x
                    >=
                    90
                ).mean(),

            "q_below60_pct":
                100
                *
                (
                    x
                    <
                    60
                ).mean(),

            "q_below40_pct":
                100
                *
                (
                    x
                    <
                    40
                ).mean()
        })


Q_diagnostics = pd.DataFrame(
    q_rows
)


# =============================================================================
# 8. INDICATOR CONTRIBUTION SUMMARY
# =============================================================================

def contribution_summary(
    contribution_df,
    dataset_name
):


    values = (

        contribution_df[
            CONTRIB_COLS
        ]

        .to_numpy(
            dtype=float
        )
    )


    # -------------------------------------------------------------------------
    # Top-1 identity
    # -------------------------------------------------------------------------

    top1_index = np.argmax(
        values,
        axis=1
    )


    rows = []


    for j, indicator in enumerate(
        INDICATORS
    ):


        contribution = (
            values[
                :,
                j
            ]
        )


        rows.append({

            "dataset":
                dataset_name,

            "indicator":
                indicator,

            "mean_contribution_pct":
                100
                *
                np.mean(
                    contribution
                ),

            "sd_contribution_pct":
                100
                *
                np.std(
                    contribution,
                    ddof=1
                ),

            "median_contribution_pct":
                100
                *
                np.median(
                    contribution
                ),

            "q75_contribution_pct":
                100
                *
                np.quantile(
                    contribution,
                    0.75
                ),

            "q95_contribution_pct":
                100
                *
                np.quantile(
                    contribution,
                    0.95
                ),

            "top1_frequency_pct":
                100
                *
                np.mean(
                    top1_index
                    ==
                    j
                )
        })


    return pd.DataFrame(
        rows
    )


Contribution_summary = pd.concat(

    [

        contribution_summary(
            CONTRIB_dev,
            "Development_2021_2024"
        ),

        contribution_summary(
            CONTRIB_2025,
            "Independent_2025"
        )

    ],

    ignore_index=True
)


# =============================================================================
# 9. SAMPLE-LEVEL DOMINANCE
# =============================================================================

def sample_dominance(
    wqi_df,
    contribution_df,
    dataset_name
):


    merged = (

        wqi_df

        .merge(
            contribution_df,
            on="record_id",
            how="inner",
            validate="one_to_one"
        )
    )


    values = (

        merged[
            CONTRIB_COLS
        ]

        .to_numpy(
            dtype=float
        )
    )


    # -------------------------------------------------------------------------
    # Sort each sample's contributions descending
    # -------------------------------------------------------------------------

    sorted_values = np.sort(
        values,
        axis=1
    )[
        :,
        ::-1
    ]


    top1 = (
        sorted_values[
            :,
            0
        ]
    )


    top3 = (
        sorted_values[
            :,
            :3
        ]
        .sum(
            axis=1
        )
    )


    top5 = (
        sorted_values[
            :,
            :5
        ]
        .sum(
            axis=1
        )
    )


    # -------------------------------------------------------------------------
    # Effective number of contributing indicators:
    #
    # N_eff = 1 / sum(p_j^2)
    #
    # Larger -> more diffuse contribution structure.
    # -------------------------------------------------------------------------

    sum_sq = (
        values ** 2
    ).sum(
        axis=1
    )


    effective_n = np.divide(

        1.0,

        sum_sq,

        out=np.full(
            len(
                sum_sq
            ),
            np.nan
        ),

        where=(
            sum_sq
            >
            0
        )
    )


    top1_idx = np.argmax(
        values,
        axis=1
    )


    top1_indicator = [

        INDICATORS[
            i
        ]

        for i in top1_idx
    ]


    out = pd.DataFrame({

        "record_id":
            merged[
                "record_id"
            ].values,

        "dataset":
            dataset_name,

        "WQI":
            merged[
                "WQI"
            ].values,

        "top1_indicator":
            top1_indicator,

        "top1_contribution_pct":
            100
            *
            top1,

        "top3_contribution_pct":
            100
            *
            top3,

        "top5_contribution_pct":
            100
            *
            top5,

        "effective_N":
            effective_n
    })


    # -------------------------------------------------------------------------
    # Preserve useful metadata
    # -------------------------------------------------------------------------

    for col in [

        "年份",
        "采样时间",
        "水源地名称",
        "行政区",
        "市县"

    ]:

        if col in merged.columns:

            out[
                col
            ] = (
                merged[
                    col
                ].values
            )


    return out


Sample_dominance_dev = (
    sample_dominance(
        WQI_dev,
        CONTRIB_dev,
        "Development_2021_2024"
    )
)


Sample_dominance_2025 = (
    sample_dominance(
        WQI_2025,
        CONTRIB_2025,
        "Independent_2025"
    )
)


Sample_dominance_all = pd.concat(

    [
        Sample_dominance_dev,
        Sample_dominance_2025
    ],

    ignore_index=True
)


# =============================================================================
# 10. DOMINANCE SUMMARY
# =============================================================================

def summarize_dominance(
    data,
    dataset
):


    return {

        "dataset":
            dataset,

        "N":
            len(
                data
            ),

        "top1_mean_pct":
            data[
                "top1_contribution_pct"
            ].mean(),

        "top1_median_pct":
            data[
                "top1_contribution_pct"
            ].median(),

        "top1_q75_pct":
            data[
                "top1_contribution_pct"
            ].quantile(
                0.75
            ),

        "top1_gt50_pct":
            100
            *
            (
                data[
                    "top1_contribution_pct"
                ]
                >
                50
            ).mean(),

        "top1_gt75_pct":
            100
            *
            (
                data[
                    "top1_contribution_pct"
                ]
                >
                75
            ).mean(),

        "top3_mean_pct":
            data[
                "top3_contribution_pct"
            ].mean(),

        "top3_median_pct":
            data[
                "top3_contribution_pct"
            ].median(),

        "top5_mean_pct":
            data[
                "top5_contribution_pct"
            ].mean(),

        "effectiveN_mean":
            data[
                "effective_N"
            ].mean(),

        "effectiveN_median":
            data[
                "effective_N"
            ].median(),

        "effectiveN_q25":
            data[
                "effective_N"
            ].quantile(
                0.25
            ),

        "effectiveN_q75":
            data[
                "effective_N"
            ].quantile(
                0.75
            ),

        "effectiveN_lt3_pct":
            100
            *
            (
                data[
                    "effective_N"
                ]
                <
                3
            ).mean(),

        "effectiveN_lt5_pct":
            100
            *
            (
                data[
                    "effective_N"
                ]
                <
                5
            ).mean()
    }


Dominance_summary = pd.DataFrame(
    [

        summarize_dominance(
            Sample_dominance_dev,
            "Development_2021_2024"
        ),

        summarize_dominance(
            Sample_dominance_2025,
            "Independent_2025"
        )

    ]
)


# =============================================================================
# 11. IMPUTATION DIAGNOSTICS
# =============================================================================

DEV_N = (
    len(
        WQI_dev
    )
)


TEST_N = (
    len(
        WQI_2025
    )
)


imputation[
    "dev_imputation_pct"
] = (

    100
    *
    imputation[
        "dev_missing_before"
    ]
    /
    DEV_N
)


imputation[
    "test2025_imputation_pct"
] = (

    100
    *
    imputation[
        "test2025_missing_before"
    ]
    /
    TEST_N
)


imputation[
    "max_imputation_pct"
] = (

    imputation[
        [
            "dev_imputation_pct",
            "test2025_imputation_pct"
        ]
    ]

    .max(
        axis=1
    )
)


Imputation_diagnostics = (

    imputation

    .sort_values(
        [
            "dev_imputation_pct",
            "test2025_imputation_pct"
        ],
        ascending=[
            False,
            False
        ]
    )

    .reset_index(
        drop=True
    )
)


total_dev_cells = (
    DEV_N
    *
    N_INDICATORS
)


total_test_cells = (
    TEST_N
    *
    N_INDICATORS
)


imputation_global = pd.DataFrame(
    [
        {
            "dataset":
                "Development_2021_2024",

            "N_records":
                DEV_N,

            "N_indicators":
                N_INDICATORS,

            "N_cells":
                total_dev_cells,

            "N_imputed":
                int(
                    imputation[
                        "dev_missing_before"
                    ].sum()
                ),

            "imputation_pct":
                (
                    100
                    *
                    imputation[
                        "dev_missing_before"
                    ].sum()
                    /
                    total_dev_cells
                )
        },

        {
            "dataset":
                "Independent_2025",

            "N_records":
                TEST_N,

            "N_indicators":
                N_INDICATORS,

            "N_cells":
                total_test_cells,

            "N_imputed":
                int(
                    imputation[
                        "test2025_missing_before"
                    ].sum()
                ),

            "imputation_pct":
                (
                    100
                    *
                    imputation[
                        "test2025_missing_before"
                    ].sum()
                    /
                    total_test_cells
                )
        }
    ]
)


# =============================================================================
# 12. YEAR-SPECIFIC CONTRIBUTIONS
# =============================================================================

def contribution_by_year(
    wqi_df,
    contribution_df
):


    merged = (

        wqi_df[
            [
                "record_id",
                "年份"
            ]
        ]

        .merge(
            contribution_df,
            on="record_id",
            how="inner",
            validate="one_to_one"
        )
    )


    rows = []


    for year, g in merged.groupby(
        "年份"
    ):


        for indicator in INDICATORS:


            col = (
                CONTRIB_PREFIX
                +
                indicator
            )


            rows.append({

                "year":
                    int(
                        year
                    ),

                "indicator":
                    indicator,

                "mean_contribution_pct":
                    100
                    *
                    g[
                        col
                    ].mean()
            })


    return pd.DataFrame(
        rows
    )


Contribution_by_year = pd.concat(

    [

        contribution_by_year(
            WQI_dev,
            CONTRIB_dev
        ),

        contribution_by_year(
            WQI_2025,
            CONTRIB_2025
        )

    ],

    ignore_index=True
)


# =============================================================================
# 13. WQI CONTRIBUTION RANKING
# =============================================================================

Dev_contribution_ranking = (

    Contribution_summary.loc[
        Contribution_summary[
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

    .reset_index(
        drop=True
    )
)


Dev_contribution_ranking[
    "rank"
] = np.arange(
    1,
    len(
        Dev_contribution_ranking
    ) + 1
)


rank_col = (
    Dev_contribution_ranking.pop(
        "rank"
    )
)


Dev_contribution_ranking.insert(
    0,
    "rank",
    rank_col
)


# =============================================================================
# 14. METHODS CONFIG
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
                "Reference WQI",

            "value":
                "Frozen Stage-2 GW primary WQI"
        },

        {
            "item":
                "WQI indicators",

            "value":
                N_INDICATORS
        },

        {
            "item":
                "Development",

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
                "Diagnostic role",

            "value":
                (
                    "Descriptive only; "
                    "no indicator/model selection"
                )
        },

        {
            "item":
                "q=100 interpretation",

            "value":
                (
                    "Expected for genuinely good "
                    "groundwater; not treated as defect"
                )
        },

        {
            "item":
                "Effective number",

            "value":
                "1 / sum(contribution_j^2)"
        },

        {
            "item":
                "Imputation",

            "value":
                (
                    "Development medians fitted in "
                    "Stage 2 and frozen for 2025"
                )
        }
    ]
)


# =============================================================================
# 15. CONSOLE OUTPUT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "GW WQI SUMMARY"
)

print(
    "=" * 80
)


print(
    WQI_summary.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "GW WQI BY YEAR"
)

print(
    "=" * 80
)


print(
    WQI_by_year.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "DEVELOPMENT CONTRIBUTION RANKING"
)

print(
    "=" * 80
)


print(

    Dev_contribution_ranking[
        [
            "rank",
            "indicator",
            "mean_contribution_pct",
            "top1_frequency_pct"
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
    + "=" * 80
)

print(
    "SAMPLE-LEVEL DOMINANCE"
)

print(
    "=" * 80
)


print(
    Dominance_summary.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "IMPUTATION GLOBAL"
)

print(
    "=" * 80
)


print(
    imputation_global.to_string(
        index=False
    )
)


print(
    "\nHighest-imputation indicators:"
)


print(

    Imputation_diagnostics[
        [
            "indicator",
            "dev_missing_before",
            "dev_imputation_pct",
            "test2025_missing_before",
            "test2025_imputation_pct"
        ]
    ]

    .head(
        15
    )

    .to_string(
        index=False
    )
)


# =============================================================================
# 16. WRITE OUTPUT
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "WRITE GW WQI DIAGNOSTICS"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    WQI_summary.to_excel(
        writer,
        sheet_name="WQI_summary",
        index=False
    )


    temporal_shift.to_excel(
        writer,
        sheet_name="Temporal_shift",
        index=False
    )


    WQI_by_year.to_excel(
        writer,
        sheet_name="WQI_by_year",
        index=False
    )


    Q_diagnostics.to_excel(
        writer,
        sheet_name="Q_diagnostics",
        index=False
    )


    Contribution_summary.to_excel(
        writer,
        sheet_name="Contribution_summary",
        index=False
    )


    Dev_contribution_ranking.to_excel(
        writer,
        sheet_name="Dev_contribution_ranking",
        index=False
    )


    Contribution_by_year.to_excel(
        writer,
        sheet_name="Contribution_by_year",
        index=False
    )


    Sample_dominance_dev.to_excel(
        writer,
        sheet_name="Sample_dominance_dev",
        index=False
    )


    Sample_dominance_2025.to_excel(
        writer,
        sheet_name="Sample_dominance_2025",
        index=False
    )


    Dominance_summary.to_excel(
        writer,
        sheet_name="Dominance_summary",
        index=False
    )


    Imputation_diagnostics.to_excel(
        writer,
        sheet_name="Imputation_diagnostics",
        index=False
    )


    imputation_global.to_excel(
        writer,
        sheet_name="Imputation_global",
        index=False
    )


    Methods_config.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


print(
    "\n"
    + "=" * 80
)

print(
    "GW STAGE 3 COMPLETED"
)

print(
    "=" * 80
)


print(
    "\nMain output:"
)


print(
    OUTPUT_FILE
)
