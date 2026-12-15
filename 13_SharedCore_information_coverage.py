# -*- coding: utf-8 -*-

"""
13_SharedCore_information_coverage.py
===============================================================================

Stage 13
--------
Quantify the information coverage of the frozen Shared Core C* and identify
the source-specific augmentation gaps relative to the independently selected
minimum panels.

IMPORTANT
---------
1. C* is FROZEN from Stage 11-12.
2. No feature selection is performed here.
3. No model is trained here.
4. 2025 is not loaded.
5. P_SW_min and P_GW_min remain frozen Stage-7 results.
6. Stage 13 is diagnostic only.

Primary information-coverage metric
-----------------------------------

For water type s:

    IC_RMSE_s(C*) =
        RMSE_s(Full) / RMSE_s(C*)
        = 1 / E_s(C*)

Interpretation:
    Full panel = 1.0
    smaller values = lower reconstruction efficiency retained by C*

This is NOT an information-theoretic fraction.

Auxiliary metric
----------------

    IC_R2_s(C*) =
        R2_s(C*) / R2_s(Full)

This is reported as a descriptive retained-predictive-skill measure.

Composition diagnostics
-----------------------
Compare C* against independently frozen:

    P_SW_min
    P_GW_min

to identify:

    - Core ∩ Pmin
    - Core \ Pmin
    - Pmin \ Core

The last group provides the first empirical map of the information that
must potentially be recovered during Stage 14 / Stage 15 augmentation.
"""


# =============================================================================
# 0. IMPORTS
# =============================================================================

from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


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


OUTPUT_FILE = (
    SHARED_DIR
    / "SW_GW_13_information_coverage.xlsx"
)


# =============================================================================
# 2. FROZEN CORE QC
# =============================================================================

EXPECTED_CORE_SET = {
    "氨氮-N",
    "氯化物",
    "pH",
    "硫酸盐"
}


TOL = 1e-8


# =============================================================================
# 3. HELPERS
# =============================================================================

def clean_text(
    value
):

    if pd.isna(
        value
    ):

        return None

    return str(
        value
    ).strip()


def read_selected_panel(
    file,
    water
):
    """
    Read frozen Stage-7 minimum panel.

    Supports the currently used Selected_panel sheet,
    with a small amount of backward compatibility.
    """

    sheets = pd.ExcelFile(
        file
    ).sheet_names


    candidates = [
        "Selected_panel",
        "Minimum_panel",
        "Selected_features"
    ]


    sheet = None


    for candidate in candidates:

        if candidate in sheets:

            sheet = candidate

            break


    if sheet is None:

        raise ValueError(
            f"{water}: cannot find frozen "
            f"minimum-panel sheet in:\n{file}\n"
            f"Available sheets={sheets}"
        )


    df = pd.read_excel(
        file,
        sheet_name=sheet
    )


    if "indicator" not in df.columns:

        raise KeyError(
            f"{water}: frozen minimum-panel "
            f"sheet '{sheet}' has no "
            f"'indicator' column."
        )


    df = (
        df
        .copy()
        .reset_index(
            drop=True
        )
    )


    df[
        "indicator"
    ] = (
        df[
            "indicator"
        ]
        .map(
            clean_text
        )
    )


    return df


# =============================================================================
# 4. FILE QC
# =============================================================================

for file in [
    STAGE9_FILE,
    STAGE11_FILE,
    SW_STAGE7_FILE,
    GW_STAGE7_FILE
]:

    if not file.exists():

        raise FileNotFoundError(
            f"Required file not found:\n"
            f"{file}"
        )


# =============================================================================
# 5. LOAD FROZEN STAGE-9 COMMON POOL
# =============================================================================

print(
    "\n"
    + "=" * 88
)

print(
    "READ FROZEN STAGE-9 COMMON INDICATOR UNIVERSE"
)

print(
    "=" * 88
)


common_pool = pd.read_excel(
    STAGE9_FILE,
    sheet_name="Shared_Core_candidates"
)


for col in [
    "canonical_indicator",
    "SW_indicator",
    "GW_indicator"
]:

    if col not in common_pool.columns:

        raise KeyError(
            f"Stage-9 common pool missing "
            f"column: {col}"
        )


for col in [
    "canonical_indicator",
    "SW_indicator",
    "GW_indicator"
]:

    common_pool[
        col
    ] = (
        common_pool[
            col
        ]
        .map(
            clean_text
        )
    )


COMMON_SET = set(
    common_pool[
        "canonical_indicator"
    ]
)


print(
    f"|U_common| = "
    f"{len(COMMON_SET)}"
)


# =============================================================================
# 6. LOAD FROZEN C*
# =============================================================================

print(
    "\n"
    + "=" * 88
)

print(
    "READ FROZEN SHARED CORE C*"
)

print(
    "=" * 88
)


core = pd.read_excel(
    STAGE11_FILE,
    sheet_name="Shared_Core_Cstar"
)


if "canonical_indicator" not in core.columns:

    raise KeyError(
        "Shared_Core_Cstar missing "
        "'canonical_indicator'."
    )


core[
    "canonical_indicator"
] = (
    core[
        "canonical_indicator"
    ]
    .map(
        clean_text
    )
)


CORE_LIST = (
    core[
        "canonical_indicator"
    ]
    .tolist()
)


CORE_SET = set(
    CORE_LIST
)


if CORE_SET != EXPECTED_CORE_SET:

    raise ValueError(
        "Frozen C* differs from the "
        "Stage-12 result expected by Stage 13.\n"
        f"Expected={EXPECTED_CORE_SET}\n"
        f"Observed={CORE_SET}"
    )


if len(
    CORE_LIST
) != 4:

    raise ValueError(
        f"Expected frozen Shared Core k=4, "
        f"found {len(CORE_LIST)}."
    )


print(
    f"Frozen k_core = "
    f"{len(CORE_LIST)}"
)


for i, indicator in enumerate(
    CORE_LIST,
    start=1
):

    print(
        f"{i:2d}. {indicator}"
    )


# =============================================================================
# 7. LOAD STAGE-11 FULL AND CORE PERFORMANCE
# =============================================================================

print(
    "\n"
    + "=" * 88
)

print(
    "INFORMATION COVERAGE FROM STAGE-11 PERFORMANCE"
)

print(
    "=" * 88
)


full = pd.read_excel(
    STAGE11_FILE,
    sheet_name="Full_baselines"
)


core_perf = pd.read_excel(
    STAGE11_FILE,
    sheet_name="Core_performance"
)


required_full = [
    "water_type",
    "mean_R2",
    "mean_RMSE"
]


required_core = [
    "water_type",
    "mean_R2",
    "mean_RMSE",
    "Relative_RMSE_E"
]


for col in required_full:

    if col not in full.columns:

        raise KeyError(
            f"Full_baselines missing: {col}"
        )


for col in required_core:

    if col not in core_perf.columns:

        raise KeyError(
            f"Core_performance missing: {col}"
        )


coverage = (
    full[
        [
            "water_type",
            "mean_R2",
            "mean_RMSE"
        ]
    ]
    .rename(
        columns={
            "mean_R2":
                "Full_R2",

            "mean_RMSE":
                "Full_RMSE"
        }
    )
    .merge(
        core_perf[
            [
                "water_type",
                "mean_R2",
                "mean_RMSE",
                "Relative_RMSE_E"
            ]
        ]
        .rename(
            columns={
                "mean_R2":
                    "Core_R2",

                "mean_RMSE":
                    "Core_RMSE",

                "Relative_RMSE_E":
                    "Stored_E"
            }
        ),
        on="water_type",
        how="inner",
        validate="one_to_one"
    )
)


# =============================================================================
# Recalculate E independently
# =============================================================================

coverage[
    "E_RMSE"
] = (
    coverage[
        "Core_RMSE"
    ]
    /
    coverage[
        "Full_RMSE"
    ]
)


if (
    coverage[
        "E_RMSE"
    ]
    .sub(
        coverage[
            "Stored_E"
        ]
    )
    .abs()
    .max()
    >
    TOL
):

    raise ValueError(
        "Stage-13 recalculated E does not "
        "match frozen Stage-11 E."
    )


# =============================================================================
# PRIMARY INFORMATION COVERAGE
#
# IC_RMSE = Full RMSE / Core RMSE = 1 / E
# =============================================================================

coverage[
    "IC_RMSE"
] = (
    coverage[
        "Full_RMSE"
    ]
    /
    coverage[
        "Core_RMSE"
    ]
)


coverage[
    "IC_RMSE_pct"
] = (
    100
    *
    coverage[
        "IC_RMSE"
    ]
)


# =============================================================================
# Descriptive loss relative to the normalized efficiency scale.
#
# DO NOT call this "percentage of environmental information lost".
# =============================================================================

coverage[
    "Normalized_efficiency_gap"
] = (
    1
    -
    coverage[
        "IC_RMSE"
    ]
)


coverage[
    "Normalized_efficiency_gap_pct"
] = (
    100
    *
    coverage[
        "Normalized_efficiency_gap"
    ]
)


# =============================================================================
# Auxiliary R2 retention
# =============================================================================

coverage[
    "IC_R2"
] = np.where(
    coverage[
        "Full_R2"
    ]
    >
    0,

    coverage[
        "Core_R2"
    ]
    /
    coverage[
        "Full_R2"
    ],

    np.nan
)


coverage[
    "IC_R2_pct"
] = (
    100
    *
    coverage[
        "IC_R2"
    ]
)


coverage[
    "Absolute_R2_drop"
] = (
    coverage[
        "Full_R2"
    ]
    -
    coverage[
        "Core_R2"
    ]
)


coverage[
    "RMSE_increase_factor_vs_full"
] = (
    coverage[
        "E_RMSE"
    ]
)


coverage[
    "RMSE_increase_pct_vs_full"
] = (
    (
        coverage[
            "E_RMSE"
        ]
        -
        1
    )
    *
    100
)


coverage[
    "Primary_metric"
] = (
    "IC_RMSE = Full_RMSE / Core_RMSE"
)


coverage[
    "Interpretation"
] = (
    "Normalized reconstruction efficiency; "
    "not an information-theoretic fraction"
)


print(
    coverage[
        [
            "water_type",
            "Full_R2",
            "Core_R2",
            "Full_RMSE",
            "Core_RMSE",
            "E_RMSE",
            "IC_RMSE_pct",
            "IC_R2_pct",
            "Absolute_R2_drop"
        ]
    ]
    .to_string(
        index=False
    )
)


# =============================================================================
# 8. LOAD FROZEN INDEPENDENT MINIMUM PANELS
# =============================================================================

print(
    "\n"
    + "=" * 88
)

print(
    "LOAD FROZEN SOURCE-SPECIFIC MINIMUM PANELS"
)

print(
    "=" * 88
)


sw_pmin = read_selected_panel(
    SW_STAGE7_FILE,
    "SW"
)


gw_pmin = read_selected_panel(
    GW_STAGE7_FILE,
    "GW"
)


print(
    f"P_SW_min k = "
    f"{len(sw_pmin)}"
)


print(
    f"P_GW_min k = "
    f"{len(gw_pmin)}"
)


if len(
    sw_pmin
) != 13:

    raise ValueError(
        f"Expected P_SW_min k=13, "
        f"found {len(sw_pmin)}."
    )


if len(
    gw_pmin
) != 12:

    raise ValueError(
        f"Expected P_GW_min k=12, "
        f"found {len(gw_pmin)}."
    )


# =============================================================================
# 9. BUILD SOURCE-SPECIFIC -> CANONICAL MAPS
# =============================================================================

SW_TO_CANONICAL = {
    clean_text(
        row[
            "SW_indicator"
        ]
    ):
        clean_text(
            row[
                "canonical_indicator"
            ]
        )

    for _, row in common_pool.iterrows()
}


GW_TO_CANONICAL = {
    clean_text(
        row[
            "GW_indicator"
        ]
    ):
        clean_text(
            row[
                "canonical_indicator"
            ]
        )

    for _, row in common_pool.iterrows()
}


# =============================================================================
# 10. PANEL GAP ANALYSIS
# =============================================================================

def analyse_panel_gap(
    water,
    pmin,
    source_to_canonical
):

    rows = []


    pmin_canonical_set = set()


    for order, row in pmin.iterrows():

        source_indicator = (
            clean_text(
                row[
                    "indicator"
                ]
            )
        )


        canonical = (
            source_to_canonical.get(
                source_indicator
            )
        )


        if canonical is not None:

            pmin_canonical_set.add(
                canonical
            )


        in_common_pool = (
            canonical
            in
            COMMON_SET
            if canonical is not None
            else False
        )


        in_core = (
            canonical
            in
            CORE_SET
            if canonical is not None
            else False
        )


        if in_core:

            gap_type = (
                "Already represented in C*"
            )

        elif in_common_pool:

            gap_type = (
                "Common-pool indicator "
                "not selected into C*"
            )

        else:

            gap_type = (
                "Source-specific/non-common "
                "minimum-panel information"
            )


        rows.append(
            {
                "water_type":
                    water,

                "Pmin_order":
                    order + 1,

                "source_indicator":
                    source_indicator,

                "canonical_indicator":
                    canonical,

                "in_U_common":
                    in_common_pool,

                "in_Cstar":
                    in_core,

                "augmentation_gap":
                    not in_core,

                "gap_type":
                    gap_type
            }
        )


    gap_df = pd.DataFrame(
        rows
    )


    overlap_core = (
        CORE_SET
        &
        pmin_canonical_set
    )


    core_extra = (
        CORE_SET
        -
        pmin_canonical_set
    )


    missing_from_core = (
        gap_df.loc[
            ~gap_df[
                "in_Cstar"
            ]
        ]
        .copy()
    )


    summary = {
        "water_type":
            water,

        "Pmin_k":
            len(
                pmin
            ),

        "Core_k":
            len(
                CORE_SET
            ),

        "Core_Pmin_overlap_N":
            len(
                overlap_core
            ),

        "Core_Pmin_overlap":
            " | ".join(
                sorted(
                    overlap_core
                )
            ),

        "Core_extra_vs_Pmin_N":
            len(
                core_extra
            ),

        "Core_extra_vs_Pmin":
            " | ".join(
                sorted(
                    core_extra
                )
            ),

        "Pmin_gap_N":
            len(
                missing_from_core
            ),

        "Composition_coverage_of_Pmin_pct":
            (
                100
                *
                len(
                    overlap_core
                )
                /
                len(
                    pmin
                )
            )
    }


    return (
        gap_df,
        summary
    )


sw_gap, sw_overlap_summary = (
    analyse_panel_gap(
        "SW",
        sw_pmin,
        SW_TO_CANONICAL
    )
)


gw_gap, gw_overlap_summary = (
    analyse_panel_gap(
        "GW",
        gw_pmin,
        GW_TO_CANONICAL
    )
)


overlap_summary = pd.DataFrame(
    [
        sw_overlap_summary,
        gw_overlap_summary
    ]
)


# =============================================================================
# 11. RESIDUAL COMMON INDICATORS
#
# These were eligible for harmonization but were NOT retained in C*.
# They remain available to later source-specific augmentation.
# =============================================================================

residual_common = (
    common_pool.loc[
        ~common_pool[
            "canonical_indicator"
        ].isin(
            CORE_SET
        )
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


residual_common.insert(
    0,
    "Residual_common_order",
    np.arange(
        1,
        len(
            residual_common
        )
        +
        1
    )
)


# =============================================================================
# 12. CORE COMPOSITION TABLE
# =============================================================================

core_composition = (
    core[
        [
            col
            for col in [
                "Core_position",
                "canonical_indicator",
                "SW_indicator",
                "GW_indicator"
            ]
            if col in core.columns
        ]
    ]
    .copy()
)


sw_pmin_canonical = set(
    sw_gap.loc[
        sw_gap[
            "canonical_indicator"
        ].notna(),
        "canonical_indicator"
    ]
)


gw_pmin_canonical = set(
    gw_gap.loc[
        gw_gap[
            "canonical_indicator"
        ].notna(),
        "canonical_indicator"
    ]
)


core_composition[
    "in_P_SW_min"
] = (
    core_composition[
        "canonical_indicator"
    ]
    .isin(
        sw_pmin_canonical
    )
)


core_composition[
    "in_P_GW_min"
] = (
    core_composition[
        "canonical_indicator"
    ]
    .isin(
        gw_pmin_canonical
    )
)


core_composition[
    "integration_role"
] = np.select(
    [
        (
            core_composition[
                "in_P_SW_min"
            ]
            &
            core_composition[
                "in_P_GW_min"
            ]
        ),

        (
            core_composition[
                "in_P_SW_min"
            ]
            &
            ~core_composition[
                "in_P_GW_min"
            ]
        ),

        (
            ~core_composition[
                "in_P_SW_min"
            ]
            &
            core_composition[
                "in_P_GW_min"
            ]
        )
    ],
    [
        "Already present in both independent minimum panels",

        "Present in SW minimum panel only",

        "Present in GW minimum panel only"
    ],
    default=(
        "Shared-Core harmonization feature "
        "outside both independent minimum panels"
    )
)


# =============================================================================
# 13. METHODS CONFIG
# =============================================================================

methods = pd.DataFrame(
    [
        {
            "item":
                "Frozen Shared Core",

            "value":
                "氨氮-N | 氯化物 | pH | 硫酸盐"
        },

        {
            "item":
                "Core size",

            "value":
                4
        },

        {
            "item":
                "Primary InformationCoverage",

            "value":
                (
                    "IC_RMSE = "
                    "RMSE_Full / RMSE_Core = 1/E"
                )
        },

        {
            "item":
                "IC_RMSE interpretation",

            "value":
                (
                    "Normalized reconstruction efficiency; "
                    "Full panel = 1.0"
                )
        },

        {
            "item":
                "Information-theoretic interpretation",

            "value":
                "Not claimed"
        },

        {
            "item":
                "Auxiliary coverage",

            "value":
                (
                    "IC_R2 = Core_R2 / Full_R2"
                )
        },

        {
            "item":
                "P_SW_min",

            "value":
                "Frozen Stage-7 13-indicator panel"
        },

        {
            "item":
                "P_GW_min",

            "value":
                "Frozen Stage-7 12-indicator panel"
        },

        {
            "item":
                "Stage-13 role",

            "value":
                (
                    "Diagnostic only; no feature "
                    "selection or model training"
                )
        },

        {
            "item":
                "Stage-14/15 implication",

            "value":
                (
                    "C* remains fixed; missing "
                    "source-specific information "
                    "is recovered by augmentation"
                )
        },

        {
            "item":
                "2025",

            "value":
                "Not loaded"
        }
    ]
)


# =============================================================================
# 14. CONSOLE REPORT
# =============================================================================

print(
    "\n"
    + "=" * 88
)

print(
    "STAGE-13 INFORMATION COVERAGE SUMMARY"
)

print(
    "=" * 88
)


for _, row in coverage.iterrows():

    print(
        f"\n{row['water_type']}:"
    )

    print(
        f"  Full RMSE              = "
        f"{row['Full_RMSE']:.6f}"
    )

    print(
        f"  Core RMSE              = "
        f"{row['Core_RMSE']:.6f}"
    )

    print(
        f"  Relative RMSE E        = "
        f"{row['E_RMSE']:.6f}"
    )

    print(
        f"  IC_RMSE                = "
        f"{row['IC_RMSE']:.6f} "
        f"({row['IC_RMSE_pct']:.2f}%)"
    )

    print(
        f"  Full R2                = "
        f"{row['Full_R2']:.6f}"
    )

    print(
        f"  Core R2                = "
        f"{row['Core_R2']:.6f}"
    )

    print(
        f"  IC_R2                  = "
        f"{row['IC_R2']:.6f} "
        f"({row['IC_R2_pct']:.2f}%)"
    )


print(
    "\n"
    + "=" * 88
)

print(
    "C* VS FROZEN SOURCE-SPECIFIC MINIMUM PANELS"
)

print(
    "=" * 88
)


print(
    overlap_summary.to_string(
        index=False
    )
)


print(
    "\nSW augmentation gaps relative to P_SW_min:"
)


print(
    sw_gap.loc[
        sw_gap[
            "augmentation_gap"
        ],
        [
            "Pmin_order",
            "source_indicator",
            "canonical_indicator",
            "gap_type"
        ]
    ]
    .to_string(
        index=False
    )
)


print(
    "\nGW augmentation gaps relative to P_GW_min:"
)


print(
    gw_gap.loc[
        gw_gap[
            "augmentation_gap"
        ],
        [
            "Pmin_order",
            "source_indicator",
            "canonical_indicator",
            "gap_type"
        ]
    ]
    .to_string(
        index=False
    )
)


print(
    "\nResidual common indicators not in C*:"
)


print(
    residual_common[
        [
            "canonical_indicator",
            "SW_indicator",
            "GW_indicator"
        ]
    ]
    .to_string(
        index=False
    )
)


# =============================================================================
# 15. WRITE OUTPUT
# =============================================================================

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    coverage.to_excel(
        writer,
        sheet_name="Information_coverage",
        index=False
    )


    core_composition.to_excel(
        writer,
        sheet_name="Core_composition",
        index=False
    )


    overlap_summary.to_excel(
        writer,
        sheet_name="Pmin_overlap_summary",
        index=False
    )


    sw_gap.to_excel(
        writer,
        sheet_name="SW_Pmin_gap",
        index=False
    )


    gw_gap.to_excel(
        writer,
        sheet_name="GW_Pmin_gap",
        index=False
    )


    residual_common.to_excel(
        writer,
        sheet_name="Residual_common_pool",
        index=False
    )


    common_pool.to_excel(
        writer,
        sheet_name="Frozen_common_pool",
        index=False
    )


    methods.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


# =============================================================================
# 16. FINAL
# =============================================================================

print(
    "\n"
    + "=" * 88
)

print(
    "STAGE 13 COMPLETED"
)

print(
    "=" * 88
)


print(
    f"\nOutput:\n{OUTPUT_FILE}"
)
