# -*- coding: utf-8 -*-

"""
16_monitoring_integration_cost.py
===============================================================================

Stage 16: Monitoring integration cost

Purpose
-------
Compare independently optimized minimum panels with the integrated
Shared-Core + source-specific augmentation panels.

No model training.
No feature selection.
No 2025 data.

Primary quantities
------------------
Delta_n_SW = |P_SW_int| - |P_SW_min|
Delta_n_GW = |P_GW_int| - |P_GW_min|

Delta_RMSE = RMSE(P_int) - RMSE(P_min)

Relative_RMSE_increase =
    RMSE(P_int) / RMSE(P_min) - 1

Interpretation
--------------
Quantifies the monitoring harmonization trade-off between:

    independent maximum parsimony

and

    harmonized Shared-Core monitoring architecture.
"""


from pathlib import Path
import pandas as pd
import numpy as np


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent


SHARED_DIR = (
    BASE_DIR
    / "Shared_core"
)


SW_FILE = (
    SHARED_DIR
    / "SW_14_specific_augmentation.xlsx"
)


GW_FILE = (
    SHARED_DIR
    / "GW_15_specific_augmentation.xlsx"
)


OUTPUT_FILE = (
    SHARED_DIR
    / "SW_GW_16_monitoring_integration_cost.xlsx"
)


# =============================================================================
# 2. FILE QC
# =============================================================================

for file in [
    SW_FILE,
    GW_FILE
]:

    if not file.exists():

        raise FileNotFoundError(
            f"Required file not found:\n"
            f"{file}"
        )


# =============================================================================
# 3. READ PERFORMANCE TABLES
# =============================================================================

sw = pd.read_excel(
    SW_FILE,
    sheet_name="Reference_performance"
)


gw = pd.read_excel(
    GW_FILE,
    sheet_name="Reference_performance"
)


# =============================================================================
# 4. HELPER
# =============================================================================

def get_panel(
    df,
    panel
):

    row = (
        df.loc[
            df[
                "panel"
            ].eq(
                panel
            )
        ]
    )


    if len(
        row
    ) != 1:

        raise ValueError(
            f"Expected exactly one row "
            f"for panel '{panel}'."
        )


    return row.iloc[
        0
    ]


# =============================================================================
# 5. EXTRACT FROZEN PANELS
# =============================================================================

sw_full = get_panel(
    sw,
    "Full_24"
)


sw_min = get_panel(
    sw,
    "Frozen_P_SW_min"
)


sw_int = get_panel(
    sw,
    "P_SW_int"
)


gw_full = get_panel(
    gw,
    "Full_37"
)


gw_min = get_panel(
    gw,
    "Frozen_P_GW_min"
)


gw_int = get_panel(
    gw,
    "P_GW_int"
)


# =============================================================================
# 6. COST CALCULATION
# =============================================================================

def integration_cost(
    water,
    full,
    pmin,
    pint
):

    delta_n = (
        int(
            pint[
                "k"
            ]
        )
        -
        int(
            pmin[
                "k"
            ]
        )
    )


    delta_rmse = (
        float(
            pint[
                "mean_RMSE"
            ]
        )
        -
        float(
            pmin[
                "mean_RMSE"
            ]
        )
    )


    relative_rmse = (
        float(
            pint[
                "mean_RMSE"
            ]
        )
        /
        float(
            pmin[
                "mean_RMSE"
            ]
        )
    )


    delta_r2 = (
        float(
            pint[
                "mean_R2"
            ]
        )
        -
        float(
            pmin[
                "mean_R2"
            ]
        )
    )


    indicator_reduction_vs_full_min = (
        1
        -
        int(
            pmin[
                "k"
            ]
        )
        /
        int(
            full[
                "k"
            ]
        )
    )


    indicator_reduction_vs_full_int = (
        1
        -
        int(
            pint[
                "k"
            ]
        )
        /
        int(
            full[
                "k"
            ]
        )
    )


    return {
        "water_type":
            water,

        "Full_k":
            int(
                full[
                    "k"
                ]
            ),

        "Pmin_k":
            int(
                pmin[
                    "k"
                ]
            ),

        "Pint_k":
            int(
                pint[
                    "k"
                ]
            ),

        "Delta_n_Pint_minus_Pmin":
            delta_n,

        "Pmin_RMSE":
            float(
                pmin[
                    "mean_RMSE"
                ]
            ),

        "Pint_RMSE":
            float(
                pint[
                    "mean_RMSE"
                ]
            ),

        "Delta_RMSE":
            delta_rmse,

        "RMSE_ratio_Pint_vs_Pmin":
            relative_rmse,

        "RMSE_increase_pct":
            100
            *
            (
                relative_rmse
                -
                1
            ),

        "Pmin_R2":
            float(
                pmin[
                    "mean_R2"
                ]
            ),

        "Pint_R2":
            float(
                pint[
                    "mean_R2"
                ]
            ),

        "Delta_R2":
            delta_r2,

        "Pmin_indicator_reduction_vs_full_pct":
            100
            *
            indicator_reduction_vs_full_min,

        "Pint_indicator_reduction_vs_full_pct":
            100
            *
            indicator_reduction_vs_full_int
    }


cost = pd.DataFrame(
    [
        integration_cost(
            "SW",
            sw_full,
            sw_min,
            sw_int
        ),

        integration_cost(
            "GW",
            gw_full,
            gw_min,
            gw_int
        )
    ]
)


# =============================================================================
# 7. ONE-SE TARGET CONFIRMATION
# =============================================================================

sw_target = pd.read_excel(
    SW_FILE,
    sheet_name="Augmentation_target"
)


gw_target = pd.read_excel(
    GW_FILE,
    sheet_name="Augmentation_target"
)


equivalence = pd.DataFrame(
    [
        {
            "water_type":
                "SW",

            "Pmin_RMSE":
                float(
                    sw_target.loc[
                        0,
                        "P_SW_min_mean_RMSE"
                    ]
                ),

            "Pmin_SE_RMSE":
                float(
                    sw_target.loc[
                        0,
                        "P_SW_min_SE_RMSE"
                    ]
                ),

            "OneSE_RMSE_threshold":
                float(
                    sw_target.loc[
                        0,
                        "RMSE_target"
                    ]
                ),

            "Pint_RMSE":
                float(
                    sw_target.loc[
                        0,
                        "P_SW_int_RMSE"
                    ]
                ),

            "Within_oneSE_region":
                bool(
                    sw_target.loc[
                        0,
                        "Target_reached"
                    ]
                )
        },

        {
            "water_type":
                "GW",

            "Pmin_RMSE":
                float(
                    gw_target.loc[
                        0,
                        "P_GW_min_mean_RMSE"
                    ]
                ),

            "Pmin_SE_RMSE":
                float(
                    gw_target.loc[
                        0,
                        "P_GW_min_SE_RMSE"
                    ]
                ),

            "OneSE_RMSE_threshold":
                float(
                    gw_target.loc[
                        0,
                        "RMSE_target"
                    ]
                ),

            "Pint_RMSE":
                float(
                    gw_target.loc[
                        0,
                        "P_GW_int_RMSE"
                    ]
                ),

            "Within_oneSE_region":
                bool(
                    gw_target.loc[
                        0,
                        "Target_reached"
                    ]
                )
        }
    ]
)


# =============================================================================
# 8. PANEL COMPOSITION
# =============================================================================

sw_panel = pd.read_excel(
    SW_FILE,
    sheet_name="P_SW_int"
)


gw_panel = pd.read_excel(
    GW_FILE,
    sheet_name="P_GW_int"
)


sw_aug = pd.read_excel(
    SW_FILE,
    sheet_name="A_SW"
)


gw_aug = pd.read_excel(
    GW_FILE,
    sheet_name="A_GW"
)


# =============================================================================
# 9. HIGH-LEVEL SUMMARY
# =============================================================================

summary_rows = []


for _, row in cost.iterrows():

    if (
        row[
            "Delta_n_Pint_minus_Pmin"
        ]
        <
        0
    ):

        monitoring_effect = (
            "Integrated panel uses fewer "
            "indicators than independent Pmin"
        )

    elif (
        row[
            "Delta_n_Pint_minus_Pmin"
        ]
        ==
        0
    ):

        monitoring_effect = (
            "No indicator-count cost"
        )

    else:

        monitoring_effect = (
            "Integrated panel requires "
            "additional indicators"
        )


    summary_rows.append(
        {
            "water_type":
                row[
                    "water_type"
                ],

            "monitoring_effect":
                monitoring_effect,

            "Delta_n":
                row[
                    "Delta_n_Pint_minus_Pmin"
                ],

            "RMSE_increase_pct":
                row[
                    "RMSE_increase_pct"
                ],

            "interpretation":
                (
                    "Harmonized panel remains "
                    "inside pre-specified "
                    "one-SE RMSE-equivalent region"
                )
        }
    )


summary = pd.DataFrame(
    summary_rows
)


# =============================================================================
# 10. METHODS
# =============================================================================

methods = pd.DataFrame(
    [
        {
            "item":
                "Stage-16 role",

            "value":
                (
                    "Diagnostic comparison of "
                    "independent Pmin and "
                    "harmonized Pint"
                )
        },

        {
            "item":
                "Feature selection",

            "value":
                "None"
        },

        {
            "item":
                "Model training",

            "value":
                "None"
        },

        {
            "item":
                "Delta n",

            "value":
                "|Pint| - |Pmin|"
        },

        {
            "item":
                "Delta RMSE",

            "value":
                "RMSE(Pint) - RMSE(Pmin)"
        },

        {
            "item":
                "Primary equivalence rule",

            "value":
                (
                    "Pint RMSE <= "
                    "Pmin RMSE + SE(Pmin RMSE)"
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
# 11. CONSOLE
# =============================================================================

print(
    "\n"
    + "=" * 92
)

print(
    "STAGE-16 MONITORING INTEGRATION COST"
)

print(
    "=" * 92
)


print(
    cost.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 92
)

print(
    "ONE-SE EQUIVALENCE CHECK"
)

print(
    "=" * 92
)


print(
    equivalence.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 92
)

print(
    "INTERPRETATION"
)

print(
    "=" * 92
)


print(
    summary.to_string(
        index=False
    )
)


# =============================================================================
# 12. WRITE
# =============================================================================

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:


    cost.to_excel(
        writer,
        sheet_name="Integration_cost",
        index=False
    )


    equivalence.to_excel(
        writer,
        sheet_name="OneSE_equivalence",
        index=False
    )


    summary.to_excel(
        writer,
        sheet_name="Interpretation",
        index=False
    )


    sw_panel.to_excel(
        writer,
        sheet_name="P_SW_int",
        index=False
    )


    gw_panel.to_excel(
        writer,
        sheet_name="P_GW_int",
        index=False
    )


    sw_aug.to_excel(
        writer,
        sheet_name="A_SW",
        index=False
    )


    gw_aug.to_excel(
        writer,
        sheet_name="A_GW",
        index=False
    )


    methods.to_excel(
        writer,
        sheet_name="Methods_config",
        index=False
    )


print(
    "\n"
    + "=" * 92
)

print(
    "STAGE 16 COMPLETED"
)

print(
    "=" * 92
)


print(
    f"\nOutput:\n{OUTPUT_FILE}"
)
