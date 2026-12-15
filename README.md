# Surface-water and groundwater WQI monitoring architecture

This release contains the analysis workflow and frozen outputs supporting the manuscript submitted to *Environmental Modelling & Software* in November 2026. The workflow reconstructs source-specific reference WQIs, selects minimum monitoring panels, identifies a minimax Shared Core, adds source-specific indicators, quantifies selection stability, and evaluates the frozen architecture on held-out 2025 observations.

## Data partition and leakage control

- Development period: 2021?2024.
- Independent temporal test: 2025.
- Surface water and groundwater are processed independently until Shared Core optimization.
- Eligibility, preprocessing medians, model tuning, SHAP/PFI ranking, panel selection, augmentation, and bootstrap stability use development data only.
- The 2025 records are used only by Stage 18 for final same-engine evaluation.
- The raw workbooks in `data/raw/` are included for reproducibility. They are renamed to ASCII filenames for portability.

## Run order

Run from this directory. Each script resolves paths relative to its own location.

| Stage | Script | Purpose |
|---|---|---|
| 1 | `01_SW_screening.py`, `01_GW_screening.py` | Indicator eligibility and parsing/QC |
| 2 | `02_reference_WQI_primary.py`, `02_GW_reference_WQI_primary.py` | Regulatory-anchored reference WQIs |
| 3 | `03_SW_WQI_diagnostics.py`, `03_GW_WQI_diagnostics.py` | WQI diagnostics |
| 4 | `04_SW_ML_surrogate.py`, `04_GW_ML_surrogate.py` | Temporally constrained surrogate models |
| 5?6 | `05_*_SHAP.py`, `06_*_PFI.py` | OOF SHAP, PFI and consensus ranking |
| 7 | `07_*_minimum_panel.py` | Independent minimum panels |
| 8 | `08_*_selection_stability_bootstrap.py` | Source-level bootstrap stability |
| 9 | `09_SharedCore_candidate_pool.py` | Harmonized candidate universe |
| 10?12 | `10_12_SharedCore_minimax_forward_Stage7_temporal.py` | Minimax forward Shared Core |
| 13 | `13_SharedCore_information_coverage.py` | Core coverage diagnostics |
| 14?15 | `14_SW_specific_augmentation.py`, `15_GW_specific_augmentation.py` | Source-specific augmentation |
| 16 | `16_monitoring_integration_cost.py` | Harmonization cost |
| 17 | `17_integrated_selection_stability_bootstrap.py` | Integrated architecture stability |
| 18 | `18_SharedCore_2025_independent_validation.py` | Frozen 2025 independent validation |

The included output folders contain the frozen results used in the manuscript. Re-running bootstrap stages can take substantial time and requires the scientific Python dependencies listed below.

## Directory map

- `data/raw/` raw surface-water and groundwater workbooks.
- `SW_WQI_outputs/` surface-water stages 1?8, including figures and retained models.
- `GW_WQI_outputs/` groundwater stages 1?8, including retained models.
- `Shared_core/` stages 9?18 and frozen Stage 18 models.
- `docs/` reserved for supplementary documentation.

## Environment

Python 3.10 or 3.11 is recommended. Core packages are `numpy`, `pandas`, `openpyxl`, `scikit-learn`, `joblib`, `shap`, `xgboost`, `lightgbm`, and `matplotlib`. Use a clean environment and pin versions before reproducing numerical results. The serialized models were generated with the environment used for the manuscript analysis.

## Main frozen results

- SW reference panel: 24 indicators.
- GW reference panel: 37 indicators.
- SW-Min: 13 indicators.
- GW-Min: 12 indicators.
- Shared Core: NH4+-N, Cl-, pH, and SO42-.
- Integrated SW and GW panels: 11 indicators each.
- Independent validation is reported in `Shared_core/SW_GW_18_2025_independent_validation.xlsx`.

## Reproducibility note

The release is a cleaned copy of the working analysis directory. Absolute project-root paths were replaced with paths relative to the release directory, and temporary web-capture files, Python bytecode, duplicate FAST scripts, and bootstrap checkpoints were omitted. The original working directory was not modified.
