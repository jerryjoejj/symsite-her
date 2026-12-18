# Supplementary data for SymSite-HER

These files accompany the study of hydrogen adsorption on multimetallic single-atom models. The CSV files use electronvolts (eV) for adsorption free energies and millielectronvolts (meV) for exchange differences. Each physical ID groups two arrangements related by exchange of the remote metals.

| Data | Coverage | File |
|---|---|---|
| Predicted adsorption free energies, uncertainties and available DFT results (Table S1) | 137 all-3d candidates, 54 with comparable DFT values | [ESI_all_3d_candidates.csv](ESI_all_3d_candidates.csv) |
| Original, exchange-invariant and ordered rankings | Top 30 for each model | [ESI_all_3d_top30_comparison.csv](ESI_all_3d_top30_comparison.csv) |
| Cross-validation folds and data roles | 995 physical IDs | [ESI_cross_validation_folds_995.csv](ESI_cross_validation_folds_995.csv) |
| Remote-site exchange and out-of-fold predictions | 995 compositions, including 203 pairs | [ESI_remote_exchange_995.csv](ESI_remote_exchange_995.csv) |
| Recalculated remote-site exchange differences | 56 pairs | [ESI_remote_exchange_recalculated_56.csv](ESI_remote_exchange_recalculated_56.csv) |
| Relaxed and fixed Co–Cu–Fe–Zn structures (Section S1.13) | Four extended XYZ frames | [ESI_CoCuFeZn_geometries.xyz](ESI_CoCuFeZn_geometries.xyz) |

## Reading the tables

In the candidate list, a blank DFT energy means that no value was available under the original screening protocol. In the ranking comparison, each row gives the compositions at the same rank across three lists. The compositions can differ. The fold and exchange tables can be joined on `Physical_ID`. A composition with a single observed arrangement has no measured exchange difference.

## Reading the structures

The XYZ file gives Cartesian coordinates and lattice vectors in ångströms. Each frame records the geometry, plane-wave cutoff, k-point sampling and energy without entropy in eV.

| Frame | Structure | Cutoff | Sampling |
|---|---|---:|---|
| 1 | Relaxed dispersed structure, clean | 600 eV | 5×5×1 |
| 2 | Relaxed dispersed structure with adsorbed H | 600 eV | 5×5×1 |
| 3 | Fixed dispersed structure, clean | 400 eV | Γ |
| 4 | Relaxed aggregate, clean | 400 eV | Γ |

Section S1.13 compares frames 3 and 4 in the same cell. The aggregate was relaxed and the dispersed structure was evaluated at fixed coordinates. The 10.34 eV difference per cell applies only to these two geometries.
