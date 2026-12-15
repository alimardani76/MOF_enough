# Numerical evidence

The tables in [final](final/) support the manuscript's six figures and scientific comparisons. The full-precision benchmark summaries are in [final/benchmark](final/benchmark/).

| Analysis | Data |
| --- | --- |
| Topology transfer and descriptor performance | `transfer_fold_summaries.csv`, `grouped_atlas.csv`, `descriptor_contrasts.csv`, `partition_leaders.csv` |
| Regression and screening decisions | `eligible_descriptor_partition_contrasts.csv`, `tolerance_decisions.csv`, `table_1.csv`, `screening_contrasts.csv` |
| Matched tuning sensitivity | `hpo_paired_effects.csv`, `hpo_effect_summary.csv`, `hpo_rank_changes.csv`, `hpo_capacity_boundaries.csv` |
| Target construction | `process_reconstruction.csv`, `reference_input_selectivity.csv` |
| Structure-level audit | `existing_figure4_cases.csv` |

The paired descriptor contrast stores the right family's score minus the left family's score. To reverse a contrast, negate the point difference and swap and negate the bounds. The grouped atlas also provides the empirical Recall@100, @500 and @1000. The comparison rules and partition definitions are in [benchmark/design](../benchmark/design/).

The [analysis reproduction instructions](../README.md#published-analysis-reproduction) verify decisions and reproduce the manuscript plots from these stored results. See [benchmark documentation](../benchmark/README.md) for prediction-level replay requirements.
