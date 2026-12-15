# Descriptor Adequacy for Materials Selection in Metal–Organic Framework Adsorption Machine Learning

This computational companion examines when pore geometry and chemical descriptors support adsorption prediction and materials selection on unseen framework topologies. The benchmark uses a common cohort of 255,939 ARC-MOF v7 structures, 27 modeled adsorption targets and six descriptor families. An uptake-derived selectivity proxy is evaluated separately from the trained targets.

## Benchmark

- **Representations:** Geo, Enriched geometry, topology, Geo+Topo, revised autocorrelation (RAC) descriptors, and Geo+RAC. Geo+RAC combines Enriched geometry with 146 retained RAC features.
- **Evaluation:** Fixed Ridge, random forest and LightGBM settings, a random reference, and four- and six-fold topology-grouped partitions. Matched nested tuning tests examine budget, search-space and sampler-seed sensitivity for selected targets.
- **Decisions:** Regression qualification uses a primary R² tolerance of 0.02 and paired conditional loss bounds across models, partitions and weightings. Screening leadership is evaluated separately at fold-local shortlist sizes of 100, 500 and 1,000.

Strong regression accuracy does not necessarily imply reliable shortlist recovery. The matched RAC contribution varies with the gas and adsorption state. Three targets qualify for a common regression choice at the primary tolerance, while Geo+RAC consistently leads screening for 18 targets.

## Published analysis reproduction

Use Python 3.11 in an isolated environment. From the repository root:

```bash
python -m pip install -r requirements-analysis.txt
python -B src/publication/supplement_evidence.py
python -B src/publication/make_figures.py
```

The first analysis command verifies the 81 target/tolerance regression decisions and 27 screening decisions from the supplied 3,240 paired contrasts and recall values. The second regenerates the five numerical figures in `build/figures/` and copies the fixed structural-audit illustration. Neither command trains models. Rendering may vary with platform and installed fonts; the exact manuscript figure PDFs are provided in [figures/main](figures/main/).

| Resource | Contents |
| --- | --- |
| [Figures](figures/main/) | Six manuscript figures, including the fixed four-case structural audit |
| [Numerical results](results/final/) | Performance, descriptor contrasts, screening, partition sensitivity and tuning evidence |
| [Table 1](results/final/table_1.csv) and [Table S9](results/final/tolerance_decisions.csv) | Target-level decisions and screening comparisons |
| [Figure 4 structure files](figures/source_data/fig4_structural_audit/) | Four original CIFs, case metadata and file attribution |
| [Scientific source](src/) | Cohort preparation and analysis reproduction |
| [Benchmark implementation](benchmark/) | Model fitting, nested search, split assignments, settings and prediction-level analysis |

## Data and full benchmark reproduction

The input data originate from [ARC-MOF v7](https://doi.org/10.5281/zenodo.16802743). The [full benchmark instructions](benchmark/README.md) identify the source files, exact input fingerprints, model configurations, split assignments and execution prerequisites. The four- and six-fold partitions reuse the same cohort and share the `pcu` holdout; the paired intervals are conditional on the fitted predictions and partition.

The analytical tables required to reproduce the manuscript displays and decisions are supplied. Recomputing prediction-level metrics or bootstrap intervals requires the separately archived per-structure predictions; the large canonical cohort exports and runtime certification artifacts are also not distributed here. The included analysis-only workflow does not require the original fitting runtime.

## Citation and licensing

Cite Hosein Alimardani, Shayan Abaei and Mehrdad Asgari, *Descriptor Adequacy for Materials Selection in Metal–Organic Framework Adsorption Machine Learning*. Cite [ARC-MOF v7](https://doi.org/10.5281/zenodo.16802743) and [CrystalNets.jl](https://doi.org/10.21468/SciPostChem.1.2.005) when using their data or topology assignments. Code is distributed under the existing [MIT license](LICENSE); ARC-MOF data and the supplied CIFs retain their source attribution and [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/).
