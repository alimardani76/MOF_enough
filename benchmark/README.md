# Full benchmark reproduction

## Cohort and splits

Obtain the geometry, topology, RAC, gas-specific uptake and process tables from the [ARC-MOF v7 deposit](https://doi.org/10.5281/zenodo.16802743). The [input list and MD5 fingerprints](../data_manifest/raw_file_md5_manifest.csv) identify the files used. Place them beside [the cohort preparation script](../src/step1_prepare_dataset/step1_data_merge.py) and run it in a working copy:

    python -B src/step1_prepare_dataset/step1_data_merge.py

The script performs the strict common-cohort merge, endpoint and process target construction, engineered geometry and target-blind upstream RAC filtering. The executed code fits median imputation, Ridge scaling and topology one-hot encoding within each training fold.

The exact [column manifest](data/column_manifest.json), [cache identity](data/cache_identity.json), [protocol](design/protocol.json), [fit matrix](design/FIT_MATRIX.csv.gz) and [outer and inner assignments](splits/) are supplied. Indices refer to the ordered IDs recorded in the cache identity. Use the archived matching revision_data.csv and frozen.parquet under benchmark/data for byte-exact replay. Rebuilding the source CSV from raw tables is possible with the preparation code, but identical export bytes are not guaranteed. The production runner checks their hashes. The freeze_design.py generator documents the reconstruction from archived historical split inputs and the frozen seed rules. It is not necessary to regenerate the supplied split assignments.

## Execution

The preserved [scientific modules](src/) implement fixed-setting Experiment A, B and C nested search and refits, and prediction-level analysis. See the [experiment protocol](design/protocol.json), [nested target and family selections](design/NESTED_DESCRIPTOR_SELECTIONS.csv) and [analysis rules](design/analysis_rules.json).

The recorded environment is [Windows x86-64 CPython 3.13.13](../results/final/verified_production_environment.json) with [these package versions](runtime/requirements.txt) and the [local NumPy 1.26.4 wheel and hashes](runtime/numpy_wheel_provenance.json). Stock NumPy 1.26.4 wheels do not reproduce the recorded CPython 3.13 build. The [runtime profile](../results/final/verified_production_profile.json) records verified oneDAL CPU train/infer for RF with host fallback disabled. The original wheel, environment, reference predictions and receiving certification artifacts are not distributed in this repository. A fresh full replay requires access to those archived materials and host validation.

For a replay with those prerequisites restored, the original entry points run from the root as follows. The roster digest binds the exact included design. The materialization command prints the runtime-bound digest, which must be substituted for BOUND_SHA in the later commands. Certification and preflight are local admission checks in the original implementation.

    python -B benchmark/src/bind_runtime.py
    python -B benchmark/src/production.py --scientific-sha256 cdef2d1257308ee38d54f5a0cd9d1272e9ee9fe6993f2aaa7b8042fb11a84485
    python -B benchmark/src/receive.py --certify
    python -B benchmark/src/preflight.py --expected-bound-sha256 BOUND_SHA
    python -B benchmark/src/production.py --scientific-sha256 cdef2d1257308ee38d54f5a0cd9d1272e9ee9fe6993f2aaa7b8042fb11a84485 --execute-bound-sha256 BOUND_SHA
    python -B benchmark/src/analysis.py --expected-bound-sha256 BOUND_SHA --output benchmark/campaigns/paper5/analysis

The prediction-level analysis needs the complete committed outer predictions and trial records. The publication intermediate exporter at src/publication/build_revision_data.py also expects the archived fit index and commit manifests to reproduce the structural-example ranks and tuning summaries from those originals. None of these full-replay commands were run for the repository update. The [published analysis workflow](../README.md#published-analysis-reproduction) uses stored results instead.
