# Source Staging Validation

**Staging folder:** `submission_staging/source/`

**Scope:** Clean source-submission staging only. Original project files, experiment results and graphs were copied, not modified. No ZIP was created and no training was run.

## Overall status

**PASS with one unresolved submission decision.** The staging folder contains exactly the four primary notebooks, required Exercise 2 and Exercise 4 source scripts, dependencies, documentation and the complete preserved Exercise 4 run required by the analysis-only notebook. No datasets, backups, virtual environments, caches, compiled files or credential patterns were copied.

The remaining decision is assessment-policy related: confirm that including the external Exercise 4 `model.py`/`train.py` alongside the analysis-only notebook satisfies the marker's executable-notebook expectation. The files are staged together so they are not silently omitted.

## Validation results

| Check | Result | Evidence |
|---|---|---|
| Exactly four primary exercise notebooks | **PASS** | Four files under `submission_staging/source/notebooks/`, all with the required names. |
| Notebook JSON parsing | **PASS** | All four notebooks parse as nbformat 4 JSON. Cell counts: E1 20, E2 19, E3 15, E4 23. |
| E2 supporting files | **PASS** | `exercise_2/model.py`, `exercise_2/train.py`, result JSON, graph and corrected report staged. |
| E4 supporting files | **PASS** | `exercise_4/model.py`, `exercise_4/train.py` and README staged. |
| E4 completed run | **PASS** | Run ID `run_20261202T124610317082Z`, six checkpoints, six result JSON files, histories, CSV, manifest, completion marker and four graphs all exist. |
| E4 notebook artifact discovery | **PASS** | Preserved relative path `exercise_4/results/runs/run_20261202T124610317082Z/` exists under staging; manifest reports six experiments and four graphs. |
| Requirements/dependencies | **PASS** | `requirements.txt`, `requirements-ci.txt`, `requirements-cuda.txt` staged. |
| Dataset instructions | **PASS** | Root `README.md`, `STAGING_README.md`, Exercise 1 README and Exercise 4 README explain CIFAR-10 download/access and paths. Raw data is excluded. |
| Reproduction documentation | **PASS** | Staging README, root README, E1 README and E4 README provide notebook launch and training-script guidance. E2/E3 implementation remains in the notebooks. |
| Backup/temporary exclusions | **PASS** | No `*.backup-*`, cache, compiled or temporary files are staged. |
| Dataset/virtual-environment exclusions | **PASS** | No `data/`, CIFAR archive, `.venv/`, `__pycache__`, `.pyc` or editor/cache directories are staged. |
| Secret/credential scan | **PASS** | No API-key, token, password, private-key or credential-pattern files were found in staging. |
| Original artifact preservation | **PASS** | Staging was created by copying; source result/checkpoint/graph files were not edited or regenerated. |

## Exact staged file list

### Root and documentation

```text
STAGING_README.md
README.md
.gitignore
requirements.txt
requirements-ci.txt
requirements-cuda.txt
docs/assessment-requirements.md
docs/project-structure.md
```

### Notebooks

```text
notebooks/exercise_1_mlp.ipynb
notebooks/Exercise_2_CNN.ipynb
notebooks/Exercise_3_Regularisation.ipynb
notebooks/Exercise_4_Width_Depth.ipynb
```

### Exercise 1

```text
exercise_1/README.md
exercise_1/results/mlp_results.json
exercise_1/graphs/mlp_loss.png
exercise_1/graphs/mlp_accuracy.png
```

### Exercise 2

```text
exercise_2/model.py
exercise_2/train.py
exercise_2/EXERCISE_2_REPORT.md
exercise_2/results/exercise_2_results.json
exercise_2/exercise_2_cnn_vs_mlp_curves.png
```

### Exercise 3

```text
exercise_3/results/experiment_config.json
exercise_3/results/experiment_histories.json
exercise_3/results/exercise_3_comparison.csv
exercise_3/graphs/accuracy_comparison.png
exercise_3/graphs/generalisation_gap.png
exercise_3/graphs/loss_comparison.png
exercise_3/graphs/test_accuracy_comparison.png
```

### Exercise 4 source and completed run

```text
exercise_4/README.md
exercise_4/model.py
exercise_4/train.py
exercise_4/results/runs/run_20261202T124610317082Z/depth_2.pth
exercise_4/results/runs/run_20261202T124610317082Z/depth_2_result.json
exercise_4/results/runs/run_20261202T124610317082Z/depth_3.pth
exercise_4/results/runs/run_20261202T124610317082Z/depth_3_result.json
exercise_4/results/runs/run_20261202T124610317082Z/depth_4.pth
exercise_4/results/runs/run_20261202T124610317082Z/depth_4_result.json
exercise_4/results/runs/run_20261202T124610317082Z/width_medium.pth
exercise_4/results/runs/run_20261202T124610317082Z/width_medium_result.json
exercise_4/results/runs/run_20261202T124610317082Z/width_narrow.pth
exercise_4/results/runs/run_20261202T124610317082Z/width_narrow_result.json
exercise_4/results/runs/run_20261202T124610317082Z/width_wide.pth
exercise_4/results/runs/run_20261202T124610317082Z/width_wide_result.json
exercise_4/results/runs/run_20261202T124610317082Z/experiment_config.json
exercise_4/results/runs/run_20261202T124610317082Z/experiment_histories.json
exercise_4/results/runs/run_20261202T124610317082Z/exercise_4_comparison.csv
exercise_4/results/runs/run_20261202T124610317082Z/run_manifest.json
exercise_4/results/runs/run_20261202T124610317082Z/run_complete.json
exercise_4/results/runs/run_20261202T124610317082Z/graphs/accuracy_curves_all.png
exercise_4/results/runs/run_20261202T124610317082Z/graphs/complexity_vs_accuracy.png
exercise_4/results/runs/run_20261202T124610317082Z/graphs/training_loss_comparison.png
exercise_4/results/runs/run_20261202T124610317082Z/graphs/val_accuracy_vs_width_depth.png
```

The staging folder contains **52 files** (approximately 4.99 MB). The E4 run artifacts are intentionally included because the notebook is analysis-only and otherwise cannot validate the completed run without retraining.

## Unresolved dependency/execution issue

The source package is structurally ready, but Exercise 4's notebook does not contain its own training loop. It relies on the staged `exercise_4/model.py`, `exercise_4/train.py` and completed run. Before submission, confirm with the module team that this external-script arrangement is accepted under the brief's “executable notebooks” wording. No other missing required source dependency was identified.

## Final status

**PASS (pending policy confirmation).** The clean staging folder is ready for review and later ZIP creation. No original project files or experiment artifacts were changed.
