# Exercise 4 (Model Width and Depth) Audit

**Audit scope:** `notebooks/Exercise_4_Width_Depth.ipynb`, `exercise_4/model.py`, `exercise_4/train.py`, `exercise_4/README.md`, and the completed run `exercise_4/results/runs/run_20261202T124610317082Z/`.

**Method:** Read-only inspection of source, notebook cells, JSON/CSV artifacts, histories, checkpoint names, manifest and graph-generation code. No training, model loading for execution, graph regeneration or artifact modification was performed.

## Overall finding

**Status: PASS with documentation/nomenclature caveats.** The completed run contains all six required configurations, six checkpoints, six individual result JSON files, consolidated histories, CSV, manifest, completion marker and four graphs. The saved test accuracies match the known values and the per-experiment JSON, histories and CSV are internally consistent. The notebook is analysis-only: it discovers and validates a completed run and does not train models.

The main issues to address before final report submission are terminology and interpretation: the code keys are `depth_2`, `depth_3` and `depth_4`, while their human labels are “Depth 1: Shallow”, “Depth 2: Medium” and “Depth 3: Deep”; and the report must distinguish final epoch-15 values from best validation peaks. The run uses final model states for test evaluation; no best-validation checkpoint is restored.

## Configuration checklist

| Required configuration | Verified implementation | Status |
|---|---|---|
| Width: Narrow | `width_narrow`, channels `[8]` then `[16]`, 2 convolutional layers + FC | **PASS** |
| Width: Medium | `width_medium`, channels `[16]` then `[32]`, 2 convolutional layers + FC | **PASS** |
| Width: Wide | `width_wide`, channels `[32]` then `[64]`, 2 convolutional layers + FC | **PASS** |
| Depth 2 | `depth_2`, two convolutional layers, fixed 32-channel width | **PASS**, label is “Depth 1: Shallow” |
| Depth 3 | `depth_3`, three convolutional layers, fixed 32-channel width | **PASS**, label is “Depth 2: Medium” |
| Depth 4 | `depth_4`, four convolutional layers, fixed 32-channel width | **PASS**, label is “Depth 3: Deep” |

All six configurations appear in `model.py`, `experiment_config.json`, `run_manifest.json`, `experiment_histories.json`, the six individual JSON files and the CSV. The depth naming offset is not a missing experiment, but should be explained consistently in the final report.

## Architecture and parameter counts

`WidthDepthCNN` uses two max-pooling stages, preserving an 8x8 feature map before the final linear classifier. Width experiments vary channel counts while holding two convolutional layers fixed. Depth experiments hold 32 channels per convolution while adding convolutional layers within the two stages.

Verified trainable parameter counts from the individual result JSON files and CSV:

| Configuration | Convolutional layers | Trainable layers | Parameters |
|---|---:|---:|---:|
| Narrow (8-16) | 2 | 3 | **11,642** |
| Medium (16-32) | 2 | 3 | **25,578** |
| Wide (32-64) | 2 | 3 | **60,362** |
| Depth 2 / Shallow | 2 | 3 | **30,634** |
| Depth 3 / Medium | 3 | 4 | **39,882** |
| Depth 4 / Deep | 4 | 5 | **49,130** |

The notebook and `model.py` both count trainable parameters programmatically. The checkpoints and result JSON `checkpoint_filename` fields correspond correctly: `width_narrow.pth`, `width_medium.pth`, `width_wide.pth`, `depth_2.pth`, `depth_3.pth` and `depth_4.pth`.

## Dataset split and test isolation

`train.py` loads CIFAR-10, normalises using mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`, then uses a seeded `random_split` of the 50,000-image training partition into **45,000 training** and **5,000 validation** samples. The separate original CIFAR-10 test partition contains **10,000 images** and is loaded into its own test loader.

The same loaders are passed to all six experiments. Test data is never included in the split and is evaluated only after each model's training loop completes. This supports test-set isolation. The notebook independently documents and reconstructs the same split while validating the existing completed run; it does not use the notebook-created data to overwrite artifacts.

## Training configuration and reproducibility

The run configuration and manifest record the same conditions for all six models:

- random seed: **42**;
- batch size: **64**;
- epochs: **15**;
- optimiser: **Adam**;
- learning rate: **0.001**;
- loss: **CrossEntropyLoss**.

`train.py` sets Python, NumPy and PyTorch CPU/CUDA seeds, enables deterministic cuDNN behaviour and disables cuDNN benchmarking. The split and training DataLoader use explicit seeded generators, and `num_workers=0`. Each experiment resets the seed and loader generator before model creation/training. These controls are stronger than an implicit global seed and support reproducible reruns, subject to hardware/software differences.

Limitations: only one run is available for each configuration; exact results can still vary across PyTorch/CUDA versions or hardware; the run records no repeated-run uncertainty or confidence intervals; and the notebook’s architecture demonstration is separate from the already completed training run. The run manifest and completion marker provide strong artifact traceability.

## Verified metrics

The following values are read from the authoritative run JSON/CSV artifacts. “Final” means the value at epoch 15. “Best validation” is the maximum stored validation accuracy and is not a checkpoint-restored test result.

| Configuration | Final train loss | Final val loss | Final train acc. | Final val acc. | Best val acc. (epoch) | Test loss | Test acc. | Final gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Narrow | 0.8775 | 1.0265 | 69.76% | 64.64% | 66.14% (12) | 1.0274 | **64.95%** | 5.12 pp |
| Medium | 0.6255 | 1.0176 | 78.25% | 67.44% | 69.20% (12) | 1.0030 | **68.95%** | 10.81 pp |
| Wide | 0.3347 | 1.0843 | 88.30% | 70.04% | 71.40% (7) | 1.1135 | **70.30%** | 18.26 pp |
| Depth 2 / Shallow | 0.5741 | 0.9175 | 79.99% | 70.24% | 70.52% (9) | 0.9337 | **69.95%** | 9.75 pp |
| Depth 3 / Medium | 0.4796 | 0.9303 | 83.36% | 71.20% | 72.82% (10) | 0.9415 | **71.06%** | 12.16 pp |
| Depth 4 / Deep | 0.3689 | 0.9154 | 86.98% | 72.86% | 74.22% (8) | 0.9397 | **73.14%** | 14.12 pp |

The six known test accuracies are therefore verified exactly: **64.95%, 68.95%, 70.30%, 69.95%, 71.06% and 73.14%**. Every individual JSON contains a 15-epoch history, and the consolidated history contains the same six keys. The CSV rows match the final histories and stored test metrics.

## Final epoch versus best validation epoch

`run_single_experiment` in `train.py` appends train/validation history for all 15 epochs, then evaluates the current model on the test loader. It does not save or restore the epoch with maximum validation accuracy. The six `.pth` files are saved after this final training state. Thus:

- final validation accuracies are 64.64%, 67.44%, 70.04%, 70.24%, 71.20% and 72.86% respectively;
- best validation accuracies are the higher values shown in the table;
- test accuracies and test losses are final-epoch model evaluations, not best-validation-checkpoint evaluations.

The notebook correctly labels its validation plots as “Final Val Accuracy (Epoch 15)” and “Best Val Accuracy”. The final report should retain this distinction and must not imply that 73.14% test accuracy was obtained from the epoch-8 best-validation checkpoint.

## Graph audit

The completed run contains four graphs:

- `val_accuracy_vs_width_depth.png` — final and best validation accuracy for width and depth groups;
- `training_loss_comparison.png` — training-loss curves for all six models;
- `accuracy_curves_all.png` — train/validation accuracy curves for all six models;
- `complexity_vs_accuracy.png` — parameter count against final validation accuracy and final generalisation gap.

`train.py` generates these graphs directly from the same `all_results` dictionary used to build the CSV and consolidated histories. The notebook loads that completed run, derives its tables and visualisations from the loaded results, and sets `SAVE_GRAPHS = False`; it does not overwrite the stored graph files. The graph data lineage is therefore consistent with the saved histories. Pixel-level image rendering was not performed during this audit, but the source-generation code and artifact names align.

## Assessment of conclusions

The conclusions in the notebook are broadly supported:

- Width: final/test accuracy rises from Narrow **64.95%** to Medium **68.95%** to Wide **70.30%**, while parameters rise from 11,642 to 60,362. The Wide model has the largest final generalisation gap (18.26 pp), supporting a potential overfitting observation.
- Depth: final/test accuracy rises from Depth 2 **69.95%** to Depth 3 **71.06%** to Depth 4 **73.14%**, while parameters rise from 30,634 to 49,130. Depth 4 outperforms Wide despite using fewer parameters than Wide, supporting the stated depth-versus-width comparison under these conditions.
- Training behaviour: all training losses decrease across the 15 epochs; the growing train-validation gaps, especially for Wide, support discussion of capacity and generalisation.

The conclusions must remain scoped to these six architectures, one seeded split, one optimiser/learning rate, 15 epochs and one run. They do not establish universal superiority of depth or guarantee that the trend holds for other widths, depths, regularisation settings or seeds.

## Notebook execution mode

The notebook does **not** train models. Its cells load the newest completed run (or an explicitly requested completed run), validate the completion marker, manifest, six result JSON files, six checkpoints, CSV, histories, configuration and graphs, then produce analysis tables/figures. Historical training cells are disabled markdown cells. The executable training/evaluation pipeline is in `exercise_4/train.py`, with architecture definitions in `exercise_4/model.py`.

This separation is safe for the preserved run, although assessment submission should include the supporting scripts alongside the analysis notebook so the external training implementation is available to the marker.

## Missing evidence and required corrections

1. Explain the `depth_2`/`depth_3`/`depth_4` key names versus the human labels “Depth 1/2/3” to prevent ambiguity.
2. In the final report, label all validation values as final or best and explicitly state that test results use final epoch-15 states.
3. Keep the conclusions scoped to the recorded configurations and single seeded run; do not claim general superiority beyond this experiment.
4. For enhanced reproducibility, preserve the recorded run manifest and completion marker and, in future experiments, record environment versions and repeated-run variation.

## Final status

**PASS with minor documentation corrections.** The six experiments, metrics, checkpoints, histories, CSV, manifest and graphs are present and internally consistent. The required corrections are explanatory only; no retraining or artifact regeneration is required.
