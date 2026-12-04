# Exercise 4 – Effect of Model Width and Depth

Exercise 4 investigates how CNN width (the number of kernels) and depth (the number of convolutional layers) affect CIFAR-10 performance, model complexity, training behaviour and generalisation.

## Submission files

- [`../notebooks/Exercise_4_Width_Depth.ipynb`](../notebooks/Exercise_4_Width_Depth.ipynb) – analysis, artifact validation, visualisations and critical discussion.
- [`model.py`](model.py) – reusable `WidthDepthCNN` implementation and the six experiment configurations.
- [`train.py`](train.py) – dataset preparation, training, evaluation, checkpoint export and run-artifact validation.

The notebook is intentionally analysis-only. Training is kept in `train.py` so opening the notebook cannot overwrite the completed assessment artifacts.

## Six experiment configurations

| Study | Internal key | Displayed label | Configuration | Convolutional layers | Trainable layers |
|---|---|---|---|---:|---:|
| Width | `width_narrow` | Width 1: Narrow | `8-16` | 2 | 3 |
| Width | `width_medium` | Width 2: Medium | `16-32` | 2 | 3 |
| Width | `width_wide` | Width 3: Wide | `32-64` | 2 | 3 |
| Depth | `depth_2` | Depth 1: Shallow | `2 Conv` | 2 | 3 |
| Depth | `depth_3` | Depth 2: Medium | `3 Conv` | 3 | 4 |
| Depth | `depth_4` | Depth 3: Deep | `4 Conv` | 4 | 5 |

The depth key names identify the number of convolutional layers (`depth_2`, `depth_3` and `depth_4`), while the displayed labels number the three depth-study entries as Depth 1, Depth 2 and Depth 3. Thus `depth_2` is the displayed “Depth 1: Shallow” configuration, `depth_3` is “Depth 2: Medium”, and `depth_4` is “Depth 3: Deep”. This mapping follows `EXPERIMENT_CONFIGS` in `model.py` and is not a separate architectural variation.

Width experiments vary channel counts while keeping two convolutional stages. Depth experiments add convolutional layers while keeping the channel width at 32. Every model uses ReLU activations, two max-pooling operations and a final linear classifier.

## Dataset and training configuration

The script loads CIFAR-10 and applies `ToTensor()` followed by channel normalization using mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`. The original 50,000-image training partition is split deterministically with seed 42 into:

- 45,000 training images;
- 5,000 validation images;
- 10,000 held-out test images.

All six experiments use the same conditions: seed 42, batch size 64, 15 epochs, Adam, learning rate 0.001 and `CrossEntropyLoss`.

For each configuration, `train.py` records training and validation loss/accuracy, evaluates the held-out test set, saves a checkpoint and writes an individual JSON result. It then creates the consolidated JSON history, CSV comparison, four graphs, a manifest and a completion marker. Artifact validation must pass before `run_complete.json` is written.

The comparison CSV reports final epoch-15 training and validation metrics. Each result also records the best validation accuracy observed across the 15 epochs. Test loss and test accuracy are evaluated using the final epoch-15 model state; no best-validation checkpoint is restored for test evaluation.

## Dependencies

Install the repository dependencies from the repository root. Use the CPU/CI baseline for CPU environments:

```bash
python -m pip install -r requirements.txt
```

For the existing CUDA-enabled Windows environment, use:

```bash
python -m pip install -r requirements-cuda.txt
```

## Run a new six-experiment training run

From the repository root:

```bash
python exercise_4/train.py
```

This command trains all six configurations and creates a new timestamped directory under `exercise_4/results/runs/`. It never reuses or overwrites an existing run. Training is not required to inspect the completed results and must not be started merely to open the notebook.

## Inspect the completed run without retraining

The completed run currently used by the notebook is:

```text
exercise_4/results/runs/run_20261202T124610317082Z/
```

It contains six checkpoints, six individual result JSON files, `experiment_histories.json`, `exercise_4_comparison.csv`, `experiment_config.json`, `run_manifest.json`, `run_complete.json` and four graphs under `graphs/`.

Launch the analysis notebook from the repository root:

```bash
jupyter notebook notebooks/Exercise_4_Width_Depth.ipynb
```

Alternatively, start Jupyter in `notebooks/` and open `Exercise_4_Width_Depth.ipynb`. The notebook discovers the newest completed run under `exercise_4/results/runs/`, validates its artifacts and derives all tables and visualisations from the loaded run. It does not train models, save checkpoints or regenerate graphs.

To inspect a specific completed run, set `EXERCISE_4_RUN_ID` to that run directory name before opening the notebook. Do not set it to an incomplete run.

## Reproducibility and preservation

The completed run is preserved as assessment evidence. Do not delete, move or overwrite its checkpoints, JSON files, CSV, manifest, completion marker or graphs. If a new experiment is intentionally required, run `train.py`; the new run will be isolated in its own timestamped directory.

Conclusions drawn from the run apply only to these six tested configurations, the recorded CIFAR-10 split, the single seed (42), and the stated 15-epoch training conditions. They should not be generalised to all CNN architectures or other hyperparameter settings.
