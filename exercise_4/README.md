# Exercise 4 – Effect of Model Width and Depth

Exercise 4 investigates how CNN width (the number of kernels) and depth (the number of convolutional layers) affect CIFAR-10 performance, model complexity, training behaviour and generalisation.

## Submission files

- [`../notebooks/Exercise_4_Width_Depth.ipynb`](../notebooks/Exercise_4_Width_Depth.ipynb) – analysis, artifact validation, visualisations and critical discussion.
- [`model.py`](model.py) – reusable `WidthDepthCNN` implementation and the six experiment configurations.
- [`train.py`](train.py) – dataset preparation, training, evaluation, checkpoint export and run-artifact validation.

The notebook is intentionally analysis-only. Training is kept in `train.py` so opening the notebook cannot overwrite the completed assessment artifacts.

## Six experiment configurations

| Study | Configuration | Convolutional layers | Trainable layers |
|---|---|---:|---:|
| Width | Narrow: `8-16` | 2 | 3 |
| Width | Medium: `16-32` | 2 | 3 |
| Width | Wide: `32-64` | 2 | 3 |
| Depth | Shallow: `2 Conv` | 2 | 3 |
| Depth | Medium: `3 Conv` | 3 | 4 |
| Depth | Deep: `4 Conv` | 4 | 5 |

Width experiments vary channel counts while keeping two convolutional stages. Depth experiments add convolutional layers while keeping the channel width at 32. Every model uses ReLU activations, two max-pooling operations and a final linear classifier.

## Dataset and training configuration

The script loads CIFAR-10 and applies `ToTensor()` followed by channel normalization using mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`. The original 50,000-image training partition is split deterministically with seed 42 into:

- 45,000 training images;
- 5,000 validation images;
- 10,000 held-out test images.

All six experiments use the same conditions: seed 42, batch size 64, 15 epochs, Adam, learning rate 0.001 and `CrossEntropyLoss`.

For each configuration, `train.py` records training and validation loss/accuracy, evaluates the held-out test set, saves a checkpoint and writes an individual JSON result. It then creates the consolidated JSON history, CSV comparison, four graphs, a manifest and a completion marker. Artifact validation must pass before `run_complete.json` is written.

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
