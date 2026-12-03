# Exercise 1 – Multi-Layer Perceptron

This directory contains the completed Exercise 1 CIFAR-10 MLP notebook and its preserved result artefacts.

## Architecture

The classifier has three trainable dense layers:

```text
Flatten → Linear(3072, 512) → ReLU
        → Linear(512, 256) → ReLU
        → Linear(256, 10)
```

The model contains **1,707,274 trainable parameters**.

## Dataset and preprocessing

- Dataset: CIFAR-10 using torchvision.datasets.CIFAR10.
- Training partition: 45,000 images.
- Validation partition: 5,000 images from the original training partition.
- Test partition: the original 10,000 CIFAR-10 test images, kept separate.
- Normalisation:
  - mean (0.4914, 0.4822, 0.4465);
  - standard deviation (0.2470, 0.2435, 0.2616).
- Split seed: 42.

The notebook resolves the shared dataset from the repository-level data/ directory. It does not move or duplicate the dataset.

## Training configuration

- Epochs: 10
- Batch size: 128
- Optimiser: Adam
- Learning rate: 0.001
- Loss: CrossEntropyLoss
- Random seed: 42

## Preserved results

The verified result file is [results/mlp_results.json](results/mlp_results.json).

| Metric | Value |
|---|---:|
| Final training accuracy | 71.23% |
| Best validation accuracy | 52.48% |
| Test accuracy | 52.94% |
| Test loss | 1.5779 |

The loss and accuracy histories show a widening training/validation gap, consistent with overfitting in the later epochs.

## Graphs

- [graphs/mlp_loss.png](graphs/mlp_loss.png)
- [graphs/mlp_accuracy.png](graphs/mlp_accuracy.png)

These are the existing experiment graphs. They were moved without regeneration or modification.

## Running the notebook

From the repository root:

```bash
jupyter notebook
```

Open notebooks/exercise_1_mlp.ipynb. The path resolver supports launching the notebook with either the repository root or notebooks/ as the working directory.

Executing the result/graph cells will write to exercise_1/results/ and exercise_1/graphs/. Do not execute training or export cells unless a new experiment run is intentionally being created.
