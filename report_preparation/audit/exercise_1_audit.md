# Exercise 1 (MLP) Audit

**Audit scope:** `notebooks/exercise_1_mlp.ipynb`, `exercise_1/results/mlp_results.json`, the two saved Exercise 1 graphs, `exercise_1/README.md`, and the Exercise 1 requirements recorded in `docs/assessment-requirements.md`.

**Method:** Read-only inspection of the notebook source and stored outputs, JSON history, graph-generation cells and documentation. No model training or artifact regeneration was performed.

## Overall finding

**Assessment status: PASS with reproducibility/documentation caveats.** The notebook implements the required three-layer MLP, uses a 45,000/5,000 train-validation split and isolated 10,000-image CIFAR-10 test set, records training/validation history, evaluates the test set, and saves the required loss plot. The saved JSON and notebook outputs agree on the reported headline metrics. The main remaining weaknesses are that the JSON does not persist the random seed or split sizes, the DataLoader shuffle generator is implicit, deterministic CUDA settings are not enabled, and no best-model checkpoint or explicit best epoch is recorded.

## Requirements checklist

| Requirement | Evidence | Status |
|---|---|---|
| Implement an MLP with three trainable layers | Notebook cell 9 defines `Linear(3072,512)`, `Linear(512,256)` and `Linear(256,10)`. `Flatten` and `ReLU` have no trainable parameters. | **PASS** |
| Select activation, loss and optimiser | Cells 9–10 use ReLU, `CrossEntropyLoss` and Adam with learning rate 0.001. | **PASS** |
| Implement preprocessing, training and evaluation in PyTorch | Cells 2, 8, 11–13 and 16 implement CIFAR-10 loading/transforms, backpropagation, validation and test evaluation. | **PASS** |
| Report training and test performance | Cell 17 writes final training accuracy, test accuracy and test loss; the notebook prints the same results. | **PASS** |
| Present training and validation loss plots | Cell 18 saves `exercise_1/graphs/mlp_loss.png`; `mlp_accuracy.png` is also generated and both files exist. | **PASS** |

## Architecture and parameter count

The architecture in notebook cell 9 is:

```text
Flatten(3 x 32 x 32 = 3072)
-> Linear(3072, 512) -> ReLU
-> Linear(512, 256) -> ReLU
-> Linear(256, 10)
```

There are exactly three trainable layers. The parameter count is correct:

- `3072 x 512 + 512 = 1,573,376`;
- `512 x 256 + 256 = 131,328`;
- `256 x 10 + 10 = 2,570`;
- total: **1,707,274 trainable parameters**.

This matches the model output in cell 9 and `exercise_1/results/mlp_results.json` (`trainable_parameters: 1707274`).

## Training configuration and data handling

The recorded configuration is:

- seed: **42**;
- training/validation split: **45,000 / 5,000** from the original CIFAR-10 training partition;
- test partition: **10,000** original CIFAR-10 test images;
- batch size: **128**;
- epochs: **10**;
- optimiser: **Adam**, learning rate **0.001**;
- loss: **CrossEntropyLoss**;
- normalisation: mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)` (documented in `exercise_1/README.md` and applied by the notebook transform).

The seed is set in cell 0 before the split, DataLoader creation and model construction. The split itself uses `random_split(..., generator=torch.Generator().manual_seed(42))` in cell 4. The test dataset is loaded separately with `train=False` and is not included in the `random_split`; this supports test-set isolation.

The notebook initially creates loaders before replacing the datasets with transformed `Subset` objects in cell 8, then recreates the loaders. The final loaders used for training and evaluation are the transformed loaders created in cell 8. This is operationally coherent, although the redundant first loader construction makes execution order less clean.

## Verified numerical results

The following values were checked against both the notebook outputs (cells 13 and 16) and `exercise_1/results/mlp_results.json`:

| Metric | Verified value | Evidence |
|---|---:|---|
| Final training accuracy | **71.23%** (raw JSON: 71.226666...) | Cell 13 output; JSON `final_train_accuracy` |
| Best validation accuracy | **52.48%** | Cell 13 final epoch and JSON `best_validation_accuracy` |
| Test accuracy | **52.94%** | Cell 16 output and JSON `test_accuracy` |
| Test loss | **1.5779** (raw JSON: 1.577944963...) | Cell 16 output and JSON `test_loss` |
| Trainable parameters | **1,707,274** | Cell 9 output and JSON |

The full ten-epoch history in the JSON matches the printed notebook history. Notable endpoints are:

- training loss: **1.6598 -> 0.8092**;
- validation loss: **1.5559 -> 1.6056**;
- training accuracy: **41.28% -> 71.23%**;
- validation accuracy: **45.14% -> 52.48%**.

There is no Exercise 1 CSV result file. The JSON is the authoritative structured result artifact; the absence of a CSV is not a breach of the Exercise 1 requirements, which require performance and plots rather than a CSV export.

## Graph audit

Cell 18 generates the two existing graph files:

- `exercise_1/graphs/mlp_loss.png` — training and validation loss over ten epochs;
- `exercise_1/graphs/mlp_accuracy.png` — training and validation accuracy over ten epochs.

Both plots are generated directly from the same in-memory `history` dictionary that is serialized to the JSON in cell 17. The plot code labels epochs, metrics, legend and grid, and saves at 300 DPI. No unsupported metric is represented in these graphs. The files exist at the documented paths and were not modified during this audit.

## Overfitting evidence

The overfitting interpretation is supported by the recorded history:

1. Training loss falls monotonically from **1.6598** to **0.8092**, while training accuracy rises from **41.28%** to **71.23%**.
2. Validation loss reaches its minimum at approximately epoch 3 (**1.4067**) and then rises to **1.6056** at epoch 10.
3. Validation accuracy improves only to **52.48%**, leaving an end-of-training training-validation accuracy gap of approximately **18.75 percentage points**.
4. The final test accuracy is **52.94%**, consistent with the relatively weak validation performance and far below the training accuracy.

The notebook's critical discussion accurately identifies this divergence and links it to the high-capacity flattened dense architecture. It also appropriately limits the conclusion to this single seed, optimiser, learning rate and ten-epoch run.

## Reproducibility and remaining issues

### Strengths

- Seed 42 is applied before split, DataLoader creation and model initialisation.
- The split uses an explicitly seeded PyTorch generator.
- The test partition is loaded separately and never used for training or model selection.
- The notebook records the PyTorch, torchvision and CUDA environment in its first output cell.
- Paths are repository-aware for launches from either the repository root or `notebooks/`.

### Caveats

- `mlp_results.json` does not persist `seed`, train/validation/test sample counts, normalisation values, device, PyTorch version or torchvision version. These details are available in notebook source/output or README, but not in the result artifact itself.
- The training DataLoader uses `shuffle=True` without an explicit `generator`; reproducibility currently depends on global RNG state. `num_workers` is also left at the PyTorch default rather than being documented explicitly.
- CUDA deterministic controls (`torch.backends.cudnn.deterministic`, `torch.backends.cudnn.benchmark` or `torch.use_deterministic_algorithms`) are not set. Exact bitwise repeatability on GPU is therefore not guaranteed.
- The experiment does not save a checkpoint or record a `best_epoch`. Test evaluation is performed on the final epoch-10 model. This is acceptable for the stated Exercise 1 requirements, but it should not be described as evaluation of a best-validation checkpoint.
- Re-executing the export cells overwrites `mlp_results.json` and the two graph files. Existing artifacts are preserved in the current repository, but the notebook does not create run-specific output directories.

## Final audit conclusion

Exercise 1 satisfies the substantive MLP assessment requirements and its reported headline metrics are evidence-backed. The architecture, parameter count, split, training procedure, test isolation, history and graphs are internally consistent. Before final submission, retain the existing JSON and graphs, avoid rerunning the training/export cells unnecessarily, and ensure the final report describes the result as a single seeded final-epoch experiment with the reproducibility caveats above.
