# Exercise 3 (Regularisation) Audit

**Audit scope:** `notebooks/Exercise_3_Regularisation.ipynb`, `exercise_3/results/experiment_config.json`, `exercise_3/results/experiment_histories.json`, `exercise_3/results/exercise_3_comparison.csv`, the three saved checkpoints, four graphs, `exercise_3/src/`, and the Exercise 3 traceability entries in `docs/assessment-requirements.md`.

**Method:** Read-only inspection of notebook source and stored outputs. JSON, CSV and notebook structures were parsed and cross-checked. No training, checkpoint regeneration or graph regeneration was performed.

## Overall finding

**Status: PASS with one reporting correction required and reproducibility limitations.** The notebook contains independent baseline, dropout and data-augmentation CNN experiments. The three experiments reuse the same stratified 45,000/5,000 train-validation index split, isolated 10,000-image test set, architecture family, optimiser, learning rate, batch size, epoch count and seed. The saved histories and CSV agree for all final training/validation metrics and losses, and the test metrics agree with the notebook outputs.

The main correction required before final report submission is to distinguish **final-epoch validation accuracy** from **best validation accuracy**. The CSV and discussion report final validation values, while the histories show higher best validation peaks: baseline 68.84% (epoch 8), dropout 71.96% (epoch 13), and augmentation 70.00% (epoch 13). No experiment restores a best-validation checkpoint; test evaluation uses the final epoch-15 model.

## Requirements and experiment checklist

| Audit item | Evidence | Status |
|---|---|---|
| Baseline CNN implemented | Notebook cell 4: `CIFAR10CNN(dropout_rate=0.0)`. | **PASS** |
| Dropout CNN implemented independently | Notebook cell 4/7: same CNN with `dropout_rate=0.3`, applied after flattening and before `fc`. | **PASS** |
| Data augmentation CNN implemented independently | Notebook cell 3 uses `RandomCrop(32, padding=4)` and `RandomHorizontalFlip` for training images; cell 8 trains a separate no-dropout CNN. | **PASS** |
| Same dataset partitions across experiments | One stratified split is created in cell 3 and the same `train_indices`/`val_indices` are reused for standard and augmented subsets. | **PASS** |
| Compare training/test performance and generalisation | Cell 10 writes final metrics and gap to CSV; cells 9–12 evaluate and discuss them. | **PASS** |
| Preserve test-set isolation | Test data is loaded separately with `train=False`, test transforms and a non-shuffled loader; it is not part of `train_test_split`. | **PASS** |

## Architectures and parameter counts

All three models use the same trainable CNN layers:

```text
Conv2d(3, 16, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2)
Conv2d(16, 32, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2)
Flatten -> optional Dropout(p=0.3) -> Linear(32*8*8, 10)
```

The baseline and augmentation models use `dropout_rate=0.0`; the dropout model uses `p=0.3`. Dropout is non-parametric, so all three models correctly have **25,578 trainable parameters**, as printed in notebook cell 4 and recorded in `experiment_config.json` and the CSV. The saved checkpoints are `baseline_cnn.pth`, `dropout_cnn.pth` and `augmentation_cnn.pth`.

## Dataset split and preprocessing

The notebook creates a stratified split with `train_test_split(..., test_size=5000, random_state=42, stratify=train_dataset_standard.targets)`. The resulting sizes are **45,000 training**, **5,000 validation** and **10,000 test** images. The same index arrays are reused for all three experiments, which is stronger evidence of comparability than creating a new split per run.

Standard training/validation and test transforms use CIFAR-10 normalisation with mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`. Only the augmentation training subset adds random crop and horizontal flip. Validation and test data are not augmented.

The split methodology is intentionally **stratified** for Exercise 3. It is not the unstratified `random_split` used in Exercises 1 and 2; cross-exercise comparisons should therefore not imply identical image-index partitions.

## Training configuration and reproducibility

`exercise_3/results/experiment_config.json` records:

- seed: **42**;
- batch size: **64**;
- epochs: **15**;
- optimiser: **Adam**;
- learning rate: **0.001**;
- loss: **CrossEntropyLoss**;
- dropout probability: **0.3** for the dropout configuration;
- training/validation/test sizes: **45,000 / 5,000 / 10,000**;
- parameters: **25,578**.

The notebook sets Python, NumPy and PyTorch CPU/CUDA seeds before each experiment. `make_loader` uses `num_workers=2`, `pin_memory=True`, a `worker_init_fn` and a seeded DataLoader generator. Before each experiment, the relevant loader generator is reset to seed 42. These are meaningful reproducibility controls and the three experiments are configured consistently.

Limitations remain: CUDA deterministic algorithms are not explicitly enabled; random augmentation remains stochastic by design; only one seeded run per configuration is stored; and the environment versions/device are not persisted in `experiment_config.json`. Exact bitwise GPU repeatability is therefore not guaranteed.

## Verified saved metrics

The CSV final values match the final entries of each saved history. The test values match the notebook cell 9 outputs:

| Experiment | Parameters | Final train acc. | Final validation acc. | Test acc. | Final train loss | Final validation loss | Test loss | Final gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 25,578 | 78.02% | 68.80% | 69.39% | 0.6322 | 0.9251 | 0.9401 | 9.22% |
| Dropout CNN | 25,578 | 72.61% | 71.42% | 71.54% | 0.7840 | 0.8328 | 0.8381 | 1.19% |
| Augmentation CNN | 25,578 | 66.64% | 69.66% | 69.31% | 0.9589 | 0.8759 | 0.8792 | -3.02% |

The full histories contain 15 epochs for each model. The CSV validation cell in notebook cell 14 verifies the final train/validation accuracy and loss fields against `experiment_histories.json`, and checks the expected experiment names and artifact existence. It does not independently validate CSV test metrics, parameter counts or generalisation-gap arithmetic; those were checked directly here against the notebook cell 9/10 code and outputs.

## Final epoch versus best validation checkpoint

The training function in notebook cell 5 returns the complete history and elapsed time but does not save or restore a best-validation state. Cell 9 evaluates each model after the 15th training epoch. Therefore the CSV's validation and test values are final-epoch values, and the three `.pth` files are final model states.

The histories show the following best validation peaks:

- baseline: **68.84% at epoch 8**;
- dropout: **71.96% at epoch 13**;
- augmentation: **70.00% at epoch 13**.

Consequently, the notebook statement that dropout achieved the “highest validation accuracy of 71.42%” is accurate only if it means the **final validation accuracy** used in the comparison table. It is inaccurate if interpreted as the maximum validation accuracy observed during training, because the saved dropout history reaches 71.96%. The final report should use “final validation accuracy” or report both final and best values. Test accuracy must not be described as best-checkpoint performance.

## Graph audit

The notebook generates four graphs from the same in-memory histories and comparison dataframe:

- `exercise_3/graphs/accuracy_comparison.png` — training and validation accuracy curves for all three experiments;
- `exercise_3/graphs/loss_comparison.png` — training and validation loss curves;
- `exercise_3/graphs/test_accuracy_comparison.png` — final test accuracy bars from `test_results`;
- `exercise_3/graphs/generalisation_gap.png` — final training-minus-validation accuracy gaps from `comparison_df`.

All four files exist. The graph code uses the same histories that are written to `experiment_histories.json`, and the final comparison graphs use the same final metrics written to the CSV. No graph claims a best-checkpoint test result. The current stored graph files were not regenerated during this audit.

## Do the results support the regularisation claims?

Yes, with the final-versus-best clarification above:

- The baseline shows a clear final training-validation gap (**9.22 percentage points**) and a training loss that continues falling while validation loss fluctuates, supporting an overfitting claim.
- Dropout lowers final training accuracy from 78.02% to 72.61%, reduces the final gap to 1.19 points, and raises final test accuracy from 69.39% to 71.54% (+2.15 points). This supports the claim that `p=0.3` improved generalisation for this run.
- Augmentation produces the lowest final training accuracy (66.64%) and a negative final gap (-3.02 points), while final test accuracy is 69.31%, 0.08 points below baseline. The claim that augmentation made fitting harder and did not improve final test accuracy is supported.

These conclusions are limited to one seed, one dropout probability and one augmentation policy. They do not establish that dropout is universally superior or that augmentation cannot help under other settings.

## Missing evidence and corrections needed

1. **Correct the wording “highest validation accuracy of 71.42%”.** Label 71.42% as final validation accuracy, or add the best observed value of 71.96% at epoch 13. Apply the same final/best distinction consistently to all three experiments.
2. **Do not claim best-checkpoint test results.** The tests use final epoch-15 model states; no best checkpoint is restored.
3. **Preserve the stratified-split caveat.** Exercise 3 uses a different split methodology from Exercises 1 and 2, even though its three internal comparisons use the same split.
4. **For stronger reproducibility,** record environment versions and deterministic CUDA settings in a future run; this is an improvement, not a reason to retrain for the current assessment.
5. **Validation coverage could be expanded.** The notebook's read-only validation cell does not compare test metrics, parameters or gap values against JSON/CSV, although direct inspection confirms those current values are consistent.
6. There is no standalone Exercise 3 README or Python training script; the notebook is the implementation and documentation source, with the result artifacts under `exercise_3/results/`.

## Final status

**PARTIAL — correct experiment implementation and artifacts, but one report wording correction is required before finalisation.** After clarifying final versus best validation accuracy and retaining the final-epoch test-evaluation caveat, the Exercise 3 evidence is suitable for inclusion in the assessment report.
