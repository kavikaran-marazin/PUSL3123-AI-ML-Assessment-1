# Cross-Exercise Consistency Audit

**Scope:** Exercises 1–4 notebooks, source scripts, saved experiment artifacts, exercise documentation, the three individual audit reports, and `docs/assessment-requirements.md`.

**Method:** Inspection only. Current notebook/source/artifact content was checked against the saved JSON/CSV histories and the assessment traceability matrix. No training, artifact regeneration or source modification was performed.

## Executive result

**Overall status: PARTIAL.** The four exercise implementations and their experiment artifacts are internally traceable, and the major numerical results are consistent when the different architectures, split methods and training conditions are reported explicitly. The principal remaining issues are submission-level deliverables and wording controls: the final report PDF and AI declaration are not currently present at the expected paths, the Exercise 4 notebook relies on external `model.py`/`train.py` for training, and the older individual audit files still contain historical “correction required” wording even though the Exercise 3 and Exercise 4 notebook documentation has since been corrected.

## Cross-exercise consistency table

| Check performed | Exercise(s) affected | Status | Evidence | Recommended correction, if needed |
|---|---|---|---|---|
| MLP architecture and parameter count | E1 | **PASS** | `notebooks/exercise_1_mlp.ipynb` cell 9 defines `3072 -> 512 -> 256 -> 10`; `exercise_1/results/mlp_results.json` records 1,707,274 parameters; E1 audit verifies the parameter arithmetic. | None. Preserve the 1,707,274 count. |
| CNN architecture and parameter count | E2, E3 | **PASS** | E2 `ThreeLayerCNN` and E3 `CIFAR10CNN` use two convolutional layers plus one FC layer and 25,578 parameters. E3 dropout adds no parameters. | None. Describe E2 and E3 as separate runs even when architecture/configuration matches. |
| Width/depth architecture and parameter counts | E4 | **PASS** | `exercise_4/model.py`, run `experiment_config.json`, six result JSON files and CSV agree: 11,642; 25,578; 60,362; 30,634; 39,882; 49,130. | Explain the internal `depth_2/3/4` keys versus displayed Depth 1/2/3 labels. Current README/notebook now document this mapping. |
| Exercise 2 comparison MLP versus Exercise 1 MLP | E1, E2 | **PASS with limitation** | E2 report documents comparison MLP `3072 -> 256 -> 128 -> 10` / 820,874 parameters; E1 uses `3072 -> 512 -> 256 -> 10` / 1,707,274. | Do not present the E2 comparison as an architecture-only controlled experiment. Keep the documented architecture, batch-size and epoch differences. |
| Final training/validation/test metrics | E1–E4 | **PASS** | E1 JSON/notebook: 71.23% train, 52.48% validation, 52.94% test, loss 1.5779. E2 JSON/notebook: 78.17% train, 69.02% final validation, 69.24% test, loss 0.9596. E3 CSV/histories: baseline 78.02/68.80/69.39, dropout 72.61/71.42/71.54, augmentation 66.64/69.66/69.31. E4 CSV/results match its six final rows and known test accuracies. | Use final-epoch labels consistently in the final report. |
| Best-validation versus final-epoch distinction | E1–E4 | **ISSUE** | E1 has no checkpoint and evaluates final epoch 10; E2 evaluates final epoch 15 while best CNN validation is 69.76% at epoch 11; E3 histories have best peaks above final values; E4 CSV/results include both final and best values but tests use final states. | Every report table and discussion must label final and best validation metrics separately and state that test evaluation uses the final model state unless a best checkpoint was actually restored. Current E2/E3/E4 notebook/report wording is corrected; verify the final PDF uses it. |
| Test-set isolation | E1–E4 | **PASS** | All notebooks/scripts keep the original 10,000-image CIFAR-10 test set separate. E1/E2/E4 use seeded `random_split`; E3 uses a separate test dataset and stratified train/validation split. | None. Retain the held-out-test wording. |
| Split sizes | E1–E4 | **PASS** | All use 45,000 training / 5,000 validation / 10,000 test samples. E1/E2/E4 use `random_split` with seed 42; E3 uses `train_test_split(..., stratify=targets, random_state=42)`. | Report the common sizes but explicitly disclose that Exercise 3 uses a stratified split while Exercises 1, 2 and 4 use seeded unstratified random splits. |
| Training configurations | E1–E4 | **PASS with comparability limitation** | E1: seed 42, batch 128, 10 epochs, Adam, lr 0.001, CrossEntropyLoss. E2–E4: seed 42, batch 64, 15 epochs, Adam, lr 0.001, CrossEntropyLoss. | Do not combine cross-exercise metrics as controlled comparisons. E2 report already documents its MLP/CNN condition differences. |
| Reproducibility controls | E1–E4 | **PARTIAL** | E1 seeds RNGs but lacks explicit DataLoader generator and CUDA deterministic flags. E2 has seed control but no fully persisted configuration/checkpoint. E3 uses seeded generators and workers but lacks explicit deterministic CUDA settings. E4 `train.py` enables deterministic cuDNN and seeded loaders; completed run has manifest/completion marker. | Preserve existing artifacts. For future runs, persist environment versions, split metadata and deterministic settings; do not claim bitwise reproducibility for E1–E3. |
| Exercise 3 regularisation claims | E3 | **PASS after documentation correction** | Current notebook distinguishes final validation (Dropout 71.42%) from best validation (71.96% at epoch 13), and states final epoch-15 test evaluation. Saved CSV/histories remain unchanged. | Ensure the final report uses the corrected current notebook wording. The older E3 audit file is a historical audit and still says a correction is pending. |
| Exercise 4 width/depth claims | E4 | **PASS after documentation correction** | Current notebook/README document the exact key-label mapping, final versus best validation values, final-state test evaluation and single-run scope. Run graphs and results remain unchanged. | Ensure the final report uses the current wording. The older E4 audit file retains the pre-correction “minor corrections” status. |
| Exercise 4 notebook execution mode | E4 | **ISSUE / submission risk** | `notebooks/Exercise_4_Width_Depth.ipynb` loads and validates a completed run and sets `SAVE_GRAPHS=False`; training/evaluation are in `exercise_4/train.py` and architectures in `exercise_4/model.py`. | Include `exercise_4/model.py` and `exercise_4/train.py` with the source submission, or confirm with the module team that supporting scripts satisfy the brief’s executable-notebook requirement. Do not claim the E4 notebook itself contains training. |
| Graph provenance | E1–E4 | **PASS with verification limitation** | E1 plots use the serialized in-memory history. E2 graph uses notebook histories. E3 graphs use histories/test results and comparison dataframe. E4 `train.py` generates four run graphs from the same `all_results` dictionary used for JSON/CSV; notebook does not save graphs. | Preserve graph files and cite them with correct final/best labels. Pixel-level rendering was not performed in this audit. |
| Conclusions about overfitting/generalisation | E1, E3, E4 | **PASS when scoped** | E1 loss divergence supports overfitting; E3 baseline gap 9.22 pp versus dropout 1.19 pp and augmentation -3.02 pp; E4 wide gap 18.26 pp and depth/width comparisons are supported by saved final metrics. | Limit conclusions to tested architectures, one seed/run and stated settings. Avoid universal claims about CNNs or regularisation. |
| Cross-exercise CNN test values | E2, E3, E4 | **PASS with required disclosure** | E2 CNN test 69.24%; E3 baseline 69.39%; E4 medium width 68.95%. These are separate experiment executions and split/configuration contexts. | Keep them as separate results; never substitute one for another or describe them as one replicated CNN run. |
| Official exercise requirements | E1–E4 | **PASS for implementation evidence** | `docs/assessment-requirements.md` maps E1–E4 requirements to notebooks, scripts, results and graphs. E1/E2/E3 notebooks contain training/evaluation; E4 uses supporting scripts plus analysis notebook. | Retain the traceability matrix and include all required supporting source files in the submission package. |
| Final report deliverable | Submission | **ISSUE** | `docs/assessment-requirements.md` marks `SUB-01` Pending. The expected root file `PUSL3123_Assessment_1_Final_Report.pdf` is not currently present in the repository. | Prepare/restore the final approximately 3,000-word PDF with cover page, contributions, references, figures, conclusion and correct final/best metric wording. |
| Source ZIP deliverable | Submission | **ISSUE / pending** | `SUB-02` is Pending. Four notebooks exist, but Exercise 4 supporting scripts require inclusion/confirmation. | Assemble and verify the ZIP containing all four notebooks plus required Exercise 4 supporting scripts and dependencies/instructions. |
| AI declaration | Submission | **ISSUE** | `SUB-02`/`AI-01` remain pending in the traceability matrix; `Student Declaration of AI Tool use in this Assessment.docx` is not currently present at the expected root path. | Obtain/preserve the original signed declaration and append it to the final PDF without inventing selections or signatures. |

## Confirmed cross-exercise numerical distinctions

| Exercise | Architecture/configuration context | Final train acc. | Final validation acc. | Best validation acc. | Test acc. |
|---|---|---:|---:|---:|---:|
| E1 | MLP `3072-512-256-10`, batch 128, 10 epochs | 71.23% | 52.48% | 52.48% | 52.94% |
| E2 | CNN `3->16->32`, comparison MLP is smaller, batch 64, 15 epochs | 78.17% | 69.02% | 69.76% (epoch 11) | 69.24% |
| E3 baseline | CNN `3->16->32`, stratified split, batch 64, 15 epochs | 78.02% | 68.80% | 68.84% (epoch 8) | 69.39% |
| E3 dropout | Same CNN plus dropout `p=0.3` | 72.61% | 71.42% | 71.96% (epoch 13) | 71.54% |
| E3 augmentation | Same CNN with crop/flip training transforms | 66.64% | 69.66% | 70.00% (epoch 13) | 69.31% |
| E4 width medium | `16-32`, 25,578 parameters, random split | 78.25% | 67.44% | 69.20% (epoch 12) | 68.95% |
| E4 depth 4 | `32` channels, four convolutions, 49,130 parameters | 86.98% | 72.86% | 74.22% (epoch 8) | 73.14% |

All E2–E4 tests are final-model evaluations. E1 likewise evaluates its final epoch-10 model and has no checkpoint. No exercise supports calling a test value a best-checkpoint test result.

## Remaining actions, prioritised

### Critical

1. Produce/restore the final PDF report and verify it contains all four exercises in order, corrected final/best distinctions, the individual contributions section, references, figures/tables and conclusion.
2. Obtain and include the original signed AI declaration as required by the brief.
3. Assemble the source ZIP and include the Exercise 4 supporting scripts (`exercise_4/model.py`, `exercise_4/train.py`) alongside the analysis notebook, or obtain explicit module-team confirmation that the external-script design is accepted.

### Important

4. Keep the Exercise 3 stratified split versus E1/E2/E4 random split distinction in the final report.
5. Ensure all cross-exercise comparisons are labelled as non-controlled when batch size, epoch count, architecture or split method differs.
6. Use final-versus-best validation labels consistently for E2–E4 and state that tests use final model states.

### Minor

7. Preserve the completed E4 run manifest and completion marker and avoid rerunning export/training cells over existing artifacts.
8. Consider recording environment versions and repeated-run variation in future work; this is not required to regenerate the current results.

## Final status

**PARTIAL.** The experimental evidence is broadly consistent and the exercise-level corrections have been applied in current documentation, but the submission is not fully ready until the final PDF, AI declaration and source ZIP/supporting-file packaging are present and verified.
