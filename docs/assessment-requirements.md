# Assessment 1 – Requirements and Traceability

## 1. Source of Truth

**Official source:** PUSL3123 – AI and Machine Learning, Assessment Brief 2026–2027.

**Source file:** [`docs/reference/PUSL3123_Assessment_Brief 26-27.pdf`](reference/PUSL3123_Assessment_Brief%2026-27.pdf)

**Authority:** The official assessment brief is the primary authority for all assessment requirements.

All implementation decisions, experiments, evaluations and submission materials must follow the requirements in this document.

Distinguish between:
- **Official requirement:** Explicitly stated in the assessment brief.
- **Recommended practice:** A suggested approach to improve project quality.
- **Team decision:** An approach agreed by the group.
- **Unverified:** A detail that requires confirmation.

Do not treat recommendations as mandatory assessment requirements.

---

## 2. Assessment Overview

| Item | Details |
|---|---|
| Module | PUSL3123 – AI and Machine Learning |
| Assessment | Assessment 1 – Set Exercises |
| Assessment weighting | 50% |
| Dataset | CIFAR-10 |
| Framework | PyTorch |
| Total exercise marks | 50 |
| Number of exercises | 4 |

**Official source:** Assessment Brief, pages 1–5.

## 3. Dataset Requirements

The assessment requires the CIFAR-10 image classification dataset, available through `torchvision.datasets.CIFAR10`.

Dataset characteristics:

- 60,000 colour RGB images.
- Image dimensions: 32 × 32 pixels.
- 10 classes:
  - Aeroplane
  - Automobile
  - Bird
  - Cat
  - Deer
  - Dog
  - Frog
  - Horse
  - Ship
  - Truck

Official dataset partitions:

| Partition | Number of images |
|---|---:|
| Training | 50,000 |
| Test | 10,000 |
| Total | 60,000 |

**Critical restriction:** The original test partition must remain separate. It must not be used for training, hyperparameter tuning or model selection.

**Source:** Assessment Brief, page 5.

### Recommended implementation practice

The group may split the original 50,000 training images into training and validation subsets.

The same training and validation partitions should be reused across the experiments where required by the assessment.

The exact validation split ratio is a team decision, not a specified value in the brief.

---

## 4. Exercise 1 – Multi-Layer Perceptron Classifier

**Weight: 13 marks**

### Official requirements

1. Implement an MLP containing three trainable layers.
2. Select suitable activation functions, a loss function and an optimisation algorithm.
3. Implement data preprocessing, training and evaluation using PyTorch.
4. Evaluate and report training and test performance.
5. Present training and validation loss plots.

**Source:** Assessment Brief, page 5.

### Verified artifacts and evidence

- [`notebooks/exercise_1_mlp.ipynb`](../notebooks/exercise_1_mlp.ipynb)
- [`exercise_1/results/mlp_results.json`](../exercise_1/results/mlp_results.json)
- [`exercise_1/graphs/mlp_loss.png`](../exercise_1/graphs/mlp_loss.png) and [`mlp_accuracy.png`](../exercise_1/graphs/mlp_accuracy.png)
- The notebook contains the MLP architecture, preprocessing, training, evaluation and critical discussion.

---

## 5. Exercise 2 – Convolutional Neural Network Classifier

**Weight: 10 marks**

### Official requirements

1. Develop a CNN with three trainable layers. Pooling and activation operations may be included as required.
2. Train and evaluate the CNN using the same dataset partitions as Exercise 1.
3. Use comparable training settings wherever practical.
4. Compare MLP and CNN using:
   - Classification accuracy.
   - Training and validation loss.
   - Model parameter counts.
5. Discuss performance differences and explain how convolutional operations influence image feature learning.

**Source:** Assessment Brief, page 5.

### Verified artifacts and evidence

- [`notebooks/Exercise_2_CNN.ipynb`](../notebooks/Exercise_2_CNN.ipynb)
- [`exercise_2/model.py`](../exercise_2/model.py) and [`exercise_2/train.py`](../exercise_2/train.py)
- [`exercise_2/results/exercise_2_results.json`](../exercise_2/results/exercise_2_results.json)
- [`exercise_2/exercise_2_cnn_vs_mlp_curves.png`](../exercise_2/exercise_2_cnn_vs_mlp_curves.png)
- [`exercise_2/EXERCISE_2_REPORT.md`](../exercise_2/EXERCISE_2_REPORT.md)
- The comparison graph uses the repository-aware path `exercise_2/exercise_2_cnn_vs_mlp_curves.png`; the obsolete `exercise_2_comparison.png` name is not used.

---

## 6. Exercise 3 – Regularisation and Generalisation

**Weight: 17 marks**

### Official requirements

Using the CNN developed in Exercise 2 as the baseline, independently implement and evaluate:

1. **Dropout:** Incorporate dropout into an appropriate part of the CNN.
2. **Data augmentation:** Apply suitable training-image transformations, such as small rotations or translations.

Each technique must initially be evaluated independently against the unchanged CNN baseline.

Additional requirements:

1. Use the same training and validation partitions across all experiments.
2. Keep training conditions consistent wherever possible.
3. Compare training accuracy, test accuracy and the difference between them.
4. Present results in a comparative table or graph.
5. Discuss which techniques improve generalisation, which have limited benefit and possible reasons.

**Source:** Assessment Brief, pages 5–6.

### Implemented experiments

| Experiment | Description |
|---|---|
| Baseline | Unchanged CNN from Exercise 2 |
| Dropout | Baseline CNN with dropout |
| Data augmentation | Baseline CNN with training-image augmentation |

### Verified artifacts and evidence

- [`notebooks/Exercise_3_Regularisation.ipynb`](../notebooks/Exercise_3_Regularisation.ipynb)
- [`exercise_3/results/experiment_config.json`](../exercise_3/results/experiment_config.json)
- [`exercise_3/results/exercise_3_comparison.csv`](../exercise_3/results/exercise_3_comparison.csv)
- [`exercise_3/results/experiment_histories.json`](../exercise_3/results/experiment_histories.json)
- Four graphs under [`exercise_3/graphs/`](../exercise_3/graphs/)
- The notebook contains the independent baseline, dropout and augmentation experiments and evidence-based discussion.

---

## 7. Exercise 4 – Effect of Model Width and Depth

**Weight: 10 marks**

### Official requirements

Use a CNN architecture to investigate model width and depth.

1. Evaluate three network widths by changing the number of kernels in each hidden layer in increasing order for the architectures.
2. Evaluate three network depths using different depth levels.
3. Evaluate the performance of all six width and depth variations.
4. Keep the dataset split and remaining training conditions consistent.
5. Record:
   - Validation accuracy.
   - Training loss.
   - Number of trainable model parameters.
6. Visualise results using appropriate graphs, such as validation accuracy against selected model widths and depths.
7. Discuss the relationship between model complexity, accuracy, training behaviour and potential overfitting.

**Source:** Assessment Brief, page 6.

### Verified artifacts and evidence

- [`notebooks/Exercise_4_Width_Depth.ipynb`](../notebooks/Exercise_4_Width_Depth.ipynb) provides analysis, result validation, visualisations and critical discussion.
- [`exercise_4/model.py`](../exercise_4/model.py) provides the reusable CNN implementation and six configurations.
- [`exercise_4/train.py`](../exercise_4/train.py) provides dataset preparation, training, evaluation and artifact generation.
- The authoritative completed run is under `exercise_4/results/runs/run_20261202T124610317082Z/` and contains six checkpoints, six individual JSON files, consolidated histories, CSV, manifest, completion marker and four graphs.
- [`exercise_4/README.md`](../exercise_4/README.md) documents execution and preservation of the completed run.

The Exercise 4 notebook is intentionally analysis-only; training and direct model evaluation are provided by `model.py` and `train.py`. The notebook validates the completed run without retraining or overwriting artifacts.

---

## 8. Submission Requirements

The group must submit two components.

### 8.1 Experimental Report

**Format:** PDF  
**Word limit:** 3,000 words.

The report must:

- Cover all four exercises in the order presented in the brief.
- Clearly describe model architectures and experimental configurations.
- Present training and evaluation results using suitable tables, graphs and metrics.
- Include comparative analysis of models, techniques and architectural variations.
- Include critical discussion of observations and factors influencing performance.
- Include a clearly identified Individual Contributions section at the start.
- Include a conclusion and relevant references.

The word limit excludes references and the individual contributions section.

### 8.2 Source Code

**Format:** ZIP containing Jupyter Notebooks.

The submission must contain separate notebooks for all four exercises, appropriately named with their exercise numbers.

Code must include:

- Dataset preparation.
- Model implementation.
- Training.
- Evaluation.
- Clear organisation and appropriate comments.
- Executable notebooks.
- Necessary dependencies.
- Instructions to reproduce reported results.

The code and report must be consistent.

Both components must be uploaded to the designated DLE submission area.

**Source:** Assessment Brief, pages 6–7.

---

## 9. Generative AI Usage Policy

**Official classification:** Assisted Work.

The assessment brief explicitly identifies the following acceptable AI uses:

| Category | Description |
|---|---|
| A1 | Idea Generation and Problem Exploration |
| A2 | Planning and Structuring Reports or Projects |
| A4 | Language Refinement |

Requirements:

- AI use must be declared within the documentation.
- A signed Generative AI Declaration must be included as an appendix.
- Students remain responsible for checking AI outputs.
- Students must understand and be able to explain anything they submit.

The declaration form lists additional categories, including coding assistance. However, these additional categories are not automatically authorised by the assessment's stated acceptable-use list.

If the group is unsure whether a particular AI use is permitted, ask the module leader.

**Source:** Assessment Brief, pages 7 and 14.

---

## 10. Code Quality and Version Control

The brief identifies four criteria for good coding practice:

1. Functionality.
2. Efficiency.
3. Readability.
4. Documentation.

Additional official guidance:

- Code must compile or run correctly.
- Necessary dependencies must be included.
- The working process should be visible.
- Incorrect attempts should not automatically be deleted; documented attempts may help demonstrate the development process.
- Code obtained from external sources, including AI-generated code, must be referenced.
- GitHub is recommended by the university for version control.

**Source:** Assessment Brief, pages 3–4.

### Recommended project practices

- Use Git branches and meaningful commits.
- Keep experiment configurations and results organised.
- Maintain reproducible notebooks.
- Document significant implementation decisions.
- Track actual contributions from both group members.

These practices support the assessment but are not additional marking requirements unless specified elsewhere in the brief.

---

## 11. Traceability Matrix

Use this table to connect each official requirement to its implementation and evidence.

| ID | Requirement | Official location | Planned evidence | Status |
|---|---|---|---|---|
| DATA-01 | Use CIFAR-10 | Page 5 | CIFAR-10 loading in all exercise notebooks and training scripts | Verified |
| DATA-02 | Preserve original test partition | Page 5 | 45,000/5,000 training-validation split plus isolated 10,000-image test loaders | Verified |
| EX1-01 | Three trainable MLP layers | Page 5 | [`notebooks/exercise_1_mlp.ipynb`](../notebooks/exercise_1_mlp.ipynb) | Verified |
| EX1-02 | Preprocessing, training and evaluation | Page 5 | Exercise 1 notebook dataset, training and evaluation cells | Verified |
| EX1-03 | Training and test performance | Page 5 | [`exercise_1/results/mlp_results.json`](../exercise_1/results/mlp_results.json) and notebook outputs | Verified |
| EX1-04 | Training and validation loss plots | Page 5 | [`exercise_1/graphs/mlp_loss.png`](../exercise_1/graphs/mlp_loss.png) | Verified |
| EX2-01 | Three trainable CNN layers | Page 5 | [`notebooks/Exercise_2_CNN.ipynb`](../notebooks/Exercise_2_CNN.ipynb) and [`exercise_2/model.py`](../exercise_2/model.py) | Verified |
| EX2-02 | Same dataset partitions and comparable settings | Page 5 | Exercise 2 notebook configuration and [`exercise_2/results/exercise_2_results.json`](../exercise_2/results/exercise_2_results.json) | Partially Verified |
| EX2-03 | MLP/CNN comparison | Page 5 | Comparison JSON, [`exercise_2/exercise_2_cnn_vs_mlp_curves.png`](../exercise_2/exercise_2_cnn_vs_mlp_curves.png) and [`EXERCISE_2_REPORT.md`](../exercise_2/EXERCISE_2_REPORT.md) | Verified |
| EX3-01 | Independent dropout and augmentation experiments | Pages 5–6 | [`notebooks/Exercise_3_Regularisation.ipynb`](../notebooks/Exercise_3_Regularisation.ipynb) and saved experiment artifacts | Verified |
| EX3-02 | Consistent partitions and conditions | Page 6 | [`exercise_3/results/experiment_config.json`](../exercise_3/results/experiment_config.json) and notebook split code | Verified |
| EX3-03 | Training/test accuracy comparison | Page 6 | [`exercise_3/results/exercise_3_comparison.csv`](../exercise_3/results/exercise_3_comparison.csv) and graphs | Verified |
| EX4-01 | Three width variations | Page 6 | `exercise_4/model.py` configurations and completed run manifest | Verified |
| EX4-02 | Three depth variations | Page 6 | `exercise_4/model.py` configurations and completed run manifest | Verified |
| EX4-03 | Evaluate all six variations | Page 6 | `exercise_4/train.py` and six completed-run result JSON files | Verified |
| EX4-04 | Record validation accuracy, training loss and parameters | Page 6 | Completed-run `experiment_histories.json` and `exercise_4_comparison.csv` | Verified |
| EX4-05 | Visualise and discuss results | Page 6 | Four completed-run graphs and analysis in the Exercise 4 notebook | Verified |
| SUB-01 | 3,000-word PDF report | Page 6 | Final report | Pending |
| SUB-02 | Four separate Jupyter Notebooks in ZIP | Page 7 | Source code ZIP; Exercise 4 supporting scripts require inclusion/confirmation | Pending |
| SUB-03 | Include dependencies and reproduction instructions | Page 7 | [`requirements.txt`](../requirements.txt), platform requirements files and repository README files | Verified |
| AI-01 | Follow Assisted Work policy and declare AI use | Pages 7 and 14 | AI declaration | Pending |

---

## 11A. Verification Record (2026-12-04)

Each `Verified` claim in Section 11 was checked against primary files: notebooks, scripts, authoritative JSON/CSV results, graphs and the brief. Earlier audit documents were not treated as proof on their own. Paths are relative to the source package root.

| ID | Status | Evidence | Notes |
|---|---|---|---|
| DATA-01 | Verified | `notebooks/exercise_1_mlp.ipynb`, `notebooks/Exercise_2_CNN.ipynb`, `notebooks/Exercise_3_Regularisation.ipynb`, `notebooks/Exercise_4_Width_Depth.ipynb` (each references `torchvision.datasets.CIFAR10`); `exercise_2/train.py`; `exercise_4/train.py` | None |
| DATA-02 | Verified | Split output: `notebooks/exercise_1_mlp.ipynb` cell 4 (45,000 / 5,000 / 10,000); `notebooks/Exercise_3_Regularisation.ipynb` cell 3 output; `exercise_2/train.py` `get_dataloaders` (seed 42; test loader used only after training); `exercise_4/train.py` train/validation/test loaders; best-epoch selection uses validation only | None |
| EX1-01 | Verified | `notebooks/exercise_1_mlp.ipynb` architecture output (Linear 3072→512, 512→256, 256→10; 1,707,274 parameters); `exercise_1/README.md` | None |
| EX1-02 | Verified | `notebooks/exercise_1_mlp.ipynb` training cells (CrossEntropyLoss, Adam, learning rate 0.001, training and evaluation outputs) | None |
| EX1-03 | Verified | `exercise_1/results/mlp_results.json` (final train accuracy 71.23, test accuracy 52.94); notebook outputs | None |
| EX1-04 | Verified | `exercise_1/graphs/mlp_loss.png` (training and validation loss, 10 epochs); separate accuracy plot | Plot shows loss only; accuracy plot is a separate file |
| EX2-01 | Verified | `exercise_2/model.py` (`ThreeLayerCNN`: Conv2d, Conv2d, Linear); `notebooks/Exercise_2_CNN.ipynb` | None |
| EX2-02 | Partially Verified | Partitions: `exercise_2/train.py` and Exercise 2 notebook output (45,000 / 5,000 / 10,000). Settings: `exercise_2/results/exercise_2_results.json` matches Exercises 3–4 (15 epochs, batch 64, Adam, lr 0.001) but differs from Exercise 1 (10 epochs, batch 128) | Partition evidence complete. Comparability of settings with Exercise 1 is not complete. Documented in `exercise_2/EXERCISE_2_REPORT.md` Section 4.1. |
| EX2-03 | Verified | `exercise_2/results/exercise_2_results.json` (both models, per-epoch histories, parameter counts); `exercise_2/exercise_2_cnn_vs_mlp_curves.png`; `exercise_2/EXERCISE_2_REPORT.md` | The MLPs are different sizes, so the comparison is not architecture-matched (see Section 4.1). |
| EX3-01 | Verified | `notebooks/Exercise_3_Regularisation.ipynb` baseline, dropout and augmentation cells; saved model artifacts | None |
| EX3-02 | Verified | `exercise_3/results/experiment_config.json` (seed 42, batch 64, 15 epochs, 45,000 / 5,000 / 10,000); notebook split output | None |
| EX3-03 | Verified | `exercise_3/results/exercise_3_comparison.csv`; comparison graphs (values checked against CSV) | The augmentation model's negative gap arises because training accuracy is measured on augmented images. |
| EX4-01 | Verified | `exercise_4/model.py` width configurations; completed run manifest | None |
| EX4-02 | Verified | `exercise_4/model.py` depth configurations; completed run manifest | None |
| EX4-03 | Verified | Six result JSON files in the completed run; `run_complete.json` records validated experiment count 6 | None |
| EX4-04 | Verified | `experiment_histories.json` (six keys); `exercise_4_comparison.csv` | None |
| EX4-05 | Verified | Four graphs in the completed run and discussion in the Exercise 4 notebook Section 9 | Section 5 notebook markdown formatting was corrected to use real line breaks. |
| SUB-03 | Verified | `requirements.txt`, platform requirements files, `README.md`, `exercise_1/README.md`, `exercise_4/README.md`, `submission_staging/source/STAGING_README.md` | None |

No `Verified` claim lacked evidence, so no item is marked `Not Verified`. Items marked `Pending` (SUB-01, SUB-02, AI-01) remain pending because they require final report, package and declaration actions.

---

## 12. Clarifications and Ambiguities

The brief contains two points that should be checked with the module team:

1. Page 2 refers to COMP2000 (Software Engineering 2) in the overview, while the actual document identifies PUSL3123 – AI and Machine Learning.
2. Page 2 lists the Set Exercises deadline as 7 December 2027 and the Report deadline as 12 January 2027. These dates appear chronologically inconsistent and should be confirmed with the module team or DLE.

Do not silently change these dates or assume a corrected deadline.

---

## 13. Document Maintenance

Update this document only when:

- An official requirement is clarified by teaching staff.
- A team decision affects how a requirement will be implemented.
- Requirement status changes based on verified work.

Keep the distinction between official requirements, recommended practices, team decisions and unverified details.

**Last reviewed:** 2026-12-04
**Review status:** Transcribed from the available official assessment brief; verify any future clarifications with the module team.
