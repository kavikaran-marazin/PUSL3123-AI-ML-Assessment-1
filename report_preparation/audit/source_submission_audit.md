# Source Submission Readiness Audit

**Scope:** Official source-code submission requirements, current notebooks, supporting scripts, project documentation, dependency files, path assumptions, ignored/untracked development files and potential secrets.

**Method:** Inspection only. No ZIP was created, no files were modified and no model training was run.

## Official requirement baseline

The assessment traceability document records the official source submission requirements from the brief (pages 6–7): a ZIP containing separate appropriately named Jupyter notebooks for all four exercises; code covering dataset preparation, model implementation, training and evaluation; clear organisation/comments; executable notebooks; dependencies; reproduction instructions; and consistency between code and report.

## Readiness table

| Check | Status | Evidence | Finding / action |
|---|---|---|---|
| Four appropriately named notebooks | **PASS with packaging caveat** | Primary notebooks exist: `notebooks/exercise_1_mlp.ipynb`, `Exercise_2_CNN.ipynb`, `Exercise_3_Regularisation.ipynb`, `Exercise_4_Width_Depth.ipynb`; the directory contains exactly four files matching `*.ipynb`. | The directory also contains two backup files whose names begin with `.ipynb` but have a `.backup-20261204` suffix. They are not matched by `*.ipynb`, but must still be excluded as development backups. |
| Notebook JSON validity | **PASS** | All four primary notebooks parse as nbformat JSON. | Include only the four primary notebooks in the ZIP. |
| Exercise 1 implementation | **PASS** | `exercise_1_mlp.ipynb` contains CIFAR-10 preparation, preprocessing, MLP definition, training, validation, test evaluation and graph/result export. `exercise_1/README.md` documents execution and paths. | No required model/training script is missing for the notebook-based E1 implementation. |
| Exercise 2 implementation | **PASS** | `Exercise_2_CNN.ipynb` is self-contained; `exercise_2/model.py` and `exercise_2/train.py` provide reusable model/training support. | Include the notebook and both supporting Python files. |
| Exercise 3 implementation | **PASS** | `Exercise_3_Regularisation.ipynb` contains dataset preparation, baseline/dropout/augmentation models, training/evaluation and exports. | No standalone E3 model/training script exists; the notebook is the implementation source. Include its saved configuration/result files only if preserving the completed evidence in the package. |
| Exercise 4 model implementation | **PASS** | `exercise_4/model.py` defines `WidthDepthCNN`, parameter counting and all six configurations. | Include this file; it is required supporting source. |
| Exercise 4 training/evaluation implementation | **PASS** | `exercise_4/train.py` prepares data, trains all six configurations, evaluates final models and writes artifacts. | Include this file; the Exercise 4 notebook alone is analysis-only. |
| Exercise 4 executable-notebook requirement | **ISSUE / confirmation required** | `Exercise_4_Width_Depth.ipynb` loads/validates a completed run and does not train; training/evaluation are external. | Include `exercise_4/model.py` and `train.py` alongside the notebook and clearly document the split. If the marker requires all implementation inside notebooks, obtain confirmation or provide an approved notebook/script arrangement. |
| Supporting configs and artifacts for E4 notebook | **PARTIAL** | The notebook discovers `exercise_4/results/runs/run_20261202T124610317082Z/` and validates its manifest, JSON, CSV, checkpoints and graphs. | `.gitignore` ignores `exercise_4/results/runs/*/`; a normal Git-based ZIP may omit the completed run. Include the completed run explicitly if the notebook is expected to open and analyse existing results without retraining. |
| Dependencies | **PASS** | `requirements.txt`, `requirements-ci.txt`, `requirements-cuda.txt` exist and cover PyTorch, torchvision, NumPy, Pillow, matplotlib, pandas, scikit-learn, Jupyter, nbformat and pytest. | Include the requirements files. Use the CPU baseline in CI and CUDA file only for the configured Windows environment. |
| Dataset preparation/access instructions | **PASS** | Root README says notebooks download CIFAR-10 automatically; notebooks resolve repository paths; exercise READMEs document dataset split/normalisation. | Do not include `data/` in the ZIP. Keep download instructions and required dataset root layout. |
| Reproduction instructions | **PARTIAL** | Root README provides environment setup and Jupyter launch. E1 and E4 READMEs document paths; E4 documents `python exercise_4/train.py`; E2/E3 have less complete standalone reproduction documentation. | Add/retain a concise submission README with exact notebook launch commands and `python exercise_2/train.py` / `python exercise_4/train.py` support commands. State that E4 training creates a new run and the completed run can be inspected without retraining. |
| Notebook path/import portability | **PASS with packaging condition** | E1–E3 use repository-root/notebooks-aware path resolution. E4 resolves root/notebooks paths and selects completed runs. E2/E4 scripts import local `model.py`; running `python exercise_2/train.py` or `python exercise_4/train.py` places the script directory on Python’s import path. | Preserve the recommended root folder layout. Do not flatten notebooks or scripts. |
| Required files omitted | **PARTIAL** | All primary notebooks and E2/E4 source scripts exist. E1/E3 implementations are notebook-contained. | Include `exercise_2/model.py`, `exercise_2/train.py`, `exercise_4/model.py`, `exercise_4/train.py`, requirements, README and relevant docs. Include E4 completed run explicitly if analysis-only operation is required. |
| Large data/virtual environments/caches excluded | **PASS with cleanup requirement** | `.gitignore` excludes `data/`, `notebooks/data/`, `.venv/`, `__pycache__`, Jupyter checkpoints, build files and caches. | Exclude these from the ZIP. Do not include raw CIFAR-10 archives, extracted data, `.venv`, `.pytest_cache`, `__pycache__` or editor folders. |
| Unnecessary generated/backup files excluded | **ISSUE** | Backup notebooks are present in `notebooks/`; backup Markdown files are present in `exercise_2/` and `exercise_4/`; audit files and report-generation assets are development records, not required source. | Exclude all `*.backup-*` files and temporary/generated audit/report-preparation content from the source ZIP. Do not delete them without separate approval. |
| Secrets/credentials | **PASS (inspection evidence)** | Repository scan found no API keys, private-key blocks, passwords, tokens or AWS/GitHub credential patterns in source/documentation files. `.gitignore` excludes `.env` and `.env.*` except `.env.example`. | Re-scan the staging folder before packaging; never include `.env`, credentials or personal tokens. |
| Clear ZIP structure | **PARTIAL** | Current repository is logically separated into `notebooks/`, `exercise_1`–`exercise_4`, `docs/` and requirements files, but backups and ignored E4 run behaviour could make an automatic ZIP ambiguous. | Use the explicit structure below and include only approved files. |

## Required source inventory

The minimum source package should contain:

- all four primary notebooks;
- `exercise_2/model.py` and `exercise_2/train.py`;
- `exercise_4/model.py` and `exercise_4/train.py`;
- `exercise_1/README.md` and `exercise_4/README.md` (execution/configuration documentation);
- root `README.md`;
- `requirements.txt`, `requirements-ci.txt` and `requirements-cuda.txt`;
- `docs/assessment-requirements.md` and, optionally, `docs/project-structure.md` for traceability;
- the Exercise 4 completed run directory if the notebook must analyse the preserved run without retraining (see below).

Exercise 1 and Exercise 3 do not have standalone model/training scripts because their notebooks contain those implementations. Exercise 2 and Exercise 4 do have reusable external implementations and should not be separated from their notebooks in the ZIP.

## Recommended ZIP structure

```text
PUSL3123_Assessment_1_Source/
├── README.md
├── requirements.txt
├── requirements-ci.txt
├── requirements-cuda.txt
├── docs/
│   └── assessment-requirements.md
├── notebooks/
│   ├── exercise_1_mlp.ipynb
│   ├── Exercise_2_CNN.ipynb
│   ├── Exercise_3_Regularisation.ipynb
│   └── Exercise_4_Width_Depth.ipynb
├── exercise_1/
│   ├── README.md
│   ├── graphs/                 # optional preserved E1 visual evidence
│   └── results/                # optional preserved E1 JSON evidence
├── exercise_2/
│   ├── model.py
│   ├── train.py
│   ├── EXERCISE_2_REPORT.md
│   └── results/                # optional preserved JSON evidence
├── exercise_3/
│   ├── results/                # optional completed CSV/JSON evidence
│   └── graphs/                 # optional preserved graphs
└── exercise_4/
    ├── README.md
    ├── model.py
    ├── train.py
    └── results/
        └── runs/
            └── run_20261202T124610317082Z/
                ├── *.pth
                ├── *_result.json
                ├── experiment_config.json
                ├── experiment_histories.json
                ├── exercise_4_comparison.csv
                ├── run_manifest.json
                ├── run_complete.json
                └── graphs/
```

The result/checkpoint folders are not strictly source code, but including the preserved completed evidence is recommended for Exercise 4 because the submitted notebook is analysis-only and expects a completed run. If the module team confirms that only executable source is required, omit all generated results/checkpoints/graphs and retain the training scripts plus reproduction instructions instead.

## Exclusions from the ZIP

Exclude:

- `data/`, `exercise_2/data/`, `notebooks/data/` and all CIFAR-10 archives/extracted files;
- `.venv/`, `venv/`, `env/`, caches and compiled Python files;
- `.ipynb_checkpoints/`, `__pycache__/`, `.pytest_cache/`, `.coverage`, editor folders and OS metadata;
- all `*.backup-*` files;
- `report_preparation/` audit drafts and generated report-building assets unless specifically requested as development records;
- empty scaffold folders such as `reports/`, `src/`, `experiments/` and root `checkpoints/` unless the marker requests them;
- secrets, `.env` files, credentials and personal configuration.

## Final readiness status

**PARTIAL.** The required implementation source is present, notebooks are valid, paths are compatible with the proposed structure, dependencies and dataset instructions exist, and no credential patterns were found. The source submission is not ready to ZIP until backup notebooks are excluded, the Exercise 4 supporting-script/run packaging decision is resolved, and a clean four-notebook staging folder is verified.

### Prioritised actions before creating the ZIP

1. Create a clean staging directory containing exactly four primary notebooks and no backup-suffixed files.
2. Include `exercise_2/model.py`, `exercise_2/train.py`, `exercise_4/model.py`, and `exercise_4/train.py`.
3. Decide with the module team whether the completed E4 run must be included because the notebook is analysis-only; if yes, copy it explicitly despite the Git ignore rule.
4. Include requirements and reproduction documentation.
5. Exclude backups, datasets, virtual environments, caches, temporary audits and generated build artifacts.
6. Validate notebook JSON, imports/path assumptions, file references and ZIP contents before submission.
