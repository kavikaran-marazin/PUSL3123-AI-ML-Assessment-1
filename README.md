# PUSL3123 – AI and Machine Learning Assessment 1

## Project Overview

This project implements four machine learning exercises using PyTorch and the CIFAR-10 image classification dataset.

## Exercises

| Exercise | Topic | Notebook |
|---|---|---|
| Exercise 1 | Multi-Layer Perceptron (MLP) | `exercise_1_mlp.ipynb` |
| Exercise 2 | Convolutional Neural Network (CNN) | `Exercise_2_CNN.ipynb` |
| Exercise 3 | Regularisation and Generalisation | `Exercise_3_Regularisation.ipynb` |
| Exercise 4 | Width and Depth | `Exercise_4_Width_Depth.ipynb` |

## Requirements

Python 3.12 is recommended.

Install the required dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Dataset

This project uses the CIFAR-10 dataset. The notebooks prepare and load the dataset using PyTorch/Torchvision. The dataset will be downloaded automatically when required.

## Running the Notebooks

1. Create and activate a Python virtual environment.
2. Install the dependencies.
3. Start Jupyter Notebook from the project root:

```bash
jupyter notebook
```

4. Open the `notebooks` folder.
5. Run the required exercise notebook.

## Supporting Python Files

- `exercise_2/` contains the CNN model and training scripts.
- `exercise_4/` contains the width/depth model and training scripts.
- Exercise 1 and Exercise 3 implementations are provided in their respective notebooks.

## Results and Reproducibility

Saved experiment results and graphs are included where applicable. Exercise 4 uses a previously completed experiment run for analysis. Running its training script starts a new experiment run.

Refer to the notebooks and supporting files for implementation and experiment details.